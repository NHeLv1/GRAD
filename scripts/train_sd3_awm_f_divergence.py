"""AWM training entry with a prompt-group f-divergence policy loss.

Optional config knobs under `config.train`:
- `f_div_kind`: one of `kl`, `reverse_kl`, `js`, `alpha`
- `f_div_alpha`: alpha value when `f_div_kind == "alpha"`
- `f_div_target_temperature`: temperature for the target prompt-group distribution
- `f_div_model_temperature`: temperature for the model prompt-group logits
- `f_div_eps`: numerical stability epsilon
- `f_div_baseline`: how to build the model-side ELBO baseline. One of
    * `old` (default, recommended for on-policy): use `old_log_probs`. Under
      on-policy training this collapses Q to uniform, which makes the
      effective gradient (Q - P)/tau_m purely a function of the advantage-
      based target P. Empirically this is the most stable choice because the
      model's "natural" candidate preference at step 0 is uncorrelated with
      reward, so injecting it into Q causes a cold-start gradient that
      destroys the model's existing preferences before any reward signal can
      dominate (see logs at
      .../geneval_sd3_1node_f_divergence_kl_targettemp1.0_modeltemp0.167_baselinegroup_mean_04.30_21).
    * `group_mean`: use the within-group ELBO mean as the behavior reference.
      Mathematically the cleanest "lifting" of the continuous f-divergence
      onto the candidate set, but suffers the cold-start issue above under
      on-policy. Use only with off-policy or a warm-started model.
- `f_div_target_logit_clip`: clamp range for the centered-advantage logits
  before the target softmax. Prevents the target distribution from collapsing
  to a one-hot when `f_div_target_temperature` is small.
- `f_div_model_logit_clip`: clamp range for `(log_prob - baseline)/tau_m`
  before the model softmax. Pure safety net; large values usually indicate
  numerical issues elsewhere.
- `f_div_zero_signal_mask`: when True, zero out the policy gradient for
  prompt groups whose advantages are all zero (i.e. zero-std groups that
  would otherwise contribute pure noise after saturation).
- `f_div_skip_uniform_forward`: when True, skip the first no-grad policy
  forward under on-policy + `f_div_baseline=old`. In that setting Q is
  exactly uniform, so the f-divergence gradient can be computed from the
  target distribution alone.
- `f_div_model_source`: `train_logprob` keeps the legacy train-forward Q;
  `trajectory_fm` builds a non-uniform Q from sampling-time velocity scores
  without an additional no-grad train forward.
- `f_div_trajectory_q_rho`: optional mixture strength between uniform Q
  and the trajectory-FM softmax Q.
- `f_div_trajectory_q_power`: optional log-space prior-strength exponent in
  [0, 1]. It builds Q from Normalize(q ** power), equivalently softmax
  of power-scaled trajectory logits. A value of 0 gives a uniform prior,
  while keeping a nonzero local model-logit gradient.
- `f_div_trajectory_score_normalization`: one of `zscore`, `center`, `none`.
"""

from collections import defaultdict
from flow_grpo.cross_rank_fdiv import candidate_layout, validate_cross_rank_config, prepare_cross_rank_terms
import contextlib
import os
import datetime
from concurrent import futures
import time
import json
import re
from absl import app, flags
from accelerate import Accelerator
from ml_collections import config_flags
from accelerate.utils import set_seed, ProjectConfiguration
from accelerate.logging import get_logger
from diffusers import StableDiffusion3Pipeline, FlowMatchEulerDiscreteScheduler
from diffusers.loaders import AttnProcsLayers
from diffusers.utils.torch_utils import is_compiled_module
from diffusers.utils.torch_utils import randn_tensor
from diffusers.training_utils import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3
import numpy as np
import flow_grpo.prompts
import flow_grpo.rewards
from flow_grpo.stat_tracking import PerPromptStatTracker
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
from flow_grpo.diffusers_patch.sd3_sde_with_logprob import sde_step_with_logprob
from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
import torch
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from torch.utils.tensorboard import SummaryWriter
from typing import Any, Optional
from functools import partial
import tqdm
import itertools
from PIL import Image
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, PeftModel
from peft.utils import get_peft_model_state_dict
import random
from torch.utils.data import Dataset, DataLoader, Sampler
from flow_grpo.ema import EMAModuleWrapper
from torch.optim.lr_scheduler import CosineAnnealingLR, ConstantLR, SequentialLR

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)


FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")

logger = get_logger(__name__)

class TextPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}.txt')
        with open(self.file_path, 'r') as f:
            self.prompts = [line.strip() for line in f.readlines()]
        
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {}}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class GenevalPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}_metadata.jsonl')
        with open(self.file_path, 'r', encoding='utf-8') as f:
            self.metadatas = [json.loads(line) for line in f]
            self.prompts = [item['prompt'] for item in self.metadatas]
        
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": self.metadatas[idx]}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0, cross_rank_groups=False):
        self.dataset = dataset
        self.batch_size = batch_size  # batch size per gpu
        self.k = k                    # number of repetitions per sample
        self.num_replicas = num_replicas  # total number of gpus
        self.rank = rank              # current gpu rank
        self.seed = seed              # random seed for synchronization
        
        # calculate the number of unique samples needed per iteration
        self.total_samples = self.num_replicas * self.batch_size
        assert self.total_samples % self.k == 0, f"k can not div n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        if not cross_rank_groups and self.batch_size % self.k != 0:
            raise ValueError("f-divergence groups must fit within each rank batch: batch_size must be divisible by k")
        self.m = self.total_samples // self.k  # number of unique samples
        self.epoch=0

    def __iter__(self):
        while True:
            # generate a deterministic random sequence to ensure all gpus are synchronized
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            # print('epoch', self.epoch)
            # randomly select m unique samples
            indices = torch.randperm(len(self.dataset), generator=g)[:self.m].tolist()
            # print(self.rank, 'indices', indices)
            # Keep each prompt group contiguous: the f-divergence loss reshapes
            # each rank batch into groups of k. Shuffle whole groups instead of
            # individual images, so this remains valid with multiple ranks.
            group_order = torch.randperm(len(indices), generator=g).tolist()
            shuffled_samples = [indices[j] for j in group_order for _ in range(self.k)]

            # split samples to each gpu
            per_card_samples = []
            for i in range(self.num_replicas):
                start = i * self.batch_size
                end = start + self.batch_size
                per_card_samples.append(shuffled_samples[start:end])
            # print(self.rank, 'per_card_samples', per_card_samples[self.rank])
            # return the sample indices for the current gpu
            yield per_card_samples[self.rank]
    
    def set_epoch(self, epoch):
        self.epoch = epoch  # used to synchronize random state across epochs

def compute_text_embeddings(prompt, text_encoders, tokenizers, max_sequence_length, device):
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds = encode_prompt(
            text_encoders, tokenizers, prompt, max_sequence_length
        )
        prompt_embeds = prompt_embeds.to(device)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device)
    return prompt_embeds, pooled_prompt_embeds

def set_adapter_and_freeze_params(transformer, adapter_name):
    getattr(transformer, "module", transformer).set_adapter(adapter_name)
    for name, param in transformer.named_parameters():
        if "learner" in name:
            param.requires_grad_(True)
        elif "ref" in name:
            param.requires_grad_(False)

def calculate_zero_std_ratio(prompts, gathered_rewards):
    """
    Calculate the proportion of unique prompts whose reward standard deviation is zero.
    
    Args:
        prompts: List of prompts.
        gathered_rewards: Dictionary containing rewards, must include the key 'ori_avg'.
        
    Returns:
        zero_std_ratio: Proportion of prompts with zero standard deviation.
        prompt_std_devs: Mean standard deviation across all unique prompts.
        all_correct_ratio: Proportion of prompts with zero std and mean reward 1.0.
        all_wrong_ratio: Proportion of prompts with zero std and mean reward 0.0.
    """
    # Convert prompt list to NumPy array
    prompt_array = np.array(prompts)
    
    # Get unique prompts and their group information
    unique_prompts, inverse_indices, counts = np.unique(
        prompt_array, 
        return_inverse=True,
        return_counts=True
    )
    
    # Group rewards for each prompt
    grouped_rewards = gathered_rewards['ori_avg'][np.argsort(inverse_indices)]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)
    
    # Calculate standard deviation for each group
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])
    
    # Calculate mean for each group (Added for checking correctness)
    prompt_means = np.array([np.mean(group) for group in reward_groups])
    
    # Calculate the ratio of zero standard deviation
    zero_std_mask = (prompt_std_devs == 0)
    zero_std_count = np.count_nonzero(zero_std_mask)
    zero_std_ratio = zero_std_count / len(prompt_std_devs)
    
    # Calculate the ratio of all correct (zero std + mean 1.0)
    all_correct_count = np.count_nonzero(zero_std_mask & np.isclose(prompt_means, 1.0))
    all_correct_ratio = all_correct_count / len(prompt_std_devs)
    
    # Calculate the ratio of all wrong (zero std + mean 0.0)
    all_wrong_count = np.count_nonzero(zero_std_mask & np.isclose(prompt_means, 0.0))
    all_wrong_ratio = all_wrong_count / len(prompt_std_devs)
    
    return zero_std_ratio, prompt_std_devs.mean(), all_correct_ratio, all_wrong_ratio
    

def _fdiv_get_attr(config_obj, name, default):
    return getattr(config_obj, name, default) if hasattr(config_obj, name) else default


def _fdiv_get_group_size(config):
    group_size = int(_fdiv_get_attr(config.sample, "num_image_per_prompt", 1))
    if group_size < 2:
        raise ValueError(
            f"f-divergence training requires num_image_per_prompt >= 2, got {group_size}"
        )
    return group_size


def _fdiv_get_model_source(config):
    return str(_fdiv_get_attr(config.train, "f_div_model_source", "train_logprob")).lower()


def _fdiv_uses_trajectory_fm_q(config):
    return _fdiv_get_model_source(config) in {
        "trajectory_fm",
        "traj_fm",
        "sampling_velocity",
        "sampling_velocity_fm",
    }


def _fdiv_safe_probs(probs, eps=1e-8):
    probs = probs.clamp_min(eps)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(eps)


def _fdiv_build_target_distribution(advantages, temperature=1.0, eps=1e-8, logit_clip=None):
    temperature = max(float(temperature), eps)
    centered_advantages = advantages - advantages.mean(dim=-1, keepdim=True)
    logits = centered_advantages / temperature
    if logit_clip is not None and logit_clip > 0:
        logits = logits.clamp(min=-float(logit_clip), max=float(logit_clip))
    return torch.softmax(logits, dim=-1)


def _fdiv_entropy(probs, eps=1e-8):
    probs = _fdiv_safe_probs(probs, eps)
    return -(probs * probs.log()).sum(dim=-1)


def _fdiv_distribution_diagnostics(target_probs, model_probs, eps=1e-8):
    target_probs = _fdiv_safe_probs(target_probs.detach(), eps)
    model_probs = _fdiv_safe_probs(model_probs.detach(), eps)
    mixture = _fdiv_safe_probs(0.5 * (target_probs + model_probs), eps)
    target_entropy = _fdiv_entropy(target_probs, eps)
    model_entropy = _fdiv_entropy(model_probs, eps)
    forward_kl = (target_probs * (target_probs.log() - model_probs.log())).sum(dim=-1)
    reverse_kl = (model_probs * (model_probs.log() - target_probs.log())).sum(dim=-1)
    js = 0.5 * (
        (target_probs * (target_probs.log() - mixture.log())).sum(dim=-1)
        + (model_probs * (model_probs.log() - mixture.log())).sum(dim=-1)
    )
    target_max_prob = target_probs.amax(dim=-1)
    model_max_prob = model_probs.amax(dim=-1)
    return {
        "pq_total_variation": (0.5 * (target_probs - model_probs).abs().sum(dim=-1)).mean(),
        "pq_forward_kl": forward_kl.mean(),
        "pq_reverse_kl": reverse_kl.mean(),
        "pq_js": js.mean(),
        "pq_top1_match": (target_probs.argmax(dim=-1) == model_probs.argmax(dim=-1)).float().mean(),
        "pq_max_prob_gap": (target_max_prob - model_max_prob).abs().mean(),
        "pq_max_prob_ratio": (model_max_prob / target_max_prob.clamp_min(eps)).mean(),
        "pq_entropy_gap": (target_entropy - model_entropy).abs().mean(),
        "pq_entropy_ratio": (model_entropy / target_entropy.clamp_min(eps)).mean(),
    }


def _fdiv_compute_loss(target_probs, model_probs, kind="kl", alpha=0.5, eps=1e-8):
    target_probs = _fdiv_safe_probs(target_probs, eps)
    model_probs = _fdiv_safe_probs(model_probs, eps)
    kind = kind.lower()

    if kind in {"kl", "forward_kl", "ce", "cross_entropy"}:
        return -(target_probs * model_probs.log()).sum(dim=-1).mean()

    if kind in {"reverse_kl", "reverse-kl", "rkl"}:
        # Model-to-target projection. Keep Q in both the expectation weight
        # and log-ratio; detaching either would change the gradient.
        # P is a fixed reward target, constructed from detached advantages.
        return (model_probs * (model_probs.log() - target_probs.log())).sum(dim=-1).mean()

    if kind in {"js", "jsd", "jensen_shannon"}:
        mixture = _fdiv_safe_probs(0.5 * (target_probs + model_probs), eps)
        loss_p = (target_probs * (target_probs.log() - mixture.log())).sum(dim=-1)
        loss_q = (model_probs * (model_probs.log() - mixture.log())).sum(dim=-1)
        return 0.5 * (loss_p + loss_q).mean()

    if kind in {"alpha", "alpha_divergence", "alpha-divergence"}:
        alpha = float(alpha)
        if abs(alpha) < 1e-8 or abs(alpha - 1.0) < 1e-8:
            raise ValueError(f"alpha divergence requires alpha != 0 and alpha != 1, got {alpha}")
        ratio = target_probs / model_probs.clamp_min(eps)
        powered = ratio.pow(1.0 - alpha)
        loss = model_probs * (powered - (1.0 - alpha) * ratio - alpha)
        return (loss.sum(dim=-1) / (alpha * (alpha - 1.0))).mean()

    raise ValueError(f"Unsupported f-divergence kind: {kind}")


def get_sigmas(noise_scheduler, timesteps, accelerator, n_dim=4, dtype=torch.float32):
    sigmas = noise_scheduler.sigmas.to(device=accelerator.device, dtype=dtype)
    schedule_timesteps = noise_scheduler.timesteps.to(accelerator.device)
    timesteps = timesteps.to(accelerator.device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def compute_log_prob_awm(transformer, pipeline, sample, timestep, embeds, pooled_embeds, config, noised_latents, clean_latents, random_noise, weighting='Uniform'):
    if config.train.cfg:
        noise_pred = transformer(
            hidden_states=torch.cat([noised_latents] * 2),
            timestep=torch.cat([timestep.view(-1)*1000] * 2),
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = (
            noise_pred_uncond
            + config.sample.guidance_scale
            * (noise_pred_text - noise_pred_uncond)
        )
    else:
        noise_pred = transformer(
            hidden_states=noised_latents,
            timestep=timestep.view(-1)*1000,
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]

    sigma = timestep

    std_dev_t = torch.sqrt(sigma / (1 - torch.clamp(sigma, 0, 0.99)))*0.7
    model_output = noise_pred.double()
    log_prob = -(model_output - (random_noise.double() - clean_latents.double()))**2
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    if weighting == 't':
        log_prob = log_prob * timestep.view(-1)
    elif weighting == 't**2':
        log_prob = log_prob * timestep.view(-1)**2
    elif weighting == 'Uniform':
        log_prob = log_prob
    elif weighting == 'huber':
        log_prob = -(torch.sqrt(-log_prob + 1e-10) - 1e-5)* timestep.view(-1)
    elif weighting == 'ghuber':
        log_prob = -(torch.pow(-log_prob + 1e-10, config.train.ghuber_power) - torch.pow(torch.tensor(1e-10, device=log_prob.device, dtype=log_prob.dtype), config.train.ghuber_power)) * timestep.view(-1) / config.train.ghuber_power
    else:
        raise ValueError(f"Unknown weighting method: {weighting}")
    return log_prob, model_output, std_dev_t


def _fdiv_resolve_chunking(config, timestep):
    train_batch_size = int(config.train.batch_size)
    train_timesteps = int(config.train.train_timesteps)
    total_rows = timestep.shape[0]
    expected_rows = train_timesteps * train_batch_size
    micro_batch_size = int(_fdiv_get_attr(config.train, "forward_micro_batch_size", 0))
    is_time_batched = total_rows == expected_rows
    if micro_batch_size <= 0 or micro_batch_size >= train_batch_size or not is_time_batched:
        micro_batch_size = train_batch_size
    return train_timesteps, train_batch_size, micro_batch_size, is_time_batched


def _fdiv_slice_time_batch(x, train_timesteps, train_batch_size, start, end):
    return x.reshape(train_timesteps, train_batch_size, *x.shape[1:])[:, start:end].reshape(
        -1, *x.shape[1:]
    )


def _fdiv_slice_embeddings(x, config, train_timesteps, train_batch_size, start, end):
    if config.train.cfg:
        return x.reshape(train_timesteps, 2, train_batch_size, *x.shape[1:])[:, :, start:end].reshape(
            -1, *x.shape[1:]
        )
    return _fdiv_slice_time_batch(x, train_timesteps, train_batch_size, start, end)


def _fdiv_compute_kl_chunk_sum(model_output_a, model_output_b, std_dev_chunk, kl_weight):
    if kl_weight == 'ELBO':
        per_sample = ((model_output_a - model_output_b) ** 2).mean(dim=(1, 2, 3)) / (
            2 * (std_dev_chunk.reshape(std_dev_chunk.shape[0]) ** 2)
        )
    elif kl_weight == 'Uniform':
        per_sample = ((model_output_a - model_output_b) ** 2).mean(dim=(1, 2, 3))
    else:
        raise ValueError(f"Unknown kl_weight: {kl_weight}")
    return per_sample.sum()


def compute_log_prob_awm_chunked(
    transformer,
    pipeline,
    sample,
    timestep,
    embeds,
    pooled_embeds,
    config,
    noised_latents,
    clean_latents,
    random_noise,
    weighting='Uniform',
    return_aux=False,
):
    """
    Chunked helper used for no-grad log-prob collection. When `return_aux=False`
    it avoids concatenating model outputs that the caller will discard anyway.
    """
    train_timesteps, train_batch_size, micro_batch_size, is_time_batched = _fdiv_resolve_chunking(
        config, timestep
    )
    if micro_batch_size >= train_batch_size or not is_time_batched:
        log_prob, model_output, std_dev_t = compute_log_prob_awm(
            transformer,
            pipeline,
            sample,
            timestep,
            embeds,
            pooled_embeds,
            config,
            noised_latents,
            clean_latents,
            random_noise,
            weighting=weighting,
        )
        if return_aux:
            return log_prob, model_output, std_dev_t
        return log_prob

    log_prob_chunks = []
    model_output_chunks = [] if return_aux else None
    std_dev_chunks = [] if return_aux else None

    for start in range(0, train_batch_size, micro_batch_size):
        end = min(start + micro_batch_size, train_batch_size)
        timestep_chunk = _fdiv_slice_time_batch(timestep, train_timesteps, train_batch_size, start, end)
        noised_latents_chunk = _fdiv_slice_time_batch(
            noised_latents, train_timesteps, train_batch_size, start, end
        )
        clean_latents_chunk = _fdiv_slice_time_batch(
            clean_latents, train_timesteps, train_batch_size, start, end
        )
        random_noise_chunk = _fdiv_slice_time_batch(
            random_noise, train_timesteps, train_batch_size, start, end
        )
        embeds_chunk = _fdiv_slice_embeddings(
            embeds, config, train_timesteps, train_batch_size, start, end
        )
        pooled_embeds_chunk = _fdiv_slice_embeddings(
            pooled_embeds, config, train_timesteps, train_batch_size, start, end
        )

        log_prob_chunk, model_output_chunk, std_dev_chunk = compute_log_prob_awm(
            transformer,
            pipeline,
            sample,
            timestep_chunk,
            embeds_chunk,
            pooled_embeds_chunk,
            config,
            noised_latents_chunk,
            clean_latents_chunk,
            random_noise_chunk,
            weighting=weighting,
        )

        chunk_size = end - start
        log_prob_chunks.append(log_prob_chunk.reshape(train_timesteps, chunk_size))
        if return_aux:
            model_output_chunks.append(
                model_output_chunk.reshape(train_timesteps, chunk_size, *model_output_chunk.shape[1:])
            )
            std_dev_chunks.append(
                std_dev_chunk.reshape(train_timesteps, chunk_size, *std_dev_chunk.shape[1:])
            )

    log_prob = torch.cat(log_prob_chunks, dim=1).reshape(-1)
    if not return_aux:
        return log_prob

    model_output = torch.cat(model_output_chunks, dim=1).reshape(-1, *model_output_chunks[0].shape[2:])
    std_dev_t = torch.cat(std_dev_chunks, dim=1).reshape(-1, *std_dev_chunks[0].shape[2:])
    return log_prob, model_output, std_dev_t


def _fdiv_compute_policy_terms(
    log_prob,
    old_log_probs,
    advantages,
    config,
    force_uniform_model_distribution=False,
    external_model_scores=None,
    distribution_batch_size=None,
):
    advantages = torch.clamp(
        advantages,
        -config.train.adv_clip_max,
        config.train.adv_clip_max,
    )
    if config.train.advantage_max is not None:
        advantages = advantages / config.train.adv_clip_max * config.train.advantage_max

    group_size = _fdiv_get_group_size(config)
    train_timesteps = int(config.train.train_timesteps)
    train_batch_size = int(config.train.batch_size if distribution_batch_size is None else distribution_batch_size)
    if advantages.shape[0] != train_batch_size:
        raise ValueError(
            f"Expected advantages batch size {train_batch_size}, got {advantages.shape[0]}"
        )
    if train_batch_size % group_size != 0:
        raise ValueError(
            f"Batch size {train_batch_size} must be divisible by num_image_per_prompt {group_size}"
        )

    f_div_kind = str(_fdiv_get_attr(config.train, "f_div_kind", "kl")).lower()
    f_div_alpha = float(_fdiv_get_attr(config.train, "f_div_alpha", 0.5))
    f_div_target_temperature = float(
        _fdiv_get_attr(config.train, "f_div_target_temperature", 1.0)
    )
    f_div_model_temperature = float(
        _fdiv_get_attr(config.train, "f_div_model_temperature", 1.0)
    )
    f_div_eps = float(_fdiv_get_attr(config.train, "f_div_eps", 1e-8))
    f_div_model_temperature = max(f_div_model_temperature, f_div_eps)
    f_div_baseline = str(_fdiv_get_attr(config.train, "f_div_baseline", "old")).lower()
    f_div_target_logit_clip = float(
        _fdiv_get_attr(config.train, "f_div_target_logit_clip", 8.0)
    )
    f_div_model_logit_clip = float(
        _fdiv_get_attr(config.train, "f_div_model_logit_clip", 16.0)
    )
    f_div_zero_signal_mask_enabled = bool(
        _fdiv_get_attr(config.train, "f_div_zero_signal_mask", True)
    )

    grouped_advantages = advantages.reshape(-1, group_size)
    target_distribution = _fdiv_build_target_distribution(
        grouped_advantages,
        temperature=f_div_target_temperature,
        eps=f_div_eps,
        logit_clip=f_div_target_logit_clip,
    )

    f_div_model_source = _fdiv_get_model_source(config)

    if external_model_scores is not None:
        external_model_scores = external_model_scores.to(
            device=advantages.device, dtype=advantages.dtype
        )
        if external_model_scores.shape[0] != train_batch_size:
            raise ValueError(
                f"Expected external model scores batch size {train_batch_size}, "
                f"got {external_model_scores.shape[0]}"
            )
        grouped_scores = external_model_scores.reshape(-1, group_size).detach()
        score_normalization = str(
            _fdiv_get_attr(config.train, "f_div_trajectory_score_normalization", "zscore")
        ).lower()
        if score_normalization in {"none", "raw"}:
            normalized_scores = grouped_scores
        elif score_normalization in {"center", "mean"}:
            normalized_scores = grouped_scores - grouped_scores.mean(dim=-1, keepdim=True)
        elif score_normalization in {"zscore", "standardize", "standardized"}:
            centered_scores = grouped_scores - grouped_scores.mean(dim=-1, keepdim=True)
            score_std = grouped_scores.std(dim=-1, keepdim=True, unbiased=False)
            normalized_scores = centered_scores / score_std.clamp_min(f_div_eps)
        else:
            raise ValueError(
                f"Unsupported f_div_trajectory_score_normalization: {score_normalization}"
            )

        trajectory_score_clip = float(
            _fdiv_get_attr(config.train, "f_div_trajectory_score_clip", 4.0)
        )
        if trajectory_score_clip > 0:
            normalized_scores = normalized_scores.clamp(
                min=-trajectory_score_clip, max=trajectory_score_clip
            )

        trajectory_q_power = float(
            _fdiv_get_attr(config.train, "f_div_trajectory_q_power", 1.0)
        )
        trajectory_q_power = min(1.0, max(0.0, trajectory_q_power))

        # Build a detached prior offset q^gamma while taking gradients through
        # a zero-initialized local model-logit coordinate. This makes
        # trajectory_q_power=0 equivalent to the uniform-Q local update instead
        # of zeroing the policy gradient.
        grouped_log_probs_leaf = torch.zeros_like(normalized_scores, requires_grad=True)
        grouped_prior_logits = (
            normalized_scores.detach() * trajectory_q_power / f_div_model_temperature
        )
        grouped_logits = grouped_prior_logits + grouped_log_probs_leaf / f_div_model_temperature
        if f_div_model_logit_clip > 0:
            grouped_logits = grouped_logits.clamp(
                min=-f_div_model_logit_clip, max=f_div_model_logit_clip
            )
        soft_model_distribution = torch.softmax(grouped_logits, dim=-1)
        trajectory_q_rho = float(
            _fdiv_get_attr(config.train, "f_div_trajectory_q_rho", 1.0)
        )
        trajectory_q_rho = min(1.0, max(0.0, trajectory_q_rho))
        if trajectory_q_rho < 1.0:
            uniform_distribution = torch.full_like(
                soft_model_distribution, 1.0 / float(group_size)
            )
            model_distribution = (
                (1.0 - trajectory_q_rho) * uniform_distribution
                + trajectory_q_rho * soft_model_distribution
            )
        else:
            model_distribution = soft_model_distribution

        # Prior-aware tilted target for the sampling-time probability proxy:
        # P* ∝ q_b^rho exp(A / tau_p). Detach q_b^rho so the target remains
        # fixed while the local f-divergence gradient is taken through Q.
        target_logits = (
            grouped_advantages - grouped_advantages.mean(dim=-1, keepdim=True)
        ) / f_div_target_temperature
        if f_div_target_logit_clip > 0:
            target_logits = target_logits.clamp(
                min=-f_div_target_logit_clip, max=f_div_target_logit_clip
            )
        prior_distribution = model_distribution.detach().clamp_min(f_div_eps)
        target_distribution = torch.softmax(
            prior_distribution.log() + target_logits,
            dim=-1,
        )

        policy_loss = _fdiv_compute_loss(
            target_distribution,
            model_distribution,
            kind=f_div_kind,
            alpha=f_div_alpha,
            eps=f_div_eps,
        )
        policy_grad_grouped = torch.autograd.grad(policy_loss, grouped_log_probs_leaf)[0].detach()

        zero_signal_groups = (grouped_advantages.abs().sum(dim=-1) <= f_div_eps)
        if f_div_zero_signal_mask_enabled and zero_signal_groups.any():
            keep = (~zero_signal_groups).to(policy_grad_grouped.dtype).unsqueeze(-1)
            policy_grad_grouped = policy_grad_grouped * keep

        policy_grad_time = (
            policy_grad_grouped.reshape(1, train_batch_size).expand(train_timesteps, -1)
            / train_timesteps
        )
        ratio = torch.ones(train_batch_size, device=advantages.device, dtype=advantages.dtype)
        zero_scalar = torch.zeros((), device=advantages.device, dtype=advantages.dtype)
        if f_div_kind in {"reverse_kl", "reverse-kl", "rkl"}:
            # Undo the group-mean factor to report the actual per-group
            # score coefficient, including trajectory mixing and masking.
            effective_w_max = (
                policy_grad_grouped.abs().amax(dim=-1).mean()
                * policy_grad_grouped.shape[0]
            )
        else:
            effective_w_max = (
                (target_distribution - model_distribution.detach()).abs().amax(dim=-1).mean()
                / f_div_model_temperature
            )
        return {
            "policy_loss": policy_loss.detach(),
            "policy_grad_time": policy_grad_time,
            "ratio": ratio,
            "target_distribution": target_distribution.detach(),
            "model_distribution": model_distribution.detach(),
            "target_entropy": _fdiv_entropy(target_distribution, f_div_eps).mean().detach(),
            "model_entropy": _fdiv_entropy(model_distribution.detach(), f_div_eps).mean().detach(),
            "target_max_prob": target_distribution.amax(dim=-1).mean().detach(),
            "model_max_prob": model_distribution.detach().amax(dim=-1).mean().detach(),
            "effective_w_max": effective_w_max.detach(),
            "log_ratio_abs_mean": zero_scalar,
            "behavior_log_ratio_abs_mean": normalized_scores.abs().mean().detach(),
            "zero_signal_group_ratio": zero_signal_groups.float().mean().detach(),
            "fast_uniform_q": torch.zeros((), device=advantages.device, dtype=advantages.dtype),
            "trajectory_q_enabled": torch.ones((), device=advantages.device, dtype=advantages.dtype),
            "trajectory_q_rho": torch.tensor(trajectory_q_rho, device=advantages.device, dtype=advantages.dtype),
            "trajectory_q_power": torch.tensor(trajectory_q_power, device=advantages.device, dtype=advantages.dtype),
            "trajectory_q_score_abs_mean": grouped_scores.abs().mean().detach(),
            "trajectory_q_score_std": grouped_scores.std(unbiased=False).detach(),
            "f_div_kind": f_div_kind,
            "f_div_baseline": f_div_baseline,
            "f_div_model_source": f_div_model_source,
        }

    if force_uniform_model_distribution:
        # On-policy + old baseline gives log_prob == old_log_prob at the
        # pre-update point, hence Q is exactly uniform. Build the same local
        # f-divergence gradient without the extra no-grad policy forward.
        # Match the legacy train-logprob dtype. `compute_log_prob_awm` casts
        # its model score to float64 before the distribution coefficient is
        # computed; keeping this local coordinate in float64 preserves the
        # legacy coefficient without restoring the redundant SD3 forward.
        grouped_log_probs_leaf = torch.zeros_like(
            target_distribution,
            dtype=torch.float64,
            requires_grad=True,
        )
        grouped_logits = grouped_log_probs_leaf / f_div_model_temperature
        if f_div_model_logit_clip > 0:
            grouped_logits = grouped_logits.clamp(
                min=-f_div_model_logit_clip, max=f_div_model_logit_clip
            )
        model_distribution = torch.softmax(grouped_logits, dim=-1)
        policy_loss = _fdiv_compute_loss(
            target_distribution,
            model_distribution,
            kind=f_div_kind,
            alpha=f_div_alpha,
            eps=f_div_eps,
        )
        policy_grad_grouped = torch.autograd.grad(policy_loss, grouped_log_probs_leaf)[0].detach()

        zero_signal_groups = (grouped_advantages.abs().sum(dim=-1) <= f_div_eps)
        if f_div_zero_signal_mask_enabled and zero_signal_groups.any():
            keep = (~zero_signal_groups).to(policy_grad_grouped.dtype).unsqueeze(-1)
            policy_grad_grouped = policy_grad_grouped * keep

        policy_grad_time = (
            policy_grad_grouped.reshape(1, train_batch_size).expand(train_timesteps, -1)
            / train_timesteps
        )
        ratio = torch.ones(train_batch_size, device=advantages.device, dtype=advantages.dtype)
        zero_scalar = torch.zeros((), device=advantages.device, dtype=advantages.dtype)
        if f_div_kind in {"reverse_kl", "reverse-kl", "rkl"}:
            # Undo the group-mean factor to report the actual per-group
            # score coefficient, including trajectory mixing and masking.
            effective_w_max = (
                policy_grad_grouped.abs().amax(dim=-1).mean()
                * policy_grad_grouped.shape[0]
            )
        else:
            effective_w_max = (
                (target_distribution - model_distribution.detach()).abs().amax(dim=-1).mean()
                / f_div_model_temperature
            )
        return {
            "policy_loss": policy_loss.detach(),
            "policy_grad_time": policy_grad_time,
            "ratio": ratio,
            "target_distribution": target_distribution.detach(),
            "model_distribution": model_distribution.detach(),
            "target_entropy": _fdiv_entropy(target_distribution, f_div_eps).mean().detach(),
            "model_entropy": _fdiv_entropy(model_distribution.detach(), f_div_eps).mean().detach(),
            "target_max_prob": target_distribution.amax(dim=-1).mean().detach(),
            "model_max_prob": model_distribution.detach().amax(dim=-1).mean().detach(),
            "effective_w_max": effective_w_max.detach(),
            "log_ratio_abs_mean": zero_scalar,
            "behavior_log_ratio_abs_mean": zero_scalar,
            "zero_signal_group_ratio": zero_signal_groups.float().mean().detach(),
            "fast_uniform_q": torch.ones((), device=advantages.device, dtype=advantages.dtype),
            "trajectory_q_enabled": zero_scalar,
            "trajectory_q_rho": zero_scalar,
            "trajectory_q_power": zero_scalar,
            "trajectory_q_score_abs_mean": zero_scalar,
            "trajectory_q_score_std": zero_scalar,
            "f_div_kind": f_div_kind,
            "f_div_baseline": f_div_baseline,
            "f_div_model_source": f_div_model_source,
        }

    if log_prob is None or old_log_probs is None:
        raise ValueError(
            "log_prob and old_log_probs are required unless "
            "force_uniform_model_distribution=True."
        )

    grouped_log_probs = log_prob.reshape(train_timesteps, train_batch_size).mean(dim=0).reshape(-1, group_size)
    grouped_old_log_probs = old_log_probs.mean(dim=0).reshape(-1, group_size).detach()

    grouped_log_probs_leaf = grouped_log_probs.detach().clone().requires_grad_(True)
    if f_div_baseline in {"old", "old_log_probs"}:
        # On-policy: this collapses Q to uniform, which is empirically the
        # most stable choice. The effective gradient becomes (1/K - P_i)/tau_m,
        # i.e. a saturating-AWM weight that depends only on the advantage.
        # Off-policy: this is the proper behavior-normalized log-ratio Q.
        baseline = grouped_old_log_probs
    elif f_div_baseline == "group_mean":
        # Behavior reference = within-group ELBO mean. Mathematically cleaner
        # but creates a cold-start gradient where Q's "model preferred"
        # candidates fight P's "reward preferred" candidates before the
        # reward signal has shaped the model. Don't use under on-policy
        # without a warm start.
        baseline = grouped_log_probs_leaf.mean(dim=-1, keepdim=True).detach()
    else:
        raise ValueError(
            f"Unsupported f_div_baseline: {f_div_baseline}. "
            f"Use 'old' or 'group_mean'."
        )

    grouped_logits = (grouped_log_probs_leaf - baseline) / f_div_model_temperature
    if f_div_model_logit_clip > 0:
        grouped_logits = grouped_logits.clamp(
            min=-f_div_model_logit_clip, max=f_div_model_logit_clip
        )
    model_distribution = torch.softmax(grouped_logits, dim=-1)
    policy_loss = _fdiv_compute_loss(
        target_distribution,
        model_distribution,
        kind=f_div_kind,
        alpha=f_div_alpha,
        eps=f_div_eps,
    )
    policy_grad_grouped = torch.autograd.grad(policy_loss, grouped_log_probs_leaf)[0].detach()

    # Mask out groups whose advantages are all zero (i.e. zero-std prompt
    # groups). After saturation these contribute pure noise, since the
    # advantage signal is identically zero but the f-div gradient is not.
    zero_signal_groups = (grouped_advantages.abs().sum(dim=-1) <= f_div_eps)
    if f_div_zero_signal_mask_enabled and zero_signal_groups.any():
        keep = (~zero_signal_groups).to(policy_grad_grouped.dtype).unsqueeze(-1)
        policy_grad_grouped = policy_grad_grouped * keep

    policy_grad_time = (
        policy_grad_grouped.reshape(1, train_batch_size).expand(train_timesteps, -1) / train_timesteps
    )

    ratio = torch.exp((grouped_log_probs.detach() - grouped_old_log_probs).reshape(-1))

    log_ratio_abs_mean = (
        (grouped_log_probs.detach() - grouped_old_log_probs).abs().mean()
    )
    behavior_log_ratio_abs_mean = (
        (grouped_log_probs_leaf.detach() - baseline).abs().mean()
    )
    if f_div_kind in {"reverse_kl", "reverse-kl", "rkl"}:
        # Undo the group-mean factor to report the actual per-group
        # score coefficient, including trajectory mixing and masking.
        effective_w_max = (
            policy_grad_grouped.abs().amax(dim=-1).mean()
            * policy_grad_grouped.shape[0]
        )
    else:
        effective_w_max = (
            (target_distribution - model_distribution.detach()).abs().amax(dim=-1).mean()
            / f_div_model_temperature
        )

    return {
        "policy_loss": policy_loss.detach(),
        "policy_grad_time": policy_grad_time,
        "ratio": ratio,
        "target_distribution": target_distribution.detach(),
        "model_distribution": model_distribution.detach(),
        "target_entropy": _fdiv_entropy(target_distribution, f_div_eps).mean().detach(),
        "model_entropy": _fdiv_entropy(model_distribution.detach(), f_div_eps).mean().detach(),
        "target_max_prob": target_distribution.amax(dim=-1).mean().detach(),
        "model_max_prob": model_distribution.detach().amax(dim=-1).mean().detach(),
        "effective_w_max": effective_w_max.detach(),
        "log_ratio_abs_mean": log_ratio_abs_mean.detach(),
        "behavior_log_ratio_abs_mean": behavior_log_ratio_abs_mean.detach(),
        "zero_signal_group_ratio": zero_signal_groups.float().mean().detach(),
        "fast_uniform_q": torch.zeros((), device=advantages.device, dtype=advantages.dtype),
        "trajectory_q_enabled": torch.zeros((), device=advantages.device, dtype=advantages.dtype),
        "trajectory_q_rho": torch.zeros((), device=advantages.device, dtype=advantages.dtype),
        "trajectory_q_power": torch.zeros((), device=advantages.device, dtype=advantages.dtype),
        "trajectory_q_score_abs_mean": torch.zeros((), device=advantages.device, dtype=advantages.dtype),
        "trajectory_q_score_std": torch.zeros((), device=advantages.device, dtype=advantages.dtype),
        "f_div_kind": f_div_kind,
        "f_div_baseline": f_div_baseline,
        "f_div_model_source": f_div_model_source,
    }

def logit_normal_shifted_sampler(shape, m=0.0, s=1.0, shift=3.0, device='cpu'):
    """
    Args:
        shape (torch.Size or tuple): The shape of the output tensor.
        m (float): The mean (location parameter) of the normal distribution.
        s (float): The standard deviation (scale parameter) of the normal distribution.
        shift (float): The shift parameter of the Logit-Normal distribution.
        device (str): The device to create the tensor on ('cpu' or 'cuda').

    Returns:
        torch.Tensor: A tensor with values sampled from the Logit-Normal distribution, where the values are in the range (0, 1).
    """
    u_standard = torch.randn(shape, device=device)
    
    u = u_standard * s + m

    t = torch.sigmoid(u)
    
    t = shift * t / (1 + (shift - 1) * t)

    return t
    

def _tb_add_image_from_chw(tb_writer: SummaryWriter, tag: str, image_chw: Any, step: int):
    """Use uint8 CHW images so TensorBoard and SwanLab share the same range."""
    if isinstance(image_chw, torch.Tensor):
        image_chw = image_chw.detach().cpu()
        if image_chw.is_floating_point():
            image_chw = image_chw.float()
        arr = image_chw.numpy()
    else:
        arr = np.asarray(image_chw)
    if arr.ndim != 3:
        raise ValueError(f"Expected CHW image, got shape={arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0
    else:
        arr = np.clip(arr, 0, 255)
    tb_writer.add_image(tag, arr.astype(np.uint8), global_step=step, dataformats="CHW")


def _tb_log_metrics(
    accelerator: Accelerator,
    tb_writer: Optional[SummaryWriter],
    data: dict,
    step: Optional[int] = None,
):
    """
    Unified logger (offline):
    - accelerator.log: 保持你原来的本地统计逻辑
    - TensorBoard: 仅主进程写入 event 文件
    """
    accelerator.log(data, step=step)
    if tb_writer is None:
        return

    # TensorBoard expects scalars; ignore non-numeric entries here.
    for k, v in data.items():
        if isinstance(v, (int, float, np.number)):
            tb_writer.add_scalar(k, float(v), global_step=step if step is not None else 0)
        elif isinstance(v, torch.Tensor) and v.numel() == 1:
            tb_writer.add_scalar(k, float(v.detach().cpu().item()), global_step=step if step is not None else 0)


def eval(
    pipeline,
    test_dataloader,
    text_encoders,
    tokenizers,
    config,
    accelerator,
    global_step,
    reward_fn,
    executor,
    autocast,
    ema,
    transformer_trainable_parameters,
    tb_writer: Optional[SummaryWriter] = None,
):
    gather_eval_rewards = (
        accelerator.gather_for_metrics
        if config.get("eval_remove_padding", False) else accelerator.gather
    )
    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings([""], text_encoders, tokenizers, max_sequence_length=128, device=accelerator.device)

    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.test_batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.test_batch_size, 1)

    # test_dataloader = itertools.islice(test_dataloader, 2)
    all_rewards = defaultdict(list)
    # all_rewards_large = defaultdict(list)  # large eval 已注释
    for test_batch in tqdm(
            test_dataloader,
            desc="Eval non-EMA: ",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
        prompts, prompt_metadata = test_batch
        prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
            prompts, 
            text_encoders, 
            tokenizers, 
            max_sequence_length=128, 
            device=accelerator.device
        )
        # the last batch may not have batch_size samples
        if len(prompt_embeds)<len(sample_neg_prompt_embeds):
            sample_neg_prompt_embeds = sample_neg_prompt_embeds[:len(prompt_embeds)]
            sample_neg_pooled_prompt_embeds = sample_neg_pooled_prompt_embeds[:len(prompt_embeds)]
        with autocast():
            with torch.no_grad():
                images, latents = pipeline_with_logprob(
                    pipeline,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    negative_prompt_embeds=sample_neg_prompt_embeds,
                    negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds,
                    num_inference_steps=config.sample.eval_num_steps,
                    guidance_scale=config.sample.guidance_scale,
                    output_type="pt",
                    return_dict=False,
                    height=config.resolution,
                    width=config.resolution, 
                    determistic=True,
                )

                # # Large resolution evaluation (已注释，原版无此功能)
                # images_large, latents_large = pipeline_with_logprob(
                #     pipeline,
                #     prompt_embeds=prompt_embeds,
                #     pooled_prompt_embeds=pooled_prompt_embeds,
                #     negative_prompt_embeds=sample_neg_prompt_embeds,
                #     negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds,
                #     num_inference_steps=config.sample.eval_num_steps,
                #     guidance_scale=config.sample.guidance_scale,
                #     output_type="pt",
                #     return_dict=False,
                #     height=config.resolution * 2,
                #     width=config.resolution * 2, 
                #     determistic=True,
                # )

        rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=False)
        # rewards_large = executor.submit(reward_fn, images_large, prompts, prompt_metadata, only_strict=False)  # large eval 已注释
        # yield to to make sure reward computation starts
        time.sleep(0)
        rewards, reward_metadata = rewards.result()
        # rewards_large, reward_metadata_large = rewards_large.result()  # large eval 已注释
        for key, value in rewards.items():
            rewards_gather = gather_eval_rewards(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
            all_rewards[key].append(rewards_gather)
        # for key, value in rewards_large.items():  # large eval 已注释
        #     rewards_gather = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
        #     all_rewards_large[key].append(rewards_gather)
    last_batch_images_gather = accelerator.gather(torch.as_tensor(images, device=accelerator.device)).cpu().numpy()
    # last_batch_images_gather_large = accelerator.gather(torch.as_tensor(images_large, device=accelerator.device)).cpu().numpy()  # large eval 已注释
    last_batch_prompt_ids = tokenizers[0](
        prompts,
        padding="max_length",
        max_length=256,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(accelerator.device)
    last_batch_prompt_ids_gather = accelerator.gather(last_batch_prompt_ids).cpu().numpy()
    last_batch_prompts_gather = pipeline.tokenizer.batch_decode(
        last_batch_prompt_ids_gather, skip_special_tokens=True
    )
    last_batch_rewards_gather = {}
    # last_batch_rewards_gather_large = {}  # large eval 已注释
    for key, value in rewards.items():
        last_batch_rewards_gather[key] = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
    # for key, value in rewards_large.items():  # large eval 已注释
    #     last_batch_rewards_gather_large[key] = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
    all_rewards = {key: np.concatenate(value) for key, value in all_rewards.items()}
    if config.get("eval_remove_padding", False):
        assert all(len(v) == len(test_dataloader.dataset) for v in all_rewards.values()), "Evaluation padding was not removed correctly"
    # all_rewards_large = {key: np.concatenate(value) for key, value in all_rewards_large.items()}  # large eval 已注释
    if accelerator.is_main_process:
        num_samples = min(15, len(last_batch_images_gather))
        sample_indices = range(num_samples)
        sampled_prompts = [last_batch_prompts_gather[index] for index in sample_indices]
        sampled_rewards = [
            {k: last_batch_rewards_gather[k][index] for k in last_batch_rewards_gather}
            for index in sample_indices
        ]
        for key, value in all_rewards.items():
            print(key, value.shape)

        # scalars
        _tb_log_metrics(
            accelerator,
            tb_writer,
            {f"eval_reward_non_ema_{key}": float(np.mean(value[value != -10])) for key, value in all_rewards.items()},
            step=global_step,
        )
        # _tb_log_metrics(  # large eval 已注释
        #     accelerator,
        #     tb_writer,
        #     {f"eval_reward_non_ema_large_{key}": float(np.mean(value[value != -10])) for key, value in all_rewards_large.items()},
        #     step=global_step,
        # )

        # images + captions
        if tb_writer is not None:
            for idx, (index, prompt, reward) in enumerate(zip(sample_indices, sampled_prompts, sampled_rewards)):
                caption = f"{prompt:.1000} | " + " | ".join(
                    f"{k}: {float(v):.2f}" for k, v in reward.items() if v != -10
                )
                _tb_add_image_from_chw(tb_writer, f"eval/non_ema/image_{idx}", last_batch_images_gather[index], global_step)
                tb_writer.add_text(f"eval/non_ema/caption_{idx}", caption, global_step=global_step)
                # _tb_add_image_from_chw(tb_writer, f"eval/non_ema/image_large_{idx}", last_batch_images_gather_large[index], global_step)  # large eval 已注释
                # tb_writer.add_text(f"eval/non_ema/caption_large_{idx}", caption, global_step=global_step)  # large eval 已注释

    if config.train.ema:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

        neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings([""], text_encoders, tokenizers, max_sequence_length=128, device=accelerator.device)

        sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.test_batch_size, 1, 1)
        sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.test_batch_size, 1)

        # test_dataloader = itertools.islice(test_dataloader, 2)
        all_rewards = defaultdict(list)
        # all_rewards_large = defaultdict(list)  # large eval 已注释
        for test_batch in tqdm(
                test_dataloader,
                desc="Eval EMA: ",
                disable=not accelerator.is_local_main_process,
                position=0,
            ):
            prompts, prompt_metadata = test_batch
            prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
                prompts, 
                text_encoders, 
                tokenizers, 
                max_sequence_length=128, 
                device=accelerator.device
            )
            # the last batch may not have batch_size samples
            if len(prompt_embeds)<len(sample_neg_prompt_embeds):
                sample_neg_prompt_embeds = sample_neg_prompt_embeds[:len(prompt_embeds)]
                sample_neg_pooled_prompt_embeds = sample_neg_pooled_prompt_embeds[:len(prompt_embeds)]

            # Original resolution evaluation
            with autocast():
                with torch.no_grad():
                    images, latents = pipeline_with_logprob(
                        pipeline,
                        prompt_embeds=prompt_embeds,
                        pooled_prompt_embeds=pooled_prompt_embeds,
                        negative_prompt_embeds=sample_neg_prompt_embeds,
                        negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds,
                        num_inference_steps=config.sample.eval_num_steps,
                        guidance_scale=config.sample.guidance_scale,
                        output_type="pt",
                        return_dict=False,
                        height=config.resolution,
                        width=config.resolution, 
                        determistic=True,
                    )

                    # # Large resolution evaluation (已注释，原版无此功能)
                    # images_large, latents_large = pipeline_with_logprob(
                    #     pipeline,
                    #     prompt_embeds=prompt_embeds,
                    #     pooled_prompt_embeds=pooled_prompt_embeds,
                    #     negative_prompt_embeds=sample_neg_prompt_embeds,
                    #     negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds,
                    #     num_inference_steps=config.sample.eval_num_steps,
                    #     guidance_scale=config.sample.guidance_scale,
                    #     output_type="pt",
                    #     return_dict=False,
                    #     height=config.resolution * 2,
                    #     width=config.resolution * 2, 
                    #     determistic=True,
                    # )

            rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=False)
            # rewards_large = executor.submit(reward_fn, images_large, prompts, prompt_metadata, only_strict=False)  # large eval 已注释

            # yield to to make sure reward computation starts
            time.sleep(0)
            rewards, reward_metadata = rewards.result()
            # rewards_large, reward_metadata_large = rewards_large.result()  # large eval 已注释

            for key, value in rewards.items():
                rewards_gather = gather_eval_rewards(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
                all_rewards[key].append(rewards_gather)
            
            # for key, value in rewards_large.items():  # large eval 已注释
            #     rewards_gather = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
            #     all_rewards_large[key].append(rewards_gather)
        
        last_batch_images_gather = accelerator.gather(torch.as_tensor(images, device=accelerator.device)).cpu().numpy()
        # last_batch_images_gather_large = accelerator.gather(torch.as_tensor(images_large, device=accelerator.device)).cpu().numpy()  # large eval 已注释
        last_batch_prompt_ids = tokenizers[0](
            prompts,
            padding="max_length",
            max_length=256,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(accelerator.device)
        last_batch_prompt_ids_gather = accelerator.gather(last_batch_prompt_ids).cpu().numpy()
        last_batch_prompts_gather = pipeline.tokenizer.batch_decode(
            last_batch_prompt_ids_gather, skip_special_tokens=True
        )
        last_batch_rewards_gather = {}
        # last_batch_rewards_gather_large = {}  # large eval 已注释
        for key, value in rewards.items():
            last_batch_rewards_gather[key] = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
        # for key, value in rewards_large.items():  # large eval 已注释
        #     last_batch_rewards_gather_large[key] = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()

        all_rewards = {key: np.concatenate(value) for key, value in all_rewards.items()}
        if config.get("eval_remove_padding", False):
            assert all(len(v) == len(test_dataloader.dataset) for v in all_rewards.values()), "Evaluation padding was not removed correctly"
        # all_rewards_large = {key: np.concatenate(value) for key, value in all_rewards_large.items()}  # large eval 已注释
        if accelerator.is_main_process:
            num_samples = min(15, len(last_batch_images_gather))
            sample_indices = range(num_samples)
            sampled_prompts = [last_batch_prompts_gather[index] for index in sample_indices]
            sampled_rewards = [
                {k: last_batch_rewards_gather[k][index] for k in last_batch_rewards_gather}
                for index in sample_indices
            ]
            for key, value in all_rewards.items():
                print(key, value.shape)

            # scalars
            _tb_log_metrics(
                accelerator,
                tb_writer,
                {f"eval_reward_ema_{key}": float(np.mean(value[value != -10])) for key, value in all_rewards.items()},
                step=global_step,
            )
            # _tb_log_metrics(  # large eval 已注释
            #     accelerator,
            #     tb_writer,
            #     {f"eval_reward_ema_large_{key}": float(np.mean(value[value != -10])) for key, value in all_rewards_large.items()},
            #     step=global_step,
            # )
            # images + captions
            if tb_writer is not None:
                for idx, (index, prompt, reward) in enumerate(zip(sample_indices, sampled_prompts, sampled_rewards)):
                    caption = f"{prompt:.1000} | " + " | ".join(
                        f"{k}: {float(v):.2f}" for k, v in reward.items() if v != -10
                    )
                    _tb_add_image_from_chw(tb_writer, f"eval/ema/image_{idx}", last_batch_images_gather[index], global_step)
                    # _tb_add_image_from_chw(tb_writer, f"eval/ema/image_large_{idx}", last_batch_images_gather_large[index], global_step)  # large eval 已注释
                    tb_writer.add_text(f"eval/ema/caption_{idx}", caption, global_step=global_step)

        ema.copy_temp_to(transformer_trainable_parameters)

def unwrap_model(model, accelerator):
    model = accelerator.unwrap_model(model)
    model = model._orig_mod if is_compiled_module(model) else model
    return model


_LORA_ADAPTER_PATTERNS = [
    # Common PEFT naming:
    #   ...lora_A.default.weight / ...lora_B.ema.weight
    re.compile(r"\.lora_[AB]\.(?P<adapter>[^.]+)\."),
    # Some implementations use lora_up/lora_down or similar
    re.compile(r"\.lora_(?:up|down)\.(?P<adapter>[^.]+)\."),
]

_LAYER_ID_PATTERNS = [
    # Common transformer block naming conventions across diffusers/transformers
    re.compile(r"\btransformer_blocks\.(?P<idx>\d+)\b"),
    re.compile(r"\bblocks\.(?P<idx>\d+)\b"),
    re.compile(r"\blayers\.(?P<idx>\d+)\b"),
    re.compile(r"\bh\.(?P<idx>\d+)\b"),
]


def _extract_lora_adapter_name(param_name: str) -> str:
    for pat in _LORA_ADAPTER_PATTERNS:
        m = pat.search(param_name)
        if m:
            return m.group("adapter")
    # Fallback: assume default if we can't parse (keeps logging working).
    return "default"


def _extract_layer_id(param_name: str) -> str:
    for pat in _LAYER_ID_PATTERNS:
        m = pat.search(param_name)
        if m:
            return m.group("idx")
    return "unknown"

def _extract_layer_idx(name: str) -> Optional[int]:
    """从 module/param 名字中解析层号；无法解析则返回 None。"""
    idx_str = _extract_layer_id(name)
    if idx_str == "unknown":
        return None
    try:
        return int(idx_str)
    except Exception:
        return None


def _build_lora_target_modules_first_n_layers(
    model: torch.nn.Module,
    target_suffixes: list[str],
    first_n_layers: int,
) -> list[str]:
    """
    将 LoRA 仅注入到“前 first_n_layers 层”里，返回 PEFT 可用的 target_modules（完整模块名）。

    说明：
    - 旧实现的 target_modules 是后缀（如 'attn.to_q'），会匹配所有层。
    - 这里我们遍历 model.named_modules()，挑出符合后缀且层号 < first_n_layers 的 Linear 模块，
      并把它们的“完整模块名”（如 'transformer_blocks.0.attn.to_q'）作为 target_modules 传给 PEFT。
    """
    if first_n_layers <= 0:
        return []

    picked: list[str] = []
    for name, module in model.named_modules():
        layer_idx = _extract_layer_idx(name)
        if layer_idx is None or layer_idx >= first_n_layers:
            continue
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(name.endswith(suf) for suf in target_suffixes):
            picked.append(name)

    # 去重 + 稳定排序，便于日志/复现
    return sorted(set(picked))


def _get_max_layer_idx(model: torch.nn.Module) -> int:
    """获取模型中最大的层号（用于确定总层数）。"""
    max_idx = -1
    for name, _module in model.named_modules():
        layer_idx = _extract_layer_idx(name)
        if layer_idx is not None and layer_idx > max_idx:
            max_idx = layer_idx
    return max_idx


def _build_lora_target_modules_last_n_layers(
    model: torch.nn.Module,
    target_suffixes: list[str],
    last_n_layers: int,
) -> list[str]:
    """
    将 LoRA 仅注入到"最后 last_n_layers 层"里，返回 PEFT 可用的 target_modules（完整模块名）。

    说明：
    - 先确定模型的最大层号 max_idx（总层数 = max_idx + 1）
    - 然后选择层号 >= (max_idx + 1 - last_n_layers) 的 Linear 模块
    - 例如：如果模型有 24 层（层号 0-23），last_n_layers=4，则选择层号 >= 20 的层
    """
    if last_n_layers <= 0:
        return []

    max_idx = _get_max_layer_idx(model)
    if max_idx < 0:
        logger.warning("[LoRA] 无法确定模型总层数，无法应用最后 N 层逻辑。")
        return []

    start_layer_idx = max_idx + 1 - last_n_layers
    if start_layer_idx < 0:
        start_layer_idx = 0
        logger.warning(
            f"[LoRA] last_n_layers={last_n_layers} 大于总层数 {max_idx + 1}，"
            f"将选择所有层（层号 0-{max_idx}）。"
        )

    picked: list[str] = []
    for name, module in model.named_modules():
        layer_idx = _extract_layer_idx(name)
        if layer_idx is None or layer_idx < start_layer_idx:
            continue
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(name.endswith(suf) for suf in target_suffixes):
            picked.append(name)

    # 去重 + 稳定排序，便于日志/复现
    return sorted(set(picked))


def save_ckpt(save_dir, transformer, global_step, accelerator, ema, transformer_trainable_parameters, config):
    if accelerator.is_main_process:
        save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
        save_root_lora_non_ema = os.path.join(save_root, "lora_non_ema")
        os.makedirs(save_root_lora_non_ema, exist_ok=True)
        unwrap_model(transformer, accelerator).save_pretrained(save_root_lora_non_ema)
        save_root_lora_ema = os.path.join(save_root, "lora_ema")
        os.makedirs(save_root_lora_ema, exist_ok=True)
        if config.train.ema:
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
            unwrap_model(transformer, accelerator).save_pretrained(save_root_lora_ema)
            ema.copy_temp_to(transformer_trainable_parameters)

def main(_):
    # basic Accelerate and logging setup
    config = FLAGS.config

    # unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    unique_id = datetime.datetime.now().strftime("%m.%d_%H")
    if not config.run_name:
        config.run_name = unique_id
    else:
        config.run_name += "_" + unique_id

    if config.resume_from:
        config.resume_from = os.path.normpath(os.path.expanduser(config.resume_from))
        if "checkpoint_" not in os.path.basename(config.resume_from):
            # get the most recent checkpoint in this directory
            checkpoints = list(
                filter(lambda x: "checkpoint_" in x, os.listdir(config.resume_from))
            )
            if len(checkpoints) == 0:
                raise ValueError(f"No checkpoints found in {config.resume_from}")
            config.resume_from = os.path.join(
                config.resume_from,
                sorted(checkpoints, key=lambda x: int(x.split("_")[-1]))[-1],
            )

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=True,
        total_limit=config.num_checkpoint_limit,
    )

    accelerator = Accelerator(
        log_with=None,
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps, # we deal with gradient accumulation logic in the given configs
    )
    cross_rank_groups = bool(_fdiv_get_attr(config.train, "f_div_cross_rank_groups", False))
    if cross_rank_groups:
        validate_cross_rank_config(config, accelerator.num_processes)
    tb_writer: Optional[SummaryWriter] = None
    if accelerator.is_main_process:
        if config.get("swanlab_enabled", False):
            import swanlab
            swanlab.init(
                project=config.get("swanlab_project", "OPFM"),
                experiment_name=config.run_name,
                group=config.get("swanlab_group", None),
                config=config.to_dict(),
                logdir=os.path.join(config.logdir, config.run_name, "swanlab"),
                mode=os.environ.get("SWANLAB_MODE", "online"),
                public=False,
            )
            swanlab.sync_tensorboard_torch()
        tb_dir = os.path.join(config.logdir, config.run_name, "tensorboard")
        os.makedirs(tb_dir, exist_ok=True)
        tb_writer = SummaryWriter(log_dir=tb_dir)
        # 记录配置，方便离线复现实验
        tb_writer.add_text("config/json", json.dumps(config.to_dict(), indent=2, ensure_ascii=False), global_step=0)

    def log_metrics(data: dict, step=None):
        _tb_log_metrics(accelerator, tb_writer, data, step=step)


    logger.info(f"\n{config}")

    # set seed (device_specific is very important to get different prompts on different devices)
    set_seed(config.seed, device_specific=True)

    # load scheduler, tokenizer and models.
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        config.pretrained.model
    )
    # freeze parameters of models to save more memory
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.text_encoder_2.requires_grad_(False)
    pipeline.text_encoder_3.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)

    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3]
    tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2, pipeline.tokenizer_3]

    # disable safety checker
    pipeline.safety_checker = None
    # make the progress bar nicer
    pipeline.set_progress_bar_config(
        position=1,
        disable=not accelerator.is_local_main_process,
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    # Move transformer, vae and text_encoder to device and cast to inference_dtype
    pipeline.vae.to(accelerator.device, dtype=torch.float32)
    pipeline.text_encoder.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_2.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_3.to(accelerator.device, dtype=inference_dtype)
    if config.use_lora:
        # pipeline.transformer.to(accelerator.device, dtype=inference_dtype)
        pipeline.transformer.to(accelerator.device)

    if config.use_lora:
        # Set correct lora layers
        if config.lora_type == "attn":
            target_suffixes = [
                "attn.add_k_proj",
                "attn.add_q_proj",
                "attn.add_v_proj",
                "attn.to_add_out",
                "attn.to_k",
                "attn.to_out.0",
                "attn.to_q",
                "attn.to_v",
            ]
        elif config.lora_type == "ffn":
            target_suffixes = [
                "ff.net.0.proj",
                "ff.net.2",
                "ff_context.net.0.proj",
                "ff_context.net.2",
            ]
        else:
            raise NotImplementedError("Only attn and ffn are supported with lora_type")

        # 仅在 transformer 的前 N 层注入 LoRA（默认 <=0/缺省 表示所有层）
        # 兼容用户可能取名：lora_first_n_layers / lora_apply_first_n_layers
        first_n_layers = getattr(config, "lora_first_n_layers", None)
        if first_n_layers is None:
            first_n_layers = getattr(config, "lora_apply_first_n_layers", 0)
        try:
            first_n_layers = int(first_n_layers)
        except Exception:
            first_n_layers = 0

        # 仅在 transformer 的最后 N 层注入 LoRA（默认 <=0/缺省 表示所有层）
        # 兼容用户可能取名：lora_last_n_layers / lora_apply_last_n_layers
        last_n_layers = getattr(config, "lora_last_n_layers", None)
        if last_n_layers is None:
            last_n_layers = getattr(config, "lora_apply_last_n_layers", 0)
        try:
            last_n_layers = int(last_n_layers)
        except Exception:
            last_n_layers = 0

        # 检查是否同时设置了前 N 层和最后 N 层（不允许同时设置）
        if first_n_layers > 0 and last_n_layers > 0:
            raise ValueError(
                f"不能同时设置 lora_first_n_layers={first_n_layers} 和 lora_last_n_layers={last_n_layers}。"
                f"请只设置其中一个。"
            )

        # 如果是新建 LoRA（非加载已有 lora_path），我们可以做到“只在前 N 层加”
        # 如果是从 lora_path 加载，结构已固定；此时只能做到“只训练前 N 层 LoRA”（冻结其余层 LoRA 参数）
        if (not config.train.lora_path) and (first_n_layers > 0):
            target_modules = _build_lora_target_modules_first_n_layers(
                pipeline.transformer,
                target_suffixes=target_suffixes,
                first_n_layers=first_n_layers,
            )
            if len(target_modules) == 0:
                raise ValueError(
                    f"LoRA 前 {first_n_layers} 层注入失败：未匹配到任何 target_modules。"
                    f"请检查模型层命名是否包含 {_LAYER_ID_PATTERNS} 对应的模式，"
                    f"以及 suffix 是否正确：{target_suffixes}"
                )
            logger.info(
                f"[LoRA] 仅在前 {first_n_layers} 层注入：{len(target_modules)} 个 Linear 模块将被 LoRA 化。"
            )
        elif (not config.train.lora_path) and (last_n_layers > 0):
            target_modules = _build_lora_target_modules_last_n_layers(
                pipeline.transformer,
                target_suffixes=target_suffixes,
                last_n_layers=last_n_layers,
            )
            if len(target_modules) == 0:
                raise ValueError(
                    f"LoRA 最后 {last_n_layers} 层注入失败：未匹配到任何 target_modules。"
                    f"请检查模型层命名是否包含 {_LAYER_ID_PATTERNS} 对应的模式，"
                    f"以及 suffix 是否正确：{target_suffixes}"
                )
            logger.info(
                f"[LoRA] 仅在最后 {last_n_layers} 层注入：{len(target_modules)} 个 Linear 模块将被 LoRA 化。"
            )
        else:
            target_modules = target_suffixes

        transformer_lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        if config.train.lora_path:
            pipeline.transformer = PeftModel.from_pretrained(pipeline.transformer, config.train.lora_path)
            # after using PeftModel.from_pretrained to load, all parameters' requires_grad are False, need to set_adapter to make adapter parameters gradient True
            pipeline.transformer.set_adapter("default")
            # 若指定了前 N 层或最后 N 层，只能通过冻结方式限制训练范围（无法删除已存在的 LoRA 模块）
            if first_n_layers > 0:
                frozen = 0
                for name, p in pipeline.transformer.named_parameters():
                    if "lora_" not in name:
                        continue
                    layer_idx = _extract_layer_idx(name)
                    if layer_idx is None:
                        continue
                    if layer_idx >= first_n_layers:
                        p.requires_grad_(False)
                        frozen += 1
                if frozen > 0:
                    logger.warning(
                        f"[LoRA] 从 lora_path 加载后，已冻结 {frozen} 个属于层号 >= {first_n_layers} 的 LoRA 参数（仅训练前 N 层）。"
                    )
            elif last_n_layers > 0:
                # 对于最后 N 层，需要先确定总层数，然后冻结前面层的 LoRA 参数
                max_idx = _get_max_layer_idx(pipeline.transformer)
                if max_idx >= 0:
                    start_layer_idx = max_idx + 1 - last_n_layers
                    if start_layer_idx < 0:
                        start_layer_idx = 0
                    frozen = 0
                    for name, p in pipeline.transformer.named_parameters():
                        if "lora_" not in name:
                            continue
                        layer_idx = _extract_layer_idx(name)
                        if layer_idx is None:
                            continue
                        if layer_idx < start_layer_idx:
                            p.requires_grad_(False)
                            frozen += 1
                    if frozen > 0:
                        logger.warning(
                            f"[LoRA] 从 lora_path 加载后，已冻结 {frozen} 个属于层号 < {start_layer_idx} 的 LoRA 参数（仅训练最后 {last_n_layers} 层）。"
                        )
                else:
                    logger.warning(
                        "[LoRA] 无法确定模型总层数，无法应用最后 N 层冻结逻辑。"
                    )
        else:
            pipeline.transformer = get_peft_model(pipeline.transformer, transformer_lora_config)
    
    transformer = pipeline.transformer
    transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    ema = EMAModuleWrapper(transformer_trainable_parameters, decay=config.train.ema_decay, update_step_interval=config.train.ema_update_step_interval, device=accelerator.device)

    # add EMA lora branch to maintain an adaptive KL regularization
    transformer.add_adapter("ema", transformer_lora_config)
    transformer.set_adapter("ema")
    ema_transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    transformer.set_adapter("default")

    for src_param, tgt_param in zip(
        transformer_trainable_parameters, ema_transformer_trainable_parameters, strict=True
    ):
        tgt_param.data.copy_(src_param.detach().data)
        assert src_param is not tgt_param


    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    # Initialize the optimizer
    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.train.decay_steps,
        eta_min=config.train.learning_rate / 3,
    )

    constant_scheduler = ConstantLR(
        optimizer,
        factor= 1/3,
        total_iters=1000000 - config.train.decay_steps
    )

    lr_scheduler = SequentialLR(
    optimizer,
    schedulers=[cosine_scheduler, constant_scheduler],
    milestones=[config.train.decay_steps]
)

    # prepare prompt and reward fn
    reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
    eval_reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)

    if config.prompt_fn == "general_ocr":
        train_dataset = TextPromptDataset(config.dataset, 'train')
        test_dataset = TextPromptDataset(config.dataset, 'test')

        # create an infinite loop DataLoader
        train_sampler = DistributedKRepeatSampler( 
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,  # your k value
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=42,
            cross_rank_groups=cross_rank_groups,
        )

        # create a DataLoader, note that here we don't need to shuffle, which is controlled by the Sampler
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=0 if cross_rank_groups else 1,
            collate_fn=TextPromptDataset.collate_fn,
            # persistent_workers=True
        )
        # create a normal DataLoader
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=TextPromptDataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )
    
    elif config.prompt_fn == "geneval":
        train_dataset = GenevalPromptDataset(config.dataset, 'train')
        test_dataset = GenevalPromptDataset(config.dataset, 'test')
        # create an infinite loop DataLoader
        train_sampler = DistributedKRepeatSampler( 
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,  # your k value
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=42,
            cross_rank_groups=cross_rank_groups,
        )

        # create a DataLoader, note that here we don't need to shuffle, which is controlled by the Sampler
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=0 if cross_rank_groups else 1,
            collate_fn=GenevalPromptDataset.collate_fn,
            # persistent_workers=True
        )
        # create a normal DataLoader
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=GenevalPromptDataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )
    else:
        raise NotImplementedError("Only general_ocr is supported with dataset")


    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings([""], text_encoders, tokenizers, max_sequence_length=128, device=accelerator.device)

    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.train_batch_size, 1, 1)
    train_neg_prompt_embeds = neg_prompt_embed.repeat(config.train.batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.train_batch_size, 1)
    train_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.train.batch_size, 1)

    if config.sample.num_image_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    # initialize stat tracker
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)

    # for some reason, autocast is necessary for non-lora training but for lora training it isn't necessary and it uses
    # more memory
    autocast = contextlib.nullcontext if config.use_lora else accelerator.autocast
    # autocast = accelerator.autocast

    # Prepare everything with our `accelerator`.
    if cross_rank_groups:
        # Sampler already shards by rank. Do not shard it a second time.
        # With num_workers=0, set_epoch is applied before each actual sample fetch.
        transformer, optimizer, test_dataloader = accelerator.prepare(transformer, optimizer, test_dataloader)
    else:
        transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare(transformer, optimizer, train_dataloader, test_dataloader)

    # ---- LoRA dynamics tracking (per-layer) ----
    # We don't assume explicit "num_layers" in config; we parse layer/block id from parameter names.
    lora_param_infos: list[tuple[str, torch.nn.Parameter, str, str]] = []
    lora_prev: dict[str, torch.Tensor] = {}

    if config.use_lora:
        base_transformer = unwrap_model(transformer, accelerator)
        for name, param in base_transformer.named_parameters():
            if "lora_" not in name:
                continue
            adapter = _extract_lora_adapter_name(name)
            layer_id = _extract_layer_id(name)
            lora_param_infos.append((name, param, adapter, layer_id))

        if accelerator.is_main_process:
            # Initialize snapshot for delta computation at step 0.
            for name, param, _adapter, _layer_id in lora_param_infos:
                lora_prev[name] = param.detach().float().cpu().clone()
            logger.info(f"[LoRA dynamics] tracking {len(lora_param_infos)} LoRA params.")

    def log_lora_dynamics(step: int):
        if (not accelerator.is_main_process) or (not config.use_lora) or (len(lora_param_infos) == 0):
            return

        # Aggregate as ||concat(params)|| to represent each layer's overall magnitude/update.
        stats = defaultdict(lambda: {"w2": 0.0, "dw2": 0.0})

        for name, param, adapter, layer_id in lora_param_infos:

            # 跳过ema
            if "ema" in adapter:
                continue
            cur = param.detach().float().cpu()
            prev = lora_prev.get(name)
            if prev is None:
                dw = torch.zeros_like(cur)
            else:
                dw = cur - prev

            w_norm = torch.linalg.vector_norm(cur).item()
            dw_norm = torch.linalg.vector_norm(dw).item()

            key = f"{adapter}/layer_{layer_id}"
            stats[key]["w2"] += w_norm * w_norm
            stats[key]["dw2"] += dw_norm * dw_norm

            # Update snapshot
            lora_prev[name] = cur.clone()

        metrics = {}
        for key, v in stats.items():
            w = float(v["w2"] ** 0.5)
            dw = float(v["dw2"] ** 0.5)
            metrics[f"lora_dynamics/{key}/w_norm"] = w
            metrics[f"lora_dynamics/{key}/delta_w_norm"] = dw
            metrics[f"lora_dynamics/{key}/update_ratio"] = dw / (w + 1e-12)

        log_metrics(metrics, step=step)

    # executor to perform callbacks asynchronously. this is beneficial for the llava callbacks which makes a request to a
    # remote server running llava inference.
    executor = futures.ThreadPoolExecutor(max_workers=8)

    # Train!
    samples_per_epoch = (
        config.sample.train_batch_size
        * accelerator.num_processes
        * config.sample.num_batches_per_epoch
    )
    total_train_batch_size = (
        config.train.batch_size
        * accelerator.num_processes
        * config.train.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Num Epochs = {config.num_epochs}")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(
        f"  Gradient Accumulation steps = {config.train.gradient_accumulation_steps}"
    )
    logger.info("")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}"
    )
    logger.info(
        f"  Number of gradient updates per epoch = {samples_per_epoch // total_train_batch_size}"
    )

    if config.resume_from:
        logger.info(f"Resuming from {config.resume_from}")
        accelerator.load_state(config.resume_from)
        first_epoch = int(config.resume_from.split("_")[-1]) + 1
    else:
        first_epoch = 0
    global_step = 0
    if config.train.lora_path:
        parts = config.train.lora_path.split('/')
        checkpoint_folder = parts[-2]
        step_str = checkpoint_folder.split('-')[-1]
        global_step = int(step_str)
        first_epoch = global_step // 2 + 3
        if accelerator.is_main_process:
            print(f"global_step: {global_step}, first_epoch: {first_epoch}")
    train_iter = iter(train_dataloader)
    use_trajectory_fm_q = _fdiv_uses_trajectory_fm_q(config)
    trajectory_fm_q_weighting = str(
        _fdiv_get_attr(config.train, "f_div_trajectory_q_weighting", config.train.weighting)
    )
    trajectory_fm_q_ghuber_power = float(
        _fdiv_get_attr(config.train, "f_div_trajectory_q_ghuber_power", config.train.ghuber_power)
    )
    trajectory_fm_q_timestep_fraction = float(
        _fdiv_get_attr(config.train, "f_div_trajectory_q_timestep_fraction", 1.0)
    )
    trajectory_fm_q_skip_initial = bool(
        _fdiv_get_attr(config.train, "f_div_trajectory_q_skip_initial", False)
    )

    eval_every_steps = int(config.get("eval_every_steps", 0))
    last_eval_step = -1

    for epoch in range(first_epoch, config.num_epochs):
        epoch_start_time = time.time()
        
        #################### SAMPLING ####################
        sampling_start_time = time.time()
        pipeline.transformer.eval()
        samples = []
        prompts = []
        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
            prompts, prompt_metadata = next(train_iter)

            prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
                prompts, 
                text_encoders, 
                tokenizers, 
                max_sequence_length=128, 
                device=accelerator.device
            )
            prompt_ids = tokenizers[0](
                prompts,
                padding="max_length",
                max_length=256,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(accelerator.device)
            eval_due = (
                eval_every_steps > 0 and global_step > 0
                and global_step % eval_every_steps == 0 and global_step != last_eval_step
            ) if eval_every_steps else (epoch > 0 and epoch % config.eval_freq == 0)
            if i == 0 and eval_due:
                eval(
                    pipeline,
                    test_dataloader,
                    text_encoders,
                    tokenizers,
                    config,
                    accelerator,
                    global_step,
                    eval_reward_fn,
                    executor,
                    autocast,
                    ema,
                    transformer_trainable_parameters,
                    tb_writer=tb_writer,
                )
                last_eval_step = global_step
            if i==0 and epoch % config.save_freq == 0 and epoch>0 and accelerator.is_main_process:
                save_ckpt(config.save_dir, transformer, global_step, accelerator, ema, transformer_trainable_parameters, config)
            # this is intentional, because the group size collected in the first two epochs has a bug, after two epochs, the group_size stabilizes to the specified value
            if epoch < 2:
                continue
            # sample
            if config.train.off_policy:
                getattr(transformer, "module", transformer).set_adapter('ema')
            sample_micro_batch_size = int(
                getattr(config.sample, "generation_micro_batch_size", 0)
            )
            if sample_micro_batch_size <= 0:
                sample_micro_batch_size = config.sample.train_batch_size
            image_chunks = []
            latent_chunks = []
            trajectory_score_chunks = []
            with autocast():
                with torch.no_grad():
                    for start in range(0, config.sample.train_batch_size, sample_micro_batch_size):
                        end = min(start + sample_micro_batch_size, config.sample.train_batch_size)
                        pipeline_result = pipeline_with_logprob(
                            pipeline,
                            prompt_embeds=prompt_embeds[start:end],
                            pooled_prompt_embeds=pooled_prompt_embeds[start:end],
                            negative_prompt_embeds=sample_neg_prompt_embeds[start:end],
                            negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds[start:end],
                            num_inference_steps=config.sample.num_steps,
                            guidance_scale=config.sample.guidance_scale,
                            output_type="pt",
                            return_dict=False,
                            height=config.resolution,
                            width=config.resolution,
                            noise_level=config.sample.noise_level,
                            sde_frac=config.sample.sde_frac,
                            use_sa_solver=config.train.use_sa_solver,
                            return_traj_fm_score=use_trajectory_fm_q,
                            traj_fm_weighting=trajectory_fm_q_weighting,
                            traj_fm_ghuber_power=trajectory_fm_q_ghuber_power,
                            traj_fm_timestep_fraction=trajectory_fm_q_timestep_fraction,
                            traj_fm_skip_initial=trajectory_fm_q_skip_initial,
                        )
                        if use_trajectory_fm_q:
                            chunk_images, chunk_latents, chunk_scores = pipeline_result
                            trajectory_score_chunks.append(chunk_scores)
                        else:
                            chunk_images, chunk_latents = pipeline_result
                        image_chunks.append(chunk_images)
                        latent_chunks.append(chunk_latents)
            images = torch.cat(image_chunks, dim=0) if len(image_chunks) > 1 else image_chunks[0]
            latents = (
                [torch.cat(step_chunks, dim=0) for step_chunks in zip(*latent_chunks)]
                if len(latent_chunks) > 1 else latent_chunks[0]
            )
            trajectory_fm_scores = (
                torch.cat(trajectory_score_chunks, dim=0)
                if use_trajectory_fm_q and len(trajectory_score_chunks) > 1
                else (trajectory_score_chunks[0] if use_trajectory_fm_q else None)
            )
            if config.train.off_policy:
                getattr(transformer, "module", transformer).set_adapter('default')

            latents = torch.stack(
                latents, dim=1
            )  # (batch_size, num_steps + 1, 16, 96, 96)
            timesteps = pipeline.scheduler.timesteps.repeat(
                config.sample.train_batch_size, 1
            )  # (batch_size, num_steps)

            # compute rewards asynchronously
            rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=True)
            # yield to to make sure reward computation starts
            time.sleep(0)
            sample_record = {
                "prompt_ids": prompt_ids,
                "prompt_embeds": prompt_embeds,
                "pooled_prompt_embeds": pooled_prompt_embeds,
                "timesteps": timesteps,
                "latents": latents[
                    :, :-1
                ],  # each entry is the latent before timestep t
                "next_latents": latents[
                    :, 1:
                ],  # each entry is the latent after timestep t
                "rewards": rewards,
            }
            if cross_rank_groups:
                group_ids, candidate_ids = candidate_layout(
                    i, accelerator.process_index, accelerator.num_processes,
                    config.sample.train_batch_size, _fdiv_get_group_size(config), accelerator.device,
                )
                sample_record["fdiv_group_ids"] = group_ids
                sample_record["fdiv_candidate_ids"] = candidate_ids
            if use_trajectory_fm_q:
                sample_record["trajectory_fm_scores"] = trajectory_fm_scores.detach()
            samples.append(sample_record)

        sampling_end_time = time.time()
        sampling_time = sampling_end_time - sampling_start_time
        
        if epoch < 2:
            continue
        
        reward_start_time = time.time()
        # wait for all rewards to be computed
        for sample in tqdm(
            samples,
            desc="Waiting for rewards",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            rewards, reward_metadata = sample["rewards"].result()
            # accelerator.print(reward_metadata)
            sample["rewards"] = {
                key: torch.as_tensor(value, device=accelerator.device).float()
                for key, value in rewards.items()
            }
        reward_end_time = time.time()
        reward_time = reward_end_time - reward_start_time

        # collate samples into dict where each entry has shape (num_batches_per_epoch * sample.batch_size, ...)
        samples = {
            k: torch.cat([s[k] for s in samples], dim=0)
            if not isinstance(samples[0][k], dict)
            else {
                sub_key: torch.cat([s[k][sub_key] for s in samples], dim=0)
                for sub_key in samples[0][k]
            }
            for k in samples[0].keys()
        }

        if epoch % 10 == 0 and accelerator.is_main_process and tb_writer is not None:
            num_samples = min(15, len(images))
            sample_indices = random.sample(range(len(images)), num_samples)
            sampled_prompts = [prompts[i] for i in sample_indices]
            sampled_rewards = [rewards["avg"][i] for i in sample_indices]
            for idx, (i, prompt, avg_reward) in enumerate(zip(sample_indices, sampled_prompts, sampled_rewards)):
                caption = f"{prompt:.100} | avg: {float(avg_reward):.2f}"
                _tb_add_image_from_chw(tb_writer, f"train/sample_images/image_{idx}", images[i], global_step)
                tb_writer.add_text(f"train/sample_images/caption_{idx}", caption, global_step=global_step)
        samples["rewards"]["ori_avg"] = samples["rewards"]["avg"]
        samples["rewards"]["avg"] = samples["rewards"]["avg"].unsqueeze(-1) # DO NOT use kl_reward
        # gather rewards across processes
        gathered_rewards = {key: accelerator.gather(value) for key, value in samples["rewards"].items()}
        gathered_rewards = {key: value.cpu().numpy() for key, value in gathered_rewards.items()}
        # log rewards and images
        log_metrics(
            {
                "epoch": epoch,
                **{f"reward_{key}": value.mean() for key, value in gathered_rewards.items() if '_strict_accuracy' not in key and '_accuracy' not in key},
                "sampling_time": sampling_time,
                "reward_time": reward_time,
            },
            step=global_step,
        )

        # per-prompt mean/std tracking
        if config.per_prompt_stat_tracking:
            # gather the prompts across processes
            prompt_ids = accelerator.gather(samples["prompt_ids"]).cpu().numpy()
            prompts = pipeline.tokenizer.batch_decode(
                prompt_ids, skip_special_tokens=True
            )
            advantages = stat_tracker.update(prompts, gathered_rewards['avg'])
            if accelerator.is_local_main_process:
                print("len(prompts)", len(prompts))
                print("len unique prompts", len(set(prompts)))

            group_size, trained_prompt_num = stat_tracker.get_stats()

            zero_std_ratio, reward_std_mean, positive_zero_std_ratio, negative_zero_std_ratio = calculate_zero_std_ratio(prompts, gathered_rewards)

            log_metrics(
                {
                    "group_size": group_size,
                    "trained_prompt_num": trained_prompt_num,
                    "zero_std_ratio": zero_std_ratio,
                    "positive_zero_std_ratio": positive_zero_std_ratio,
                    "negative_zero_std_ratio": negative_zero_std_ratio,
                    "reward_std_mean": reward_std_mean,
                },
                step=global_step,
            )
            stat_tracker.clear()
        else:
            advantages = (gathered_rewards['avg'] - gathered_rewards['avg'].mean()) / (gathered_rewards['avg'].std() + 1e-4)

        # ungather advantages; we only need to keep the entries corresponding to the samples on this process
        advantages = torch.as_tensor(advantages)
        samples["advantages"] = (
            advantages.reshape(accelerator.num_processes, -1, advantages.shape[-1])[accelerator.process_index]
            .to(accelerator.device)
        )
        if accelerator.is_local_main_process:
            print("advantages: ", samples["advantages"].abs().mean())

        cross_rank_policy_terms = None
        if cross_rank_groups:
            cross_rank_policy_terms, samples["fdiv_policy_grad"] = prepare_cross_rank_terms(
                accelerator, samples, config, _fdiv_compute_policy_terms,
            )
            log_metrics({
                "f_div_cross_rank_groups": 1,
                "f_div_global_group_count": cross_rank_policy_terms["target_distribution"].shape[0],
                "f_div_global_group_size": _fdiv_get_group_size(config),
            }, step=global_step)
        del samples["rewards"]
        del samples["prompt_ids"]

        # Get the mask for samples where all advantages are zero across the time dimension
        mask = (samples["advantages"].abs().sum(dim=1) != 0)
        
        # If the number of True values in mask is not divisible by config.sample.num_batches_per_epoch,
        # randomly change some False values to True to make it divisible
        num_batches = config.sample.num_batches_per_epoch
        true_count = mask.sum()
        if true_count % num_batches != 0:
            false_indices = torch.where(~mask)[0]
            num_to_change = num_batches - (true_count % num_batches)
            if len(false_indices) >= num_to_change:
                random_indices = torch.randperm(len(false_indices))[:num_to_change]
                mask[false_indices[random_indices]] = True
        log_metrics(
            {
                "actual_batch_size": mask.sum().item()//config.sample.num_batches_per_epoch,
            },
            step=global_step,
        )
        # Filter out samples where the entire time dimension of advantages is zero
        # samples = {k: v[mask] for k, v in samples.items()}
        # here we do not filter out samples where the entire time dimension of advantages is zero
        # to avoid the conflict with gradient accumulation in our logic

        total_batch_size, num_timesteps = samples["timesteps"].shape
        assert num_timesteps == config.sample.num_steps


        #################### TRAINING ####################
        training_start_time = time.time()
        if cross_rank_groups:
            # Fixed-Q coefficients travel with candidates through AWM's local shuffle.
            perm = torch.randperm(total_batch_size, device=accelerator.device)
            samples = {k: v[perm] for k, v in samples.items()}
        else:
            # shuffle prompt groups instead of individual samples so candidate sets remain intact
            group_size = _fdiv_get_group_size(config)
            if total_batch_size % group_size != 0:
                raise ValueError(
                    f"Total batch size {total_batch_size} must be divisible by num_image_per_prompt {group_size}"
                )
            train_batch_size = total_batch_size // config.train.num_batches_per_epoch
            if train_batch_size % group_size != 0:
                raise ValueError(
                    f"Train batch size {train_batch_size} must be divisible by num_image_per_prompt {group_size}"
                )
            num_prompt_groups = total_batch_size // group_size
            group_perm = torch.randperm(num_prompt_groups, device=accelerator.device)
            samples = {
                k: v.reshape(num_prompt_groups, group_size, *v.shape[1:])[group_perm].reshape(
                    total_batch_size, *v.shape[1:]
                )
                for k, v in samples.items()
            }

        # shuffle along time dimension independently for each sample
        perms = torch.stack(
            [
                torch.arange(num_timesteps, device=accelerator.device)
                for _ in range(total_batch_size)
            ]
        )
        for key in ["timesteps", "latents", "next_latents"]:
            samples[key] = samples[key][
                torch.arange(total_batch_size, device=accelerator.device)[:, None],
                perms,
            ]

        # rebatch for training
        # here we use config.train.num_batches_per_epoch instead of config.sample.num_batches_per_epoch in our logic
        samples_batched = {
            k: v.reshape(-1, total_batch_size//config.train.num_batches_per_epoch, *v.shape[1:])
            for k, v in samples.items()
        }

        # dict of lists -> list of dicts for easier iteration
        samples_batched = [
            dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
        ]

        # train
        pipeline.transformer.train()
        info = defaultdict(list)

        # IMPORTANT: calculate old log_probs only for those off-policy samples
        for i, sample in tqdm(
            list(enumerate(samples_batched)),
            desc=f"Epoch {epoch}: Calculating old log_probs; off-policy sample only",
            position=0,
            disable=not accelerator.is_local_main_process,
        ):
            if config.train.cfg:
                # concat negative prompts to sample prompts to avoid two forward passes
                embeds = torch.cat(
                    [train_neg_prompt_embeds[:len(sample["prompt_embeds"])], sample["prompt_embeds"]]
                )
                pooled_embeds = torch.cat(
                    [train_neg_pooled_prompt_embeds[:len(sample["pooled_prompt_embeds"])], sample["pooled_prompt_embeds"]]
                )
            else:
                embeds = sample["prompt_embeds"]
                pooled_embeds = sample["pooled_prompt_embeds"]


            if config.time_type == 'logit_normal':
                # continuous t
                # same t with stratified sampling
                T = config.train.train_timesteps
                B = config.train.batch_size

                base_uniform_vector = (torch.arange(T, device=accelerator.device) + torch.rand(T, device=accelerator.device)) / T

                normal_dist = torch.distributions.Normal(loc=0.0, scale=1.0)
                u_standard_vector = normal_dist.icdf(torch.clamp(base_uniform_vector, 1e-7, 1-1e-7))
                u_standard_vector = normal_dist.icdf(base_uniform_vector)

                # 3. shuffle this vector randomly
                u_standard_shuffled = u_standard_vector[torch.randperm(T, device=accelerator.device)]

                m, s, shift = 0.0, 1.0, config.time_shift
                u = u_standard_shuffled * s + m
                t_vector = torch.sigmoid(u)
                t_vector_shifted = shift * t_vector / (1 + (shift - 1) * t_vector)

                timesteps = torch.repeat_interleave(t_vector_shifted, repeats=B)
                timesteps = torch.clamp(timesteps, min=0.01)
                timesteps = timesteps.view(-1, 1, 1, 1)

            elif config.time_type == 'uniform':
                global_lower, global_upper = 0.20, 1.0
                rand_u = torch.rand(config.train.train_timesteps, config.train.batch_size, device=accelerator.device)
                normalized_matrix = (torch.arange(config.train.train_timesteps, device=accelerator.device).unsqueeze(1) + rand_u) / config.train.train_timesteps
                
                matrix = global_lower + normalized_matrix * (global_upper - global_lower)
                timesteps = torch.gather(matrix, 0, torch.rand_like(matrix).argsort(dim=0)).flatten()
                timesteps = config.time_shift * timesteps / (1 + (config.time_shift - 1) * timesteps)
                timesteps = timesteps.view(-1,1,1,1)

            elif config.time_type == 'discrete':
                boundaries = torch.linspace(0, int(config.sample.num_steps * config.train.timestep_fraction), steps=config.train.train_timesteps + 1, device=accelerator.device)
                lower_bounds = boundaries[:-1].long()
                upper_bounds = boundaries[1:].long()
                rand_u = torch.rand(config.train.train_timesteps, device=accelerator.device)
                t_indices = lower_bounds + (rand_u * (upper_bounds - lower_bounds)).long()

                train_totalindex = torch.repeat_interleave(t_indices, repeats=config.train.batch_size) # [12]
                timesteps = sample["timesteps"][0][train_totalindex].view(-1,1,1,1) / 1000 # [12, 1, 1, 1]
            elif config.time_type == 'discrete_with_init':
                init_index = torch.tensor([0], device=accelerator.device, dtype=torch.long)
                num_remaining = config.train.train_timesteps - 1
                if num_remaining > 0:
                    max_step_idx = int(config.sample.num_steps * config.train.timestep_fraction)
                    boundaries = torch.linspace(1, max_step_idx, steps=num_remaining + 1, device=accelerator.device)
                    lower_bounds = boundaries[:-1].long()
                    upper_bounds = boundaries[1:].long()                
                    rand_u = torch.rand(num_remaining, device=accelerator.device)
                    remaining_indices = lower_bounds + (rand_u * (upper_bounds - lower_bounds)).long()
                    t_indices = torch.cat([init_index, remaining_indices])
                else:
                    t_indices = init_index

                train_totalindex = torch.repeat_interleave(t_indices, repeats=config.train.batch_size) # [12]
                timesteps = sample["timesteps"][0][train_totalindex].view(-1,1,1,1) / 1000 # [12, 1, 1, 1]
            elif config.time_type == 'discrete_wo_init':
                boundaries = torch.linspace(1, int(config.sample.num_steps * config.train.timestep_fraction), steps=config.train.train_timesteps + 1, device=accelerator.device)
                lower_bounds = boundaries[:-1].long()
                upper_bounds = boundaries[1:].long()
                rand_u = torch.rand(config.train.train_timesteps, device=accelerator.device)
                t_indices = lower_bounds + (rand_u * (upper_bounds - lower_bounds)).long()

                train_totalindex = torch.repeat_interleave(t_indices, repeats=config.train.batch_size) # [12]
                timesteps = sample["timesteps"][0][train_totalindex].view(-1,1,1,1) / 1000 # [12, 1, 1, 1]
            else:
                raise NotImplementedError("Only logit_normal, uniform, and discrete are supported with time_type")

            clean_latents = sample["next_latents"][:, -1]
            
            # repeat embeds and pooled_embeds for batched sampling and training
            embeds = torch.cat([embeds] * config.train.train_timesteps, dim = 0)
            pooled_embeds = torch.cat([pooled_embeds] * config.train.train_timesteps, dim = 0)
            clean_latents = torch.cat([clean_latents] * config.train.train_timesteps, dim = 0)
            train_random_noise = torch.cat([randn_tensor(
                                    sample["latents"][:, 0].shape,
                                    generator=None,
                                    device=accelerator.device,
                                    dtype=sample["latents"][:, 0].dtype,
                                ) for _ in range(config.train.train_timesteps)], dim = 0)


            sample['timesteps'] = timesteps # [12, 1, 1, 1]
            sample['train_random_noise'] = train_random_noise # [12, 16, 64, 64]
            sample['clean_latents'] = clean_latents # [12, 16, 64, 64]
            # trajectory-FM Q is built from sampling-time velocity scores, so
            # it does not need the extra no-grad train-forward used for Q.
            if cross_rank_groups or use_trajectory_fm_q:
                continue
            # equivalent to i < config.sample.num_batches_per_epoch // ( config.sample.num_batches_per_epoch // config.train.gradient_accumulation_steps )
            if not config.train.off_policy:
                f_div_baseline_name = str(
                    _fdiv_get_attr(config.train, "f_div_baseline", "old")
                ).lower()
                f_div_skip_uniform_forward = bool(
                    _fdiv_get_attr(config.train, "f_div_skip_uniform_forward", True)
                )
                fast_uniform_q = (
                    f_div_skip_uniform_forward
                    and f_div_baseline_name in {"old", "old_log_probs"}
                )
                if fast_uniform_q or i < config.train.gradient_accumulation_steps:
                    continue

            timesteps = sample["timesteps"]
            noised_latents = (1-timesteps) * sample['clean_latents'] + timesteps * sample['train_random_noise']
            if config.train.off_policy:
                getattr(transformer, "module", transformer).set_adapter('ema')
            with autocast():
                with torch.no_grad():
                    log_prob = compute_log_prob_awm_chunked(
                        transformer,
                        pipeline,
                        sample,
                        timesteps,
                        embeds,
                        pooled_embeds,
                        config,
                        noised_latents,
                        sample['clean_latents'],
                        sample['train_random_noise'],
                        weighting=config.train.weighting,
                        return_aux=False,
                    )
            sample['old_log_probs'] = log_prob.reshape(config.train.train_timesteps, config.train.batch_size)
            if config.train.off_policy:
                getattr(transformer, "module", transformer).set_adapter('default')

        for i, sample in tqdm(
            list(enumerate(samples_batched)),
            desc=f"Epoch {epoch}: training",
            position=0,
            disable=not accelerator.is_local_main_process,
        ):
            if config.train.cfg:
                # concat negative prompts to sample prompts to avoid two forward passes
                embeds = torch.cat(
                    [train_neg_prompt_embeds[:len(sample["prompt_embeds"])], sample["prompt_embeds"]]
                )
                pooled_embeds = torch.cat(
                    [train_neg_pooled_prompt_embeds[:len(sample["pooled_prompt_embeds"])], sample["pooled_prompt_embeds"]]
                )
            else:
                embeds = sample["prompt_embeds"]
                pooled_embeds = sample["pooled_prompt_embeds"]


            #  repeat embeds and pooled_embeds for batched sampling and training
            embeds = torch.cat([embeds] * config.train.train_timesteps, dim = 0)
            pooled_embeds = torch.cat([pooled_embeds] * config.train.train_timesteps, dim = 0)

            with accelerator.accumulate(transformer):

                timesteps = sample["timesteps"]
                noised_latents = (1-timesteps) * sample['clean_latents'] + timesteps * sample['train_random_noise']

                f_div_baseline_name = str(
                    _fdiv_get_attr(config.train, "f_div_baseline", "old")
                ).lower()
                f_div_skip_uniform_forward = bool(
                    _fdiv_get_attr(config.train, "f_div_skip_uniform_forward", True)
                )
                fast_uniform_q = (
                    f_div_skip_uniform_forward
                    and (not config.train.off_policy)
                    and f_div_baseline_name in {"old", "old_log_probs"}
                )

                if cross_rank_groups:
                    policy_terms = dict(cross_rank_policy_terms)
                    policy_terms["policy_grad_time"] = sample["fdiv_policy_grad"].unsqueeze(0).expand(
                        config.train.train_timesteps, -1,
                    )
                    policy_terms["ratio"] = torch.ones_like(sample["fdiv_policy_grad"])
                elif use_trajectory_fm_q:
                    if "trajectory_fm_scores" not in sample:
                        raise ValueError(
                            "f_div_model_source=trajectory_fm requires trajectory_fm_scores in samples."
                        )
                    policy_terms = _fdiv_compute_policy_terms(
                        None,
                        None,
                        sample["advantages"][:, 0],
                        config,
                        external_model_scores=sample["trajectory_fm_scores"],
                    )
                elif fast_uniform_q:
                    # On-policy + old baseline implies current log_prob == old_log_prob
                    # at the pre-update point, so Q is uniform and Pass 1 is redundant.
                    policy_terms = _fdiv_compute_policy_terms(
                        None,
                        None,
                        sample["advantages"][:, 0],
                        config,
                        force_uniform_model_distribution=True,
                    )
                else:
                    # Pass 1: collect full-group log-probs without keeping a training graph.
                    # Needed for off-policy behavior-normalized Q and group_mean baselines.
                    with autocast():
                        with torch.no_grad():
                            log_prob = compute_log_prob_awm_chunked(
                                transformer,
                                pipeline,
                                sample,
                                timesteps,
                                embeds,
                                pooled_embeds,
                                config,
                                noised_latents,
                                sample['clean_latents'],
                                sample['train_random_noise'],
                                weighting=config.train.weighting,
                                return_aux=False,
                            )

                    if not config.train.off_policy:
                        if i < config.train.gradient_accumulation_steps:
                            sample['old_log_probs'] = log_prob.reshape(
                                config.train.train_timesteps, config.train.batch_size
                            ).detach()
                    sample['log_probs'] = log_prob.reshape(
                        config.train.train_timesteps, config.train.batch_size
                    )

                    policy_terms = _fdiv_compute_policy_terms(
                        sample["log_probs"].detach(),
                        sample["old_log_probs"],
                        sample["advantages"][:, 0],
                        config,
                    )
                policy_loss = policy_terms["policy_loss"]
                ratio = policy_terms["ratio"]

                info["target_entropy"].append(policy_terms["target_entropy"])
                info["model_entropy"].append(policy_terms["model_entropy"])
                info["target_max_prob"].append(policy_terms["target_max_prob"])
                info["model_max_prob"].append(policy_terms["model_max_prob"])
                info["effective_w_max"].append(policy_terms["effective_w_max"])
                info["log_ratio_abs_mean"].append(policy_terms["log_ratio_abs_mean"])
                info["behavior_log_ratio_abs_mean"].append(
                    policy_terms["behavior_log_ratio_abs_mean"]
                )
                info["zero_signal_group_ratio"].append(
                    policy_terms["zero_signal_group_ratio"]
                )
                info["f_div_fast_uniform_q"].append(policy_terms["fast_uniform_q"])
                info["f_div_trajectory_q_enabled"].append(policy_terms["trajectory_q_enabled"])
                info["f_div_trajectory_q_rho"].append(policy_terms["trajectory_q_rho"])
                info["f_div_trajectory_q_power"].append(policy_terms["trajectory_q_power"])
                info["f_div_trajectory_q_score_abs_mean"].append(policy_terms["trajectory_q_score_abs_mean"])
                info["f_div_trajectory_q_score_std"].append(policy_terms["trajectory_q_score_std"])
                pq_diagnostics = _fdiv_distribution_diagnostics(
                    policy_terms["target_distribution"],
                    policy_terms["model_distribution"],
                    eps=float(_fdiv_get_attr(config.train, "f_div_eps", 1e-8)),
                )
                for diag_name, diag_value in pq_diagnostics.items():
                    info[f"f_div_{diag_name}"].append(diag_value)

                if accelerator.is_main_process:
                    print(
                        "f_div_kind",
                        policy_terms["f_div_kind"],
                        "baseline",
                        policy_terms["f_div_baseline"],
                        "model_source",
                        policy_terms.get("f_div_model_source", "train_logprob"),
                        "fast_uniform_q",
                        bool(policy_terms["fast_uniform_q"].detach().cpu().item()),
                        "trajectory_q",
                        bool(policy_terms["trajectory_q_enabled"].detach().cpu().item()),
                        "trajectory_q_power",
                        float(policy_terms["trajectory_q_power"].detach().cpu().item()),
                    )
                    print("target_distribution", policy_terms["target_distribution"])
                    print("model_distribution", policy_terms["model_distribution"])
                    print(
                        "pq_tv",
                        float(pq_diagnostics["pq_total_variation"].detach().cpu().item()),
                        "pq_js",
                        float(pq_diagnostics["pq_js"].detach().cpu().item()),
                        "pq_top1_match",
                        float(pq_diagnostics["pq_top1_match"].detach().cpu().item()),
                    )

                # Pass 2: recompute chunk-by-chunk and backward immediately so
                # only one micro-batch graph is live at a time.
                train_timesteps, train_batch_size, micro_batch_size, _ = _fdiv_resolve_chunking(
                    config, timesteps
                )
                normalizer = float(train_timesteps * train_batch_size)
                kl_loss_sum = None
                ema_kl_loss_sum = None

                for start in range(0, train_batch_size, micro_batch_size):
                    end = min(start + micro_batch_size, train_batch_size)
                    timestep_chunk = _fdiv_slice_time_batch(
                        timesteps, train_timesteps, train_batch_size, start, end
                    )
                    noised_latents_chunk = _fdiv_slice_time_batch(
                        noised_latents, train_timesteps, train_batch_size, start, end
                    )
                    clean_latents_chunk = _fdiv_slice_time_batch(
                        sample['clean_latents'], train_timesteps, train_batch_size, start, end
                    )
                    random_noise_chunk = _fdiv_slice_time_batch(
                        sample['train_random_noise'], train_timesteps, train_batch_size, start, end
                    )
                    embeds_chunk = _fdiv_slice_embeddings(
                        embeds, config, train_timesteps, train_batch_size, start, end
                    )
                    pooled_embeds_chunk = _fdiv_slice_embeddings(
                        pooled_embeds, config, train_timesteps, train_batch_size, start, end
                    )

                    with autocast():
                        log_prob_chunk, model_output_chunk, std_dev_chunk = compute_log_prob_awm(
                            transformer,
                            pipeline,
                            sample,
                            timestep_chunk,
                            embeds_chunk,
                            pooled_embeds_chunk,
                            config,
                            noised_latents_chunk,
                            clean_latents_chunk,
                            random_noise_chunk,
                            weighting=config.train.weighting,
                        )
                        policy_chunk_coeff = policy_terms["policy_grad_time"][:, start:end].reshape(-1)
                        chunk_loss = torch.sum(log_prob_chunk * policy_chunk_coeff)

                        if config.train.beta > 0:
                            with torch.no_grad():
                                with getattr(transformer, "module", transformer).disable_adapter():
                                    _, model_output_ref_chunk, _ = compute_log_prob_awm(
                                        transformer,
                                        pipeline,
                                        sample,
                                        timestep_chunk,
                                        embeds_chunk,
                                        pooled_embeds_chunk,
                                        config,
                                        noised_latents_chunk,
                                        clean_latents_chunk,
                                        random_noise_chunk,
                                        weighting=config.train.weighting,
                                    )
                            kl_chunk_sum = _fdiv_compute_kl_chunk_sum(
                                model_output_chunk,
                                model_output_ref_chunk,
                                std_dev_chunk,
                                config.train.kl_weight,
                            )
                            kl_loss_sum = kl_chunk_sum.detach() if kl_loss_sum is None else kl_loss_sum + kl_chunk_sum.detach()
                            chunk_loss = chunk_loss + config.train.beta * (kl_chunk_sum / normalizer)

                            if config.train.ema_beta > 0:
                                getattr(transformer, "module", transformer).set_adapter('ema')
                                with torch.no_grad():
                                    _, model_output_ema_chunk, _ = compute_log_prob_awm(
                                        transformer,
                                        pipeline,
                                        sample,
                                        timestep_chunk,
                                        embeds_chunk,
                                        pooled_embeds_chunk,
                                        config,
                                        noised_latents_chunk,
                                        clean_latents_chunk,
                                        random_noise_chunk,
                                        weighting=config.train.weighting,
                                    )
                                getattr(transformer, "module", transformer).set_adapter('default')
                                ema_kl_chunk_sum = _fdiv_compute_kl_chunk_sum(
                                    model_output_chunk,
                                    model_output_ema_chunk,
                                    std_dev_chunk,
                                    config.train.kl_ema_weight,
                                )
                                ema_kl_loss_sum = (
                                    ema_kl_chunk_sum.detach()
                                    if ema_kl_loss_sum is None
                                    else ema_kl_loss_sum + ema_kl_chunk_sum.detach()
                                )
                                chunk_loss = chunk_loss + config.train.ema_beta * (
                                    ema_kl_chunk_sum / normalizer
                                )

                    accelerator.backward(chunk_loss)

                kl_loss = kl_loss_sum / normalizer if kl_loss_sum is not None else None
                ema_kl_loss = ema_kl_loss_sum / normalizer if ema_kl_loss_sum is not None else None
                if config.train.beta > 0:
                    if config.train.ema_beta > 0:
                        loss = policy_loss + config.train.beta * kl_loss + config.train.ema_beta * ema_kl_loss
                    else:
                        loss = policy_loss + config.train.beta * kl_loss
                else:
                    loss = policy_loss

                info["clipfrac"].append(
                    torch.mean(
                        (
                            torch.abs(ratio - 1.0) > config.train.clip_range
                        ).float()
                    )
                )
                info["policy_loss"].append(policy_loss)
                if config.train.beta > 0:
                    info["kl_loss"].append(kl_loss)
                if config.train.beta > 0 and config.train.ema_beta > 0:
                    info["ema_kl_loss"].append(ema_kl_loss)

                info["loss"].append(loss)

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(
                        transformer_trainable_parameters, config.train.max_grad_norm
                    )
                    log_metrics({"grad_norm": grad_norm}, step=global_step)
                optimizer.step()
                if accelerator.sync_gradients and config.use_lora:
                    log_lora_dynamics(global_step)
                optimizer.zero_grad()

                # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                lr_scheduler.step()
                # log training-related stuff
                info = {k: torch.mean(torch.stack(v)) for k, v in info.items()}
                info = accelerator.reduce(info, reduction="mean")
                info.update({"epoch": epoch,  "lr": lr_scheduler.get_last_lr()[0]})
                log_metrics(info, step=global_step)
                global_step += 1
                info = defaultdict(list)
        if config.train.ema:
            ema.step(transformer_trainable_parameters, global_step)
        # make sure we did an optimization step at the end of the inner epoch
        training_end_time = time.time()
        training_time = training_end_time - training_start_time

        epoch_end_time = time.time()
        epoch_time = epoch_end_time - epoch_start_time
        
        # record the time of each stage
        log_metrics(
            {
                "training_time": training_time,
                "epoch_time": epoch_time,
            },
            step=global_step,
        )

        with torch.no_grad():
            if config.train.kl_ema_decay_type == 'constant':
                decay = config.train.kl_ema_decay
            elif config.train.kl_ema_decay_type == 'linear':
                decay = min(config.train.kl_ema_decay, 0.001 * global_step)
            if accelerator.is_main_process:
                print(f'current_step:{global_step}, decay:{decay}')
            for src_param, tgt_param in zip(
                transformer_trainable_parameters, ema_transformer_trainable_parameters, strict=True
            ):
                tgt_param.data.copy_(tgt_param.detach().data * decay + src_param.detach().clone().data * (1.0 - decay))

    # Release entrypoints have a finite budget. Evaluate and save the final
    # completed update without sampling another rollout.
    if global_step > 0:
        pipeline.transformer.eval()
        if last_eval_step != global_step:
            eval(pipeline, test_dataloader, text_encoders, tokenizers, config,
                 accelerator, global_step, eval_reward_fn, executor, autocast,
                 ema, transformer_trainable_parameters, tb_writer=tb_writer)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            save_ckpt(config.save_dir, transformer, global_step, accelerator,
                      ema, transformer_trainable_parameters, config)
        accelerator.wait_for_everyone()
    if tb_writer is not None:
        tb_writer.close()


if __name__ == "__main__":
    app.run(main)
