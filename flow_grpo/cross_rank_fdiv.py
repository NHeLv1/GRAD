"""Precompute candidate gradients for fixed-Q f-divergence across DDP ranks.

Only scalar scores and candidate metadata are gathered; model graphs stay local.
"""
import torch


def candidate_layout(batch_index, rank, world_size, local_batch_size, group_size, device):
    total = world_size * local_batch_size
    if total % group_size:
        raise ValueError("Global sampling batch must contain complete groups")
    positions = rank * local_batch_size + torch.arange(local_batch_size, device=device)
    return (batch_index * (total // group_size) + positions // group_size,
            positions % group_size)


def validate_cross_rank_config(config, world_size):
    train, sample = config.train, config.sample
    if train.off_policy:
        raise ValueError("Cross-rank fixed-Q mode currently requires on-policy sampling")
    source = str(getattr(train, "f_div_model_source", "train_logprob")).lower()
    trajectory = source in {"trajectory_fm", "traj_fm", "sampling_velocity", "sampling_velocity_fm"}
    if not trajectory and (source != "train_logprob" or
            str(getattr(train, "f_div_baseline", "old")).lower() not in {"old", "old_log_probs"} or
            not getattr(train, "f_div_skip_uniform_forward", True)):
        raise ValueError("Cross-rank mode supports uniform old-baseline Q or trajectory-FM Q only")
    k = int(sample.num_image_per_prompt)
    if k < 2 or world_size * sample.train_batch_size % k:
        raise ValueError("Global sampling batch must be divisible by K >= 2")
    local_count = sample.train_batch_size * sample.num_batches_per_epoch
    if train.batch_size <= 0 or local_count % train.batch_size:
        raise ValueError("Local epoch size must be divisible by the training batch size")
    batches = local_count // train.batch_size
    if batches != train.num_batches_per_epoch or batches != train.gradient_accumulation_steps:
        raise ValueError("Cross-rank fixed-Q mode requires exactly one optimizer update per sampling epoch")
    return trajectory


def prepare_cross_rank_terms(accelerator, samples, config, compute_policy_terms):
    """Return epoch diagnostics and local per-time score-gradient coefficients.

    Global loss is averaged over all epoch groups. Each local backward is divided
    by accumulation_steps and DDP then averages over ranks. Multiplying by both
    factors makes the accumulated gradient equal the global group-mean objective.
    """
    trajectory = validate_cross_rank_config(config, accelerator.num_processes)
    k = int(config.sample.num_image_per_prompt)
    group_ids = accelerator.gather(samples["fdiv_group_ids"])
    candidate_ids = accelerator.gather(samples["fdiv_candidate_ids"])
    keys = group_ids * k + candidate_ids
    order = torch.argsort(keys)
    count = keys.numel()
    if count % k or not torch.equal(keys[order], torch.arange(count, device=keys.device)):
        raise ValueError("Missing, duplicated or misaligned cross-rank candidate IDs")
    prompts = accelerator.gather(samples["prompt_ids"])[order].reshape(-1, k, samples["prompt_ids"].shape[-1])
    if not torch.equal(prompts, prompts[:, :1].expand_as(prompts)):
        raise ValueError("Candidates within a cross-rank group have different prompts")
    advantages = accelerator.gather(samples["advantages"][:, 0])[order]
    scores = accelerator.gather(samples["trajectory_fm_scores"])[order] if trajectory else None
    terms = compute_policy_terms(
        None, None, advantages, config,
        force_uniform_model_distribution=not trajectory,
        external_model_scores=scores,
        distribution_batch_size=count,
    )
    # Undo the sort to rank-major epoch order, then select this rank's entries.
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(count, device=order.device)
    local_count = samples["advantages"].shape[0]
    start = accelerator.process_index * local_count
    per_time = terms["policy_grad_time"][0][inverse][start:start + local_count]
    scale = accelerator.num_processes * config.train.gradient_accumulation_steps
    return terms, (per_time * scale).detach()
