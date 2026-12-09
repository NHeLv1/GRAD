"""Behavior-normalized candidate distributions across DDP ranks."""
import torch
from flow_grpo.cross_rank_fdiv import candidate_layout


def validate_cross_rank_config(config, world_size):
    t,s=config.train,config.sample
    assert t.off_policy and t.num_inner_epochs==2
    assert t.f_div_model_source=='train_logprob' and t.f_div_baseline=='old'
    assert not t.f_div_skip_uniform_forward
    assert s.num_image_per_prompt>=2 and world_size*s.train_batch_size%s.num_image_per_prompt==0
    local=s.train_batch_size*s.num_batches_per_epoch
    assert local%t.batch_size==0
    assert local//t.batch_size==t.num_batches_per_epoch==t.gradient_accumulation_steps
    return False


def ordering(acc, records, k, check_prompts=False):
    gids=acc.gather(records['fdiv_group_ids']);cids=acc.gather(records['fdiv_candidate_ids'])
    keys=gids*k+cids;order=keys.argsort();count=keys.numel()
    if count%k or not torch.equal(keys[order],torch.arange(count,device=keys.device)):
        raise ValueError('Missing, duplicated or misaligned candidate IDs')
    if check_prompts:
        prompts=acc.gather(records['prompt_ids'])[order].reshape(-1,k,records['prompt_ids'].shape[-1])
        if not torch.equal(prompts,prompts[:,:1].expand_as(prompts)):
            raise ValueError('Cross-rank group contains different prompts')
    return order


def validate_layout(acc, records, config):
    validate_cross_rank_config(config,acc.num_processes)
    return ordering(acc,records,int(config.sample.num_image_per_prompt),True)


def prepare_dynamic_terms(acc, records, config, compute):
    """Exact chain-rule coefficients at the current policy, not a fixed-Q proxy.

    Scalar per-probe scores are gathered candidate-first, avoiding graph gather.
    DDP and Accelerate averaging are undone exactly as in the on-policy helper.
    """
    validate_cross_rank_config(config,acc.num_processes)
    order=ordering(acc,records,int(config.sample.num_image_per_prompt))
    current=acc.gather(records['current_log_probs'])[order].T.contiguous()
    behavior=acc.gather(records['behavior_log_probs'])[order].T.contiguous()
    advantages=acc.gather(records['advantages'][:,0])[order]
    if current.shape!=behavior.shape or current.shape[0]!=config.train.train_timesteps:
        raise ValueError('Inconsistent policy/behavior score probes')
    if not torch.isfinite(current).all() or not torch.isfinite(behavior).all():
        raise ValueError('Non-finite policy/behavior scores')
    terms=compute(current,behavior,advantages,config,distribution_batch_size=order.numel())
    inverse=torch.empty_like(order);inverse[order]=torch.arange(order.numel(),device=order.device)
    n=records['advantages'].shape[0];start=acc.process_index*n
    coeff=terms['policy_grad_time'][:,inverse][:,start:start+n].T
    terms['local_ratio']=terms['ratio'][inverse][start:start+n]
    coeff=coeff*(acc.num_processes*config.train.gradient_accumulation_steps)
    return terms,coeff.detach()


def batched_records(batches):
    names=['fdiv_group_ids','fdiv_candidate_ids','advantages','current_log_probs','behavior_log_probs']
    return {k:torch.cat([b[k] for b in batches],dim=0) for k in names}
