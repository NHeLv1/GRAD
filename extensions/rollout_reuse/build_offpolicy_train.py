"""Reuse the deployed trainer, inserting dynamic cross-rank Q and rollout reuse."""
from pathlib import Path


def generate(source):
    def replace(a,b):
        nonlocal source
        assert source.count(a)==1,(a[:90],source.count(a));source=source.replace(a,b)
    replace('from flow_grpo.cross_rank_fdiv import candidate_layout, validate_cross_rank_config, prepare_cross_rank_terms',
            'from offpolicy_groups import candidate_layout, validate_cross_rank_config, validate_layout, prepare_dynamic_terms, batched_records')
    replace('from rkl_runtime import RKLRuntime, RKLWriter, RKLStop',
            'from rkl_runtime import RKLWriter, RKLStop\nfrom offpolicy_runtime import OffPolicyRuntime as RKLRuntime')
    a=source.index('            cross_rank_policy_terms = None\n')
    b=source.index('            del samples["rewards"]',a)
    source=source[:a]+'''            validate_layout(accelerator, samples, config)
'''+source[b:]
    indent=lambda s: '\n'.join('    '+l if l else l for l in s.split('\n'))
    replace(indent('''                if cross_rank_groups:
                    policy_terms = dict(cross_rank_policy_terms)
                    policy_terms["policy_grad_time"] = sample["fdiv_policy_grad"].unsqueeze(0).expand(
                        config.train.train_timesteps, -1,
                    )
                    policy_terms["ratio"] = torch.ones_like(sample["fdiv_policy_grad"])'''),
indent('''                if cross_rank_groups:
                    policy_terms = dict(cross_rank_policy_terms)
                    policy_terms["policy_grad_time"] = sample["fdiv_policy_grad_time"].T
                    policy_terms["ratio"] = sample["fdiv_behavior_ratio"]'''))
    # Do not print entire distributions hundreds of times per update.
    replace('                    if accelerator.is_main_process:\n                        print(\n                            "f_div_kind",',
            '                    if accelerator.is_main_process and i == 0:\n                        print(\n                            "f_div_kind",') if '                    if accelerator.is_main_process:\n                        print(\n                            "f_div_kind",' in source else None
    # Locate by the unique training description, not the probe-generation loop.
    marker='                desc=f"Epoch {epoch}: training",'
    m=source.index(marker)
    begin=source.rfind('            for i, sample in tqdm(',0,m)
    end=source.index('            # make sure we did an optimization step',m)
    block=source[begin:end]
    prelude='''            def collect_scores(adapter, destination):
                transformer.module.set_adapter(adapter)
                try:
                    for probe_sample in samples_batched:
                        probe_embeds = probe_sample["prompt_embeds"]
                        probe_pooled = probe_sample["pooled_prompt_embeds"]
                        if config.train.cfg:
                            raise ValueError("This off-policy protocol requires train.cfg=False")
                        probe_embeds = torch.cat([probe_embeds] * config.train.train_timesteps, dim=0)
                        probe_pooled = torch.cat([probe_pooled] * config.train.train_timesteps, dim=0)
                        probe_t = probe_sample["timesteps"]
                        probe_x = (1-probe_t)*probe_sample["clean_latents"] + probe_t*probe_sample["train_random_noise"]
                        with autocast(), torch.no_grad():
                            score = compute_log_prob_awm_chunked(transformer, pipeline, probe_sample, probe_t,
                                probe_embeds, probe_pooled, config, probe_x, probe_sample["clean_latents"],
                                probe_sample["train_random_noise"], weighting=config.train.weighting, return_aux=False)
                        probe_sample[destination] = score.reshape(config.train.train_timesteps, -1).T.detach()
                finally:
                    transformer.module.set_adapter('default')

            # Same images, rewards, advantages and diffusion probes are reused.
            # The sampled EMA behavior remains fixed throughout both updates.
            collect_scores('ema', 'behavior_log_probs')
            for inner_update in range(config.train.num_inner_epochs):
                runtime.check_stop()
                info = defaultdict(list)
                collect_scores('default', 'current_log_probs')
                cross_rank_policy_terms, all_coeff = prepare_dynamic_terms(
                    accelerator, batched_records(samples_batched), config, _fdiv_compute_policy_terms)
                offset = 0
                for record in samples_batched:
                    n = record["advantages"].shape[0]
                    record["fdiv_policy_grad_time"] = all_coeff[offset:offset+n]
                    record["fdiv_behavior_ratio"] = cross_rank_policy_terms["local_ratio"][offset:offset+n]
                    offset += n
                runtime.before_update(inner_update, cross_rank_policy_terms)
'''
    source=source[:begin]+prelude+''.join('    '+l if l.strip() else l for l in block.splitlines(keepends=True))+'''                runtime.after_pass()
'''+source[end:]
    return source.replace('# Generated by build_reverse_train.py; original loss functions retained.',
                          '# Generated by build_offpolicy_train.py; original f-divergence loss retained.')


if __name__=='__main__':
    import sys
    here=Path(__file__).parent
    (here/'train_offpolicy_pickscore.py').write_text(generate(Path(sys.argv[1]).read_text()))
