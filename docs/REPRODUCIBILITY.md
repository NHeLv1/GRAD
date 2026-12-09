# Experiment configurations

The JSON files in `config/profiles/` preserve the recorded model, optimizer, sampling, LoRA, EMA, timestep and objective settings. Machine-specific data/model/output paths, run names, cloud logging and wall-clock run controls were replaced with portable settings; the default training budget is finite. The source trainers are from the later multi-GPU working implementation, not a bit-for-bit checkout of the earlier single-GPU runs.

| Profile family | GPUs | Group size K | Images / sampling round | Groups / round | Updates / round |
|---|---:|---:|---:|---:|---:|
| GenEval single | 1 | 6 | 432 | 72 | 1 |
| OCR single | 1 | 6 | 432 | 72 | 1 |
| PickScore single | 1 | 8 | 768 | 96 | 1 |
| All K28 on-policy | 7 | 28 | 1,736 | 62 | 1 |
| PickScore reuse2 | 7 | 28 | 1,736 | 62 | 2 |

The K28 protocol samples four images per GPU per sampling batch, forming one group across seven GPUs. The training microbatch is two images per rank with 124 accumulation steps. Use the AWM and GRAD profiles for the same benchmark rather than changing group size independently. The archived original single-device profiles have different LR decay schedules; they are retained for provenance, not presented as identical hyperparameter sweeps. The default seed is 42. Hardware, precision, model revisions and library builds can affect exact reproducibility.

`pickscore_k28_reverse_kl` changes the divergence from the on-policy forward KL profile; `pickscore_k28_reuse2` uses two optimization passes per rollout and recomputes the non-uniform policy distribution. The latter requires an even update budget. These adapters preserve the original experiment-specific runtime/checkpoint logic. Under equal generated-image budgets reuse2 performs more optimizer updates; under equal update budgets it generates fewer images. Report both axes when comparing.

For on-policy GRAD, the main profile uses `f_div_model_source=train_logprob` and `f_div_skip_uniform_forward=True` (uniform-Q shortcut where applicable). The implementation also includes `trajectory_fm`. Change the explicit config fields for ablations and record the resulting configuration. Reverse KL uses `f_div_kind=reverse_kl`, JS `js`, and alpha divergence `alpha` with `f_div_alpha`. Do not interpret these exposed choices as completed experiments unless there is a recorded run.

Original training loops skip the first two epochs without generating images. The launcher translates the requested update count into epochs, including this warm-up. Core on-policy evaluation is performed at the start of a scheduled epoch. For finite release runs, the core trainers additionally evaluate and save the terminal completed update without another rollout. This is a run-control change, not an optimization change. The reuse adapters have their own update-level evaluation/checkpoint controls. Compare only recorded evaluations within the stated budget.

## Other baselines

The AWM baseline is directly runnable from this repository. Additional PickScore comparisons used Flow-GRPO and RAM. Their exact archived settings and pinned upstream references are in [baselines](../baselines/README.md). The upstream model code and project-specific launch adapters for these two methods are not yet packaged as a portable reproduction path in this candidate. The diffusion-NFT comparison is likewise not included. This separation avoids claiming a tested release entry point for methods that need additional porting.
