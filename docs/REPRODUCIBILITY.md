# Experiment Configurations

The JSON profiles in `config/profiles/` specify the model, optimizer, sampling, LoRA, EMA, timestep, and objective settings for our single-GPU and distributed $K=28$ experiments.

| Profile family | Training GPUs | Group size $K$ | Images / sampling round | Groups / round | Updates / round |
|---|---:|---:|---:|---:|---:|
| GenEval single | 1 | 6 | 432 | 72 | 1 |
| OCR single | 1 | 6 | 432 | 72 | 1 |
| PickScore single | 1 | 8 | 768 | 96 | 1 |
| All K28 on-policy | 7 | 28 | 1,736 | 62 | 1 |
| PickScore reuse2 | 7 | 28 | 1,736 | 62 | 2 |

In the $K=28$ protocol (7 training GPUs + 1 dedicated reward GPU), each training GPU samples 4 images per prompt group to form a 28-sample group across the 7 ranks. The training microbatch is 2 images per rank with 124 gradient accumulation steps. Paired `awm` and `grad` profiles share the same benchmark, optimizer, schedule, batching, LoRA, and regularization settings (`seed=42`).

- **Divergence choices:** For on-policy GRAD, the default profile uses `f_div_model_source=train_logprob` with `f_div_skip_uniform_forward=True` (the analytical uniform-$Q$ fast path). Reverse KL (`pickscore_k28_reverse_kl`) sets `f_div_kind=reverse_kl`; Jensen–Shannon and $\alpha$-divergence use `js` and `alpha` (with `f_div_alpha`). Trajectory-level score evaluation (`trajectory_fm`) is also supported via explicit configuration flags.
- **Two-update rollout reuse:** `pickscore_k28_reuse2` performs two optimizer updates per frozen rollout and recomputes the non-uniform model distribution $Q$ before the second update (requiring an even update budget). When comparing against one-update schedules, track both optimizer updates and generated training images (`1,736` fresh images per rollout round).
- **Epoch and evaluation accounting:** Following the upstream training loop, the first two warm-up epochs are skipped without image generation; `scripts/train.py` automatically translates `--updates` into the corresponding epoch count and evaluates/saves the final completed update at termination.

## Additional Baselines

The AWM baseline is directly runnable via `scripts/train.py` (e.g., `pickscore_k28_awm`). For the external PickScore baselines (`Flow-GRPO` and `RAM`), exact configuration snapshots and pinned upstream repository commits are documented in [baselines/README.md](../baselines/README.md).
