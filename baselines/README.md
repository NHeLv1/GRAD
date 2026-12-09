# External PickScore Baseline Configurations

These JSON snapshots record the run configurations used for the external `Flow-GRPO` and `RAM` PickScore comparisons ($K=28$, `1,736` fresh training images per rollout round). The pinned upstream repositories and commit hashes are listed in `upstream.json`.

- **RAM** uses cross-rank $K=28$ group sampling in FP16 with 20 rollout steps and native guidance scale 2.0.
- **Flow-GRPO** uses FP32 precision with 10 rollout steps, native guidance scale 4.5, and two optimizer updates per rollout round.

Use these configuration records together with the pinned upstream repositories in `upstream.json` and align comparisons by generated training-image budget as described in the paper.
