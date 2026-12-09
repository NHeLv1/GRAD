# Local release verification

Staged and checked 2026-12-02. The release is a standalone source candidate, not a remote publication.

## Checks completed

- Parsed every Python file and all JSON configurations.
- All 14 launch plans resolve without importing a diffusion model. Each sampling layout, number of training microbatches, accumulation count, and optimizer-update budget was checked. All seven-GPU profiles generate 1,736 images per sampling round.
- Verified all six data fingerprints against the archived original splits. No prompt records were copied into the release directory.
- CPU numerical/regression checks passed for forward/reverse KL, JS/alpha, uniform fast path, trajectory scores, group layouts, sharding and gradient coefficients. The checkpoint/runtime and generated rollout-reuse source parity tests passed.
- Synthetic GenEval JSON/JPEG transport and PickScore's in-process concurrent batching, alignment and error recovery passed.
- Scanned the staged files for internal machine paths/endpoints and credential-like strings. No checkpoint, model weight, raw log or private review history is included.

The local numerical checks used cached CPU PyTorch 2.10.0 and Python 3.12, rather than the paper's accelerator stack. Full Accelerate/DDP tests were skipped because Accelerate was absent from this local environment. Three real HTTP loopback tests were skipped because this environment prohibits binding a local port; the in-process PickScore test and synthetic Flask test did pass. PaddleOCR integration was not run. No GPU training was launched for this staged copy.

## Before public release

1. Verify the distribution permission and provenance of the inherited code, exact dataset splits, model checkpoint sources, author names, citation and paper URL. Package or provide the authorized prompt retrieval method.
2. Run a fresh clean-environment single-GPU smoke and seven-GPU smoke on the staged release, including the updated GenEval JSON transport and final evaluation/checkpoint behavior. Run the full CPU DDP and reward-server tests in that environment.
3. If all supplemental comparisons should be turnkey, port and test the RAM and Flow-GRPO adapters against the pinned upstream commits; this candidate includes their settings but not a direct launch command.
4. Review the release content, initialize a clean Git history (without the private research repository history), and publish only after the authors' approval.
