# Supplemental PickScore baseline records

These JSON snapshots hold the run settings for the additional Flow-GRPO and RAM comparisons, with machine paths and private run names replaced. The original upstream repository and commits are recorded in `upstream.json`.

RAM used the cross-rank K=28 implementation; the production setting generates 1,736 images per rollout. Flow-GRPO used the FP32 path following its precision diagnostic. Preserve the methods' respective sampling, loss and precision protocols when reproducing these snapshots; do not equate equal update counts with equal sample or wall-clock budgets.

These are reproducibility records, not turnkey launch profiles. Their method-specific training adapters still need to be packaged and verified in a fresh environment before shipping them as official reproduction entry points.
