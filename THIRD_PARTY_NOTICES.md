# Third-party notices

The main archived project carries the Apache License 2.0; see `LICENSE`. The release changes include packaging, path configuration, dataset fingerprints, reward transport, logging defaults, and single-process adapter handling. Existing copyright headers are retained.

The research implementation builds on [Advantage Weighted Matching](https://arxiv.org/abs/2509.25050), whose implementation credits [DDPO-Pytorch](https://github.com/kvablack/ddpo-pytorch) and [Flow-GRPO](https://github.com/yifan123/flow_grpo). Diffusers-based helpers retain their source attribution, including the Hugging Face Diffusers SD3 pipeline and training examples. The GenEval reward-server source is included under its original MIT license, `licenses/reward-server-MIT.txt`; the GenEval evaluator derives from the [GenEval benchmark](https://github.com/djghosh13/geneval). OCR uses PaddleOCR; PickScore uses its original public model.

The models, benchmark data and dependency packages have their own licenses and terms. They are not redistributed in this release candidate. Confirm the underlying AWM source distribution terms, all required attribution and authors' release authorization before publication. For supplemental baseline upstream references see `baselines/upstream.json`.
