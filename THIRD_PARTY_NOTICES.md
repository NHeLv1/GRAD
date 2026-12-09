# Third-Party Notices

This repository is released under the Apache License 2.0; see `LICENSE`. Existing upstream copyright headers are retained in modified source files.

Our implementation builds on [Advantage Weighted Matching (AWM)](https://arxiv.org/abs/2509.25050), which in turn credits [DDPO-PyTorch](https://github.com/kvablack/ddpo-pytorch) and [Flow-GRPO](https://github.com/yifan123/flow_grpo), as well as Hugging Face Diffusers SD3 pipelines. The GenEval reward-server source is included under its original MIT license (`licenses/reward-server-MIT.txt`), with evaluation logic derived from the [GenEval benchmark](https://github.com/djghosh13/geneval). OCR evaluation uses [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), and PickScore uses the public [PickScore_v1](https://huggingface.co/yuvalkirstain/PickScore_v1) checkpoint.

Pretrained model weights, benchmark prompt splits, and third-party dependencies remain subject to their respective upstream licenses and are not redistributed in this repository. Upstream repository references for external baselines are recorded in `baselines/upstream.json`.
