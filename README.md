# GRAD: Reward-Tilted Group Distribution Matching

Official-code release candidate for **Reward-Tilted Group Distribution Matching for Efficient Diffusion Optimization** (AAAI 2027). GRAD optimizes a finite, prompt-conditioned group distribution against a reward-tilted target. The implementation supports KL, reverse KL, Jensen–Shannon and alpha divergences, on-policy uniform-Q training and trajectory-based Q, and multi-GPU groups without requiring each full group to fit on a single device.

This repository is prepared from the actual experiment implementation. The numerical training profiles are reconstructed from the recorded run configurations, rather than from historical default configuration factories. See [reproduction details](docs/REPRODUCIBILITY.md) for distinctions between the original paper and seven-GPU experiments.

## Installation

Linux, Python 3.10, PyTorch 2.6, SD3.5-Medium. Install the PyTorch build appropriate for your GPU before the remaining dependencies. For vendor-specific accelerator images retain their supplied PyTorch, torchvision and communication libraries; install `requirements-core.txt` instead of `requirements.txt` to avoid replacing the device-specific framework. The core dependency versions are from the archived seven-GPU run.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Obtain access to the [Stable Diffusion 3.5 Medium model](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) and set `GRAD_MODEL` to its repository ID or a local Diffusers snapshot. Model weights are not redistributed. See [dataset preparation](docs/DATA.md) and [reward setup](docs/REWARDS.md) before training.

## Train

```bash
python scripts/train.py --list
python scripts/train.py pickscore_k28_grad --plan
```

First start the relevant reward scorer as described in [docs/REWARDS.md](docs/REWARDS.md), then run:

```bash
export PICKSCORE_SERVER_URL=http://127.0.0.1:18087
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 python scripts/train.py pickscore_k28_grad \
    --model /path/to/sd35-medium --data-root /path/to/dataset --updates 100

# AWM under the corresponding archived seven-GPU configuration
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 python scripts/train.py pickscore_k28_awm \
    --model /path/to/sd35-medium --data-root /path/to/dataset --updates 100

# Original single-GPU profile
CUDA_VISIBLE_DEVICES=0 python scripts/train.py geneval_single_grad \
    --model /path/to/sd35-medium --data-root /path/to/dataset --updates 200
```

Replace `pickscore` with `geneval` or `ocr` for the other benchmarks and select the corresponding reward server. `--output-dir` chooses a fresh output location and `--seed` overrides the recorded seed. The launcher writes a resolved configuration and keeps TensorBoard local. `--swanlab` optionally enables SwanLab (install `swanlab` separately); set `SWANLAB_MODE=online` only if you want to upload your metrics.

## Where the method lives

| File | Purpose |
|---|---|
| `scripts/train_sd3_awm_f_divergence.py` | GRAD target, model distribution, f-divergence, coefficient and training loop |
| `flow_grpo/cross_rank_fdiv.py` | Complete group reconstruction and distributed gradient scaling |
| `scripts/train_sd3_awm.py` | AWM baseline |
| `config/profiles/` | Recorded single-/seven-GPU profiles for all three rewards |
| `extensions/rollout_reuse/` | Reverse-KL and two-update rollout reuse experiment adapters |
| `flow_grpo/rewards.py` | Shared GenEval, OCR and PickScore adapters |
| `tests/` | Numerical, sampler, transport and configuration checks |

## Tests

```bash
python tests/test_release_profiles.py
python tests/test_cross_rank_fdiv.py
python tests/test_reverse_kl.py
python -m unittest discover -s tests -p 'test_pickscore_remote.py'
PYTHONPATH=. python extensions/rollout_reuse/test_offpolicy.py
```

The distributed checks use CPU/Gloo and require a PyTorch build with distributed support; they do not load a diffusion model. The OCR tests need the OCR environment; the GenEval transport test needs Flask and Pillow. The [local release verification](docs/VERIFICATION.md) distinguishes checks run on the staged code from historical GPU run evidence.

## Citation and licensing

Please cite the AAAI 2027 paper, *Reward-Tilted Group Distribution Matching for Efficient Diffusion Optimization*. Full author metadata and the permanent paper URL will be added before public release. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

This is a local release candidate; public publication, data redistribution approval, and final author/citation metadata remain to be completed.
