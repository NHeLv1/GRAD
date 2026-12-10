# GRAD: Reward-Tilted Group Distribution Matching

Official PyTorch implementation of **Reward-Tilted Group Distribution Matching for Efficient Diffusion Optimization** (AAAI 2027).

**Authors:** Qi Shen, Zikang Li, Bo Xiao (School of Artificial Intelligence, Beijing University of Posts and Telecommunications)

**Paper:** [Extended Version (PDF — full paper with proofs & technical appendices)](paper/GRAD_Extended_Version.pdf)

GRAD projects continuous KL-regularized policy improvement onto finite prompt-conditioned candidate groups and matches the model-induced candidate distribution to a reward-tilted target via general $f$-divergences (supporting forward KL, reverse KL, Jensen–Shannon, and $\alpha$-divergences, an analytical uniform-$Q$ fast path for single-update on-policy training, non-uniform $Q$ under rollout reuse, and cross-rank multi-GPU candidate groups). See [experiment configurations](docs/REPRODUCIBILITY.md) for single-GPU and distributed $K=28$ profiles.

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

The distributed checks use CPU/Gloo and require a PyTorch build with distributed support; they do not load a diffusion model. The OCR tests require the OCR environment, and the GenEval transport test requires Flask and Pillow.

## Citation and License

If you find this code or our paper useful, please cite:

```bibtex
@inproceedings{shen2027grad,
  title={Reward-Tilted Group Distribution Matching for Efficient Diffusion Optimization},
  author={Shen, Qi and Li, Zikang and Xiao, Bo},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

This project is licensed under the Apache License 2.0 — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
