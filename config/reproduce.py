"""Load the archived numerical settings with machine-local paths supplied by the user."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def profiles():
    return json.loads((ROOT / "config/index.json").read_text())


def settings(name):
    entry = profiles()[name]
    c = json.loads((ROOT / f"config/profiles/{name}.json").read_text())
    data = Path(os.getenv("GRAD_DATA_ROOT", str(ROOT / "dataset"))).resolve()
    output = Path(os.getenv("GRAD_OUTPUT_DIR", str(ROOT / "outputs" / name))).resolve()
    c["dataset"] = str(data / entry["benchmark"])
    c["pretrained"]["model"] = os.getenv("GRAD_MODEL", c["pretrained"]["model"])
    c["run_name"] = os.getenv("GRAD_RUN_NAME", name)
    c["logdir"] = str(output / "logs")
    c["save_dir"] = str(output)
    c["swanlab_enabled"] = os.getenv("GRAD_SWANLAB", "0") == "1"
    c["seed"] = int(os.getenv("GRAD_SEED", str(c["seed"])))
    updates = int(os.getenv("GRAD_UPDATES", str(entry["updates"])))
    inner = c["train"]["num_inner_epochs"]
    if updates <= 0 or updates % inner:
        raise ValueError(f"Updates must be positive and divisible by {inner}")
    # The original training loop uses the first two epochs for data warmup.
    c["num_epochs"] = updates // inner + 2
    if "rkl_max_updates" in c:
        c["rkl_max_updates"] = updates
    return c


def get_config(name="pickscore_k28_grad"):
    from ml_collections import ConfigDict
    return ConfigDict(settings(name))
