"""Portable launcher for the archived SD3.5-Medium experiment protocols."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.reproduce import profiles, settings


def validate(c, world):
    s, t = c["sample"], c["train"]
    global_batch = s["train_batch_size"] * world
    per_rank = s["train_batch_size"] * s["num_batches_per_epoch"]
    if global_batch % s["num_image_per_prompt"]:
        raise ValueError("Global sampling batch must include complete prompt groups")
    if per_rank != t["batch_size"] * t["num_batches_per_epoch"]:
        raise ValueError("Sampling and training batches do not cover the same images")
    if t["gradient_accumulation_steps"] != t["num_batches_per_epoch"]:
        raise ValueError("This profile expects one optimizer update per inner epoch")
    return per_rank * world


def main():
    index = profiles()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=sorted(index), nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Print resolved settings without loading models")
    parser.add_argument("--model", help="HF model ID or local Diffusers SD3.5-Medium snapshot")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--port", type=int, default=29500)
    parser.add_argument("--swanlab", action="store_true", help="Opt in to SwanLab; defaults to local mode")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(index, indent=2))
        return
    if not args.profile:
        parser.error("Choose a profile or use --list")
    for key, value in {"GRAD_MODEL": args.model, "GRAD_DATA_ROOT": args.data_root,
                       "GRAD_OUTPUT_DIR": args.output_dir, "GRAD_SEED": args.seed,
                       "GRAD_UPDATES": args.updates}.items():
        if value is not None:
            os.environ[key] = str(value.resolve() if isinstance(value, Path) else value)
    if args.swanlab:
        os.environ["GRAD_SWANLAB"] = "1"
    os.environ.setdefault("SWANLAB_MODE", "local")
    entry = index[args.profile]
    c = settings(args.profile)
    world = entry["world_size"]
    images = validate(c, world)
    out = Path(os.getenv("GRAD_OUTPUT_DIR", str(ROOT / "outputs" / args.profile))).resolve()
    os.environ["BASELINE_OUTPUT"] = str(out)  # shared rollout-reuse runtime
    os.environ["GRAD_OUTPUT_DIR"] = str(out)
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    accelerate_config = ROOT / "config" / ("accelerate_multi.yaml" if world > 1 else "accelerate_single.yaml")
    cmd = [sys.executable, "-m", "accelerate.commands.launch", "--config_file", str(accelerate_config), "--num_machines", "1",
           "--num_processes", str(world), "--mixed_precision", c["mixed_precision"],
           "--main_process_port", str(args.port)]
    if world > 1:
        cmd.append("--multi_gpu")
    cmd += [entry["trainer"], f"--config=config/reproduce.py:{args.profile}"]
    if args.plan:
        print(json.dumps(dict(profile=args.profile, world_size=world, rollout_images=images,
                              groups_per_rollout=images // c["sample"]["num_image_per_prompt"],
                              command=cmd, config=c), indent=2))
        return
    from prepare_data import verify_dataset
    verify_dataset(Path(c["dataset"]).parent, entry["benchmark"])
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output directory is not empty: {out}; choose a new --output-dir")
    out.mkdir(parents=True, exist_ok=True)
    (out / "launch_config.json").write_text(json.dumps(c, indent=2) + "\n")
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
