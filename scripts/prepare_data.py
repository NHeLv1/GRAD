"""Verify or copy the exact paper prompt splits from an authorized local source."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def verify_dataset(directory, benchmark=None):
    manifest = json.loads((ROOT / "config/data_manifest.json").read_text())
    for name, expected in manifest.items():
        if benchmark and not name.startswith(benchmark + "/"):
            continue
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; see docs/DATA.md")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected["sha256"]:
            raise ValueError(f"Dataset fingerprint mismatch: {path}; use the original split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Authorized original dataset directory")
    parser.add_argument("--destination", type=Path, default=ROOT / "dataset")
    parser.add_argument("--benchmark", choices=["geneval", "ocr", "pickscore"])
    args = parser.parse_args()
    if args.source:
        verify_dataset(args.source, args.benchmark)
        manifest = json.loads((ROOT / "config/data_manifest.json").read_text())
        for name in manifest:
            if args.benchmark and not name.startswith(args.benchmark + "/"):
                continue
            target = args.destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.read_bytes() != (args.source / name).read_bytes():
                    raise FileExistsError(target)
            else:
                shutil.copyfile(args.source / name, target)
    verify_dataset(args.destination, args.benchmark)
    print("Dataset fingerprints verified")


if __name__ == "__main__":
    main()
