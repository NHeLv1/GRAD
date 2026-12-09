"""Dependency-free tests of the published experiment manifest and launcher."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from config.reproduce import profiles, settings
from train import validate


class Profiles(unittest.TestCase):
    def test_all_profiles(self):
        self.assertEqual(len(profiles()), 14)
        for name, entry in profiles().items():
            with self.subTest(name=name):
                c = settings(name)
                self.assertTrue((ROOT / entry["trainer"]).exists())
                self.assertFalse(c["swanlab_enabled"])
                self.assertEqual(c["reward_fn"], {entry["benchmark"]: 1.0})
                images = validate(c, entry["world_size"])
                if entry["world_size"] == 7:
                    self.assertEqual(images, 1736)
                    self.assertEqual(c["sample"]["num_image_per_prompt"], 28)
                else:
                    self.assertEqual(images, 768 if entry["benchmark"] == "pickscore" else 432)

    def test_reuse_budget(self):
        f = settings("pickscore_k28_grad")
        r = settings("pickscore_k28_reverse_kl")
        o = settings("pickscore_k28_reuse2")
        self.assertEqual(r["train"]["f_div_kind"], "reverse_kl")
        self.assertEqual({k:v for k,v in r["train"].items() if k != "f_div_kind"},
                         {k:v for k,v in f["train"].items() if k != "f_div_kind"})
        self.assertTrue(o["train"]["off_policy"])
        self.assertFalse(o["train"]["f_div_skip_uniform_forward"])
        self.assertEqual(o["train"]["num_inner_epochs"], 2)
        self.assertEqual(o["num_epochs"], 102)
        with patch.dict(os.environ, GRAD_UPDATES="7"):
            with self.assertRaises(ValueError): settings("pickscore_k28_reuse2")

    def test_launch_plan(self):
        output = subprocess.check_output([sys.executable, str(ROOT / "scripts/train.py"),
                                          "pickscore_k28_grad", "--plan", "--updates", "10"],
                                         text=True)
        plan = json.loads(output)
        self.assertEqual(plan["config"]["num_epochs"], 12)
        self.assertEqual(plan["groups_per_rollout"], 62)
        self.assertIn("--multi_gpu", plan["command"])

    def test_data_manifest(self):
        manifest = json.loads((ROOT / "config/data_manifest.json").read_text())
        self.assertEqual(len(manifest), 6)
        self.assertEqual(manifest["geneval/test_metadata.jsonl"]["lines"], 2212)
        for item in manifest.values():
            self.assertEqual(len(item["sha256"]), 64)
            self.assertGreater(item["lines"], 0)


if __name__ == "__main__":
    unittest.main()
