# Dataset Preparation

Following [AWM](https://arxiv.org/abs/2509.25050) and [Flow-GRPO](https://github.com/yifan123/flow_grpo), the trainer expects the standard GenEval, OCR, and PickScore prompt splits under a user-supplied dataset root:

| Benchmark | Train file / rows | Test file / rows |
|---|---|---|
| GenEval | `geneval/train_metadata.jsonl` / 50,000 | `geneval/test_metadata.jsonl` / 2,212 |
| OCR | `ocr/train.txt` / 19,648 | `ocr/test.txt` / 1,018 |
| PickScore | `pickscore/train.txt` / 25,432 | `pickscore/test.txt` / 2,048 |

The GenEval metadata files use the official evaluator's JSONL schema (`prompt`, `tag`, and object constraints). OCR and PickScore use one prompt per line, with OCR target strings enclosed in quotation marks within each prompt.

To copy and verify the prompt splits against the expected checksums:

```bash
python scripts/prepare_data.py --source /path/to/original/dataset --destination dataset
python scripts/prepare_data.py --destination dataset
```

`config/data_manifest.json` records the SHA-256 fingerprints and line counts of the benchmark splits used in our experiments, and the launcher verifies the selected benchmark's files before starting distributed workers.
