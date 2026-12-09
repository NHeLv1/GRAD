# Dataset preparation

The trainer expects the original prompt splits under a user-supplied dataset root. The six files are not bundled in this release candidate because they may contain benchmark-derived prompts subject to separate distribution terms. They must be obtained from an authorized source before training.

| Benchmark | Train file / rows | Test file / rows |
|---|---|---|
| GenEval | `geneval/train_metadata.jsonl` / 50,000 | `geneval/test_metadata.jsonl` / 2,212 |
| OCR | `ocr/train.txt` / 19,648 | `ocr/test.txt` / 1,018 |
| PickScore | `pickscore/train.txt` / 25,432 | `pickscore/test.txt` / 2,048 |

The row counts include repetitions in the archived split. Repeated evaluation prompts are not independent training seeds. The GenEval metadata format is the original evaluator's JSONL with `prompt`, `tag` and object constraints. OCR and PickScore use one prompt per line. OCR targets are quoted text within the prompt.

Verify and copy the original train/test split from a directory that you are permitted to access:

```bash
python scripts/prepare_data.py --source /path/to/original/dataset --destination dataset
python scripts/prepare_data.py --destination dataset
```

`config/data_manifest.json` records the exact SHA-256 fingerprints and line counts of the archived splits. The launcher checks the selected benchmark's files before it starts GPU processes. The exact prompt files and an authorized retrieval method remain part of the public-release checklist; substituting a different publicly available split is a different evaluation protocol.
