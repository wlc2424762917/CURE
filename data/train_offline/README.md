# Quickstart training data

`tree_data.json` is a JSON array of training records tracked with Git LFS.
From the repository root, run `git lfs install` and
`git lfs pull --include="data/train_offline/tree_data.json"` to fetch it.
For a dataset stored elsewhere, pass its path with `--data_file`.

## Convert the LLaDA data to Dream tokens

From the repository root, run the converter in the training environment.
It reads `DREAM_PATH` when set and otherwise uses
`hf_models/Dream-v0-Instruct-7B`, the model folder in the root README.

```bash
python data/train_offline/convert_to_dream.py
```

The converter reads `data/train_offline/tree_data.json` and writes
`data/train_offline/tree_data_dream.jsonl` and `conversion_report.json`
in the same directory. Use `--source`, `--output`, or `--dream-path`
to override the defaults.
