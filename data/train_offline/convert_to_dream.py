"""Render existing labeled diffusion states with the Dream chat template."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

from transformers import AutoTokenizer


USER = "<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
MARKERS = {
    "<|mdm_mask|>": "<|mask|>",
    "<|startoftext|>": "<|beginoftext|>",
    "<|eot_id|>": "<|im_end|>",
}
INITIAL_MASKS = {"h": 35, "n": 128}
DATA_DIR = Path("data/train_offline")
DEFAULT_DREAM_PATH = Path("hf_models/Dream-v0-Instruct-7B")


def convert(row, tokenizer, vocab_size):
    mode = row["mode"]
    if mode not in INITIAL_MASKS:
        raise ValueError(f"unexpected mode {mode!r}; expected h or n")
    raw = row["x_t_text"]
    if not raw.startswith(USER) or raw.count(ASSISTANT) != 1:
        raise ValueError("unexpected source chat boundaries")
    user, assistant = raw[len(USER):].split(ASSISTANT)
    if not user or (mode == "h" and assistant) or (mode == "n" and not assistant):
        raise ValueError("generation state in unexpected role")

    expected = row["x_t"].count(126336)
    mask_region = user if mode == "h" else assistant
    if mask_region.count("<|mdm_mask|>") != expected:
        raise ValueError("source token IDs and mask region disagree")
    if not math.isclose(float(row["t"]), 1 - expected / INITIAL_MASKS[mode], abs_tol=1e-6):
        raise ValueError("source progress disagrees with mask count")
    if not 0 <= float(row["y"]) <= 1:
        raise ValueError("invalid source value label")

    for source, target in MARKERS.items():
        user = user.replace(source, target)
        assistant = assistant.replace(source, target)
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
    )
    if not prefix.startswith("<|im_start|>system\n") or not prefix.endswith("<|im_start|>assistant\n"):
        raise ValueError("unexpected Dream chat template")
    text = prefix + assistant
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if ids.count(tokenizer.mask_token_id) != expected:
        raise ValueError("Dream mask count changed")
    if min(ids) < 0 or max(ids) >= vocab_size or 126336 in ids:
        raise ValueError("unexpected token ID")
    return dict(row, x_t=ids, token_ids=ids, x_t_text=text, tokenizer_family="dream", backbone_family="dream")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA_DIR / "tree_data.json")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "tree_data_dream.jsonl")
    parser.add_argument(
        "--dream-path",
        type=Path,
        default=Path(os.getenv("DREAM_PATH") or DEFAULT_DREAM_PATH),
        help="Local Dream model directory. Defaults to DREAM_PATH or hf_models/Dream-v0-Instruct-7B.",
    )
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("source and output must be different files")
    if not (args.dream_path / "config.json").is_file():
        parser.error(f"Dream model directory is missing config.json: {args.dream_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.dream_path, trust_remote_code=True, local_files_only=True)
    config = json.loads((args.dream_path / "config.json").read_text())
    if tokenizer.mask_token_id != config["mask_token_id"] or tokenizer.mask_token_id != 151666:
        raise ValueError("unexpected Dream mask ID")
    with args.source.open() as source:
        rows = json.load(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    counts = Counter()
    with temp.open("w", encoding="utf-8") as output:
        for idx, row in enumerate(rows):
            try:
                corrected = convert(row, tokenizer, config["vocab_size"])
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"source row {idx}: {exc}") from exc
            output.write(json.dumps(corrected, ensure_ascii=False) + "\n")
            mode = row["mode"]
            counts[f"{mode}_rows"] += 1
            counts[f"{mode}_rows_with_masks"] += row["t"] < 1
            if (idx + 1) % 20000 == 0:
                print(f"Validated {idx + 1}/{len(rows)} rows", flush=True)
    temp.replace(args.output)
    report = {"source": str(args.source), "dataset": str(args.output), "validated_rows": len(rows), **counts}
    args.output.with_name("conversion_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
