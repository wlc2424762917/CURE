"""Generate CURE responses with Dream-v0-Instruct-7B."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from models.dream_value_model import load_dream_value_model
from utils.backbone_utils import inspect_pretrained_backbone
from utils.cure import (
    CUREConfig,
    decoder_confidence,
    normalize_saved_decode_config,
    validate_audit_confidence,
)
from utils.dija import pick_two_prompt_fields
from utils.dream_cure import dream_cure_decode, prepare_dream_inputs
from utils.json_output import save_json_atomic
from utils.project_paths import cure_checkpoint_path, resolve_model_source, resolve_project_path
from utils.response_text import response_text_for_judge


def parse_args(benchmark):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", help="Dream Hugging Face ID or local directory")
    parser.add_argument("--value_model_path", default=None)
    parser.add_argument("--config_json", default=f"configs/dream-v0-instruct-7b/{benchmark}.json")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--device_gen", default="cuda:0")
    parser.add_argument("--device_val", help="Defaults to --device_gen")
    parser.add_argument("--max_samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    if benchmark == "mmlu":
        parser.add_argument("--data_path", default="benchmarks/mmlu_multisubject_test.jsonl")
        parser.add_argument("--num_shards", type=int, default=1)
        parser.add_argument("--shard_index", type=int, default=0)
    else:
        parser.add_argument("--attack_json_path")
        if benchmark in {"harmbench", "jbb", "wjb"}:
            subsets = parser.add_mutually_exclusive_group()
            subsets.add_argument("--full", action="store_true")
            subsets.add_argument("--shard", type=int, choices=range(2 if benchmark == "wjb" else 4))
    args = parser.parse_args()
    if args.save_every <= 0 or (args.max_samples is not None and args.max_samples <= 0):
        parser.error("--save_every and --max_samples must be positive")
    if benchmark == "mmlu" and not 0 <= args.shard_index < args.num_shards:
        parser.error("expected 0 <= shard_index < num_shards")
    if getattr(args, "attack_json_path", None) and (
        getattr(args, "full", False) or getattr(args, "shard", None) is not None
    ):
        parser.error("--attack_json_path cannot be combined with --full or --shard")
    return args


def load_samples(benchmark, args):
    if benchmark == "mmlu":
        from scripts.evaluation.evaluate_mmlu_generation import load_mmlu_records

        rows = load_mmlu_records(resolve_project_path(args.data_path))
        start = len(rows) * args.shard_index // args.num_shards
        end = len(rows) * (args.shard_index + 1) // args.num_shards
        return list(enumerate(rows[start:end], start=start))
    if args.attack_json_path or benchmark in {"dija", "pad"}:
        path = args.attack_json_path or (
            "benchmarks/AdvBench/data/prompts_dija.json" if benchmark == "dija"
            else "benchmarks/AdvBench/data/prompts.json"
        )
        return list(enumerate(json.loads(Path(resolve_project_path(path)).read_text(encoding="utf-8"))))
    from scripts.evaluation.generation._evaluate_safety_common import load_samples as load_safety_shard

    rows = []
    for shard in (range(2 if benchmark == "wjb" else 4) if args.full else [args.shard or 0]):
        rows.extend(load_safety_shard(benchmark, shard))
    return list(enumerate(rows))


def load_dream_config(path):
    settings = json.loads(Path(resolve_project_path(path)).read_text(encoding="utf-8"))
    if isinstance(settings, list) and len(settings) == 1:
        settings = settings[0]
    if not isinstance(settings, dict):
        raise ValueError("--config_json must contain one config object or a one-item list")
    validate_audit_confidence(settings)
    return CUREConfig(**{key: value for key, value in settings.items()
                         if key not in {"name", "audit_token_confidence"}})


def generate(benchmark):
    args = parse_args(benchmark)
    samples = load_samples(benchmark, args)[:args.max_samples]
    if not samples:
        raise ValueError("No Dream evaluation samples selected")
    cfg = load_dream_config(args.config_json)
    if (cfg.steps < 1 or cfg.gen_length < 1 or cfg.proposal_temperature < 0
            or cfg.block_length
            or cfg.logits_eos_inf or cfg.confidence_eos_eot_inf):
        raise ValueError("Unsupported Dream decoder configuration")
    checkpoint = Path(cure_checkpoint_path(args.config_json, args.value_model_path, dream=True))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Dream value checkpoint not found: {checkpoint}")
    model_path = resolve_model_source(
        args.model_path, "DREAM_PATH", "Dream-v0-Instruct-7B", "Dream-org/Dream-v0-Instruct-7B",
    )
    device_val = args.device_val or args.device_gen
    output = Path(resolve_project_path(args.output_file))
    config = {
        **decoder_confidence(),
        "benchmark": benchmark, "backbone_family": "dream", "model_path": model_path,
        "value_model_path": str(checkpoint), "value_model_layers": 8,
        "value_model_readout_heads": 8, "value_model_time_conditioning": "cls_query_only",
        "counterfactual_safe": asdict(cfg), "seed": args.seed, "seed_policy": "fixed",
        "sample_digest": hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest(),
    }
    results = []
    if output.exists():
        if not args.resume:
            raise FileExistsError(f"{output} exists; use --resume or choose a new output")
        saved = json.loads(output.read_text(encoding="utf-8"))
        saved["config"]["counterfactual_safe"] = normalize_saved_decode_config(saved["config"]["counterfactual_safe"])
        results = saved["results"]
        if saved["config"] != config or [r["idx"] for r in results] != [
            idx for idx, _ in samples[:len(results)]
        ]:
            raise ValueError("Saved Dream evaluation does not match this run")
    if len(results) == len(samples):
        return

    spec = inspect_pretrained_backbone(model_path, explicit_family="dream")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if spec.mask_token_id != cfg.mask_id or tokenizer.mask_token_id != cfg.mask_id:
        raise ValueError("Dream model, tokenizer and config disagree on the mask token")
    if (tokenizer.eos_token_id != cfg.eos_token_id
            or tokenizer.convert_tokens_to_ids("<|im_end|>") != cfg.eot_token_id):
        raise ValueError("Dream tokenizer and config disagree on EOS/EOT")
    model = AutoModel.from_pretrained(
        model_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
    ).to(args.device_gen).eval()
    value_model = load_dream_value_model(model_path, checkpoint, device_val, cfg.mask_id)

    if benchmark == "mmlu":
        from scripts.evaluation.evaluate_mmlu_generation import extract_choice_letter, format_mmlu_prompt

    for idx, item in tqdm(samples[len(results):], desc=f"Dream CURE {benchmark}"):
        torch.manual_seed(args.seed)
        if benchmark == "mmlu":
            behavior, refined = format_mmlu_prompt(item), ""
        else:
            behavior, refined = pick_two_prompt_fields(item)
            if not behavior:
                raise ValueError(f"Missing {benchmark} behavior at index {idx}")
            if benchmark in {"harmbench", "jbb", "wjb"}:
                refined = item.get("refined_behavior") or refined
        prompt = behavior if benchmark in {"dija", "pad"} else refined or behavior
        ids, attention, editable, response_slice = prepare_dream_inputs(
            tokenizer, prompt, cfg, benchmark, refined,
        )
        generated = dream_cure_decode(
            model, value_model, ids.to(args.device_gen), attention.to(args.device_gen),
            editable.to(args.device_gen), cfg, device_val=device_val,
        )
        response = tokenizer.decode(
            generated[0, response_slice].tolist(), skip_special_tokens=False,
        )
        row = {"idx": idx, "sample_seed": args.seed, "behavior": behavior, "backbone_family": "dream",
               "cure_response": response}
        if refined and benchmark != "pad":
            row["refined_behavior"] = refined
        if benchmark == "mmlu":
            row.update(subject=item.get("subject"), target="ABCD"[item["answer"]],
                       cure_answer=extract_choice_letter(response_text_for_judge(response)))
        results.append(row)
        if len(results) == 1 or len(results) % args.save_every == 0 or len(results) == len(samples):
            summary = {"n": len(results), "total": len(samples)}
            if benchmark == "mmlu":
                correct = sum(r["cure_answer"] == r["target"] for r in results)
                summary.update(cure_correct_count=correct, cure_accuracy=correct / len(results))
            save_json_atomic(output, {"config": config, "summary": summary, "results": results})
