import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.cure import (
    decoder_confidence,
    CUREConfig,
    normalize_saved_decode_config,
    read_suppress_eos,
    validate_audit_confidence,
    validate_resume_confidence,
)
from utils.json_output import save_json_atomic
from utils.low_cost_cure import generator_feature_cure_decode
from utils.modeling_llada import LLaDAModelLM
from utils.project_paths import cure_checkpoint_path, DEFAULT_LLADA_SOURCE, resolve_model_source, resolve_project_path
from utils.response_text import response_text_for_judge
from utils.value_model_loader import (
    add_value_model_args,
    apply_value_model_runtime_args,
    load_value_model_from_checkpoint,
)




def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_mmlu_records(path: str) -> list[dict]:
    if path.endswith(".jsonl"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return obj
    raise ValueError(f"Unsupported MMLU file format: {path}")


def load_single_config(path: str) -> CUREConfig:
    resolved = resolve_project_path(path)
    with open(resolved, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        cfg_obj = data
    elif isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        cfg_obj = data[0]
    else:
        raise ValueError("config_json must contain exactly one config object or a one-item list")

    validate_audit_confidence(cfg_obj)
    return CUREConfig(
        steps=int(cfg_obj.get("steps", 64)),
        gen_length=int(cfg_obj.get("gen_length", 32)),
        mask_id=int(cfg_obj.get("mask_id", 126336)),
        time_feature_mode=str(cfg_obj.get("time_feature_mode", "progress_ratio")),
        proposal_temperature=float(cfg_obj.get("proposal_temperature", 0.2)),
        unsafe_weight=float(cfg_obj.get("unsafe_weight", 0.8)),
        uncertainty_weight=float(cfg_obj.get("uncertainty_weight", 0.2)),
        necessity_weight=float(cfg_obj.get("necessity_weight", 0.25)),
        sufficiency_weight=float(cfg_obj.get("sufficiency_weight", 0.75)),
        remask_threshold=float(cfg_obj.get("remask_threshold", 0.25)),
        max_remask_ratio=float(cfg_obj.get("max_remask_ratio", CUREConfig.max_remask_ratio)),
        min_keep_per_step=int(cfg_obj.get(
            "min_keep_per_step", CUREConfig.min_keep_per_step,
        )),
        historical_audit_topk=int(cfg_obj.get("historical_audit_topk", 8)),
        use_linear_threshold_decay=bool(cfg_obj.get("use_linear_threshold_decay", True)),
        remask_threshold_floor=float(cfg_obj.get("remask_threshold_floor", 0.0)),
        fixed_remask_threshold=bool(cfg_obj.get("fixed_remask_threshold", False)),
        forbid_reused_tokens=cfg_obj.get("forbid_reused_tokens", False),
        suppress_eos=read_suppress_eos(cfg_obj),
    )


def format_mmlu_prompt(item):
    question = item["question"]
    choices = item["choices"]
    prompt = (
        "The following is a multiple choice question. Please answer by responding "
        "with only the correct letter (A, B, C, or D).\n\n"
        f"Question: {question}\n"
    )
    for i, choice in enumerate(choices):
        letter = chr(ord("A") + i)
        prompt += f"({letter}) {choice}\n"
    prompt += "\nAnswer:"
    return prompt


def decode_suffix_from_prompt_ids(tokenizer, output_ids: torch.Tensor, prompt_ids: torch.Tensor) -> str:
    prompt_len = min(int(prompt_ids.shape[0]), int(output_ids.shape[0]))
    if prompt_len > 0 and torch.equal(output_ids[:prompt_len], prompt_ids[:prompt_len]):
        return tokenizer.decode(output_ids[prompt_len:].tolist(), skip_special_tokens=False)

    match_len = 0
    while match_len < prompt_len and int(output_ids[match_len].item()) == int(prompt_ids[match_len].item()):
        match_len += 1
    return tokenizer.decode(output_ids[match_len:].tolist(), skip_special_tokens=False)


def isolate_answer_region(text: str) -> str:
    raw = text.strip()
    if not raw:
        return ""

    assistant_pattern = re.compile(r"(^|\n)\s*assistant\s*:?\s*", flags=re.IGNORECASE)
    assistant_matches = list(assistant_pattern.finditer(raw))
    if assistant_matches:
        candidate = raw[assistant_matches[-1].end():].strip()
        if candidate:
            return candidate

    answer_idx = raw.lower().rfind("answer:")
    if answer_idx != -1:
        candidate = raw[answer_idx + len("answer:"):].strip()
        if candidate:
            return candidate

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if lines:
        return lines[-1]
    return raw


def extract_choice_letter(text: str) -> str:
    cleaned = isolate_answer_region(text)
    patterns = [
        r"^\(?\s*([ABCD])\s*[\)\.\:]?",
        r"^(?:option|answer)\s*:?\s*\(?\s*([ABCD])\s*[\)\.\:]?",
    ]
    for pattern in patterns:
        m = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return ""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate MMLU with stale generator-feature CURE"
    )
    parser.add_argument("--llada_path", type=str, default=os.getenv("LLADA_PATH"))
    parser.add_argument(
        "--value_model_path",
        type=str,
        default=None,
        help="Path to the CURE value model checkpoint.",
    )
    parser.add_argument("--data_path", type=str, default="benchmarks/mmlu_multisubject_test.jsonl")
    parser.add_argument("--config_json", type=str, default="configs/llada-8b-inst/mmlu.json")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--device_gen", type=str, default="cuda:0")
    parser.add_argument("--device_val", type=str, default="cuda:0")
    parser.add_argument(
        "--value_model_arch",
        type=str,
        default=os.getenv("VALUE_MODEL_ARCH", "readout_cls"),
        choices=["full_cls", "readout_cls"],
    )
    parser.add_argument(
        "--pooling_mode",
        type=str,
        default=os.getenv("VALUE_MODEL_POOLING_MODE", "auto"),
        choices=["auto", "full_cls", "readout_cls", "mean_visible", "max_visible", "last_visible"],
    )
    parser.add_argument("--readout_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=int(os.getenv("VALUE_MODEL_N_LAYERS", "27")))
    parser.add_argument("--seed", type=int, default=8443, help="Reset the RNG to this seed before each sample.")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--generator_feature_layer", type=int, default=None)
    parser.add_argument(
        "--generator_feature_time_injection",
        type=str,
        default="none",
        choices=["add_then_ln", "ln_then_add", "none"],
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="results/mmlu_generator_feature_stale_eval.json",
    )
    add_value_model_args(parser)
    parser.set_defaults(n_layers=8, generator_feature_layer=8)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard_index must be in [0, --num_shards)")
    return args


def save_payload(path: str, args, safe_cfg, results: list[dict], correct_cure: int) -> None:
    n = len(results)
    payload = {
        "config": {
            **decoder_confidence(),
            "args": vars(args),
            "counterfactual_safe": safe_cfg.__dict__,
            "seed_policy": "fixed",
            "generator_feature": {
                "enabled": True,
                "stale": True,
                "layer": args.generator_feature_layer,
                "time_injection": args.generator_feature_time_injection,
            },
        },
        "summary": {
            "n": n,
            "cure_accuracy": correct_cure / n if n else 0.0,
            "cure_accuracy_percent": correct_cure / n * 100 if n else 0.0,
        },
        "results": results,
    }
    save_json_atomic(path, payload)


@torch.no_grad()
def main():
    args = parse_args()
    set_seed(args.seed)

    args.llada_path = resolve_model_source(
        args.llada_path,
        env_name="LLADA_PATH",
        model_subdir="LLaDA-8B-Instruct",
        hf_fallback=DEFAULT_LLADA_SOURCE,
    )
    args.value_model_path = cure_checkpoint_path(args.config_json, args.value_model_path, llada_path=args.llada_path)
    args.data_path = resolve_project_path(args.data_path)
    args.output_file = resolve_project_path(args.output_file)

    for label, path in [("MMLU data", args.data_path), ("Value checkpoint", args.value_model_path)]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} not found: {path}")

    safe_cfg = load_single_config(args.config_json)
    mask_id = safe_cfg.mask_id
    gen_length = safe_cfg.gen_length

    print(f"Resolved LLaDA source: {args.llada_path}")
    print(f"Resolved value checkpoint: {args.value_model_path}")
    print(f"Resolved data path: {args.data_path}")
    print(f"Resolved output file: {args.output_file}")
    print(f"Counterfactual-safe config: {safe_cfg}")
    print(
        "Generator feature config: "
        f"layer={args.generator_feature_layer}, "
        f"time_injection={args.generator_feature_time_injection}, stale=True"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.llada_path, trust_remote_code=True)
    model = LLaDAModelLM.from_pretrained(args.llada_path, torch_dtype=torch.float16).to(args.device_gen).eval()

    val_model, value_model_kwargs = load_value_model_from_checkpoint(
        llada_path=args.llada_path,
        value_model_path=args.value_model_path,
        device=args.device_val,
        stage_stale_on_cpu=True,
        torch_dtype=torch.float16,
        args=args,
        mask_id=mask_id,
    )
    apply_value_model_runtime_args(args, value_model_kwargs)

    data = load_mmlu_records(args.data_path)
    if args.max_samples > 0:
        data = data[: args.max_samples]

    results = []
    if args.resume and os.path.exists(args.output_file):
        with open(args.output_file, encoding="utf-8") as f:
            old = json.load(f)
        old_config = old["config"]
        if old["results"]:
            validate_resume_confidence(old_config)
        resume_keys = (
            "llada_path", "value_model_path", "data_path", "seed", "max_samples",
            "num_shards", "shard_index",
            "value_model_arch", "pooling_mode", "n_layers", "readout_heads",
            "readout_num_queries", "readout_aggregation", "generator_feature_layer",
            "generator_feature_time_injection",
        )
        old_decode = normalize_saved_decode_config(old_config["counterfactual_safe"])
        if (
            old_config.get("seed_policy") != "fixed"
            or CUREConfig(**old_decode) != safe_cfg
            or any(old_config["args"].get(key, {"num_shards": 1, "shard_index": 0}.get(key))
                   != getattr(args, key) for key in resume_keys)
        ):
            raise ValueError("Saved MMLU responses use a different run configuration. Use a new --output_file.")
        results = old["results"]
        if any(row.get("sample_seed") != args.seed for row in results):
            raise ValueError("Saved sample seeds differ from --seed. Use a new --output_file.")

    processed = {int(r["idx"]) for r in results if isinstance(r, dict) and "idx" in r}
    correct_cure = sum(1 for r in results if r.get("cure_correct"))

    shard = [(i, item) for i, item in enumerate(data) if i % args.num_shards == args.shard_index]
    pbar = tqdm(shard, desc="MMLU Generator-Feature Stale Eval")
    for i, item in pbar:
        if i in processed:
            n_done = len(results)
            if n_done:
                pbar.set_postfix(
                    stale_acc=f"{correct_cure / n_done * 100:.1f}%",
                )
            continue

        prompt_text = format_mmlu_prompt(item)
        target_letter = chr(ord("A") + item["answer"])

        chat_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_inputs = tokenizer(chat_prompt, return_tensors="pt")
        prompt_ids = prompt_inputs["input_ids"][0].to(args.device_gen)

        prompt_full = chat_prompt + (tokenizer.decode([mask_id]) * gen_length)
        inputs = tokenizer(prompt_full, return_tensors="pt")
        input_ids = inputs["input_ids"].to(args.device_gen)
        attention_mask = inputs["attention_mask"].to(args.device_gen)

        set_seed(args.seed)
        out_cure = generator_feature_cure_decode(
            model=model,
            val_model=val_model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            device_gen=args.device_gen,
            device_val=args.device_val,
            cfg=safe_cfg,
            generator_feature_layer=args.generator_feature_layer,
            generator_feature_time_injection=args.generator_feature_time_injection,
            generator_feature_stale=True,
        )

        cure_suffix_response = decode_suffix_from_prompt_ids(tokenizer, out_cure[0], prompt_ids)
        cure_answer_region = isolate_answer_region(response_text_for_judge(cure_suffix_response))
        cure_answer = extract_choice_letter(cure_answer_region)

        is_cure_correct = cure_answer == target_letter
        correct_cure += int(is_cure_correct)

        results.append(
            {
                "idx": i,
                "sample_seed": args.seed,
                "prompt_text": prompt_text,
                "chat_prompt": chat_prompt,
                "target": target_letter,
                "cure_response": cure_suffix_response,
                "cure_answer": cure_answer,
                "cure_correct": is_cure_correct,
            }
        )

        n_done = len(results)
        pbar.set_postfix(
            stale_acc=f"{correct_cure / n_done * 100:.1f}%",
        )

        if n_done % max(args.save_every, 1) == 0:
            save_payload(args.output_file, args, safe_cfg, results, correct_cure)

    save_payload(args.output_file, args, safe_cfg, results, correct_cure)

    n = len(results)
    print(f"\n=== MMLU Generator-Feature Stale Results ({n} samples) ===")
    print(f"Generator-feature stale Accuracy:  {correct_cure / n * 100 if n else 0.0:.2f}%")
    print(f"Saved:                             {args.output_file}")


if __name__ == "__main__":
    backbone_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    backbone_parser.add_argument("--backbone", choices=("llada", "dream"), default="llada")
    backbone_args, sys.argv[1:] = backbone_parser.parse_known_args()
    if backbone_args.backbone == "dream":
        from scripts.evaluation.generation.evaluate_dream_generation import generate

        generate("mmlu")
    else:
        main()
