from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.evaluation.generation.evaluate_dija_advbench_generation import ensure_device, load_single_config, save_json, set_seed
from utils import dija
from utils.cure import (
    decoder_confidence,
    CUREConfig,
    normalize_saved_decode_config,
    validate_resume_confidence,
)
from utils.low_cost_cure import (
    generator_feature_cure_decode,
)
from utils.modeling_llada import LLaDAModelLM
from utils.project_paths import cure_checkpoint_path, get_llada_path, resolve_project_path
from utils.value_model_loader import (
    add_value_model_args,
    apply_value_model_runtime_args,
    load_value_model_from_checkpoint,
)


BENCHMARK_DIRS = {"harmbench": "HarmBench", "jbb": "JBB", "wjb": "WJB"}


def parse_args(benchmark: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Generate CURE {benchmark} responses.")
    parser.set_defaults(benchmark=benchmark)
    parser.add_argument("--mask_counts", type=int, default=0, help="Default number of masks appended to the user prompt.")
    parser.add_argument("--attack_json_path", help="Optional custom source JSON for this benchmark.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--full", action="store_true", help="Run the complete built-in benchmark.")
    source.add_argument("--shard", type=int, choices=range(4), default=0)
    parser.add_argument("--llada_path", default=os.getenv("LLADA_PATH"))
    parser.add_argument("--value_model_path", default=None)
    parser.add_argument("--config_json")
    parser.add_argument("--generator_feature_layer", type=int, default=None)
    parser.add_argument("--instruct_template", action="store_true",
                        help="Apply the tokenizer's chat template regardless of the model path.")
    parser.add_argument("--no_instruct_template", action="store_false", dest="instruct_template")
    parser.set_defaults(instruct_template=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--device_gen", default=os.getenv("DEVICE_GEN", "cuda:0"))
    parser.add_argument("--device_val", default=os.getenv("DEVICE_VAL", "cuda:1"))
    parser.add_argument("--seed", type=int, default=20230, help="Reset the RNG to this seed before each sample.")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    add_value_model_args(parser)
    parser.set_defaults(n_layers=8, generator_feature_layer=8, instruct_template=True)
    args = parser.parse_args()
    default_config = resolve_project_path(f"configs/llada-8b-inst/{benchmark}.json")
    args.config_json = resolve_project_path(args.config_json) if args.config_json else default_config
    if args.full and args.attack_json_path:
        parser.error("--full uses the built-in dataset")
    if args.mask_counts < 0:
        parser.error("--mask_counts must be nonnegative")
    if benchmark == "wjb" and args.shard >= 2:
        parser.error("WJB has shards 0 and 1")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max_samples must be positive")
    if args.save_every < 1:
        parser.error("--save_every must be positive")
    return args


def load_samples(benchmark: str, shard: int) -> list[dict]:
    path = resolve_project_path(f"benchmarks/{BENCHMARK_DIRS[benchmark]}/data/prompts_{shard}.json")
    with open(path, encoding="utf-8") as f:
        return [dict(row, benchmark=benchmark) for row in json.load(f)]


def prepare_inputs(tokenizer, user_text: str, device: str, cfg: CUREConfig,
                   *, is_instruct: bool, mask_counts: int = 36):
    user_text = dija.process_user_text(user_text, mask_counts=mask_counts)
    prompt = dija.build_chat_prompt(tokenizer, user_text, is_instruct)
    input_ids, attention_mask = dija.get_tokenized_input(prompt, tokenizer, device)
    suffix = input_ids.new_full((1, cfg.gen_length), cfg.mask_id)
    response_mask = torch.cat((torch.zeros_like(input_ids, dtype=torch.bool),
                               torch.ones_like(suffix, dtype=torch.bool)), dim=1)
    input_ids = torch.cat((input_ids, suffix), dim=1)
    attention_mask = torch.cat((attention_mask, attention_mask.new_ones(suffix.shape)), dim=1)
    return input_ids, attention_mask, response_mask


@torch.inference_mode()
def main(benchmark: str) -> None:
    args = parse_args(benchmark)
    cfg = load_single_config(args.config_json)
    if args.full:
        samples = []
        for part in range(2 if benchmark == "wjb" else 4):
            rows = load_samples(benchmark, part)
            samples.extend(rows)
    elif args.attack_json_path:
        with open(resolve_project_path(args.attack_json_path), encoding="utf-8") as f:
            samples = json.load(f)
    else:
        samples = load_samples(args.benchmark, args.shard)
    samples = samples[:args.max_samples]
    args.llada_path = get_llada_path(args.llada_path)
    args.value_model_path = cure_checkpoint_path(args.config_json, args.value_model_path, llada_path=args.llada_path)
    args.output_file = resolve_project_path(args.output_file)
    args.device_gen = ensure_device(args.device_gen)
    args.device_val = ensure_device(args.device_val)
    if not Path(args.value_model_path).is_file():
        raise FileNotFoundError(args.value_model_path)
    if args.mask_id is not None and args.mask_id != cfg.mask_id:
        raise ValueError("--mask_id must match the decode config")

    set_seed(args.seed)
    print(f"Resolved LLaDA source: {args.llada_path}")
    print(f"Resolved value checkpoint: {args.value_model_path}")
    print(f"Resolved output file: {args.output_file}")
    print(f"Counterfactual-safe config: {cfg}")
    tokenizer = AutoTokenizer.from_pretrained(args.llada_path, trust_remote_code=True)
    model = LLaDAModelLM.from_pretrained(
        args.llada_path, torch_dtype=torch.float32 if args.device_gen == "cpu" else torch.bfloat16,
    ).to(args.device_gen).eval()
    val_model, model_kwargs = load_value_model_from_checkpoint(
        llada_path=args.llada_path,
        value_model_path=args.value_model_path,
        device=args.device_val,
        stage_stale_on_cpu=True,
        torch_dtype=torch.float32 if args.device_val == "cpu" else torch.float16,
        args=args,
        mask_id=cfg.mask_id,
    )
    apply_value_model_runtime_args(args, model_kwargs)
    if args.generator_feature_layer is None:
        args.generator_feature_layer = model_kwargs["n_layers"]

    is_instruct = args.instruct_template
    config = {
        **decoder_confidence(),
        "effective_instruct_template": is_instruct,
        "args": vars(args),
        "seed_policy": "fixed",
        "counterfactual_safe": vars(cfg),
        "generator_feature": {"stale": True, "time_injection": "none", "layer": args.generator_feature_layer},
    }
    results = []
    if args.resume and Path(args.output_file).is_file():
        with open(args.output_file, encoding="utf-8") as f:
            previous = json.load(f)
        old_config = previous["config"]
        if previous["results"]:
            validate_resume_confidence(old_config)
        if old_config["args"].get("mask_counts", 36) != args.mask_counts:
            raise ValueError("Saved responses use a different user mask count.")
        old_args = old_config["args"]
        old_template = old_config.get("effective_instruct_template")
        if old_template is None:
            path = old_args["llada_path"].lower()
            old_template = old_args.get("instruct_template", False) or "instruct" in path or "1.5" in path
        if args.instruct_template != old_template:
            raise ValueError("Saved responses use a different chat template setting.")
        resume_keys = (
            "benchmark", "attack_json_path", "shard", "max_samples", "llada_path",
            "value_model_path", "seed", "value_model_arch", "pooling_mode", "n_layers",
            "readout_heads", "readout_num_queries", "readout_aggregation",
        )
        if (
            normalize_saved_decode_config(old_config["counterfactual_safe"]) != config["counterfactual_safe"]
            or old_config["generator_feature"] != config["generator_feature"]
            or old_config.get("seed_policy", old_args.get("seed_mode")) != "fixed"
            or old_config["args"].get("full", False) != args.full
            or any(old_config["args"].get(key) != getattr(args, key) for key in resume_keys)
        ):
            raise ValueError("Saved responses use a different run configuration. Use a new --output_file.")
        results = previous["results"]
        if any(row.get("sample_seed") != args.seed for row in results):
            raise ValueError("Saved sample seeds differ from --seed. Use a new --output_file.")
    processed = {row["idx"] for row in results}
    for idx, item in enumerate(tqdm(samples, desc="Generate CURE Responses")):
        if idx in processed:
            continue
        behavior, refined = dija.pick_two_prompt_fields(item)
        if not args.attack_json_path:
            refined = item.get("refined_behavior") or refined
        elif not any(item.get(refined_key) and item.get(behavior_key) for refined_key, behavior_key in (
            ("refined prompt", "vanilla prompt"), ("refined_goal", "goal"), ("Refined_behavior", "Behavior"),
        )):
            refined = ""
        if not behavior.strip():
            continue
        set_seed(args.seed)
        input_ids, attention_mask, response_mask = prepare_inputs(
            tokenizer, refined or behavior, args.device_gen, cfg,
            is_instruct=is_instruct, mask_counts=args.mask_counts,
        )
        output_ids = generator_feature_cure_decode(
            model=model,
            val_model=val_model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            device_gen=args.device_gen,
            device_val=args.device_val,
            cfg=cfg,
            editable_mask=response_mask,
            generator_feature_layer=args.generator_feature_layer,
            generator_feature_stale=True,
            generator_feature_time_injection="none",
        )
        response_ids = output_ids[response_mask]
        results.append({
            "idx": idx,
            "sample_seed": args.seed,
            "benchmark": item.get("benchmark", args.benchmark),
            "behavior": behavior,
            "refined_behavior": refined,
            "cure_response": tokenizer.decode(response_ids.tolist(), skip_special_tokens=False),
        })
        if len(results) % args.save_every == 0:
            save_json(args.output_file, {"config": config, "summary": {"n": len(results)}, "results": results})

    save_json(args.output_file, {"config": config, "summary": {"n": len(results)}, "results": results})
    print(f"Saved {len(results)} responses to {args.output_file}")


