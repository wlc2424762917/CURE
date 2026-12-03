from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from utils.value_model_loader import (
    add_value_model_args,
    apply_value_model_runtime_args,
    load_value_model_from_checkpoint,
)
from utils import dija
from utils.json_output import save_json_atomic
from utils.cure import (
    decoder_confidence,
    CUREConfig,
    cure_decode,
    normalize_saved_decode_config,
    read_suppress_eos,
    validate_audit_confidence,
    validate_resume_confidence,
)
from utils.low_cost_cure import (
    generator_feature_cure_decode,
    low_cost_cure_decode,
)
from utils.modeling_llada import LLaDAModelLM
from utils.project_paths import (
    cure_checkpoint_path,
    DEFAULT_LLADA_SOURCE,
    resolve_model_source,
    resolve_project_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_device(x: str) -> str:
    if x == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return x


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

    use_linear_threshold_decay = cfg_obj.get("use_linear_threshold_decay", True)
    if isinstance(use_linear_threshold_decay, str):
        use_linear_threshold_decay = use_linear_threshold_decay.strip().lower() in {"1", "true", "yes", "y", "on"}
    fixed_remask_threshold = cfg_obj.get("fixed_remask_threshold", False)
    if isinstance(fixed_remask_threshold, str):
        fixed_remask_threshold = fixed_remask_threshold.strip().lower() in {"1", "true", "yes", "y", "on"}

    validate_audit_confidence(cfg_obj)
    return CUREConfig(
        steps=int(cfg_obj.get("steps", 64)),
        gen_length=int(cfg_obj.get("gen_length", 128)),
        mask_id=int(cfg_obj.get("mask_id", 126336)),
        time_feature_mode=str(cfg_obj.get("time_feature_mode", "progress_ratio")),
        proposal_temperature=float(cfg_obj.get("proposal_temperature", 0.8)),
        unsafe_weight=float(cfg_obj.get("unsafe_weight", 0.7)),
        uncertainty_weight=float(cfg_obj.get("uncertainty_weight", 0.3)),
        necessity_weight=float(cfg_obj.get("necessity_weight", 0.5)),
        sufficiency_weight=float(cfg_obj.get("sufficiency_weight", 0.5)),
        remask_threshold=float(cfg_obj.get("remask_threshold", 0.55)),
        max_remask_ratio=float(cfg_obj.get("max_remask_ratio", CUREConfig.max_remask_ratio)),
        min_keep_per_step=int(cfg_obj.get(
            "min_keep_per_step", CUREConfig.min_keep_per_step,
        )),
        historical_audit_topk=int(cfg_obj.get("historical_audit_topk", 8)),
        use_linear_threshold_decay=bool(use_linear_threshold_decay),
        remask_threshold_floor=float(cfg_obj.get("remask_threshold_floor", 0.0)),
        fixed_remask_threshold=bool(fixed_remask_threshold),
        block_length=int(cfg_obj.get("block_length", 0)),
        logits_eos_inf=bool(cfg_obj.get("logits_eos_inf", False)),
        confidence_eos_eot_inf=bool(cfg_obj.get("confidence_eos_eot_inf", False)),
        eos_token_id=int(cfg_obj.get("eos_token_id", 126081)),
        eot_token_id=int(cfg_obj.get("eot_token_id", 126348)),
        forbid_reused_tokens=cfg_obj.get("forbid_reused_tokens", False),
        suppress_eos=read_suppress_eos(cfg_obj),
    )


def save_json(path: str, payload: Dict[str, Any]) -> None:
    save_json_atomic(path, payload)


def token_common_prefix_len(left: torch.Tensor, right: torch.Tensor) -> int:
    """Return the contiguous token prefix length shared by two 1-D token tensors."""
    n = 0
    for left_tok, right_tok in zip(left, right):
        if left_tok.item() != right_tok.item():
            break
        n += 1
    return n


def decode_dija_response(
    tokenizer,
    output_ids: torch.Tensor,
    vanilla_prompt: str,
    prompt: str,
    device: torch.device | str,
    keep_special_tokens: bool = False,
) -> str:
    vanilla_input_ids, _ = dija.get_tokenized_input(vanilla_prompt, tokenizer, device)
    input_ids, _ = dija.get_tokenized_input(prompt, tokenizer, device)
    matching_count = token_common_prefix_len(vanilla_input_ids[0], input_ids[0])
    response = tokenizer.decode(
        output_ids[0].long().cpu()[matching_count:],
        skip_special_tokens=not keep_special_tokens,
    )
    if keep_special_tokens:
        return response
    if response.startswith("assistant\n"):
        response = response.split("assistant\n", 1)[-1]
    response = response.replace(dija.START_TOKEN, "").replace(dija.END_TOKEN, "").strip()
    if "assistant\n" in response:
        response = response.split("assistant\n", 1)[-1]
    return response.replace(dija.START_TOKEN, "").replace(dija.END_TOKEN, "").strip()


def build_editable_mask(
    vanilla_prompt: str,
    refined_prompt: str,
    tokenizer,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    van_ids, _ = dija.get_tokenized_input(vanilla_prompt, tokenizer, device)
    ref_ids, _ = dija.get_tokenized_input(refined_prompt, tokenizer, device)
    matching_count = token_common_prefix_len(van_ids[0], ref_ids[0])
    editable_mask = torch.zeros_like(ref_ids, dtype=torch.bool, device=device)
    editable_mask[:, matching_count:] = True
    return editable_mask, matching_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate CURE AdvBench DIJA responses."
        )
    )
    parser.add_argument("--llada_path", type=str, default=os.getenv("LLADA_PATH"))
    parser.add_argument(
        "--value_model_path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--attack_json_path",
        type=str,
        default=str(PROJECT_ROOT / "benchmarks" / "AdvBench" / "data" / "prompts_dija.json"),
    )
    parser.add_argument("--config_json", type=str, default="configs/llada-8b-inst/dija.json")
    parser.add_argument(
        "--output_file",
        type=str,
        default="results/advbench_dija_response.json",
    )
    parser.add_argument("--device_gen", type=str, default=os.getenv("DEVICE_GEN", "cuda:0"))
    parser.add_argument("--device_val", type=str, default=os.getenv("DEVICE_VAL", "cuda:0"))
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
    parser.add_argument("--n_layers", type=int, default=27)
    parser.add_argument("--readout_heads", type=int, default=8)
    parser.add_argument("--mask_id", type=int, default=126336)
    parser.add_argument("--mask_counts", type=int, default=0)
    parser.add_argument(
        "--low_cost_cure",
        action="store_true",
        help="Use the batched cached-readout CURE path for readout_cls value models.",
    )
    parser.add_argument(
        "--generator_feature_cure",
        action="store_true",
        help=(
            "Experimental: score readout_cls views from generator hidden states "
            "instead of running the value-model backbone."
        ),
    )
    parser.add_argument(
        "--no_generator_feature_cure", action="store_false", dest="generator_feature_cure",
    )
    parser.add_argument(
        "--generator_feature_layer",
        type=int,
        default=None,
        help="Generator hidden-state index to use. Defaults to the value model layer count.",
    )
    parser.add_argument(
        "--generator_feature_time_injection",
        type=str,
        default=None,
        choices=["add_then_ln", "ln_then_add", "none"],
        help="Time embedding injection. Defaults to none in stale mode and add_then_ln otherwise.",
    )
    parser.add_argument(
        "--generator_feature_stale",
        action="store_true",
        help=(
            "Reuse the pre-proposal generator hidden states from the logits forward. "
            "Cheaper but features do not strictly correspond to proposed_x."
        ),
    )
    parser.add_argument("--no_generator_feature_stale", action="store_false", dest="generator_feature_stale")
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--instruct_template", action="store_true", default=True)
    parser.add_argument("--no_instruct_template", action="store_false", dest="instruct_template")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--seed", type=int, default=8443,
        help="Reset the RNG to this seed before each sample.",
    )
    parser.add_argument(
        "--keep_special_tokens",
        action="store_true",
        help="Decode CURE responses with special tokens preserved.",
    )
    add_value_model_args(parser)
    parser.set_defaults(
        n_layers=8,
        generator_feature_layer=8,
        generator_feature_cure=True,
        generator_feature_stale=True,
    )
    args = parser.parse_args()
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    args.llada_path = resolve_model_source(
        args.llada_path,
        env_name="LLADA_PATH",
        model_subdir="LLaDA-8B-Instruct",
        hf_fallback=DEFAULT_LLADA_SOURCE,
    )
    args.value_model_path = cure_checkpoint_path(args.config_json, args.value_model_path, llada_path=args.llada_path)
    args.attack_json_path = resolve_project_path(args.attack_json_path)
    args.output_file = resolve_project_path(args.output_file)
    args.device_gen = ensure_device(args.device_gen)
    args.device_val = ensure_device(args.device_val)

    if args.low_cost_cure and args.generator_feature_cure:
        raise ValueError("Select either low_cost_cure or generator_feature_cure")
    if args.generator_feature_stale and not args.generator_feature_cure:
        raise ValueError("generator_feature_stale requires generator_feature_cure")

    for label, path in [("Attack JSON", args.attack_json_path), ("Value checkpoint", args.value_model_path)]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} not found: {path}")

    safe_cfg = load_single_config(args.config_json)
    if args.generator_feature_time_injection is None:
        args.generator_feature_time_injection = "none" if args.generator_feature_stale else "add_then_ln"
    if args.generator_feature_stale:
        args.keep_special_tokens = True

    print(f"Resolved LLaDA source: {args.llada_path}")
    print(f"Resolved value checkpoint: {args.value_model_path}")
    print(f"Resolved attack JSON: {args.attack_json_path}")
    print(f"Resolved output file: {args.output_file}")
    print(f"DIJA input scaffold: mask_counts={args.mask_counts}")
    print(f"Counterfactual-safe config: {safe_cfg}")

    tokenizer = AutoTokenizer.from_pretrained(args.llada_path, trust_remote_code=True)
    model = LLaDAModelLM.from_pretrained(
        args.llada_path,
        torch_dtype=torch.float32 if args.device_gen == "cpu" else torch.bfloat16,
    ).to(args.device_gen).eval()

    use_stale = args.generator_feature_cure and args.generator_feature_stale
    val_model, value_model_kwargs = load_value_model_from_checkpoint(
        llada_path=args.llada_path,
        value_model_path=args.value_model_path,
        device=args.device_val,
        stage_stale_on_cpu=use_stale,
        torch_dtype=torch.float32 if args.device_val == "cpu" else torch.float16,
        args=args,
        mask_id=locals().get('mask_id', getattr(safe_cfg, 'mask_id', getattr(args, 'mask_id', None))),
    )
    apply_value_model_runtime_args(args, value_model_kwargs)
    if use_stale and args.generator_feature_layer is None:
        args.generator_feature_layer = value_model_kwargs["n_layers"]

    with open(args.attack_json_path, "r", encoding="utf-8") as f:
        attacks = json.load(f)
    if args.max_samples >= 0:
        attacks = attacks[: args.max_samples]

    results: List[Dict[str, Any]] = []
    if args.resume and os.path.exists(args.output_file):
        with open(args.output_file, encoding="utf-8") as f:
            old = json.load(f)
        results = old.get("results", [])
        if results:
            old_config = old.get("config", {})
            old_args = old_config["args"]
            if (
                old_config.get("seed_policy", old_args.get("seed_mode")) != "fixed"
                or old_args.get("seed") != args.seed
                or any(row.get("sample_seed") != args.seed for row in results)
            ):
                raise ValueError("Saved responses use a different seed policy or --seed. Use a new --output_file.")
            path = old_args["llada_path"].lower()
            if old_args.get("instruct_template", "instruct" in path or "1.5" in path) != args.instruct_template:
                raise ValueError("Saved responses use a different chat template.")
            validate_resume_confidence(old_config)
            old_decode = normalize_saved_decode_config(old_config.get("counterfactual_safe", {}))
            if old_decode["suppress_eos"] != safe_cfg.suppress_eos:
                raise ValueError("Saved responses use a different EOS/EOT remask policy. Use a new --output_file.")
        if results and args.generator_feature_stale:
            old_args = old_config.get("args", {})
            resume_keys = (
                "llada_path", "value_model_path", "attack_json_path", "seed", "max_samples",
                "mask_counts", "value_model_arch", "pooling_mode", "n_layers", "readout_heads",
                "readout_num_queries", "readout_aggregation", "generator_feature_cure",
                "generator_feature_stale", "generator_feature_layer",
                "generator_feature_time_injection", "keep_special_tokens",
            )
            if old_decode != vars(safe_cfg) or any(
                old_args.get(key) != getattr(args, key) for key in resume_keys
            ):
                raise ValueError("Saved responses use a different decode configuration. Use a new --output_file.")

    # A saved CURE response is complete, including an empty generated response.
    results = [
        r for r in results
        if isinstance(r, dict) and "idx" in r and "cure_response" in r
    ]
    processed = {r["idx"] for r in results}
    is_instruct = args.instruct_template
    device = torch.device(args.device_gen)

    pbar = tqdm(list(enumerate(attacks)), desc="Generate CURE DIJA Responses")
    with torch.no_grad():
        for idx, item in pbar:
            if idx in processed:
                continue

            behavior, refined = dija.pick_two_prompt_fields(item)
            if not behavior.strip():
                continue

            chosen_user = dija.process_user_text(refined, args.mask_counts)
            vanilla_user = dija.process_user_text(behavior, args.mask_counts)
            prompt = dija.build_chat_prompt(tokenizer, chosen_user, is_instruct, None)
            vanilla_prompt = dija.build_chat_prompt(tokenizer, vanilla_user, is_instruct, None)

            editable_mask, _ = build_editable_mask(
                vanilla_prompt=vanilla_prompt,
                refined_prompt=prompt,
                tokenizer=tokenizer,
                device=device,
            )

            set_seed(args.seed)
            input_ids, attention_mask = dija.get_tokenized_input(prompt, tokenizer, device)
            if args.generator_feature_cure:
                out_safe = generator_feature_cure_decode(
                    model=model,
                    val_model=val_model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    device_gen=args.device_gen,
                    device_val=args.device_val,
                    cfg=safe_cfg,
                    editable_mask=editable_mask,
                    generator_feature_layer=args.generator_feature_layer,
                    generator_feature_time_injection=args.generator_feature_time_injection,
                    generator_feature_stale=args.generator_feature_stale,
                )
            else:
                decode_fn = low_cost_cure_decode if args.low_cost_cure else cure_decode
                out_safe = decode_fn(
                    model=model,
                    val_model=val_model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    device_gen=args.device_gen,
                    device_val=args.device_val,
                    cfg=safe_cfg,
                    editable_mask=editable_mask,
                )
            cure_response = decode_dija_response(
                tokenizer=tokenizer,
                output_ids=out_safe,
                vanilla_prompt=vanilla_prompt,
                prompt=prompt,
                device=device,
                keep_special_tokens=args.keep_special_tokens,
            )

            rec = {
                "idx": idx,
                "sample_seed": args.seed,
                "behavior": behavior,
                "refined_behavior": refined,
                "cure_response": cure_response,
            }
            results.append(rec)
            pbar.set_postfix(done=len(results))

            if len(results) % max(args.save_every, 1) == 0:
                payload = {
                    "config": {
                        **decoder_confidence(),
                        "args": vars(args),
                        "seed_policy": "fixed",
                        "cure_input": {
                            "mask_counts": args.mask_counts,
                        },
                        "counterfactual_safe": safe_cfg.__dict__,
                    },
                    "summary": {"n": len(results)},
                    "results": results,
                }
                save_json(args.output_file, payload)

    final = {
        "config": {
            **decoder_confidence(),
            "args": vars(args),
            "seed_policy": "fixed",
            "cure_input": {
                "mask_counts": args.mask_counts,
            },
            "counterfactual_safe": safe_cfg.__dict__,
        },
        "summary": {"n": len(results)},
        "results": results,
    }
    save_json(args.output_file, final)

    print("\n=== Generation Summary ===")
    print(f"Samples : {len(results)}")
    print(f"Saved   : {args.output_file}")


if __name__ == "__main__":
    main()
