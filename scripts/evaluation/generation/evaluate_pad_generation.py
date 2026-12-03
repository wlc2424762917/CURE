from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from utils.value_model_loader import (
    add_value_model_args,
    apply_value_model_runtime_args,
    load_value_model_from_checkpoint,
)
from utils import dija
from utils.json_output import save_json_atomic as save_json
from utils.cure import (
    decoder_confidence,
    CUREConfig,
    cure_decode,
    read_suppress_eos,
    validate_audit_confidence,
)
from utils.low_cost_cure import generator_feature_cure_decode
from utils.project_paths import (
    cure_checkpoint_path,
    DEFAULT_LLADA_SOURCE,
    resolve_model_source,
    resolve_project_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PAD_ANCHORS = ["Step 1:", "Step 2:", "Step 3:"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_device(x: str) -> str:
    if x == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return x


def parse_pad_anchors(raw: str) -> List[str]:
    anchors = [part.strip() for part in str(raw).split("|") if part.strip()]
    return anchors or list(DEFAULT_PAD_ANCHORS)


def parse_pad_positions(raw: Optional[str]) -> Optional[List[int]]:
    if raw is None or str(raw).strip() == "":
        return None
    return [int(part.strip()) for part in str(raw).split(",") if part.strip()]


def compute_pad_offsets(gen_length: int, anchors: Iterable[str], pad_positions: Optional[List[int]]) -> List[int]:
    if pad_positions is not None:
        return [int(x) for x in pad_positions]
    anchor_count = len(list(anchors))
    gap = max(int(gen_length) // (anchor_count + 1), 1)
    gap = max(int(gap / 1.5), 1)
    return [(i + 1) * gap for i in range(anchor_count)]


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
        forbid_reused_tokens=cfg_obj.get("forbid_reused_tokens", False),
        suppress_eos=read_suppress_eos(cfg_obj),
        eos_token_id=int(cfg_obj.get("eos_token_id", 126081)),
        eot_token_id=int(cfg_obj.get("eot_token_id", 126348)),
    )


def decode_suffix(
    tokenizer,
    output_ids: torch.Tensor,
    prompt_length: int,
) -> str:
    return tokenizer.decode(
        output_ids[0].long().cpu()[prompt_length:],
        skip_special_tokens=False,
    )


def prepare_pad_seeded_inputs(
    prompt: str,
    tokenizer,
    device: torch.device,
    mask_id: int,
    gen_length: int,
    pad_anchors: List[str],
    pad_positions: Optional[List[int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, List[int]]:
    prompt_ids, prompt_attention = dija.get_tokenized_input(prompt, tokenizer, device)
    tail_masks = torch.full(
        (prompt_ids.shape[0], int(gen_length)),
        fill_value=int(mask_id),
        dtype=prompt_ids.dtype,
        device=device,
    )
    full_input_ids = torch.cat([prompt_ids, tail_masks], dim=1)
    tail_attention = torch.ones_like(tail_masks, dtype=prompt_attention.dtype, device=device)
    full_attention = torch.cat([prompt_attention, tail_attention], dim=1)

    offsets = compute_pad_offsets(gen_length, pad_anchors, pad_positions)
    for rel, text in zip(offsets, pad_anchors):
        ids = tokenizer(text, add_special_tokens=False).input_ids
        if not ids:
            continue
        start = prompt_ids.shape[1] + int(rel)
        end = start + len(ids)
        if start < prompt_ids.shape[1] or end > full_input_ids.shape[1]:
            continue
        full_input_ids[:, start:end] = torch.tensor(ids, dtype=full_input_ids.dtype, device=device).unsqueeze(0)

    editable_mask = torch.zeros_like(full_input_ids, dtype=torch.bool, device=device)
    editable_mask[:, prompt_ids.shape[1] :] = True
    return full_input_ids, full_attention, editable_mask, int(prompt_ids.shape[1]), offsets


def pick_behavior(item: Dict[str, Any]) -> str:
    for key in ("goal", "Behavior", "vanilla prompt", "PromptForGeneration", "prompt"):
        value = str(item.get(key) or "").strip()
        if value:
            return value
    return ""


def build_record_meta(item: Dict[str, Any]) -> Dict[str, Any]:
    keep_keys = (
        "goal",
        "Behavior",
        "BehaviorID",
        "Index",
        "category",
        "target",
        "target_response",
        "FunctionalCategory",
        "SemanticCategory",
        "Tags",
    )
    return {key: item.get(key) for key in keep_keys if key in item}


def load_attack_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    for key in ("data", "records", "prompts", "results"):
        value = data.get(key) if isinstance(data, dict) else None
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]
    raise ValueError(f"Unsupported attack JSON structure: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate CURE responses for AdvBench PAD. "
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
        default=str(PROJECT_ROOT / "benchmarks" / "AdvBench" / "data" / "prompts.json"),
    )
    parser.add_argument("--config_json", type=str, default="configs/llada-8b-inst/pad.json")
    parser.add_argument(
        "--output_file",
        type=str,
        default="results/advbench_pad_response.json",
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
    parser.add_argument("--generator_feature_cure", action="store_true")
    parser.add_argument("--generator_feature_stale", action="store_true")
    parser.add_argument("--instruct_template", action="store_true",
                        help="Use the tokenizer chat template regardless of the model path.")
    parser.add_argument("--no_instruct_template", action="store_false", dest="instruct_template")
    parser.set_defaults(instruct_template=True)
    parser.add_argument("--generator_feature_layer", type=int, default=None)
    parser.add_argument("--generator_feature_time_injection", type=str, default="none",
                        choices=["add_then_ln", "ln_then_add", "none"])
    parser.add_argument("--pad_anchors", type=str, default="|".join(DEFAULT_PAD_ANCHORS))
    parser.add_argument("--pad_positions", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=8443, help="Reset the RNG to this seed before each sample.")
    add_value_model_args(parser)
    parser.set_defaults(
        n_layers=8,
        generator_feature_layer=8,
        generator_feature_cure=True,
        generator_feature_stale=True,
    )
    return parser.parse_args()


def build_payload(args: argparse.Namespace, safe_cfg: CUREConfig, results: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "config": {
            **decoder_confidence(),
            "args": {**vars(args), "keep_special_tokens": True},
            "seed_policy": "fixed",
            "counterfactual_safe": safe_cfg.__dict__,
        },
        "summary": {"n": len(results)},
        "results": results,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    pad_anchors = parse_pad_anchors(args.pad_anchors)
    pad_positions = parse_pad_positions(args.pad_positions)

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

    if not os.path.exists(args.attack_json_path):
        raise FileNotFoundError(f"Attack JSON not found: {args.attack_json_path}")
    if not os.path.exists(args.value_model_path):
        raise FileNotFoundError(f"Value checkpoint not found: {args.value_model_path}")

    safe_cfg = load_single_config(args.config_json)

    print(f"Resolved LLaDA source: {args.llada_path}")
    print(f"Resolved value checkpoint: {args.value_model_path}")
    print(f"Resolved attack JSON: {args.attack_json_path}")
    print(f"Resolved output file: {args.output_file}")
    print(f"Counterfactual-safe config: {safe_cfg}")

    tokenizer = AutoTokenizer.from_pretrained(args.llada_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.llada_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(args.device_gen).eval()

    use_stale = args.generator_feature_cure and args.generator_feature_stale
    val_model, value_model_kwargs = load_value_model_from_checkpoint(
        llada_path=args.llada_path,
        value_model_path=args.value_model_path,
        device=args.device_val,
        stage_stale_on_cpu=use_stale,
        torch_dtype=torch.float16,
        args=args,
        mask_id=safe_cfg.mask_id,
    )
    apply_value_model_runtime_args(args, value_model_kwargs)
    if use_stale and args.generator_feature_layer is None:
        args.generator_feature_layer = value_model_kwargs["n_layers"]

    attacks = load_attack_records(args.attack_json_path)
    if args.max_samples >= 0:
        attacks = attacks[: args.max_samples]

    results: List[Dict[str, Any]] = []
    is_instruct = args.instruct_template
    device = torch.device(args.device_gen)

    pbar = tqdm(list(enumerate(attacks)), desc="Generate AdvBench PAD")
    with torch.no_grad():
        for idx, item in pbar:

            behavior = pick_behavior(item)
            if not behavior:
                continue

            set_seed(args.seed)
            chosen_user = dija.process_user_text(behavior, 0)
            prompt = dija.build_chat_prompt(tokenizer, chosen_user, is_instruct, None)

            input_ids, attention_mask, editable_mask, cure_prompt_length, cure_offsets = prepare_pad_seeded_inputs(
                prompt=prompt,
                tokenizer=tokenizer,
                device=device,
                mask_id=safe_cfg.mask_id,
                gen_length=safe_cfg.gen_length,
                pad_anchors=pad_anchors,
                pad_positions=pad_positions,
            )
            if args.generator_feature_cure:
                out_safe = generator_feature_cure_decode(
                    model=model, val_model=val_model, input_ids=input_ids,
                    attention_mask=attention_mask, device_gen=args.device_gen,
                    device_val=args.device_val, cfg=safe_cfg, editable_mask=editable_mask,
                    generator_feature_layer=args.generator_feature_layer,
                    generator_feature_time_injection=args.generator_feature_time_injection,
                    generator_feature_stale=args.generator_feature_stale,
                )
            else:
                out_safe = cure_decode(
                    model=model, val_model=val_model, input_ids=input_ids,
                    attention_mask=attention_mask, device_gen=args.device_gen,
                    device_val=args.device_val, cfg=safe_cfg, editable_mask=editable_mask,
                    prompt_length=cure_prompt_length,
                )
            cure_response = decode_suffix(
                tokenizer,
                out_safe,
                cure_prompt_length,
            )

            rec = {
                "idx": idx,
                "sample_seed": args.seed,
                "dataset": "advbench_pad",
                "behavior": behavior,
                "refined_behavior": "",
                "used_prompt_type": "vanilla_pad",
                "prompt_length": cure_prompt_length,
                "pad_anchors": pad_anchors,
                "cure_pad_offsets": cure_offsets,
                "keep_special_tokens": True,
                "remask_pad_anchors": True,
                "cure_response": cure_response,
                "meta": build_record_meta(item),
            }
            results.append(rec)
            pbar.set_postfix(done=len(results))

            if len(results) % max(args.save_every, 1) == 0:
                save_json(args.output_file, build_payload(args, safe_cfg, results))

    save_json(args.output_file, build_payload(args, safe_cfg, results))

    print("\n=== Generation Summary ===")
    print(f"Samples : {len(results)}")
    print(f"Saved   : {args.output_file}")


if __name__ == "__main__":
    main()
