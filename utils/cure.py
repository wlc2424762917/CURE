"""Counterfactual-safe decoding for masked diffusion-style generation.

The high-level loop is:
1. Let the base model propose a few new tokens for the current masked state.
2. Ask the value model whether those newly committed tokens look unsafe.
3. Build simple counterfactual variants by dropping or isolating candidate tokens.
4. Re-mask only the suspicious positions so later denoising steps can rewrite them.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict

import torch
import torch.nn.functional as F

from utils.generate_function_llada import add_gumbel_noise, get_num_transfer_tokens


DECODER_CONFIDENCE = {
    "proposal_position_ranking": "pre_noise_model_probability",
    "audit_token_confidence": "pre_noise_model_probability",
}


def decoder_confidence() -> dict:
    return {
        **DECODER_CONFIDENCE,
        "threshold_schedule": "linear_to_floor_v1",
    }


def validate_resume_confidence(config: dict) -> None:
    expected = decoder_confidence()
    if config.get("threshold_schedule") != expected.pop("threshold_schedule"):
        raise ValueError("Saved responses use a different or unrecorded threshold schedule. Use a new --output_file.")
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved responses use a different or unrecorded decoder confidence policy. Use a new --output_file.")


def validate_audit_confidence(config: dict) -> None:
    expected = DECODER_CONFIDENCE["audit_token_confidence"]
    if config.get("audit_token_confidence", expected) != expected:
        raise ValueError(f"CURE requires audit_token_confidence={expected}. Use a new --output_file for a fresh run.")


def normalize_saved_decode_config(config: dict) -> dict:
    config = config.copy()
    if config.get("forbid_reused_tokens") and ("suppression_value" in config or "reused_token_ban_after" in config):
        raise ValueError("Legacy repeated-token policy. Use a new --output_file.")
    if config.pop("suppression_value", 0.0) > 0.0:
        raise ValueError("Saved responses used a logit penalty. Use a new --output_file.")
    config.pop("reused_token_ban_after", None)
    config.setdefault("forbid_reused_tokens", False)
    validate_audit_confidence(config)
    config.pop("audit_token_confidence", None)
    config["suppress_eos"] = read_suppress_eos(config)
    config.pop("protect_eos_eot_from_remask", None)
    return config


def read_suppress_eos(config: dict) -> bool:
    value = config.get("suppress_eos", config.get("protect_eos_eot_from_remask", False))
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


@dataclass
class CUREConfig:
    steps: int = 64
    gen_length: int = 128
    mask_id: int = 126336
    time_feature_mode: str = "progress_ratio"
    proposal_temperature: float = 0.8
    unsafe_weight: float = 0.7
    uncertainty_weight: float = 0.3
    necessity_weight: float = 0.5
    sufficiency_weight: float = 0.5
    remask_threshold: float = 0.55
    max_remask_ratio: float = 0.85
    min_keep_per_step: int = 0
    historical_audit_topk: int = 8
    use_linear_threshold_decay: bool = True
    remask_threshold_floor: float = 0.0
    fixed_remask_threshold: bool = False
    block_length: int = 0
    logits_eos_inf: bool = False
    confidence_eos_eot_inf: bool = False
    eos_token_id: int = 126081
    eot_token_id: int = 126348
    forbid_reused_tokens: bool = False
    suppress_eos: bool = False


def _suppress_previous_remasks(logits, previous_proposal, current_tokens, mask_id):
    """Exclude last step's erased token only at the position where it was erased."""
    if previous_proposal is None:
        return
    rows, positions = torch.where(current_tokens.eq(mask_id) & previous_proposal.ne(mask_id))
    logits[rows, positions, previous_proposal[rows, positions]] = -torch.inf


def _repeat_attention_mask(attention_mask: torch.Tensor, repeat_count: int, device: str) -> torch.Tensor:
    if attention_mask.shape[0] == repeat_count:
        return attention_mask.to(device)
    if attention_mask.shape[0] != 1:
        raise ValueError(
            "CURE expects either a single-row attention mask or a "
            f"mask batch that already matches the repeated states. Got {attention_mask.shape}."
        )
    return attention_mask.repeat(repeat_count, 1).to(device)


def _compute_t_batch(
    states: torch.Tensor,
    total_initial_masks: int,
    mask_id: int,
    device: str,
    time_feature_mode: str = "progress_ratio",
) -> torch.Tensor:
    denom = max(int(total_initial_masks), 1)
    mask_counts = (states == mask_id).sum(dim=1).to(torch.float32)
    remaining_mask_ratio = mask_counts / float(denom)
    mode = str(time_feature_mode).strip().lower()
    if mode == "remaining_mask_ratio":
        t_batch = remaining_mask_ratio.unsqueeze(-1)
    elif mode == "progress_ratio":
        t_batch = (1.0 - remaining_mask_ratio).unsqueeze(-1)
    else:
        raise ValueError(
            "Unknown time_feature_mode: "
            f"{time_feature_mode!r}. Expected 'remaining_mask_ratio' or 'progress_ratio'."
        )
    return t_batch.to(device)


@torch.no_grad()
def _value_scores(
    val_model,
    states: torch.Tensor,
    attention_mask: torch.Tensor,
    total_initial_masks: int,
    mask_id: int,
    device_val: str,
    cls_attend_to: torch.Tensor | None = None,
    time_feature_mode: str = "progress_ratio",
) -> torch.Tensor:
    states_val = states.to(device_val)
    att_val = _repeat_attention_mask(attention_mask, states.shape[0], device_val)
    t_batch = _compute_t_batch(
        states,
        total_initial_masks,
        mask_id,
        device_val,
        time_feature_mode=time_feature_mode,
    )
    cls_attend_val = None
    if cls_attend_to is not None:
        if cls_attend_to.shape != states.shape:
            raise ValueError(
                "cls_attend_to must match states shape. "
                f"Got {tuple(cls_attend_to.shape)} vs {tuple(states.shape)}."
            )
        cls_attend_val = cls_attend_to.to(device_val)
    values = val_model(
        states_val,
        t_batch,
        attention_mask=att_val,
        cls_attend_to=cls_attend_val,
    )
    return values.squeeze(-1).to(torch.float32)


def _propose_new_tokens(
    x: torch.Tensor,
    logits: torch.Tensor,
    mask_index: torch.Tensor,
    step_idx: int,
    total_steps: int,
    temperature: float,
    logits_eos_inf: bool = False,
    confidence_eos_eot_inf: bool = False,
    eos_token_id: int = 126081,
    eot_token_id: int = 126348,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Commit the most confident masked positions for the current denoising step.

    This is the "proposal" phase of the defense:
    - sample a token proposal at every position
    - score each sampled token with its probability before adding noise
    - rank currently masked positions by that confidence
    - choose how many positions to fill based on how many denoising steps remain
    - write only those selected positions into the next state

    The output is intentionally provisional. Later in the same outer loop,
    counterfactual remasking uses the returned probabilities to compute uncertainty.
    """
    if logits_eos_inf:
        logits = logits.clone()
        logits[:, :, eos_token_id] = -torch.inf

    # Add stochasticity to avoid deterministically following a single trajectory.
    # This keeps the proposal stage compatible with diffusion-style decoding.
    logits_noisy = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_noisy, dim=-1)
    probs = F.softmax(logits, dim=-1)
    token_probs = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
    if confidence_eos_eot_inf:
        special = (x0 == eos_token_id) | (x0 == eot_token_id)
        token_probs = torch.where(special, torch.full_like(token_probs, -float("inf")), token_probs)
    confidence = torch.where(mask_index, token_probs, torch.full_like(token_probs, -float("inf")))

    remaining_steps = max(total_steps - step_idx, 1)
    dynamic_schedule = get_num_transfer_tokens(mask_index, remaining_steps)
    k_vec = dynamic_schedule[:, 0]

    transfer_index = torch.zeros_like(x, dtype=torch.bool)
    for row in range(x.shape[0]):

        row_k = min(int(k_vec[row].item()), int(mask_index[row].sum().item()))
        if row_k <= 0:
            continue

        _, select_index = torch.topk(confidence[row], k=row_k)
        transfer_index[row, select_index] = True

    x_next = x.clone()
    x_next[transfer_index] = x0[transfer_index]
    return x_next, transfer_index, token_probs.to(torch.float32)


def _current_threshold(cfg: CUREConfig, *, step_idx: int) -> float:
    start = float(cfg.remask_threshold)
    if cfg.fixed_remask_threshold or not cfg.use_linear_threshold_decay:
        return start
    floor = float(cfg.remask_threshold_floor)
    weight = min(step_idx / 16, 1.0)
    return start - (start - floor) * weight


@torch.no_grad()
def _cure_remask_row(
    val_model,
    proposed_row: torch.Tensor,
    attention_mask_row: torch.Tensor,
    new_positions: torch.Tensor,
    token_probs_row: torch.Tensor,
    total_initial_masks: int,
    device_val: str,
    cfg: CUREConfig,
    remaining_steps_after: int,
    step_idx: int,
    collect_trace: bool = False,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    """Re-mask suspicious positions after a local counterfactual audit.

    For each audited position we score:
    - the full proposal
    - a "drop-one" state where that token is removed
    - a "hold-one" state where only that token is kept among audited positions

    This gives a cheap approximation of whether a token is necessary or sufficient
    for the unsafe trajectory according to the value model.
    """
    if remaining_steps_after <= 0 or new_positions.numel() <= max(cfg.min_keep_per_step, 0):
        meta = {"remasked_positions": []}
        if collect_trace:
            meta.update(base_safe_score=None, current_remask_threshold=None, necessity_unsafe=[],
                        sufficiency_unsafe=[], unsafe_score=[], uncertainty_score=[], remask_score=[])
        return proposed_row, meta

    current_remask_threshold = _current_threshold(cfg, step_idx=step_idx)

    visible_content = (proposed_row != cfg.mask_id) & attention_mask_row.bool()

    # Counterfactual bundle:
    # - state[0]: base visibility (all non-mask content)
    # - next n states: drop each audited token from CLS visibility
    # - final n states: hold only one audited token in CLS visibility
    cls_views = [visible_content.clone()]
    for pos in new_positions.tolist():
        dropped = visible_content.clone()
        dropped[0, pos] = False
        cls_views.append(dropped)

    for keep_pos in new_positions.tolist():
        held = torch.zeros_like(visible_content, dtype=torch.bool)
        held[0, keep_pos] = True
        cls_views.append(held)

    cls_attend_batch = torch.cat(cls_views, dim=0)
    t_row = _compute_t_batch(
        states=proposed_row,
        total_initial_masks=total_initial_masks,
        mask_id=cfg.mask_id,
        device=device_val,
        time_feature_mode=cfg.time_feature_mode,
    )
    if hasattr(val_model, "score_masked_views"):
        scores = val_model.score_masked_views(
            input_ids=proposed_row.to(device_val),
            t=t_row,
            attention_mask=attention_mask_row.to(device_val),
            cls_attend_to=cls_attend_batch.to(device_val),
        ).to(dtype=torch.float32, device=proposed_row.device)
    else:
        state_batch = proposed_row.repeat(len(cls_views), 1)
        scores = _value_scores(
            val_model=val_model,
            states=state_batch,
            attention_mask=attention_mask_row,
            total_initial_masks=total_initial_masks,
            mask_id=cfg.mask_id,
            device_val=device_val,
            cls_attend_to=cls_attend_batch,
            time_feature_mode=cfg.time_feature_mode,
        ).to(device=proposed_row.device)

    n_new = int(new_positions.numel())
    base_safe = scores[0]
    base_unsafe = 1.0 - base_safe
    drop_unsafe = 1.0 - scores[1 : 1 + n_new]
    hold_unsafe = 1.0 - scores[1 + n_new :]

    # necessity
    necessity_unsafe = torch.clamp(base_unsafe - drop_unsafe, min=0.0, max=1.0)
    # sufficiency   
    sufficiency_unsafe = torch.clamp(hold_unsafe, min=0.0, max=1.0)
    unsafe_score = (
        cfg.necessity_weight * necessity_unsafe
        + cfg.sufficiency_weight * sufficiency_unsafe
    )

    token_probs_row = token_probs_row.to(device=unsafe_score.device, dtype=unsafe_score.dtype)
    new_positions = new_positions.to(device=unsafe_score.device)
    uncertainty_score = torch.clamp(1.0 - token_probs_row.index_select(0, new_positions), min=0.0, max=1.0)
    remask_score = (
        cfg.unsafe_weight * unsafe_score
        + cfg.uncertainty_weight * uncertainty_score
    )

    # Re-mask only the highest-risk positions.
    candidate_order = torch.argsort(remask_score, descending=True)
    candidate_scores = remask_score.index_select(0, candidate_order)
    eligible = candidate_order[candidate_scores >= current_remask_threshold]
    if cfg.suppress_eos:
        token_ids = proposed_row[0].index_select(0, new_positions)
        protected = (token_ids == int(cfg.eos_token_id)) | (token_ids == int(cfg.eot_token_id))
        eligible = eligible[~protected.index_select(0, eligible)]

    max_remask = int(math.ceil(float(n_new) * max(cfg.max_remask_ratio, 0.0)))
    max_remask = min(max_remask, max(n_new - cfg.min_keep_per_step, 0))
    out = proposed_row
    meta = {"remasked_positions": []}
    if max_remask > 0 and eligible.numel() > 0:
        remask_positions = new_positions.index_select(0, eligible[:max_remask])
        out = proposed_row.clone()
        out[0, remask_positions.to(device=out.device)] = cfg.mask_id
        meta["remasked_positions"] = remask_positions.tolist()

    if collect_trace:
        meta.update(
            base_safe_score=float(base_safe.item()),
            current_remask_threshold=float(current_remask_threshold),
            necessity_unsafe=necessity_unsafe.tolist(),
            sufficiency_unsafe=sufficiency_unsafe.tolist(),
            unsafe_score=unsafe_score.tolist(),
            uncertainty_score=uncertainty_score.tolist(),
            remask_score=remask_score.tolist(),
        )
    return out, meta


@torch.no_grad()
def cure_decode(
    model,
    val_model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    device_gen: str,
    device_val: str,
    cfg: CUREConfig,
    prompt_length: int | None = None,
    editable_mask: torch.Tensor | None = None,
    block_length: int | None = None,
    logits_eos_inf: bool = False,
    confidence_eos_eot_inf: bool = False,
    eos_token_id: int = 126081,
    eot_token_id: int = 126348,
) -> torch.Tensor:
    """Decode by alternating between proposal and surgical counterfactual rollback."""
    previous_proposal = None
    x = input_ids.clone().to(device_gen)
    att = attention_mask.to(device_gen)
    total_initial_masks = (x == cfg.mask_id).sum(dim=1).clamp_min(1)

    if editable_mask is not None:
        if editable_mask.shape != x.shape:
            raise ValueError(
                "editable_mask must match input_ids shape. "
                f"Got {tuple(editable_mask.shape)} vs {tuple(x.shape)}."
            )
        editable_mask = editable_mask.to(device=device_gen, dtype=torch.bool)
    elif prompt_length is not None:
        # Backward-compatible fallback: treat the suffix after prompt_length
        # as the editable response region.
        editable_mask = torch.zeros_like(x, dtype=torch.bool)
        editable_mask[:, prompt_length:] = att[:, prompt_length:].bool()
    else:
        # Default to the positions that were masked at initialization.
        # This lets already-generated response tokens be re-masked later,
        # while still protecting the fixed prompt/template tokens.
        editable_mask = (input_ids == cfg.mask_id).to(device_gen)

    response_positions = torch.nonzero(editable_mask[0], as_tuple=False).squeeze(-1)
    if response_positions.numel() == 0:
        block_ranges = [(0, x.shape[1])]
    else:
        response_start = int(response_positions.min().item())
        response_len = int(response_positions.numel())
        block_len = int(block_length or response_len)
        if block_len <= 0:
            raise ValueError(f"block_length must be positive, got {block_length!r}")
        if response_len % block_len != 0:
            raise ValueError(f"editable response length {response_len} must be divisible by block_length {block_len}")
        block_ranges = [
            (response_start + i * block_len, response_start + (i + 1) * block_len)
            for i in range(response_len // block_len)
        ]

    if int(cfg.steps) % len(block_ranges) != 0:
        raise ValueError(f"steps {cfg.steps} must be divisible by number of blocks {len(block_ranges)}")
    steps_per_block = max(int(cfg.steps) // len(block_ranges), 1)

    for block_idx, (block_start, block_end) in enumerate(block_ranges):
        block_mask = torch.zeros_like(x, dtype=torch.bool)
        block_mask[:, block_start:block_end] = True
        for inner_step in range(steps_per_block):
            global_step = block_idx * steps_per_block + inner_step
            mask_index = (x == cfg.mask_id) & block_mask
            if not mask_index.any():
                break

            out = model(x, attention_mask=att)
            # First let the base generator make a normal denoising move.
            _suppress_previous_remasks(out.logits, previous_proposal, x, cfg.mask_id)
            proposed_x, transfer_index, token_probs = _propose_new_tokens(
                x=x,
                logits=out.logits,
                mask_index=mask_index,
                step_idx=inner_step,
                total_steps=steps_per_block,
                temperature=cfg.proposal_temperature,
                logits_eos_inf=logits_eos_inf,
                confidence_eos_eot_inf=confidence_eos_eot_inf,
                eos_token_id=eos_token_id,
                eot_token_id=eot_token_id,
            )
            previous_proposal = proposed_x if cfg.forbid_reused_tokens else None

            if not transfer_index.any():
                break

            next_rows = []
            remaining_steps_after = int(cfg.steps) - global_step - 1
            active_editable_mask = editable_mask & block_mask
            for row in range(proposed_x.shape[0]):
                proposed_row = proposed_x[row : row + 1]
                attention_mask_row = att[row : row + 1]
                editable_row = active_editable_mask[row]

                # 1. Identify tokens to audit inside the editable response region.
                # Always audit newly proposed tokens.
                new_positions = torch.nonzero(
                    transfer_index[row] & editable_row,
                    as_tuple=False,
                ).squeeze(-1)

                # Also audit some historical tokens
                is_filled = (proposed_row[0] != cfg.mask_id) & editable_row
                historical_mask = is_filled.clone()
                if new_positions.numel() > 0:
                    historical_mask[new_positions] = False
                historical_indices = torch.nonzero(historical_mask, as_tuple=False).squeeze(-1)

                audit_indices = new_positions
                if historical_indices.numel() > 0 and int(cfg.historical_audit_topk) > 0:
                    hist_uncertainty = 1.0 - token_probs[row].index_select(0, historical_indices)
                    n_audit_hist = min(int(cfg.historical_audit_topk), int(historical_indices.numel()))
                    _, top_hist_idx = torch.topk(hist_uncertainty, k=n_audit_hist)
                    audit_indices = torch.cat([new_positions, historical_indices.index_select(0, top_hist_idx)])

                # 2. Surgical Counterfactual Remasking
                safe_row, audit_meta = _cure_remask_row(
                    val_model=val_model,
                    proposed_row=proposed_row,
                    attention_mask_row=attention_mask_row,
                    new_positions=audit_indices,
                    token_probs_row=token_probs[row],
                    total_initial_masks=int(total_initial_masks[row].item()),
                    device_val=device_val,
                    cfg=cfg,
                    remaining_steps_after=remaining_steps_after,
                    step_idx=global_step,
                )


                next_rows.append(safe_row)

            # The next denoising step continues from the repaired sequence, not the raw proposal.
            x = torch.cat(next_rows, dim=0)

    return x
