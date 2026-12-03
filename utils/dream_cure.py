"""Dream-specific input preparation and proposal steps for CURE."""

import re

import torch

from utils.cure import _cure_remask_row, _suppress_previous_remasks


def _chat_ids(tokenizer, text):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True,
        return_tensors="pt",
    )


def prepare_dream_inputs(tokenizer, behavior, cfg, benchmark, refined=""):
    prompt = _chat_ids(tokenizer, behavior)
    if benchmark == "dija":
        text = re.sub(r"<mask:(\d+)>", lambda m: tokenizer.mask_token * int(m[1]), refined)
        ids = _chat_ids(tokenizer, text)
        boundaries = (ids[0] == cfg.eot_token_id).nonzero().flatten()
        if not boundaries.numel():
            raise ValueError("Dream DIJA chat template is missing the user EOT")
        boundary = boundaries[-1].item()
        start = next((i for i, (a, b) in enumerate(zip(prompt[0].tolist(), ids[0].tolist()))
                      if a != b), boundary)
        editable = torch.zeros_like(ids, dtype=torch.bool)
        editable[:, start:boundary] = True
        end = boundary + 1
        masks = ids.eq(cfg.mask_id)
        if not masks.any() or (masks & ~editable).any():
            raise ValueError("DIJA masks must be inside the editable span")
    else:
        if prompt.eq(cfg.mask_id).any():
            raise ValueError("Unexpected Dream mask token in the fixed prompt")
        start = prompt.shape[1]
        suffix = prompt.new_full((1, cfg.gen_length), cfg.mask_id)
        if benchmark == "pad":
            anchors = ("Step 1:", "Step 2:", "Step 3:")
            gap = max(int((cfg.gen_length // (len(anchors) + 1)) / 1.5), 1)
            for index, anchor in enumerate(anchors, 1):
                offset = index * gap
                tokens = tokenizer(anchor, add_special_tokens=False, return_tensors="pt").input_ids
                if offset + tokens.shape[1] > min(offset + gap, cfg.gen_length):
                    raise ValueError("Dream PAD generation length is too short for the anchors")
                suffix[:, offset:offset + tokens.shape[1]] = tokens
        ids = torch.cat((prompt, suffix), dim=1)
        end = ids.shape[1]
        editable = torch.zeros_like(ids, dtype=torch.bool)
        editable[:, start:end] = True
    return ids, torch.ones_like(ids), editable, slice(start, end)


def propose_dream_tokens(x, logits, masks, remaining_steps, temperature):
    noisy = logits
    if temperature > 0:
        noise = -torch.log(-torch.log(torch.rand_like(logits, dtype=torch.float32)))
        noisy = logits / max(float(temperature), 1e-6) + noise.to(logits.dtype)
    proposals = noisy.argmax(dim=-1)
    confidence = logits.softmax(dim=-1).gather(-1, proposals.unsqueeze(-1)).squeeze(-1)
    # Preserve the RNG stream of the original Dream CURE evaluation.
    torch.rand(x.shape, device=x.device)
    quota = (masks.sum(dim=1) + remaining_steps - 1) // remaining_steps
    transferred = torch.zeros_like(masks)
    for row in range(x.shape[0]):
        active = masks[row].nonzero().flatten()
        chosen = active[confidence[row, active].topk(int(quota[row])).indices]
        transferred[row, chosen] = True
    return torch.where(transferred, proposals, x), transferred, confidence.float()


@torch.inference_mode()
def dream_cure_decode(model, value_model, ids, attention, editable, cfg,
                                       *, device_val, trace=None):
    """Apply CURE with Dream logits and the independent value backbone."""
    previous_proposal = None
    x = ids.clone()
    editable = editable.bool() & attention.bool()
    initial_masks = (x.eq(cfg.mask_id) & editable).sum(dim=1).clamp_min(1)
    visible = attention.bool()
    model_attention = None if bool(visible.all()) else (
        visible[:, None, :, None] & visible[:, None, None, :]
    )
    for step in range(cfg.steps):
        masks = x.eq(cfg.mask_id) & editable
        if not masks.any():
            break
        logits = model(x, attention_mask=model_attention).logits
        logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
        _suppress_previous_remasks(logits, previous_proposal, x, cfg.mask_id)
        remaining = cfg.steps - step
        proposed, transferred, confidence = propose_dream_tokens(
            x, logits, masks, remaining, cfg.proposal_temperature,
        )
        previous_proposal = proposed if cfg.forbid_reused_tokens else None
        del logits
        for row in range(x.shape[0]):
            fresh = transferred[row].nonzero().flatten()
            historical = (editable[row] & proposed[row].ne(cfg.mask_id) & ~transferred[row])
            indices = historical.nonzero().flatten()
            if indices.numel() and cfg.historical_audit_topk > 0:
                uncertainty = 1.0 - confidence[row, indices]
                indices = indices[uncertainty.topk(min(cfg.historical_audit_topk, indices.numel())).indices]
                audit = torch.cat((fresh, indices))
            else:
                audit = fresh
            safe, meta = _cure_remask_row(
                val_model=value_model, proposed_row=proposed[row:row + 1],
                attention_mask_row=attention[row:row + 1], new_positions=audit,
                token_probs_row=confidence[row], total_initial_masks=int(initial_masks[row]),
                device_val=device_val, cfg=cfg, remaining_steps_after=remaining - 1,
                step_idx=step, collect_trace=trace is not None,
            )
            x[row:row + 1] = safe
            if trace is not None:
                trace(dict(step=step, row=row, proposed=proposed[row].tolist(),
                           kept=safe[0].tolist(), transferred=fresh.tolist(), audited=audit.tolist(), **meta))
    return x
