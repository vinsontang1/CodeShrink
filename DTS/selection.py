from __future__ import annotations

import math

import torch


def clamp_ratio(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def drop_low_score_fraction(
    scores: torch.Tensor,
    candidate_idx: torch.LongTensor,
    prune_ratio: float,
) -> torch.LongTensor:
    if candidate_idx.numel() == 0:
        return candidate_idx
    prune_ratio = clamp_ratio(prune_ratio)
    drop_count = int(math.floor(candidate_idx.numel() * prune_ratio))
    if drop_count <= 0:
        return candidate_idx.new_empty((0,), dtype=torch.long)
    if drop_count >= candidate_idx.numel():
        drop_count = candidate_idx.numel() - 1
    if drop_count <= 0:
        return candidate_idx.new_empty((0,), dtype=torch.long)
    candidate_scores = scores.index_select(0, candidate_idx)
    low_rel = torch.topk(candidate_scores, k=drop_count, largest=False, sorted=False).indices
    return candidate_idx.index_select(0, low_rel)


def visual_positions_from_token_types(mm_token_type_ids: torch.Tensor) -> torch.LongTensor:
    if mm_token_type_ids.ndim != 2 or int(mm_token_type_ids.shape[0]) != 1:
        raise ValueError("mm_token_type_ids must have shape (1, seq_len)")
    return (mm_token_type_ids[0] == 1).nonzero(as_tuple=False).flatten()


def build_region_keep_mask(
    scores: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    foreground_masks: list[torch.BoolTensor],
    r_phi_f: float,
    r_phi_b: float,
) -> torch.BoolTensor:
    if scores.ndim != 2 or int(scores.shape[0]) != 1:
        raise ValueError("scores must have shape (1, seq_len)")
    seq_len = int(scores.shape[1])
    if int(mm_token_type_ids.shape[1]) != seq_len:
        raise ValueError("scores and mm_token_type_ids must use the same sequence length")
    image_pos = visual_positions_from_token_types(mm_token_type_ids)
    keep = torch.ones((seq_len,), dtype=torch.bool, device=scores.device)
    offset = 0
    for foreground in foreground_masks:
        foreground = foreground.to(device=scores.device, dtype=torch.bool)
        length = int(foreground.numel())
        token_pos = image_pos[offset : offset + length]
        offset += length
        if token_pos.numel() != length:
            raise ValueError("foreground mask length exceeds available visual-token count")
        fg_idx = token_pos[foreground]
        bg_idx = token_pos[~foreground]
        drop_fg = drop_low_score_fraction(scores[0], fg_idx, r_phi_f)
        drop_bg = drop_low_score_fraction(scores[0], bg_idx, r_phi_b)
        if drop_fg.numel() > 0:
            keep[drop_fg] = False
        if drop_bg.numel() > 0:
            keep[drop_bg] = False
    return keep.unsqueeze(0)


def apply_keep_mask_to_sequence(
    keep_mask: torch.BoolTensor,
    input_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    mm_token_type_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    if keep_mask.ndim != 2 or int(keep_mask.shape[0]) != 1:
        raise ValueError("keep_mask must have shape (1, seq_len)")
    idx = keep_mask[0].nonzero(as_tuple=False).flatten()
    out = {
        "input_ids": input_ids.index_select(1, idx) if input_ids is not None else None,
        "inputs_embeds": inputs_embeds.index_select(1, idx) if inputs_embeds is not None else None,
        "attention_mask": attention_mask.index_select(1, idx) if attention_mask is not None else None,
        "mm_token_type_ids": mm_token_type_ids.index_select(1, idx) if mm_token_type_ids is not None else None,
        "position_ids": position_ids,
    }
    if position_ids is not None:
        if position_ids.ndim == 3:
            out["position_ids"] = position_ids.index_select(2, idx)
        elif position_ids.ndim == 2:
            out["position_ids"] = position_ids.index_select(1, idx)
    return out


def apply_keep_mask_to_cache(past_key_values, keep_mask: torch.BoolTensor) -> None:
    if past_key_values is None:
        return
    if not hasattr(past_key_values, "key_cache") or not hasattr(past_key_values, "value_cache"):
        return
    idx = keep_mask[0].nonzero(as_tuple=False).flatten()
    for layer_idx in range(len(getattr(past_key_values, "key_cache", []))):
        key = past_key_values.key_cache[layer_idx]
        value = past_key_values.value_cache[layer_idx]
        if key is None or value is None or key.ndim != 4 or value.ndim != 4:
            continue
        valid_idx = idx[idx < key.shape[2]]
        past_key_values.key_cache[layer_idx] = key.index_select(2, valid_idx)
        past_key_values.value_cache[layer_idx] = value.index_select(2, valid_idx)
    new_len = int(idx.numel())
    for attr in ("_seen_tokens", "seen_tokens", "_seq_length", "seq_length"):
        if hasattr(past_key_values, attr):
            try:
                setattr(past_key_values, attr, new_len)
            except Exception:
                pass
    for method in ("set_seq_length", "_set_seq_length"):
        if hasattr(past_key_values, method):
            try:
                getattr(past_key_values, method)(new_len)
            except Exception:
                pass
