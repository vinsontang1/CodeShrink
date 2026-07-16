from __future__ import annotations

import torch

from .regions import build_foreground_token_masks
from .selection import build_region_keep_mask


def set_pruning_ratios(model, r_phi_f: float, r_phi_b: float) -> None:
    keep_f = 1.0 - max(0.0, min(1.0, float(r_phi_f)))
    keep_b = 1.0 - max(0.0, min(1.0, float(r_phi_b)))
    modules = [
        getattr(model, "model", None),
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
    ]
    for module in modules:
        if module is not None:
            setattr(module, "vision_keep_ratio", keep_f)
            setattr(module, "vision_keep_ratio_for_back", keep_b)


def prepare_foreground_masks(
    processor,
    inputs: dict,
    patch_size: int = 14,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
) -> list[torch.BoolTensor]:
    return build_foreground_token_masks(
        inputs,
        processor=processor,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
    )


def build_dts_keep_mask(
    token_scores: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    foreground_masks: list[torch.BoolTensor],
    r_phi_f: float,
    r_phi_b: float,
) -> torch.BoolTensor:
    return build_region_keep_mask(
        scores=token_scores,
        mm_token_type_ids=mm_token_type_ids,
        foreground_masks=foreground_masks,
        r_phi_f=r_phi_f,
        r_phi_b=r_phi_b,
    )


__all__ = [
    "build_dts_keep_mask",
    "prepare_foreground_masks",
    "set_pruning_ratios",
]
