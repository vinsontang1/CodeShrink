from __future__ import annotations

import torch
import torch.nn.functional as F


def image_mean_std(processor) -> tuple[torch.Tensor, torch.Tensor]:
    image_processor = getattr(processor, "image_processor", None) or getattr(processor, "feature_extractor", None)
    mean = getattr(image_processor, "image_mean", None) or getattr(image_processor, "mean", None)
    std = getattr(image_processor, "image_std", None) or getattr(image_processor, "std", None)
    if mean is None or std is None:
        raise ValueError("processor must provide image_mean and image_std")
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)


def unnormalize_patches(patches: torch.Tensor, processor) -> torch.Tensor:
    mean, std = image_mean_std(processor)
    mean = mean.to(device=patches.device, dtype=patches.dtype).view(1, 3, 1, 1, 1)
    std = std.to(device=patches.device, dtype=patches.dtype).view(1, 3, 1, 1, 1)
    return patches * std + mean


def unpack_pixel_values_to_patches(
    pixel_values: torch.Tensor,
    patch_size: int,
    temporal_patch_size: int = 2,
) -> torch.Tensor:
    if pixel_values.ndim != 2:
        raise ValueError(f"expected pixel_values with shape (num_patches, flat_dim), got {tuple(pixel_values.shape)}")
    expected_dim = 3 * temporal_patch_size * patch_size * patch_size
    if int(pixel_values.shape[1]) != expected_dim:
        raise ValueError(f"expected flat_dim={expected_dim}, got {int(pixel_values.shape[1])}")
    return pixel_values.view(pixel_values.shape[0], 3, temporal_patch_size, patch_size, patch_size)


def histogram_triangle_threshold(scores: torch.Tensor, num_bins: int = 256) -> torch.Tensor:
    values = scores.float()
    lo = values.min()
    hi = values.max()
    if (hi - lo).item() < 1e-12:
        return lo - 1.0
    bins = max(16, int(num_bins))
    normalized = (values - lo) / (hi - lo)
    bin_idx = torch.clamp((normalized * (bins - 1)).long(), 0, bins - 1)
    hist = torch.bincount(bin_idx, minlength=bins).float()
    peak = int(torch.argmax(hist).item())
    nonzero = (hist > 0).nonzero(as_tuple=False).flatten()
    if nonzero.numel() == 0:
        return lo
    left = int(nonzero[0].item())
    right = int(nonzero[-1].item())
    end = left if peak - left >= right - peak else right
    x1 = float(peak)
    y1 = float(hist[peak].item())
    x2 = float(end)
    y2 = float(hist[end].item())
    dx = x2 - x1
    dy = y2 - y1
    denom = (dx * dx + dy * dy) ** 0.5
    if denom < 1e-12:
        return lo + (hi - lo) * (float(peak) / float(bins - 1))
    if end < peak:
        xs = torch.arange(end, peak + 1, device=hist.device, dtype=torch.float32)
    else:
        xs = torch.arange(peak, end + 1, device=hist.device, dtype=torch.float32)
    ys = hist[xs.long()]
    dist = (dy * xs - dx * ys + x2 * y1 - y2 * x1).abs() / denom
    threshold_bin = int(xs[int(torch.argmax(dist).item())].item())
    return lo + (hi - lo) * (float(threshold_bin) / float(bins - 1))


def local_std(gray: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    mean = F.avg_pool2d(gray, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    mean_square = F.avg_pool2d(gray * gray, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    return (mean_square - mean * mean).clamp_min(0.0).sqrt()


def background_gray(gray: torch.Tensor, num_bins: int = 64) -> torch.Tensor:
    values = gray.detach().float().reshape(-1)
    lo = values.min()
    hi = values.max()
    if (hi - lo).item() < 1e-12:
        return lo
    bins = max(16, int(num_bins))
    normalized = (values - lo) / (hi - lo)
    idx = torch.clamp((normalized * (bins - 1)).long(), 0, bins - 1)
    hist = torch.bincount(idx, minlength=bins).float()
    peak = int(torch.argmax(hist).item())
    return lo + (hi - lo) * ((float(peak) + 0.5) / float(bins))


def foreground_patch_mask(patches: torch.Tensor, processor) -> torch.BoolTensor:
    if patches.ndim != 5 or int(patches.shape[1]) != 3:
        raise ValueError(f"expected patches with shape (N, 3, T, P, P), got {tuple(patches.shape)}")
    x = unnormalize_patches(patches.float(), processor).mean(dim=2)
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    gray = F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1)
    laplacian = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3)
    edge_score = F.conv2d(gray, laplacian, padding=1).abs().mean(dim=(1, 2, 3))
    texture_score = local_std(gray, kernel_size=5).mean(dim=(1, 2, 3))
    bg_score = (gray - background_gray(gray)).abs().mean(dim=(1, 2, 3))
    edge_threshold = histogram_triangle_threshold(edge_score)
    texture_threshold = histogram_triangle_threshold(texture_score)
    bg_threshold = histogram_triangle_threshold(bg_score)
    background = (edge_score < edge_threshold) & (texture_score < texture_threshold) & (bg_score < bg_threshold)
    return ~background


def patch_mask_to_token_mask(
    patch_mask: torch.BoolTensor,
    merge_size: int,
    grid_thw: tuple[int, int, int],
) -> torch.BoolTensor:
    if patch_mask.dtype != torch.bool or patch_mask.ndim != 1:
        raise ValueError("patch_mask must be a 1D bool tensor")
    t, h, w = [int(x) for x in grid_thw]
    merge = int(merge_size)
    if h % merge != 0 or w % merge != 0:
        raise ValueError("grid height and width must be divisible by merge_size")
    expected = t * h * w
    if int(patch_mask.numel()) != expected:
        raise ValueError(f"patch_mask length must be {expected}, got {int(patch_mask.numel())}")
    mask = patch_mask.view(t, h, w)
    mask = mask.view(t, h // merge, merge, w // merge, merge)
    mask = mask.permute(0, 1, 3, 2, 4).contiguous().view(-1, merge * merge)
    return mask.any(dim=1)


def build_foreground_token_masks(
    inputs: dict,
    processor,
    patch_size: int,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
) -> list[torch.BoolTensor]:
    image_grid_thw = inputs.get("image_grid_thw")
    pixel_values = inputs.get("pixel_values")
    if image_grid_thw is None or pixel_values is None:
        return []
    grids = image_grid_thw.tolist()
    patches = unpack_pixel_values_to_patches(pixel_values, patch_size, temporal_patch_size)
    counts = [int(t * h * w) for t, h, w in grids]
    masks = []
    offset = 0
    for grid, count in zip(grids, counts):
        image_patches = patches[offset : offset + count]
        offset += count
        patch_mask = foreground_patch_mask(image_patches, processor)
        masks.append(patch_mask_to_token_mask(patch_mask, merge_size, tuple(grid)))
    return masks
