"""Region masks for compositing the per-pass predictions (torch only, no Forge import)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def region_masks_from_mapping(mapping, width: int, height: int) -> torch.Tensor:
    """Forge Couple Advanced mapping [[x1, x2, y1, y2, weight], ...] (fractions of the image)
    -> [R, height, width] float masks, same arithmetic as lib_couple.mapping.advanced_mapping."""
    masks = []
    for x1, x2, y1, y2, w in mapping:
        m = torch.zeros((height, width))
        m[int(height * y1): int(height * y2), int(width * x1): int(width * x2)] = float(w)
        masks.append(m)
    return torch.stack(masks, dim=0)


def mask_from_rect_px(rect_px, weight: float, width: int, height: int) -> torch.Tensor:
    """Pixel-exact mask for one Basic layout entry (same slice arithmetic as
    lib_couple.mapping.basic_mapping)."""
    x1, x2, y1, y2 = rect_px
    m = torch.zeros((height, width))
    m[y1:y2, x1:x2] = float(weight)
    return m


def tile_masks_from_basic_layout(layout, width: int, height: int) -> torch.Tensor:
    """[tile_count, height, width] masks for the Basic tiles only (the
    background entry is not a region and is not part of the sampler passes)."""
    return torch.stack(
        [mask_from_rect_px(e.rect_px, e.weight, width, height) for e in layout.tiles],
        dim=0,
    )


def pass_weights(region_masks: torch.Tensor, region_sets: list, latent_hw: tuple[int, int]) -> tuple[list, list[torch.Tensor]]:
    """Group regions that use the same LoRA set into one pass and return
    (pass_sets, weights) where weights[k] is [H, W] at latent resolution and the
    weights sum to exactly 1 at every latent pixel.

    Pixels that no region covers go to the pass with an empty regional set
    (= only common LoRAs), which is added when needed."""
    h, w = latent_hw
    r = region_masks.float().unsqueeze(1)                      # [R,1,Hpx,Wpx]
    lat = F.interpolate(r, size=(h, w), mode="area").squeeze(1)  # [R,h,w]
    total = lat.sum(dim=0)                                     # [h,w]
    own = lat / total.clamp_min(1e-8)
    uncovered = (total <= 1e-8).float()

    pass_sets: list = []
    weights: list[torch.Tensor] = []
    for i, s in enumerate(region_sets):
        s = frozenset(s)
        if s in pass_sets:
            weights[pass_sets.index(s)] = weights[pass_sets.index(s)] + own[i]
        else:
            pass_sets.append(s)
            weights.append(own[i].clone())
    if uncovered.any():
        empty = frozenset()
        if empty in pass_sets:
            weights[pass_sets.index(empty)] += uncovered
        else:
            pass_sets.append(empty)
            weights.append(uncovered)

    keep = [k for k, wt in enumerate(weights) if float(wt.max()) > 1e-6]
    return [pass_sets[k] for k in keep], [weights[k] for k in keep]


def broadcast_to(weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """[h,w] -> shape broadcastable with x ([B,C,h,w] or [B,C,T,h,w])."""
    view = [1] * (x.dim() - 2) + list(weight.shape)
    return weight.view(*view).to(device=x.device, dtype=x.dtype)
