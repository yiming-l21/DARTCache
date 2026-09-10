from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def edit_mask_parser(mask, height, width, vae_scale_factor=16, cascade_num=3):
    """Convert a binary edit mask into latent-token indices plus cascade borders."""
    if cascade_num == 0:
        return None

    scaled_width = width // vae_scale_factor
    scaled_height = height // vae_scale_factor
    mask_array = np.array(mask) if not isinstance(mask, np.ndarray) else mask
    if len(mask_array.shape) > 2:
        mask_array = mask_array.mean(axis=2)

    mask_pil = Image.fromarray(mask_array.astype(np.uint8))
    scaled_mask = np.array(mask_pil.resize((scaled_width, scaled_height), Image.NEAREST))

    edit_idx = [[] for _ in range(cascade_num)]
    region = {
        (x, y)
        for y in range(scaled_height)
        for x in range(scaled_width)
        if scaled_mask[y, x] > 0
    }
    edit_idx[0] = torch.tensor([x + y * scaled_width for x, y in region])

    for level in range(1, cascade_num):
        border = _neighbor_border(region, scaled_width, scaled_height)
        region = region.union(border)
        edit_idx[level] = torch.tensor([x + y * scaled_width for x, y in border])

    return [indices for indices in edit_idx if len(indices) > 0]


def convert_to_cache_index(edit_idx, edit_base=2, bonus_ratio=0.8, vae_scale_factor=16, height=None, width=None, **_):
    """Build per-token edit-region weights used by runtime fresh-token selection."""
    if width is None or height is None:
        raise ValueError("height and width are required to convert edit indices to cache weights")

    scaled_width = width // vae_scale_factor
    scaled_height = height // vae_scale_factor
    score = torch.ones(scaled_width * scaled_height)
    if edit_idx is None:
        return score

    for level, indices in enumerate(edit_idx):
        score[indices] *= 1 + edit_base * bonus_ratio ** (1 + level)
    return score


def _neighbor_border(region, width, height):
    border = set()
    for x in range(width):
        for y in range(height):
            if (x, y) in region:
                continue
            if any((x + dx, y + dy) in region for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy):
                border.add((x, y))
    return border
