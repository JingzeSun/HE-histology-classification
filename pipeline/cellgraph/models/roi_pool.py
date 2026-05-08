"""Mask-weighted ROI pooling on patch tokens.

The encoder emits patch tokens on a (gh, gw) grid (typically 16×16 for
Virchow2 224×224 input). The dataset provides a (M, 224, 224) binary mask
stack — channel 0 = target cell, channel 1 = neighbor cells.

Pooling recipe:
    1. Down-sample each channel of the mask 224 → token grid via average
       pool. This gives a (M, gh, gw) float weight map per sample.
    2. For the target channel, normalise to sum-to-1 (so mean-pooling). If
       the mask is empty (cell entirely outside the patch — should not
       happen but be defensive), fall back to uniform pooling over all
       patch tokens.
    3. Multiply weights with patch tokens and sum to get one D-dim
       embedding per channel.

Returned per-cell feature = concat([cls_token, target_pool, neighbor_pool])
of dimension 3*D. The CLS keeps global tile context, target_pool focuses
attention on the cell-of-interest, neighbor_pool summarises microenvironment.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _downsample_mask_to_tokens(mask_uint8: torch.Tensor, grid: int) -> torch.Tensor:
    """Down-sample (B, M, H, W) uint8 masks to (B, M, grid, grid) float weights.

    Uses average pooling, which gives the *fraction of the cell-area* that
    overlaps each token's receptive field. This is the natural ROI weight
    for token-level pooling.
    """
    if mask_uint8.dtype != torch.float32:
        mask_uint8 = mask_uint8.float()
    return F.adaptive_avg_pool2d(mask_uint8, output_size=(grid, grid))


class MaskedTokenPool(nn.Module):
    """Pool patch tokens using ROI weight maps.

    Inputs to forward:
        patch_tokens: (B, gh, gw, D)
        masks:        (B, M, H, W) uint8 — M typically 2 (target, neighbor)
    Returns:
        pooled: (B, M, D) — one pooled vector per mask channel.
        weights: (B, M, gh, gw) — the (sum-normalised) weights actually used.
    """

    def __init__(self, fallback_uniform: bool = True):
        super().__init__()
        self.fallback_uniform = fallback_uniform

    def forward(self, patch_tokens: torch.Tensor, masks: torch.Tensor):
        B, gh, gw, D = patch_tokens.shape
        weights = _downsample_mask_to_tokens(masks, grid=gh)         # (B, M, gh, gw)
        # Normalise to sum-to-1 per (b, m).
        flat = weights.reshape(B, weights.shape[1], -1)              # (B, M, gh*gw)
        denom = flat.sum(dim=-1, keepdim=True)
        empty = denom <= 1e-6
        if self.fallback_uniform and empty.any():
            # Fill empty rows with uniform weights.
            uniform = torch.full_like(flat, 1.0 / float(gh * gw))
            flat = torch.where(empty.expand_as(flat), uniform, flat / denom.clamp_min(1e-6))
        else:
            flat = flat / denom.clamp_min(1e-6)
        # (B, M, gh*gw) @ (B, gh*gw, D)  -> (B, M, D)
        tokens_flat = patch_tokens.reshape(B, gh * gw, D)
        pooled = torch.bmm(flat, tokens_flat)                        # (B, M, D)
        weights_norm = flat.reshape(B, -1, gh, gw)
        return pooled, weights_norm


class CellEmbeddingHead(nn.Module):
    """Combine CLS + target + neighbor pooled tokens + morphology features.

    Output: (B, out_dim) per-cell embedding suitable for downstream
    graph layers / classification.

    Layout: concat([cls, target_pool, neighbor_pool, morph_proj]) → LN → Linear → GELU.
    """

    def __init__(
        self,
        backbone_dim: int,
        morphology_dim: int,
        out_dim: int = 768,
        morph_hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.morph_mlp = nn.Sequential(
            nn.LayerNorm(morphology_dim),
            nn.Linear(morphology_dim, morph_hidden),
            nn.GELU(),
            nn.Linear(morph_hidden, morph_hidden),
        )
        in_dim = backbone_dim * 3 + morph_hidden
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )
        self.out_dim = out_dim

    def forward(
        self,
        cls_token: torch.Tensor,                  # (B, D)
        pooled_masks: torch.Tensor,               # (B, 2, D)  — [target, neighbor]
        morphology: torch.Tensor,                 # (B, morphology_dim)
    ) -> torch.Tensor:
        target_pool = pooled_masks[:, 0]
        neighbor_pool = pooled_masks[:, 1] if pooled_masks.size(1) > 1 else torch.zeros_like(target_pool)
        morph = self.morph_mlp(morphology)
        x = torch.cat([cls_token, target_pool, neighbor_pool, morph], dim=-1)
        return self.proj(x)
