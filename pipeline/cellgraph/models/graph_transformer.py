"""Cell-graph transformer (GraphGPS-style).

Each layer = global self-attention over all cells in the tile + local
edge-aware message passing + FFN. We avoid PyG dependency; instead we
use scatter-style ops on flat (N, D) tensors plus a `batch` index that
tells us which tile each node belongs to (PyG-compatible convention).

Self-attention is restricted within tile (block-diagonal mask via the
`batch` vector) so cells in different tiles in the same batch don't
attend to each other.

Local message passing uses a simple GAT-like attention conditioned on
edge features. Each layer: concat(src, dst, edge) -> MLP -> attention
score -> softmax over incoming edges per dst -> weighted sum.

This is GraphGPS-light (no Performer, no PE) — sufficient for small
graphs (≤96 nodes) and easy to debug.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# Tile-restricted self-attention
# ------------------------------------------------------------

def _build_block_mask(batch_idx: torch.Tensor) -> torch.Tensor:
    """Return (N, N) boolean mask, True where two nodes are in the same tile.

    For batch sizes typical here (≤512 cells), N×N fits easily in memory.
    """
    return batch_idx.unsqueeze(0) == batch_idx.unsqueeze(1)


class TileSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.h = num_heads
        self.dh = dim // num_heads
        if self.dh * num_heads != dim:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.out = nn.Linear(dim, dim, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, batch_idx: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        qkv = self.qkv(x).reshape(N, 3, self.h, self.dh).permute(1, 2, 0, 3)  # (3, h, N, dh)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / (self.dh ** 0.5)                   # (h, N, N)
        # Mask: -inf where in different tiles.
        same_tile = _build_block_mask(batch_idx)                              # (N, N)
        attn = attn.masked_fill(~same_tile.unsqueeze(0), float("-inf"))
        attn = attn.softmax(dim=-1)
        attn = self.drop(attn)
        out = attn @ v                                                         # (h, N, dh)
        out = out.permute(1, 0, 2).reshape(N, self.dim)                        # (N, D)
        return self.out(out)


# ------------------------------------------------------------
# Edge-aware message passing
# ------------------------------------------------------------

class EdgeMessagePassing(nn.Module):
    """GAT-like message passing with edge features.

    For each edge (src -> dst):
        m = MLP([h_src, h_dst, edge_attr])               # message
        e = MLP([h_dst, m]) -> scalar logit (per head)  # attention score
    Aggregate at dst:
        h_dst' = sum_src softmax_per_dst(e) * m
    """

    def __init__(self, dim: int, edge_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.h = num_heads
        self.dh = dim // num_heads
        if self.dh * num_heads != dim:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * dim + edge_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.attn_score = nn.Linear(2 * dim, num_heads)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,                        # (N, D)
        edge_index: torch.Tensor,               # (2, E)
        edge_attr: torch.Tensor,                # (E, edge_dim)
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return torch.zeros_like(x)

        N = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        h_src = x[src]                          # (E, D)
        h_dst = x[dst]                          # (E, D)
        m = self.msg_mlp(torch.cat([h_src, h_dst, edge_attr], dim=-1))   # (E, D)

        # Per-head attention logits.
        score = self.attn_score(torch.cat([h_dst, m], dim=-1))            # (E, h)
        # Softmax over incoming edges per dst, per head.
        score = score - score.amax(dim=0, keepdim=True)                   # numerical safety
        score_exp = torch.exp(score)
        # Aggregate denominator per (dst, head).
        denom = torch.zeros((N, self.h), device=x.device, dtype=score_exp.dtype)
        denom.index_add_(0, dst, score_exp)
        # Avoid div by 0.
        denom = denom.clamp_min(1e-9)
        weights = score_exp / denom[dst]                                  # (E, h)
        weights = self.drop(weights)
        # Reshape m to per-head: (E, h, dh), weight, sum into (N, h, dh).
        m_h = m.reshape(-1, self.h, self.dh)                              # (E, h, dh)
        weighted = m_h * weights.unsqueeze(-1)                            # (E, h, dh)
        out = torch.zeros((N, self.h, self.dh), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, weighted)
        out = out.reshape(N, self.dim)
        return self.out_proj(out)


# ------------------------------------------------------------
# Layer = self-attn + message passing + FFN, all with residuals
# ------------------------------------------------------------

class GraphTransformerLayer(nn.Module):
    def __init__(self, dim: int, edge_dim: int, num_heads: int = 8, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.self_attn = TileSelfAttention(dim, num_heads=num_heads, dropout=dropout)
        self.message = EdgeMessagePassing(dim, edge_dim=edge_dim,
                                          num_heads=max(2, num_heads // 2), dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, batch_idx):
        x = x + self.drop(self.self_attn(self.norm1(x), batch_idx))
        x = x + self.drop(self.message(self.norm2(x), edge_index, edge_attr))
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x


class CellGraphTransformer(nn.Module):
    def __init__(
        self,
        dim: int = 768,
        edge_dim: int = 8,
        depth: int = 4,
        num_heads: int = 8,
        ff_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                GraphTransformerLayer(dim, edge_dim, num_heads=num_heads, ff_mult=ff_mult, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x, edge_index, edge_attr, batch_idx):
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr, batch_idx)
        return self.norm_out(x)
