"""Gene-baseline model.

A small MLP head that maps a (log1p, z-scored) gene-count vector to the
flat 13-class label space. The same class is used for both the headline
12-marker subset experiment and the full 300-gene panel sanity-bound
experiment — only `n_genes` differs.

`MultimodalFusion` is intentionally NOT included here: that experiment
requires loading a frozen ViT backbone and producing image features at
training time; it lives in `pipeline.gene_baseline.fusion` if/when we
get around to it. For the H&E information-ceiling claim the gene-only
MLP is sufficient.
"""
from __future__ import annotations

from typing import Sequence

import torch.nn as nn


class GeneMLP(nn.Module):
    """Small MLP: gene_vec → 13-class softmax.

    For the 12-marker subset, the default `hidden_dims=(64, 32)` keeps the
    parameter count tiny (~3k); for the 300-gene panel, set
    `hidden_dims=(256, 128)` to give the model room to over-fit (which is
    expected since labels were derived from these counts).
    """

    def __init__(self, n_genes: int, num_classes: int = 13,
                 hidden_dims: Sequence[int] = (64, 32),
                 dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = n_genes
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def create_gene_model(n_genes: int, num_classes: int = 13,
                      variant: str = "marker") -> GeneMLP:
    """Factory that picks reasonable defaults per variant.

    `variant`:
      "marker"  — small MLP for the 12-marker headline experiment
      "full"    — wider MLP for the 300-gene upper-bound experiment
    """
    if variant == "marker":
        return GeneMLP(n_genes=n_genes, num_classes=num_classes,
                       hidden_dims=(64, 32), dropout=0.2)
    if variant == "full":
        return GeneMLP(n_genes=n_genes, num_classes=num_classes,
                       hidden_dims=(256, 128), dropout=0.3)
    raise ValueError(f"Unknown variant: {variant}")
