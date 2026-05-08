"""Loss functions for the cellgraph trainer.

- ClassBalancedFocalLoss: Cui et al. 2019 effective-number reweighting
  combined with focal-loss down-weighting of easy examples. Single
  flat-13-class loss is the main subtype objective.
- LineageAuxLoss: small CE on a 3-class lineage head, mostly to keep the
  embedding hierarchy-aware (does not gate routing — soft routing is gone
  from this architecture, the flat head is now the source of truth).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _effective_number_weights(class_counts: Sequence[int], beta: float = 0.999) -> torch.Tensor:
    counts = np.asarray(list(class_counts), dtype=np.float64)
    counts = np.clip(counts, 1.0, None)
    eff = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / eff
    weights = weights * len(counts) / weights.sum()        # normalise to mean=1
    return torch.from_numpy(weights.astype(np.float32))


class ClassBalancedFocalLoss(nn.Module):
    def __init__(
        self,
        class_counts: Optional[Sequence[int]] = None,
        beta: float = 0.999,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if class_counts is not None:
            w = _effective_number_weights(class_counts, beta=beta)
        else:
            w = None
        self.register_buffer(
            "class_weight",
            w if w is not None else torch.ones(1, dtype=torch.float32),
            persistent=False,
        )
        self._has_weights = w is not None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2:
            raise ValueError(f"Expected (N, C) logits, got shape {tuple(logits.shape)}")
        if self.label_smoothing > 0.0:
            ce = F.cross_entropy(
                logits, target, reduction="none",
                label_smoothing=self.label_smoothing,
            )
        else:
            ce = F.cross_entropy(logits, target, reduction="none")
        if self.gamma > 0.0:
            with torch.no_grad():
                pt = F.softmax(logits, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1).clamp_(1e-6, 1 - 1e-6)
            ce = ce * (1.0 - pt) ** self.gamma
        if self._has_weights:
            w = self.class_weight.to(logits.device)
            ce = ce * w[target]
        return ce.mean()


class LineageAuxLoss(nn.Module):
    """Plain CE on the 3-way lineage head."""

    def __init__(self, weight: float = 0.3):
        super().__init__()
        self.weight = float(weight)
        self.ce = nn.CrossEntropyLoss()

    def forward(self, lineage_logits: torch.Tensor, lineage_target: torch.Tensor) -> torch.Tensor:
        return self.weight * self.ce(lineage_logits, lineage_target)


def flat_target_from_hierarchy(
    lineage_target: torch.Tensor,
    subtype_target_local: torch.Tensor,
    flat_offsets: Sequence[int],
) -> torch.Tensor:
    """Map (lineage_idx, local_subtype_idx) -> global flat-13 index."""
    offsets = torch.as_tensor(flat_offsets, device=lineage_target.device, dtype=torch.long)
    return offsets[lineage_target] + subtype_target_local
