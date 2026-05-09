"""Loss functions for the cellgraph trainer.

Two flat-13 subtype loss recipes:

- WeightedFocalLoss (preferred) — explicit per-class weights (e.g. Mac2=5.5)
  with an optional `alpha` ramp so weights kick in only after the backbone
  has stabilised. This is the recipe Phikon E2E validated on this dataset
  (see results/e2e/E2E_PLAN_13CLS.md). Provide a (C,) `target_class_weight`
  tensor; call `set_alpha(alpha)` per epoch (alpha in [0, 1]) to interpolate
  effective weight = 1.0 + alpha * (target - 1.0).

- ClassBalancedFocalLoss — Cui et al. 2019 effective-number weights derived
  purely from class frequencies. Kept for ablation / backward compat. The
  weights it produces are mild (β=0.999 → max ~2× min on this dataset),
  so it under-weights minorities versus what's needed here.

Plus a small lineage-aux CE.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# Class-balanced (Cui 2019). Kept for ablation reference.
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Explicit weights with deferred-reweight ramp (Phikon recipe)
# ------------------------------------------------------------

class WeightedFocalLoss(nn.Module):
    """Focal CE with per-class explicit weights and a ramp factor.

    Effective weight per class i:
        eff_w[i] = 1.0 + alpha * (target_w[i] - 1.0)

    `alpha=0` => uniform weights (warmup phase). `alpha=1` => full target
    weights. The trainer sets alpha each epoch via `set_alpha(...)`.

    Args:
        target_class_weight : (C,) float tensor. Defaults to ones.
        gamma                : focal loss gamma.
        label_smoothing      : passed to cross_entropy.
    """

    def __init__(
        self,
        target_class_weight: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if target_class_weight is None:
            target_class_weight = torch.ones(1, dtype=torch.float32)
        target_class_weight = target_class_weight.to(torch.float32)
        self.register_buffer("target_w", target_class_weight, persistent=False)
        self.register_buffer("effective_w", target_class_weight.clone(), persistent=False)
        self.alpha: float = 1.0

    def set_alpha(self, alpha: float) -> None:
        alpha = float(np.clip(alpha, 0.0, 1.0))
        self.alpha = alpha
        with torch.no_grad():
            self.effective_w.copy_(1.0 + alpha * (self.target_w - 1.0))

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
        w = self.effective_w.to(logits.device)
        if w.numel() == 1:
            return ce.mean()
        return (ce * w[target]).mean()


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Resolve "Mac2=5.0,B_Cells=2.5" CLI string to a 13-d weight tensor
# ------------------------------------------------------------

def parse_class_weight_string(spec: Optional[str]):
    """Parse 'name=value,...' into {class_name: float}. Empty string / None ⇒ {}."""
    if not spec:
        return {}
    out = {}
    for chunk in spec.split(","):
        if not chunk.strip():
            continue
        try:
            name, val = chunk.split("=", 1)
        except ValueError as e:
            raise ValueError(f"Bad --class-weight entry {chunk!r}: expected 'name=value'") from e
        out[name.strip()] = float(val)
    return out


def build_target_class_weight(
    class_weight_map: dict,
    flat_class_names: Sequence[str],
    default: float = 1.0,
) -> torch.Tensor:
    """Build a (C,) float tensor matching `flat_class_names` order."""
    w = torch.full((len(flat_class_names),), float(default), dtype=torch.float32)
    if not class_weight_map:
        return w
    name_to_idx = {n: i for i, n in enumerate(flat_class_names)}
    for name, weight in class_weight_map.items():
        if name not in name_to_idx:
            raise ValueError(
                f"--class-weight refers to unknown class {name!r}. "
                f"Valid names: {flat_class_names}"
            )
        w[name_to_idx[name]] = float(weight)
    return w
