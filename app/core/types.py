"""Types every predictor must use."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

import numpy as np


PipelineKind = Literal["e2e", "stagewise", "flat"]
BackboneKind = Literal["resnet", "vit", "mobilenet", "phikon", "uni", "virchow2"]


# Class names. Keep in sync with pipeline/lib/config.py — 13-class schema
# (CD4+/CD8+ T cells merged into a single "T_Cells" class).
LINEAGES: Tuple[str, ...] = ("Tumour", "Immune", "Stromal")
SUBTYPES_FLAT: Tuple[str, ...] = (
    # Tumour (4)
    "Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2",
    # Immune (4)
    "T_Cells", "B_Cells", "Macrophages_1", "Macrophages_2",
    # Stromal (5)
    "Endothelial", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Perivascular-Like", "Stromal",
)
SUBTYPE_OFFSETS: Tuple[int, ...] = (0, 4, 8)  # where each lineage starts in the flat 13
SUBTYPE_COUNTS: Tuple[int, ...] = (4, 4, 5)
NUM_SUBTYPES: int = sum(SUBTYPE_COUNTS)        # 13


@dataclass
class PredictionResult:
    """One image in, one of these out. Probs sum to 1."""

    lineage_probs: np.ndarray              # (3,)
    subtype_probs_global: np.ndarray       # (13,)
    lineage_pred: int                      # 0..2
    subtype_pred: int                      # 0..12
    confidence: float                      # prob of the picked subtype
    cam: Optional[np.ndarray] = None       # (H, W) in [0, 1], or None
    backbone: BackboneKind = "vit"
    pipeline: PipelineKind = "e2e"
    extras: dict = field(default_factory=dict)

    def validate(self) -> None:
        assert self.lineage_probs.shape == (3,), f"lineage_probs shape {self.lineage_probs.shape}"
        assert self.subtype_probs_global.shape == (NUM_SUBTYPES,), f"subtype_probs_global shape {self.subtype_probs_global.shape}"
        assert 0 <= self.lineage_pred <= 2
        assert 0 <= self.subtype_pred < NUM_SUBTYPES
        assert 0.0 <= self.confidence <= 1.0 + 1e-6
        assert np.isclose(self.lineage_probs.sum(), 1.0, atol=1e-3)
        assert np.isclose(self.subtype_probs_global.sum(), 1.0, atol=1e-3)
        if self.cam is not None:
            assert self.cam.ndim == 2
            assert self.cam.min() >= -1e-6 and self.cam.max() <= 1.0 + 1e-6


def lineage_of_subtype(subtype_global: int) -> int:
    """Subtype 0..12 -> lineage 0..2."""
    if subtype_global < SUBTYPE_OFFSETS[1]:
        return 0
    if subtype_global < SUBTYPE_OFFSETS[2]:
        return 1
    return 2
