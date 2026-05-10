"""Pathologist-facing decision support derived from a PredictionResult.

Three layers of guidance that make the demo concrete and actionable:

    1. **Triage tier** — green / yellow / red badge based on confidence and
       top-2 margin. Tells the pathologist whether they can trust the call,
       glance-verify it, or must inspect manually.

    2. **IHC stain recommendation** — when the top-2 prediction pair lies on
       a known H&E confusion boundary, suggest the IHC marker that
       biologically separates the two. Maps the "5 confusion clusters"
       finding to actionable workflow.

    3. (See `spatial_context.py` for the third — neighbour class distribution.)

All knowledge here is structural (depends only on class names + probability
shape), so the same helpers serve all 4 deployed model variants.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .types import SUBTYPES_FLAT, lineage_of_subtype


# ------------------------------------------------------------
# Triage tier
# ------------------------------------------------------------

@dataclass(frozen=True)
class TriageVerdict:
    tier: str          # "green" / "yellow" / "red"
    label: str         # one-line headline for the badge
    rationale: str     # explanation shown under the badge
    icon: str          # emoji shorthand


def triage(
    confidence: float,
    subtype_probs: np.ndarray,
    *,
    high: float = 0.80,
    low: float = 0.50,
) -> TriageVerdict:
    """Classify a prediction into a triage tier.

    Logic:
        confidence >= 0.80                                   → GREEN (trust)
        0.50 ≤ confidence < 0.80                              → YELLOW (verify)
        confidence < 0.50                                     → RED (manual)
        ALSO red if top-2 margin < 0.10 regardless of confidence:
            (genuine ambiguity even when nominal confidence is OK).
    """
    sorted_probs = np.sort(subtype_probs)[::-1]
    margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) >= 2 else 1.0

    if confidence >= high and margin >= 0.15:
        return TriageVerdict(
            tier="green",
            icon="🟢",
            label="High confidence — trust prediction",
            rationale=(
                f"Top-1 probability {confidence:.0%} with a {margin:.0%} margin "
                f"over the runner-up. Cell can be passed without manual review."
            ),
        )
    if confidence < low or margin < 0.10:
        return TriageVerdict(
            tier="red",
            icon="🔴",
            label="Low confidence — manual review required",
            rationale=(
                f"Top-1 probability {confidence:.0%}, margin {margin:.0%}. "
                f"This cell falls in the ~31 % of H&E-only-irreducible cases. "
                f"See IHC suggestion below."
            ),
        )
    return TriageVerdict(
        tier="yellow",
        icon="🟡",
        label="Medium confidence — quick verification",
        rationale=(
            f"Top-1 probability {confidence:.0%} with a {margin:.0%} margin. "
            f"A glance-check is suggested but no full re-annotation."
        ),
    )


# ------------------------------------------------------------
# IHC recommendation
# ------------------------------------------------------------

# (frozenset of two subtype names, ...) → list of IHC markers that
# biologically distinguish that pair. Symmetric — frozenset means order
# doesn't matter. Sources: standard breast pathology references
# (CD68/CD163 for macrophage subsets, SMA/p63 for myoepithelium, etc.)
_IHC_PAIRS = {
    frozenset({"Macrophages_1", "Macrophages_2"}): {
        "markers": ["CD68", "CD163"],
        "rationale": (
            "Both are macrophages but differ in polarisation. CD68 is a "
            "pan-macrophage marker; CD163 is M2-skewed and elevates with Mac_2."
        ),
    },
    frozenset({"B_Cells", "T_Cells"}): {
        "markers": ["CD20", "CD3"],
        "rationale": (
            "Lymphocyte lineage discrimination. CD20 stains B-cells; CD3 stains "
            "T-cells. Classic pairing in TIL panels."
        ),
    },
    frozenset({"Endothelial", "Stromal"}): {
        "markers": ["CD31", "CD34"],
        "rationale": (
            "Endothelial cells line vessels. CD31 (PECAM-1) and CD34 mark "
            "endothelium; non-endothelial stromal fibroblasts are negative."
        ),
    },
    frozenset({"DCIS_1", "DCIS_2"}): {
        "markers": ["ER", "Ki67"],
        "rationale": (
            "DCIS subtype variation tracks with hormone receptor status and "
            "proliferative index. ER + Ki67 panel covers the standard "
            "luminal-A vs luminal-B / HER2 distinction."
        ),
    },
    frozenset({"Myoepi_ACTA2+", "Myoepi_KRT15+"}): {
        "markers": ["SMA", "p63"],
        "rationale": (
            "Myoepithelial subtypes both stain myoepithelial markers — SMA "
            "(α-smooth-muscle actin, ACTA2 product) and p63. The pair confirms "
            "myoepithelial identity; the ACTA2+ vs KRT15+ split is morphological."
        ),
    },
    frozenset({"Myoepi_ACTA2+", "Stromal"}): {
        "markers": ["SMA", "p63"],
        "rationale": (
            "Critical for DCIS vs invasion calls: a continuous SMA/p63-positive "
            "myoepithelial layer rules out invasion."
        ),
    },
    frozenset({"Myoepi_KRT15+", "Stromal"}): {
        "markers": ["SMA", "p63"],
        "rationale": "See above — myoepithelial vs non-myoepithelial stroma.",
    },
    frozenset({"Myoepi_ACTA2+", "Invasive_Tumor"}): {
        "markers": ["SMA", "p63", "CK5/6"],
        "rationale": (
            "Distinguishing residual myoepithelium from invasive carcinoma cells. "
            "SMA / p63 mark myoepithelium; CK5/6 marks basal-like myoepi."
        ),
    },
    frozenset({"Myoepi_KRT15+", "Invasive_Tumor"}): {
        "markers": ["SMA", "p63", "CK5/6"],
        "rationale": "Same as above; KRT15 is a basal-myoepithelial cytokeratin.",
    },
    frozenset({"Perivascular-Like", "Stromal"}): {
        "markers": ["SMA", "NG2", "PDGFRβ"],
        "rationale": (
            "Pericytes / perivascular cells share SMA with myoepithelium but "
            "are NG2+/PDGFRβ+ and located adjacent to vessels rather than ducts."
        ),
    },
    frozenset({"Invasive_Tumor", "DCIS_1"}): {
        "markers": ["SMA", "p63"],
        "rationale": (
            "Distinguishing invasion from DCIS hinges on the integrity of the "
            "myoepithelial layer — SMA + p63 is the canonical panel."
        ),
    },
    frozenset({"Invasive_Tumor", "DCIS_2"}): {
        "markers": ["SMA", "p63"],
        "rationale": "Same as above.",
    },
    frozenset({"Prolif_Invasive_Tumor", "Invasive_Tumor"}): {
        "markers": ["Ki67"],
        "rationale": (
            "Proliferation status. Ki67 fraction ≥14 % typically marks the "
            "Prolif subset."
        ),
    },
}


@dataclass(frozen=True)
class IHCRecommendation:
    pair: Tuple[str, str]
    markers: List[str]
    rationale: str


def recommend_ihc(subtype_probs: np.ndarray) -> Optional[IHCRecommendation]:
    """Return an IHC suggestion when the top-2 lies on a known confusion pair.

    Returns None when:
        - top-1 confidence ≥ 0.85 AND margin ≥ 0.20 (high-confidence — no IHC needed)
        - the (top-1, top-2) pair is not in our curated table (no
          H&E-irreducible biological dichotomy known)
    """
    sorted_idx = np.argsort(-subtype_probs)
    p1, p2 = float(subtype_probs[sorted_idx[0]]), float(subtype_probs[sorted_idx[1]])
    if p1 >= 0.85 and (p1 - p2) >= 0.20:
        return None

    n1 = SUBTYPES_FLAT[int(sorted_idx[0])]
    n2 = SUBTYPES_FLAT[int(sorted_idx[1])]
    pair_key = frozenset({n1, n2})
    info = _IHC_PAIRS.get(pair_key)
    if info is None:
        return None
    return IHCRecommendation(
        pair=(n1, n2),
        markers=list(info["markers"]),
        rationale=str(info["rationale"]),
    )
