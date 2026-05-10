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
# Confusion clusters (from the report's H&E-irreducible analysis)
# ------------------------------------------------------------

@dataclass(frozen=True)
class ConfusionCluster:
    cluster_id: int
    name: str                       # short label, e.g. "Lymphocyte triad"
    members: Tuple[str, ...]        # subtype names belonging to the cluster
    top_pairs: Tuple[Tuple[str, str, float], ...]  # (a, b, mutual_rate)
    biology: str                    # one-line "why H&E can't tell them apart"
    markers: Tuple[str, ...]        # IHC panel for the cluster
    rationale: str                  # marker-level rationale displayed to user


# Five clusters captured from the report (see "Cluster decomposition" figure).
# These are the H&E-irreducible groups — IHC is the recommended next step.
CONFUSION_CLUSTERS: Tuple[ConfusionCluster, ...] = (
    ConfusionCluster(
        cluster_id=1,
        name="Tumour proliferation",
        members=("Invasive_Tumor", "Prolif_Invasive_Tumor"),
        top_pairs=(("Invasive_Tumor", "Prolif_Invasive_Tumor", 0.193),),
        biology=(
            "Same cell, mitotic vs interphase. Discriminating the two is a "
            "proliferation-fraction question, not a morphology one."
        ),
        markers=("Ki67",),
        rationale=(
            "Ki67 nuclear positivity ≥14 % flags the Prolif subset; below "
            "that threshold it is the standard Invasive_Tumor."
        ),
    ),
    ConfusionCluster(
        cluster_id=2,
        name="Lymphocyte triad",
        members=("T_Cells", "B_Cells", "Macrophages_1"),
        top_pairs=(
            ("T_Cells", "B_Cells", 0.147),
            ("T_Cells", "Macrophages_1", 0.107),
        ),
        biology=(
            "All small immune nuclei look near-identical in H&E. Lineage "
            "assignment is marker-defined, not morphological."
        ),
        markers=("CD3", "CD20", "CD68"),
        rationale=(
            "CD3 marks T-cells, CD20 marks B-cells, CD68 marks macrophages — "
            "the canonical TIL panel."
        ),
    ),
    ConfusionCluster(
        cluster_id=3,
        name="Stromal-vascular",
        members=("Endothelial", "Stromal", "T_Cells"),
        top_pairs=(
            ("Endothelial", "Stromal", 0.131),
            ("T_Cells", "Stromal", 0.104),
        ),
        biology=(
            "Elongated nuclei in 2-D section blur the boundary between "
            "vessel-lining endothelium and surrounding fibroblasts."
        ),
        markers=("CD31", "CD34"),
        rationale=(
            "CD31 (PECAM-1) is the most sensitive vascular endothelial "
            "marker; CD34 confirms. Stromal fibroblasts stay negative."
        ),
    ),
    ConfusionCluster(
        cluster_id=4,
        name="DCIS-Myoepi duct",
        members=("DCIS_1", "DCIS_2", "Myoepi_ACTA2+", "Myoepi_KRT15+"),
        top_pairs=(
            ("DCIS_2", "Myoepi_ACTA2+", 0.129),
            ("DCIS_1", "Myoepi_KRT15+", 0.085),
        ),
        biology=(
            "Four layers of one anatomical structure (the duct). Multi-label "
            "annotation may fit better than single-class assignment."
        ),
        markers=("SMA", "p63", "ER", "Ki67"),
        rationale=(
            "SMA + p63 confirm myoepithelial identity (continuous rim → DCIS, "
            "absent → invasive). ER + Ki67 stratify the DCIS_1 vs DCIS_2 split."
        ),
    ),
    ConfusionCluster(
        cluster_id=5,
        name="Mac2 black hole",
        members=("Macrophages_2",),
        top_pairs=(),                # single-direction outflow — no mutual partner
        biology=(
            "M2 polarisation is marker-defined (CD163 / CD206), not "
            "morphological — Mac_2 leaks into many other classes in H&E."
        ),
        markers=("CD163", "CD68"),
        rationale=(
            "CD163 is the M2-skewed scavenger receptor that defines Mac_2; "
            "CD68 confirms macrophage lineage upstream."
        ),
    ),
)


_CLUSTERS_BY_ID = {c.cluster_id: c for c in CONFUSION_CLUSTERS}


def find_cluster(top1: str, top2: str) -> Optional[ConfusionCluster]:
    """Return the cluster the (top1, top2) pair belongs to, if any.

    Mac_2 always routes to cluster 5 ("black hole"): even when it is paired
    with another subtype, the bias is single-direction (Mac_2 leaks out, not
    in), so the IHC answer is the M2 panel regardless of partner.

    For clusters 1-4, both top-1 and top-2 must be in the same cluster's
    members. Returns None if no cluster matches — caller should fall back
    to the curated pair table.
    """
    if "Macrophages_2" in (top1, top2):
        return _CLUSTERS_BY_ID[5]
    for c in CONFUSION_CLUSTERS:
        if c.cluster_id == 5:
            continue
        if top1 in c.members and top2 in c.members:
            return c
    return None


# ------------------------------------------------------------
# IHC recommendation
# ------------------------------------------------------------

# (frozenset of two subtype names, ...) → list of IHC markers that
# biologically distinguish that pair. Symmetric — frozenset means order
# doesn't matter. Used as a fallback when the (top-1, top-2) pair does
# not fit any of the 5 confusion clusters above.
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
    cluster: Optional[ConfusionCluster] = None     # populated when cluster-matched


def recommend_ihc(subtype_probs: np.ndarray) -> Optional[IHCRecommendation]:
    """Return an IHC suggestion when the top-2 lies on a known confusion zone.

    Resolution order:
        1. Try one of the 5 confusion clusters from the report — the cluster's
           panel + biology text wins if both top-1 and top-2 are members
           (Mac_2 is a special case — always routes to cluster 5).
        2. Fall back to the curated (top-1, top-2) pair table.

    Returns None when:
        - top-1 confidence ≥ 0.85 AND margin ≥ 0.20 (high-confidence — no IHC needed)
        - neither path matches.
    """
    sorted_idx = np.argsort(-subtype_probs)
    p1, p2 = float(subtype_probs[sorted_idx[0]]), float(subtype_probs[sorted_idx[1]])
    if p1 >= 0.85 and (p1 - p2) >= 0.20:
        return None

    n1 = SUBTYPES_FLAT[int(sorted_idx[0])]
    n2 = SUBTYPES_FLAT[int(sorted_idx[1])]

    cluster = find_cluster(n1, n2)
    if cluster is not None:
        return IHCRecommendation(
            pair=(n1, n2),
            markers=list(cluster.markers),
            rationale=cluster.rationale,
            cluster=cluster,
        )

    pair_key = frozenset({n1, n2})
    info = _IHC_PAIRS.get(pair_key)
    if info is None:
        return None
    return IHCRecommendation(
        pair=(n1, n2),
        markers=list(info["markers"]),
        rationale=str(info["rationale"]),
    )
