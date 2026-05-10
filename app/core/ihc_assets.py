"""IHC marker metadata + asset path resolution.

For each clinical IHC marker referenced by `app.core.triage.recommend_ihc`,
this module knows:
    - what subcellular compartment positive staining appears in
      (Nuclear / Membrane / Cytoplasmic / Mixed) — drives the visual
      pattern hint in the UI
    - a short clinical purpose blurb — shown next to the marker name
    - colour-coded badge palette — for compact visual identity in the demo
    - an optional path to an example IHC image bundled in
      `app/assets/ihc_examples/<marker>.jpg`. Run
      `python -m app.scripts.download_ihc_examples` once to populate
      these from open-licensed sources (Wikimedia Commons, NIH, etc.).
      If the file is absent, the page falls back to the colour badge
      and pattern hint — the demo still works without the imagery.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from .config import APP_ROOT


IHC_ASSETS_DIR = APP_ROOT / "assets" / "ihc_examples"


# Subcellular target → unicode glyph used by the page renderer for a small
# pattern hint next to each marker badge.
_PATTERN_GLYPH = {
    "Nuclear":     "●",         # solid centre — nucleus
    "Membrane":    "○",         # ring — surface
    "Cytoplasmic": "◉",         # filled ring — bulk staining
    "Mixed":       "◐",
}


@dataclass(frozen=True)
class IHCMarkerMeta:
    name: str
    target: str                     # "Nuclear" / "Membrane" / "Cytoplasmic" / "Mixed"
    description: str
    colour_hex: str                 # display badge fill
    image_path: Optional[Path]      # None if asset not downloaded yet

    @property
    def pattern_glyph(self) -> str:
        return _PATTERN_GLYPH.get(self.target, "·")


# Clinical metadata. Sources: Pathology Outlines, common breast pathology
# atlases. Colour assignments are arbitrary but kept in the
# 'IHC DAB-brown / counterstain-blue' aesthetic.
_MARKER_META: Dict[str, dict] = {
    "CD68":   dict(target="Cytoplasmic", colour="#8B4513",
                   description="Pan-macrophage marker; stains lysosomal granules. "
                               "Positive in both Mac_1 and Mac_2 subsets — combine with CD163."),
    "CD163":  dict(target="Membrane", colour="#A0522D",
                   description="Scavenger receptor of M2-polarised macrophages "
                               "(anti-inflammatory phenotype). Elevated in Mac_2."),
    "CD206":  dict(target="Membrane", colour="#6D4C41",
                   description="Mannose receptor (MRC1). Confirms M2 polarisation; "
                               "often paired with CD163 to lock in Mac_2 identity."),
    "CD20":   dict(target="Membrane", colour="#1565C0",
                   description="Pan B-cell membrane marker. Negative on T-cells."),
    "CD3":    dict(target="Membrane", colour="#0D47A1",
                   description="T-cell receptor complex marker. Pan-T-cell, "
                               "complementary to CD20."),
    "CD31":   dict(target="Membrane", colour="#C62828",
                   description="PECAM-1, expressed at endothelial junctions. "
                               "Most sensitive endothelial marker."),
    "CD34":   dict(target="Membrane", colour="#D32F2F",
                   description="Endothelial + stem-cell marker. Less specific "
                               "than CD31; used as confirmation."),
    "ER":     dict(target="Nuclear", colour="#6A1B9A",
                   description="Estrogen receptor. Predicts hormone-therapy response. "
                               "Positive ≥1 % nuclei = ER+ disease."),
    "Ki67":   dict(target="Nuclear", colour="#7B1FA2",
                   description="Proliferation marker. Cut-off ≥14 % typically marks "
                               "the high-proliferation (Prolif) subset."),
    "SMA":    dict(target="Cytoplasmic", colour="#AD1457",
                   description="α-Smooth-muscle actin (ACTA2). Marks myoepithelium "
                               "and pericytes; absence rules out residual myoepi."),
    "p63":    dict(target="Nuclear", colour="#4527A0",
                   description="Myoepithelial nuclear marker. Continuous p63+ rim "
                               "around ducts → DCIS; absent → invasive."),
    "CK5/6":  dict(target="Cytoplasmic", colour="#EF6C00",
                   description="Basal cytokeratin. Marks basal-like myoepithelium "
                               "and triple-negative basal-like tumour subset."),
    "NG2":    dict(target="Membrane", colour="#9E6D04",
                   description="Pericyte / perivascular cell membrane marker. "
                               "Distinguishes Periv from non-vascular stroma."),
    "PDGFRβ": dict(target="Membrane", colour="#558B2F",
                   description="Pericyte marker; complementary to NG2."),
}


def _safe_filename(marker: str) -> str:
    return (
        marker.lower()
              .replace("/", "_")
              .replace("β", "beta")
    ) + ".jpg"


def _find_marker_image(name: str) -> Optional[Path]:
    """Return the first existing image for `name`, preferring PNG (generated
    by app.scripts.generate_ihc_examples) over JPG (downloaded from
    Wikimedia by app.scripts.download_ihc_examples)."""
    base = _safe_filename(name).rsplit(".", 1)[0]      # strip default ext
    for ext in (".png", ".jpg", ".jpeg"):
        cand = IHC_ASSETS_DIR / (base + ext)
        if cand.exists():
            return cand
    return None


def get_marker_meta(name: str) -> Optional[IHCMarkerMeta]:
    info = _MARKER_META.get(name)
    if info is None:
        return None
    return IHCMarkerMeta(
        name=name,
        target=info["target"],
        description=info["description"],
        colour_hex=info["colour"],
        image_path=_find_marker_image(name),
    )


def all_markers() -> Dict[str, IHCMarkerMeta]:
    return {name: get_marker_meta(name) for name in _MARKER_META.keys()}
