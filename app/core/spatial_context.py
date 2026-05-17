"""Spatial context for a target cell — what's around it?

When the input image is a known dataset cell (filename is `cell_<id>_*.png`),
we can look up:

  - target cell's centroid in registered H&E pixel coords (from cbr.csv)
  - K nearest cells by centroid distance
  - those neighbours' lineage / subtype labels (from Data/<class>/ folder layout)

This gives the demo a "why" answer beyond a single ScoreCAM heatmap:
"this cell sits in a Stromal-dominant neighbourhood with 2 nearby
macrophages — consistent with Mac_2 prediction".

Caches:
  - `cell_class_map()`: Data/ folder scan, run once per app session
  - `centroid_lookup()`: cbr.csv parse, run once
  - kNN search uses sklearn NearestNeighbors built once over centroids

Failure modes (gracefully degrade to None):
  - cell_id not in cbr.csv (rare, only happens for malformed metadata)
  - cell_id not in Data/ class folders (e.g. the cell was Excluded /
    Hybrid; dataset's labels intentionally omit it)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import DATA_ROOT, PROJECT_ROOT
from .types import LINEAGES


# ------------------------------------------------------------
# One-time caches
# ------------------------------------------------------------

def _build_cache_decorator():
    """Use streamlit cache when available; lru_cache otherwise (for scripts)."""
    try:
        import streamlit as st
        try:
            from streamlit.runtime import exists as _exists
            if _exists():
                return st.cache_resource(show_spinner=False)
        except Exception:
            pass
    except ImportError:
        pass
    return lru_cache(maxsize=None)


_cache = _build_cache_decorator()


@_cache
def cell_class_map() -> Dict[int, Tuple[str, str]]:
    """Walk Data/<class>/cell_<id>_*.png to build {cell_id: (lineage, subtype_class)}.

    Only includes cells in the canonical 13-class schema (excludes hybrid /
    Mast_Cells / Unlabeled). Subtype name uses on-disk folder name (e.g.
    'Macrophages_2'); for CD4+/CD8+ we map both to 'T_Cells'.
    """
    import re

    from pipeline.lib import config as plib_config

    pat = re.compile(r"cell_(\d+)_")
    out: Dict[int, Tuple[str, str]] = {}
    if not DATA_ROOT.exists():
        return out

    for class_dir in DATA_ROOT.iterdir():
        if not class_dir.is_dir():
            continue
        folder = class_dir.name
        # Apply project canonicalisation (CD4+_T_Cells / CD8+_T_Cells → T_Cells).
        canonical = plib_config.FOLDER_TO_CANONICAL.get(folder, folder)
        lineage = plib_config.SUBTYPE_TO_LINEAGE.get(canonical)
        if lineage is None:
            continue       # excluded class (Hybrid / Mast / Unlabeled)
        # Avoid Path.glob() — Python 3.12.x has a pathlib bug
        # (`AttributeError: 'tuple_iterator' object has no attribute 'append'`)
        # that surfaces under streamlit's caching wrapper. iterdir + name
        # filtering is functionally equivalent and unaffected.
        for entry in class_dir.iterdir():
            name = entry.name
            if not (name.startswith("cell_") and name.endswith("_100.png")):
                continue
            m = pat.search(name)
            if not m:
                continue
            cid = int(m.group(1))
            out.setdefault(cid, (lineage, canonical))
    return out


@_cache
def _centroid_lookup() -> Tuple[np.ndarray, np.ndarray, "object"]:
    """Return (cell_ids, centroids, kNN_index) for ALL cells in cbr.csv."""
    from sklearn.neighbors import NearestNeighbors

    from pipeline.lib.spatial_features import _load_all_cell_centroids

    cbr_path = PROJECT_ROOT / "Data" / "metadata_code" / "cbr.csv"
    cell_ids, centroids = _load_all_cell_centroids(cbr_path)
    nn = NearestNeighbors(n_neighbors=20).fit(centroids)
    return cell_ids, centroids.astype(np.float32), nn


# ------------------------------------------------------------
# Public API
# ------------------------------------------------------------

@dataclass(frozen=True)
class NeighbourCell:
    cell_id: int
    subtype: str               # "Macrophages_2" / "—" if unknown class
    lineage: str               # "Tumour" / "Immune" / "Stromal" / "Other"
    distance_px: float
    dy_px: float               # neighbour_y - target_y (registered H&E coords)
    dx_px: float               # neighbour_x - target_x


@dataclass(frozen=True)
class NeighbourSummary:
    target_cell_id: int
    target_centroid: Tuple[float, float]    # (y, x) in registered H&E px
    n_neighbours: int                        # within `radius` px
    lineage_counts: Dict[str, int]           # canonical 3-lineage breakdown
    lineage_fractions: Dict[str, float]      # sums to 1.0 (or 0 if 0 neigh)
    subtype_counts: Dict[str, int]           # 13-class detailed breakdown
    nearest_cells: List[NeighbourCell]       # ordered by distance, capped
    radius_px: float


def neighbour_summary(
    target_cell_id: int,
    *,
    k: int = 12,
    radius_px: float = 80.0,
) -> Optional[NeighbourSummary]:
    """Look up `target_cell_id`'s neighbour distribution.

    Returns None if the cell is not in cbr.csv (i.e. we have no centroid
    for it).
    """
    cell_ids, centroids, nn = _centroid_lookup()
    pos_map = {int(c): i for i, c in enumerate(cell_ids)}
    if int(target_cell_id) not in pos_map:
        return None
    idx = pos_map[int(target_cell_id)]
    target_xy = centroids[idx]

    # Query k+1 (include self), then drop self by id match.
    dists, neigh_idx = nn.kneighbors(target_xy.reshape(1, -1), n_neighbors=k + 1)
    dists = dists[0]
    neigh_idx = neigh_idx[0]

    class_map = cell_class_map()
    nearest: List[NeighbourCell] = []
    lineage_c: Counter = Counter()
    subtype_c: Counter = Counter()
    n_within = 0
    target_y, target_x = float(target_xy[0]), float(target_xy[1])
    for d, i in zip(dists, neigh_idx):
        nid = int(cell_ids[i])
        if nid == int(target_cell_id):
            continue
        if d > radius_px:
            continue
        ny, nx = float(centroids[i, 0]), float(centroids[i, 1])
        info = class_map.get(nid)
        if info is None:
            # Cell exists in cbr.csv but not in our 13-class folders
            # (excluded subtype). Count it for density but tag as Other.
            n_within += 1
            nearest.append(NeighbourCell(
                cell_id=nid, subtype="—", lineage="Other",
                distance_px=float(d), dy_px=ny - target_y, dx_px=nx - target_x,
            ))
            continue
        lineage, subtype = info
        lineage_c[lineage] += 1
        subtype_c[subtype] += 1
        nearest.append(NeighbourCell(
            cell_id=nid, subtype=subtype, lineage=lineage,
            distance_px=float(d), dy_px=ny - target_y, dx_px=nx - target_x,
        ))
        n_within += 1

    total_classed = sum(lineage_c.values())
    lineage_fracs = (
        {lin: lineage_c.get(lin, 0) / total_classed for lin in LINEAGES}
        if total_classed > 0 else {lin: 0.0 for lin in LINEAGES}
    )

    return NeighbourSummary(
        target_cell_id=int(target_cell_id),
        target_centroid=(float(target_xy[0]), float(target_xy[1])),
        n_neighbours=int(n_within),
        lineage_counts={lin: int(lineage_c.get(lin, 0)) for lin in LINEAGES},
        lineage_fractions=lineage_fracs,
        subtype_counts={k: int(v) for k, v in subtype_c.most_common()},
        nearest_cells=nearest[:8],   # cap visible list
        radius_px=float(radius_px),
    )


# ------------------------------------------------------------
# (De)serialisation — used by the canned-demo pre-bake flow
# ------------------------------------------------------------

def serialise_summary(summary: NeighbourSummary) -> dict:
    """Convert a NeighbourSummary into a JSON-safe dict.

    Used to pre-bake the neighbour panel for the Demo page so the
    runtime doesn't need to walk Data/ + cbr.csv (~6 s cold).
    """
    return {
        "target_cell_id": summary.target_cell_id,
        "target_centroid": list(summary.target_centroid),
        "n_neighbours": summary.n_neighbours,
        "lineage_counts": dict(summary.lineage_counts),
        "lineage_fractions": dict(summary.lineage_fractions),
        "subtype_counts": dict(summary.subtype_counts),
        "nearest_cells": [
            {
                "cell_id": c.cell_id,
                "subtype": c.subtype,
                "lineage": c.lineage,
                "distance_px": c.distance_px,
                "dy_px": c.dy_px,
                "dx_px": c.dx_px,
            }
            for c in summary.nearest_cells
        ],
        "radius_px": summary.radius_px,
    }


def deserialise_summary(payload: dict) -> NeighbourSummary:
    """Rehydrate a NeighbourSummary from `serialise_summary` output."""
    return NeighbourSummary(
        target_cell_id=int(payload["target_cell_id"]),
        target_centroid=tuple(payload["target_centroid"]),
        n_neighbours=int(payload["n_neighbours"]),
        lineage_counts={k: int(v) for k, v in payload["lineage_counts"].items()},
        lineage_fractions={k: float(v) for k, v in payload["lineage_fractions"].items()},
        subtype_counts={k: int(v) for k, v in payload["subtype_counts"].items()},
        nearest_cells=[
            NeighbourCell(
                cell_id=int(c["cell_id"]),
                subtype=str(c["subtype"]),
                lineage=str(c["lineage"]),
                distance_px=float(c["distance_px"]),
                dy_px=float(c["dy_px"]),
                dx_px=float(c["dx_px"]),
            )
            for c in payload["nearest_cells"]
        ],
        radius_px=float(payload["radius_px"]),
    )
