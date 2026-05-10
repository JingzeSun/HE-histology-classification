"""Pick a demo cell deterministically and dump its 5-d spatial vector.

Output:
    app/assets/demo/demo_cell.json   # {cell_id, image_relpath, lineage, subtype,
                                      #   spatial_vec (5,), shape_vec (7,)}
    app/assets/demo/cell_<id>_100.png  # copy of the patch (so the app can ship
                                      #   demo without depending on Data/)

Strategy: pick a confidently-classifiable Invasive_Tumor cell (largest training
class — model is most likely to give a clean, visually obvious ScoreCAM) that
has at least N=5 neighbours within 80 px (so the spatial vector is genuinely
informative, not a corner-of-slide outlier).

Run from project root:
    python -m app.scripts.pick_demo_cell
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.lib.spatial_features import (
    SHAPE_FEATURE_DIM,
    SPATIAL_FEATURE_DIM,
    build_shape_feature_lookup,
    build_spatial_feature_lookup,
)


CELL_ID_RE = re.compile(r"cell_(\d+)_")
DEMO_CLASS = "Invasive_Tumor"           # most common, cleanest CAM
MIN_NEIGHBOURS = 5                       # require non-corner-of-slide cells


def _extract_cell_id(filename: str) -> int | None:
    m = CELL_ID_RE.search(filename)
    return int(m.group(1)) if m else None


def main() -> None:
    data_root = PROJECT_ROOT / "Data"
    cbr = data_root / "metadata_code" / "cbr.csv"
    class_dir = data_root / DEMO_CLASS
    if not class_dir.is_dir():
        raise FileNotFoundError(f"Demo class folder missing: {class_dir}")
    if not cbr.exists():
        raise FileNotFoundError(f"cbr.csv missing: {cbr}")

    print(f"Building 5-d spatial lookup from {cbr.name} ...", flush=True)
    spatial_lookup = build_spatial_feature_lookup(cbr)
    print(f"  spatial entries: {len(spatial_lookup):,}", flush=True)

    print(f"Building 7-d shape lookup ...", flush=True)
    shape_lookup = build_shape_feature_lookup(cbr)
    print(f"  shape entries: {len(shape_lookup):,}", flush=True)

    # Walk Invasive_Tumor cells in sorted order; pick the first one with a
    # cbr.csv match and reasonable neighbourhood density.
    pngs = sorted(class_dir.glob("cell_*_100.png"))
    chosen_path: Path | None = None
    chosen_cid: int | None = None
    chosen_spatial: np.ndarray | None = None
    chosen_shape: np.ndarray | None = None
    for png in pngs:
        cid = _extract_cell_id(png.name)
        if cid is None or cid not in spatial_lookup:
            continue
        sp = np.asarray(spatial_lookup[cid], dtype=np.float32)
        if sp.shape != (SPATIAL_FEATURE_DIM,):
            continue
        # local_density is dim 0; require at least MIN_NEIGHBOURS within radius.
        if float(sp[0]) < MIN_NEIGHBOURS:
            continue
        chosen_path = png
        chosen_cid = cid
        chosen_spatial = sp
        chosen_shape = np.asarray(
            shape_lookup.get(cid, np.zeros(SHAPE_FEATURE_DIM, dtype=np.float32)),
            dtype=np.float32,
        )
        break

    if chosen_cid is None:
        raise RuntimeError(
            f"No {DEMO_CLASS} cell with ≥{MIN_NEIGHBOURS} neighbours found. "
            f"Lower MIN_NEIGHBOURS or change DEMO_CLASS."
        )

    out_dir = PROJECT_ROOT / "app" / "assets" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / chosen_path.name
    shutil.copy2(chosen_path, out_png)

    meta = {
        "cell_id": int(chosen_cid),
        "image_relpath": str(out_png.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "source_relpath": str(chosen_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "lineage_class": "Tumour",
        "subtype_class": DEMO_CLASS,
        "spatial_vec": [float(v) for v in chosen_spatial],
        "spatial_dims": [
            "local_density",
            "knn_mean_dist",
            "knn_std_dist",
            "neighbourhood_eccentricity",
            "knn_max_dist",
        ],
        "shape_vec": [float(v) for v in chosen_shape],
        "shape_dims": [
            "area",
            "perimeter",
            "circularity",
            "eccentricity",
            "major_axis_length",
            "minor_axis_length",
            "aspect_ratio",
        ],
    }
    out_meta = out_dir / "demo_cell.json"
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print()
    print("Demo cell selected:")
    print(f"  cell_id        : {meta['cell_id']}")
    print(f"  class          : {meta['subtype_class']}")
    print(f"  patch          : {meta['image_relpath']}")
    print(f"  spatial vector : {[round(v, 3) for v in meta['spatial_vec']]}")
    print(f"  shape vector   : {[round(v, 3) for v in meta['shape_vec']]}")
    print()
    print(f"Saved metadata → {out_meta.relative_to(PROJECT_ROOT)}")
    print(f"Copied PNG     → {out_png.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
