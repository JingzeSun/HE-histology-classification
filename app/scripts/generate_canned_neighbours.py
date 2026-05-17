"""Pre-bake a NeighbourSummary JSON beside a canned NPZ.

The Demo page needs the right-side neighbour panel data for cell_100002
on every load, but `neighbour_summary()` cold-builds two heavy caches
(Data/ folder walk + cbr.csv parse + sklearn NearestNeighbors fit, ~6 s
combined). Since the demo's cell_id never changes, the answer can be
computed once and shipped as a small JSON next to the NPZ — the Demo
page then reads it instantly and skips the prewarm spinner entirely.

Usage (one-time, after a checkpoint NPZ exists):

    python -m app.scripts.generate_canned_neighbours \\
        --image Data/Invasive_Tumor/cell_100002_100.png

Writes to ``app/assets/demo_canned/<image_stem>.neighbours.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.canned_results import CANNED_DIR
from app.core.spatial_context import neighbour_summary, serialise_summary
from pipeline.lib.data_utils import extract_cell_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-bake a NeighbourSummary "
                                            "JSON for the demo page.")
    p.add_argument("--image", required=True, type=Path,
                   help="Path to the input PNG; cell_id is parsed from filename.")
    p.add_argument("--radius-px", type=float, default=80.0,
                   help="Neighbourhood radius in pixels. Must match the "
                        "default used by neighbour_summary().")
    p.add_argument("--out", type=Path, default=None,
                   help="Override output path. Default: "
                        "app/assets/demo_canned/<image_stem>.neighbours.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.exists():
        raise SystemExit(f"Image not found: {args.image}")

    cell_id = extract_cell_id(args.image)
    if cell_id is None:
        raise SystemExit(
            f"Cannot extract cell_id from {args.image.name} — filenames "
            "must look like cell_<id>_<size>.png."
        )

    summary = neighbour_summary(int(cell_id), radius_px=args.radius_px)
    if summary is None:
        raise SystemExit(
            f"cell_id {cell_id} has no centroid in cbr.csv; cannot bake "
            "neighbour summary."
        )

    payload = serialise_summary(summary)
    out_path = args.out or (CANNED_DIR / f"{args.image.stem}.neighbours.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved neighbour summary → {out_path}")
    print(f"  cell_id              = {summary.target_cell_id}")
    print(f"  n_neighbours         = {summary.n_neighbours}")
    print(f"  radius_px            = {summary.radius_px:.1f}")
    print(f"  lineage_counts       = {summary.lineage_counts}")
    print(f"  top subtype_counts   = "
          f"{list(summary.subtype_counts.items())[:5]}")


if __name__ == "__main__":
    main()
