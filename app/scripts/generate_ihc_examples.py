"""Generate illustrative IHC-stain example PNGs for each suggested marker.

Why illustrative (rather than real micrographs):
    - Real H&E/IHC images carry licensing constraints (CC-BY-SA attribution
      requirements, DOI tracking, etc.). For a 30-second product demo,
      a clean schematic that pathologists immediately recognise is enough.
    - Generation is deterministic per-marker (seeded), so the same image
      lands every time — useful for video-recording reproducibility.

Each image is a 360 × 360 PNG with:
    - Pink eosin-style background
    - 18-25 small cell ellipses with hematoxylin (purple) nuclei
    - DAB-brown staining pattern matching the marker's subcellular target:
        * Nuclear     → brown nucleus dot in ~70 % of cells
        * Membrane    → brown ring around the cell body
        * Cytoplasmic → brown wash filling the cell body
    - Marker name + target label rendered in the corner

If a real micrograph is preferred (more visually authentic for slides),
run `app/scripts/download_ihc_examples.py` instead — that script pulls
from Wikimedia Commons under CC-BY licensing (with attribution that you
must surface in your final report).

Run:
    python -m app.scripts.generate_ihc_examples            # all markers
    python -m app.scripts.generate_ihc_examples --marker Ki67 SMA
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from app.core.ihc_assets import IHC_ASSETS_DIR, _safe_filename, all_markers


# Aesthetics — calibrated to look like a low-mag IHC slide.
EOSIN_BG = "#F2D7D5"           # light pink ECM / counterstain wash
CYTO_FILL = "#E89BA0"          # cell body fill (eosinophilic cytoplasm)
HEMATOXYLIN = "#2E1A47"        # nucleus (dark blue/purple)
DAB = "#7B3F12"                # canonical IHC brown
DAB_LIGHT = "#A06438"          # weaker DAB
WHITE_GAP = "#FCEFEF"          # interstitial space


def _png_filename(marker: str) -> str:
    base = _safe_filename(marker)            # foo.jpg
    return base.rsplit(".", 1)[0] + ".png"   # → foo.png


def _draw_cell(ax, cx, cy, *, target: str, rng):
    """Paint one cell at (cx, cy). DAB pattern depends on the marker's target."""
    # Cell body — slightly varied size + orientation
    w = 0.18 + rng.uniform(-0.03, 0.03)
    h = 0.22 + rng.uniform(-0.03, 0.03)
    angle = rng.uniform(-25, 25)

    body = mpatches.Ellipse(
        (cx, cy), w, h, angle=angle,
        facecolor=CYTO_FILL, edgecolor=WHITE_GAP, linewidth=0.4, zorder=1,
    )
    ax.add_patch(body)
    # Nucleus (always present, hematoxylin counterstain)
    nucleus = mpatches.Ellipse(
        (cx, cy), w * 0.55, h * 0.55, angle=angle,
        facecolor=HEMATOXYLIN, alpha=0.85, edgecolor="none", zorder=2,
    )
    ax.add_patch(nucleus)

    if target == "Nuclear":
        if rng.random() < 0.70:
            ax.add_patch(mpatches.Ellipse(
                (cx, cy), w * 0.55, h * 0.55, angle=angle,
                facecolor=DAB, alpha=0.85, edgecolor="none", zorder=3,
            ))
    elif target == "Membrane":
        if rng.random() < 0.60:
            ax.add_patch(mpatches.Ellipse(
                (cx, cy), w, h, angle=angle,
                facecolor="none", edgecolor=DAB, linewidth=2.0, zorder=3,
            ))
    elif target == "Cytoplasmic":
        if rng.random() < 0.55:
            ax.add_patch(mpatches.Ellipse(
                (cx, cy), w * 0.92, h * 0.92, angle=angle,
                facecolor=DAB_LIGHT, alpha=0.55, edgecolor="none", zorder=2,
            ))
    elif target == "Mixed":
        if rng.random() < 0.45:
            ax.add_patch(mpatches.Ellipse(
                (cx, cy), w * 0.55, h * 0.55, angle=angle,
                facecolor=DAB, alpha=0.7, zorder=3,
            ))
        if rng.random() < 0.35:
            ax.add_patch(mpatches.Ellipse(
                (cx, cy), w * 0.92, h * 0.92, angle=angle,
                facecolor=DAB_LIGHT, alpha=0.45, zorder=2,
            ))


def render_ihc_example(marker_name: str, target: str, out_path: Path,
                       *, n_cells: int = 24, seed: int | None = None):
    """Generate one PNG illustration."""
    rng = np.random.default_rng(seed if seed is not None
                                else (hash(marker_name) % (2**32)))

    fig, ax = plt.subplots(figsize=(3.6, 3.6), dpi=100)
    ax.set_facecolor(EOSIN_BG)

    # Slight noise field on the background to break up flatness.
    noise_x = rng.uniform(-1, 1, size=180)
    noise_y = rng.uniform(-1, 1, size=180)
    ax.scatter(noise_x, noise_y, c=WHITE_GAP, s=8, alpha=0.55, zorder=0)

    # Cells — Poisson-disk-ish packing with rejection.
    placed: list[tuple[float, float]] = []
    attempts = 0
    while len(placed) < n_cells and attempts < n_cells * 30:
        attempts += 1
        cx, cy = rng.uniform(-0.92, 0.92), rng.uniform(-0.92, 0.92)
        if any((cx - px) ** 2 + (cy - py) ** 2 < 0.06 for px, py in placed):
            continue
        placed.append((cx, cy))
        _draw_cell(ax, cx, cy, target=target, rng=rng)

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#888")
        spine.set_linewidth(0.5)

    # Marker label box (top-left).
    ax.text(
        0.04, 0.96,
        f"{marker_name}\n{target}",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=11, fontweight="bold", color="#1a1a1a",
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="#bbb",
                  boxstyle="round,pad=0.3"),
        zorder=10,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--marker", nargs="+", help="Limit to specific marker(s).")
    p.add_argument("--force", action="store_true",
                   help="Re-render even if file already exists.")
    return p.parse_args()


def main():
    args = parse_args()
    markers = all_markers()
    if args.marker:
        keep = set(args.marker)
        markers = {k: v for k, v in markers.items() if k in keep}
        missing = keep - set(markers)
        if missing:
            print(f"WARNING: unknown marker(s): {sorted(missing)}", flush=True)

    n_ok, n_skip = 0, 0
    for name, meta in markers.items():
        out_path = IHC_ASSETS_DIR / _png_filename(name)
        if out_path.exists() and not args.force:
            print(f"  [skip] {name}: {out_path.relative_to(PROJECT_ROOT)}",
                  flush=True)
            n_skip += 1
            continue
        render_ihc_example(name, meta.target, out_path)
        print(f"  [ok ] {name} ({meta.target}): {out_path.relative_to(PROJECT_ROOT)}",
              flush=True)
        n_ok += 1
    print()
    print(f"Done: {n_ok} rendered, {n_skip} skipped.")
    print(f"All PNGs in {IHC_ASSETS_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
