"""Visual sanity check for mask_builder.

Picks N cells from each of several lineages, renders the mask + neighbor
mask + RGB overlay side-by-side, and writes the figure into
`results/cellgraph_sanity/`.

Run from project root:
    python -m pipeline.cellgraph.data.check_masks
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.neighbors import NearestNeighbors

from pipeline.cellgraph.data.mask_builder import (
    DEFAULT_EXT,
    build_cell_and_neighbor_masks,
    load_cell_polygons,
)

CELL_ID_RE = re.compile(r"cell_(\d+)_")


def extract_cell_id(p: Path) -> int | None:
    m = CELL_ID_RE.search(p.name)
    return int(m.group(1)) if m else None


def gather_examples(data_root: Path, classes: list[str], n_per_class: int) -> list[tuple[str, Path]]:
    out = []
    for cls in classes:
        folder = data_root / cls
        if not folder.is_dir():
            print(f"  WARNING: missing folder {folder}")
            continue
        files = sorted(folder.glob("*.png"))[:n_per_class]
        out.extend([(cls, f) for f in files])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("Data"))
    parser.add_argument("--cbr", type=Path, default=Path("Data/metadata_code/cbr.csv"))
    parser.add_argument("--save-dir", type=Path, default=Path("results/cellgraph_sanity"))
    parser.add_argument("--n-per-class", type=int, default=3)
    parser.add_argument("--neighbor-radius", type=float, default=80.0,
                        help="px radius around target centroid to search for neighbor cells.")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=[
            "Invasive_Tumor",
            "DCIS_1",
            "Macrophages_2",
            "B_Cells",
            "Endothelial",
            "Myoepi_KRT15+",
            "Stromal",
            "Perivascular-Like",
        ],
    )
    args = parser.parse_args()

    args.save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading polygons from {args.cbr} ...", flush=True)
    polygons = load_cell_polygons(args.cbr)
    print(f"  loaded polygons for {len(polygons)} cells", flush=True)

    # Build a centroid lookup for neighbor query.
    cell_ids_arr = np.fromiter(polygons.keys(), dtype=np.int64)
    centroids = np.stack([polygons[c].mean(axis=0) for c in cell_ids_arr], axis=0)  # (N, 2) [y, x]
    nn = NearestNeighbors(radius=args.neighbor_radius).fit(centroids)
    id_to_pos = {cid: i for i, cid in enumerate(cell_ids_arr)}

    examples = gather_examples(args.data_root, args.classes, args.n_per_class)
    print(f"Rendering {len(examples)} examples ...", flush=True)

    rows = len(examples)
    fig, axes = plt.subplots(rows, 4, figsize=(13, 3.0 * rows))
    if rows == 1:
        axes = axes[None, :]

    for r, (cls, path) in enumerate(examples):
        cid = extract_cell_id(path)
        if cid is None or cid not in polygons:
            print(f"  skip {path}: no polygon for cell_id={cid}")
            continue
        target_poly = polygons[cid]
        png = np.asarray(Image.open(path).convert("RGB"))
        H, W = png.shape[:2]

        # Find neighbors within radius around target centroid.
        target_centroid = target_poly.mean(axis=0).reshape(1, 2)
        neighbor_idx = nn.radius_neighbors(target_centroid, return_distance=False)[0]
        neighbor_polys = [polygons[int(cell_ids_arr[i])] for i in neighbor_idx if int(cell_ids_arr[i]) != cid]

        target_mask, neigh_mask = build_cell_and_neighbor_masks(
            target_poly, (H, W), neighbor_polys, ext=DEFAULT_EXT,
        )

        overlay = png.copy()
        red = np.array([255, 0, 0], dtype=np.uint8)
        blue = np.array([0, 100, 255], dtype=np.uint8)
        overlay = np.where(neigh_mask[..., None] > 0,
                           (0.6 * overlay + 0.4 * blue).astype(np.uint8),
                           overlay)
        overlay = np.where(target_mask[..., None] > 0,
                           (0.5 * overlay + 0.5 * red).astype(np.uint8),
                           overlay)

        axes[r, 0].imshow(png); axes[r, 0].set_title(f"{cls}\ncell_{cid} {png.shape[:2]}", fontsize=9)
        axes[r, 1].imshow(target_mask, cmap="gray"); axes[r, 1].set_title("target mask", fontsize=9)
        axes[r, 2].imshow(neigh_mask, cmap="gray"); axes[r, 2].set_title(f"neighbor mask (n={len(neighbor_polys)})", fontsize=9)
        axes[r, 3].imshow(overlay); axes[r, 3].set_title("overlay (red=target, blue=neighbors)", fontsize=9)
        for a in axes[r]:
            a.axis("off")

    plt.tight_layout()
    out_path = args.save_dir / "mask_alignment_check.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path}", flush=True)
    print("If the red mask covers the central cell and blue masks cover the surrounding cells, alignment is correct.", flush=True)


if __name__ == "__main__":
    main()
