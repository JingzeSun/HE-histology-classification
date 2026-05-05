"""Spatial mapping of classification errors.

Reads predictions_dump.npz produced by cross_model_agreement.py, joins
each cell's (path → cell_id) to its (x, y) tissue coordinate from
cbr.csv, then renders confusion-cluster-specific spatial heatmaps:

  - all_cells.png                : every cell, coloured by GT class
  - error_density.png            : 2-D KDE of all-models-wrong cells
                                   (= the irreducible-error spatial pattern)
  - cluster_<n>_<name>.png       : one density map per confusion cluster,
                                   showing where cells in that cluster's
                                   classes (GT or pred) are spatially located
  - irreducible_error_overlay.png: red dots for "all-same-wrong" cells
                                   over a grey scatter of all cells

Each plot is per-tissue-section (cbr.csv typically has one section).

We also compute a simple **spatial autocorrelation** statistic for the
irreducible-error mask: compare nearest-neighbour error rates against a
random permutation null. If neighbours of an erroring cell are also
more likely to err than chance → errors are **spatially clustered**,
which is the finding we want.

Usage:
    python scripts/spatial_confusion_map.py \
        --predictions-dump results/findings/cross_model_agreement_test/predictions_dump.npz \
        --cbr-path Data/metadata_code/cbr.csv \
        --output-dir results/findings/spatial_maps_test
"""
import argparse
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402


ALL_SUBTYPES = [s for lin in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lin]]
SUBTYPE_TO_IDX = {s: i for i, s in enumerate(ALL_SUBTYPES)}

# Confusion clusters identified in CONFUSION_CLUSTERS_FINDINGS.md
CLUSTERS = {
    "1_tumour_proliferation": ["Invasive_Tumor", "Prolif_Invasive_Tumor"],
    "2_lymphocyte_triad":     ["T_Cells", "B_Cells", "Macrophages_1", "Macrophages_2"],
    "3_stromal_vascular":     ["Endothelial", "Stromal", "T_Cells"],
    "4_dcis_myoepi":          ["DCIS_1", "DCIS_2", "Myoepi_ACTA2+", "Myoepi_KRT15+"],
    "5_mac2_blackhole":       ["Macrophages_2"],
}

CELL_ID_RE = re.compile(r"cell_(\d+)_")


def _extract_cell_id(path: str):
    m = CELL_ID_RE.search(Path(path).name)
    return int(m.group(1)) if m else None


def _load_cell_centers(cbr_path: Path) -> dict:
    """Parse cbr.csv and return cell_id -> (x, y).

    Accepts two cbr.csv schema variants observed in this repo:
      * (cell_id | x_centroid | y_centroid) — Xenium-native naming
      * (index   | axis-0     | axis-1)     — napari/dataset-export naming
        (this is what `pipeline.lib.data_utils.load_cell_centers` uses)
    """
    import csv
    id_aliases = ("cell_id", "index")
    x_aliases = ("x_centroid", "x", "centroid_x", "axis-0")
    y_aliases = ("y_centroid", "y", "centroid_y", "axis-1")

    centers = {}
    with cbr_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        col_id = next((c for c in reader.fieldnames
                       if c.lower() in id_aliases or "cell_id" in c.lower()), None)
        col_x = next((c for c in reader.fieldnames if c.lower() in x_aliases), None)
        col_y = next((c for c in reader.fieldnames if c.lower() in y_aliases), None)
        if not (col_id and col_x and col_y):
            raise ValueError(
                f"cbr.csv missing required columns; have {reader.fieldnames}. "
                f"Need one of {id_aliases} for cell_id, "
                f"one of {x_aliases} for x, one of {y_aliases} for y."
            )
        for row in reader:
            try:
                cid = int(float(row[col_id]))
                x = float(row[col_x])
                y = float(row[col_y])
                centers[cid] = (x, y)
            except (ValueError, KeyError):
                continue
    return centers


# ---------- spatial autocorrelation (k-NN moran-style) ----------

def _knn_error_autocorrelation(coords: np.ndarray, error_mask: np.ndarray,
                               k: int = 8, n_permutations: int = 100) -> dict:
    """For each cell with error=1, what fraction of its k nearest neighbours also err?
    Compare against a null where error_mask is shuffled.

    Returns: { 'observed_neighbour_error_rate', 'null_mean', 'null_std', 'z_score' }
    """
    from scipy.spatial import cKDTree
    n = len(coords)
    if n < k + 1:
        return {"observed": float("nan"), "null_mean": float("nan"),
                "null_std": float("nan"), "z_score": float("nan")}
    tree = cKDTree(coords)
    _, idx = tree.query(coords, k=k + 1)        # +1 because the cell itself is its first neighbour
    neighbour_idx = idx[:, 1:]                  # drop self

    def neighbour_error_rate(mask):
        # for each cell where mask[i]=True, what fraction of its k neighbours are also True?
        focal = np.where(mask)[0]
        if len(focal) == 0:
            return 0.0
        nb_mask = mask[neighbour_idx[focal]]    # (n_focal, k)
        return float(nb_mask.mean())

    observed = neighbour_error_rate(error_mask)

    rng = np.random.default_rng(42)
    nulls = []
    for _ in range(n_permutations):
        shuffled = rng.permutation(error_mask)
        nulls.append(neighbour_error_rate(shuffled))
    nulls = np.array(nulls)
    null_mean = float(nulls.mean())
    null_std = float(nulls.std()) if nulls.std() > 0 else 1e-9
    z = (observed - null_mean) / null_std
    return {
        "observed_neighbour_error_rate": observed,
        "null_mean": null_mean,
        "null_std": null_std,
        "z_score": z,
    }


# ---------- plotting ----------

def _scatter_by_class(ax, coords, classes, title, alpha=0.5, s=2):
    cmap = plt.get_cmap("tab20")
    used_classes = sorted(set(classes))
    for c in used_classes:
        m = classes == c
        ax.scatter(coords[m, 0], coords[m, 1],
                   s=s, alpha=alpha, label=ALL_SUBTYPES[c], color=cmap(c % 20))
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right", fontsize=6, markerscale=3, framealpha=0.85)


def _density_overlay(ax, coords_all, coords_focal, title, focal_color="red"):
    """Grey background = all cells; red = focal subset. Use for showing where errors concentrate."""
    ax.scatter(coords_all[:, 0], coords_all[:, 1], s=1, alpha=0.15, color="lightgray", label="all cells")
    if len(coords_focal) > 0:
        ax.scatter(coords_focal[:, 0], coords_focal[:, 1], s=4, alpha=0.7,
                   color=focal_color, label=f"focal (n={len(coords_focal)})")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right", fontsize=8)


# ---------- main ----------

def parse_args():
    p = argparse.ArgumentParser(description="Spatial confusion mapping.")
    p.add_argument("--predictions-dump", required=True,
                   help="predictions_dump.npz from cross_model_agreement.py")
    p.add_argument("--cbr-path", default=None,
                   help="Path to cbr.csv (defaults to Data/metadata_code/cbr.csv)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--knn-k", type=int, default=8,
                   help="k for the neighbourhood error rate (default 8).")
    p.add_argument("--n-permutations", type=int, default=200,
                   help="Permutations for the spatial autocorrelation null.")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dump = np.load(args.predictions_dump, allow_pickle=True)
    paths = dump["paths"]
    gt = dump["gt"]
    preds = dump["preds"]                   # (n, n_models)
    model_names = list(dump["model_names"])
    categories = dump["categories"]
    print(f"Loaded {len(paths)} cells from {args.predictions_dump}", file=sys.stderr)
    print(f"Models: {model_names}", file=sys.stderr)

    cbr_path = Path(args.cbr_path) if args.cbr_path else (cfg.DATA_ROOT / "metadata_code" / "cbr.csv")
    print(f"Reading cell coords from {cbr_path}...", file=sys.stderr)
    centers = _load_cell_centers(cbr_path)
    print(f"  loaded {len(centers)} cell coordinates", file=sys.stderr)

    # Map paths → coords
    coords_list, keep_idx = [], []
    for i, p in enumerate(paths):
        cid = _extract_cell_id(str(p))
        if cid is not None and cid in centers:
            coords_list.append(centers[cid])
            keep_idx.append(i)
    keep_idx = np.array(keep_idx, dtype=np.int64)
    coords = np.array(coords_list, dtype=np.float64)
    gt = gt[keep_idx]
    preds = preds[keep_idx]
    categories = categories[keep_idx]
    print(f"  matched {len(coords)} / {len(paths)} cells to coordinates", file=sys.stderr)

    # ------ overall scatter ------
    fig, ax = plt.subplots(figsize=(11, 9))
    _scatter_by_class(ax, coords, gt, "All cells coloured by GT subtype")
    plt.tight_layout()
    fig.savefig(out_dir / "all_cells.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / 'all_cells.png'}", file=sys.stderr)

    # ------ irreducible-error overlay ------
    irreducible_mask = (categories == "all_same_wrong") | (categories == "all_disagree_wrong")
    fig, ax = plt.subplots(figsize=(11, 9))
    _density_overlay(ax, coords, coords[irreducible_mask],
                     f"Irreducible-error cells (no model got right) — n={int(irreducible_mask.sum())}",
                     focal_color="red")
    plt.tight_layout()
    fig.savefig(out_dir / "irreducible_error_overlay.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / 'irreducible_error_overlay.png'}", file=sys.stderr)

    # ------ all_same_wrong only ------
    same_wrong_mask = categories == "all_same_wrong"
    fig, ax = plt.subplots(figsize=(11, 9))
    _density_overlay(ax, coords, coords[same_wrong_mask],
                     f"all_same_wrong cells (every model picks the SAME wrong class) — "
                     f"n={int(same_wrong_mask.sum())}",
                     focal_color="darkred")
    plt.tight_layout()
    fig.savefig(out_dir / "all_same_wrong_overlay.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / 'all_same_wrong_overlay.png'}", file=sys.stderr)

    # ------ per-cluster maps ------
    cluster_stats = {}
    for cluster_name, member_classes in CLUSTERS.items():
        member_idx = [SUBTYPE_TO_IDX[c] for c in member_classes if c in SUBTYPE_TO_IDX]
        if not member_idx:
            continue
        member_set = set(member_idx)
        # Cell is in cluster if its GT or any model's pred is in cluster
        gt_in = np.isin(gt, list(member_set))
        pred_in = np.array([
            any(p in member_set for p in row) for row in preds
        ])
        cluster_mask = gt_in | pred_in
        # Within those, the "confused inside cluster" cells are GT in member but a model picked another member
        confused_mask = np.array([
            (gt[i] in member_set)
            and any((p in member_set) and (p != gt[i]) for p in preds[i])
            for i in range(len(gt))
        ])

        fig, ax = plt.subplots(figsize=(11, 9))
        _density_overlay(
            ax, coords, coords[confused_mask],
            f"Cluster {cluster_name}: cells confused INSIDE the cluster — n={int(confused_mask.sum())}",
            focal_color="crimson",
        )
        plt.tight_layout()
        fname = out_dir / f"cluster_{cluster_name}.png"
        fig.savefig(fname, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {fname.name}", file=sys.stderr)

        # ------ spatial autocorrelation for this cluster's intra-cluster confusion ------
        ac = _knn_error_autocorrelation(coords, confused_mask, k=args.knn_k,
                                        n_permutations=args.n_permutations)
        cluster_stats[cluster_name] = {
            "n_cluster_member_cells": int(cluster_mask.sum()),
            "n_intra_cluster_confused": int(confused_mask.sum()),
            **ac,
        }

    # ------ overall irreducible-error spatial autocorrelation ------
    overall_ac = _knn_error_autocorrelation(coords, irreducible_mask,
                                            k=args.knn_k, n_permutations=args.n_permutations)

    # ------ summary report ------
    lines = []
    lines.append("=" * 78)
    lines.append("Spatial Confusion Mapping — summary")
    lines.append(f"Source: {args.predictions_dump}")
    lines.append(f"Cells matched to coordinates: {len(coords)}")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Spatial autocorrelation of irreducible-error cells "
                 f"(k-NN k={args.knn_k}, {args.n_permutations} permutations):")
    lines.append(f"  Observed neighbour-error rate : {overall_ac['observed_neighbour_error_rate']:.4f}")
    lines.append(f"  Null permutation mean         : {overall_ac['null_mean']:.4f}")
    lines.append(f"  Null permutation std          : {overall_ac['null_std']:.4f}")
    lines.append(f"  z-score (>2 = clustered)      : {overall_ac['z_score']:.2f}")
    if overall_ac["z_score"] >= 2.0:
        lines.append("  → Errors are SPATIALLY CLUSTERED (z >= 2). Errors concentrate in tissue regions, "
                     "not random.")
    elif overall_ac["z_score"] >= 1.0:
        lines.append("  → Errors show MILD spatial clustering (1 <= z < 2). Inconclusive — examine maps "
                     "visually.")
    else:
        lines.append("  → Errors are essentially RANDOMLY distributed (z < 1).")
    lines.append("")
    lines.append("Per-cluster spatial autocorrelation:")
    lines.append(f"  {'cluster':<28s} {'n_confused':>12s}  {'observed':>10s}  "
                 f"{'null_mean':>10s}  {'z_score':>8s}")
    for c, s in cluster_stats.items():
        lines.append(f"  {c:<28s} {s['n_intra_cluster_confused']:>12d}  "
                     f"{s['observed_neighbour_error_rate']:>10.4f}  "
                     f"{s['null_mean']:>10.4f}  {s['z_score']:>8.2f}")
    lines.append("")
    lines.append("Reading guide:")
    lines.append("  - z-score >= 2 means: a cell that errs has neighbours that also err FAR ABOVE chance.")
    lines.append("    This is evidence the errors are not random noise — they concentrate in specific")
    lines.append("    tissue regions (e.g. duct boundaries, perivascular zones, immune infiltrates).")
    lines.append("  - Combine with the cluster_<N>.png images to see WHICH region for each cluster.")

    summary_path = out_dir / "spatial_summary.txt"
    summary_text = "\n".join(lines)
    print("\n" + summary_text)
    summary_path.write_text(summary_text, encoding="utf-8")
    print(f"\nSaved {summary_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
