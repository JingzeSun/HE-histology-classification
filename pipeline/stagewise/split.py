"""
Stagewise Pipeline — Step 1: Data Preparation
=============================================

Adapted from Jianhao's `w5_SampleAnalysis/split.py`. The output CSV / weight
files have the SAME column layout and filenames so train.py and e2e_test.py
(also adapted from Jianhao) can consume them unmodified.

Two adaptations vs the original:

  1. **Spatial split, not stratified random**. We reuse
     `pipeline.lib.data_utils._split_indices_spatial`, which groups cells
     into tiles by their cbr.csv coordinates and splits at tile granularity.
     This keeps the split protocol identical to flat / e2e baselines so
     stagewise numbers can be compared directly.
  2. **Use `pipeline.lib.config` for class definitions**. The 13-class
     hierarchy (CD4+ + CD8+ → T_Cells, no rare DCs / mast cells) is already
     defined there via `LINEAGES`, `SUBTYPE_MAP`, `FOLDER_TO_CANONICAL`,
     `EXCLUDED_FOLDERS`. We don't redefine the hierarchy locally.

Outputs (default `pipeline/stagewise/splits/`):
    train.csv val.csv test.csv
    label_map_flat.csv  label_map_l1.csv  label_map_l2_<lineage>.csv
    weights_flat.csv    weights_l1.csv    weights_l2_<lineage>.csv
    class_distribution_by_lineage.png

Usage:
    python -m pipeline.stagewise.split
    python -m pipeline.stagewise.split --output-dir pipeline/stagewise/splits \
        --train-fraction 0.7 --val-fraction 0.15 --seed 42
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import List

# Make `pipeline` importable as a top-level package whether the script is run
# directly or via `python -m`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.lib.data_utils import _split_indices_spatial, _split_indices_random  # noqa: E402


VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
LINEAGE_COLOURS = {"Tumour": "#e74c3c", "Immune": "#3498db", "Stromal": "#2ecc71"}


# =====================================================================
# Helpers
# =====================================================================

def _scan_dataset(data_root: Path) -> pd.DataFrame:
    """Walk Data/<class_name>/<image>.png and return a DataFrame.

    Honours config.EXCLUDED_FOLDERS (rare DC / Mast / Unlabeled) and
    config.FOLDER_TO_CANONICAL (CD4+/CD8+ → T_Cells merge).

    Hybrid classes (Stromal_and_T_Cell_Hybrid, T_Cell_and_Tumor_Hybrid) are
    also excluded — they map to lineage="Hybrid" which isn't in cfg.LINEAGES,
    matching flat / e2e baselines (include_hybrid=False by default).
    """
    records = []
    for class_path in sorted(data_root.iterdir()):
        if not class_path.is_dir():
            continue
        folder = class_path.name
        if folder in cfg.EXCLUDED_FOLDERS:
            continue
        if folder in cfg.HYBRID_SUBTYPES:
            continue
        # canonical subtype name after merge
        canonical = cfg.FOLDER_TO_CANONICAL.get(folder, folder)
        lineage = cfg.SUBTYPE_TO_LINEAGE.get(canonical)
        if lineage is None or lineage not in cfg.LINEAGES:
            # not a clean subtype, or maps to Hybrid lineage — skip
            continue
        for img in sorted(class_path.iterdir()):
            if img.suffix.lower() not in VALID_SUFFIXES:
                continue
            records.append({
                "filepath": str(img),
                "filename": img.name,
                "folder": folder,            # original folder (e.g. "CD4+_T_Cells")
                "class_name": canonical,     # canonical 13-class name (e.g. "T_Cells")
                "lineage": lineage,
            })
    return pd.DataFrame(records)


def _compute_sqrt_inverse_weights(class_counts: dict, label_names: List[str]) -> List[float]:
    """1 / sqrt(count) per class, normalised so the mean weight is 1.

    This is the "sqrt_inverse" scheme Jianhao uses; it's gentler than raw
    inverse-frequency and matches what we already use in flat / e2e.
    """
    weights = np.array([1.0 / np.sqrt(max(class_counts.get(name, 1), 1))
                        for name in label_names], dtype=np.float32)
    weights *= len(label_names) / weights.sum()
    return weights.tolist()


def _build_label_maps():
    """Return: flat_map, l1_map, l2_maps (all dict: class_name -> int).

    Order: alphabetical within each level, matching Jianhao's convention so
    his label encodings load directly.
    """
    # Flat: all 13 subtypes alphabetically
    flat_classes = sorted(cfg.SUBTYPE_TO_LINEAGE.keys())
    flat_map = {name: i for i, name in enumerate(flat_classes)}

    # L1: 3 lineages alphabetically
    l1_classes = sorted(cfg.LINEAGES)
    l1_map = {name: i for i, name in enumerate(l1_classes)}

    # L2: per-lineage subtypes alphabetically
    l2_maps = {
        lineage: {name: i for i, name in enumerate(sorted(cfg.SUBTYPE_MAP[lineage]))}
        for lineage in cfg.LINEAGES
    }
    return flat_map, l1_map, l2_maps


def _attach_labels(df: pd.DataFrame, flat_map, l1_map, l2_maps) -> pd.DataFrame:
    df = df.copy()
    df["flat_label"] = df["class_name"].map(flat_map)
    df["l1_label"] = df["lineage"].map(l1_map)
    df["l2_label"] = df.apply(
        lambda row: l2_maps[row["lineage"]][row["class_name"]], axis=1
    )
    return df


def _plot_class_distribution(df: pd.DataFrame, output_path: Path):
    counts = df["class_name"].value_counts().sort_values()
    colours = [LINEAGE_COLOURS[cfg.SUBTYPE_TO_LINEAGE[c]] for c in counts.index]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(counts.index, counts.values, color=colours)
    for i, (name, count) in enumerate(counts.items()):
        ax.text(count + max(counts.values) * 0.005, i, f"{count:,}",
                va="center", fontsize=9)

    ax.legend(handles=[Patch(facecolor=c, label=l) for l, c in LINEAGE_COLOURS.items()],
              loc="lower right", fontsize=11)
    ax.set_xlabel("Number of Images", fontsize=12)
    ax.set_title("Class Distribution — 13 Clean Classes (Grouped by Lineage)",
                 fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# CLI
# =====================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stagewise Step 1: build train/val/test splits + label maps + weights.")
    p.add_argument("--data-root", type=str, default=None,
                   help="Path to Data/ folder. Default: pipeline.lib.config.DATA_ROOT")
    p.add_argument("--output-dir", type=str, default="pipeline/stagewise/splits",
                   help="Where to write splits/weights/label maps.")
    p.add_argument("--split-mode", choices=["spatial", "random"], default="spatial",
                   help="'spatial' = group cells by tile (matches flat/e2e baselines). "
                        "'random' = stratified random shuffle (Jianhao's original).")
    p.add_argument("--metadata-dir", type=str, default=None,
                   help="Folder containing cbr.csv. Default: <data_root>/metadata_code.")
    p.add_argument("--spatial-tile-size", type=int, default=1024)
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42,
                   help="Same default as flat/e2e baselines for byte-identical splits.")
    return p.parse_args()


def main():
    args = parse_args()

    data_root = Path(args.data_root) if args.data_root else cfg.DATA_ROOT
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Step 1: Scanning image files")
    print("=" * 60)
    df_clean = _scan_dataset(data_root)
    print(f"Total clean-class images: {len(df_clean)}")

    counts = df_clean["class_name"].value_counts().sort_values(ascending=False)
    print("\nClass distribution:")
    print(counts.to_string())
    print(f"\nLineage distribution:")
    print(df_clean["lineage"].value_counts().to_string())
    print(f"\nImbalance ratio: {counts.max() / counts.min():.1f}×")

    # Plot
    _plot_class_distribution(df_clean, output_dir / "class_distribution_by_lineage.png")
    print(f"\nSaved {output_dir / 'class_distribution_by_lineage.png'}")

    # =====================================================================
    # Spatial / random split
    # =====================================================================
    print("\n" + "=" * 60)
    print(f"Step 2: {args.split_mode} split "
          f"({args.train_fraction:.0%} / {args.val_fraction:.0%} / "
          f"{1-args.train_fraction-args.val_fraction:.0%})")
    print("=" * 60)

    # _split_indices_spatial expects samples = list of (path, lineage_idx, sub_local_idx).
    # The lineage_idx MUST match cfg.LINEAGE_TO_INDEX (the encoding build_loaders
    # uses); using a different mapping here makes sklearn's stratified
    # train_test_split draw a different partition from the same seed, breaking
    # the byte-identical-split invariant with the flat / e2e baselines.
    lin_to_idx = cfg.LINEAGE_TO_INDEX
    sub_local_idx = {}
    for lin in cfg.LINEAGES:
        for j, sub in enumerate(sorted(cfg.SUBTYPE_MAP[lin])):
            sub_local_idx[sub] = j
    # Match build_loaders: shuffle df_clean (and therefore samples) before the
    # spatial split so any tile-majority-lineage tie is broken in the same
    # order. random.sample(range(N), N) consumes the same RNG state as
    # random.sample(samples, N), so this is byte-equivalent to the flat / e2e
    # shuffle even though we operate on df_clean here.
    random.seed(args.seed)
    shuffle_order = random.sample(range(len(df_clean)), len(df_clean))
    df_clean = df_clean.iloc[shuffle_order].reset_index(drop=True)
    samples = [
        (Path(row["filepath"]), lin_to_idx[row["lineage"]], sub_local_idx[row["class_name"]])
        for _, row in df_clean.iterrows()
    ]

    if args.split_mode == "spatial":
        meta_dir = (Path(args.metadata_dir) if args.metadata_dir
                    else (data_root / "metadata_code"))
        train_idx, val_idx, test_idx, _ = _split_indices_spatial(
            samples, train_fraction=args.train_fraction, val_fraction=args.val_fraction,
            seed=args.seed, metadata_dir=meta_dir, tile_size=args.spatial_tile_size,
        )
    else:
        train_idx, val_idx, test_idx = _split_indices_random(
            samples, train_fraction=args.train_fraction,
            val_fraction=args.val_fraction, seed=args.seed,
        )

    df_train = df_clean.iloc[train_idx].reset_index(drop=True)
    df_val = df_clean.iloc[val_idx].reset_index(drop=True)
    df_test = df_clean.iloc[test_idx].reset_index(drop=True)

    print(f"Train: {len(df_train):>6d}")
    print(f"Val:   {len(df_val):>6d}")
    print(f"Test:  {len(df_test):>6d}")

    # =====================================================================
    # Label encodings
    # =====================================================================
    flat_map, l1_map, l2_maps = _build_label_maps()

    df_train = _attach_labels(df_train, flat_map, l1_map, l2_maps)
    df_val = _attach_labels(df_val, flat_map, l1_map, l2_maps)
    df_test = _attach_labels(df_test, flat_map, l1_map, l2_maps)

    df_train.to_csv(output_dir / "train.csv", index=False)
    df_val.to_csv(output_dir / "val.csv", index=False)
    df_test.to_csv(output_dir / "test.csv", index=False)
    print(f"\nSaved train/val/test CSVs to {output_dir}/")

    # Label map CSVs (Jianhao's exact filenames)
    pd.DataFrame(list(flat_map.items()), columns=["class_name", "label"]).to_csv(
        output_dir / "label_map_flat.csv", index=False)
    pd.DataFrame(list(l1_map.items()), columns=["lineage", "label"]).to_csv(
        output_dir / "label_map_l1.csv", index=False)
    for lineage, mp in l2_maps.items():
        pd.DataFrame(list(mp.items()), columns=["class_name", "label"]).to_csv(
            output_dir / f"label_map_l2_{lineage}.csv", index=False)

    # =====================================================================
    # Class weights (sqrt_inverse, computed on TRAIN only)
    # =====================================================================
    print("\n" + "=" * 60)
    print("Step 3: sqrt_inverse class weights (on train split)")
    print("=" * 60)

    flat_counts = Counter(df_train["class_name"])
    flat_classes = list(flat_map.keys())
    flat_w = _compute_sqrt_inverse_weights(flat_counts, flat_classes)
    pd.DataFrame({
        "label": [flat_map[n] for n in flat_classes],
        "class_name": flat_classes,
        "count": [flat_counts.get(n, 0) for n in flat_classes],
        "weight": flat_w,
    }).to_csv(output_dir / "weights_flat.csv", index=False)
    print(f"\nFlat (13 classes):")
    print(pd.read_csv(output_dir / "weights_flat.csv").to_string(index=False))

    l1_counts = Counter(df_train["lineage"])
    l1_classes = list(l1_map.keys())
    l1_w = _compute_sqrt_inverse_weights(l1_counts, l1_classes)
    pd.DataFrame({
        "label": [l1_map[n] for n in l1_classes],
        "lineage": l1_classes,
        "count": [l1_counts.get(n, 0) for n in l1_classes],
        "weight": l1_w,
    }).to_csv(output_dir / "weights_l1.csv", index=False)
    print(f"\nL1 (lineage):")
    print(pd.read_csv(output_dir / "weights_l1.csv").to_string(index=False))

    for lineage in cfg.LINEAGES:
        sub_counts = Counter(df_train[df_train["lineage"] == lineage]["class_name"])
        sub_classes = list(l2_maps[lineage].keys())
        sub_w = _compute_sqrt_inverse_weights(sub_counts, sub_classes)
        pd.DataFrame({
            "label": [l2_maps[lineage][n] for n in sub_classes],
            "class_name": sub_classes,
            "count": [sub_counts.get(n, 0) for n in sub_classes],
            "weight": sub_w,
        }).to_csv(output_dir / f"weights_l2_{lineage}.csv", index=False)
        print(f"\nL2 ({lineage}):")
        print(pd.read_csv(output_dir / f"weights_l2_{lineage}.csv").to_string(index=False))

    # =====================================================================
    # Summary
    # =====================================================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"""
Models the next steps will train (4 total — no flat baseline):
  1. L1 lineage classifier      ({len(l1_classes)} classes: {', '.join(l1_classes)})
  2. L2 — Tumour subtype head   ({len(cfg.SUBTYPE_MAP['Tumour'])} classes)
  3. L2 — Immune subtype head   ({len(cfg.SUBTYPE_MAP['Immune'])} classes)
  4. L2 — Stromal subtype head  ({len(cfg.SUBTYPE_MAP['Stromal'])} classes)

Data splits ({args.split_mode}, seed={args.seed}):
  Train: {len(df_train):>6d}   Val: {len(df_val):>6d}   Test: {len(df_test):>6d}

Excluded folders (config.EXCLUDED_FOLDERS):
  {', '.join(cfg.EXCLUDED_FOLDERS)}

All files written to: {output_dir}/
Next step: python -m pipeline.stagewise.train
""")


if __name__ == "__main__":
    main()
