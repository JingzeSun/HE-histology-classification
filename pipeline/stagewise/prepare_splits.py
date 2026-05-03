"""
Hierarchical Pipeline — Stage 1: Prepare data splits

Generates 70/15/15 train/val/test splits and per-task class weights
for the stagewise hierarchical pipeline. Both random stratified split
and spatial tile-based split (matching pipeline/lib/data_utils.py) are
supported via --split-mode.

Outputs (default --output-dir splits/):
  train.csv val.csv test.csv hybrid_holdout.csv rare_holdout.csv
  label_map_flat.csv label_map_l1.csv label_map_l2_<lineage>.csv
  weights_flat.csv weights_l1.csv weights_l2_<lineage>.csv
  class_distribution_by_lineage.png

Usage:
  python prepare_splits.py --data-dir ../Data --split-mode spatial \
      --metadata-dir ../Data/metadata_code
  python prepare_splits.py --data-dir ../Data --split-mode random
"""

import argparse
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
# Make `pipeline` importable as a top-level package whether the script is run
# directly (`python pipeline/stagewise/prepare_splits.py`) or via `python -m`.
_PROJECT_ROOT = _THIS_DIR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from pipeline.lib import config as baseline_config  # noqa: E402
from pipeline.lib.data_utils import (  # noqa: E402
    extract_cell_id,
    group_id_for_sample,
    load_cell_centers,
)

LINEAGES = baseline_config.LINEAGES
SUBTYPE_MAP = baseline_config.SUBTYPE_MAP
HYBRID_SUBTYPES = baseline_config.HYBRID_SUBTYPES
EXCLUDED_FOLDERS = baseline_config.EXCLUDED_FOLDERS
SUBTYPE_TO_LINEAGE = baseline_config.SUBTYPE_TO_LINEAGE

# SUBTYPE_TO_LINEAGE in pipeline/lib/config.py includes hybrid subtypes (mapped to
# the synthetic "Hybrid" lineage). The 14 clean classes are everything except
# those hybrids.
CLEAN_CLASSES = sorted(s for s in SUBTYPE_TO_LINEAGE if s not in HYBRID_SUBTYPES)

DEFAULT_SEED = 3888
DEFAULT_TILE_SIZE = 1024


# ------------------------------------------------------------
# Argument Parsing
# ------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Stage 1: prepare splits for stagewise hierarchical training.")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Path to Data/ folder containing per-class subfolders. "
                             "Defaults to ../Data relative to this file.")
    parser.add_argument("--output-dir", type=str, default="splits",
                        help="Where to save split CSVs and plots (default: splits/).")
    parser.add_argument("--split-mode", choices=["spatial", "random"], default="spatial",
                        help="Train/val/test split strategy. 'spatial' groups cells by tile "
                             "to prevent leakage; 'random' is plain stratified shuffle.")
    parser.add_argument("--spatial-tile-size", type=int, default=DEFAULT_TILE_SIZE,
                        help="Tile size in coordinate units for spatial grouping.")
    parser.add_argument("--metadata-dir", type=str, default=None,
                        help="Folder containing cbr.csv with cell coordinates. "
                             "Required when --split-mode spatial. Defaults to <data-dir>/metadata_code.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    return parser.parse_args()


# ------------------------------------------------------------
# Dataset Scan
# ------------------------------------------------------------

def _scan_dataset(data_root: Path) -> pd.DataFrame:
    """Scan Data/<class>/<image>.png and return a DataFrame."""
    records = []
    for class_path in sorted(data_root.iterdir()):
        if not class_path.is_dir():
            continue
        class_name = class_path.name
        if class_name in EXCLUDED_FOLDERS:
            continue
        for img in sorted(class_path.iterdir()):
            if img.suffix.lower() != ".png":
                continue
            records.append({
                "filepath": str(img),
                "filename": img.name,
                "class_name": class_name,
            })
    return pd.DataFrame(records)


# ------------------------------------------------------------
# Splitting Strategies
# ------------------------------------------------------------

def _stratified_random_split(df: pd.DataFrame, seed: int):
    """70/15/15 random stratified split on class_name (matches step1_split.py legacy behaviour)."""
    df_train, df_temp = train_test_split(
        df, test_size=0.30, stratify=df["class_name"], random_state=seed
    )
    df_val, df_test = train_test_split(
        df_temp, test_size=0.50, stratify=df_temp["class_name"], random_state=seed
    )
    return df_train, df_val, df_test


def _stratified_spatial_split(df: pd.DataFrame, metadata_dir: Path, tile_size: int, seed: int):
    """70/15/15 split that operates on tile groups to prevent leakage.

    Falls back to per-image groups for any cell whose id cannot be mapped to a coordinate.
    Stratification key is the dominant lineage within each group; falls back to non-stratified
    if class/group counts are too small.
    """
    centers = load_cell_centers(metadata_dir)
    if not centers:
        print(f"WARNING: cbr.csv not found or empty under {metadata_dir} — every image becomes its own group.")

    group_ids = []
    for fp in df["filepath"]:
        image_path = Path(fp)
        gid = group_id_for_sample(image_path, centers, tile_size)
        group_ids.append(gid)
    df = df.copy()
    df["group_id"] = group_ids

    # Lineage label per row, used as the dominant-lineage stratifier.
    df["_lineage_for_split"] = df["class_name"].map(SUBTYPE_TO_LINEAGE)

    grouped = df.groupby("group_id")
    unique_groups = sorted(grouped.groups.keys())
    group_lineages = []
    for gid in unique_groups:
        sub = grouped.get_group(gid)["_lineage_for_split"]
        group_lineages.append(sub.mode().iloc[0])

    def _split_groups(groups, labels, test_size):
        try:
            return train_test_split(groups, test_size=test_size, stratify=labels, random_state=seed)
        except ValueError:
            return train_test_split(groups, test_size=test_size, random_state=seed)

    train_groups, temp_groups = _split_groups(unique_groups, group_lineages, test_size=0.30)
    temp_label_map = {g: l for g, l in zip(unique_groups, group_lineages)}
    temp_labels = [temp_label_map[g] for g in temp_groups]
    val_groups, test_groups = _split_groups(temp_groups, temp_labels, test_size=0.50)

    train_set, val_set, test_set = set(train_groups), set(val_groups), set(test_groups)
    df_train = df[df["group_id"].isin(train_set)].drop(columns=["_lineage_for_split"]).copy()
    df_val   = df[df["group_id"].isin(val_set)].drop(columns=["_lineage_for_split"]).copy()
    df_test  = df[df["group_id"].isin(test_set)].drop(columns=["_lineage_for_split"]).copy()

    n_total = len(df)
    print(f"Spatial split (tile_size={tile_size}): "
          f"{len(unique_groups)} groups | "
          f"train_groups={len(train_set)} val_groups={len(val_set)} test_groups={len(test_set)} | "
          f"train={len(df_train)} val={len(df_val)} test={len(df_test)} (total={n_total})")
    return df_train, df_val, df_test


# ------------------------------------------------------------
# Class Weights & Plot
# ------------------------------------------------------------

def _compute_weights(labels: pd.Series, label_names):
    """Inverse-frequency class weights: w = n_total / (n_classes * count). Identical
    to legacy step1_split.compute_weights and aligns with sklearn 'balanced' mode."""
    counts = labels.value_counts()
    n_total = len(labels)
    n_classes = len(label_names)
    return [n_total / (n_classes * counts.get(name, 1)) for name in label_names]


def _save_class_distribution_plot(df_clean: pd.DataFrame, out_path: Path):
    class_counts = df_clean["class_name"].value_counts().sort_values()
    lineage_colors = {"Tumour": "#e74c3c", "Immune": "#3498db", "Stromal": "#2ecc71"}
    colors = [lineage_colors[SUBTYPE_TO_LINEAGE[c]] for c in class_counts.index]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(class_counts.index, class_counts.values, color=colors)
    for bar, count in zip(bars, class_counts.values):
        ax.text(bar.get_width() + 200, bar.get_y() + bar.get_height() / 2,
                f"{count:,}", va="center", fontsize=9)
    legend = [Patch(facecolor=c, label=l) for l, c in lineage_colors.items()]
    ax.legend(handles=legend, loc="lower right", fontsize=11)
    ax.set_xlabel("Number of Images")
    ax.set_title("Class Distribution — 14 Clean Classes (grouped by Lineage)", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    args = parse_args()
    np.random.seed(args.seed)

    data_root = Path(args.data_dir).resolve() if args.data_dir else (_THIS_DIR.parent.parent / "Data").resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_dir = (Path(args.metadata_dir).resolve()
                    if args.metadata_dir else (data_root / "metadata_code").resolve())

    print(f"Data directory : {data_root}")
    print(f"Output directory: {output_dir}")
    print(f"Split mode     : {args.split_mode}")
    if args.split_mode == "spatial":
        print(f"Metadata dir   : {metadata_dir}")
        print(f"Tile size      : {args.spatial_tile_size}")

    # 1. Scan
    print("\n" + "=" * 60)
    print("Step 1: Scanning image files")
    print("=" * 60)
    df_all = _scan_dataset(data_root)
    print(f"Total images scanned: {len(df_all)}")
    if df_all.empty:
        raise SystemExit(f"No images found under {data_root} — check --data-dir.")

    # 2. Separate clean / hybrid / rare. Hybrid stays held out; rare = anything
    # in EXCLUDED_FOLDERS that we still want a separate report on (currently empty
    # because EXCLUDED_FOLDERS rows were already filtered out in _scan_dataset).
    df_clean = df_all[df_all["class_name"].isin(CLEAN_CLASSES)].copy()
    df_hybrid = df_all[df_all["class_name"].isin(HYBRID_SUBTYPES)].copy()
    df_rare = df_all[~df_all["class_name"].isin(CLEAN_CLASSES + HYBRID_SUBTYPES)].copy()
    df_clean["lineage"] = df_clean["class_name"].map(SUBTYPE_TO_LINEAGE)

    print(f"Clean classes (14): {len(df_clean)} images")
    print(f"Hybrid classes ({len(HYBRID_SUBTYPES)}): {len(df_hybrid)} images")
    print(f"Other holdout: {len(df_rare)} images")

    # 3. Distribution + plot
    print("\n" + "=" * 60)
    print("Step 2: Class distribution (14 clean classes)")
    print("=" * 60)
    class_counts = df_clean["class_name"].value_counts().sort_values()
    print(class_counts.to_string())
    print(f"\nTotal: {class_counts.sum()}")
    if class_counts.min() > 0:
        print(f"Imbalance ratio: {class_counts.max() / class_counts.min():.1f}x")

    print("\nLineage-level counts:")
    print(df_clean["lineage"].value_counts().to_string())

    _save_class_distribution_plot(df_clean, output_dir / "class_distribution_by_lineage.png")
    print(f"\nSaved: {output_dir / 'class_distribution_by_lineage.png'}")

    # 4. Split
    print("\n" + "=" * 60)
    print(f"Step 3: 70/15/15 split (mode={args.split_mode})")
    print("=" * 60)
    if args.split_mode == "spatial":
        df_train, df_val, df_test = _stratified_spatial_split(
            df_clean, metadata_dir=metadata_dir,
            tile_size=args.spatial_tile_size, seed=args.seed,
        )
    else:
        df_train, df_val, df_test = _stratified_random_split(df_clean, seed=args.seed)

    print(f"Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")

    # 5. Label encodings (flat / l1 / l2)
    flat_label_names = sorted(CLEAN_CLASSES)
    flat_label_to_idx = {n: i for i, n in enumerate(flat_label_names)}

    l1_label_names = sorted(SUBTYPE_MAP.keys())
    l1_label_to_idx = {n: i for i, n in enumerate(l1_label_names)}

    l2_label_maps = {}
    for lineage in l1_label_names:
        subtypes = sorted(SUBTYPE_MAP[lineage])
        l2_label_maps[lineage] = {n: i for i, n in enumerate(subtypes)}

    for split_name, split_df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        split_df["flat_label"] = split_df["class_name"].map(flat_label_to_idx)
        split_df["l1_label"] = split_df["lineage"].map(l1_label_to_idx)
        split_df["l2_label"] = split_df.apply(
            lambda row: l2_label_maps[row["lineage"]][row["class_name"]], axis=1
        )

    # 6. Save splits
    print("\n" + "=" * 60)
    print("Step 4: Saving splits and label maps")
    print("=" * 60)
    df_train.to_csv(output_dir / "train.csv", index=False)
    df_val.to_csv(output_dir / "val.csv", index=False)
    df_test.to_csv(output_dir / "test.csv", index=False)
    df_hybrid.to_csv(output_dir / "hybrid_holdout.csv", index=False)
    df_rare.to_csv(output_dir / "rare_holdout.csv", index=False)

    pd.DataFrame(list(flat_label_to_idx.items()), columns=["class_name", "label"]) \
        .to_csv(output_dir / "label_map_flat.csv", index=False)
    pd.DataFrame(list(l1_label_to_idx.items()), columns=["lineage", "label"]) \
        .to_csv(output_dir / "label_map_l1.csv", index=False)
    for lineage, mapping in l2_label_maps.items():
        pd.DataFrame(list(mapping.items()), columns=["class_name", "label"]) \
            .to_csv(output_dir / f"label_map_l2_{lineage}.csv", index=False)

    # 7. Class weights
    print("\n" + "=" * 60)
    print("Step 5: Class weights (inverse frequency)")
    print("=" * 60)

    flat_weights = _compute_weights(df_train["class_name"], flat_label_names)
    pd.DataFrame({
        "label": range(len(flat_label_names)),
        "class_name": flat_label_names,
        "count": [df_train["class_name"].value_counts().get(n, 0) for n in flat_label_names],
        "weight": flat_weights,
    }).to_csv(output_dir / "weights_flat.csv", index=False)
    print("Flat weights saved.")

    l1_weights = _compute_weights(df_train["lineage"], l1_label_names)
    pd.DataFrame({
        "label": range(len(l1_label_names)),
        "lineage": l1_label_names,
        "count": [df_train["lineage"].value_counts().get(n, 0) for n in l1_label_names],
        "weight": l1_weights,
    }).to_csv(output_dir / "weights_l1.csv", index=False)
    print("L1 weights saved.")

    for lineage in l1_label_names:
        subtypes = sorted(SUBTYPE_MAP[lineage])
        df_lineage = df_train[df_train["lineage"] == lineage]
        l2_weights = _compute_weights(df_lineage["class_name"], subtypes)
        pd.DataFrame({
            "label": range(len(subtypes)),
            "class_name": subtypes,
            "count": [df_lineage["class_name"].value_counts().get(n, 0) for n in subtypes],
            "weight": l2_weights,
        }).to_csv(output_dir / f"weights_l2_{lineage}.csv", index=False)
        print(f"L2 weights ({lineage}) saved.")

    # 8. Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"""
Models the stagewise pipeline can train:
  flat       — {len(CLEAN_CLASSES)} classes
  l1_lineage — {len(l1_label_names)} classes ({', '.join(l1_label_names)})""")
    for lineage in l1_label_names:
        print(f"  l2_{lineage.lower():<10}— {len(SUBTYPE_MAP[lineage])} classes "
              f"({', '.join(sorted(SUBTYPE_MAP[lineage]))})")
    print(f"""
Data splits:
  Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}
  Hybrid holdout: {len(df_hybrid)}
  Other holdout : {len(df_rare)}

All files saved to: {output_dir}/
Next: python run_train.py --backbone <resnet|vit|mobilenet> --models all
""")


if __name__ == "__main__":
    main()
