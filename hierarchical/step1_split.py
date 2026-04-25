"""
Hierarchical Classification Pipeline — Step 1: Data Preparation
===============================================================

Builds datasets for:
- Flat model (14 classes)
- Level 1 model (3 lineages: Tumor, Immune, Stromal)
- Level 2 models (subtypes within each lineage)
- Hybrid holdout (for exploratory analysis)
- Rare class holdout (for limitations discussion)

Usage:
    python step1_split.py --data-dir /root/autodl-tmp/Data
    python step1_split.py --data-dir ./Data
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIG
# ============================================================
OUTPUT_DIR = "h_data_splits"
RANDOM_SEED = 3888
np.random.seed(RANDOM_SEED)

# ============================================================
# HIERARCHY DEFINITION
# ============================================================
HIERARCHY = {
    "Tumor": ["Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2"],
    "Immune": ["CD4+_T_Cells", "CD8+_T_Cells", "B_Cells", "Macrophages_1", "Macrophages_2"],
    "Stromal": ["Stromal", "Endothelial", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Perivascular-Like"],
}

HYBRID_CLASSES = ["Stromal_and_T_Cell_Hybrid", "T_Cell_and_Tumor_Hybrid"]
RARE_CLASSES = ["IRF7+_DCs", "LAMP3+_DCs", "Mast_Cells"]
EXCLUDE_CLASSES = ["Unlabeled"]

# Build reverse mapping: subtype -> lineage
SUBTYPE_TO_LINEAGE = {}
for lineage, subtypes in HIERARCHY.items():
    for s in subtypes:
        SUBTYPE_TO_LINEAGE[s] = lineage

# All 14 clean classes
CLEAN_CLASSES = sorted(SUBTYPE_TO_LINEAGE.keys())


def parse_args():
    parser = argparse.ArgumentParser(description="Step 1: Prepare data splits for hierarchical classification.")
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to the Data/ folder containing class subfolders. "
             "Defaults to ../Data relative to this script."
    )
    parser.add_argument(
        "--output-dir", type=str, default=OUTPUT_DIR,
        help=f"Where to save split CSVs and plots (default: {OUTPUT_DIR})"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve DATA_DIR
    if args.data_dir is not None:
        DATA_DIR = os.path.abspath(args.data_dir)
    else:
        DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Data"))

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print(f"Data directory : {DATA_DIR}")
    print(f"Output directory: {output_dir}")

    # ============================================================
    # 1. SCAN ALL FILES
    # ============================================================
    print("=" * 60)
    print("Step 1: Scanning image files")
    print("=" * 60)

    records = []
    for class_name in os.listdir(DATA_DIR):
        class_path = os.path.join(DATA_DIR, class_name)
        if not os.path.isdir(class_path):
            continue
        if class_name in EXCLUDE_CLASSES:
            continue
        files = [f for f in os.listdir(class_path) if f.endswith(".png")]
        for f in files:
            records.append({
                "filepath": os.path.join(class_path, f),
                "filename": f,
                "class_name": class_name,
            })

    df_all = pd.DataFrame(records)
    print(f"Total images scanned: {len(df_all)}")

    # ============================================================
    # 2. SEPARATE INTO CLEAN / HYBRID / RARE
    # ============================================================
    df_clean = df_all[df_all["class_name"].isin(CLEAN_CLASSES)].copy()
    df_hybrid = df_all[df_all["class_name"].isin(HYBRID_CLASSES)].copy()
    df_rare = df_all[df_all["class_name"].isin(RARE_CLASSES)].copy()

    df_clean["lineage"] = df_clean["class_name"].map(SUBTYPE_TO_LINEAGE)

    print(f"\nClean classes (14): {len(df_clean)} images")
    print(f"Hybrid classes (2): {len(df_hybrid)} images")
    print(f"Rare classes (3):   {len(df_rare)} images")

    # ============================================================
    # 3. CLASS DISTRIBUTION
    # ============================================================
    print("\n" + "=" * 60)
    print("Step 2: Class distribution (14 clean classes)")
    print("=" * 60)

    class_counts = df_clean["class_name"].value_counts().sort_values()
    print(class_counts.to_string())
    print(f"\nTotal: {class_counts.sum()}")
    print(f"Imbalance ratio: {class_counts.max() / class_counts.min():.1f}x")

    print("\nLineage-level counts:")
    lineage_counts = df_clean["lineage"].value_counts()
    print(lineage_counts.to_string())

    # --- Plot: Class distribution grouped by lineage ---
    fig, ax = plt.subplots(figsize=(12, 7))
    lineage_colors = {"Tumor": "#e74c3c", "Immune": "#3498db", "Stromal": "#2ecc71"}
    colors = [lineage_colors[SUBTYPE_TO_LINEAGE[cls]] for cls in class_counts.index]
    bars = ax.barh(class_counts.index, class_counts.values, color=colors)
    for bar, count in zip(bars, class_counts.values):
        ax.text(bar.get_width() + 200, bar.get_y() + bar.get_height() / 2,
                f"{count:,}", va="center", fontsize=9)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=l) for l, c in lineage_colors.items()]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=11)
    ax.set_xlabel("Number of Images", fontsize=12)
    ax.set_title("Class Distribution — 14 Clean Classes (Grouped by Lineage)", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "class_distribution_by_lineage.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved: class_distribution_by_lineage.png")

    # ============================================================
    # 4. STRATIFIED SPLIT (70/15/15)
    # ============================================================
    print("\n" + "=" * 60)
    print("Step 3: Stratified split (70/15/15)")
    print("=" * 60)

    df_train, df_temp = train_test_split(
        df_clean, test_size=0.30,
        stratify=df_clean["class_name"],
        random_state=RANDOM_SEED
    )
    df_val, df_test = train_test_split(
        df_temp, test_size=0.50,
        stratify=df_temp["class_name"],
        random_state=RANDOM_SEED
    )

    print(f"Train: {len(df_train)}")
    print(f"Val:   {len(df_val)}")
    print(f"Test:  {len(df_test)}")

    # ============================================================
    # 5. CREATE LABEL ENCODINGS FOR ALL LEVELS
    # ============================================================
    flat_label_names = sorted(CLEAN_CLASSES)
    flat_label_to_idx = {name: idx for idx, name in enumerate(flat_label_names)}

    l1_label_names = sorted(HIERARCHY.keys())
    l1_label_to_idx = {name: idx for idx, name in enumerate(l1_label_names)}

    l2_label_maps = {}
    for lineage in sorted(HIERARCHY.keys()):
        subtypes = sorted(HIERARCHY[lineage])
        l2_label_maps[lineage] = {name: idx for idx, name in enumerate(subtypes)}

    for split_name, split_df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        split_df["flat_label"] = split_df["class_name"].map(flat_label_to_idx)
        split_df["l1_label"] = split_df["lineage"].map(l1_label_to_idx)
        split_df["l2_label"] = split_df.apply(
            lambda row: l2_label_maps[row["lineage"]][row["class_name"]], axis=1
        )

    # ============================================================
    # 6. SAVE SPLITS
    # ============================================================
    print("\n" + "=" * 60)
    print("Step 4: Saving splits and label mappings")
    print("=" * 60)

    df_train.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    df_val.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    df_test.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    df_hybrid.to_csv(os.path.join(output_dir, "hybrid_holdout.csv"), index=False)
    df_rare.to_csv(os.path.join(output_dir, "rare_holdout.csv"), index=False)

    pd.DataFrame(list(flat_label_to_idx.items()), columns=["class_name", "label"]) \
        .to_csv(os.path.join(output_dir, "label_map_flat.csv"), index=False)
    pd.DataFrame(list(l1_label_to_idx.items()), columns=["lineage", "label"]) \
        .to_csv(os.path.join(output_dir, "label_map_l1.csv"), index=False)
    for lineage, mapping in l2_label_maps.items():
        pd.DataFrame(list(mapping.items()), columns=["class_name", "label"]) \
            .to_csv(os.path.join(output_dir, f"label_map_l2_{lineage}.csv"), index=False)

    # ============================================================
    # 7. CLASS WEIGHTS
    # ============================================================
    print("\n" + "=" * 60)
    print("Step 5: Class weights")
    print("=" * 60)

    def compute_weights(labels, label_names):
        counts = labels.value_counts()
        n_total = len(labels)
        n_classes = len(label_names)
        return [n_total / (n_classes * counts.get(name, 1)) for name in label_names]

    flat_weights = compute_weights(df_train["class_name"], flat_label_names)
    flat_weights_df = pd.DataFrame({
        "label": range(len(flat_label_names)),
        "class_name": flat_label_names,
        "count": [df_train["class_name"].value_counts().get(n, 0) for n in flat_label_names],
        "weight": flat_weights
    })
    flat_weights_df.to_csv(os.path.join(output_dir, "weights_flat.csv"), index=False)
    print("Flat model weights:")
    print(flat_weights_df.to_string(index=False))

    l1_weights = compute_weights(df_train["lineage"], l1_label_names)
    l1_weights_df = pd.DataFrame({
        "label": range(len(l1_label_names)),
        "lineage": l1_label_names,
        "count": [df_train["lineage"].value_counts().get(n, 0) for n in l1_label_names],
        "weight": l1_weights
    })
    l1_weights_df.to_csv(os.path.join(output_dir, "weights_l1.csv"), index=False)
    print("\nLevel 1 (lineage) weights:")
    print(l1_weights_df.to_string(index=False))

    for lineage in sorted(HIERARCHY.keys()):
        subtypes = sorted(HIERARCHY[lineage])
        df_lineage = df_train[df_train["lineage"] == lineage]
        l2_weights = compute_weights(df_lineage["class_name"], subtypes)
        l2_weights_df = pd.DataFrame({
            "label": range(len(subtypes)),
            "class_name": subtypes,
            "count": [df_lineage["class_name"].value_counts().get(n, 0) for n in subtypes],
            "weight": l2_weights
        })
        l2_weights_df.to_csv(os.path.join(output_dir, f"weights_l2_{lineage}.csv"), index=False)
        print(f"\nLevel 2 ({lineage}) weights:")
        print(l2_weights_df.to_string(index=False))

    # ============================================================
    # 8. SUMMARY
    # ============================================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"""
Models to train:
  1. Flat model:        14 classes
  2. Level 1 model:     3 classes (Tumor/Immune/Stromal)
  3. Level 2 - Tumor:   {len(HIERARCHY['Tumor'])} classes ({', '.join(sorted(HIERARCHY['Tumor']))})
  4. Level 2 - Immune:  {len(HIERARCHY['Immune'])} classes ({', '.join(sorted(HIERARCHY['Immune']))})
  5. Level 2 - Stromal: {len(HIERARCHY['Stromal'])} classes ({', '.join(sorted(HIERARCHY['Stromal']))})

Data splits:
  Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}
  Hybrid holdout: {len(df_hybrid)}
  Rare holdout: {len(df_rare)}

All files saved to: {output_dir}/
Next: python step2_train.py
""")


if __name__ == "__main__":
    main()
