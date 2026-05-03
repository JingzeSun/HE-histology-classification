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
    python h_step1_data_prep.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIG
# ============================================================
DATA_DIR = os.path.expanduser("~/Documents/DATA3888/DATA3888_GROUP")
OUTPUT_DIR = "h_data_splits"
RANDOM_SEED = 3888
os.makedirs(OUTPUT_DIR, exist_ok=True)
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

# Lineage-level counts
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

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, label=l) for l, c in lineage_colors.items()]
ax.legend(handles=legend_elements, loc="lower right", fontsize=11)

ax.set_xlabel("Number of Images", fontsize=12)
ax.set_title("Class Distribution — 14 Clean Classes (Grouped by Lineage)", fontsize=14, fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution_by_lineage.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: class_distribution_by_lineage.png")

# ============================================================
# 4. STRATIFIED SPLIT (70/15/15) — SINGLE SPLIT FOR ALL MODELS
# ============================================================
print("\n" + "=" * 60)
print("Step 3: Stratified split (70/15/15)")
print("=" * 60)

# Split by subtype (finest level) to ensure all models see the same images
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

# --- Flat labels (14 classes) ---
flat_label_names = sorted(CLEAN_CLASSES)
flat_label_to_idx = {name: idx for idx, name in enumerate(flat_label_names)}

# --- Level 1 labels (3 lineages) ---
l1_label_names = sorted(HIERARCHY.keys())  # ['Immune', 'Stromal', 'Tumor']
l1_label_to_idx = {name: idx for idx, name in enumerate(l1_label_names)}

# --- Level 2 labels (per lineage) ---
l2_label_maps = {}
for lineage in sorted(HIERARCHY.keys()):
    subtypes = sorted(HIERARCHY[lineage])
    l2_label_maps[lineage] = {name: idx for idx, name in enumerate(subtypes)}

# Add all label columns
for split_name, split_df in [("train", df_train), ("val", df_val), ("test", df_test)]:
    split_df["flat_label"] = split_df["class_name"].map(flat_label_to_idx)
    split_df["l1_label"] = split_df["lineage"].map(l1_label_to_idx)
    # L2 label: only meaningful within its own lineage
    split_df["l2_label"] = split_df.apply(
        lambda row: l2_label_maps[row["lineage"]][row["class_name"]], axis=1
    )

# ============================================================
# 6. SAVE SPLITS
# ============================================================
print("\n" + "=" * 60)
print("Step 4: Saving splits and label mappings")
print("=" * 60)

# Save main splits
df_train.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
df_val.to_csv(os.path.join(OUTPUT_DIR, "val.csv"), index=False)
df_test.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)

# Save hybrid and rare holdouts
df_hybrid.to_csv(os.path.join(OUTPUT_DIR, "hybrid_holdout.csv"), index=False)
df_rare.to_csv(os.path.join(OUTPUT_DIR, "rare_holdout.csv"), index=False)

# Save label mappings
pd.DataFrame(list(flat_label_to_idx.items()), columns=["class_name", "label"]) \
    .to_csv(os.path.join(OUTPUT_DIR, "label_map_flat.csv"), index=False)

pd.DataFrame(list(l1_label_to_idx.items()), columns=["lineage", "label"]) \
    .to_csv(os.path.join(OUTPUT_DIR, "label_map_l1.csv"), index=False)

for lineage, mapping in l2_label_maps.items():
    pd.DataFrame(list(mapping.items()), columns=["class_name", "label"]) \
        .to_csv(os.path.join(OUTPUT_DIR, f"label_map_l2_{lineage}.csv"), index=False)

# ============================================================
# 7. CLASS WEIGHTS (for each model)
# ============================================================
print("\n" + "=" * 60)
print("Step 5: Class weights")
print("=" * 60)

def compute_inverse_count_weights(counts, label_names):
    """Compute weights as w_i = 1 / count_i."""
    weights = []
    for name in label_names:
        count = int(counts.get(name, 0))
        if count <= 0:
            raise ValueError(f"Missing training samples for label: {name}")
        weights.append(1.0 / count)
    return weights


def compute_pair_weights(df, parent_col, child_col, parent_child_pairs):
    """Compute weights as w_i = 1 / count(parent_i, child_i)."""
    pair_counts = df.groupby([parent_col, child_col]).size()
    counts = []
    weights = []

    for parent_name, child_name in parent_child_pairs:
        count = int(pair_counts.get((parent_name, child_name), 0))
        if count <= 0:
            raise ValueError(
                f"Missing training samples for pair: ({parent_name}, {child_name})"
            )
        counts.append(count)
        weights.append(1.0 / count)

    return counts, weights

# Flat weights
flat_pairs = [(SUBTYPE_TO_LINEAGE[name], name) for name in flat_label_names]
flat_counts, flat_weights = compute_pair_weights(
    df_train, "lineage", "class_name", flat_pairs
)
flat_weights_df = pd.DataFrame({
    "label": range(len(flat_label_names)),
    "lineage": [lineage for lineage, _ in flat_pairs],
    "class_name": flat_label_names,
    "count": flat_counts,
    "weight": flat_weights
})
flat_weights_df.to_csv(os.path.join(OUTPUT_DIR, "weights_flat.csv"), index=False)
print("Flat model weights:")
print(flat_weights_df.to_string(index=False))

# L1 weights
l1_counts = df_train["lineage"].value_counts()
l1_weights = compute_inverse_count_weights(l1_counts, l1_label_names)
l1_weights_df = pd.DataFrame({
    "label": range(len(l1_label_names)),
    "lineage": l1_label_names,
    "count": [int(l1_counts.get(n, 0)) for n in l1_label_names],
    "weight": l1_weights
})
l1_weights_df.to_csv(os.path.join(OUTPUT_DIR, "weights_l1.csv"), index=False)
print("\nLevel 1 (lineage) weights:")
print(l1_weights_df.to_string(index=False))

# L2 weights (per lineage)
for lineage in sorted(HIERARCHY.keys()):
    subtypes = sorted(HIERARCHY[lineage])
    l2_pairs = [(lineage, subtype) for subtype in subtypes]
    l2_counts, l2_weights = compute_pair_weights(
        df_train, "lineage", "class_name", l2_pairs
    )
    l2_weights_df = pd.DataFrame({
        "label": range(len(subtypes)),
        "lineage": [lineage] * len(subtypes),
        "class_name": subtypes,
        "count": l2_counts,
        "weight": l2_weights
    })
    l2_weights_df.to_csv(os.path.join(OUTPUT_DIR, f"weights_l2_{lineage}.csv"), index=False)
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

All files saved to: {OUTPUT_DIR}/
Next: h_step2_train_all.py
""")
