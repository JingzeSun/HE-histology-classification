import platform
import torch
from pathlib import Path


# ------------------------------------------------------------
# Root
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
# config.py lives at <repo>/pipeline/lib/config.py — repo root is two levels up.
PROJECT_ROOT = ROOT.parent.parent
DATA_ROOT = PROJECT_ROOT / "Data"
MODEL_ROOT = PROJECT_ROOT / "saved_models"
RESULT_ROOT = PROJECT_ROOT / "results"
CAM_ROOT = RESULT_ROOT / "cams"
PLOT_ROOT = RESULT_ROOT / "plots"


# ------------------------------------------------------------
# Hyperparameters
# ------------------------------------------------------------

IMAGE_SIZE = 224
BATCH_SIZE = 16
# Use 0 workers on Windows (avoids multiprocessing pickle errors), 4 on Linux/macOS
NUM_WORKERS = 0 if platform.system() == "Windows" else 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------
# Category table
# ------------------------------------------------------------

LINEAGES = ["Tumour", "Immune", "Stromal"]
HYBRID_LINEAGE = "Hybrid"
HYBRID_SUBTYPES = ["Stromal_and_T_Cell_Hybrid", "T_Cell_and_Tumor_Hybrid"]

SUBTYPE_MAP = {
    "Tumour": ["Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2"],
    # 13-class schema: CD4+ and CD8+ T cells are merged into a single "T_Cells" class
    # (tutor-approved). On-disk folders remain split as CD4+_T_Cells / CD8+_T_Cells and
    # are funneled into T_Cells via FOLDER_TO_CANONICAL below.
    "Immune": ["T_Cells", "B_Cells", "Macrophages_1", "Macrophages_2"],
    "Stromal": ["Endothelial", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Perivascular-Like", "Stromal"],
}

FOLDER_TO_CANONICAL = {
    # Merge the two T-cell subtype folders into a single canonical "T_Cells" class.
    "CD4+_T_Cells": "T_Cells",
    "CD8+_T_Cells": "T_Cells",
}

EXCLUDED_FOLDERS = [
    "IRF7+_DCs",
    "LAMP3+_DCs",
    "Mast_Cells",           # only 167 samples — too few to learn, drags down Immune macro F1
    "Unlabeled",
]


# ------------------------------------------------------------
# Build lookup tables for lineages, subtypes
# ------------------------------------------------------------

LINEAGE_TO_INDEX = {name: idx for idx, name in enumerate(LINEAGES)}
SUBTYPE_TO_LINEAGE = {
    subtype: lineage for lineage, subtypes in SUBTYPE_MAP.items() for subtype in subtypes
}
SUBTYPE_TO_LINEAGE.update(dict.fromkeys(HYBRID_SUBTYPES, HYBRID_LINEAGE))
SUBTYPE_LOCAL_INDEX = {
    lineage: {subtype: idx for idx, subtype in enumerate(subtypes)}
    for lineage, subtypes in SUBTYPE_MAP.items()
}
HYBRID_SUBTYPE_LOCAL_INDEX = {subtype: idx for idx, subtype in enumerate(HYBRID_SUBTYPES)}


# ------------------------------------------------------------
# Create folders
# ------------------------------------------------------------

VALID_FOLDERS = set(SUBTYPE_TO_LINEAGE) | set(FOLDER_TO_CANONICAL)

MODEL_ROOT.mkdir(parents=True, exist_ok=True)
RESULT_ROOT.mkdir(parents=True, exist_ok=True)
CAM_ROOT.mkdir(parents=True, exist_ok=True)
PLOT_ROOT.mkdir(parents=True, exist_ok=True)
