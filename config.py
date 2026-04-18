import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "Data"
MODEL_ROOT = ROOT / "saved_models"
RESULT_ROOT = ROOT / "results"
CAM_ROOT = RESULT_ROOT / "cams"
PLOT_ROOT = RESULT_ROOT / "plots"

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0  # disable multiprocessing to avoid pickle errors on Windows
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LINEAGES = ["Tumour", "Immune", "Stromal"]
HYBRID_LINEAGE = "Hybrid"
HYBRID_SUBTYPES = ["Stromal_and_T_Cell_Hybrid", "T_Cell_and_Tumor_Hybrid"]

SUBTYPE_MAP = {
    "Tumour": ["DCIS", "Invasive_Tumor"],
    "Immune": ["B_Cells", "CD4+_T_Cells", "CD8+_T_Cells", "Macrophages", "Mast_Cells"],
    "Stromal": ["Endothelial", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Perivascular-Like", "Stromal"],
}

FOLDER_TO_CANONICAL = {
    "DCIS_1": "DCIS",
    "DCIS_2": "DCIS",
    "Macrophages_1": "Macrophages",
    "Macrophages_2": "Macrophages",
}

EXCLUDED_FOLDERS = [
    "IRF7+_DCs",
    "LAMP3+_DCs",
    "Unlabeled",
]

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

VALID_FOLDERS = set(SUBTYPE_TO_LINEAGE) | set(FOLDER_TO_CANONICAL)

MODEL_ROOT.mkdir(parents=True, exist_ok=True)
RESULT_ROOT.mkdir(parents=True, exist_ok=True)
CAM_ROOT.mkdir(parents=True, exist_ok=True)
PLOT_ROOT.mkdir(parents=True, exist_ok=True)
