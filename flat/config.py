"""Flat 14-class classification config.

Re-exports baseline's project-level constants and adds a deterministic flat
label encoding for the 14 clean classes.

Important: we load baseline/config.py via importlib (by absolute path) instead
of `from config import ...` because flat/ may be on sys.path BEFORE baseline/
(e.g. when run_train.py inserts flat/ at position 0), and `from config import`
would otherwise resolve back to this file (circular).
"""
import importlib.util
import sys
from pathlib import Path

_BASELINE_CONFIG_PATH = (Path(__file__).resolve().parent.parent / "baseline" / "config.py").resolve()
if not _BASELINE_CONFIG_PATH.exists():
    raise FileNotFoundError(f"Could not find baseline config at {_BASELINE_CONFIG_PATH}")

_spec = importlib.util.spec_from_file_location("_baseline_config", _BASELINE_CONFIG_PATH)
_baseline_config = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("_baseline_config", _baseline_config)
_spec.loader.exec_module(_baseline_config)

# Re-export the baseline-level constants we need.
DATA_ROOT          = _baseline_config.DATA_ROOT
MODEL_ROOT         = _baseline_config.MODEL_ROOT
PLOT_ROOT          = _baseline_config.PLOT_ROOT
IMAGE_SIZE         = _baseline_config.IMAGE_SIZE
BATCH_SIZE         = _baseline_config.BATCH_SIZE
NUM_WORKERS        = _baseline_config.NUM_WORKERS
DEVICE             = _baseline_config.DEVICE
LINEAGES           = _baseline_config.LINEAGES
SUBTYPE_MAP        = _baseline_config.SUBTYPE_MAP
EXCLUDED_FOLDERS   = _baseline_config.EXCLUDED_FOLDERS
FOLDER_TO_CANONICAL = _baseline_config.FOLDER_TO_CANONICAL
HYBRID_SUBTYPES    = _baseline_config.HYBRID_SUBTYPES
VALID_FOLDERS      = _baseline_config.VALID_FOLDERS
SUBTYPE_TO_LINEAGE = _baseline_config.SUBTYPE_TO_LINEAGE
LINEAGE_TO_INDEX   = _baseline_config.LINEAGE_TO_INDEX
SUBTYPE_LOCAL_INDEX = _baseline_config.SUBTYPE_LOCAL_INDEX

# Flat 14-class label encoding (deterministic order: by lineage, then by subtype within lineage).
# Matches baseline's hierarchical label space, just flattened — making the comparison fair.
FLAT_CLASS_NAMES = []
LINEAGE_OFFSETS = {}
_running = 0
for _lin in LINEAGES:
    LINEAGE_OFFSETS[_lin] = _running
    for _sub in SUBTYPE_MAP[_lin]:
        FLAT_CLASS_NAMES.append(_sub)
    _running += len(SUBTYPE_MAP[_lin])
del _lin, _sub, _running

FLAT_NUM_CLASSES = len(FLAT_CLASS_NAMES)  # 14
FLAT_NAME_TO_INDEX = {name: idx for idx, name in enumerate(FLAT_CLASS_NAMES)}


def to_flat_label(lineage_idx: int, subtype_local_idx: int) -> int:
    """Convert (lineage_idx, subtype_local_idx) → flat label in [0, FLAT_NUM_CLASSES)."""
    lineage_name = LINEAGES[lineage_idx]
    return LINEAGE_OFFSETS[lineage_name] + subtype_local_idx
