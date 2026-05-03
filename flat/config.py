"""Flat 14-class classification config.

Re-exports pipeline.lib.config's project-level constants and adds a
deterministic flat label encoding for the 14 clean classes.

Important: we load pipeline/lib/config.py via importlib (by absolute path)
instead of `from config import ...` because flat/ may be on sys.path before
the project root (e.g. when run_train.py inserts flat/ at position 0), and
`from config import` would otherwise resolve back to this file (circular).
"""
import importlib.util
import sys
from pathlib import Path

# Make sure the project root is importable so pipeline.lib.* package imports
# resolve when we exec_module pipeline/lib/data_utils.py downstream.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_BASELINE_CONFIG_PATH = (_PROJECT_ROOT / "pipeline" / "lib" / "config.py").resolve()
if not _BASELINE_CONFIG_PATH.exists():
    raise FileNotFoundError(f"Could not find pipeline.lib.config at {_BASELINE_CONFIG_PATH}")

_spec = importlib.util.spec_from_file_location("_baseline_config", _BASELINE_CONFIG_PATH)
_baseline_config = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("_baseline_config", _baseline_config)
_spec.loader.exec_module(_baseline_config)

# Re-export every public attribute from baseline's config so that baseline's helpers
# (loaded via importlib in flat/data_utils.py) find everything they need on `config`.
# This includes: DATA_ROOT, MODEL_ROOT, PLOT_ROOT, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS,
# DEVICE, LINEAGES, SUBTYPE_MAP, EXCLUDED_FOLDERS, FOLDER_TO_CANONICAL, HYBRID_SUBTYPES,
# HYBRID_LINEAGE, HYBRID_SUBTYPE_LOCAL_INDEX, VALID_FOLDERS, SUBTYPE_TO_LINEAGE,
# LINEAGE_TO_INDEX, SUBTYPE_LOCAL_INDEX, etc.
for _name in dir(_baseline_config):
    if _name.startswith("_"):
        continue
    globals()[_name] = getattr(_baseline_config, _name)
del _name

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
