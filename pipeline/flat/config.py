"""Flat 13-class classification config.

Re-exports pipeline.lib.config's project-level constants and adds a
deterministic flat label encoding for the 13 clean classes.
"""
from pipeline.lib import config as _baseline_config

for _name in dir(_baseline_config):
    if _name.startswith("_"):
        continue
    globals()[_name] = getattr(_baseline_config, _name)
del _name

# Flat 13-class label encoding (deterministic order: by lineage, then by subtype within lineage).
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

FLAT_NUM_CLASSES = len(FLAT_CLASS_NAMES)  # 13
FLAT_NAME_TO_INDEX = {name: idx for idx, name in enumerate(FLAT_CLASS_NAMES)}


def to_flat_label(lineage_idx: int, subtype_local_idx: int) -> int:
    """Convert (lineage_idx, subtype_local_idx) → flat label in [0, FLAT_NUM_CLASSES)."""
    lineage_name = LINEAGES[lineage_idx]
    return LINEAGE_OFFSETS[lineage_name] + subtype_local_idx
