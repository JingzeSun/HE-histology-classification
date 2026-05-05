"""Fix-model configurations.

A fix model is a small specialised classifier that runs AFTER the e2e main
model when the main model predicts a low-precision class. It discriminates
among the actual GT labels that frequently get predicted as that class.

Each entry maps a fix-name (used as CLI flag and saved-model directory) to:
    "trigger":     the main e2e prediction that triggers the fix model
    "fix_classes": the GT labels the fix model is trained to distinguish
                   (the trigger class is always the first entry)

Fix-classes were derived from per-prediction GT distribution analysis on
v3_defer and v4_aux (results/e2e/*/error_analysis.txt) — the structural
confusion patterns are identical between the two main models, so a single
set of fix models works for both.
"""

FIX_CONFIGS = {
    "invasive_tumor": {
        # Plan A: this fix discriminates among {InvT, Prolif, Stromal} — the same
        # training data covers BOTH "main says InvT" and "main says Prolif" cases
        # (when main says Prolif on flat v2, GT is InvT 68% / Prolif 12% / Stromal 9%
        # — directly inside fix_invasive_tumor's training distribution).
        "trigger": ["Invasive_Tumor", "Prolif_Invasive_Tumor"],
        "fix_classes": ["Invasive_Tumor", "Prolif_Invasive_Tumor", "Stromal"],
    },
    "t_cells": {
        "trigger": "T_Cells",
        "fix_classes": ["T_Cells", "Stromal", "Macrophages_1", "B_Cells", "Endothelial"],
    },
    "dcis_2": {
        "trigger": "DCIS_2",
        "fix_classes": ["DCIS_2", "Invasive_Tumor", "Myoepi_ACTA2+", "DCIS_1"],
    },
    "dcis_1": {
        "trigger": "DCIS_1",
        "fix_classes": ["DCIS_1", "DCIS_2", "Myoepi_ACTA2+", "Myoepi_KRT15+"],
    },
    "myoepi_acta2": {
        "trigger": "Myoepi_ACTA2+",
        "fix_classes": [
            "Myoepi_ACTA2+", "DCIS_2", "DCIS_1", "Stromal",
            "Macrophages_1", "Endothelial",
        ],
    },
}


def get_config(fix_name: str) -> dict:
    if fix_name not in FIX_CONFIGS:
        raise KeyError(
            f"Unknown fix-name: {fix_name!r}. "
            f"Known: {sorted(FIX_CONFIGS)}"
        )
    return FIX_CONFIGS[fix_name]


def get_triggers(fix_name: str) -> list[str]:
    """Return the list of main-prediction class names that activate this fix model."""
    trig = get_config(fix_name)["trigger"]
    return [trig] if isinstance(trig, str) else list(trig)


def trigger_to_fix_name(predicted_class: str) -> str | None:
    """Reverse lookup: given a main e2e prediction, return the fix-name to use (if any)."""
    for fix_name, info in FIX_CONFIGS.items():
        triggers = info["trigger"]
        if isinstance(triggers, str):
            triggers = [triggers]
        if predicted_class in triggers:
            return fix_name
    return None
