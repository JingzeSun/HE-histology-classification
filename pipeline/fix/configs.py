"""Fix-model configurations.

A fix model is a small specialised classifier that runs AFTER the main
model when the main model predicts a low-precision class. It discriminates
among the actual GT labels that frequently get predicted as that class.

Each entry maps a fix-name (used as CLI flag and saved-model directory) to:
    "trigger":     the main prediction(s) that activate the fix model
    "fix_classes": the GT labels the fix model is trained to distinguish
                   (the trigger class is always the first entry)
    "enabled_for": which main-model architectures this fix runs against
                   when the cascade evaluator loads --fix-dir. Empty list
                   disables the fix entirely.

Fix-classes were derived from per-prediction GT distribution analysis on
v3_defer and v4_aux (results/e2e/*/error_analysis.txt) — the structural
confusion patterns are identical between the two main models, so the same
trained checkpoint works for both.

The enabled_for defaults reflect the cascade verification workflow:
  - invasive_tumor (Prolif trigger) + myoepi_acta2 are net-positive on
    flat-val and e2e-val and are kept for those architectures.
  - t_cells / dcis_1 / dcis_2 were net-negative on flat-val and e2e-val
    and are disabled there. They are kept enabled for stagewise pending a
    stagewise-specific verification run, since stagewise has materially
    different error patterns (DCIS_2 main F1 = 0.59 vs flat 0.71, two
    F1=0 minorities, etc.).

To disable a fix on an architecture once verification shows it is net-
negative there, remove that arch from the list. To re-enable, add it back.
"""

SUPPORTED_ARCHS = ("flat", "e2e", "stagewise")


FIX_CONFIGS = {
    "invasive_tumor": {
        # Plan A: this fix discriminates among {InvT, Prolif, Stromal} — the same
        # training data covers BOTH "main says InvT" and "main says Prolif" cases
        # (when main says Prolif on flat v2, GT is InvT 68% / Prolif 12% / Stromal 9%
        # — directly inside fix_invasive_tumor's training distribution).
        "trigger": ["Prolif_Invasive_Tumor"],
        "fix_classes": ["Invasive_Tumor", "Prolif_Invasive_Tumor", "Stromal"],
        "enabled_for": ["flat", "e2e", "stagewise"],
    },
    "t_cells": {
        "trigger": "T_Cells",
        "fix_classes": ["T_Cells", "Stromal", "Macrophages_1", "B_Cells", "Endothelial"],
        "enabled_for": ["stagewise"],
    },
    "dcis_2": {
        "trigger": "DCIS_2",
        "fix_classes": ["DCIS_2", "Invasive_Tumor", "Myoepi_ACTA2+", "DCIS_1"],
        "enabled_for": ["stagewise"],
    },
    "dcis_1": {
        "trigger": "DCIS_1",
        "fix_classes": ["DCIS_1", "DCIS_2", "Myoepi_ACTA2+", "Myoepi_KRT15+"],
        "enabled_for": ["stagewise"],
    },
    "myoepi_acta2": {
        "trigger": "Myoepi_ACTA2+",
        "fix_classes": [
            "Myoepi_ACTA2+", "DCIS_2", "DCIS_1", "Stromal",
            "Macrophages_1", "Endothelial",
        ],
        "enabled_for": ["flat", "e2e", "stagewise"],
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
    """Reverse lookup: given a main prediction, return the fix-name to use (if any)."""
    for fix_name, info in FIX_CONFIGS.items():
        triggers = info["trigger"]
        if isinstance(triggers, str):
            triggers = [triggers]
        if predicted_class in triggers:
            return fix_name
    return None


def is_enabled_for(fix_name: str, main_arch: str) -> bool:
    """Whether this fix should be loaded when running cascade against `main_arch`.

    Falls back to enabled (True) when a fix has no `enabled_for` field — keeps
    backwards compatibility with older configs.
    """
    cfg = FIX_CONFIGS.get(fix_name, {})
    enabled = cfg.get("enabled_for")
    if enabled is None:
        return True
    return main_arch in enabled
