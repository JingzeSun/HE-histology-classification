"""Fix-model configurations.

A fix model is a small specialised classifier that runs AFTER the main
model when the main model predicts a low-precision class. It discriminates
among the actual GT labels that frequently get predicted as that class.

Each entry maps a fix-name (used as CLI flag and saved-model directory) to:
    "trigger":      the main prediction(s) that activate the fix model on
                    every enabled architecture (base/default trigger set)
    "fix_classes":  the GT labels the fix model is trained to distinguish
                    (the first entry is the canonical "primary" trigger;
                    used for run_train.py checkpoint metadata)
    "enabled_for":  which main-model architectures this fix runs against
                    when the cascade evaluator loads --fix-dir. Empty list
                    disables the fix entirely.
    "extra_triggers_by_arch":  optional, dict of {arch: [extra trigger
                    class names]} that ADD to the base trigger set for
                    specific architectures. Used when a fix has a wider
                    operating envelope on one arch than another (e.g.
                    invasive_tumor activates on Prolif everywhere but
                    additionally on InvT for stagewise — InvT trigger was
                    net-negative on flat/e2e in the verification run).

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
        # Base trigger = Prolif (net-positive on all archs in verification).
        # InvT trigger added only for stagewise: stagewise's main never predicts
        # Prolif (Prolif F1=0), so the Prolif trigger fires 0 times — InvT is
        # the only viable trigger for this fix on stagewise. On flat/e2e, the
        # InvT trigger was net -274 / -639 in earlier verification, so it stays
        # off there.
        "trigger": ["Prolif_Invasive_Tumor"],
        "extra_triggers_by_arch": {
            "stagewise": ["Invasive_Tumor"],
        },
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
    """Base trigger set (architecture-agnostic). For arch-aware triggers use
    `get_triggers_for(fix_name, main_arch)`."""
    trig = get_config(fix_name)["trigger"]
    return [trig] if isinstance(trig, str) else list(trig)


def get_triggers_for(fix_name: str, main_arch: str) -> list[str]:
    """Effective trigger set for this fix on the given main architecture.

    Returns base triggers plus any `extra_triggers_by_arch[main_arch]` entries.
    Returns an empty list if the fix is disabled for this arch.
    """
    if not is_enabled_for(fix_name, main_arch):
        return []
    cfg = get_config(fix_name)
    base = cfg["trigger"]
    base_list = [base] if isinstance(base, str) else list(base)
    extras = cfg.get("extra_triggers_by_arch", {}).get(main_arch, [])
    seen = set()
    out = []
    for t in list(base_list) + list(extras):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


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
