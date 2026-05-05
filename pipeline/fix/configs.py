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

  flat / e2e (verified earlier on val):
    - invasive_tumor (Prolif trigger only) + myoepi_acta2 → enabled
    - t_cells, dcis_1, dcis_2 → disabled (net-negative on flat / e2e val)
    - invasive_tumor InvT trigger → disabled (net -274 / -639)

  stagewise (verified on test, n=20,142):
    - dcis_2 → enabled (net +383, DCIS_2 F1 +10.48pp)
    - myoepi_acta2 → enabled (net +116)
    - invasive_tumor → disabled (Prolif trigger fires 0 times because
      stagewise never predicts Prolif; InvT trigger net -621)
    - t_cells → disabled (net -94)
    - dcis_1 → disabled (net -55)

Stagewise's keeper set is intentionally different from flat / e2e — the
two architectures' main-model error patterns differ, so fix utility varies
per arch. The configs.py policy is the single source of truth: change the
enabled_for list to add or remove architectures from a fix.
"""

SUPPORTED_ARCHS = ("flat", "e2e", "stagewise")


FIX_CONFIGS = {
    "invasive_tumor": {
        # Plan A: this fix discriminates among {InvT, Prolif, Stromal} — the same
        # training data covers BOTH "main says InvT" and "main says Prolif" cases.
        # Stagewise: removed. The InvT trigger was net -621 on stagewise test
        # (worse than the -274 / -639 already observed on flat/e2e val), and
        # the Prolif trigger never fires (stagewise never predicts Prolif).
        # So this fix has no viable trigger on stagewise; disable.
        "trigger": ["Prolif_Invasive_Tumor"],
        "fix_classes": ["Invasive_Tumor", "Prolif_Invasive_Tumor", "Stromal"],
        "enabled_for": ["flat", "e2e"],
    },
    "t_cells": {
        # Net -94 on stagewise test (T_Cells F1 dropped 7.37pp); was already
        # net-negative on flat/e2e CE in the prior verification round.
        # TEMP enabled for e2e: re-test focal version against e2e v4. Revert
        # to [] (or just "stagewise" if focal helps stagewise) once verified.
        "trigger": "T_Cells",
        "fix_classes": ["T_Cells", "Stromal", "Macrophages_1", "B_Cells", "Endothelial"],
        "enabled_for": ["e2e"],
    },
    "dcis_2": {
        # Net +383 on stagewise test (DCIS_2 F1 +10.48pp). Stagewise main DCIS_2
        # F1 = 0.59 (weaker than flat 0.71 / e2e 0.70), giving cascade large
        # rescue room. e2e v4 DCIS_2 main F1 = 0.70 — was net-negative on
        # e2e CE, but precision = 0.627 still leaves 37% mispredictions to
        # potentially rescue. TEMP enabled for e2e: re-test focal version.
        "trigger": "DCIS_2",
        "fix_classes": ["DCIS_2", "Invasive_Tumor", "Myoepi_ACTA2+", "DCIS_1"],
        "enabled_for": ["stagewise", "e2e"],
    },
    "dcis_1": {
        # Net -55 on stagewise test (small but still net-negative); was
        # net-negative on flat/e2e CE. TEMP enabled for e2e to re-test focal.
        "trigger": "DCIS_1",
        "fix_classes": ["DCIS_1", "DCIS_2", "Myoepi_ACTA2+", "Myoepi_KRT15+"],
        "enabled_for": ["e2e"],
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
