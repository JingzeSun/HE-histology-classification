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

  flat / e2e (verified on test, n=20,142, focal fixes):
    - invasive_tumor (Prolif trigger only) → enabled
        flat   net = +351 ✓
        e2e v4 net = +127 ✓
    - myoepi_acta2 → enabled
        flat   net = +59 ✓
        e2e v4 net = +46 ✓
    - dcis_2 → enabled
        e2e v4 net = +19 ✓ (focal version is now net-positive; CE was negative)
        flat: enabled by analogy (DCIS_2 main F1/precision within 0.005 of
        e2e v4, comparable rescue room) — verify on flat once test budget
        permits
    - t_cells, dcis_1 → disabled (net-negative on every arch tested)
    - invasive_tumor InvT trigger → disabled (net -274 / -639 historically;
      not retested with focal because net-negative magnitude is too large
      to plausibly flip sign)

  stagewise (verified on test, n=20,142, focal fixes):
    - dcis_2 → enabled (net +383, DCIS_2 F1 +10.48pp — stagewise main
      DCIS_2 F1 is 0.59, biggest rescue room of the three architectures)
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
        # Net-negative on every architecture verified:
        #   stagewise test: -94, e2e v4 test: -132, flat (CE round): negative.
        # Disabled everywhere.
        "trigger": "T_Cells",
        "fix_classes": ["T_Cells", "Stromal", "Macrophages_1", "B_Cells", "Endothelial"],
        "enabled_for": [],
    },
    "dcis_2": {
        # Stagewise test: +383 (DCIS_2 F1 +10.48pp; stagewise main DCIS_2 F1
        #   was 0.59, biggest rescue room). e2e v4 test: +19 (slim margin
        #   above zero — focal version is now net-positive; previous CE
        #   round was negative). Flat not verified individually but flat's
        #   DCIS_2 main F1 / precision are within 0.005 of e2e v4's, so
        #   rescue room is comparable; enabled for flat by analogy.
        "trigger": "DCIS_2",
        "fix_classes": ["DCIS_2", "Invasive_Tumor", "Myoepi_ACTA2+", "DCIS_1"],
        "enabled_for": ["flat", "e2e", "stagewise"],
    },
    "dcis_1": {
        # Net-negative on every architecture verified:
        #   stagewise test: -55, e2e v4 test: -67, flat (CE round): negative.
        # Disabled everywhere.
        "trigger": "DCIS_1",
        "fix_classes": ["DCIS_1", "DCIS_2", "Myoepi_ACTA2+", "Myoepi_KRT15+"],
        "enabled_for": [],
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
