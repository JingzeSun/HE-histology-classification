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

Policy
------
After the confidence-based gating in scripts/evaluate_cascade.py landed
(`--main-conf-threshold` skips the fix when main is already confident,
`--fix-conf-threshold` lets the fix abstain when it is not), all 5 fixes
are enabled for all 3 architectures. The historical hard-override
verification numbers (preserved as comments in each fix below) showed
several fixes were net-negative — those failures were dominated by:
  (a) overriding samples on which main was already correct AND confident
  (b) overriding samples on which the fix model was uncertain
Both populations are now filtered out at the cascade level (per-sample,
not per-fix), so the historically net-negative fixes are expected to
become at-worst net-neutral once the threshold pair is tuned on val.

The recommended workflow with the new policy:
  1. Sweep (main_conf_threshold, fix_conf_threshold) on val for each main
     architecture independently — each main produces a different
     confidence distribution.
  2. Read the per-fix `net` column of the sweep's best report. If a fix
     is still net-negative at the global optimum, add a per-fix override
     here (future extension: per-fix threshold fields).

Historical hard-override verification (preserved for audit; no longer the
deciding factor for `enabled_for`):

  flat / e2e (test, n=20,142, focal fixes):
    invasive_tumor (Prolif trigger):  flat +351, e2e v4 +127     ✓
    myoepi_acta2:                     flat +59,  e2e v4 +46      ✓
    dcis_2 (focal version):           e2e v4 +19                 ✓
    t_cells / dcis_1:                 net-negative on all arches ✗
    invasive_tumor InvT trigger:      flat -274, e2e v4 -639     ✗

  stagewise (test, n=20,142, focal fixes):
    dcis_2:        +383 (DCIS_2 F1 +10.48pp)                     ✓
    myoepi_acta2:  +116                                          ✓
    invasive_tumor (Prolif trigger): 0 fires (stagewise never
                   predicts Prolif → fix is a no-op on stagewise
                   unless InvT trigger is added via extra_triggers_by_arch)
    invasive_tumor (InvT trigger):   -621                        ✗
    t_cells:       -94                                           ✗
    dcis_1:        -55                                           ✗
"""

SUPPORTED_ARCHS = ("flat", "e2e", "stagewise")


FIX_CONFIGS = {
    "invasive_tumor": {
        # Plan A: this fix discriminates among {InvT, Prolif, Stromal} — the same
        # training data covers BOTH "main says InvT" and "main says Prolif" cases.
        # Trigger is Prolif only by default. Stagewise effectively gets a no-op
        # from this fix because stagewise rarely predicts Prolif; if a stagewise
        # contribution is desired, add `extra_triggers_by_arch={"stagewise": ["Invasive_Tumor"]}`
        # AND tune fix_conf_threshold high enough to suppress the historical
        # InvT-trigger over-override (-621 on stagewise hard-override).
        "trigger": ["Prolif_Invasive_Tumor"],
        "fix_classes": ["Invasive_Tumor", "Prolif_Invasive_Tumor", "Stromal"],
        "enabled_for": list(SUPPORTED_ARCHS),
    },
    "t_cells": {
        # Per-trigger raw net (rescued - broken) is negative on every arch
        # (e2e -81, flat -15, stagewise -86). HOWEVER the empirical
        # cascade-macro-F1 sweep shows that DROPPING this fix HURTS macro F1
        # (stagewise: +1.42pp with → +0.79pp without; flat: +0.22pp →
        # +0.13pp). Reason: T_Cells fix sends broken samples to a HIGH-F1
        # large class (T_Cells itself, F1≈0.42) while rescued samples land
        # on LOW-F1 minorities (Mac1 / B_Cells / Endothelial, F1≈0.13).
        # Sample-weighted net is negative but class-weighted (macro F1)
        # contribution is positive. Keep enabled.
        "trigger": "T_Cells",
        "fix_classes": ["T_Cells", "Stromal", "Macrophages_1", "B_Cells", "Endothelial"],
        "enabled_for": list(SUPPORTED_ARCHS),
    },
    "dcis_2": {
        # Stagewise hard-override test: +383 (DCIS_2 F1 +10.48pp; stagewise
        # main DCIS_2 F1 was 0.59, biggest rescue room). e2e v4 hard-override
        # test: +19 (slim margin; focal version was net-positive, previous CE
        # round was negative). Flat enabled by analogy (DCIS_2 main F1 /
        # precision within 0.005 of e2e v4 → comparable rescue room).
        "trigger": "DCIS_2",
        "fix_classes": ["DCIS_2", "Invasive_Tumor", "Myoepi_ACTA2+", "DCIS_1"],
        "enabled_for": list(SUPPORTED_ARCHS),
    },
    "dcis_1": {
        # Per-trigger raw net is negative (e2e -59, flat -23, stagewise -60)
        # but the same macro-F1 paradox as t_cells applies: DROPPING this
        # fix HURTS the val cascade macro F1 (verified empirically by the
        # 5-fix vs 3-fix sweep on 2026-05-07). DCIS_1 fix sends broken
        # cells back into the high-F1 DCIS_1 class while rescued cells land
        # on lower-F1 Myoepi subtypes — class-weighted macro F1 contribution
        # is positive even though sample-weighted net is negative.
        # Keep enabled.
        "trigger": "DCIS_1",
        "fix_classes": ["DCIS_1", "DCIS_2", "Myoepi_ACTA2+", "Myoepi_KRT15+"],
        "enabled_for": list(SUPPORTED_ARCHS),
    },
    "myoepi_acta2": {
        # Hard-override was net-positive everywhere (flat +59, e2e v4 +46,
        # stagewise +116) — the safest fix in the bunch and unchanged by
        # the policy switch.
        "trigger": "Myoepi_ACTA2+",
        "fix_classes": [
            "Myoepi_ACTA2+", "DCIS_2", "DCIS_1", "Stromal",
            "Macrophages_1", "Endothelial",
        ],
        "enabled_for": list(SUPPORTED_ARCHS),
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
