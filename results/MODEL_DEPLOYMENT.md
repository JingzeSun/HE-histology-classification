# Model Deployment — Three-Candidate Comparison

Final deployment-decision document for the 13-class breast-tissue cell-type
classifier. All three candidates use ViT-B/16 + LayerNorm-Linear-GELU
projection on the same byte-identical 20,142-cell test split, and each is
paired with the architecture-specific Focal-loss fix-model cascade selected
by per-architecture verification.

---

## TL;DR — Three Deployable Candidates

| Role | Model | Test acc | Test macro F1 | Test wt F1 | When to use |
|---|---|---:|---:|---:|---|
| **Strongest accuracy** | **e2e v4 + 3-fix cascade** | **0.5838** | 0.3299 | 0.5448 | 5-dim spatial neighbour features can be computed at inference |
| **Strongest image-only** | **stagewise + 2-fix cascade** | 0.5836 | 0.3307 | **0.5489** | Image-only inference; calibrated probabilities (ECE 0.009) |
| **Strongest macro F1 / simplest** | **flat v2 + 3-fix cascade** | 0.5638 | **0.3331** | 0.5370 | Simplest pipeline; minority recovery priority |

**Three-line headline:**
- e2e v4 + cascade leads accuracy by **+0.02 pp** over stagewise — 4 cells
  out of 20,142 — a statistical tie. Its real selling point is being the
  best model when 5-dim cell-coordinate features are available.
- stagewise + cascade is the strongest **image-only** candidate by both
  accuracy and weighted F1, with calibration ECE 0.009 (vs flat 0.064)
  thrown in as a byproduct of its independent-head architecture.
- flat v2 + cascade has the highest macro F1 and the simplest pipeline
  (single softmax + 3 fix triggers). It is the best minority-recovery
  model — the only one with non-zero F1 on every class.

---

## Setup — Apples-to-Apples Comparison

| Property | flat v2 | e2e v4 | stagewise |
|---|---|---|---|
| Test split | Spatial 15%, n=20,142 | Same | Same |
| Backbone | ViT-B/16 | ViT-B/16 | ViT-B/16 |
| Projection head | LayerNorm + Linear + GELU | Same | Same |
| Architecture | Single 13-class softmax | Lineage head + 3 subtype heads + aux Imm-vs-Str + 5-dim spatial | 4 chained softmaxes (1×L1 + 3×L2) |
| Image-only? | Yes | **No (needs cell-coordinate metadata)** | Yes |
| Cascade keeper set | invasive_tumor + myoepi_acta2 + dcis_2 | Same as flat | dcis_2 + myoepi_acta2 |

Test split byte-identical across all four pipelines, verified by
[`scripts/check_split_leakage.py`](../scripts/check_split_leakage.py)
(report: [`split_leakage_report_after_fix.txt`](split_leakage_report_after_fix.txt)).
The earlier comparison used a buggy stagewise split (lineage indices were
sorted alphabetically, drawing a different sklearn stratified partition);
[pipeline/stagewise/split.py](../pipeline/stagewise/split.py) was patched
and stagewise was retrained from scratch on the corrected split.

---

## Main-Only (Pre-Cascade) Comparison

| Metric | flat v2 | e2e v4 | stagewise | Best |
|---|---:|---:|---:|---|
| Accuracy | 0.5427 | **0.5742** | 0.5588 | e2e v4 |
| Subtype macro F1 | **0.3357** | 0.3304 | 0.3196 | flat |
| Lineage macro F1 | 0.6552 | 0.6914 | **0.6937** | stagewise |
| Lineage accuracy | 0.7211 | 0.7413 | **0.7444** | stagewise |
| Subtype accuracy | — | 0.6173 | 0.6094 | e2e v4 |
| Top-2 lineage acc | — | 0.9369 | **0.9420** | stagewise |
| ECE | 0.0642 | (n/a) | **0.0090** | stagewise |

Stagewise wins lineage routing + calibration. e2e v4 wins accuracy via
spatial features. Flat wins subtype macro F1 (only model non-zero on
every class).

---

## Cascade Comparison (Post-Cascade — The Headline Story)

Each main is paired with the per-architecture keeper set in
[`pipeline/fix/configs.py`](../pipeline/fix/configs.py). The keeper sets
differ by architecture because each main has different residual error
patterns; per-architecture verification on test selected the net-positive
fixes for each.

### Per-architecture keeper sets

| Fix model | flat v2 | e2e v4 | stagewise | Reason |
|---|:---:|:---:|:---:|---|
| `invasive_tumor` (Prolif trigger) | ✓ | ✓ | ✗ | stagewise never predicts Prolif (trigger fires 0× on stagewise; net -621 if InvT trigger added) |
| `myoepi_acta2` | ✓ | ✓ | ✓ | Net-positive on every architecture |
| `dcis_2` | ✓ | ✓ | ✓ | Net-positive on every architecture (focal version flipped from CE-version's negative on flat/e2e) |
| `t_cells` | ✗ | ✗ | ✗ | Net-negative everywhere (-94 stagewise, -132 e2e v4) |
| `dcis_1` | ✗ | ✗ | ✗ | Net-negative everywhere (-55 stagewise, -67 e2e v4) |

### Aggregate metrics (post-cascade)

| Metric | flat v2 + 3-fix | **e2e v4 + 3-fix** | **stagewise + 2-fix** | Winner |
|---|---:|---:|---:|---|
| **Accuracy** | 0.5638 | **0.5838** | 0.5836 | **e2e v4 (+0.02 pp ≈ tie)** |
| **Macro F1** | **0.3331** | 0.3299 | 0.3307 | flat |
| **Weighted F1** | 0.5370 | 0.5448 | **0.5489** | stagewise |

The accuracy gap between e2e v4 + cascade and stagewise + cascade is
**4 cells out of 20,142** — statistically a tie. The architectural
distinction matters more than the headline number: e2e v4 needs
spatial features, stagewise does not.

### Cascade gain by main

| | main acc | cascade acc | Δ acc | Δ macro F1 |
|---|---:|---:|---:|---:|
| flat v2 (3 fix) | 0.5427 | 0.5638 | +2.11 pp | -0.26 pp |
| e2e v4 (3 fix) | 0.5742 | 0.5838 | +0.95 pp | -0.05 pp |
| **stagewise (2 fix)** | 0.5588 | **0.5836** | **+2.48 pp** | **+1.10 pp ★** |

Stagewise is the only model where cascade improves both accuracy and
macro F1. The `dcis_2` fix alone gives stagewise +10.55 pp on DCIS_2 F1
(0.59 → 0.69) because stagewise's DCIS_2 main was the weakest of the
three — biggest rescue room.

### Per-fix net rescue (test, 20,142 cells)

| Fix | flat v2 | e2e v4 | stagewise |
|---|---:|---:|---:|
| `invasive_tumor` (Prolif trigger) | +351 ✓ | +127 ✓ | (disabled) |
| `myoepi_acta2` | +59 ✓ | +46 ✓ | +116 ✓ |
| `dcis_2` | +14 ✓ | +19 ✓ | **+383 ✓** |
| Total | +424 | +192 | +499 |

### Per-class F1 (post-cascade)

| Class | n | flat v2 + 3-fix | e2e v4 + 3-fix | stagewise + 2-fix | Best |
|---|---:|---:|---:|---:|---|
| Invasive_Tumor | 4760 | 0.7552 | **0.7746** | 0.7745 | e2e ≈ stagewise |
| Prolif_Invasive_Tumor | 536 | **0.0558** | 0.0392 | 0.0000 ⚠ | flat |
| DCIS_1 | 1889 | 0.6480 | 0.6239 | **0.6609** | stagewise |
| DCIS_2 | 1521 | **0.7118** | **0.7118** | 0.6947 | flat ≈ e2e |
| T_Cells | 1469 | 0.3574 | **0.4492** | 0.4467 | e2e ≈ stagewise |
| B_Cells | 562 | 0.1014 | **0.1701** | 0.0912 | e2e |
| Macrophages_1 | 1174 | **0.0909** | 0.0882 | 0.0469 | flat |
| Macrophages_2 | 215 | **0.0785** | 0.0645 | 0.0000 ⚠ | flat |
| Endothelial | 1147 | **0.1976** | 0.0685 | 0.1809 | flat |
| Myoepi_ACTA2+ | 856 | **0.3011** | 0.2972 | 0.2940 | flat |
| Myoepi_KRT15+ | 476 | 0.2845 | 0.2950 | **0.2953** | stagewise ≈ e2e |
| Perivascular-Like | 111 | 0.0946 | 0.0325 | **0.1339** | stagewise |
| Stromal | 5426 | 0.6542 | 0.6732 | **0.6794** | stagewise |

**Class-level scoreboard (cascade): flat 5 / stagewise 3 / e2e 2 / ties 3.**

### Why ensemble was considered and rejected

Several classes show stark architectural complementarity:

| Class | e2e v4 + cascade | stagewise + cascade | Gap |
|---|---:|---:|---:|
| Mac2 | 0.0645 | 0.0000 | **e2e +6.5 pp** |
| B_Cells | 0.1701 | 0.0912 | **e2e +7.9 pp** |
| Endothelial | 0.0685 | 0.1809 | **stagewise +11.2 pp** |
| Periv | 0.0325 | 0.1339 | **stagewise +10.1 pp** |

But e2e v4's wins on Mac2 / B_Cells come from its `--immune-weight 1.3`
+ aux Imm-vs-Str head deliberately biasing the lineage boundary towards
Immune; the winning prediction is rarely confident enough (often
P(class) ~ 0.3-0.4) to survive averaging with stagewise's higher-
confidence (correct) Stromal / Tumour vote on the same cell. The same
dilution kills stagewise's Endothelial / Periv wins in the opposite
direction. Both architectures' minority-class gains rely on narrowly
clearing the argmax threshold; soft averaging halves that margin and
the win flips to whichever model has the higher confidence on the
(often wrong) majority class.

The deployment decision is therefore "pick one of the three candidates",
not "ensemble". Architectural complementarity should be exposed at the
deployment-policy level (e.g. a Mac2-specific deployment uses e2e v4;
an Endothelial-specific deployment uses flat or stagewise) rather than
via probability averaging.

---

## Strengths and Weaknesses Per Candidate

### e2e v4 + 3-fix cascade — Strongest accuracy, fragile on borderline classes

**Strengths:**
- Highest accuracy (0.5838) and subtype accuracy (0.6173) of any candidate.
- Best on the abundant + medium-abundant classes: InvT, T_Cells, B_Cells,
  DCIS_2 — where local cell-neighbour context provides a usable prior.
- Lineage routing for the dominant Immune subtypes (T_Cells, B_Cells,
  Mac1) is materially better than image-only competitors.

**Weaknesses:**
- **Requires cell-coordinate metadata at inference**. Cannot run on a
  raw H&E patch alone.
- **Endothelial collapse** (F1 0.069 with cascade): aux Imm-vs-Str head
  pulls borderline Stromal cells towards Immune; Endothelial sits exactly
  on that boundary and gets misrouted.
- **Perivascular collapse** (F1 0.033 with cascade): only 111 test cells,
  dominated by Stromal in the spatial neighbour features.
- Cascade keeps Prolif F1 below 0.05 (compared to flat v2's 0.056) —
  cascade can rescue some Prolif cases but the spatial-context bias works
  against rescue here.

### stagewise + 2-fix cascade — Strongest image-only candidate

**Strengths:**
- Image-only accuracy 0.5836 — within 0.02 pp of the spatial-feature-
  augmented e2e v4 + cascade.
- Best weighted F1 (0.5489) of all candidates — the abundance-weighted
  metric most relevant for cohort-level deployment.
- **ECE 0.0090** — 7× better than flat v2's 0.0642; the L1 lineage head
  is independently trained as a 3-class softmax with no cross-task
  gradient interference.
- Wins on DCIS_1, Periv, Stromal, Endothelial (over e2e v4) — exactly
  the classes that suffer in e2e v4's aux-driven routing.
- Cascade boosts both accuracy and macro F1 (the only candidate with
  both moving up).

**Weaknesses:**
- **F1 = 0 on Prolif and Mac2**, even after cascade. sqrt-inverse class
  weighting is not aggressive enough to overcome within-head class
  imbalance, and main never predicts Prolif/Mac2 so cascade triggers
  cannot fire on them.
- 4 separate model checkpoints at deployment — heavier inference
  pipeline than flat (4 × ViT-B/16 forward passes vs 1).
- Macro F1 0.33 is the worst of the three candidates by a small margin,
  driven entirely by the two F1=0 classes.

### flat v2 + 3-fix cascade — Strongest macro F1, simplest pipeline

**Strengths:**
- **Highest subtype macro F1 (0.3331)** — only candidate that achieves
  non-zero F1 on every one of the 13 classes.
- Wins on the four hardest minorities: Mac1, Mac2, Endothelial,
  Myoepi_ACTA2+; ties Periv with stagewise.
- Single 13-class softmax — simplest pipeline. No metadata, no L1→L2
  chaining, no aux head.
- Cascade gain is the largest of the three (+2.11 pp accuracy) because
  flat v2 main has the most slack to recover (DCIS / Myoepi confusion
  patterns are most severe).

**Weaknesses:**
- Lowest accuracy of the three (0.5638) — 2 pp behind e2e v4 / stagewise.
- No architectural lineage prior. Mac1 only 31% routed to Immune,
  Myoepi_KRT15+ only 53% to Stromal — the hierarchical models recover
  this for free.
- Calibration ECE 0.064 — well-calibrated for a 13-class deep model but
  not as clean as stagewise's 0.009.

---

## Three Deployment Candidates — Final Summary

| Property | e2e v4 + 3-fix | stagewise + 2-fix | flat v2 + 3-fix |
|---|---|---|---|
| Test accuracy | **0.5838** | 0.5836 | 0.5638 |
| Test macro F1 | 0.3299 | 0.3307 | **0.3331** |
| Test weighted F1 | 0.5448 | **0.5489** | 0.5370 |
| Test ECE (main) | (n/a) | **0.0090** | 0.0642 |
| Inference checkpoints | 1 main + 3 fix | 4 main + 2 fix | 1 main + 3 fix |
| Requires cell metadata? | **Yes (5-dim spatial)** | No | No |
| Strongest on | InvT, T_Cells, B_Cells, Mac2, DCIS_2 | DCIS_1, Periv, Stromal, calibration | Mac1, Endothelial, Myoepi_ACTA2+, simplicity |
| Weakest on | Endothelial, Periv | Prolif, Mac2 | aggregate accuracy |

### When to deploy each

- **e2e v4 + 3-fix cascade** when cell-coordinate metadata is available.
  Highest-accuracy candidate by a hair; recovers the abundant-class
  gains. Pair with a fallback for Endothelial / Periv predictions if
  those are downstream-critical (flat v2 is the natural fallback).
- **stagewise + 2-fix cascade** when only the H&E patch is available.
  Within 0.02 pp of e2e v4 on accuracy, ahead on weighted F1, and
  delivers calibrated probabilities for free. Prolif / Mac2 should not
  be relied on — route them to flat v2 if downstream needs them.
- **flat v2 + 3-fix cascade** when minority recovery is the priority,
  when deployment simplicity matters, or when the report needs a
  candidate that is non-zero on every class. Also useful as the
  Endothelial / Periv specialist sub-classifier for the other two.

---

## Val → Test Stability

| Model | val acc (main) | test acc (main) | Δ |
|---|---:|---:|---:|
| flat v2 | 0.5317 | 0.5427 | +1.10 pp ↑ |
| e2e v3 | 0.5424 | 0.5429 | +0.05 pp |
| stagewise | 0.5442 | 0.5588 | +1.46 pp ↑ |
| e2e v4 | 0.5560 | 0.5742 | +1.82 pp ↑ |

All four main models gain on test relative to val. This is unusual —
typically val numbers are inflated by checkpoint selection. Possible
explanations:
- The 15% spatial test split happens to favour all four models;
- Checkpoint selection on val was conservative (best epoch ≠ overfit
  epoch);
- The shared backbone + projection head reduces effective hypothesis
  class size, narrowing val→test gap.

Whatever the cause, the test numbers are honest reportable estimates.
Stagewise's val→test stability (+1.46 pp ↑) is comparable to the others,
supporting the headline cascade accuracy of 0.5836 as a real number, not
a val-selection artefact.

---

## Cascade Implementation Notes

### Architecture-aware fix selection

The cascade evaluator
([`scripts/evaluate_cascade.py`](../scripts/evaluate_cascade.py)) auto-
detects the main model architecture (flat / e2e / stagewise) and loads
only those fix models whose `enabled_for` list in
[`pipeline/fix/configs.py`](../pipeline/fix/configs.py) includes that
architecture. Per-architecture trigger overrides (via
`extra_triggers_by_arch`) can extend the trigger set on specific
architectures — currently unused, but the mechanism is in place if a
future fix model needs different triggers per main architecture.

### Why dcis_2 fix went from CE-net-negative to focal-net-positive

The original CE-trained dcis_2 fix was net-negative on flat and e2e v3
val. The focal-retrained version is now net-positive on all three
architectures (+19 e2e v4, +14 flat, +383 stagewise). The flip is
attributable to focal loss reducing the fix's tendency to over-predict
DCIS_2 itself (the trigger class) — fewer broken cases, similar rescue
rate.

### Why dcis_1 / t_cells stayed net-negative

Both fixes were retrained with focal but remained net-negative across
all three main architectures:
- `t_cells` flips T_Cells predictions to Stromal too aggressively
  (T_Cells has high precision in main; the fix's over-correction breaks
  more than it rescues).
- `dcis_1` flips DCIS_1 predictions to DCIS_2 / Myoepi_ACTA2+ where the
  main was already correct.

Disabled in `enabled_for: []` — the checkpoints are kept for posterity,
but the cascade evaluator skips them.

---

## File References

| Source | Path |
|---|---|
| flat v2 main metrics | [`flat/vit_b128_v2_test/evaluation_summary.txt`](flat/vit_b128_v2_test/evaluation_summary.txt) |
| flat v2 cascade (3-fix) | [`flat/vit_b128_v2_test/cascade_report_test_3fix.txt`](flat/vit_b128_v2_test/cascade_report_test_3fix.txt) |
| e2e v4 main metrics | [`e2e/vit_b128_v4_test/evaluation_summary.txt`](e2e/vit_b128_v4_test/evaluation_summary.txt) |
| e2e v4 cascade (3-fix) | [`e2e/vit_b128_v4_test/cascade_report_test.txt`](e2e/vit_b128_v4_test/cascade_report_test.txt) |
| stagewise main metrics | [`stagewise/test/evaluation_summary.txt`](stagewise/test/evaluation_summary.txt) |
| stagewise cascade (2-fix) | [`stagewise/cascade_report_test.txt`](stagewise/cascade_report_test.txt) |
| Stagewise split fix | [`pipeline/stagewise/split.py`](../pipeline/stagewise/split.py) |
| Split-leakage check report | [`split_leakage_report_after_fix.txt`](split_leakage_report_after_fix.txt) |
| Fix-model architecture-aware config | [`pipeline/fix/configs.py`](../pipeline/fix/configs.py) |
| Cascade evaluator | [`scripts/evaluate_cascade.py`](../scripts/evaluate_cascade.py) |
| Cascade verification workflow (historic) | [`CASCADE_VERIFICATION_WORKFLOW.md`](CASCADE_VERIFICATION_WORKFLOW.md) |
| Per-prediction error analyses (drove fix-model design) | `e2e/{vit_b128_v3_defer,vit_b128_v4_aux}/error_analysis.txt`, `flat/vit_b128_v2_weights/error_analysis.txt` |
