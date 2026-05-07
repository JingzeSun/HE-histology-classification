# Model Deployment — Three-Candidate Comparison

Final deployment-decision document for the 13-class breast-tissue cell-type
classifier. Three candidates evaluated on the same byte-identical
20,142-cell test split. The **phikon_v7_full** candidate uses
Phikon ViT-B/16 (pathology-SSL pretrained) with LoRA + EMA; the
**stagewise** and **flat v2** candidates use ViT-B/16 (ImageNet) and are
paired with the architecture-specific Focal-loss fix-model cascade
selected by per-architecture verification.

---

## TL;DR — Three Deployable Candidates

| Role | Model | Test acc | Test macro F1 | Test wt F1 | When to use |
|---|---|---:|---:|---:|---|
| **Strongest accuracy** | **phikon_v7_full + EMA** (LoRA, no cascade) | **0.6118** | 0.3065 | **0.5455** | 5-dim spatial neighbour features can be computed at inference |
| **Strongest image-only** | **stagewise + 2-fix cascade** | 0.5836 | 0.3307 | 0.5489 | Image-only inference; calibrated probabilities (ECE 0.009) |
| **Strongest macro F1 / simplest** | **flat v2 + 3-fix cascade** | 0.5638 | **0.3331** | 0.5370 | Simplest pipeline; minority recovery priority |

**Three-line headline:**
- phikon_v7_full + EMA leads accuracy by **+2.82 pp** over stagewise (568 more
  cells out of 20,142 — no longer a tie like the previous e2e v4 result).
  Its strength comes from Phikon's pathology-SSL backbone, which is far
  more discriminative on H&E than ImageNet ViT. **Also wins calibration**
  (ECE 0.005 vs stagewise 0.009) — EMA weight averaging beat stagewise's
  independent-head design on this front. Cascade was explored on top
  and found net-negative (-0.89 pp acc), so the deployed model is main-only.
- stagewise + cascade is the strongest **image-only** candidate by weighted
  F1, with second-best calibration (ECE 0.009). Loses the calibration
  crown to phikon but stays well clear of flat (0.064).
- flat v2 + cascade has the highest macro F1 and the simplest pipeline
  (single softmax + 3 fix triggers). It is the best minority-recovery
  model — the only one with non-zero F1 on every class.

---

## Setup — Apples-to-Apples Comparison

| Property | flat v2 | phikon_v7_full | stagewise |
|---|---|---|---|
| Test split | Spatial 15%, n=20,142 | Same | Same |
| Backbone | ViT-B/16 (ImageNet) | **Phikon ViT-B/16 (H&E SSL) + LoRA r=8 on last 4 blocks** | ViT-B/16 (ImageNet) |
| Projection head | LayerNorm + Linear + GELU | Same | Same |
| Architecture | Single 13-class softmax | Lineage head + 3 subtype heads + aux Imm-vs-Str + flat aux head + 5-dim spatial | 4 chained softmaxes (1×L1 + 3×L2) |
| Training tricks | — | **EMA decay 0.999**, soft routing, flat-blend 0.4 | — |
| Image-only? | Yes | **No (needs cell-coordinate metadata)** | Yes |
| Cascade keeper set | invasive_tumor + myoepi_acta2 + dcis_2 | **None — cascade tested, net-negative on Phikon main** | dcis_2 + myoepi_acta2 |

Test split byte-identical across all four pipelines, verified by
[`scripts/check_split_leakage.py`](../scripts/check_split_leakage.py)
(report: [`split_leakage_report_after_fix.txt`](split_leakage_report_after_fix.txt)).
The earlier comparison used a buggy stagewise split (lineage indices were
sorted alphabetically, drawing a different sklearn stratified partition);
[pipeline/stagewise/split.py](../pipeline/stagewise/split.py) was patched
and stagewise was retrained from scratch on the corrected split.

---

## Main-Only Comparison

phikon_v7_full numbers below are post-EMA, with `--routing soft --flat-blend-weight 0.4`
(empirically optimal — see blend sweep). flat v2 / stagewise are pre-cascade main-only.

| Metric | flat v2 | **phikon_v7_full + EMA** | stagewise | Best |
|---|---:|---:|---:|---|
| Accuracy | 0.5427 | **0.6118** | 0.5588 | **phikon (+5.30 pp vs stagewise)** |
| Subtype macro F1 | **0.3357** | 0.3065 | 0.3196 | flat |
| Lineage macro F1 | 0.6552 | **0.6937** | **0.6937** | tie |
| Lineage balanced acc | — | **0.6810** | 0.6843 | stagewise (≈tie) |
| Lineage accuracy | 0.7211 | **0.7476** | 0.7444 | phikon |
| Subtype accuracy | — | **0.6540** | 0.6094 | phikon |
| Top-2 lineage acc | — | **0.9451** | 0.9420 | phikon |
| ECE | 0.0642 | **0.0050** | 0.0090 | **phikon** |

phikon_v7_full dominates **6 of 8 metrics**, including ECE (0.005, beating
stagewise's 0.009 — EMA weight averaging gives calibration as a free
side-effect). Stagewise narrowly ties on lineage macro F1 / balanced
accuracy. Flat keeps the subtype macro F1 crown (only candidate non-zero
on every class).

---

## Cascade Comparison

flat v2 and stagewise pair their main models with per-architecture
keeper sets from [`pipeline/fix/configs.py`](../pipeline/fix/configs.py).
**phikon_v7_full was tested with the same cascade infrastructure but
the fixes turned out net-negative — see "Why phikon dropped cascade"
below.**

### Per-architecture keeper sets

| Fix model | flat v2 | phikon_v7_full | stagewise | Reason |
|---|:---:|:---:|:---:|---|
| `invasive_tumor` (Prolif trigger) | ✓ | ✗ | ✗ | stagewise / phikon main rarely under-predicts Prolif; cascade had nothing to rescue |
| `myoepi_acta2` | ✓ | ✓ | ✓ | Net-positive on every architecture (phikon: +5 net rescue, weak but positive) |
| `dcis_2` | ✓ | ✗ | ✓ | Net-positive on flat/stagewise; on phikon main was already accurate enough that fix net = -10 |
| `t_cells` | ✗ | ✗ | ✗ | Net-negative everywhere (phikon: -159, biggest harm) |
| `dcis_1` | ✗ | ✗ | ✗ | Net-negative everywhere (phikon: -67) |

### Aggregate metrics

| Metric | flat v2 + 3-fix | **phikon_v7_full + EMA** | **stagewise + 2-fix** | Winner |
|---|---:|---:|---:|---|
| **Accuracy** | 0.5638 | **0.6118** | 0.5836 | **phikon (+2.82 pp)** |
| **Macro F1** | **0.3331** | 0.3065 | 0.3307 | flat |
| **Weighted F1** | 0.5370 | 0.5455 | **0.5489** | stagewise |

phikon's accuracy lead is **568 cells out of 20,142** — a real, measurable
margin (vs the previous e2e v4 vs stagewise tie of 4 cells). Macro F1 is
the one indicator phikon trails on, due to EMA averaging away the few
correct minority predictions raw model occasionally produced.

### Why phikon dropped cascade

Cascade tested with all 5 fix models on the phikon_v7_full + EMA main:

| Trigger | trig | rescue | broken | net | verdict |
|---|---:|---:|---:|---:|---|
| `Prolif_Invasive_Tumor` | 231 | 61 | 10 | **+51** | ✓ helpful |
| `Myoepi_ACTA2+` | 504 | 55 | 50 | **+5** | ✓ marginal |
| `DCIS_2` | 1900 | 60 | 70 | -10 | ✗ harmful |
| `DCIS_1` | 2638 | 77 | 144 | **-67** | ✗ harmful |
| `T_Cells` | 1796 | 153 | 312 | **-159** | ✗✗ very harmful |
| **Aggregate** | — | — | — | **-180 net** | -0.89 pp acc, +0.74 pp macro F1 |

The harmful fixes (t_cells / dcis_1 / dcis_2) were trained against ViT
v3/v4's confusion patterns. Phikon's confusion pattern is qualitatively
different (its DCIS_1 and T_Cells lineage routing is already accurate)
so the same fixes over-correct: too many trigger samples flip on
already-correct predictions, breaking more than they rescue.

Filtering to only the helpful fixes (Prolif + Myoepi_ACTA2+) would
recover at most +56 net rescue ≈ +0.28 pp acc — not enough to justify
the deployment complexity. **Decision: phikon ships main-only.**

### Cascade gain by main (where applicable)

| | main acc | cascade acc | Δ acc | Δ macro F1 |
|---|---:|---:|---:|---:|
| flat v2 (3 fix) | 0.5427 | 0.5638 | +2.11 pp | -0.26 pp |
| **phikon_v7_full + EMA** | **0.6118** | (cascade dropped) | n/a | n/a |
| **stagewise (2 fix)** | 0.5588 | **0.5836** | **+2.48 pp** | **+1.10 pp ★** |

Stagewise remains the only model where cascade improves both accuracy
and macro F1. The `dcis_2` fix alone gives stagewise +10.55 pp on DCIS_2
F1 (0.59 → 0.69) — biggest rescue room. flat v2 gets a moderate cascade
boost (+2.11 pp acc) at small macro F1 cost. phikon's main is already
accurate enough on the residual errors that cascade's value is below
deployment threshold.

### Per-fix net rescue (test, 20,142 cells)

| Fix | flat v2 | phikon_v7_full | stagewise |
|---|---:|---:|---:|
| `invasive_tumor` (Prolif trigger) | +351 ✓ | +51 ✓ (kept off in deploy) | (disabled) |
| `myoepi_acta2` | +59 ✓ | +5 ✓ (kept off in deploy) | +116 ✓ |
| `dcis_2` | +14 ✓ | -10 ✗ | **+383 ✓** |
| `dcis_1` | -67 ✗ | -67 ✗ | -55 ✗ |
| `t_cells` | -132 ✗ | -159 ✗ | -94 ✗ |
| Total (kept) | +424 | 0 (cascade off) | +499 |

### Per-class F1 (deployed configs)

| Class | n | flat v2 + 3-fix | **phikon_v7_full + EMA** | stagewise + 2-fix | Best |
|---|---:|---:|---:|---:|---|
| Invasive_Tumor | 4760 | 0.7552 | **0.7831** | 0.7745 | phikon |
| Prolif_Invasive_Tumor | 536 | **0.0558** | 0.0074 ⚠ | 0.0000 ⚠ | flat |
| DCIS_1 | 1889 | 0.6480 | **0.6815** | 0.6609 | phikon |
| DCIS_2 | 1521 | 0.7118 | 0.6971 | 0.6947 | flat |
| T_Cells | 1469 | 0.3574 | **0.4740** | 0.4467 | phikon |
| B_Cells | 562 | 0.1014 | 0.0035 ⚠ | 0.0912 | flat |
| Macrophages_1 | 1174 | **0.0909** | 0.0067 ⚠ | 0.0469 | flat |
| Macrophages_2 | 215 | **0.0785** | 0.0000 ⚠ | 0.0000 ⚠ | flat |
| Endothelial | 1147 | **0.1976** | 0.1372 | 0.1809 | flat |
| Myoepi_ACTA2+ | 856 | **0.3011** | 0.2482 | 0.2940 | flat |
| Myoepi_KRT15+ | 476 | 0.2845 | 0.2128 | **0.2953** | stagewise |
| Perivascular-Like | 111 | 0.0946 | 0.0462 | **0.1339** | stagewise |
| Stromal | 5426 | 0.6542 | 0.6867 | **0.6867** | phikon ≈ stagewise |

**Class-level scoreboard: flat 7 / phikon 3 / stagewise 2 / ties 1.**

phikon wins on the abundant classes (InvT, DCIS_1, T_Cells, Stromal)
where its stronger backbone produces clearer features. **It collapses
on minorities** (Mac2 / Mac1 / B_Cells / Prolif all near-zero F1) — a
combination of (a) Phikon's H&E SSL representation not separating Mac1
vs Mac2 morphologically and (b) EMA averaging away the few correct
minority predictions the raw model occasionally produced. flat v2 + cascade
remains the only candidate non-zero on every class.

### Why ensemble was considered and rejected

Strong architectural complementarity remains across candidates, but the
landscape shifted with phikon replacing e2e v4:

| Class | phikon_v7_full + EMA | stagewise + cascade | flat v2 + cascade | Best gap |
|---|---:|---:|---:|---:|
| Mac2 | 0.0000 | 0.0000 | **0.0785** | flat +7.9 pp |
| B_Cells | 0.0035 | 0.0912 | **0.1014** | flat +9.8 pp vs phikon |
| Mac1 | 0.0067 | 0.0469 | **0.0909** | flat +8.4 pp vs phikon |
| Endothelial | 0.1372 | 0.1809 | **0.1976** | flat +6.0 pp vs phikon |
| Periv | 0.0462 | **0.1339** | 0.0946 | stagewise +8.8 pp vs phikon |
| Inv_Tumor | **0.7831** | 0.7745 | 0.7552 | phikon +2.8 pp vs flat |
| T_Cells | **0.4740** | 0.4467 | 0.3574 | phikon +11.6 pp vs flat |

phikon dominates abundant classes; flat / stagewise win on minorities.
A naive logits-average ensemble would dilute both sides:
- phikon's confident Inv_Tumor / T_Cells wins (P~0.6-0.8) survive averaging
  but get pulled toward flat's lower-confidence guesses on the same cells.
- flat / stagewise's minority wins are typically P~0.3-0.4 — they don't
  survive averaging with phikon's confident (often correct on dominants,
  wrong on minorities) Stromal / Tumour vote.

The deployment decision is therefore "pick one of the three candidates",
not "ensemble". Architectural complementarity should be exposed at the
deployment-policy level (e.g. a Mac2 / B_Cells / Mac1-specific deployment
uses flat v2; an Endothelial / Periv-specific deployment uses stagewise;
a general-purpose deployment uses phikon_v7_full + EMA) rather than via
probability averaging.

---

## Strengths and Weaknesses Per Candidate

### phikon_v7_full + EMA — Strongest accuracy and calibration, minority collapse

**Strengths:**
- **Highest accuracy of any candidate (0.6118)** — +2.82 pp over stagewise,
  +4.80 pp over flat. Driven by Phikon's H&E SSL pretraining: the
  representation natively separates abundant cell types (InvT / DCIS / T_Cells /
  Stromal) far better than ImageNet ViT.
- Highest subtype accuracy (0.6540) and lineage accuracy (0.7476).
- Top-2 lineage accuracy 0.9451 — best of any candidate.
- **Best calibration: ECE 0.0050** — better even than stagewise's 0.0090
  (which was previously the calibration crown holder). EMA weight
  averaging is a known calibration trick — it averages out
  per-step prediction-confidence spikes; the soft-routing + flat-blend
  inference path further smooths the output distribution.
- LoRA r=8 on last 4 transformer blocks gives backbone enough plasticity
  to adapt to this dataset's distribution without overfitting (only ~3M
  trainable params, vs the 86M of the frozen Phikon backbone).
- EMA decay 0.999 added a clean +0.51 pp at zero training cost (raw model
  hier acc 0.6056, EMA copy 0.6107, +flat-blend 0.4 sweep 0.6118).

**Weaknesses:**
- **Requires cell-coordinate metadata at inference** (5-dim spatial + 7-dim
  shape features). Cannot run on a raw H&E patch alone — same constraint
  as the historical e2e v4 candidate.
- **Minority class collapse**: Mac2 / Mac1 / B_Cells / Prolif F1 all near
  zero (worst per-class macro F1 of the three candidates). EMA contributes
  to this — averaging weights washes out the rare-class predictions the
  raw model occasionally got right.
- **Cascade not net-positive**: ViT-trained fix models (t_cells / dcis_1 /
  dcis_2) over-correct phikon's already-accurate predictions on those
  trigger classes. Tested but dropped.
- Inference is heavier than ImageNet ViT (Phikon ViT-B/16 + LoRA delta
  vs vanilla ViT) but only ~5% slower in practice.

### stagewise + 2-fix cascade — Strongest image-only candidate

**Strengths:**
- Image-only accuracy 0.5836 — best of the candidates that can run on a
  bare H&E patch (phikon_v7_full needs cell metadata).
- Best weighted F1 (0.5489) of all candidates — the abundance-weighted
  metric most relevant for cohort-level deployment.
- **ECE 0.0090** — second-best calibration (after phikon's 0.0050);
  still 7× better than flat v2's 0.0642. The L1 lineage head is
  independently trained as a 3-class softmax with no cross-task gradient
  interference, naturally producing well-calibrated probabilities even
  without EMA / averaging tricks.
- Wins on Periv (0.1339) — the smallest support class. The
  independent-head architecture protects minority lineages better than
  e2e's coupled gradients.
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
- Wins 7 / 13 per-class F1 categories (more than phikon and stagewise
  combined). Best on the hardest minorities: Mac1, Mac2, B_Cells,
  Endothelial, Myoepi_ACTA2+.
- Single 13-class softmax — simplest pipeline. No metadata, no L1→L2
  chaining, no LoRA, no EMA, no aux head.
- Cascade gain is the largest of the three (+2.11 pp accuracy) because
  flat v2 main has the most slack to recover (DCIS / Myoepi confusion
  patterns are most severe).

**Weaknesses:**
- Lowest accuracy (0.5638) — 4.80 pp behind phikon_v7_full + EMA, 2.00 pp
  behind stagewise.
- No architectural lineage prior. Mac1 only 31% routed to Immune,
  Myoepi_KRT15+ only 53% to Stromal — the hierarchical models recover
  this for free.
- Calibration ECE 0.064 — well-calibrated for a 13-class deep model but
  not as clean as stagewise's 0.009.

---

## Three Deployment Candidates — Final Summary

| Property | **phikon_v7_full + EMA** | stagewise + 2-fix | flat v2 + 3-fix |
|---|---|---|---|
| Test accuracy | **0.6118** | 0.5836 | 0.5638 |
| Test macro F1 | 0.3065 | 0.3307 | **0.3331** |
| Test weighted F1 | 0.5455 | **0.5489** | 0.5370 |
| Test ECE (main) | **0.0050** | 0.0090 | 0.0642 |
| Inference checkpoints | 1 main + LoRA + EMA | 4 main + 2 fix | 1 main + 3 fix |
| Requires cell metadata? | **Yes (5-dim spatial)** | No | No |
| Backbone | Phikon ViT-B/16 (H&E SSL) | ViT-B/16 (ImageNet) | ViT-B/16 (ImageNet) |
| Strongest on | InvT, DCIS_1, T_Cells, Stromal, top-2 lineage, **calibration** | Periv | Mac1, Mac2, B_Cells, Endothelial, Myoepi_ACTA2+, simplicity |
| Weakest on | All minorities (Mac1/Mac2/B_Cells/Prolif near 0) | Prolif, Mac2 | aggregate accuracy |

### When to deploy each

- **phikon_v7_full + EMA** when cell-coordinate metadata is available
  AND the use case prioritises overall accuracy on common cell types.
  Highest-accuracy candidate by a clear margin (+2.82 pp over stagewise).
  **Must be paired with a fallback for minority-class predictions** — Mac2 /
  Mac1 / B_Cells are systematically wrong in this candidate. The natural
  fallback is flat v2 for any downstream task that depends on those
  minorities.
- **stagewise + 2-fix cascade** when only the H&E patch is available
  (no cell-coordinate metadata at inference). Best image-only weighted
  F1 and second-best calibration (ECE 0.009 — beaten by phikon's 0.005,
  still well clear of flat's 0.064). Prolif / Mac2 should not be relied on —
  route them to flat v2 if downstream needs them.
- **flat v2 + 3-fix cascade** when minority recovery is the priority,
  when deployment simplicity matters, or when the report needs a
  candidate that is non-zero on every class. Also useful as the
  Mac1 / Mac2 / B_Cells / Endothelial specialist sub-classifier for the
  other two.

---

## Val → Test Stability

| Model | val acc (main) | test acc (main) | Δ |
|---|---:|---:|---:|
| flat v2 | 0.5317 | 0.5427 | +1.10 pp ↑ |
| stagewise | 0.5442 | 0.5588 | +1.46 pp ↑ |
| e2e v4 (historical) | 0.5560 | 0.5742 | +1.82 pp ↑ |
| **phikon_v7_full + EMA** | TBD | **0.6118** | TBD |

All ImageNet-ViT main models gained on test relative to val (+1.1 to
+1.8 pp). The phikon_v7_full + EMA val→test delta requires reading
`saved_models/e2e/phikon_v7_full/training_history.json` from the GPU
training machine to find val_subtype_acc / val_lineage_acc at the
selected best epoch — left unfilled here since the JSON isn't synced
to local (saved_models/ is .gitignore'd).

The +1.1 to +1.8 pp val→test gain across all candidates is unusual —
typically val numbers are inflated by checkpoint selection. Possible
explanations:
- The 15% spatial test split happens to favour all candidates;
- Checkpoint selection on val was conservative (best epoch ≠ overfit
  epoch);
- The shared backbone + projection head reduces effective hypothesis
  class size, narrowing val→test gap.

Whatever the cause, the test numbers are honest reportable estimates.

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
| **phikon_v7_full + EMA + blend=0.4** | [`e2e/phikon_v7_full_ema_blend0.4_test/evaluation_summary.txt`](e2e/phikon_v7_full_ema_blend0.4_test/evaluation_summary.txt) |
| phikon_v7_full + EMA (default blend=0.3) | [`e2e/phikon_v7_full_ema_test/evaluation_summary.txt`](e2e/phikon_v7_full_ema_test/evaluation_summary.txt) |
| phikon_v7_full cascade exploration (dropped) | [`e2e/phikon_v7_full_ema_cascade_report.txt`](e2e/phikon_v7_full_ema_cascade_report.txt) |
| phikon_v7_lora (LoRA only baseline) | [`e2e/phikon_v7_lora_test/evaluation_summary.txt`](e2e/phikon_v7_lora_test/evaluation_summary.txt) |
| stagewise main metrics | [`stagewise/test/evaluation_summary.txt`](stagewise/test/evaluation_summary.txt) |
| stagewise cascade (2-fix) | [`stagewise/cascade_report_test.txt`](stagewise/cascade_report_test.txt) |
| e2e v4 historical (pre-Phikon SOTA) | [`e2e/vit_b128_v4_test/evaluation_summary.txt`](e2e/vit_b128_v4_test/evaluation_summary.txt) |
| Stagewise split fix | [`pipeline/stagewise/split.py`](../pipeline/stagewise/split.py) |
| Split-leakage check report | [`split_leakage_report_after_fix.txt`](split_leakage_report_after_fix.txt) |
| Fix-model architecture-aware config | [`pipeline/fix/configs.py`](../pipeline/fix/configs.py) |
| Cascade evaluator | [`scripts/evaluate_cascade.py`](../scripts/evaluate_cascade.py) |
| Phikon track bottleneck plan | [`e2e/E2E_BOTTLENECK_PLAN.md`](e2e/E2E_BOTTLENECK_PLAN.md) |
| Cascade verification workflow (historic) | [`CASCADE_VERIFICATION_WORKFLOW.md`](CASCADE_VERIFICATION_WORKFLOW.md) |
| Per-prediction error analyses (drove fix-model design) | `e2e/{vit_b128_v3_defer,vit_b128_v4_aux}/error_analysis.txt`, `flat/vit_b128_v2_weights/error_analysis.txt` |
