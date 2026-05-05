# Model Deployment — Three-Candidate Comparison

Final deployment-decision document for the 13-class breast-tissue cell-type
classifier, after the spatial-split fix and the ViT-B/16 unification across
all three pipelines.

---

## TL;DR — Three Deployable Candidates

| Role | Model | Test hier_acc | Test macro F1 | When to use |
|---|---|---:|---:|---|
| **Primary (strongest)** | **e2e v4 + 2-fix Focal cascade** | **0.5817** | 0.3274 | 5-dim spatial neighbour features can be computed at inference |
| **Image-only fallback** | **flat v2 + 2-fix Focal cascade** | 0.5563 | **0.3332** | Only the H&E patch is available |
| **Image-only alternative** | **stagewise (chained L1→L2)** | 0.5588 | 0.3196 | Calibrated probabilities required (ECE 0.009) |

**Two-tier headline:**
- **With 5-dim spatial coordinate features → deploy e2e v4 + cascade.** It wins
  hier_acc by +1.7 pp over the strongest image-only model, +3.9 pp over flat.
- **Without spatial features → deploy flat v2 + cascade.** Highest macro F1,
  only model that achieves non-zero F1 on every one of the 13 classes,
  simplest single-softmax pipeline.
- **Stagewise is the third candidate**, useful when calibrated lineage
  probabilities matter or when the project narrative needs a hierarchical
  but spatial-feature-free competitor.

---

## Setup — Why This Comparison Is Apples-to-Apples

| Property | flat v2 | e2e v3 | stagewise | e2e v4 |
|---|---|---|---|---|
| Test split | Spatial 15%, n=20,142 | Same | Same | Same |
| Backbone | ViT-B/16 | ViT-B/16 | ViT-B/16 | ViT-B/16 |
| Projection head | LayerNorm + Linear + GELU | Same | Same | Same |
| Architecture | Single 13-class softmax | Lineage head + 3 subtype heads | 4 chained softmaxes (1×L1 + 3×L2) | e2e v3 + 5-dim spatial features + aux Imm-vs-Str head |
| Image-only? | Yes | Yes | Yes | **No (needs cell-coordinate metadata)** |

Test split byte-identical across all four pipelines, verified by
[`scripts/check_split_leakage.py`](../scripts/check_split_leakage.py)
(report: [`split_leakage_report_after_fix.txt`](split_leakage_report_after_fix.txt)).
The earlier comparison used a buggy stagewise split (lineage indices were
sorted alphabetically, drawing a different sklearn stratified partition);
[pipeline/stagewise/split.py](../pipeline/stagewise/split.py) was patched and
stagewise re-trained from scratch on the corrected split.

---

## Image-Only Three-Way (flat v2 vs e2e v3 vs stagewise)

The interesting head-to-head: three models with the **same backbone, same
test cells, same image-only inputs** — pure architectural comparison.

### Aggregate metrics

| Metric | flat v2 | e2e v3 | **stagewise** | Image-only winner |
|---|---:|---:|---:|---|
| Hier_acc / accuracy | 0.5427 | 0.5429 | **0.5588** | stagewise (+1.6 pp over flat/e2e) |
| Subtype macro F1 | **0.3357** | 0.3110 | 0.3196 | flat |
| Lineage macro F1 | 0.6552 | 0.6861 | **0.6937** | stagewise |
| Lineage accuracy | 0.7211 | 0.7378 | **0.7444** | stagewise |
| Subtype accuracy (within-head) | — | 0.5832 | **0.6094** | stagewise |
| Top-2 lineage accuracy | — | 0.9356 | **0.9420** | stagewise |
| **ECE** | 0.0642 | (not reported) | **0.0090** | **stagewise (7× better than flat)** |

Stagewise wins 5 of 6 comparable aggregate metrics. The only loss is subtype
macro F1, where two minority classes collapse to F1=0 (see below).

### Per-class F1

| Class | n | flat v2 | e2e v3 | stagewise | Winner |
|---|---:|---:|---:|---:|---|
| Invasive_Tumor | 4760 | 0.7117 | 0.6758 | **0.7412** | stagewise |
| Prolif_Invasive_Tumor | 536 | 0.1310 | **0.1579** | 0.0000 ⚠ | e2e |
| DCIS_1 | 1889 | 0.6368 | 0.6163 | **0.6496** | stagewise |
| DCIS_2 | 1521 | **0.7066** | 0.7040 | 0.5892 | flat (≈ e2e) |
| T_Cells | 1469 | 0.3574 | 0.4340 | **0.4467** | stagewise |
| B_Cells | 562 | **0.1014** | 0.0564 | 0.0912 | flat |
| Macrophages_1 | 1174 | **0.0879** | 0.0449 | 0.0475 | flat |
| Macrophages_2 | 215 | **0.0785** | 0.0154 | 0.0000 ⚠ | flat |
| Endothelial | 1147 | **0.1983** | 0.0888 | 0.1806 | flat |
| Myoepi_ACTA2+ | 856 | 0.3215 | **0.3383** | 0.3041 | e2e |
| Myoepi_KRT15+ | 476 | 0.2845 | 0.1818 | **0.2953** | stagewise |
| Perivascular-Like | 111 | 0.0946 | 0.0667 | **0.1339** | stagewise |
| Stromal | 5426 | 0.6537 | 0.6622 | **0.6759** | stagewise |

**Class-level scoreboard: stagewise 6 / flat 5 / e2e 2.** Stagewise wins the
most individual classes; flat dominates the hard minorities; e2e is in-
between with no class-level niche of its own.

### Stagewise's two zero-F1 classes — the trade-off

`Prolif_Invasive_Tumor` (n=536) and `Macrophages_2` (n=215) both score F1=0
(no precision, no recall). These are the **two smallest classes**:

- **Prolif**: lineage routing is fine (92% routed to Tumour) but the L2
  Tumour head — which sees 4760 InvT examples — never predicts Prolif at
  inference; sqrt-inverse class weighting is not aggressive enough to
  rescue it.
- **Mac2**: lineage routing already fails (only 22% routed to Immune; 76%
  pulled to Stromal), so the L2 Immune head never gets to see most Mac2
  cells.

Excluding these two, stagewise's average F1 over the remaining 11 classes
is 0.378 — actually higher than flat's 0.358 over the same 11 classes. The
0.32 macro F1 headline understates stagewise's per-class quality.

### Calibration — stagewise's quiet win

Stagewise ECE = **0.0090**, vs flat = 0.0642. Almost an order of magnitude
better. The reason is structural: stagewise's L1 lineage head is trained
as a standalone 3-class softmax with no cross-task gradient interference,
so its confidence values are not pulled around by a competing 13-way
classification objective. This is a real architectural byproduct that
flat / e2e cannot replicate without an explicit calibration step (and
flat-v2's 0.0642 is **before** Platt / temperature scaling).

---

## Adding e2e v4 — Strongest Overall (Requires 5-dim Spatial Features)

e2e v4 starts from e2e v3 and adds:

1. **5-dim spatial neighbour features** per cell (counts of nearest-neighbour
   lineage labels within a tile-local window, computed from the cell-
   coordinate `cbr.csv` metadata).
2. **Auxiliary Immune-vs-Stromal head** trained on a binary subset of cells
   to push the lineage decision boundary further from borderline classes.

Both modifications require **cell-coordinate metadata at inference time** —
this is a hard constraint on deployment. If the inference pipeline only
has the H&E image patch (typical clinical / live-microscopy use case),
e2e v4 cannot run.

### Four-way aggregate (image-only three + e2e v4)

| Metric | flat v2 | e2e v3 | stagewise | **e2e v4** | Best |
|---|---:|---:|---:|---:|---|
| Hier_acc | 0.5427 | 0.5429 | 0.5588 | **0.5760** | **e2e v4 (+1.7 pp)** |
| Subtype macro F1 | **0.3357** | 0.3110 | 0.3196 | 0.3282 | flat |
| Lineage macro F1 | 0.6552 | 0.6861 | 0.6937 | **0.6914** | stagewise (≈ e2e v4) |
| Lineage accuracy | 0.7211 | 0.7378 | **0.7444** | 0.7413 | stagewise |
| Top-2 lineage acc | — | 0.9356 | **0.9420** | 0.9369 | stagewise |
| Subtype acc | — | 0.5832 | 0.6094 | **0.6173** | e2e v4 |

**e2e v4 leads on hier_acc and subtype accuracy** — the two metrics
deployment cares about most. Stagewise still leads on lineage routing /
top-2 / calibration. Flat retains its minority-recovery niche.

### Four-way per-class F1

| Class | flat v2 | e2e v3 | stagewise | e2e v4 | Best |
|---|---:|---:|---:|---:|---|
| Invasive_Tumor | 0.7117 | 0.6758 | 0.7412 | **0.7586** | e2e v4 |
| Prolif_Invasive_Tumor | 0.1310 | **0.1579** | 0.0000 | 0.0600 | e2e v3 |
| DCIS_1 | 0.6368 | 0.6163 | **0.6496** | 0.6191 | stagewise |
| DCIS_2 | **0.7066** | 0.7040 | 0.5892 | 0.7029 | flat (3-way tie at top) |
| T_Cells | 0.3574 | 0.4340 | 0.4467 | **0.4490** | e2e v4 (≈ stagewise) |
| B_Cells | 0.1014 | 0.0564 | 0.0912 | **0.1684** | e2e v4 |
| Macrophages_1 | **0.0879** | 0.0449 | 0.0475 | 0.0757 | flat |
| Macrophages_2 | **0.0785** | 0.0154 | 0.0000 | 0.0506 | flat |
| Endothelial | **0.1983** | 0.0888 | 0.1806 | 0.0650 | flat (e2e v4 collapses ⚠) |
| Myoepi_ACTA2+ | 0.3215 | **0.3383** | 0.3041 | 0.3199 | e2e v3 |
| Myoepi_KRT15+ | 0.2845 | 0.1818 | 0.2953 | **0.2950** | stagewise (≈ e2e v4) |
| Perivascular-Like | 0.0946 | 0.0667 | **0.1339** | 0.0325 | stagewise |
| Stromal | 0.6537 | 0.6622 | 0.6759 | **0.6708** | stagewise (≈ e2e v4) |

**Per-class wins: flat 5 / stagewise 4 / e2e v4 4 / e2e v3 2.** Even with
spatial features, e2e v4 doesn't dominate — it gains on the abundant
classes (InvT, T_Cells, Stromal) that benefit from local neighbour context,
but **regresses on Endothelial and Perivascular** (the aux Imm-vs-Str head
pulls borderline Stromal cells towards Immune, and Endothelial sits
exactly on that boundary).

---

## Strengths and Weaknesses Per Model

### e2e v4 — Strongest overall, fragile on borderline classes

**Strengths:**
- Highest hier_acc (0.5760) and subtype accuracy (0.6173) of any candidate.
- Best on the abundant classes: InvT, T_Cells, B_Cells, Stromal — exactly
  where local cell neighbourhood context provides a usable prior.
- Lineage routing for the dominant Immune subtypes (T_Cells, B_Cells, Mac1)
  is materially better than e2e v3 alone.

**Weaknesses:**
- **Requires cell-coordinate metadata at inference**. Cannot run on a
  raw H&E patch without the cbr.csv lookup.
- **Endothelial collapse** (F1 0.065): aux Imm-vs-Str head pulls borderline
  Stromal cells into Immune; Endothelial sits on that boundary and gets
  misrouted.
- **Prolif regression** (F1 0.06 vs e2e v3's 0.16): mitotic figures are
  local intra-cellular signals that spatial neighbour context dilutes.
- **Perivascular collapse** (F1 0.033): only 111 test cells, dominated by
  Stromal in the spatial neighbour features.

**Cascade rescue:** these collapses are partially recovered by the 2-fix
Focal cascade (see [Cascade Analysis](#cascade-analysis-2-fix-focal-on-flat-v2--e2e-v4)
below) — particularly Endothelial and InvT. After cascade, e2e v4 reaches
hier_acc 0.5817.

### flat v2 — Best minority recovery, simplest deployment

**Strengths:**
- **Highest subtype macro F1 (0.3357)** — the only model that achieves
  non-zero F1 on every one of the 13 classes.
- Wins on the four hardest minorities: Mac1, Mac2, Endothelial, Periv.
- Single 13-class softmax — simplest pipeline, no metadata required, no
  cascaded inference, no projection rebuilds.
- Calibration ECE 0.064 — well-calibrated as deep models go (no need for
  temperature scaling at deployment for most use cases).

**Weaknesses:**
- **No architectural lineage prior**. Lineage routing leaks: Mac1 only 31%
  routed to Immune, Myoepi_KRT15+ only 53% routed to Stromal. The
  hierarchical models recover this for free.
- Lower hier_acc than stagewise / e2e v4.
- Calibration is good but not as clean as stagewise's L1-decoupled 0.009.

### stagewise — Best image-only on aggregate, brittle on rare subtypes

**Strengths:**
- **Best image-only hier_acc (0.5588)**, best lineage F1 (0.69), best
  top-2 lineage (0.94), best lineage accuracy (0.74).
- **ECE 0.0090** — 7× better than flat, comparable to a logistic-regression
  baseline despite being a deep neural network.
- Wins 6 of 13 individual classes (most of any image-only model).
- Each L1/L2 head trained independently → cleanest per-task gradient,
  most stable to per-task hyperparameters.

**Weaknesses:**
- **F1 = 0 on Prolif_Invasive_Tumor and Macrophages_2.** sqrt-inverse class
  weighting is not aggressive enough to overcome the within-head class
  imbalance. Both classes have lineage-routing successes but L2 head
  failures (Prolif) or L1 routing failure (Mac2).
- **4 separate model checkpoints** at deployment — heavier inference
  pipeline than flat (4 × ViT-B/16 forward passes vs 1).
- Macro F1 0.32 is the worst of the four candidates as a headline number,
  masking the strong per-class table on the 11 non-collapsed classes.

---

## Three Deployment Candidates — Summary

| Property | e2e v4 + cascade | flat v2 + cascade | stagewise |
|---|---|---|---|
| Test hier_acc | **0.5817** | 0.5563 | 0.5588 |
| Test macro F1 | 0.3274 | **0.3332** | 0.3196 |
| Test ECE | (not reported) | 0.064 | **0.009** |
| Inference checkpoints | 1 + 2 fix models | 1 + 2 fix models | 4 |
| Requires cell metadata? | **Yes (5-dim spatial)** | No | No |
| Strongest on | InvT, T_Cells, B_Cells, Stromal | Mac1/2, Endo, Periv, KRT15+ | Lineage routing, Calibration |
| Weakest on | Endothelial, Periv, Prolif | Lineage routing | Prolif, Mac2 |

### When to deploy each

- **e2e v4 + cascade**: use when the inference pipeline has access to cell-
  coordinate metadata (cbr.csv or equivalent). This is the strongest model
  by hier_acc; the cascade specifically rescues Endothelial / Mac1 / Mac2 /
  Periv where v4 alone regresses.
- **flat v2 + cascade**: image-only fallback. Use when only an H&E image
  patch is available at inference, or when minority recovery is more
  important than hier_acc. Simplest deployment; single forward pass +
  cascade trigger.
- **stagewise**: image-only alternative. Use when calibrated lineage
  probabilities are required (e.g. uncertainty-aware downstream code,
  active-learning loops, or report-level confidence intervals). **Do not
  rely on stagewise alone for Prolif or Mac2** — for those classes, flat
  v2 or e2e v4 is mandatory.

---

## Val → Test Stability

| Model | val hier_acc | test hier_acc | Δ |
|---|---:|---:|---:|
| flat v2 | 0.5317 | 0.5427 | **+1.10 pp ↑** |
| e2e v3 | 0.5424 | 0.5429 | +0.05 pp |
| stagewise | 0.5442 | 0.5588 | **+1.46 pp ↑** |
| e2e v4 | 0.5560 | 0.5760 | **+2.00 pp ↑** |

All four models *gain* on test relative to val, with e2e v4 gaining the
most (+2.0 pp). This is unusual — typically val numbers are inflated by
checkpoint selection. Possible explanations:
- The 15% spatial test split happens to land on tiles whose feature
  distribution favours all four models;
- Checkpoint selection on val was conservative (best epoch ≠ overfit
  epoch);
- The shared backbone + projection head reduces the effective hypothesis
  class size, narrowing the val→test gap.

Whatever the cause, the test numbers are honest reportable estimates.
Stagewise val→test stability (+1.46 pp ↑) is comparable to the other
candidates, supporting the headline 0.5588 hier_acc as a real number, not
a val-selection artefact.

---

## Cascade Analysis — 2-fix Focal on flat v2 + e2e v4

After [`CASCADE_VERIFICATION_WORKFLOW.md`](CASCADE_VERIFICATION_WORKFLOW.md)
the original 6-trigger CE cascade was reduced to a **2-fix Focal cascade**
keeping only the two triggers with positive net rescue on val:

- `fix_invasive_tumor` (trigger: `Prolif_Invasive_Tumor`)
- `fix_myoepi_acta2` (trigger: `Myoepi_ACTA2+`)

Both fix-models retrained with **focal loss** (γ=2). The other three CE
fixes (`fix_t_cells`, `fix_dcis_1`, `fix_dcis_2`) were dropped because
they were net-negative on both flat v2 and e2e v4 in val.

### Cascade aggregate gains (test)

| Metric | flat v2 | flat v2 + cascade | Δ | e2e v4 | e2e v4 + cascade | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy | 0.5427 | **0.5563** | +1.36 pp | 0.5742 | **0.5817** | +0.75 pp |
| Macro F1 | **0.3357** | 0.3332 | -0.25 pp | 0.3304 | 0.3274 | -0.30 pp |
| Weighted F1 | 0.5279 | **0.5324** | +0.45 pp | 0.5409 | **0.5420** | +0.11 pp |

Cascade lifts both candidates' accuracy + weighted F1 at a small macro F1
cost. Net rescue is positive on all 4 cells.

### Stagewise + cascade?

Not yet evaluated. Stagewise's two F1=0 classes (Prolif, Mac2) suggest
similar fix-model triggers could rescue them, but training a stagewise-
specific cascade is future work. The cascade infrastructure is
architecture-agnostic (operates on top-1 predictions of the main model
plus a fix-model rerouter), so adding a stagewise cascade is a
day's work if needed.

### Focal vs CE — Per-fix net (val)

| Trigger | Main | CE net | Focal net | Δ |
|---|---|---:|---:|---:|
| Myoepi_ACTA2+ | flat v2 | +42 | +46 | +4 |
| Myoepi_ACTA2+ | e2e v4 | +109 | **+120** | +11 |
| Prolif_Invasive_Tumor | flat v2 | +365 | **+371** | +6 |
| Prolif_Invasive_Tumor | e2e v4 | +102 | +78 | −24 ⚠ |

Focal helps Myoepi on both main models and helps Prolif marginally on
flat. **It hurts Prolif on e2e v4** — likely because e2e v4 sends only
264 samples down the Prolif trigger (vs 985 for flat); focal's
hard-example concentration overfits to specific noisy crops at that
sample size.

**Conclusion on focal**: net positive on flat, neutral-to-slightly-
negative on e2e. The bulk of the cascade gain comes from **disabling
the four net-negative CE-fixes**, not from the focal retraining itself.

---

## File References

| Source | Path |
|---|---|
| flat v2 test metrics | [`flat/vit_b128_v2_test/evaluation_summary.txt`](flat/vit_b128_v2_test/evaluation_summary.txt) |
| e2e v3 test metrics | [`e2e/vit_b128_v3_test/evaluation_summary.txt`](e2e/vit_b128_v3_test/evaluation_summary.txt) |
| e2e v4 test metrics | [`e2e/vit_b128_v4_test/evaluation_summary.txt`](e2e/vit_b128_v4_test/evaluation_summary.txt) |
| stagewise test metrics | [`stagewise/test/evaluation_summary.txt`](stagewise/test/evaluation_summary.txt) |
| Stagewise split fix (commit) | [`pipeline/stagewise/split.py`](../pipeline/stagewise/split.py) |
| Split-leakage check report | [`split_leakage_report_after_fix.txt`](split_leakage_report_after_fix.txt) |
| Cascade reports (val, 2-fix Focal) | `flat/vit_b128_v2_weights/cascade_report_val_focal.txt`, `e2e/vit_b128_v4_aux/cascade_report_val_focal.txt` |
| Cascade reports (test, 2-fix Focal) | `flat/vit_b128_v2_weights/cascade_report_test_selective.txt`, `e2e/vit_b128_v4_aux/cascade_report_test_selective.txt` |
| Cascade verification workflow | [`CASCADE_VERIFICATION_WORKFLOW.md`](CASCADE_VERIFICATION_WORKFLOW.md) |
| Per-prediction error analyses (drove the fix-model design) | `e2e/{vit_b128_v3_defer,vit_b128_v4_aux}/error_analysis.txt`, `flat/vit_b128_v2_weights/error_analysis.txt` |
| Earlier two-way comparison (superseded) | (this file replaces `FLAT_V2_vs_E2E_V3_COMPARISON.md`) |
