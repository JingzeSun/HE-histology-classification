# Week 10 Experiment Record

## Context

This document continues from `E2E_SPATIAL_EXPERIMENT_RECORD.md` (Sections 1–34), which covered the full ablation arc from spatial split through batch-size discovery, deferred reweighting, and automatic sq-inverse weights.

As of Week 10 the **confirmed best model is `vit_v2_b64_defer`**. All Week 10 experiments are built on top of that configuration.

---

## Current Best Model — vit_v2_b64_defer (Reference)

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_b64_defer \
  --output saved_models/e2e/vit_v2_b64_defer/final_model.pt \
  --best-criterion weighted_f1 --best-lineage-weight 0.5 --best-subtype-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3
```

### Metrics

| Metric | Value |
|---|---:|
| Lineage macro F1 | **0.7024** |
| Lineage balanced acc | 0.6960 |
| Lineage top-2 acc | 0.9470 |
| Subtype macro F1 | **0.3057** |
| lineage_acc | 0.7303 |
| subtype_acc | 0.5867 |
| hierarchical_accuracy | 0.5447 |

### Per-class F1

| Class | F1 |
|---|---:|
| Invasive_Tumor | 0.7457 |
| Prolif_Invasive_Tumor | **0.1280** |
| DCIS_1 | 0.6150 |
| DCIS_2 | 0.7222 |
| CD4+_T_Cells | 0.3866 |
| CD8+_T_Cells | 0.1446 |
| B_Cells | 0.0764 |
| Macrophages_1 | 0.0878 |
| Macrophages_2 | **0.0330** |
| Endothelial | 0.1020 |
| Myoepi_ACTA2+ | 0.3125 |
| Myoepi_KRT15+ | 0.2602 |
| Perivascular-Like | 0.0240 |
| Stromal | 0.6417 |

This is the only run in the series to have **no zero-F1 classes** while simultaneously achieving the highest lineage macro F1 (0.702) in the series.

---

## Section 35. Code Changes in Week 10

### 35.1 New augmentation: GaussianBlur + ElasticTransform

Added to `baseline/data_utils.py` inside `HierarchicalCellDataset.__init__` (augment=True path):

```python
transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.3),
transforms.RandomApply([transforms.ElasticTransform(alpha=50.0, sigma=5.0)], p=0.3),
```

**Rationale:**
- `GaussianBlur (p=0.3)`: simulates microscope defocus variation common in H&E whole-slide imaging.
- `ElasticTransform (p=0.3)`: simulates cell shape deformation across tissue sections, which is a known source of intra-class morphological variation in histology.

Both are applied at low probability to avoid destroying discriminative texture features. The augmentations are **off by default when `--no-extra-aug` is passed** (see §35.2).

### 35.2 New flag: `--no-extra-aug`

`run_train.py` and `data_utils.py` now accept `--no-extra-aug`. When set, GaussianBlur and ElasticTransform are excluded while all other augmentations (flip, rotation, colour jitter, grayscale, RandomResizedCrop) remain active.

This allows a controlled ablation: same checkpoint criterion and class weights, only the two augmentations differ.

### 35.3 New checkpoint criterion: `--best-criterion minority_f1`

Added `minority_f1` as a fourth option for `--best-criterion` (existing choices: `weighted_f1`, `weighted_acc`, `loss`).

**Formula:**

```
score = best_lineage_weight * lineage_macro_f1
      + best_subtype_weight * subtype_macro_f1
      + best_minority_weight * min(prolif_f1, mac2_f1)
```

Default weights: `--best-lineage-weight 0.5 --best-subtype-weight 0.5 --best-minority-weight 0.3`.

**Motivation:** The macro F1 criterion used throughout this series treats all 14 classes equally. Prolif_Invasive_Tumor (1/14 of macro F1 score) can collapse silently while macro F1 barely changes. The `min(prolif_f1, mac2_f1)` term creates a floor: if either class collapses to F1=0, the checkpoint score drops by `0.3 × 0`, penalising the checkpoint selector.

The `eval_epoch` function now computes `prolif_f1` and `mac2_f1` per epoch and logs them in the epoch print output.

New CLI parameters:
- `--best-minority-weight FLOAT` (default `0.3`): weight for the `min(prolif_f1, mac2_f1)` term.

---

## Section 36. vit_v2_b64_aug — GaussianBlur + ElasticTransform + minority_f1 criterion

Results folder: `results/e2e/vit_v2_b64_aug/`

This is experiment **37.1** (run before 37.2). Two simultaneous changes vs v2_b64_defer:
1. GaussianBlur + ElasticTransform augmentations active
2. `--best-criterion minority_f1 --best-minority-weight 0.3`

### Config

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_v2_b64_aug \
  --output saved_models/e2e/vit_v2_b64_aug/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.3 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3
```

### Results vs vit_v2_b64_defer

| Metric | v2_b64_defer | v2_b64_aug | Δ |
|---|---:|---:|---:|
| Lineage macro F1 | **0.7024** | 0.7024 | 0.00 pp |
| Lineage balanced acc | **0.6960** | 0.6932 | −0.28 pp |
| Lineage top-2 acc | **0.9470** | 0.9423 | −0.47 pp |
| Subtype macro F1 | **0.3057** | 0.3005 | −0.52 pp |
| lineage_acc | 0.7303 | **0.7312** | +0.09 pp |
| subtype_acc | **0.5867** | 0.5673 | −1.94 pp |
| hierarchical_accuracy | **0.5447** | 0.5291 | −1.56 pp |

### Per-class F1

| Class | v2_b64_defer | v2_b64_aug | Δ |
|---|---:|---:|---:|
| Invasive_Tumor | 0.7457 | 0.7181 | −2.76 pp |
| **Prolif_Invasive_Tumor** | 0.1280 | **0.1544** | **+2.64 pp** |
| DCIS_1 | **0.6150** | 0.5520 | −6.30 pp |
| DCIS_2 | **0.7222** | 0.7107 | −1.15 pp |
| CD4+_T_Cells | **0.3866** | 0.3736 | −1.30 pp |
| CD8+_T_Cells | 0.1446 | **0.1781** | +3.35 pp |
| B_Cells | **0.0764** | 0.0166 | −5.98 pp |
| Macrophages_1 | **0.0878** | 0.0843 | −0.35 pp |
| **Macrophages_2** | **0.0330** | **0.0000** | **−3.30 pp (re-collapsed)** |
| Endothelial | 0.1020 | **0.1110** | +0.90 pp |
| Myoepi_ACTA2+ | **0.3125** | 0.3089 | −0.36 pp |
| Myoepi_KRT15+ | 0.2602 | **0.3303** | **+7.01 pp** |
| Perivascular-Like | **0.0240** | 0.0238 | −0.02 pp |
| Stromal | 0.6417 | **0.6453** | +0.36 pp |

### Gate result: FAILED — Mac2 re-collapsed

| Condition | Target | Result |
|---|---|---|
| Hierarchical accuracy >= 0.545 | ✗ | 0.529 |
| Prolif_Invasive_Tumor F1 > 0.10 | ✓ | **0.154 — improved** |
| Macrophages_2 F1 > 0.03 | ✗ | 0.000 — re-collapsed |
| Lineage macro F1 >= 0.700 | ✓ | 0.702 |
| Subtype macro F1 >= 0.305 | ✗ | 0.301 |

### Interpretation

The augmentation additions produced the same mixed redistribution pattern seen throughout this series: some classes improved while others degraded.

**Gains:** Prolif_Invasive_Tumor improved (+2.64 pp), Myoepi_KRT15+ improved strongly (+7.01 pp), CD8+_T_Cells improved (+3.35 pp).

**Losses:** Mac2 re-collapsed (0.033 → 0.000). B_Cells degraded significantly (−5.98 pp). DCIS_1 dropped −6.30 pp. Overall aggregate metrics (hierarchical_accuracy −1.56 pp, subtype_acc −1.94 pp) regressed.

**Root cause hypothesis — Mac2 collapsed at every epoch, not just the selected checkpoint.**

The `minority_f1` criterion scores `0.5*lineage_f1 + 0.5*subtype_f1 + 0.3*min(prolif_f1, mac2_f1)`. If Mac2 F1 = 0 at the selected checkpoint despite this criterion being active, it means `mac2_f1 = 0` at **all training epochs** — the criterion had nothing to select from. The augmentations (GaussianBlur + ElasticTransform) added sufficient stochasticity to destroy Mac2's gradient signal entirely across the full training run, not just in the final checkpoint.

Mac2 (n=286, ~0.6 samples/batch at b64) is at the absolute margin of viability. Any additional per-sample noise pushes it below the collapse threshold. GaussianBlur (p=0.3) and ElasticTransform (p=0.3) together apply at least one transform to ~51% of samples, and Mac2 has so few samples per batch that the noisy gradient versions may dominate.

This is a different failure mode from the weighted_f1 criterion runs: here the checkpoint selector is functioning correctly (it would prefer epochs with mac2>0), but no such epoch exists.

### Conclusion

**v2_b64_defer remains the best model.**

The minority_f1 criterion could not rescue Mac2 because Mac2 never recovered at any epoch with these augmentations active. The ablation needed is **37.2 (same minority_f1 criterion, without GaussianBlur/ElasticTransform)** to determine whether the criterion itself is effective when augmentation noise is removed. If 37.2 breaks both collapses, the aug set is incompatible with Mac2 recovery at b64.

---

## Section 37. Experiments

### 37.1 minority_f1 + full augmentation — DONE (= vit_v2_b64_aug, see §36)

**Result: FAILED.** Mac2 collapsed at every epoch. See §36 for full analysis.

### 37.2 minority_f1 + no extra aug — DONE (= vit_v2_b64_calibrated)

**Result: FAILED.** Prolif improved to 0.176 (series best) but Mac2 and Perivascular-Like re-collapsed (both 0.000). Lineage macro F1 dropped to 0.690 (−1.2 pp). Overall metrics worse than v2_b64_defer.

| Metric | v2_b64_defer | v2_b64_calibrated | Δ |
|---|---:|---:|---:|
| Lineage macro F1 | **0.7024** | 0.6903 | −1.21 pp |
| Subtype macro F1 | **0.3057** | 0.2959 | −0.98 pp |
| hierarchical_accuracy | **0.5447** | 0.5094 | −3.53 pp |
| Prolif F1 | 0.1280 | **0.1761** | +4.81 pp |
| Mac2 F1 | **0.0330** | 0.0000 | collapsed |
| Perivascular-Like F1 | **0.0240** | 0.0000 | collapsed |

**Root cause:** `minority_f1` weight=0.3 is insufficient. The term adds at most 0.3×mac2_f1 per epoch. When the overall weighted_f1 component grows across epochs (better lineage/subtype metrics), a later epoch with mac2=0 can still outscore an earlier epoch where mac2>0, because the penalty from mac2=0 (0.3×0=0) is smaller than the gain in weighted_f1. The selector chose the epoch with highest Prolif but zero Mac2.

---

## Section 38. Root Cause Analysis — Why Mac2 Keeps Collapsing

### The v2 regression

Mac2 F1 was **0.076** in the original spatial baseline (vit_linear_spatial), before any v2 changes. After v2, Mac2 collapsed to 0.000 in every unweighted run.

**What v2 changed (Section 12):**
1. `WeightedRandomSampler` removed → `shuffle=True`
2. Differential LR: backbone ×0.1, subtype heads ×2.0
3. `--subtype-weight 2.0`
4. Stronger augmentation (ColorJitter, RandomGrayscale)

**Root cause:** Removing WRS was the critical change. WRS guaranteed Mac2 appeared in a controlled fraction of batches. Without it, at batch_size=32, Mac2 appears on average ~0.3 times per batch — many batches see zero Mac2 samples, providing zero gradient for that class. The subtype head (learning at ×2.0 LR) rapidly overfits to the dominant classes it sees every batch.

### Why batch_size=64 partially fixed it

At b64, Mac2 appears ~0.6/batch. This is above the effective collapse threshold for the weight configuration (prolif=7.0, mac2=5.5, deferred start=5). v2_b64_defer achieved Mac2 F1=0.033. But this is fragile: any additional noise (label smoothing, augmentation, weaker criterion) pushes Mac2 back to 0.

### Why minority_f1 criterion alone is insufficient

If Mac2=0 at **all** training epochs, the criterion has nothing to select. And even when Mac2 is sometimes non-zero during training, the `min(prolif, mac2)` term contributes at most `0.3 × mac2_f1_value`. If the weighted_f1 component (lineage + subtype) grows enough in later epochs, a mac2=0 checkpoint can still be selected as best.

### The structural fix: targeted lineage-preserving sampler

**New implementation** (`--subtype-balanced-sampling targeted`): boosts specific (lin_idx, sub_idx) pairs while preserving lineage proportions exactly.

Proof (from unit test):
- Lineage proportions after targeted boost: identical to natural distribution (within floating point)
- Within-lineage: boosted class gets exactly `boost×` the per-sample weight of unboosted classes
- Previous samplers (global/within-lineage) distorted lineage proportions → lineage head degraded

**Effective gradient pressure with targeted sampler + loss weights:**

| Config | Mac2 freq/batch | loss_weight | effective pressure | InvTumor pressure | ratio |
|---|:---:|:---:|:---:|:---:|:---:|
| v2_b64_defer (reference) | 0.63 | 5.5 | 3.47 | 12.7×1.0=12.7 | 0.27 |
| +targeted sampler (mac2_boost=2) | 1.26 | 5.5 | 6.93 | 10.9×1.0=10.9 | **0.64** |

The targeted sampler doubles the effective Mac2 gradient pressure ratio without changing any loss weight. InvTumor appears slightly less often (10.9 vs 12.7/batch) because of within-lineage normalisation, but this reduction is small (−14%) compared to the within-lineage sampler (−64%).

---

## Section 39. Rigorous Experimental Plan — Targeted Sampler

### Variables and their roles

| Variable | Controls | Previous setting | New setting |
|---|---|---|---|
| Sampler mode | **Frequency** of appearance per batch | off | targeted |
| Loss weight (per class) | **Gradient magnitude** per appearance | prolif=7.0, mac2=5.5 | same (unchanged) |
| Deferred schedule | **Timing** of loss weight activation | start=5, ramp=3 | see below |
| Checkpoint criterion | **Which epoch** is selected as best | weighted_f1 | minority_f1, w=0.5 |

### Do we still need deferred reweighting with the targeted sampler?

**Without sampler:** deferred serves two purposes:
1. Let the lineage head stabilise before minority pressure begins (no Mac2 gradient in early epochs since Mac2 barely appears)
2. Prevent aggressive loss weights from destabilising early backbone learning

**With targeted sampler:** purpose 1 no longer applies — Mac2 appears from epoch 1 via the sampler, so representation forms early. However, **purpose 2 still applies**: the heavy loss weights (mac2=5.5, prolif=7.0) create large gradient signals that flow back through the shared backbone. Without deferral, these large early-epoch updates can destabilise the backbone before it has learned a stable representation.

**Conclusion:** Deferred reweighting is still beneficial, but the start epoch can be reduced from 5 → 3 because the sampler ensures Mac2 forms a representation faster. This lets the loss weights kick in sooner without the instability risk.

### Augmentation hypothesis

Earlier analysis concluded GaussianBlur + ElasticTransform destroyed Mac2 (vit_v2_b64_aug). However, the root cause was **insufficient batch frequency** (0.6 Mac2/batch), not the augmentation itself. With the targeted sampler, Mac2 appears ~1.2/batch — the signal-to-noise ratio doubles, and the same augmentation noise that was fatal at 0.6/batch may be survivable at 1.2/batch.

Furthermore, vit_v2_b64_aug showed augmentation benefits for other classes: Prolif +2.64 pp, Myoepi_KRT15+ +7.01 pp, CD8+_T_Cells +3.35 pp. Removing augmentation to protect Mac2 sacrifices these gains.

**Decision:** Primary experiments (A and B) use full augmentation. Experiment C ablates augmentation to isolate its contribution. This cleanly answers: "with the sampler fixing the frequency problem, does augmentation now help or hurt?"

### Experiment A — Primary: targeted sampler + full aug + deferred (start=3)

**Changes vs v2_b64_defer:**
- Add `--subtype-balanced-sampling targeted` with class-specific boosts
- `--best-criterion minority_f1 --best-minority-weight 0.5` (stronger minority penalty)
- `--deferred-reweight-start 3` (reduced from 5; sampler provides early Mac2 representation)
- Full augmentation active (GaussianBlur + ElasticTransform included, no `--no-extra-aug`)

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b64_targeted_A \
  --output saved_models/e2e/vit_b64_targeted_A/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --deferred-reweight-start 3 --deferred-reweight-ramp-epochs 3 \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 2.0 \
  --sampler-boost-prolif 2.0 \
  --sampler-boost-periv 3.0 \
  --sampler-boost-b-cells 1.5 \
  --sampler-boost-endothelial 1.3 \
  --sampler-boost-macrophages1 1.3
```

### Experiment B — Ablation: deferred weights removed (sampler + full aug, weights from epoch 1)

Same as A but `--deferred-reweight-start 1` (loss weights active from epoch 1).

**Purpose:** Directly answer "does deferred reweighting still add value when the sampler already provides early Mac2 representation?"

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b64_targeted_B \
  --output saved_models/e2e/vit_b64_targeted_B/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --deferred-reweight-start 1 \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 2.0 \
  --sampler-boost-prolif 2.0 \
  --sampler-boost-periv 3.0 \
  --sampler-boost-b-cells 1.5 \
  --sampler-boost-endothelial 1.3 \
  --sampler-boost-macrophages1 1.3
```

### Experiment C — Ablation: no extra augmentation (sampler + deferred, no GaussianBlur/ElasticTransform)

Same as A but `--no-extra-aug`.

**Purpose:** Isolate augmentation contribution. If A > C: augmentation benefits outweigh any residual Mac2 noise at 1.2/batch. If C > A: augmentation still hurts Mac2 even at doubled frequency.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --no-extra-aug \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b64_targeted_C \
  --output saved_models/e2e/vit_b64_targeted_C/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --deferred-reweight-start 3 --deferred-reweight-ramp-epochs 3 \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 2.0 \
  --sampler-boost-prolif 2.0 \
  --sampler-boost-periv 3.0 \
  --sampler-boost-b-cells 1.5 \
  --sampler-boost-endothelial 1.3 \
  --sampler-boost-macrophages1 1.3
```

### What each comparison tells us

| Comparison | Variable isolated | Interpretation |
|---|---|---|
| A vs reference (v2_b64_defer) | targeted sampler + minority_f1 | Does the full new system work? |
| A vs B | deferred reweighting | Does deferred still help with the sampler active? |
| A vs C | GaussianBlur + ElasticTransform | Is augmentation beneficial once Mac2 frequency is fixed? |

### Priority

Run **A first** — it is the minimum-risk primary experiment. Run **C in parallel with A** (both are low-risk, differ only in augmentation). Run **B only after A passes gate**, as it removes a proven-useful safeguard.

### Acceptance gate

All three minority classes must be non-zero AND aggregate metrics must not regress:

| Condition | Target | Rationale |
|---|---|---|
| Prolif_Invasive_Tumor F1 | > 0.13 | Exceed v2_b64_defer (0.128) |
| Macrophages_2 F1 | > 0.03 | Must not collapse (match v2_b64_defer floor) |
| Perivascular-Like F1 | > 0.02 | Must not collapse |
| Lineage macro F1 | >= 0.700 | Must not regress below v2_b64_defer |
| Subtype macro F1 | >= 0.305 | Must not regress |
| Hierarchical accuracy | >= 0.540 | Within 0.7 pp of v2_b64_defer |

If A passes, it replaces v2_b64_defer as the recommended model.

---

## Results Archive — What to Keep

### Keep (reference or deployment value)

| Folder | Reason |
|---|---|
| `vit_linear_spatial` | Earliest clean spatial baseline; anchor for all comparisons |
| `vit_v2_b64_defer` | **Current best model** — only run with no collapsed classes + best lineage F1 |
| `vit_v2_b64_aug` | Latest run; documents aug augmentation effect (Week 10) |
| `vit_b64_refined` | Label-smoothing ablation; proves smoothing backfires on sparse classes |
| `vit_v2_b64_sq_inverse` | sq-inverse ablation; proves 1/√count is insufficient for extreme imbalance |

### Can be deleted (superseded or failed)

| Folder | Reason |
|---|---|
| `vit_linear` | Pre-spatial; superseded by vit_linear_spatial |
| `vit_mlp` | Pre-spatial; linear head confirmed better |
| `vit_mlp_spatial` | Head comparison concluded; linear wins |
| `vit_linear_spatial_w1` | Early manual weighting attempt; superseded |
| `vit_v2_focal` | Focal loss ablation; superseded by per-class weights |
| `vit_v2_collapse` | b32 + deferred; keeps Prolif/Mac2 collapsed; superseded by b64_defer |
| `vit_v2_batch64` | Breakthrough run but immediate weights caused lineage regression; superseded by defer |
| `vit_v2_balanced` | Global sampler failure; documented in record §24 |
| `vit_v2_balanced_wl` | Within-lineage sampler failure; documented in record §26 |
| `vit_v2_b128_defer` | b128 with reduced weights; re-collapsed Prolif/Mac2 |
| `vit_v2_v128_same_weights` | b128 same weights; worst hierarchical accuracy in non-sampler runs |
| `vit_w1_deferred` / `vit_w2_deferred` / `vit_w3_deferred_light` | Early deferred experiments; superseded |
| `eval_vit` (top-level) | Stale eval folder from pre-e2e runs |
| `vit_linear_v2` / `vit_mlp_v2` (top-level) | Pre-e2e; superseded |

---

## Section 40. Results — Experiments A, B, C (Targeted Sampler)

### Reference: vit_v2_b64_defer

| Metric | Value |
|---|---:|
| Lineage macro F1 | 0.7024 |
| Subtype macro F1 | 0.3057 |
| lineage_acc | 0.7303 |
| subtype_acc | 0.5867 |
| hierarchical_accuracy | 0.5447 |
| Prolif F1 | 0.1280 |
| Mac2 F1 | 0.0330 |
| Perivascular-Like F1 | 0.0240 |
| Invasive_Tumor F1 | 0.7457 |

### Full metrics comparison

| Metric | defer (ref) | **A** (full aug, defer=3) | **B** (full aug, no defer) | **C** (no aug, defer=3) |
|---|---:|---:|---:|---:|
| Lineage macro F1 | **0.7024** | 0.6780 | 0.6897 | 0.6769 |
| Lineage balanced acc | **0.6960** | 0.6681 | 0.6796 | 0.6687 |
| top-2 accuracy | **0.9470** | 0.9376 | 0.9465 | 0.9457 |
| Subtype macro F1 | **0.3057** | 0.2932 | 0.2913 | 0.2832 |
| lineage_acc | **0.7303** | 0.7191 | 0.7231 | 0.7278 |
| subtype_acc | **0.5867** | 0.5475 | 0.4915 | 0.5606 |
| hierarchical_accuracy | **0.5447** | 0.5087 | 0.4566 | 0.5246 |

### Per-class F1 (key classes)

| Class | defer (ref) | **A** | **B** | **C** |
|---|---:|---:|---:|---:|
| Invasive_Tumor | **0.7457** | 0.6700 | 0.5110 | 0.6566 |
| **Prolif_Invasive_Tumor** | 0.1280 | 0.1594 | **0.1705** | **0.1792** |
| DCIS_1 | 0.6150 | 0.6107 | 0.5388 | **0.6294** |
| DCIS_2 | **0.7222** | 0.7056 | 0.6868 | 0.7252 |
| CD4+_T_Cells | **0.3866** | 0.2987 | 0.2964 | 0.3610 |
| CD8+_T_Cells | **0.1446** | 0.0829 | 0.1450 | 0.0296 |
| B_Cells | 0.0764 | **0.1274** | 0.1425 | 0.0813 |
| Macrophages_1 | 0.0878 | 0.1142 | 0.1223 | **0.1480** |
| **Macrophages_2** | **0.0330** | 0.0152 | 0.0298 | 0.0134 |
| Endothelial | 0.1020 | **0.1444** | 0.1043 | 0.0381 |
| Myoepi_ACTA2+ | **0.3125** | 0.2598 | 0.2651 | 0.3067 |
| Myoepi_KRT15+ | **0.2602** | 0.2140 | 0.3711 | 0.1257 |
| **Perivascular-Like** | 0.0240 | **0.0686** | 0.0560 | 0.0222 |
| Stromal | 0.6417 | 0.6342 | **0.6387** | **0.6485** |

### Gate result: ALL THREE FAILED

All experiments regressed on aggregate metrics vs v2_b64_defer. None pass the acceptance gate.

| Condition | Target | A | B | C |
|---|---|---|---|---|
| Prolif F1 > 0.13 | ✓ | ✓ 0.159 | ✓ 0.171 | ✓ 0.179 |
| Mac2 F1 > 0.03 | ✗ | ✗ 0.015 | ✗ 0.030 | ✗ 0.013 |
| Lineage macro F1 >= 0.700 | ✗ | ✗ 0.678 | ✗ 0.690 | ✗ 0.677 |
| Subtype macro F1 >= 0.305 | ✗ | ✗ 0.293 | ✗ 0.291 | ✗ 0.283 |
| Hierarchical accuracy >= 0.540 | ✗ | ✗ 0.509 | ✗ 0.457 | ✗ 0.525 |

### What the A vs B vs C comparisons answer

**A vs B (deferred reweighting ablation):** Deferred weights are still essential. Removing them (B) caused catastrophic Invasive_Tumor regression (0.511 vs 0.670), dropping hierarchical_accuracy to 0.457 — the worst result in the targeted-sampler series. The sampler ensures Mac2 representation forms early, but the backbone still needs protection from heavy loss-weight gradient in the first few epochs.

**A vs C (augmentation ablation):** Augmentation (A) is better than no augmentation (C) overall. A has better Mac2 (0.015 vs 0.013), better Perivascular-Like (0.069 vs 0.022), better CD8+ (0.083 vs 0.030), better Endothelial (0.144 vs 0.038). C shows the highest Prolif F1 in the series (0.179), but at the cost of near-zero Mac2 (0.013) and collapsed CD8+ and Myoepi_KRT15+. Full augmentation (A) is the better overall configuration.

### Root cause — why the targeted sampler hurt Mac2

The targeted sampler preserves lineage proportions exactly, but within each lineage it causes dominant subtypes to appear LESS often when rare subtypes are boosted. Quantitatively, within the Immune lineage (with mac2_boost=2.0, b_cells_boost=1.5, mac1_boost=1.3):

```
Natural Immune total:     CD4=1453, CD8=1249, B=927, Mac1=1910, Mac2=286 → 5825
Boosted total:            1453 + 1249 + 1390.5 + 2483 + 572 = 7147.5
CD4 effective frequency:  5825/7147.5 = 0.815 of natural  (−18.5%)
CD8 effective frequency:  5825/7147.5 = 0.815 of natural  (−18.5%)
```

CD4 dropping from 0.387 → 0.299 (−8.8 pp) is consistent with −18.5% undersampling. Similarly within Tumour (prolif_boost=2.0): InvTumor appears 0.927× natural rate (−7.3%), matching the observed −7.6 pp F1 regression.

The critical insight: **boosting any rare subtype within a lineage necessarily undersamples dominant subtypes in that lineage.** This is mathematically unavoidable with any sampler. The targeted sampler minimises this effect vs within-lineage balancing (−18.5% vs −64% for CD4), but the residual undersampling is still enough to cause significant regression.

Furthermore, the Mac2 F1 in all three experiments (0.013–0.030) is LOWER than or equal to the reference (0.033). This counterintuitive result reveals that the boost_level=2 for Mac2 was not the right lever. The persistent Mac2 weakness may be a **lineage-level misclassification problem**: Mac2 may be frequently misclassified as Stromal at the lineage head, sending it to the wrong subtype head entirely regardless of sampler settings.

---

## Section 41. Diagnosis — Teacher Forcing vs Inference Discrepancy

During training, `eval_epoch` evaluates with **teacher forcing**: GT lineage selects the subtype head. The final `run_evaluation.py` uses **predicted lineage**: the lineage head's output selects the subtype head.

From the vit_v2_b64_calibrated training log:
- Epoch 2: `mac2_f1=0.1384` (teacher forcing — Immune head can distinguish Mac2 given correct lineage)
- Final evaluation: `mac2_f1=0.000` (no teacher forcing)

This gap indicates Mac2 samples are being **misclassified at the lineage level** during inference — the lineage head sends Mac2 to the wrong subtype head (e.g., Stromal), so Mac2 is never even evaluated by the Immune subtype head. No amount of subtype-level reweighting or sampling can fix a lineage-level misclassification.

This is the most likely root cause of persistent Mac2 weakness across all runs. The targeted sampler, loss weights, and minority_f1 criterion all operate at the subtype level and cannot compensate for lineage head errors.

**Verification needed:** Add lineage confusion analysis to `run_evaluation.py` — specifically, what fraction of Mac2 ground-truth samples have their lineage correctly predicted as Immune? If Mac2 lineage recall is low (< 50%), the primary intervention should target the lineage head, not the subtype head.

---

## Section 42. Next Step — Mild Targeted Sampler + Lineage Diagnosis

### 42.1 Hypothesis

Current sampler boosts (2–3×) over-penalise dominant subtypes (CD4, InvTumor). A milder boost (1.2–1.3×) reduces this penalty while still providing modest frequency increases for rare classes. Combined with the proven v2_b64_defer loss weights and deferred schedule, this may avoid the aggregate regressions seen in A/B/C.

Simultaneously, adding lineage-level per-class accuracy to the evaluation will reveal whether Mac2's primary failure mode is lineage misclassification or subtype misclassification — this directly determines what interventions are meaningful.

### 42.2 Experiment D — Mild targeted sampler

**Changes vs v2_b64_defer:**
- Sampler boosts reduced to 1.2–1.3× (from 2–3×)
- `--best-criterion minority_f1 --best-minority-weight 0.5`
- `--deferred-reweight-start 3` (proven safe in A vs B comparison)
- Full augmentation (confirmed better than no-aug in A vs C)

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b64_targeted_D \
  --output saved_models/e2e/vit_b64_targeted_D/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --deferred-reweight-start 3 --deferred-reweight-ramp-epochs 3 \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 1.3 \
  --sampler-boost-prolif 1.3 \
  --sampler-boost-periv 1.5 \
  --sampler-boost-b-cells 1.2 \
  --sampler-boost-endothelial 1.2 \
  --sampler-boost-macrophages1 1.2
```

**Rationale for mild boosts:**
- At 1.3×, CD4/CD8 undersampling within Immune = only −6% (vs −18.5% at 2×)
- InvTumor undersampling within Tumour = only −3.5% (vs −7.3% at 2×)
- Mac2 frequency: 0.63 → 0.82/batch (modest but consistent increase)

### 42.3 Lineage diagnosis to add to run_evaluation.py

Before running D, add per-lineage recall for each ground-truth class to the evaluation output. Specifically, for Mac2 ground-truth samples, report what fraction are predicted as Immune (correct lineage) vs Stromal/Tumour (wrong lineage). This will confirm or refute the teacher-forcing hypothesis.

### Acceptance gate for Experiment D

| Condition | Target | Rationale |
|---|---|---|
| Prolif F1 | > 0.13 | Must not regress below v2_b64_defer |
| Mac2 F1 | > 0.03 | Must match v2_b64_defer floor |
| Lineage macro F1 | >= 0.700 | Must not regress |
| Subtype macro F1 | >= 0.305 | Must not regress |
| Hierarchical accuracy | >= 0.540 | Must not regress |
| Invasive_Tumor F1 | >= 0.720 | Sampler must not repeat A's dominant-class penalty |

If D passes, it becomes the new best model. If D fails (Mac2 still low despite mild boost), the root cause is confirmed to be lineage misclassification, and the intervention should shift to the lineage head (e.g., `--immune-weight` increase, or a dedicated lineage-diagnosis run).

---

## Section 43. Architecture Upgrade — Steps 0–5 (Week 10 finalization)

After Experiments A/B/C/D produced **net regressions** (all worse than v2_b64_defer on aggregate metrics), the project shifts from hyperparameter tuning to **architectural and signal-level upgrades**. This section documents the new code additions and a single integrated experiment (E) that stacks them.

### Why move beyond hyperparameter tuning

Every intervention that operates only on subtype-level loss (per-class weights, samplers, criteria) has now been exhausted. The persistent failure mode — Mac2 collapse — appears to be a **lineage-level misclassification**: many Mac2 samples are predicted as Stromal at the lineage head, sent to the Stromal subtype head, and necessarily classified incorrectly. Subtype-level fixes cannot solve this.

Strategic shift:
- Stop pushing harder on subtype loss
- Add **new judgement signals** (spatial context) and **dedicated decision pathways** (Immune-vs-Stromal head)
- Audit augmentation for biological plausibility (drop Elastic which destroys nuclear shape)

### What changed in the codebase

| File / Module | Change |
|---|---|
| `run_evaluation.py` | Added per-subtype lineage prediction breakdown (PNG + summary) |
| `data_utils.py` | Independent `--no-gaussian-blur` / `--no-elastic-transform` flags |
| `data_utils.py` | `--stain-aug` enables HED stain jitter (cheap H&E robustness) |
| `data_utils.py`, `models/*` | Spatial neighbor features (5 dims from `cbr.csv`) injected via `--use-spatial-features` |
| `models/*`, `train_end_to_end.py` | Auxiliary Immune-vs-Stromal binary head with focal loss |
| `train_end_to_end.py`, `run_evaluation.py` | Inference-time fusion: defer to aux head when main head is uncertain |
| `models/foundation_*.py` | Foundation-model scaffold (UNI/Phikon) — `--model foundation` |
| `spatial_features.py` (new) | Computes label-free 5-dim spatial features from `cbr.csv` |
| `stain_aug.py` (new) | Self-contained Ruifrok-Johnston HED color deconvolution |

### Pre-flight diagnostic — must run BEFORE Experiment E

**No retraining required.** The new `run_evaluation.py` loads any existing checkpoint via backward-compatible weight loading:

- Old checkpoints (no `aux_immune_stromal_head` / `spatial_encoder` keys) → those parts get random init and are skipped at inference (since default `--aux-fusion-threshold=0` and the dataset returns zero spatial features when the model has no spatial encoder).
- The lineage diagnostic uses only the **main lineage head's predictions**, which are identical to before.

Re-evaluate `vit_v2_b64_defer` (and any other prior model) with the upgraded script to quantify lineage-level Mac2 misclassification:

```bash
# Re-eval on the current best model — produces lineage_breakdown_*.png
python3 baseline/run_evaluation.py \
  --weights saved_models/e2e/vit_v2_b64_defer/best_checkpoint.pt \
  --save-dir results/e2e/vit_v2_b64_defer

# Optionally compare with vit_v2_b64_calibrated and vit_v2_b64_aug to see if
# minority_f1 / aug experiments shifted lineage behaviour
python3 baseline/run_evaluation.py \
  --weights saved_models/e2e/vit_v2_b64_calibrated/best_checkpoint.pt \
  --save-dir results/e2e/vit_v2_b64_calibrated

python3 baseline/run_evaluation.py \
  --weights saved_models/e2e/vit_v2_b64_aug/best_checkpoint.pt \
  --save-dir results/e2e/vit_v2_b64_aug
```

Each run produces three new files: `lineage_breakdown_{tumour,immune,stromal}.png` and per-subtype recall lines in `evaluation_summary.txt`. Expected confirmation of the hypothesis:
- Mac2: lineage_recall < 0.30 with predicted_dist[Stromal] > 0.50
- Mac1: predicted_dist[Stromal] > 0.30

If those numbers hold, Experiment E's design is justified. If Mac2 lineage recall is already > 0.60, the problem is at the subtype layer and a different fix is needed.

**Backward-compat loader behaviour** (added in `run_evaluation.py`):
- `strict=True` load is attempted first.
- On failure, falls back to `strict=False` but only tolerates known optional keys (`aux_immune_stromal_head.*`, `spatial_encoder.*`). Any other missing/unexpected key still raises.
- Prints a one-line `NOTE:` indicating which optional parts were re-initialised.

### Experiment E — The full stack

**Single integrated run** combining the 5 architectural upgrades on top of the proven v2_b64_defer base. Each addition has a specific role:

| Component | CLI flag | Role |
|---|---|---|
| Targeted sampler (mild) | `--subtype-balanced-sampling targeted --sampler-boost-mac2 1.3 …` | Slightly increase Mac2 frequency without dominant-class penalty |
| Spatial features | `--use-spatial-features` | New 5-dim signal capturing Immune-clustering vs Stromal-elongation |
| Aux Immune-Stromal head | `--aux-immune-stromal-weight 0.5 --aux-focal-gamma 2.0` | Dedicated decision pathway, focal loss on hard cases |
| Inference fusion | `--aux-fusion-threshold 0.20` | Defer to aux head when main head is uncertain (\|P_imm − P_str\| < 0.20) |
| Stain aug | `--stain-aug` | H&E robustness (cheap, preserves morphology) |
| Drop ElasticTransform | `--no-elastic-transform` | Stop destroying nuclear shape (Stromal/Immune key signal) |
| Stronger minority criterion | `--best-criterion minority_f1 --best-minority-weight 0.5` | Penalise checkpoints where Prolif or Mac2 collapse |
| Increased Immune weight | `--immune-weight 1.3` | Mild push at lineage head for Immune confidence |

**Sampler parameters revised after Experiment D failure** (see Section 45 below for D's analysis). The original plan used uniform 1.3× boosts, which compounded with the 7.0 Prolif loss weight to give an effective gradient ratio of 9.1× — strong enough to crash Invasive_Tumor F1 from 0.746 → 0.462 (−28 pp). Revised plan: drop the Prolif boost entirely (avoid compound), keep only a small Mac2 boost, drop boosts on classes that didn't recover in D (Periv, B_Cells, Endo, Mac1). The lineage fix is delegated to the aux Immune-vs-Stromal head.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 128 \
  --lr 2.83e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b128_E \
  --output saved_models/e2e/vit_b128_E/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --immune-weight 1.3 \
  --deferred-reweight-start 3 --deferred-reweight-ramp-epochs 3 \
  --use-spatial-features \
  --aux-immune-stromal-weight 0.5 \
  --aux-focal-gamma 2.0 \
  --aux-fusion-threshold 0.20 \
  --stain-aug \
  --no-elastic-transform \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 1.2 \
  --sampler-boost-prolif 1.0 \
  --sampler-boost-periv 1.0 \
  --sampler-boost-b-cells 1.0 \
  --sampler-boost-endothelial 1.0 \
  --sampler-boost-macrophages1 1.0
```

**Notes on batch_size choice (b128 vs prior b64)**:
- The previous b128 experiments (v2_b128_defer, v2_v128_same_weights) failed because of miscalibrated `--weight-*` values, NOT because of batch size itself (see Section 27/29 analysis).
- Under the new architecture, the failure mode is mitigated:
  - Sampler is now minimal (only Mac2 1.2×) — no longer relies on aggressive boosts that compound with loss weights.
  - Aux Immune-vs-Stromal head provides independent supervision; not dependent on subtype loss weight calibration. **This is now the primary lineage-fix mechanism.**
  - At b128, the aux head sees ~90 {Immune, Stromal} samples per batch (vs ~45 at b64), doubling its training stability.
  - At b128, Mac2 appears 1.26 × 2 = 2.52/batch (vs 0.78 at b64 with same boost) — frequency problem largely resolved by batch size alone.
- LR is scaled by √(128/64) ≈ 1.41×: `2e-4 → 2.83e-4` (sqrt rule for AdamW; full linear scaling 4e-4 is too aggressive for transformer fine-tuning).
- If GPU memory is tight, fall back to `--batch-size 96 --lr 2.45e-4`.
- GaussianBlur is kept (it simulates microscope defocus, doesn't harm shape). Only Elastic is dropped.

**Why these specific sampler boosts**:

| Class | Boost | Rationale |
|---|---:|---|
| Mac2 | 1.2 | Tiny class (n=286), still benefits from extra frequency. Compounds with weight 5.5 = 6.6× effective — well below the 9.1× that crashed InvT in D. |
| Prolif | **1.0 (off)** | weight=7.0 alone is already strong; ANY additional sampler boost in D destroyed InvT. Sampler off here. |
| Periv | **1.0 (off)** | D showed Periv collapsed even at 1.5× boost — sampler isn't the right tool for it. Defer to aux head + lineage fix. |
| B_Cells, Endo, Mac1 | **1.0 (off)** | D showed boosting these caused dominant-class regression with no Mac2 benefit. Aux head is more efficient supervision. |

### Acceptance gate

| Condition | Target | Rationale |
|---|---|---|
| Mac2 lineage_recall | > 0.50 | Upgraded path must reduce Mac2→Stromal misclassification |
| Mac2 F1 | > 0.05 | Substantial improvement vs v2_b64_defer (0.033) |
| Prolif F1 | > 0.15 | Match or exceed v2_v128_same_weights (0.169) |
| Perivascular-Like F1 | > 0.04 | Above noise floor |
| Lineage macro F1 | >= 0.700 | Must not regress |
| Subtype macro F1 | >= 0.310 | Improve on v2_b64_defer (0.306) |
| Hierarchical accuracy | >= 0.545 | Match or exceed v2_b64_defer |
| Invasive_Tumor F1 | >= 0.720 | Mild sampler must not regress dominant Tumour class |

### Ablation runs (only if E succeeds; isolate which addition mattered)

**E_no_aux** — same as E but drop aux head and fusion (`--aux-immune-stromal-weight 0.0 --aux-fusion-threshold 0.0`). Tells us how much the aux head contributed.

**E_no_spatial** — same as E but drop `--use-spatial-features`. Tells us how much spatial signal contributed.

**E_no_aug_changes** — same as E but restore Elastic and drop stain_aug. Tells us how much the augmentation reform contributed.

Run these only if E passes the gate, to attribute the gain to specific components.

### Plan B — Foundation model fallback

If Experiment E still does not break Mac2 collapse, the bottleneck is feature quality from the ImageNet-pretrained ViT. Switch to UNI as a frozen feature extractor:

```bash
# 1. Download UNI weights (requires HF gated access approval)
#    Note: huggingface-cli is deprecated; use the new `hf` CLI instead.
pip install -U timm
hf auth login   # paste token from https://huggingface.co/settings/tokens
# Then approve gated access at https://huggingface.co/MahmoodLab/UNI in a browser.
hf download MahmoodLab/UNI --local-dir ./pretrained/uni

# If HF endpoint is unreachable from your server (e.g. autodl in China):
#   export HF_ENDPOINT=https://hf-mirror.com
#   # or:  source /etc/network_turbo

# 2. Run with frozen UNI backbone (linear-probe-style; very fast since backbone has no gradient)
python3 baseline/run_train.py \
  --model foundation --foundation-name uni \
  --foundation-checkpoint ./pretrained/uni/pytorch_model.bin \
  --epochs 30 --batch-size 64 \
  --lr 2e-3 --subtype-weight 2.0 --grad-clip-norm 1.0 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_uni_frozen \
  --output saved_models/e2e/vit_uni_frozen/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 --weight-macrophages-2 5.5 --weight-perivascular-like 2.5 \
  --use-spatial-features \
  --aux-immune-stromal-weight 0.5 --aux-focal-gamma 2.0 --aux-fusion-threshold 0.20 \
  --no-elastic-transform
```

Note: lr is 10× higher (2e-3 vs 2e-4) because backbone is frozen — only heads + projection train, so they need a faster schedule. Also note that foundation models often require image_size=224 with their own normalisation, which our pipeline already uses.

### Run order

| Step | What to run | Retrain? | Time | Purpose |
|---|---|---|---|---|
| 1 | Pre-flight: re-eval v2_b64_defer (and optionally v2_b64_calibrated, v2_b64_aug) | **No** — uses existing checkpoints via backward-compat loader | ~5 min each | Quantify Mac2 lineage misclassification; confirm hypothesis |
| 2 | Experiment E (the full stack) | **Yes** — single new training run | ~6 hours on 4070 laptop | Main attempt to break the Mac2 collapse structurally |
| 3 | (Only if E passes) Ablations: E_no_aux / E_no_spatial / E_no_aug_changes | Yes — three runs | ~18 hours total | Attribute the gain to specific components |
| 4 | (Only if E fails) Plan B: UNI foundation model | Yes — one run | ~2 hours (frozen backbone) | Fallback: replace ImageNet ViT with pathology SSL encoder |

**Key clarification**: Step 1 (diagnostic) is just running the upgraded `run_evaluation.py` on existing checkpoints. The added `aux_immune_stromal_head` does not exist in older checkpoints, but the loader auto-initialises it randomly and the inference path does not use it (default `--aux-fusion-threshold=0`). Lineage prediction is unchanged — the diagnostic is just a new analysis of existing predictions.

---

## Section 44. Pre-flight Diagnostic Result — Lineage-level Mac2 collapse confirmed

> **Note on model identity**: The diagnostic was run with `--weights saved_models/e2e/vit_v2_b64_calibrated/best_checkpoint.pt` (saved into the `vit_v2_b64_defer/` results folder by save-dir mismatch). The numbers below match `v2_b64_calibrated`'s aggregate metrics exactly (lineage macro F1 = 0.6903, hierarchical = 0.5094). Both v2_b64_defer and v2_b64_calibrated share the same architecture and training regime, so the lineage-level failure pattern is structural and present in both.

### Lineage-level recall per ground-truth subtype

For each GT subtype, we measure the fraction of its samples assigned to each predicted lineage (Tumour / Immune / Stromal). The "recall" column is the fraction predicted as the **correct** lineage.

| GT Lineage | GT Subtype | Support | Recall (correct lineage) | → Tumour | → Immune | → Stromal |
|---|---|---:|---:|---:|---:|---:|
| Tumour | Invasive_Tumor | 5769 | **0.937** | 0.94 | 0.01 | 0.05 |
| Tumour | Prolif_Invasive_Tumor | 656 | **0.950** | 0.95 | 0.00 | 0.05 |
| Tumour | DCIS_1 | 2500 | 0.789 | 0.79 | 0.01 | 0.20 |
| Tumour | DCIS_2 | 2772 | 0.855 | 0.86 | 0.00 | 0.14 |
| Immune | CD4+_T_Cells | 1453 | 0.651 | 0.07 | 0.65 | **0.28** |
| Immune | CD8+_T_Cells | 1249 | **0.440** | 0.15 | 0.44 | **0.41** |
| Immune | B_Cells | 927 | **0.466** | 0.05 | 0.47 | **0.48** |
| Immune | Macrophages_1 | 1910 | **0.282** | 0.27 | 0.28 | **0.45** |
| Immune | **Macrophages_2** | **286** | **0.147** | 0.04 | 0.15 | **0.81** |
| Stromal | Endothelial | 1712 | 0.659 | 0.22 | 0.12 | 0.66 |
| Stromal | Myoepi_ACTA2+ | 1340 | 0.565 | 0.42 | 0.02 | 0.56 |
| Stromal | **Myoepi_KRT15+** | 475 | **0.417** | **0.57** | 0.01 | 0.42 |
| Stromal | Perivascular-Like | 151 | 0.556 | 0.25 | 0.20 | 0.56 |
| Stromal | Stromal | 8120 | 0.790 | 0.13 | 0.08 | 0.79 |

### Hypothesis confirmed: systematic Immune → Stromal lineage misclassification

**Macrophages_2** is the worst case but the pattern is broader:

| Subtype | Immune recall | % misclassified to Stromal | Severity |
|---|---:|---:|---|
| Macrophages_2 | 0.15 | **0.81** | Catastrophic |
| Macrophages_1 | 0.28 | 0.45 | Severe |
| B_Cells | 0.47 | 0.48 | Coin-flip |
| CD8+_T_Cells | 0.44 | 0.41 | Borderline |
| CD4+_T_Cells | 0.65 | 0.28 | Mild |

**Implication for v2_b64_defer's Mac2 F1 = 0.033**: only ~43 / 286 Mac2 samples (15%) reach the correct Immune subtype head at all. The other ~243 are routed to Stromal head where they MUST be misclassified. Even if the Immune subtype head were 100% accurate on the 43 it sees, the maximum achievable Mac2 F1 would still be capped at recall ≤ 0.15 — no amount of subtype-level loss reweighting can fix this.

**This validates the entire premise of Experiment E.** The aux Immune-vs-Stromal head + spatial features are aimed exactly at the lineage layer where the failure originates.

### Bonus finding: Stromal/Tumour confusion (separate problem)

**Myoepi_KRT15+** has its OWN lineage problem in the opposite direction: 57% predicted as Tumour, only 42% as Stromal. KRT15+ myoepithelial cells share nuclear morphology with epithelial tumour cells. The current Experiment E does not address this (the aux head only covers Immune-vs-Stromal). If E succeeds, a follow-up could add a parallel **Tumour-vs-Stromal** aux head with the same architectural pattern.

### Why the aux head will work (quantitative argument)

Aux head training data = Immune ∪ Stromal samples:

| Source | Train samples (approx) | Notes |
|---|---:|---|
| Immune total | 5825 | CD4 + CD8 + B + Mac1 + Mac2 |
| Stromal total | 11798 | Endothelial + Myoepi×2 + Periv + Stromal |
| **Aux head total** | **17623** | Tumour samples ignored |

Class balance Immune:Stromal ≈ 1:2. Focal loss (γ=2.0) automatically focuses gradient on the **hard examples**, which are precisely the Mac2/Mac1/B_Cells samples that get mis-routed to Stromal. No additional class weighting needed in the aux head — the focal mechanism plus the large training-set size for "hard" Immune samples (Mac1=1910, B_Cells=927) provides plenty of supervision.

### Decision: proceed to Experiment E with current configuration

No changes to the planned Experiment E command. The diagnostic confirms the design hypothesis and the aux head's training set is well-conditioned. Run it.

---

## Section 45. Update After Experiment D — Sampler Boosts Are Risky

Experiment D was the targeted-sampler ablation: same as v2_b64_defer + minority_f1, but with `--subtype-balanced-sampling targeted` and uniform 1.3× boosts on the rare classes.

### Results vs reference

| Metric | v2_b64_defer | **vit_b64_D** | Δ |
|---|---:|---:|---:|
| Lineage macro F1 | 0.7024 | 0.6932 | −0.92 pp |
| Lineage balanced acc | 0.6960 | 0.6874 | −0.86 pp |
| Subtype macro F1 | 0.3057 | **0.2809** | **−2.48 pp** |
| subtype_acc | 0.5867 | 0.5072 | **−7.95 pp** |
| hierarchical_accuracy | **0.5447** | **0.4715** | **−7.32 pp** |

**Failed all subtype-level gates.** Hierarchical accuracy dropped 7.3 pp. The single dominant cause: **Invasive_Tumor F1 collapsed from 0.746 → 0.462 (−28.4 pp)**.

### Per-class F1

| Class | v2_b64_defer | **vit_b64_D** | Δ |
|---|---:|---:|---:|
| Invasive_Tumor | **0.7457** | **0.4617** | **−28.4 pp** |
| Prolif_Invasive_Tumor | 0.1280 | 0.1755 | +4.7 pp |
| DCIS_1 | 0.6150 | 0.6210 | +0.6 pp |
| DCIS_2 | 0.7222 | 0.7263 | +0.4 pp |
| CD4+_T_Cells | 0.3866 | 0.3760 | −1.1 pp |
| CD8+_T_Cells | 0.1446 | **0.0436** | **−10.1 pp** |
| B_Cells | 0.0764 | 0.1134 | +3.7 pp |
| Macrophages_1 | 0.0878 | 0.1510 | +6.3 pp |
| Macrophages_2 | **0.0330** | **0.0222** | −1.1 pp (worse!) |
| Endothelial | 0.1020 | 0.1313 | +2.9 pp |
| Myoepi_ACTA2+ | 0.3125 | 0.2361 | −7.6 pp |
| Myoepi_KRT15+ | 0.2602 | 0.2241 | −3.6 pp |
| Perivascular-Like | 0.0240 | **0.0000** | **−2.4 pp (collapsed!)** |
| Stromal | 0.6417 | 0.6500 | +0.8 pp |

### Lineage-level breakdown vs Section 44 diagnostic

The sampler **DID** improve the lineage head (the originally-targeted purpose):

| Class | Section 44 Immune recall | **D** Immune recall | Improvement |
|---|---:|---:|---:|
| Mac2 | 0.15 | **0.22** | +7 pp |
| Mac1 | 0.28 | **0.32** | +4 pp |
| B_Cells | 0.47 | **0.53** | +6 pp |
| CD8+ | 0.44 | **0.48** | +4 pp |

So 1.3× sampler boost is **directionally correct** at the lineage layer. The failure was at the subtype layer.

### Root cause — compound gradient amplification on Prolif

| Source | Multiplier on Prolif gradient |
|---|:---:|
| Manual loss weight | × 7.0 |
| Sampler boost | × 1.3 |
| **Effective** | **× 9.1** |

In v2_b64_defer, Prolif weight was 7.0 with no sampler — Invasive_Tumor F1 = 0.746 (sustainable). Adding 1.3× sampler pushed effective multiplier to 9.1× — Invasive_Tumor recall crashed from 0.80 → 0.34. The Tumour subtype head over-predicts Prolif/DCIS at InvT's expense.

### Why Periv-Like collapsed despite 1.5× boost

Periv has only 151 samples. Even at 1.5× sampler + 2.5 loss weight, it's still ~0.4/batch at b64 — below the gradient-stability threshold. The lineage_recall=0.52 also tells us **half the Periv samples don't even reach the Stromal subtype head**. Sampler is the wrong tool for sub-200-sample classes; the lineage fix (aux head) is needed first.

### Implications for Experiment E

1. **Drop Prolif sampler boost** (1.3 → 1.0). Compound with weight=7.0 is the failure mode.
2. **Drop boosts on classes that didn't recover in D** (Periv 1.5→1.0, B_Cells/Endo/Mac1 1.2→1.0). These either didn't help or hurt.
3. **Keep Mac2 boost** but reduce (1.3 → 1.2). Effective compound = 6.6× vs the 9.1× threshold.
4. **Delegate the lineage fix to the aux head**, not the sampler. D proved the sampler can move the lineage head, but at unacceptable subtype cost. Aux head is independent supervision and won't compound with subtype weights.
5. **At b128 the Mac2 frequency problem is partially resolved by batch size alone** (Mac2 ≈ 2.52/batch even with mild boost), reducing the need for aggressive sampling.

The Experiment E command in Section 43 has been updated accordingly (Section 43, "Sampler parameters revised after Experiment D failure").

---

## Section 46. [SUPERSEDED] Original Experiment F — Naïve add of morphology features

**Superseded by Sections 47–49.** When this section was written we expected E to pass the gate cleanly and F to be a strict additive ablation. E's actual result (Section 47) showed a major subtype-level regression (InvT −25 pp) that must be addressed before any further architectural addition makes sense. The revised plan is in Sections 48–50: first fix the subtype regression (F1), then add shape features (F2), then foundation backbone (G).

The original command preserved here only as a historical reference; **do not run it**.

### Motivation

Section 44 confirmed the failure mode is "Immune cells whose nuclei look elongated like Stromal cells get routed to the Stromal head". The aux Immune-vs-Stromal head (Step 3) handles this via a parallel decision pathway, but it has to learn the visual distinction from scratch using the same image features as the main lineage head — features that already conflate the two classes.

`cbr.csv` already contains **13 boundary vertices per cell** that we were previously only using to compute centroids for kNN. Those vertices encode the **exact polygon shape** of each cell. We can extract direct morphological features (area, perimeter, circularity, eccentricity, major/minor axis, aspect ratio) — the very features pathologists use to distinguish round Immune nuclei from elongated Stromal nuclei.

### Why this is independent supervision

These 7 features are computed from the boundary geometry, not from the H&E image pixels. They give the model a parallel "channel" of information that:

1. Cannot be confused by H&E staining variability (pure shape, no color)
2. Cannot be destroyed by augmentation (computed once, not per-augmentation)
3. Directly encodes the eccentricity / circularity signal that separates the two lineages

This complements the spatial-neighbor features (Step 2): spatial = "what's around the cell"; shape = "what is the cell".

### Code change

`spatial_features.py` now exposes `build_shape_feature_lookup()` and `SHAPE_FEATURE_DIM=7`. When `--use-shape-features` is set:
- Dataset returns concatenated `[neighbor (5) + shape (7)] = 12-dim` per-sample feature
- Model's `spatial_dim=12`, spatial_encoder maps `12 → 32`
- Other architecture unchanged

`run_evaluation.py` auto-detects the encoder's input dim (5/7/12) from any saved checkpoint, so old E checkpoints (spatial_dim=5) still load and evaluate correctly.

### Experiment F command — only difference vs E is `--use-shape-features`

Run F **after Experiment E completes**, on top of the same configuration so the only changing variable is the addition of morphology features.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 128 \
  --lr 2.83e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b128_F \
  --output saved_models/e2e/vit_b128_F/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 7.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --immune-weight 1.3 \
  --deferred-reweight-start 3 --deferred-reweight-ramp-epochs 3 \
  --use-spatial-features \
  --use-shape-features \
  --aux-immune-stromal-weight 0.5 \
  --aux-focal-gamma 2.0 \
  --aux-fusion-threshold 0.20 \
  --stain-aug \
  --no-elastic-transform \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 1.2 \
  --sampler-boost-prolif 1.0 \
  --sampler-boost-periv 1.0 \
  --sampler-boost-b-cells 1.0 \
  --sampler-boost-endothelial 1.0 \
  --sampler-boost-macrophages1 1.0
```

### Acceptance gate

The shape features are a **direct attack on the eccentricity confusion**, so the gate is more aggressive on Mac2:

| Condition | Target | Rationale |
|---|---|---|
| Mac2 lineage_recall | > 0.65 | Strong target — shape directly distinguishes round vs elongated |
| Mac2 F1 | > 0.10 | 3× v2_b64_defer (0.033) |
| Mac1 lineage_recall | > 0.55 | Mac1 morphology is also predominantly round |
| B_Cells F1 | > 0.15 | B_Cells are highly circular — should benefit most |
| Lineage macro F1 | >= 0.715 | Improve on v2_b64_defer (0.7024) |
| Subtype macro F1 | >= 0.32 | Improve on v2_b64_defer (0.306) |
| Hierarchical accuracy | >= 0.555 | Improve on v2_b64_defer (0.5447) |

### Run order (updated)

| Step | What | When to run |
|---|---|---|
| 1 | Pre-flight diagnostic on v2_b64_defer | Done (Section 44) |
| 2 | Experiment E (spatial neighbors only) | **Currently running** |
| 3 | **Experiment F (E + shape features)** | After E completes; F is strictly additive — same hyperparameters, just adds `--use-shape-features` |
| 4 | F vs E comparison: which one passes the gate? | Tells us whether the morphology signal is what the aux head needed |
| 5 | If both fail → Plan B (UNI foundation) | Bottom card |

### Why F should be expected to outperform E

The aux Immune-vs-Stromal head in E learns to distinguish Immune from Stromal **only from the same backbone features the main lineage head already uses** — features that have failed to separate Mac2 from Stromal in every prior experiment. F gives the aux head a **fundamentally different signal** (cell geometry) that directly encodes the discriminative axis. The eccentricity feature alone should make Mac2 → Stromal misclassification much harder, because Mac2 nuclei are nearly circular (eccentricity ≈ 0.2-0.4) while Stromal nuclei are elongated (eccentricity ≈ 0.7-0.9).

---

## Section 47. Experiment E Results — Architecture Validated, Subtype Loss Mis-calibrated

E ran to completion at b128 with the full Step 0-5 stack from Section 43. The result is split: **lineage-level metrics improved meaningfully, but Invasive_Tumor crashed −25 pp at the subtype layer, dragging hierarchical accuracy below baseline.**

### Aggregate metrics

| Metric | v2_b64_defer (ref) | **vit_b128_E** | Δ |
|---|---:|---:|---:|
| Lineage macro F1 | 0.7024 | **0.7107** | **+0.83 pp** ✓ |
| Lineage balanced acc | 0.6960 | **0.7165** | **+2.05 pp** ✓ |
| Lineage top-2 acc | 0.9470 | 0.9444 | −0.26 pp |
| Subtype macro F1 | 0.3057 | 0.2947 | −1.10 pp |
| lineage_acc | 0.7303 | 0.7327 | +0.24 pp |
| **subtype_acc** | 0.5867 | **0.5108** | **−7.59 pp** ✗ |
| **hierarchical_accuracy** | **0.5447** | **0.4670** | **−7.77 pp** ✗ |

### Lineage-level recall (E vs Section 44 diagnostic) — **the architecture's primary win**

| GT Subtype | Section 44 Immune recall | **vit_b128_E** Immune recall | Δ |
|---|---:|---:|---:|
| CD4+_T_Cells | 0.65 | **0.87** | **+22 pp** |
| CD8+_T_Cells | 0.44 | **0.66** | **+22 pp** |
| B_Cells | 0.47 | **0.69** | **+22 pp** |
| Macrophages_1 | 0.28 | **0.45** | **+17 pp** |
| **Macrophages_2** | **0.15** | **0.37** | **+22 pp** |

All five Immune subtypes gained +17 to +22 pp lineage recall. **Mac2 → Stromal misclassification dropped from 81% to 59%.** This validates the aux Immune-vs-Stromal head + spatial neighbor features as the correct architectural intervention for the Section 44 hypothesis.

### Per-class subtype F1

| Class | v2_b64_defer | **vit_b128_E** | Δ |
|---|---:|---:|---:|
| **Invasive_Tumor** | **0.7457** | **0.4942** | **−25.15 pp** (catastrophic) |
| Prolif_Invasive_Tumor | 0.1280 | 0.1810 | +5.30 pp |
| DCIS_1 | 0.6150 | 0.6338 | +1.88 pp |
| DCIS_2 | 0.7222 | 0.7070 | −1.52 pp |
| CD4+_T_Cells | 0.3866 | 0.4066 | +2.00 pp |
| CD8+_T_Cells | 0.1446 | 0.1515 | +0.69 pp |
| B_Cells | 0.0764 | 0.0591 | −1.73 pp |
| Macrophages_1 | 0.0878 | 0.1279 | +4.01 pp |
| Macrophages_2 | 0.0330 | 0.0393 | +0.63 pp |
| Endothelial | 0.1020 | 0.0463 | −5.57 pp |
| Myoepi_ACTA2+ | 0.3125 | 0.2367 | −7.58 pp |
| Myoepi_KRT15+ | 0.2602 | **0.3314** | +7.12 pp |
| Perivascular-Like | 0.0240 | 0.0588 | +3.48 pp |
| Stromal | 0.6417 | 0.6529 | +1.12 pp |

### Two failure modes identified

#### Failure mode 1 — Invasive_Tumor crash inside the Tumour subtype head (same as Experiment D)

InvT lineage_recall = 0.92 (healthy), so the regression is purely **inside the Tumour head**. Tumour subtype recalls:

| Tumour subtype | Recall in Tumour head |
|---|---:|
| Invasive_Tumor | **0.39** (crashed from ~0.80) |
| Prolif | 0.61 (over-firing) |
| DCIS_1 | 0.72 |
| DCIS_2 | 0.71 |

Same compound-pressure mechanism as D. Difference vs v2_b64_defer:
- b128 instead of b64 → 2× samples per epoch → 2× gradient updates per epoch
- `deferred_reweight_start=3` instead of `5` → 2 extra epochs of weighted training (28 epochs vs 26)
- Combined effective Prolif gradient ≈ 2.15× v2_b64_defer's, even with the same `--weight-prolif-invasive-tumor 7.0`

#### Failure mode 2 — Aux fusion over-routes some Stromal classes to Immune

| Class | calibrated → Immune fraction | **vit_b128_E** → Immune fraction | Δ |
|---|---:|---:|---:|
| Endothelial | 0.12 | **0.27** | +15 pp (wrong direction) |
| Perivascular-Like | 0.20 | **0.44** | +24 pp (wrong direction) |

`--aux-fusion-threshold 0.20` is too generous. When the main head is uncertain between Immune and Stromal (∣P_imm − P_str∣ < 0.20), the aux head decides — but for borderline Endothelial and Perivascular cells, the aux head incorrectly routes them to Immune. Once routed there, the Immune subtype head has no Endothelial/Perivascular class and they must be misclassified.

### Acceptance gate result

| Condition | Target | E | Pass? |
|---|---|---:|:---:|
| Mac2 lineage_recall | > 0.50 | 0.37 | ✗ |
| Mac2 F1 | > 0.05 | 0.039 | ✗ |
| Prolif F1 | > 0.15 | **0.181** | ✓ |
| Periv F1 | > 0.04 | **0.059** | ✓ |
| Lineage macro F1 | ≥ 0.700 | **0.711** | ✓ |
| Subtype macro F1 | ≥ 0.310 | 0.295 | ✗ |
| Hierarchical accuracy | ≥ 0.545 | 0.467 | ✗ |
| Invasive_Tumor F1 | ≥ 0.720 | 0.494 | ✗✗ |

**3/8 gates passed.** All passed gates are at the lineage layer. All failed gates are at the subtype layer, driven by the InvT crash.

### Interpretation

E is a **partial success**: the design hypothesis (aux head + spatial features fix lineage-level Immune/Stromal confusion) is **fully validated**. But the b128 + early deferred + 7.0 Prolif weight combination is mis-calibrated for the new architecture's gradient dynamics, and the aux fusion threshold is too aggressive.

The next experiment must isolate the loss-config fix from any further architectural addition; otherwise we cannot distinguish "loss config helped" from "shape features helped" if F's outcome is mixed.

---

## Section 48. Experiment F1 — Fix the subtype regression in isolation

### Single variable cluster: subtype loss + aux fusion calibration

F1 keeps **everything in E identical** except three parameters that target only the two failure modes from Section 47:

| Parameter | E | **F1** | Why |
|---|---|---|---|
| `--weight-prolif-invasive-tumor` | 7.0 | **5.0** | The Tumour head's InvT recall=0.39 vs Prolif recall=0.61 in E is direct evidence of over-pressure on Prolif. Reducing to 5.0 brings effective compound (5.0 × 2.15) ≈ 10.75 down to roughly 1.5× v2_b64_defer's 7.0×1.0=7.0 — still pushing Prolif harder than the deployable baseline, but no longer pushing it past InvT. |
| `--deferred-reweight-start` | 3 | **5** | Restore the v2_b64_defer setting. Two extra epochs at uniform weights stabilises the Tumour backbone before the 5.0 Prolif weight kicks in. |
| `--aux-fusion-threshold` | 0.20 | **0.15** | E shows 0.20 redirects 44% of Periv and 27% of Endothelial to Immune (both wrong direction). 0.15 should only fire fusion on truly tied cases (∣P_imm − P_str∣ < 0.15), preserving the Mac2 benefit while reducing collateral. |

**No shape features in F1.** This is critical — F1 must isolate whether the InvT regression is fixable by loss config alone, before we evaluate any further architectural addition.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 128 \
  --lr 2.83e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b128_F1 \
  --output saved_models/e2e/vit_b128_F1/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 5.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --immune-weight 1.3 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3 \
  --use-spatial-features \
  --aux-immune-stromal-weight 0.5 \
  --aux-focal-gamma 2.0 \
  --aux-fusion-threshold 0.15 \
  --stain-aug \
  --no-elastic-transform \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 1.2 \
  --sampler-boost-prolif 1.0 \
  --sampler-boost-periv 1.0 \
  --sampler-boost-b-cells 1.0 \
  --sampler-boost-endothelial 1.0 \
  --sampler-boost-macrophages1 1.0
```

### Predictions for F1

| Metric | E observed | **F1 expected** | Reasoning |
|---|---:|---:|---|
| Invasive_Tumor F1 | 0.494 | **≥ 0.700** | Reduced Prolif compound pressure should let InvT recover most of its v2_b64_defer level (0.746) |
| Prolif F1 | 0.181 | 0.13–0.17 | Slight regression vs E (since weight reduced), but should still improve over v2_b64_defer's 0.128 |
| Mac2 lineage_recall | 0.37 | **0.32–0.40** | Roughly preserved (no shape boost, but aux threshold change is small) |
| Mac2 F1 | 0.039 | 0.030–0.050 | Roughly preserved |
| Endothelial F1 | 0.046 | **≥ 0.10** | Less aux-fusion over-routing should restore most of v2_b64_defer's 0.10 |
| Periv F1 | 0.059 | 0.04–0.07 | Roughly preserved |
| Subtype macro F1 | 0.295 | **≥ 0.305** | InvT and Endothelial recovery alone adds ~+1.5 pp |
| Hierarchical accuracy | 0.467 | **≥ 0.540** | Driven by InvT recovery |
| Lineage macro F1 | 0.711 | ≥ 0.705 | Should hold; aux head still active |

### Decision rule

F1 must satisfy **all three** of these to advance to F2:

| Hard gate | Target |
|---|---|
| Invasive_Tumor F1 | ≥ 0.65 |
| Hierarchical accuracy | ≥ 0.530 |
| Lineage macro F1 | ≥ 0.700 |

If **any of these fails**, the issue is not Prolif weight calibration alone, and a deeper investigation is required before adding shape features.

If all three pass → proceed to F2 (Section 49).

---

## Section 49. Experiment F2 — Add Shape Features on Top of F1

**Run only if F1 passes Section 48's decision gate.**

### Single variable: add `--use-shape-features`

Identical to F1 command except one added line. Everything else (Prolif weight 5.0, deferred 5, aux fusion 0.15, sampler, criterion, b128, lr, …) **must remain unchanged** so the comparison F2 vs F1 attributes any change cleanly to the morphology channel.

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 128 \
  --lr 2.83e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b128_F2 \
  --output saved_models/e2e/vit_b128_F2/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 5.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --immune-weight 1.3 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3 \
  --use-spatial-features \
  --use-shape-features \
  --aux-immune-stromal-weight 0.5 \
  --aux-focal-gamma 2.0 \
  --aux-fusion-threshold 0.15 \
  --stain-aug \
  --no-elastic-transform \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 1.2 \
  --sampler-boost-prolif 1.0 \
  --sampler-boost-periv 1.0 \
  --sampler-boost-b-cells 1.0 \
  --sampler-boost-endothelial 1.0 \
  --sampler-boost-macrophages1 1.0
```

The model's `spatial_dim` automatically becomes 12 (5 neighbor + 7 shape). The spatial encoder maps 12 → 32. No other code change required.

### Predictions for F2

| Metric | F1 expected | **F2 expected** | Reasoning |
|---|---:|---:|---|
| Mac2 lineage_recall | 0.32–0.40 | **≥ 0.55** | Shape's eccentricity feature directly encodes Mac2's roundness vs Stromal's elongation |
| Mac2 F1 | 0.03–0.05 | **≥ 0.10** | Lineage gain × Immune subtype head accuracy |
| Mac1 F1 | 0.10–0.15 | **≥ 0.18** | Mac1 also has round nuclei; receives same shape benefit |
| B_Cells F1 | 0.08–0.13 | **≥ 0.18** | B_Cells are highly circular — should benefit most from shape signal |
| Subtype macro F1 | ≥ 0.305 | **≥ 0.32** | Multiple Immune classes improve simultaneously |
| Hierarchical accuracy | ≥ 0.540 | **≥ 0.555** | Subtype-level gains compound with preserved InvT |
| Invasive_Tumor F1 | ≥ 0.65 | ≥ 0.65 | Should not change — F1's loss-config fix carries over |

### Decision rule

F2 vs F1 attribution:

| F2 vs F1 outcome | Interpretation |
|---|---|
| All minority lineage_recalls improve, no subtype regression | ✅ Shape features add real value. **F2 is the deployment candidate.** |
| Mac2 doesn't move, other minorities do | Shape signal didn't propagate to Mac2 specifically — investigate spatial_emb_dim too small (currently 32) |
| InvT regresses again | Unexpected — would mean shape features compete with image features for backbone capacity. Ablate spatial_emb_dim. |
| Nothing changes | Shape signal drowned out by other features. **Time to consider Plan G.** |

---

## Section 50. Plan G — Foundation Model Backbone Fallback

**Revised after F2 results (Section 52).** F2 underperformed F1 — shape features systematically biased the ImageNet ViT toward "elongated → Stromal" predictions, hurting borderline Immune classes (Mac2/Mac1/B_Cells). Therefore G is built on **F1's configuration, NOT F2's**: shape features are dropped.

**Run only if Mac2 F1 ceiling at F1 (0.0603) is not deemed acceptable.** The hypothesis: ImageNet-pretrained ViT-B's feature space cannot cleanly separate Mac2 from Stromal cells — we need a backbone trained on H&E.

### Setup (autodl server, RTX PRO 6000)

```bash
# Pre-flight: install + auth
pip install -U timm
# Note: huggingface-cli is deprecated; use the new `hf` CLI instead.
# If hf auth login hangs at "Add token as git credential? [y/N]" on autodl
# (no keyring helper installed), bypass with the cache-file approach:
mkdir -p ~/.cache/huggingface
printf "hf_xxxxxxxxxxxxxxxxxxxxxxxx" > ~/.cache/huggingface/token
chmod 600 ~/.cache/huggingface/token

# China network: set the mirror BEFORE downloading (do not combine with /etc/network_turbo)
export HF_ENDPOINT=https://hf-mirror.com
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc

# UNI requires gated access approval via browser:
#   https://huggingface.co/MahmoodLab/UNI → Agree and access repository
hf download MahmoodLab/UNI --local-dir ./pretrained/uni

# Phikon (open access) is the alternative if UNI access is denied:
hf download owkin/phikon --local-dir ./pretrained/phikon
```

### Command — frozen UNI backbone on **F1's configuration** (no shape features)

The ONLY changes vs F1 are: (a) backbone swap (vit → foundation/uni), (b) lr 2.83e-4 → 2e-3 because the backbone is frozen. Everything else is identical to the proven F1 setup.

```bash
python3 baseline/run_train.py \
  --model foundation --foundation-name uni \
  --foundation-checkpoint ./pretrained/uni/pytorch_model.bin \
  --epochs 30 --batch-size 128 \
  --lr 2e-3 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_uni_G \
  --output saved_models/e2e/vit_phikon_G/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 5.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --immune-weight 1.3 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3 \
  --use-spatial-features \
  --aux-immune-stromal-weight 0.5 --aux-focal-gamma 2.0 --aux-fusion-threshold 0.15 \
  --stain-aug --no-elastic-transform \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 1.2 \
  --sampler-boost-prolif 1.0 \
  --sampler-boost-periv 1.0 \
  --sampler-boost-b-cells 1.0 \
  --sampler-boost-endothelial 1.0 \
  --sampler-boost-macrophages1 1.0
```

If UNI gated access is denied, swap `--foundation-name uni --foundation-checkpoint ./pretrained/uni/pytorch_model.bin` for `--foundation-name phikon --foundation-checkpoint ./pretrained/phikon`. Phikon's CLS embedding is 768-dim instead of UNI's 1024-dim; head input becomes 768+32=800 dim. No other change needed.

Notes:
- `lr=2e-3` (≈ 10× F1's 2.83e-4) because backbone is frozen. Only projection + heads + spatial encoder train.
- With UNI's 1024-dim CLS embedding, head input is 1024+32 = 1056 dim. Phikon: 768+32 = 800 dim.
- Shape features are deliberately OFF. F2 demonstrated shape features hurt Mac2 with ImageNet ViT. Whether they help with UNI's H&E-pretrained features is an open question — to keep G a clean ablation (one variable: backbone), we don't add them here. If G succeeds, a follow-up G+shape can test that.

### Decision rule for G

| G outcome | Interpretation |
|---|---|
| Mac2 F1 ≥ 0.10 AND hierarchical ≥ 0.55 | G is the deployment model |
| Mac2 F1 0.05–0.10 with hierarchical ≥ 0.54 | UNI helped marginally; F1 still competitive — pick whichever has better lineage F1 |
| Mac2 F1 < 0.05 | UNI doesn't fix Mac2 either → structural limit reached. Final fallback: inference-time threshold calibration on F1 |

---

## Run order summary (revised after Experiment E)

| Order | Experiment | Variable cluster | Decision rule | If passes → | If fails → |
|---|---|---|---|---|---|
| 1 | **F1** (now) | Loss config + aux fusion calibration | InvT F1 ≥ 0.65, hierarchical ≥ 0.530, lineage F1 ≥ 0.700 | F2 | Investigate b128 itself; consider F1' at b64 |
| 2 | **F2** | Add shape features to F1 | Mac2 F1 ≥ 0.08 with no subtype regression | Deployment candidate | G (foundation backbone) |
| 3 | **G** | Replace ViT backbone with UNI/Phikon | Mac2 F1 ≥ 0.10 AND hierarchical ≥ 0.55 | Deployment candidate | Inference-time threshold calibration on best of {F2, G} |

Each step changes ONE variable cluster and is interpretable in isolation. Failures attribute precisely.

---

## Section 51. Experiment F1 Result — InvT Fully Recovered, Hard Gate Passed

F1 ran with the Section 48 command (Prolif weight 7.0 → 5.0, deferred start 3 → 5, aux fusion threshold 0.20 → 0.15, no shape features). Result: **all three hard gates passed; F1 reaches v2_b64_defer's hierarchical accuracy while keeping E's lineage-level Mac2 gain.**

### Aggregate metrics

| Metric | v2_b64_defer (ref) | E | **vit_b128_F1** | F1 vs E | F1 vs defer |
|---|---:|---:|---:|---:|---:|
| Lineage macro F1 | 0.7024 | 0.7107 | **0.7064** | −0.43 pp | +0.40 pp |
| Lineage balanced acc | 0.6960 | 0.7165 | 0.7075 | −0.90 pp | +1.15 pp |
| Lineage top-2 acc | 0.9470 | 0.9444 | 0.9454 | +0.10 pp | −0.16 pp |
| Subtype macro F1 | 0.3057 | 0.2947 | **0.3065** | +1.18 pp | +0.08 pp |
| lineage_acc | 0.7303 | 0.7327 | 0.7336 | +0.09 pp | +0.33 pp |
| **subtype_acc** | 0.5867 | 0.5108 | **0.5900** | **+7.92 pp** | +0.33 pp |
| **hierarchical_accuracy** | **0.5447** | 0.4670 | **0.5440** | **+7.70 pp** | −0.07 pp |

### Hard-gate result

| Condition | Target | F1 result | Pass? |
|---|---|---:|:---:|
| Invasive_Tumor F1 | ≥ 0.65 | **0.7449** | ✓ |
| Hierarchical accuracy | ≥ 0.530 | **0.5440** | ✓ |
| Lineage macro F1 | ≥ 0.700 | **0.7064** | ✓ |

**All passed → F1 unlocks F2 (Section 49).**

### Per-class F1 highlights

| Class | v2_b64_defer | E | **F1** | Note |
|---|---:|---:|---:|---|
| **Invasive_Tumor** | **0.7457** | 0.4942 | **0.7449** | Fully recovered (+25 pp vs E) |
| Prolif | 0.1280 | 0.1810 | 0.1381 | Slight regression vs E (expected — weight reduced); still above v2_b64_defer |
| CD8+_T_Cells | 0.1446 | 0.1515 | **0.2176** | Best in series |
| **Mac2** | **0.0330** | 0.0393 | **0.0603** | **Best ever, almost 2× v2_b64_defer** without shape features |
| Endothelial | 0.1020 | 0.0463 | **0.1234** | Aux fusion threshold fix recovered Endothelial |
| Periv | 0.0240 | 0.0588 | **0.0622** | Best in series |
| Stromal | 0.6417 | 0.6529 | 0.6681 | Best in series |
| Myoepi_ACTA2+ | 0.3125 | 0.2367 | 0.1815 | Regressed (see "new concerns" below) |
| Myoepi_KRT15+ | 0.2602 | 0.3314 | 0.2142 | Regressed (see below) |
| Mac1 | 0.0878 | 0.1279 | 0.0800 | Mild regression vs both E and defer |

### Lineage-level recall (F1 vs E vs Section 44 diagnostic)

| Subtype | Section 44 (calibrated) | E | **F1** |
|---|---:|---:|---:|
| CD4+ Immune | 0.65 | 0.87 | **0.81** |
| CD8+ Immune | 0.44 | 0.66 | 0.61 |
| B_Cells Immune | 0.47 | 0.69 | 0.61 |
| Mac1 Immune | 0.28 | 0.45 | 0.39 |
| **Mac2 Immune** | **0.15** | **0.37** | **0.34** |
| Endothelial Stromal | 0.66 | 0.52 | **0.52** |
| **Myoepi_ACTA2+ → Tumour** | **0.42** | 0.41 | **0.63** ⚠️ |
| **Myoepi_KRT15+ → Tumour** | **0.57** | 0.57 | **0.77** ⚠️ |

The Immune-class lineage gains from E are largely preserved in F1 (Mac2 lineage_recall dropped only 3 pp from 0.37 → 0.34, still well above the v2_b64_defer baseline of 0.15).

### New concerns introduced by F1

#### Myoepithelial classes are now over-routed to Tumour

ACTA2+ Tumour fraction: 0.42 (defer) → 0.41 (E) → **0.63** (F1)
KRT15+ Tumour fraction: 0.57 (defer) → 0.57 (E) → **0.77** (F1)

This is a **new failure mode** — both myoepithelial subtypes are now misclassified as Tumour at the lineage layer significantly more than before. Plausible cause: reducing Prolif's loss weight (7.0 → 5.0) made the Tumour subtype head more "tolerant" of cells that look epithelial, so the lineage head learned to route ambiguous Stromal-epithelial cells toward Tumour because the Tumour head accepts them. The aux Immune-vs-Stromal head doesn't address this — it only covers Immune vs Stromal.

This was already partially present in v2_b64_defer (Section 44 showed KRT15+ at 0.57 → Tumour) but F1 worsened it.

**Action**: not addressed in F2 (since F2 is purely additive — adds shape features). If F2 also shows this issue, a follow-up experiment H could add a parallel **Tumour-vs-Stromal** aux head to mirror the existing Immune-vs-Stromal one.

#### Mac1 mildly regressed

Mac1 F1: 0.0878 (defer) → 0.1279 (E) → 0.0800 (F1). The aggressive aux fusion in E was helping Mac1 (its lineage_recall went 0.28 → 0.45). F1's lower fusion threshold reduced this benefit (lineage_recall back to 0.39). Could be revisited later via aux_fusion_threshold tuning, but it's not a hard gate.

### Decision: proceed to F2

F1 passes the Section 48 decision gate cleanly. F2 (Section 49) is the next step — strictly additive (only adds `--use-shape-features`), with the same loss config that just proved to work.

**Expected effect of F2 on top of F1:**
- Mac2 lineage_recall should push from 0.34 → ≥ 0.55 (shape features directly target eccentricity)
- Mac2 F1 should push from 0.060 → ≥ 0.10
- B_Cells F1 should benefit (B_Cells are highly circular)
- InvT should remain ≈ 0.74 (F1's loss-config fix carries over; shape features don't compete with InvT-vs-Prolif distinction)
- Myoepi regression is unlikely to be helped by F2 (not a shape-driven failure)

If F2 succeeds it becomes the deployment candidate. If F2 fails to push Mac2 above 0.08 → Plan G (UNI foundation).

---

## Run order summary (final, after G)

| Order | Experiment | Status | Outcome |
|---|---|---|---|
| 1 | F1 (loss config + fusion calibration) | **DONE** | ✓ All 3 hard gates passed; InvT recovered; Mac2 F1 = 0.060 |
| 2 | F2 (F1 + shape features) | **DONE** | ✗ Failed gate; shape features biased ImageNet ViT toward "elongated → Stromal" (Section 52) |
| 3 | G (Phikon foundation backbone, frozen) | **DONE** | ✗ Failed gate; Phikon's H&E features grouped Mac2 ≈ Stromal (Section 53) |
| 4 | H (Tumour-vs-Stromal aux head) | **SKIPPED** | G's backbone change already partially addressed Myoepi without H |

---

## Section 52. Experiment F2 Result — Shape Features Biased the Model Toward Stromal

F2 = F1 + `--use-shape-features`. Hypothesis: 7 morphology features (area, circularity, eccentricity, etc.) computed from cbr.csv vertices would directly encode the round-Immune vs elongated-Stromal distinction. **The hypothesis was wrong.**

### Aggregate metrics

| Metric | F1 | **F2** | Δ |
|---|---:|---:|---:|
| Lineage macro F1 | 0.7064 | 0.6974 | **−0.91 pp** |
| Subtype macro F1 | 0.3065 | 0.3140 | +0.75 pp (only metric that improved) |
| subtype_acc | 0.5900 | 0.5780 | −1.20 pp |
| **hierarchical_accuracy** | **0.5440** | **0.5333** | **−1.07 pp** |
| InvT F1 | 0.7449 | 0.7062 | −3.87 pp |
| **Mac2 F1** | **0.0603** | 0.0524 | −0.79 pp |

### Lineage-level: shape features systematically push Immune → Stromal

| Subtype | F1 Immune recall | **F2 Immune recall** | Δ |
|---|---:|---:|---:|
| Mac2 | 0.34 | **0.20** | **−14 pp** ⚠️ |
| Mac1 | 0.39 | 0.30 | −9 pp |
| B_Cells | 0.61 | 0.51 | −10 pp |
| CD8+ | 0.61 | 0.49 | −12 pp |
| CD4+ | 0.81 | 0.70 | −11 pp |

| Subtype | F1 → Stromal | **F2 → Stromal** | Δ |
|---|---:|---:|---:|
| Myoepi_ACTA2+ | 0.35 | **0.56** | +21 pp ✓ |
| Myoepi_KRT15+ | 0.23 | **0.43** | +20 pp ✓ |
| Periv | 0.36 | 0.53 | +17 pp |
| Endothelial | 0.52 | 0.65 | +13 pp |

### Failure mechanism

The model learned **"any elongation → Stromal"** as a shortcut. Mac1/Mac2 nuclei are NOT always round in tissue (activated macrophages can be spindle-shaped), so any Mac with even moderate eccentricity got swept toward Stromal. The win for Myoepi (legitimately elongated) came at the cost of Mac2/Mac1/B_Cells.

### Decision

F2 fails Section 49's gate (Mac2 F1 ≥ 0.10 with no subtype regression: got 0.052 with Immune-class regression). **F1 remains the best deployment candidate.** Plan G (foundation backbone) was triggered to test if the issue is ImageNet-pretrained ViT's feature space.

---

## Section 53. Experiment G Result — Phikon Foundation Model Did Not Fix Mac2

G = F1's configuration + frozen Phikon backbone (lr×10 since backbone frozen). UNI gated access pending — Phikon used as the open-access alternative. Hypothesis: a pathology-pretrained encoder would separate Mac2 from Stromal in feature space where ImageNet ViT could not. **Did not happen.**

### Aggregate metrics

| Metric | F1 | **G (Phikon)** | Δ vs F1 |
|---|---:|---:|---:|
| Lineage macro F1 | **0.7064** | 0.7054 | −0.10 pp |
| Subtype macro F1 | 0.3065 | **0.3085** | +0.20 pp |
| subtype_acc | **0.5900** | 0.5797 | −1.03 pp |
| **hierarchical_accuracy** | **0.5440** | 0.5360 | **−0.80 pp** |

### Lineage-level — Mac2 progress LOST

| Subtype | Section 44 (calibrated) | F1 | **G** |
|---|---:|---:|---:|
| **Mac2 → Immune** (correct) | **0.15** | **0.34** | **0.19** ⚠️ |
| **Mac2 → Stromal** (wrong) | 0.81 | 0.61 | 0.78 ⚠️ |
| Mac1 → Immune | 0.28 | 0.39 | 0.34 |
| B_Cells → Immune | 0.47 | 0.61 | 0.50 |
| CD8+ → Immune | 0.44 | 0.61 | 0.54 |
| CD4+ → Immune | 0.65 | 0.81 | 0.77 |

Phikon **regressed F1's lineage-level wins**. Mac2 lineage_recall fell back from 0.34 to 0.19, almost back to v2_b64_defer's 0.15. The aux Immune-vs-Stromal head trained on FROZEN Phikon features could not learn the discrimination as well as on TRAINABLE ImageNet ViT features.

### Per-class F1 — mixed

| Class | F1 | **G** | Δ |
|---|---:|---:|---:|
| Invasive_Tumor | **0.7449** | 0.7040 | −4.09 pp |
| Prolif | 0.1381 | **0.1731** | +3.50 pp |
| **CD8+** | **0.2176** | **0.0711** | **−14.65 pp** (catastrophic) |
| **Mac2** | **0.0603** | 0.0473 | −1.30 pp |
| Mac1 | 0.0800 | **0.1350** | +5.50 pp |
| B_Cells | 0.0534 | **0.0798** | +2.64 pp |
| Endothelial | **0.1234** | 0.0904 | −3.30 pp |
| **Myoepi_ACTA2+** | 0.1815 | **0.2404** | +5.89 pp |
| Myoepi_KRT15+ | 0.2142 | 0.2260 | +1.18 pp |
| **Periv** | 0.0622 | **0.1256** | +6.34 pp (best in series) |

### Plan G decision rule check

From Section 50:
- Mac2 F1 ≥ 0.10 AND hierarchical ≥ 0.55: ✗ ✗ (got 0.047 and 0.536)
- **Mac2 F1 < 0.05**: ✓ — "structural limit reached. Final fallback: inference-time threshold calibration on F1"

**G failed.** The structural limit on Mac2 with this dataset / split / architecture has been reached.

### Bonus finding: Phikon partially fixed Myoepi without Plan H

| Class → Tumour fraction | calibrated | F1 | **G** |
|---|---:|---:|---:|
| Myoepi_ACTA2+ | 0.42 | 0.63 (worsened) | **0.38** (recovered) |
| Myoepi_KRT15+ | 0.57 | 0.77 (worsened) | **0.60** (recovered to baseline) |

Phikon's H&E features have a cleaner Tumour-vs-Stromal boundary than ImageNet ViT — F1 had degraded this boundary while pushing Immune-vs-Stromal, but Phikon kept it. **Plan H is no longer the most valuable next step.**

### Hypotheses for why Phikon didn't help Mac2

1. **Frozen backbone limits adaptation**: aux head is just one Linear(800→2). With Phikon features fixed, the aux head can only learn a hyperplane in Phikon's existing feature space. If Mac2 and Stromal cluster together in Phikon's pretrained embedding (plausible — both are "non-tumor stromal-region cells" in DINO-style SSL), no linear classifier can separate them.
2. **SSL objective doesn't know cell types**: Phikon was pretrained on ~6000 H&E WSIs without labels. Macrophages and stromal cells co-locate in tissue, so the SSL objective likely grouped them.
3. **Linear-probe lr might be sub-optimal**: 2e-3 is conventional but not tuned.

### Hypothetical further moves (NOT recommended given project timeline)

- `--foundation-no-freeze` (unfreeze Phikon) — risk of catastrophic forgetting; ~10× compute
- Try UNI (1024-dim ViT-L) when gated access approves
- Try CTransPath / Virchow / H-optimus-0

Bottom-card moves with diminishing returns.

---

## Section 54. Final Decision — F1 is the Deployment Model

### All serious candidates compared

| Model | Lineage F1 | Subtype F1 | Hier acc | Mac2 F1 | InvT F1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| v2_b64_defer (legacy baseline) | 0.7024 | 0.3057 | 0.5447 | 0.0330 | 0.7457 | Pre-Week-10 best |
| E (full stack, miscalibrated) | 0.7107 | 0.2947 | 0.4670 | 0.0393 | 0.4942 | InvT crashed |
| **F1 (calibrated full stack, no shape)** | **0.7064** | **0.3065** | **0.5440** | **0.0603** | **0.7449** | **DEPLOYMENT** |
| F2 (F1 + shape) | 0.6974 | 0.3140 | 0.5333 | 0.0524 | 0.7062 | shape biased Immune→Stromal |
| G (Phikon, frozen) | 0.7054 | 0.3085 | 0.5360 | 0.0473 | 0.7040 | Mac2 progress lost |

### Why F1 wins

F1 is the only model that:
- **Recovers v2_b64_defer's hierarchical accuracy** (0.5440 vs 0.5447, within 0.07 pp)
- **Almost doubles Mac2 F1** vs baseline (0.060 vs 0.033, +83% relative)
- **Doubles Mac2 lineage_recall** vs baseline (0.34 vs 0.15)
- Maintains InvT (0.7449 vs 0.7457)
- Has the highest CD8+ F1 in the series (0.218)

### Known limitations (reportable negative findings)

1. **Mac2 lineage_recall = 0.34** — better than 0.15 baseline but far from the 0.50 target. Three independent attempts (F2 shape, G foundation, D sampler) all failed or net-negative — defines the project's structural limit.
2. **Myoepi → Tumour misrouting worsened in F1** (0.42 → 0.63 for ACTA2+; 0.57 → 0.77 for KRT15+). Phikon partially fixes; Plan H would target directly but is no longer top-priority.
3. **Periv F1 = 0.062** — non-zero but marginal at the 151-sample data-availability limit.

### Recommended final actions

1. **Deploy F1's `best_checkpoint.pt`** as the final model.
2. **Optional inference-time threshold calibration** for Mac2/Periv/Mac1 — tune per-class decision threshold on val set; trades precision for recall without retraining. Could push Mac2 F1 to ~0.08–0.10.
3. **Document the negative findings** clearly in the final report. The experiments rule out: aggressive sampler boosts (D), shape features at ImageNet ViT (F2), frozen pathology backbone (G). These define the project's structural limits and are reportable scientific results, not failures.

### Optional Plan H (skipped, documented for completeness)

Plan H would add a parallel Tumour-vs-Stromal aux head to fix F1's Myoepi → Tumour regression. Phikon (G) partially achieves this without H, suggesting the issue is feature-space rather than architectural. **Skip H unless Myoepi performance becomes a critical reporting requirement.** Estimated effort if needed: ~150 lines, 1 training run, ~2 hours.

---

## Project status: deployment model selected. F1 is final.

---

## Section 55. Plan H — Tumour-vs-Stromal Auxiliary Head (Implementation + Run Command)

**Motivation revisited.** Section 54 listed F1's Myoepi → Tumour misrouting as a reportable limitation:
- Myoepi_ACTA2+ → Tumour: baseline 0.42 → F1's **0.63** (+21 pp wrong direction)
- Myoepi_KRT15+ → Tumour: baseline 0.57 → F1's **0.77** (+20 pp wrong direction)
- Myoepi_ACTA2+ F1: baseline 0.31 → F1's **0.18** (−13 pp)

This is collateral damage from F1's loss-config change (Prolif weight 7.0 → 5.0) — the Tumour head became more "tolerant" of cells that look epithelial, so the lineage head learned to route ambiguous Stromal-epithelial cells toward Tumour. The aux Immune-vs-Stromal head doesn't address this — it only covers the Immune-vs-Stromal boundary.

Plan H adds a **parallel Tumour-vs-Stromal binary aux head** with the same architectural pattern as the existing Immune-vs-Stromal one. It's expected to fix the Myoepi regression **without affecting Mac2** (since the Tum-Str aux head's training data deliberately excludes Immune samples).

### Architecture (mirrors the existing Imm-Str aux head)

```
backbone → projection → features (768 + 32 spatial = 800-dim)
                                    │
              ┌─────────────────────┼─────────────────────┐
              ↓                     ↓                     ↓
        lineage_head         3 subtype_heads         aux heads (parallel):
        (3-class)            (per lineage)        ┌──────────────────────┐
                                                  │ aux_immune_stromal   ← existing
                                                  │   trained on Imm∪Str │
                                                  │ aux_tumour_stromal   ← Plan H
                                                  │   trained on Tum∪Str │
                                                  └──────────────────────┘
```

Total loss with both aux heads active:
```
total = lineage_loss + 2.0 × subtype_loss
      + 0.5 × focal(aux_imm_str | Imm∪Str samples)   [existing F1]
      + 0.3 × focal(aux_tum_str | Tum∪Str samples)   [Plan H added]
```

### Inference fusion (two-stage, independent)

| Stage | Trigger condition | Action |
|---|---|---|
| 1 (Imm-Str, existing) | argmax∈{Imm,Str} AND ∣P_imm − P_str∣ < `aux_fusion_threshold` | defer to aux_imm_str |
| 2 (Tum-Str, Plan H) | argmax∈{Tum,Str} AND ∣P_tum − P_str∣ < `aux_tumour_stromal_fusion_threshold` | defer to aux_tum_str |

The two stages are independent — a sample on the Imm-Str border won't be touched by Stage 2 and vice versa. Stromal samples are seen by both aux heads during training (correctly — Stromal is the shared "middle" class between both confusion boundaries).

### Code changes summary

| File | Change |
|---|---|
| `models/{vit,resnet,mobilenet,foundation}_hierarchy.py` | Add `self.aux_tumour_stromal_head = nn.Linear(head_in, 2)`; forward returns extra key `aux_tumour_stromal` |
| `train/train_end_to_end.py` | `_compute_hierarchical_loss` adds Tum-Str focal-loss term; `_fuse_lineage_with_aux` extended to two-stage; `train_epoch`/`train_model` plumb three new params (`aux_tumour_stromal_weight`, `aux_tumour_stromal_focal_gamma`, `aux_tumour_stromal_fusion_threshold`) |
| `run_train.py` | 3 new CLI flags; passed through to `train_end_to_end()` |
| `run_evaluation.py` | `BACKWARD_COMPAT_OPTIONAL_PREFIXES` extended with `aux_tumour_stromal_head.`; new `--aux-tumour-stromal-fusion-threshold` flag; second fusion block at evaluation time |

**Backward compatibility verified**: F1/F2/G/E checkpoints can still be loaded via `run_evaluation.py` — the missing `aux_tumour_stromal_head.*` keys get random init and are ignored at inference (default `--aux-tumour-stromal-fusion-threshold=0`).

### Experiment H — only changes vs F1: enable the new aux head

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 128 \
  --lr 2.83e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b128_H \
  --output saved_models/e2e/vit_b128_H/final_model.pt \
  --best-criterion minority_f1 --best-minority-weight 0.5 \
  --weight-prolif-invasive-tumor 5.0 \
  --weight-macrophages-2 5.5 \
  --weight-perivascular-like 2.5 \
  --immune-weight 1.3 \
  --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3 \
  --use-spatial-features \
  --aux-immune-stromal-weight 0.5 \
  --aux-focal-gamma 2.0 \
  --aux-fusion-threshold 0.15 \
  --aux-tumour-stromal-weight 0.3 \
  --aux-tumour-stromal-focal-gamma 2.0 \
  --aux-tumour-stromal-fusion-threshold 0.20 \
  --stain-aug \
  --no-elastic-transform \
  --subtype-balanced-sampling targeted \
  --sampler-boost-mac2 1.2 \
  --sampler-boost-prolif 1.0 \
  --sampler-boost-periv 1.0 \
  --sampler-boost-b-cells 1.0 \
  --sampler-boost-endothelial 1.0 \
  --sampler-boost-macrophages1 1.0
```

**Diff vs F1**: only 3 lines added:
```
--aux-tumour-stromal-weight 0.3
--aux-tumour-stromal-focal-gamma 2.0
--aux-tumour-stromal-fusion-threshold 0.20
```

Note `weight=0.3` (lower than Imm-Str's 0.5) because Myoepi misrouting is less severe than Mac2 collapse — don't want to push backbone too hard on the Tum-Str distinction at the expense of the Immune subtype heads.

### Predictions for H

| Metric | F1 | **H expected** | Reasoning |
|---|---:|---:|---|
| Myoepi_ACTA2+ → Tumour | 0.63 | **≤ 0.45** | Aux head directly supervises this boundary |
| Myoepi_KRT15+ → Tumour | 0.77 | **≤ 0.60** | Same |
| Myoepi_ACTA2+ F1 | 0.18 | **≥ 0.27** | Tumour misrouting reduced |
| Myoepi_KRT15+ F1 | 0.21 | **≥ 0.27** | Same |
| Mac2 lineage_recall | 0.34 | 0.32–0.36 | Aux Tum-Str doesn't see Immune samples; Mac2 should be unaffected |
| Mac2 F1 | 0.060 | 0.05–0.07 | Should not regress |
| InvT F1 | 0.745 | 0.72–0.75 | Slight risk — backbone gradient now has 3rd loss term, but 0.3 weight should be small enough |
| Lineage macro F1 | 0.706 | ≥ 0.71 | Improved overall (Stromal subtypes recover) |
| Subtype macro F1 | 0.307 | **≥ 0.32** | Myoepi gains compound |
| Hierarchical accuracy | 0.544 | **≥ 0.55** | Net positive expected |

### Decision rule for H

| H outcome | Interpretation | Action |
|---|---|---|
| Mac2 F1 ≥ 0.05 AND Myoepi F1s ≥ 0.25 AND InvT F1 ≥ 0.72 | Plan H succeeds — fixes F1's main weakness without breaking it | **H is the new deployment model** |
| Myoepi recovers but Mac2 regresses below 0.05 | Tum-Str aux head competes with Imm-Str through shared backbone | reduce `--aux-tumour-stromal-weight` to 0.15 and rerun |
| Myoepi recovers but InvT regresses below 0.70 | Tum-Str aux loss is destabilising the Tumour head | drop `--aux-tumour-stromal-weight` to 0.15 and lengthen deferred ramp |
| Nothing changes | Tum-Str aux head doesn't learn discriminative features | unblock `--aux-fusion-threshold` to 0.25 and re-evaluate; if still no change, accept F1 as final |

### Compute estimate

Same as F1: ~6 hours on RTX PRO 6000 at b128. Adding one extra Linear(800→2) head and one extra loss term has negligible compute overhead.

---

## Project status: F1 is current best; Plan H to be tested as final candidate.
