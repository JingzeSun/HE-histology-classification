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

```bash
python3 baseline/run_train.py \
  --model vit --head linear \
  --epochs 30 --batch-size 64 \
  --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --checkpoint-dir saved_models/e2e/vit_b64_E \
  --output saved_models/e2e/vit_b64_E/final_model.pt \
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
  --sampler-boost-mac2 1.3 \
  --sampler-boost-prolif 1.3 \
  --sampler-boost-periv 1.5 \
  --sampler-boost-b-cells 1.2 \
  --sampler-boost-endothelial 1.2 \
  --sampler-boost-macrophages1 1.2
```

Note: GaussianBlur is kept (it simulates microscope defocus, doesn't harm shape). Only Elastic is dropped.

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
huggingface-cli login
huggingface-cli download MahmoodLab/UNI \
  --local-dir ./pretrained/uni \
  --local-dir-use-symlinks False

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
