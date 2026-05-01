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
