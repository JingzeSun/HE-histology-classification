# Stagewise 13-Class ResNet18 Experiment Record

Stagewise hierarchical cell classification on Xenium H&E patches under the
13-class schema and spatial train/val/test split. This document mirrors the
structure of `results/e2e/E2E_PLAN_13CLS.md`, but focuses on the ResNet18
stagewise track.

---

## Context

The final schema uses 13 clean classes after merging CD4+ and CD8+ T cells into
one `T_Cells` class.

| Lineage | Subtypes |
|---|---|
| Tumour (4) | Invasive_Tumor, Prolif_Invasive_Tumor, DCIS_1, DCIS_2 |
| Immune (4) | T_Cells, B_Cells, Macrophages_1, Macrophages_2 |
| Stromal (5) | Endothelial, Myoepi_ACTA2+, Myoepi_KRT15+, Perivascular-Like, Stromal |

All numbers below use the held-out spatial test split unless stated otherwise.
The spatial split prevents neighbouring cells or near-duplicate crops from
appearing across train/validation/test, so the test score is a stricter estimate
than a random stratified split.

The current stagewise split size is:

| Split | Samples |
|---|---:|
| Train | 113286 |
| Val | 23721 |
| Test | 20142 |

---

## Why Stagewise?

A direct 13-class classifier must learn both coarse lineage separation and
fine-grained subtype separation in one head. This creates strong class
competition: for example, `Invasive_Tumor` competes directly with `B_Cells`,
`Endothelial`, and `Stromal`, even though these distinctions happen at different
biological levels.

The stagewise design separates this into two easier problems:

```text
Stage 1: L1 lineage classifier
Immune / Stromal / Tumour

Stage 2: L2 subtype classifiers
Tumour head  -> DCIS_1 / DCIS_2 / Invasive_Tumor / Prolif_Invasive_Tumor
Immune head  -> T_Cells / B_Cells / Macrophages_1 / Macrophages_2
Stromal head -> Endothelial / Myoepi_ACTA2+ / Myoepi_KRT15+ / Perivascular-Like / Stromal
```

This is biologically aligned with the label hierarchy and practically useful
for ResNet18. The L1 model can focus on broad lineage cues, while each L2 model
only learns subtype differences within a single lineage. It also lets us tune
the main bottleneck, L1 routing, separately from subtype-head behaviour.

The final inference uses soft routing:

```text
P(final subtype) = P(lineage) * P(subtype | lineage)
```

Soft routing is preferred over hard routing because it preserves uncertainty
from L1. If the L1 model is unsure between Immune and Stromal, the L2 subtype
probabilities can still contribute instead of discarding all non-argmax lineages.

---

## Evaluation Summary

### Evaluation 1 - Stagewise ablation on spatial test

| Run | Main change | Hier Acc | Lineage F1 | Subtype F1 | Lineage Acc | Subtype Acc | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| `jianhao_baseline_test` | Stagewise ResNet18 baseline | 0.5869 | 0.6978 | 0.3043 | 0.7468 | 0.6196 | 0.1179 |
| `A2_tta_test` | + hflip TTA | 0.5966 | 0.7069 | 0.3098 | 0.7570 | 0.6273 | 0.1094 |
| `B1_ema_test` | + EMA | 0.5687 | 0.6906 | 0.3150 | 0.7394 | 0.6087 | 0.0877 |
| `C_spatial_test` | + spatial neighbour features | 0.6084 | 0.7130 | 0.3115 | 0.7599 | 0.6515 | 0.0519 |
| Final 8-L1 ensemble | + L1 shape feature and multi-seed L1 ensemble | **0.6148** | **0.7226** | 0.3105 | **0.7641** | **0.6574** | **0.0246** |

The largest stable gain comes from `C_spatial`: adding neighbourhood metadata
improves both hierarchical accuracy and calibration. The final multi-seed L1
ensemble adds a smaller but consistent gain on top.

### Evaluation 2 - Stagewise vs flat / E2E alternatives

| Pipeline | Final / Hier Acc | Lineage F1 | Subtype F1 | Notes |
|---|---:|---:|---:|---|
| Flat ViT 13-class | 0.5427 | 0.6552 | **0.3357** | Better macro-F1, weaker final accuracy and lineage accuracy |
| Flat ResNet18 spatial, macro-F1 selection | 0.5849 | 0.6996 | **0.3587** | Same split/features as stagewise; best rare-class balance, weaker final accuracy |
| Flat ResNet18 spatial, accuracy selection | 0.5901 | 0.6958 | 0.3100 | Best flat accuracy, but rare classes collapse |
| E2E ViT soft-flat | 0.5999 | 0.6938 | 0.3235 | Strong E2E baseline, but below final stagewise accuracy |
| Stagewise ResNet18 `C_spatial` | 0.6084 | 0.7130 | 0.3115 | Best reproducible single stagewise recipe |
| Final stagewise ResNet18 | **0.6148** | **0.7226** | 0.3105 | Best accuracy-oriented ResNet18 result |

The controlled Flat ResNet18 baseline is the cleanest comparison for the
stagewise claim because it uses the same 13-class schema, same spatial split,
same ResNet18 backbone, same spatial feature branch, same weak augmentation, and
same hflip TTA. Even with accuracy-based checkpoint selection, the flat ResNet18
baseline reaches only 0.5901, while the final stagewise ResNet18 reaches 0.6148.

Stagewise does not maximise subtype macro-F1. Instead, it gives the best
accuracy-oriented result: it improves lineage routing and final joint prediction.
This is why we use stagewise as the ResNet18 deployment track.

### Evaluation 3 - Original checkpoint note

The `jianhao_original_test` checkpoint reached higher test accuracy:

| Run | Hier Acc | Lineage F1 | Subtype F1 | Lineage Acc | Subtype Acc |
|---|---:|---:|---:|---:|---:|
| `jianhao_original_test` | 0.6276 | 0.7838 | 0.3787 | 0.8219 | 0.6471 |

However, this checkpoint could not be reproduced consistently inside the current
training setup and branch. For the final report, we therefore separate it from
the reproducible C-spatial experiment chain. It is useful as an upper reference,
but the final selected recipe is the reproducible stagewise ResNet18 pipeline.

### Evaluation 4 - Accuracy vs rare-class macro-F1 trade-off

| Run | Hier Acc | Subtype Acc | Subtype Macro-F1 | Decision |
|---|---:|---:|---:|---|
| Final 8-L1 + original C-spatial L2 | **0.6148** | **0.6574** | 0.3105 | Final accuracy-oriented model |
| L2 rare-fix mild | 0.5979 | 0.6364 | **0.3384** | Analysis model only |

The rare-fix model improves macro-F1 and recovers some collapsed minority
classes, but it drops hierarchical accuracy by 1.69 percentage points. This
confirms that rare-class weighting is a real trade-off rather than a free gain.
We keep the original C-spatial L2 heads for the final accuracy-oriented model.

---

## Run Plan and Experiment Record

Each experiment is recorded with:

```text
Pain point -> Change -> Expected effect -> Actual effect -> Verdict
```

### Step 1 - Stagewise baseline

#### Pain point

A flat 13-class model mixes lineage-level and subtype-level decisions in one
classifier. This is hard for ResNet18 and creates unnecessary competition
between biologically unrelated classes.

#### Change

Use a modular stagewise hierarchy:

```text
L1: Immune / Stromal / Tumour
L2: one subtype classifier per lineage
```

#### Expected effect

The model should achieve better final joint accuracy than a flat classifier
because each head solves a smaller, more coherent problem.

#### Actual effect

The stagewise baseline reached:

| Metric | Value |
|---|---:|
| Hierarchical accuracy | 0.5869 |
| Lineage macro-F1 | 0.6978 |
| Subtype macro-F1 | 0.3043 |
| Lineage accuracy | 0.7468 |
| Subtype accuracy | 0.6196 |

This already exceeds the flat ViT final accuracy of 0.5427, although the flat
model has higher subtype macro-F1.

#### Verdict

Keep stagewise as the ResNet18 track. It is better suited for final joint
prediction, even if rare-class macro-F1 remains difficult.

---

### Step 2 - Test-time augmentation

#### Pain point

Cell crops have no guaranteed canonical orientation. A single forward pass can
be sensitive to horizontal orientation.

#### Change

Add horizontal flip TTA at evaluation time and average logits over the original
and flipped image.

#### Expected effect

TTA should reduce prediction variance and provide a small, low-risk improvement.

#### Actual effect

| Metric | Baseline | + TTA | Delta |
|---|---:|---:|---:|
| Hierarchical accuracy | 0.5869 | 0.5966 | +0.97 pp |
| Lineage macro-F1 | 0.6978 | 0.7069 | +0.91 pp |
| Subtype macro-F1 | 0.3043 | 0.3098 | +0.55 pp |
| Lineage accuracy | 0.7468 | 0.7570 | +1.01 pp |

#### Verdict

Keep TTA. It gives a consistent gain without retraining.

---

### Step 3 - EMA

#### Pain point

Training checkpoints can be noisy, and EMA often stabilises final weights.

#### Change

Train with exponential moving average over model parameters and evaluate the
EMA-averaged checkpoint.

#### Expected effect

EMA should improve generalisation and reduce checkpoint noise.

#### Actual effect

| Metric | + TTA | + EMA | Delta |
|---|---:|---:|---:|
| Hierarchical accuracy | 0.5966 | 0.5687 | -2.79 pp |
| Lineage macro-F1 | 0.7069 | 0.6906 | -1.63 pp |
| Subtype macro-F1 | 0.3098 | 0.3150 | +0.51 pp |
| ECE | 0.1094 | 0.0877 | improved |

EMA improved subtype macro-F1 slightly and reduced calibration error, but it
hurt the main target metric.

#### Verdict

Do not use EMA for the final accuracy-oriented model. Keep it as a note for
macro-F1-oriented analysis.

---

### Step 4 - Spatial neighbour features (`C_spatial`)

#### Pain point

An image crop often contains multiple cells and background tissue. The label
belongs to one target cell, but ResNet18 may attend to neighbours or tissue
context. H&E morphology alone is also weak for Immune/Stromal separation.

#### Change

Use `Data/metadata_code/cbr.csv` to extract cell coordinates and append five
label-free neighbourhood features to the ResNet18 feature vector:

| Feature | Meaning |
|---|---|
| `local_density` | number of nearby cells within a fixed radius |
| `knn_mean_dist` | average distance to nearest neighbours |
| `knn_std_dist` | variation in neighbour distances |
| `neighborhood_eccentricity` | whether neighbours form a compact cluster or elongated structure |
| `knn_max_dist` | radius needed to cover nearest neighbours |

#### Expected effect

Spatial context should improve lineage routing, especially Immune vs Stromal,
because tissue architecture and local cell density carry information not present
in a single crop.

#### Actual effect

| Metric | + TTA | `C_spatial` | Delta |
|---|---:|---:|---:|
| Hierarchical accuracy | 0.5966 | 0.6084 | +1.18 pp |
| Lineage macro-F1 | 0.7069 | 0.7130 | +0.61 pp |
| Subtype macro-F1 | 0.3098 | 0.3115 | +0.17 pp |
| Subtype accuracy | 0.6273 | 0.6515 | +2.42 pp |
| ECE | 0.1094 | 0.0519 | improved |

#### Verdict

Keep spatial features. This was the largest reproducible gain in the stagewise
chain and directly addresses the target-cell-vs-context problem.

---

### Step 5 - Phikon / larger foundation feature test

#### Pain point

ResNet18 may not extract enough fine-grained morphology for rare or ambiguous
subtypes.

#### Change

Evaluate a Phikon-based stagewise model as a higher-capacity pathology
foundation alternative.

#### Expected effect

The stronger visual backbone may improve subtype macro-F1, especially for
minority classes.

#### Actual effect

| Metric | `C_spatial` | Phikon stagewise | Delta |
|---|---:|---:|---:|
| Hierarchical accuracy | 0.6084 | 0.6049 | -0.36 pp |
| Lineage macro-F1 | 0.7130 | 0.7050 | -0.80 pp |
| Subtype macro-F1 | 0.3115 | 0.3200 | +0.86 pp |

Phikon improved subtype macro-F1 but did not improve the final accuracy metric.

#### Verdict

Do not replace ResNet18 for the stagewise track. Phikon is useful evidence that
better features help macro-F1, but the project direction for this branch is the
ResNet18 stagewise pipeline.

---

### Step 6 - L1 shape features and multi-seed ensemble

#### Pain point

E2E performance is highly sensitive to L1 routing. If a true Immune cell is
routed to Stromal or Tumour, the correct Immune subtype is almost impossible to
recover. Single L1 checkpoints also vary with random seed.

#### Change

Add per-cell morphology features from the same `cbr.csv` vertices and ensemble
multiple L1 checkpoints. The final ensemble uses eight L1 models, combining
older spatial L1 checkpoints with new spatial-shape L1 seeds.

#### Expected effect

The ensemble should reduce L1 variance and improve final hierarchical accuracy
without changing the already strong C-spatial L2 heads.

#### Actual effect

| Metric | `C_spatial` | Final 8-L1 ensemble | Delta |
|---|---:|---:|---:|
| Hierarchical accuracy | 0.6084 | 0.6148 | +0.64 pp |
| Lineage macro-F1 | 0.7130 | 0.7226 | +0.96 pp |
| Subtype macro-F1 | 0.3115 | 0.3105 | -0.10 pp |
| Lineage accuracy | 0.7599 | 0.7641 | +0.42 pp |
| Subtype accuracy | 0.6515 | 0.6574 | +0.59 pp |
| ECE | 0.0519 | 0.0246 | improved |

The new L1 seeds had individual L1 test accuracies around 0.744 to 0.756, but
their main value was ensemble diversity rather than single-checkpoint dominance.

#### Verdict

Keep the 8-L1 ensemble as the current final accuracy-oriented stagewise model.
The gain is modest but stable and has no major downside.

---

### Step 7 - L1 calibration

#### Pain point

The L1 model may be biased toward or against certain lineages. A validation-set
logit bias search could improve routing without retraining.

#### Change

Search additive L1 lineage biases on validation set and evaluate the selected
bias on test.

#### Expected effect

Calibration should improve hierarchical accuracy if the L1 probabilities are
miscalibrated.

#### Actual effect

| Metric | 8-L1 uncalibrated | Calibrated | Delta |
|---|---:|---:|---:|
| Hierarchical accuracy | 0.614785 | 0.614835 | +0.005 pp |
| Lineage macro-F1 | 0.7226 | 0.7163 | -0.63 pp |
| Subtype macro-F1 | 0.3105 | 0.3041 | -0.63 pp |
| ECE | 0.0246 | 0.0499 | worse |

The selected bias was:

```text
[Tumour=0.0, Immune=-0.61, Stromal=-0.55]
```

It barely changed the main accuracy and made macro-F1 and calibration worse.

#### Verdict

Reject calibration for the final model. The uncalibrated 8-L1 ensemble is better.

---

### Step 8 - L2 rare-class repair

#### Pain point

Several minority subtypes still collapse or have near-zero F1:
`Prolif_Invasive_Tumor`, `Macrophages_2`, and `Perivascular-Like`. The final
accuracy-oriented model still favours large classes.

#### Change

Train L2 subtype heads with mild class-specific multipliers:

```text
Prolif_Invasive_Tumor = 2.0
Macrophages_2         = 2.0
Perivascular-Like     = 2.0
```

Use deferred weighting and select checkpoints by validation macro-F1.

#### Expected effect

Rare subtype macro-F1 should improve, but overall accuracy may drop because the
model will predict minority classes more often.

#### Actual effect

| Metric | Final 8-L1 + original L2 | L2 rare-fix mild | Delta |
|---|---:|---:|---:|
| Hierarchical accuracy | 0.6148 | 0.5979 | -1.69 pp |
| Subtype accuracy | 0.6574 | 0.6364 | -2.10 pp |
| Subtype macro-F1 | 0.3105 | 0.3384 | +2.79 pp |

Per-class examples:

| Class | Original L2 F1 | Rare-fix F1 |
|---|---:|---:|
| Prolif_Invasive_Tumor | 0.0000 | 0.0908 |
| Macrophages_2 | 0.0000 | 0.0000 |
| Perivascular-Like | 0.0000 | 0.1302 |
| B_Cells | 0.0235 | 0.1512 |
| Endothelial | 0.1055 | 0.1792 |
| Myoepi_ACTA2+ | 0.2260 | 0.3109 |

#### Verdict

Use as an analysis model only. It proves that rare-class weighting can recover
some collapsed classes, but the cost to hierarchical accuracy is too large for
the final accuracy-oriented submission.

---

### Step 9 - Controlled flat ResNet18 baseline

#### Pain point

The stagewise model improved over earlier baselines, but we needed to check
whether the gain came from the hierarchy itself or simply from other ingredients
such as spatial features, weak augmentation, TTA, or the current spatial split.

#### Change

Train a flat 13-class ResNet18 baseline under the same conditions as the
stagewise track:

```text
Backbone: ResNet18
Task: direct flat 13-class subtype classification
Split: same stagewise spatial train/val/test CSVs
Feature branch: same 5-dim spatial neighbour features
Augmentation: flip_only
Class weights: inverse-sqrt
Batch size: 128
Evaluation: hflip TTA
```

Two checkpoint-selection rules were evaluated:

```text
macro-F1 selection -> prioritises rare-class balance
accuracy selection -> prioritises final per-sample accuracy
```

#### Expected effect

If hierarchy is not genuinely useful, a flat ResNet18 with the same split,
spatial features, and evaluation setup should reach a similar final accuracy to
the stagewise model.

#### Actual effect

| Model | Selection | Test Acc | Lineage Acc | Lineage Macro-F1 | Subtype Macro-F1 | ECE |
|---|---|---:|---:|---:|---:|---:|
| Flat ResNet18 spatial | macro-F1 | 0.5849 | 0.7499 | 0.6996 | **0.3587** | 0.0476 |
| Flat ResNet18 spatial | accuracy | 0.5901 | 0.7480 | 0.6958 | 0.3100 | 0.0394 |
| Final stagewise ResNet18 | accuracy-oriented | **0.6148** | **0.7641** | **0.7226** | 0.3105 | **0.0246** |

The accuracy-selected flat baseline improves overall accuracy slightly compared
with the macro-F1-selected flat model, but it collapses several rare classes:

| Class | Flat accuracy-selected F1 |
|---|---:|
| Prolif_Invasive_Tumor | 0.0000 |
| Macrophages_1 | 0.0273 |
| Macrophages_2 | 0.0091 |
| Perivascular-Like | 0.0000 |

The macro-F1-selected flat baseline keeps better rare-class coverage, but its
test accuracy remains below the stagewise model.

#### Verdict

Keep stagewise. This controlled flat ResNet18 experiment is strong evidence that
the hierarchy increases classifiability for the final accuracy-oriented task.
Even when the flat model uses the same spatial split, same spatial features, and
accuracy-based checkpoint selection, it remains 2.47 percentage points below the
final stagewise ResNet18 result.

---

## Final Model Decision

The final selected stagewise ResNet18 recipe is:

```text
8-L1 ensemble
+ original C-spatial L2 heads
+ soft routing
+ hflip TTA
+ no L1 calibration
+ no L2 rare-fix replacement
```

Final held-out spatial test result:

| Metric | Value |
|---|---:|
| Hierarchical accuracy | **0.6148** |
| Lineage macro-F1 | **0.7226** |
| Subtype macro-F1 | 0.3105 |
| Lineage accuracy | **0.7641** |
| Subtype accuracy | **0.6574** |
| ECE | **0.0246** |

This model is selected because it gives the best reproducible accuracy-oriented
stagewise result. The rare-fix model is reported separately as a macro-F1 /
minority-class trade-off experiment.

---

## Main Findings

1. Stagewise is useful because it aligns the model with the biological label
   hierarchy and reduces class competition inside each classifier.
2. The controlled flat ResNet18 baseline confirms that the hierarchy itself is
   useful: with the same split, spatial features, augmentation, and TTA, flat
   ResNet18 reaches 0.5901 accuracy while final stagewise reaches 0.6148.
3. L1 routing is the main bottleneck. Improvements to L1, especially spatial
   features and multi-seed ensembling, translate directly into better E2E
   performance.
4. Spatial neighbour features provide the strongest reproducible gain because
   they compensate for the limitation of single-cell crops.
5. Calibration did not help. The current L1 ensemble is already well calibrated
   enough for the tested bias search.
6. Rare-class weighting improves subtype macro-F1, but it trades away too much
   hierarchical accuracy.
7. The remaining weak classes are mostly rare or morphologically ambiguous in
   H&E: `Macrophages_2`, `Prolif_Invasive_Tumor`, and `Perivascular-Like`.

---

## Commands for Final Reproduction

The pinned final evaluation command is wrapped in:

```bash
bash scripts/run_stagewise_current_best.sh
```

Equivalent expanded command:

```bash
python run_evaluation.py --type 0 \
  --model-dir saved_models/stagewise_spatial \
  --l1-checkpoints \
    saved_models/stagewise_spatial/l1_lineage/best_checkpoint.pt \
    saved_models/stagewise_spatial_retrain_v1/l1_lineage/best_checkpoint.pt \
    saved_models/stagewise_l1_lr5e5_head5e4/l1_lineage/best_checkpoint.pt \
    saved_models/stagewise_l1_jitter005/l1_lineage/best_checkpoint.pt \
    saved_models/stagewise_l1_spatial_shape_full/l1_lineage/best_checkpoint.pt \
    saved_models/stagewise_l1_spatial_shape_seed_4101/l1_lineage/best_checkpoint.pt \
    saved_models/stagewise_l1_spatial_shape_seed_4102/l1_lineage/best_checkpoint.pt \
    saved_models/stagewise_l1_spatial_shape_seed_4103/l1_lineage/best_checkpoint.pt \
  --save-dir results/stagewise/C_l2_l1_multiseed_shape_seeds_4101_4102_4103 \
  --routing soft \
  --tta hflip \
  --batch-size 128 \
  --num-workers 8
```

The controlled flat ResNet18 baseline can be reproduced with:

```bash
bash scripts/train_flat_resnet_baseline.sh
```

This default command trains the accuracy-selected flat baseline and writes:

```text
saved_models/flat/resnet_spatial_baseline_accuracy
results/flat/resnet_spatial_baseline_accuracy
```

The macro-F1-selected flat baseline can be reproduced with:

```bash
SELECTION_METRIC=macro_f1 bash scripts/train_flat_resnet_baseline.sh
```

---

## Next Possible Work

The most promising low-risk extension is validation-based L1 ensemble pruning or
weighted averaging. The current 8-L1 ensemble uses simple averaging; a validation
search over checkpoint subsets or per-checkpoint weights may recover a small
extra gain without retraining.

The next model-level extension would be multi-radius spatial features, e.g.
features at radius 50, 100, and 200 or k=5, 10, and 20. This could separate
very local cell morphology from broader tissue architecture, but it is a larger
feature-engineering change and should be tested carefully against overfitting.
