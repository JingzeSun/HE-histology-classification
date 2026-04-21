# Changelog

All notable changes to the DATA3888 hierarchical H&E cell classification project are documented here.

---

## [v0.6.0] — 2026-04-22 — E2E Training/Evaluation Overhaul, Leakage-Safe Split, and Experiment Framework

### Changes

#### Defaults and model-selection policy
- **Default subtype head remains `linear`** for baseline training/evaluation (`--head linear` by default).
- Best-checkpoint selection is now configurable via `--best-criterion` with support for:
  - `weighted_acc`
  - `weighted_f1`
  - `loss`
- **New default best policy**: `weighted_f1` with equal weights (`--best-lineage-weight 0.5`, `--best-subtype-weight 0.5`).

#### Checkpoint policy simplification
- Removed per-epoch checkpoint artifacts (`checkpoint_epoch*.pt`) from normal training flow.
- Training now keeps only:
  - `last_checkpoint.pt` (latest state, overwritten each epoch)
  - `best_checkpoint.pt` (according to selected best criterion)
- Final model file (`--output`) is still saved after training.

#### Resume and save robustness
- If `--resume` already reached target `--epochs`, training loop is skipped and the loaded model is directly saved as final output.
- Final output path now auto-creates parent directory before saving (prevents runtime failure on missing dirs).
- Resume loading improved with fallback search over nearby checkpoint candidates when a resume file is invalid/corrupted.

#### Leakage-safe split integration
- Added spatial split support for baseline data loading using metadata coordinates (`Data/metadata_code/cbr.csv`).
- New loader/training controls:
  - `--split-mode {spatial,random}`
  - `--spatial-tile-size`
  - `--metadata-dir`
  - `--split-export`
- Spatial split groups nearby cells to reduce train/val leakage risk.

#### Long-tail, regularisation, and ablation controls
- Added configurable training knobs for single-variable experiments:
  - `--focal-gamma`
  - `--label-smoothing`
  - `--weight-decay`
  - `--grad-clip-norm`
  - deferred reweighting: `--deferred-reweight-start`, `--deferred-reweight-ramp-epochs`
  - multi-scale aug: `--multiscale-train`, `--multiscale-sizes`, `--crop-scale-min`, `--crop-scale-max`
  - optional ViT backbone init: `--dino-init`

#### Evaluation pipeline updates
- Evaluation now accepts head and split-alignment options:
  - `--head`
  - `--split-mode`, `--spatial-tile-size`, `--metadata-dir`
- Weight loading made robust for both raw `state_dict` and container checkpoints (`model_state`/`state_dict` keys).
- Fixed non-UTF-8 character issue in evaluation plotting title.

#### Output root alignment
- Baseline config now prefers project-root directories for defaults:
  - `Data/`
  - `saved_models/`
  - `results/`
- Falls back to `baseline/` local dirs when project-root paths do not exist.

#### Tooling and documentation additions
- Added `baseline/suggest_weights.py` to suggest class-weight flags from evaluation summary (optionally with PCA overlap hints).
- Added `EXPERIMENT_PLAYBOOK.md` with single-variable ablation matrix, expected effects, fallback logic, and command templates.
- README refreshed to reflect current training/evaluation parameters and checkpoint policy.

---

## [v0.5.0] — 2026-04-20 — Project Restructure & Per-Subtype Weighting

### Changes

#### Project structure
- **Deleted** top-level `models/`, `train/`, `evaluation/`, `run_train.py`, `run_evaluation.py`, `config.py`, `data_utils.py`, `test_quick.py`, `test_speed.py`.
- Reorganised into two self-contained folders:
  - `baseline/` — end-to-end hierarchical training (ViT / ResNet18 / MobileNetV2).
  - `hierarchical/` — stagewise training (`step1_split.py` + `step2_train.py`), renamed from `hierarchical_resnet/`.
- Added `install.sh` and root-level `requirements.txt` for server setup (CUDA 12.8).

#### `baseline/run_train.py`
- Added 14 per-subtype class-weight CLI arguments (`--weight-invasive-tumor`, `--weight-prolif-invasive-tumor`, `--weight-dcis-1`, `--weight-dcis-2`, `--weight-cd4-t-cells`, `--weight-cd8-t-cells`, `--weight-b-cells`, `--weight-macrophages-1`, `--weight-macrophages-2`, `--weight-endothelial`, `--weight-myoepi-acta2`, `--weight-myoepi-krt15`, `--weight-perivascular-like`, `--weight-stromal`).
- Builds `subtype_class_weights` dict (keyed by lineage index) and passes it to `train_end_to_end()`.

#### `baseline/train/train_end_to_end.py`
- `_compute_hierarchical_loss()`: added `subtype_class_weights` parameter; passes per-class weight tensor to `F.cross_entropy()` for each lineage head.
- `train_epoch()`, `train_model()`: propagate `subtype_class_weights` through call chain.

#### `hierarchical/step2_train.py` (formerly `hierarchical_resnet/step2_train.py`)
- **Added ViT-B/16 backbone support** alongside existing ResNet-18.
- Added `build_backbone(backbone_name, num_classes)` factory: supports `'resnet18'` and `'vit_b16'` (torchvision pretrained ImageNet1K_V1).
- Added `get_optimizer(backbone_name, model)` for differential learning rates (backbone LR vs. head LR).
- Interactive prompt at startup: user selects backbone before selecting which models to train.
- Output directories now include backbone suffix (e.g. `h_model_outputs/flat_vit_b16/`).

#### `README.md`
- Rewritten from stub to full documentation covering both `baseline/` and `hierarchical/` pipelines, parameters, and usage examples.

---

## [v0.4.0] — 2026-04-19 — Architecture & Training Improvements

### Problems
1. **Subtype heads too shallow**: All three lineage subtype heads were single linear layers (`dim → num_classes`), providing insufficient capacity for fine-grained subtype discrimination — especially for immunophenotypically similar subtypes (CD4+ vs CD8+ T-cells, Macrophages vs Mast cells).
2. **No early stopping**: Training ran for a fixed number of epochs with no validation-based stopping criterion, risking wasted computation and overfitting on longer runs.
3. **WeightedRandomSampler bug**: Sample weights were keyed only on `subtype_idx`, which collides across lineages (e.g., Immune lineage subtype-0 and Stromal lineage subtype-0 shared the same weight bucket), causing incorrect oversampling.
4. **Weak training augmentation**: Only `RandomHorizontalFlip` was applied during training — insufficient for H&E staining variability.
5. **GradCAM not suited for ViT**: GradCAM was designed for CNN spatial feature maps. On ViT's `conv_proj` layer (768-channel 14×14 token map), gradient-weighted pooling produces noisy and unstable heatmaps.

### Changes

#### `models/vit_hierarchy.py`
- Added `_make_subtype_head()` factory function.
- **Tumour head** (2 classes): replaced `Linear(dim, 2)` with `Linear(dim, 256) → GELU → Dropout(0.3) → Linear(256, 2)`.
- **Immune head** (5 classes): replaced `Linear(dim, 5)` with `Linear(dim, 512) → GELU → Dropout(0.3) → Linear(512, 256) → GELU → Dropout(0.3) → Linear(256, 5)`.
- **Stromal head** (5 classes): same deeper MLP structure as Immune head.
- All three CNN models (`resnet_hierarchy.py`, `mobilenet_hierarchy.py`) unchanged — only ViT updated.

#### `train/train_end_to_end.py`
- Added `patience` parameter (default `10`) to `train_model()`.
- Training loop now tracks `no_improve` counter; stops early if val loss does not decrease for `patience` consecutive epochs.
- Prints `"No improvement for N/patience epochs"` on each plateau epoch.

#### `run_train.py`
- Added `--patience` CLI argument (default `10`).
- Passed through to `train_end_to_end()`.

#### `data_utils.py`
- **WeightedRandomSampler fix**: changed weight key from `subtype_idx` to `(lineage_idx, subtype_idx)` pair, ensuring each class is genuinely up-/down-sampled independently across lineages.
- **Augmentation upgrade**: training transform now includes `RandomResizedCrop(scale=0.8–1.0)` + `RandomHorizontalFlip` + `RandomVerticalFlip` + `RandomRotation(90°)` + `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05)` (previously only `RandomHorizontalFlip`).

#### `evaluation/gradcam.py`
- Added `ScoreCAM` class (gradient-free):
  - Captures activation map from `target_layer` in a single forward pass.
  - Selects top-K channels (default 64) by mean absolute activation to limit inference cost.
  - Upsamples each channel to input resolution, normalises to [0, 1], runs masked inputs through the model in mini-batches (default batch 16), scores by softmax probability of predicted class.
  - Produces final heatmap as weighted sum of channel masks → ReLU → normalise.
  - No persistent gradient hooks; `release()` is a no-op.
- Retained `GradCAM` class for backward compatibility.

#### `run_evaluation.py`
- Replaced `GradCAM` import and usage with `ScoreCAM`.
- Output filenames changed from `gradcam_{model}_{n}_{class}.png` to `scorecam_{model}_{n}_{class}.png`.

### Expected Impact
- Deeper subtype heads should improve performance on hard classes (CD4+_T_Cells F1=0.227, Macrophages F1≈0.45).
- Fixed sampler ensures rare subtypes (Mast_Cells ~39 val samples, Perivascular-Like ~180) receive proportional training exposure.
- Score-CAM heatmaps on ViT are expected to be significantly more interpretable than GradCAM, as attention globally covers relevant tissue regions without gradient noise.
- **Requires full retraining** — new subtype head architecture is incompatible with previously saved weights (`vit_hierarchical.pt`).

---

## [v0.3.0] — 2026-04-18 — Dynamic LR Reversion & Git Merge

### Problems
1. **Dynamic LR adjustment degraded accuracy**: `adjust_hyperparameters_dynamically()` was called inside the epoch loop and aggressively modified the learning rate mid-training, overriding the cosine warmup scheduler and causing unstable convergence. Evaluation on the `vit_hierarchical_2` checkpoint showed worse metrics than the original checkpoint.
2. **Teammate's commits needed merging**: Branch `jingze` diverged from `main` (teammates added `split.py` and an updated `train.py`).

### Changes

#### `train/train_end_to_end.py`
- Removed `adjust_hyperparameters_dynamically(optimizer, scheduler, history, epoch)` call from inside the epoch training loop.
- Retained `analyze_training_and_suggest_hyperparameters(...)` call after the loop (diagnostic only, no LR mutations).
- Fixed missing `def` keyword on `analyze_training_and_suggest_hyperparameters` function definition.
- Added missing `import numpy as np`.

#### Git
- Branch `jingze` created from local commits (23 files).
- Merged `jingze` → `main` preserving teammate's `split.py` and `train.py`.
- `.gitignore` updated to exclude `.venv/`, `Data/`, `saved_models/`, `w5_SampleAnalysis/`.
- Force-pushed clean history after removing accidentally committed `saved_models/*.pt` files.

### Result
- Reverted to `vit_hierarchical.pt` (original checkpoint, no dynamic LR), which achieves the baseline metrics shown in v0.2.0.
- Codebase now merged with teammate's contributions.

---

## [v0.2.0] — 2026-04-18 — Evaluation Pipeline Fixes & GradCAM Improvement

### Problems
1. **Stromal confusion matrix missing**: `confusion_subtype_stromal.png` was never generated. The bug was using a fake global index offset to filter `subtype_targets` instead of filtering by `lineage_targets == lin_idx`.
2. **GradCAM crash**: `name 'Image' is not defined` — `from PIL import Image` was missing from `run_evaluation.py` imports, causing the side-by-side CAM rendering to fail.
3. **GradCAM output was single overlay only**: No way to compare the original patch against the heatmap.

### Changes

#### `run_evaluation.py`
- Added `from PIL import Image` to imports.
- Fixed Stromal confusion matrix: now filters with `mask = lineage_targets == lin_idx` (correct local index approach) for all three lineages.
- GradCAM output upgraded to side-by-side composite: creates a `Image.new("RGB", width*2+10, height)` canvas, pastes original image (left) and CAM overlay (right) with a 10px white gap.
- Added `from sklearn.metrics import confusion_matrix as sk_confusion_matrix`.

### Result
- All three subtype confusion matrices now generated: `confusion_subtype_tumour.png`, `confusion_subtype_immune.png`, `confusion_subtype_stromal.png`.
- GradCAM images are now a side-by-side pair (original + heatmap overlay) for clearer visual interpretation.

---

## [v0.1.0] — 2026-04-17 — Baseline ViT End-to-End Model

### Description
Initial trained end-to-end hierarchical ViT-B/16 model with three lineage heads and per-lineage subtype heads. Evaluation performed on the full validation set.

### Baseline Evaluation Metrics (`saved_models/vit_hierarchical.pt`)

| Metric | Value |
|---|---|
| Lineage Macro F1 | 0.7655 |
| Lineage Balanced Accuracy | 0.7607 |
| Lineage Top-2 Accuracy | 0.9687 |
| Subtype Macro F1 | 0.5283 |
| Lineage Accuracy | 0.7893 |
| Subtype Accuracy | 0.6479 |
| Hierarchical Accuracy | 0.6411 |
| ECE | 0.0409 |

### Per-Class Subtype F1 (Tumour + Immune, first 5 global classes)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| DCIS | 0.660 | 0.655 | 0.657 | 7,722 |
| Invasive_Tumor | 0.718 | 0.784 | 0.750 | 9,897 |
| B_Cells | 0.350 | 0.280 | 0.311 | 2,059 |
| CD4+_T_Cells | 0.299 | 0.183 | 0.227 | 2,711 |
| CD8+_T_Cells | 0.672 | 0.722 | 0.696 | 8,320 |

### Key Weaknesses Identified
- **Immune → Stromal misclassification**: 2,279 Immune samples predicted as Stromal (Immune recall = 59.2%).
- **CD4+_T_Cells**: F1 = 0.227 — near-random discrimination from other Immune subtypes.
- **Macrophages**: predicted as Mast_Cells 890 times vs 474 correct predictions.
- **Perivascular-Like (Stromal)**: only 21/180 correct (12% recall).
- **ECE = 0.041**: well-calibrated overall — a strength of the model.

### Architecture
- Backbone: `vit_b_16` pre-trained on ImageNet1K
- Shared projection: `LayerNorm(768) → Linear(768, 768) → GELU`
- Lineage head: `Linear(768, 3)`
- Subtype heads: `Linear(768, num_subtypes)` per lineage *(replaced in v0.4.0)*
- Training: 10 epochs, AdamW lr=2e-4, cosine warmup scheduler, batch=32
