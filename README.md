# DATA3888-image-13

Hierarchical H&E cell-type classification project for DATA3888.  
Two independent training pipelines are provided under `pipeline/baseline/` and `pipeline/stagewise/`.

---

## Project Structure

```
pipeline/baseline/    End-to-end hierarchical training (ViT / ResNet18 / MobileNetV2)
pipeline/stagewise/   Stagewise hierarchical training (5 chained classifiers)
pipeline/lib/         Shared library: config, data loaders, evaluation, losses, etc.
flat/                 Flat 14-class baseline classifier
scripts/              Cross-pipeline tooling (compare_pipelines, download_data)
archive/              Legacy scripts and Week-5 sample analysis
requirements.txt      Shared Python dependencies (no torch — installed via install.sh)
install.sh            Installs PyTorch (CUDA 12.8) + requirements
Data/                 Cell-image dataset (not included in zip — upload separately)
saved_models/         Trained model checkpoints
results/              Evaluation outputs (metrics, CAMs, plots)
```

---

## Quick Start

```bash
# 1. Install dependencies (server — CUDA 12.8)
bash install.sh

# 2. Upload the Data/ folder to the project root, then train
```

---

## Baseline (end-to-end)

**Folder:** `pipeline/baseline/`  
Trains a single model end-to-end with a two-level hierarchical loss: lineage head + per-lineage subtype heads.

### Supported backbones
| Flag | Model | Speed | VRAM |
|---|---|---|---|
| `--model resnet` | ResNet-18 | fastest | ~4 GB |
| `--model mobilenet` | MobileNetV2 | fast | ~4 GB |
| `--model vit` | ViT-B/16 | slow | ~10 GB |

---

### Parameter reference
| Argument | Default | Description |
|---|---|---|
| `--model` | `resnet` | Backbone architecture |
| `--epochs` | `12` | Maximum training epochs |
| `--batch-size` | `16` | Samples per batch |
| `--lr` | `2e-4` | Peak learning rate (cosine schedule) |
| `--weight-decay` | `1e-4` | AdamW weight decay |
| `--warmup-ratio` | `0.1` | Fraction of steps used for LR warmup |
| `--grad-clip-norm` | `0.0` | Gradient clipping max norm (0 disables clipping) |
| `--label-smoothing` | `0.0` | Label smoothing for CE/Focal losses |
| `--focal-gamma` | `0.0` | Focal loss gamma (>0 enables focal loss, 0 keeps CE) |
| `--patience` | `15` | Early-stop if val loss doesn't improve for N epochs |
| `--best-criterion` | `weighted_f1` | Best checkpoint rule: `weighted_f1`, `weighted_acc`, or `loss` |
| `--best-lineage-weight` | `0.5` | Lineage weight used in weighted best criterion |
| `--best-subtype-weight` | `0.5` | Subtype weight used in weighted best criterion |
| `--subtype-weight` | `1.0` | Global scale factor for all subtype head losses |
| `--immune-weight` | `1.0` | Extra class weight for Immune lineage in lineage loss |
| `--weight-<subtype>` | `1.0` | Per-class weight inside each lineage head's cross-entropy |
| `--no-augment` | — | Use only resize+normalise (disable flip/rotate/jitter) |
| `--subset` | `1.0` | Stratified fraction of training data (e.g. `0.1` = 10%) |
| `--deferred-reweight-start` | `1` | Epoch to start applying class weights (deferred reweighting) |
| `--deferred-reweight-ramp-epochs` | `0` | Ramp epochs from 1.0 to target weights (0 = step switch) |
| `--multiscale-train` | off | Enable multi-scale train augmentation |
| `--multiscale-sizes` | `192,224,256` | Candidate sizes for multi-scale augmentation |
| `--crop-scale-min` | `0.8` | Min RandomResizedCrop scale when multi-scale is off |
| `--crop-scale-max` | `1.0` | Max RandomResizedCrop scale when multi-scale is off |
| `--dino-init` | — | Optional external ViT backbone checkpoint for initialisation |
| `--split-mode` | `spatial` | Train/val split strategy: `spatial` (leakage-safe) or `random` |
| `--spatial-tile-size` | `1024` | Spatial grouping tile size for `--split-mode spatial` |
| `--metadata-dir` | `Data/metadata_code` | Metadata folder containing `cbr.csv` for spatial grouping |
| `--split-export` | — | Optional CSV output path for resolved train/val split manifest |
| `--resume` | — | Path to checkpoint to resume from |
| `--checkpoint-dir` | `saved_models/` | Directory for saved checkpoints |
| `--output` | auto | Path for final weight file |
| `--hybrid` | — | Include hybrid-lineage classes in training |

**Checkpoint policy (current behaviour):**
- `last_checkpoint.pt`: overwritten every epoch with latest state.
- `best_checkpoint.pt`: updated by `--best-criterion` (default `weighted_f1`, lineage/subtype weights `0.5/0.5`).
- Per-epoch `checkpoint_epoch*.pt` files are no longer written.
- Final `--output` model is still saved at end of run.

**Per-subtype weight flags** (all default `1.0`, higher = stronger penalty for misclassifying that class):  
`--weight-invasive-tumor` `--weight-prolif-invasive-tumor` `--weight-dcis-1` `--weight-dcis-2`  
`--weight-cd4-t-cells` `--weight-cd8-t-cells` `--weight-b-cells`  
`--weight-macrophages-1` `--weight-macrophages-2`  
`--weight-endothelial` `--weight-myoepi-acta2` `--weight-myoepi-krt15` `--weight-perivascular-like` `--weight-stromal`

---

### Recommended run configurations

#### 1. Quick sanity check — verify the pipeline runs end-to-end (~5 min)
Use 10% of data, 3 epochs, no augmentation, small batch.
```bash
cd baseline
python run_train.py \
    --model resnet \
    --epochs 3 \
    --batch-size 32 \
    --subset 0.1 \
    --no-augment \
    --patience 3 \
    --checkpoint-dir saved_models/sanity
```
> Expected: loss decreasing, no crashes. Accuracy will be low — this is only to confirm the pipeline works.

---

#### 2. Quick training — fast result with reasonable accuracy (~30–60 min on GPU)
ResNet-18, half the data, moderate epochs.
```bash
cd baseline
python run_train.py \
    --model resnet \
    --epochs 15 \
    --batch-size 64 \
    --lr 2e-4 \
    --subset 0.5 \
    --patience 5 \
    --checkpoint-dir saved_models/quick
```
> Good for rapid iteration when testing a new idea before committing to a full run.

---

#### 3. Medium training — balanced quality vs. time (~2–4 h on GPU)
Full data, standard epochs, augmentation on.
```bash
cd baseline
python run_train.py \
    --model resnet \
    --epochs 30 \
    --batch-size 64 \
    --lr 2e-4 \
    --warmup-ratio 0.1 \
    --patience 10 \
    --checkpoint-dir saved_models/medium
```

---

#### 4. Deep training — maximum accuracy (~6–12 h on GPU)
ViT-B/16, full data, more epochs, smaller batch (VRAM limit).
```bash
cd baseline
python run_train.py \
    --model vit \
    --epochs 50 \
    --batch-size 32 \
    --lr 1e-4 \
    --warmup-ratio 0.15 \
    --patience 15 \
    --checkpoint-dir saved_models/deep_vit
```
> ViT needs more warmup and a lower LR than ResNet. Expect best overall subtype accuracy.

---

#### 5. Class-imbalance tuning — boost rare/hard classes
Apply higher weights to classes known to be hard (CD4+ T-cells F1≈0.23, Perivascular-Like recall≈12%, B-cells F1≈0.31 at baseline).
```bash
cd baseline
python run_train.py \
    --model resnet \
    --epochs 30 \
    --batch-size 64 \
    --immune-weight 1.5 \
    --subtype-weight 1.5 \
    --weight-cd4-t-cells 2.0 \
    --weight-b-cells 2.0 \
    --weight-perivascular-like 2.5 \
    --weight-macrophages-1 1.5 \
    --weight-macrophages-2 1.5 \
    --patience 12 \
    --checkpoint-dir saved_models/weighted
```
> Increase `--immune-weight` when Immune lineage recall is poor. Increase per-subtype weights for
> classes with consistently low F1. Avoid going above 3× — too high causes the head to ignore other classes.

---

#### 6. Resume a previous run
```bash
cd baseline
python run_train.py \
    --model resnet \
    --epochs 50 \
    --batch-size 64 \
    --resume saved_models/medium/best_checkpoint.pt \
    --checkpoint-dir saved_models/medium_resumed
```

---

#### 6.1 Leakage-safe split (recommended)
Use coordinate metadata to keep nearby cells in the same split.
```bash
cd baseline
python run_train.py \
    --model vit \
    --head linear \
    --epochs 20 \
    --batch-size 32 \
    --split-mode spatial \
    --spatial-tile-size 1024 \
    --metadata-dir ../Data/metadata_code \
    --split-export ../results/splits/vit_linear_spatial.csv \
    --checkpoint-dir ../saved_models/e2e_vit_linear \
    --output ../saved_models/e2e_vit_linear/final_model.pt
```

---

#### 7. Ablation — single variable change
Use `--subset 0.3` + `--no-augment` to hold everything constant while changing one hyperparameter.
```bash
# Compare subtype-weight values quickly
python run_train.py --model resnet --epochs 10 --subset 0.3 --no-augment --subtype-weight 0.5 --checkpoint-dir saved_models/ablate_sw0.5
python run_train.py --model resnet --epochs 10 --subset 0.3 --no-augment --subtype-weight 1.5 --checkpoint-dir saved_models/ablate_sw1.5
python run_train.py --model resnet --epochs 10 --subset 0.3 --no-augment --subtype-weight 3.0 --checkpoint-dir saved_models/ablate_sw3.0
```

---

### Evaluation
```bash
cd baseline
python run_evaluation.py \
    --model resnet \
    --head linear \
    --weights ../saved_models/medium/best_checkpoint.pt \
    --batch-size 64 \
    --split-mode spatial \
    --metadata-dir ../Data/metadata_code \
    --save-dir ../results/eval_resnet
```

**Evaluation parameter reference**

| Argument | Default | Description |
|---|---|---|
| `--model` | `resnet` | Backbone architecture to evaluate (`vit`, `mobilenet`, `resnet`) |
| `--head` | `linear` | Subtype head architecture used at training time (`linear` or `mlp`) |
| `--weights` | required | Path to model weight file (`.pt`) |
| `--batch-size` | `16` | Validation batch size |
| `--split-mode` | `spatial` | Validation split strategy (`spatial` recommended, or `random`) |
| `--spatial-tile-size` | `1024` | Tile size for spatial split grouping |
| `--metadata-dir` | `Data/metadata_code` | Metadata folder containing `cbr.csv` used by spatial split |
| `--save-dir` | `results/plots` | Directory for metrics plots, confusion matrices, and CAM outputs |
| `--cam-count` | `6` | Number of CAM visualisations to generate |
| `--max-val-samples` | full validation set | Optional cap on validation samples for faster evaluation |
| `--hybrid` | off | Evaluate with hybrid classes included |

**Quick evaluation (faster, sampled validation set)**
```bash
cd baseline
python run_evaluation.py \
    --model vit \
    --head linear \
    --weights ../saved_models/deep_vit/best_checkpoint.pt \
    --batch-size 32 \
    --split-mode spatial \
    --metadata-dir ../Data/metadata_code \
    --max-val-samples 2000 \
    --cam-count 4 \
    --save-dir ../results/eval_vit_quick
```

---

## Hierarchical (stagewise)

**Folder:** `pipeline/stagewise/`
Three-step stagewise pipeline that mirrors baseline's CLI style. Five flat
classifiers are trained independently and chained at inference (L1 → L2). All
three backbones (`resnet`, `vit`, `mobilenet`) are supported, the same as
baseline.

### Step 1 — Pre-split data
```bash
cd hierarchical
python prepare_splits.py --split-mode spatial --metadata-dir ../Data/metadata_code
```

Generates `splits/` with train/val/test CSVs, label maps, and class weights for
every model variant. Use `--split-mode random` to fall back to plain stratified
shuffle (only for ablations — leakage-prone).

### Step 2 — Train all five models
```bash
python run_train.py --backbone vit --models all --epochs 30 --batch-size 32 \
    --checkpoint-dir ../saved_models/stagewise
```

| `--models` token | Classes |
|---|---:|
| `flat`        | 14 |
| `l1` / `l1_lineage` | 3 |
| `l2-tumour`   | 4 |
| `l2-immune`   | 5 |
| `l2-stromal`  | 5 |
| `all`         | trains all five |

Each task writes `best_checkpoint.pt`, `training_curves.png`, classification
report, confusion matrix, and `train_summary.json` to
`<checkpoint-dir>/<task>_<backbone>/`.

### Step 3 — Chained inference + evaluation
```bash
python run_evaluation.py --backbone vit \
    --checkpoint-dir ../saved_models/stagewise \
    --save-dir ../results/stagewise_eval_vit
```

Produces the same outputs as `pipeline/baseline/run_evaluation.py`:
`confusion_lineage.png`, `confusion_subtype_<lineage>.png` (×3),
`subtype_per_class.png`, `metrics_summary.png`, `reliability_diagram.png`,
`evaluation_summary.txt`, and Score-CAM overlays under `cams/`.

See [pipeline/stagewise/README.md](pipeline/stagewise/README.md) for the full CLI reference.

---

## Compare the two pipelines

Once both `pipeline/baseline/run_evaluation.py` and `pipeline/stagewise/run_evaluation.py` have
written their summaries on the same test split, generate a side-by-side report:

```bash
python scripts/compare_pipelines.py \
    --baseline-eval results/eval_vit \
    --stagewise-eval results/stagewise_eval_vit \
    --output results/comparison/vit_compare.md
```

This produces a Markdown table + CSV listing every shared metric, the delta, and
which pipeline wins; it also stitches the two `confusion_lineage.png` images
side-by-side for quick visual diff.

---

## Data

The `Data/` folder is **not included** in the zip. Upload it separately before training.  
Expected structure: `Data/<CellType>/<image>.png` — one sub-folder per cell type.

---

## Environment

Tested on Ubuntu 22.04, CUDA 12.8, Python 3.10.  
Install dependencies:
```bash
bash install.sh
```
