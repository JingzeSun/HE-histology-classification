# DATA3888-image-13

Hierarchical H&E cell-type classification project for DATA3888.  
Two independent training pipelines are provided under `baseline/` and `hierarchical/`.

---

## Project Structure

```
baseline/           End-to-end hierarchical training (ViT / ResNet18 / MobileNetV2)
hierarchical/       Stagewise hierarchical training (ResNet18 or ViT-B/16)
requirements.txt    Shared Python dependencies (no torch — installed via install.sh)
install.sh          Installs PyTorch (CUDA 12.8) + requirements
Data/               Cell-image dataset (not included in zip — upload separately)
saved_models/       Trained model checkpoints
results/            Evaluation outputs (metrics, CAMs, plots)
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

**Folder:** `baseline/`  
Trains a single model end-to-end with a two-level hierarchical loss: lineage head + per-lineage subtype heads.

### Supported backbones
| Flag | Model |
|---|---|
| `--model vit` | ViT-B/16 |
| `--model resnet` | ResNet-18 |
| `--model mobilenet` | MobileNetV2 |

### Training
```bash
cd baseline
python run_train.py --model resnet --epochs 30 --batch-size 64 \
    --checkpoint-dir saved_models/run1
```

### Key parameters
| Argument | Default | Description |
|---|---|---|
| `--model` | `resnet` | Backbone |
| `--epochs` | `12` | Training epochs |
| `--lr` | `2e-4` | Learning rate |
| `--subtype-weight` | `1.0` | Loss scale for subtype heads |
| `--immune-weight` | `1.0` | Lineage-loss weight for Immune class |
| `--weight-<subtype>` | `1.0` | Per-subtype cross-entropy weight (14 classes) |
| `--patience` | `15` | Early-stopping patience |
| `--no-augment` | — | Disable training augmentation |
| `--subset` | `1.0` | Fraction of training data to use |

Per-subtype weight flags: `--weight-invasive-tumor`, `--weight-prolif-invasive-tumor`, `--weight-dcis-1`, `--weight-dcis-2`, `--weight-cd4-t-cells`, `--weight-cd8-t-cells`, `--weight-b-cells`, `--weight-macrophages-1`, `--weight-macrophages-2`, `--weight-endothelial`, `--weight-myoepi-acta2`, `--weight-myoepi-krt15`, `--weight-perivascular-like`, `--weight-stromal`.

### Evaluation
```bash
cd baseline
python run_evaluation.py --model-path saved_models/run1/best_checkpoint.pt --model resnet
```

---

## Hierarchical (stagewise)

**Folder:** `hierarchical/`  
Two-step stagewise pipeline. Trains separate models for each level of the hierarchy, supporting both ResNet-18 and ViT-B/16 backbones.

### Step 1 — Split data
```bash
cd hierarchical
python step1_split.py --data-dir ../Data --output-dir h_data_splits
```

Generates `h_data_splits/` with train/val/test CSVs, label maps, and class weights for every model variant.

### Step 2 — Train models
```bash
cd hierarchical
python step2_train.py
```

You will be prompted to:
1. Choose a **backbone**: `resnet18` or `vit_b16`
2. Choose **which models** to train: `1 2 3`, `all`, etc.

| # | Model | Classes |
|---|---|---|
| 1 | Flat | 14 |
| 2 | Level 1 — Lineage | 3 |
| 3 | Level 2 — Immune | 5 |
| 4 | Level 2 — Stromal | 5 |
| 5 | Level 2 — Tumor | 4 |

Each run saves checkpoints, training curves, confusion matrices, and a classification report to `h_model_outputs/<model>_<backbone>/`.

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
