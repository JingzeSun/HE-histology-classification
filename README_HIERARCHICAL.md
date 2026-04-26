# Hierarchical H&E Cell Classification

This repository supports two training workflows selected by `--type` in `run_train.py`:

- `--type 0` (default): stagewise pipeline
- `--type 1`: end-to-end hierarchical pipeline

## Training Workflows

### Stagewise (`--type 0`, default)

Implemented in `train/train_stagewise.py`.

- Trains multiple models sequentially (flat, lineage, and lineage-specific subtype models)
- Uses automatic lineage augmentation policy selection (`minimal` / `moderate` / `strong`) based on training set size and imbalance
- Uses stronger augmentation for subtype classifiers

### End-to-End (`--type 1`)

Implemented in `train/train_end_to_end.py`.

- Trains one hierarchical model with a shared backbone
- Uses warmup + cosine LR schedule
- Supports checkpoint save/resume
- Includes dynamic LR adjustment and training-time diagnostic prints

## Supported Backbones

- `resnet`
- `vit`
- `mobilenet`

## Repository Layout

```text
.
├── config.py
├── data_utils.py
├── run_train.py
├── run_evaluation.py
├── models/
│   ├── __init__.py
│   ├── resnet_hierarchy.py
│   ├── vit_hierarchy.py
│   └── mobilenet_hierarchy.py
├── train/
│   ├── __init__.py
│   ├── train_stagewise.py
│   ├── train_end_to_end.py
│   ├── loop.py
│   └── metrics.py
└── evaluation/
   ├── __init__.py
   ├── gradcam.py
   ├── metrics.py
   └── visualization.py
```

## Quick Start

```bash
pip install -r requirements.txt
```

### Stagewise training (default)

```bash
python run_train.py --model resnet --epochs 50
python run_train.py --model vit --hybrid
```

### End-to-end training

```bash
python run_train.py --type 1 --model resnet --epochs 30
python run_train.py --type 1 --model vit --epochs 30 --lr 2e-4 --warmup-ratio 0.1
```

## CLI Arguments

### `run_train.py`

| Argument | Default | Notes |
|---|---|---|
| `--type` | `0` | `0`: stagewise, `1`: end-to-end |
| `--model` | `resnet` | `vit`, `mobilenet`, `resnet` |
| `--epochs` | `12` | End-to-end epoch count; stagewise script has its own internal defaults |
| `--batch-size` | `config.BATCH_SIZE` | Used by end-to-end path |
| `--lr` | `2e-4` | Base LR; backbone gets `×0.1`, projection `×0.5`, subtype heads `×2.0` via differential LR |
| `--warmup-ratio` | `0.1` | Used by end-to-end path |
| `--head` | `linear` | Classification head type: `linear` or `mlp` |
| `--subtype-weight` | `1.0` | Loss weight multiplier for subtype heads; `>1` forces more subtype focus |
| `--subtype-balanced-sampling` | `off` | Three-way mode: `off` (default, `shuffle=True`); `within-lineage` — equalises subtypes inside each lineage while preserving natural lineage proportions, recommended for rare-subtype runs; `global` — equalises all 14 subtypes globally, distorts lineage distribution (ablation only). |
| `--grad-clip-norm` | `0.0` | Gradient clipping max norm; `0` disables clipping |
| `--label-smoothing` | `0.0` | Label smoothing for cross-entropy loss |
| `--focal-gamma` | `0.0` | Focal loss gamma; `>0` enables focal loss instead of CE |
| `--patience` | `15` | Early stopping patience (epochs with no val loss improvement) |
| `--best-criterion` | `weighted_f1` | Checkpoint selection metric: `weighted_f1`, `weighted_acc`, or `loss` |
| `--split-mode` | `spatial` | Train/val split strategy: `spatial` (tile-aware, prevents leakage) or `random` |
| `--spatial-tile-size` | `1024` | Tile size in pixels used for spatial split |
| `--hybrid` | `False` | Include hybrid classes |
| `--no-augment` | `False` | Disable training augmentation (use only resize + normalize) |
| `--subset` | `1.0` | Fraction of training set to use; stratified by lineage (e.g. `0.2` for ablation) |
| `--resume` | `None` | End-to-end checkpoint resume path |
| `--checkpoint-dir` | `config.MODEL_ROOT` | End-to-end checkpoint directory |
| `--output` | auto | Final end-to-end weights path |

### `run_evaluation.py`

| Argument | Default | Notes |
|---|---|---|
| `--type` | `0` | Current implementation evaluates only `--type 1`; `--type 0` prints not implemented |
| `--model` | `resnet` | `vit`, `mobilenet`, `resnet` |
| `--weights` | required | Path to model weights |
| `--batch-size` | `config.BATCH_SIZE` | Validation batch size |
| `--save-dir` | `config.PLOT_ROOT` | Output directory |
| `--cam-count` | `6` | Number of Grad-CAM samples |
| `--hybrid` | `False` | Include hybrid classes during evaluation loader build |

## Evaluation Outputs

When evaluation runs (`--type 1`), outputs include:

- `confusion_lineage.png`
- `confusion_subtype_<lineage>.png` (one per lineage)
- `subtype_per_class.png`
- `metrics_summary.png`
- `reliability_diagram.png`
- `evaluation_summary.txt` (lineage macro_f1, subtype macro_f1, hierarchical_accuracy, per-class precision/recall/f1)
- `cams/scorecam_*.png`

## Parameter Configuration Recommendations

The following presets cover the most common training scenarios. All commands are run from the project root.

---

### Quick Prototype / Sanity Check

**Goal**: Verify the pipeline runs end-to-end on your data within minutes, without caring about final accuracy.

```bash
# Stagewise — runs all sub-models with fewer epochs
python run_train.py --type 0 --model resnet --epochs 5

# End-to-end
python run_train.py --type 1 --model resnet --epochs 5 --batch-size 64 --lr 5e-4 --warmup-ratio 0.0
```

| Parameter | Value | Why |
|---|---|---|
| `--epochs` | `5` | Just enough to see loss go down |
| `--batch-size` | `64` | Fast iteration |
| `--lr` | `5e-4` | High LR for fast convergence check |
| `--warmup-ratio` | `0.0` | Skip warmup, not necessary for a quick run |

---

### Balanced Accuracy (Recommended Default)

**Goal**: Achieve solid overall accuracy on a moderately sized dataset (~3k–10k samples). Good starting point for most use cases.

```bash
# Stagewise (default)
python run_train.py --model resnet --epochs 50

# End-to-end
python run_train.py --type 1 --model resnet --epochs 30 --batch-size 32 --lr 2e-4 --warmup-ratio 0.1
```

| Parameter | Value | Why |
|---|---|---|
| `--epochs` | `30–50` | Enough epochs for convergence; early stopping (patience=15) prevents overfitting |
| `--batch-size` | `32` | Good gradient signal without running out of memory |
| `--lr` | `2e-4` | Standard AdamW LR for fine-tuning |
| `--warmup-ratio` | `0.1` | 10% warmup stabilises early training |

---

### Maximise Accuracy (Best Result)

**Goal**: Push validation accuracy as high as possible; training time is not a concern.

```bash
# Stagewise with hybrid classes included
python run_train.py --model resnet --epochs 80 --hybrid

# End-to-end with ViT backbone (validated best configuration)
python run_train.py --type 1 --model vit --epochs 30 --batch-size 32 \
    --lr 2e-4 --subtype-weight 2.0 --head linear \
    --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --checkpoint-dir saved_models/vit_linear_v2
```

| Parameter | Value | Why |
|---|---|---|
| `--model` | `vit` | ViT generally achieves higher ceiling accuracy than ResNet on cell images |
| `--epochs` | `30–50` | More epochs; early stopping (patience=15) will terminate when progress plateaus |
| `--batch-size` | `32` | Good gradient signal; smaller batches did not help ViT here |
| `--lr` | `2e-4` | Base LR for heads; backbone receives `2e-5` (×0.1) via differential LR — avoids destroying pre-trained weights without needing a globally low LR |
| `--subtype-weight` | `2.0` | Upweights subtype loss, compensating for the harder subtype task |
| `--head` | `linear` | Linear head converges faster and generalises better than MLP at this scale |
| `--grad-clip-norm` | `1.0` | Prevents gradient spikes during early fine-tuning of ViT |
| `--warmup-ratio` | `0.1` | 10% warmup stabilises early ViT training |
| `--hybrid` | flag | Adds hybrid-lineage samples to increase training data diversity |

---

### Handle Class Imbalance

**Goal**: Improve per-class recall when some cell classes are very underrepresented.

```bash
# End-to-end: upweight subtype loss and boost rare subtype heads
python run_train.py --type 1 --model vit --epochs 30 --batch-size 32 \
    --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --hybrid

# Further boost a specific rare class (example: Prolif_Invasive_Tumor)
python run_train.py --type 1 --model vit --epochs 30 --batch-size 32 \
    --lr 2e-4 --subtype-weight 2.0 --weight-prolif-invasive-tumor 2.0
```

Current imbalance handling strategy (in order of severity):

1. **`--subtype-weight`** — multiplies the entire subtype head loss; first lever to try, no dataloader change
2. **`--weight-<classname>`** — per-class loss penalty for individual rare subtypes; use with `--deferred-reweight-start` to protect lineage stability in early epochs
3. **`--batch-size 64`** — larger batches raise the expected appearances of rare classes per batch from <1 to ~1.5, making per-class weights effective (classes absent from a batch receive zero gradient regardless of weight)
4. **`--subtype-balanced-sampling within-lineage`** — `WeightedRandomSampler` that equalises subtypes inside each lineage while keeping natural lineage proportions; most powerful for extreme within-lineage imbalance (>8×); combine with moderate `--deferred-reweight-start 5` so the lineage head stabilises before minority pressure begins. Use `global` mode only for ablation — it distorts lineage distribution and collapses lineage accuracy.
- `auto_select_lineage_augmentation()` detects high imbalance ratios (> 5×) and switches to `minimal` augmentation to avoid over-distorting rare class images (stagewise path only)
- Including `--hybrid` brings in additional borderline samples that can improve decision boundaries

**Validated best command for imbalanced subtypes** (from experiment series):

```bash
python run_train.py --type 1 --model vit --epochs 30 --batch-size 64 \
    --lr 2e-4 --subtype-weight 2.0 --grad-clip-norm 1.0 --warmup-ratio 0.1 \
    --subtype-balanced-sampling within-lineage \
    --weight-prolif-invasive-tumor 5.0 \
    --weight-macrophages-2 4.0 \
    --weight-perivascular-like 2.0 \
    --deferred-reweight-start 5 --deferred-reweight-ramp-epochs 3 \
    --checkpoint-dir saved_models/vit_balanced
```

---

### Fine-tune on a Small Dataset (< 1 000 samples)

**Goal**: Avoid overfitting when dataset size is limited.

```bash
# End-to-end with light regularisation
python run_train.py --type 1 --model mobilenet --epochs 40 --batch-size 16 --lr 1e-4 --warmup-ratio 0.2
```

| Parameter | Value | Why |
|---|---|---|
| `--model` | `mobilenet` | Fewer parameters → less prone to overfitting on small data |
| `--epochs` | `40` | Patience=12 will early-stop well before this if overfitting |
| `--batch-size` | `16` | Smaller batch forces more update steps per epoch |
| `--lr` | `1e-4` | Moderate LR; the dynamic adjustment will reduce it further if overfitting is detected |
| `--warmup-ratio` | `0.2` | Extended warmup prevents large early updates that destroy pre-trained features |

The dynamic hyperparameter adjuster will also automatically cut the LR when it detects `train_loss << val_loss`.

---

### Resume an Interrupted Training Run

**Goal**: Continue training from a saved checkpoint without losing progress.

```bash
python run_train.py --type 1 --model resnet --epochs 30 \
    --resume checkpoints/epoch_15.pth \
    --checkpoint-dir checkpoints/
```

| Parameter | Value | Why |
|---|---|---|
| `--resume` | path to `.pth` | Loads model weights AND optimizer state so LR schedule continues correctly |
| `--checkpoint-dir` | same as original run | Ensures new checkpoints overwrite the same directory |
| `--epochs` | original total | Training counts from epoch 0, so set the same total target |

---

### Summary Table

| Scenario | `--type` | `--model` | `--epochs` | `--batch-size` | `--lr` | `--subtype-weight` | `--grad-clip-norm` | `--warmup-ratio` | `--hybrid` |
|---|---|---|---|---|---|---|---|---|---|
| Quick prototype | 1 | resnet | 5 | 64 | 5e-4 | 1.0 | 0.0 | 0.0 | — |
| Balanced default | 0 | resnet | 50 | *(auto)* | *(auto)* | — | — | *(auto)* | — |
| Max accuracy | 1 | vit | 30 | 32 | 2e-4 | 2.0 | 1.0 | 0.1 | ✓ |
| Class imbalance | 1 | vit | 30 | 32 | 2e-4 | 2.0 | 1.0 | 0.1 | ✓ |
| Small dataset | 1 | mobilenet | 40 | 16 | 1e-4 | 1.0 | 0.0 | 0.2 | — |
| Resume run | 1 | resnet | 30 | 32 | 2e-4 | 1.0 | 0.0 | 0.1 | — |

> **Note**: `--type 0` (stagewise) manages its own `BATCH_SIZE`, `BACKBONE_LR`, `HEAD_LR`, and `EPOCHS` constants internally in `train/train_stagewise.py`. The `--batch-size`, `--lr`, and `--warmup-ratio` CLI flags only take effect when `--type 1` is used.

---

## Data Notes

Data loading and folder inclusion/exclusion are controlled via `config.py` and `data_utils.py`.

- Hybrid inclusion is controlled by `--hybrid`
- Lineage/subtype mappings are dynamic and derived from current config
- Excluded folders (e.g. `Mast_Cells`) are defined in `config.EXCLUDED_FOLDERS`

### Train/Val Split Modes

| Mode | Flag | Behaviour |
|---|---|---|
| `spatial` (default) | `--split-mode spatial` | Groups patches by tile (using `--spatial-tile-size`, default 1024 px) and assigns whole tiles to train or val. Prevents patches from the same tissue region appearing in both splits, giving a more honest generalisation estimate. |
| `random` | `--split-mode random` | Randomly shuffles all patches before splitting. Faster to set up but can leak spatial context between train and val, inflating reported accuracy. |

Use `spatial` for any result you intend to report. Use `random` only for quick ablations where split leakage is acceptable.
