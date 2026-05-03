# Stagewise Hierarchical Pipeline

This directory implements the **stagewise** half of the project's two-pipeline comparison.
It trains five independent flat classifiers (one per level of the hierarchy) and chains
them at inference to produce a single 14-class subtype prediction. The end-to-end
counterpart lives in [`../baseline/`](../baseline).

The two pipelines share the same hierarchy definition, augmentation chain, scheduler,
loss helpers, and metric/plotting code (imported from `../baseline/`). Anything you
see different between the two final reports reflects the **stagewise vs end-to-end
architectural choice**, not unrelated hyperparameter drift.

## Three steps

```bash
# 1) Pre-split the data (writes splits/ alongside this README)
python prepare_splits.py --split-mode spatial --metadata-dir ../Data/metadata_code

# 2) Train all five models with one backbone
python run_train.py --backbone vit --models all --epochs 30 --batch-size 32

# 3) Chained L1 -> L2 inference + baseline-compatible evaluation
python run_evaluation.py --backbone vit \
    --save-dir ../results/stagewise_eval_vit
```

Then compare against the end-to-end pipeline:

```bash
cd ..
python scripts/compare_pipelines.py \
    --baseline-eval results/eval_vit \
    --stagewise-eval results/stagewise_eval_vit \
    --output results/comparison/vit_compare.md
```

## Why three scripts (vs the two baseline has)?

The end-to-end pipeline trains a single shared-backbone model, so it can split the data
in memory at training time. The stagewise pipeline trains **five** classifiers that must
all share the *exact* same train/val/test partition; the cleanest way to enforce that is to
materialise the splits to disk once via `prepare_splits.py`. After that, `run_train.py`
and `run_evaluation.py` mirror their baseline counterparts.

## The five tasks

| Task name (pass via `--models`) | Classes | What it learns |
|---|---:|---|
| `flat`        | 14 | Direct subtype classification (sanity / lower bound) |
| `l1` / `l1_lineage` | 3  | Lineage classifier (Tumour / Immune / Stromal) |
| `l2-tumour` / `tumour` | 4  | Tumour subtypes |
| `l2-immune` / `immune` | 5  | Immune subtypes |
| `l2-stromal` / `stromal` | 5  | Stromal subtypes |

`--models all` trains all five. Numeric aliases `1..5` from the legacy menu are still
accepted.

## CLI reference (training)

| Argument | Default | Notes |
|---|---|---|
| `--backbone` | `resnet` | One of `resnet`, `vit`, `mobilenet` (matches baseline) |
| `--models` | `all` | Tasks to train; see table above |
| `--epochs` | `40` | Per-task epoch budget |
| `--batch-size` | `64` | |
| `--lr` | `2e-4` | Backbone gets ×0.1, head full lr (mirrors baseline differential LR) |
| `--warmup-ratio` | `0.1` | Same warmup+cosine schedule as baseline |
| `--weight-decay` | `1e-4` | |
| `--grad-clip-norm` | `0.0` | |
| `--label-smoothing` | `0.0` | |
| `--focal-gamma` | `0.0` | `>0` switches CE to focal loss |
| `--patience` | `8` | Early-stop after N epochs without val-acc improvement |
| `--no-augment` | flag | Disable training augmentations |
| `--splits-dir` | `splits` | Created by `prepare_splits.py` |
| `--checkpoint-dir` | `../saved_models/stagewise` | One subfolder per task: `<task>_<backbone>/` |
| `--resume` | `None` | Path to a previous `--checkpoint-dir`; per-task `last_checkpoint.pt` will be loaded if found |
| `--seed` | `3888` | |

## CLI reference (evaluation)

| Argument | Default | Notes |
|---|---|---|
| `--backbone` | required | Selects which checkpoints to load |
| `--splits-dir` | `splits` | |
| `--checkpoint-dir` | `../saved_models/stagewise` | Must contain `l1_lineage_<bb>/` and three `l2_<lineage>_<bb>/` |
| `--save-dir` | `../results/stagewise_eval_<backbone>` | |
| `--batch-size` | `64` | |
| `--cam-count` | `6` | Score-CAM samples (uses the L1 model) |
| `--max-test-samples` | full | Cap test set for fast debugging |
| `--include-flat` | flag | Also report flat-14 accuracy on the test set |
| `--save-inference-dump` | flag | Pickle raw logits/targets for re-plotting |

## Output structure

```
splits/
├── train.csv val.csv test.csv
├── label_map_flat.csv label_map_l1.csv label_map_l2_<lineage>.csv
├── weights_flat.csv weights_l1.csv weights_l2_<lineage>.csv
└── class_distribution_by_lineage.png

../saved_models/stagewise/
├── flat_<backbone>/
│   ├── best_checkpoint.pt last_checkpoint.pt
│   ├── training_history.csv training_curves.png
│   ├── classification_report.txt confusion_matrix.{csv,png}
│   ├── per_class_metrics.csv test_predictions.csv test_probabilities.csv
│   └── train_summary.json
├── l1_lineage_<backbone>/   (same layout)
├── l2_tumour_<backbone>/    (same layout)
├── l2_immune_<backbone>/    (same layout)
└── l2_stromal_<backbone>/   (same layout)

../results/stagewise_eval_<backbone>/
├── confusion_lineage.png
├── confusion_subtype_tumour.png confusion_subtype_immune.png confusion_subtype_stromal.png
├── subtype_per_class.png
├── metrics_summary.png
├── reliability_diagram.png
├── evaluation_summary.txt        # field names match baseline; consumed by compare_pipelines.py
├── flat_evaluation_summary.txt   # only with --include-flat
├── inference_dump.pkl            # only with --save-inference-dump
└── cams/scorecam_<backbone>_<idx>_<lineage>.png
```

## Naming conventions (kept identical to `pipeline/lib/`)

| Concept | Constant | Spelling |
|---|---|---|
| Lineage list | `LINEAGES` | `["Tumour", "Immune", "Stromal"]` (British spelling, as in `pipeline/lib/config.py`) |
| Subtype map | `SUBTYPE_MAP` | imported from `pipeline/lib/config.py` |
| Excluded folders | `EXCLUDED_FOLDERS` | imported from `pipeline/lib/config.py` |
| Hybrid subtypes | `HYBRID_SUBTYPES` | imported from `pipeline/lib/config.py` |
| Backbone names | `resnet` / `vit` / `mobilenet` | identical to `pipeline/baseline/run_train.py --model` |
| Per-task dir | `<task>_<backbone>/` | e.g. `l2_tumour_vit/` |

The legacy `step1_split.py` / `step2_train.py` interactive menu, `--type 0/1` flag, and
references to `train_stagewise.py` / `train/loop.py` no longer exist; if you find them in
older notes, they were superseded by this layout.

## How the comparison stays fair

| Concern | How it's handled |
|---|---|
| Same data | Both pipelines use the same `Data/` folder, same `EXCLUDED_FOLDERS`, same hybrid handling |
| Same split | Use `--split-mode spatial` here; pass `--split-mode spatial --metadata-dir ../Data/metadata_code` to `pipeline/baseline/run_train.py` |
| Same augmentation | Both use the same RandomResizedCrop+flip+rotate+ColorJitter+grayscale chain |
| Same scheduler | Both call `pipeline.lib.scheduler.build_scheduler` (warmup + cosine) |
| Same loss helper | Both call `pipeline.lib.losses.classification_loss` (CE / focal / smoothing) |
| Same backbone weights | Both use torchvision `IMAGENET1K_V1` pretrained weights |
| Same metrics & plots | `run_evaluation.py` calls `pipeline.lib.evaluation.metrics` and `pipeline.lib.evaluation.visualization` |
| Same test set | `prepare_splits.py` writes a fixed `test.csv`; both pipelines evaluate on it |
