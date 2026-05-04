# Stagewise Hierarchical Design

This document records the design choices made for the stagewise pipeline and how
they map onto the end-to-end pipeline in [`../baseline/`](../baseline). The point
of having both pipelines is to compare them on the same data with everything
else held as constant as possible.

## Two pipelines, one comparison

| | End-to-end (`../baseline/`) | Stagewise (this directory) |
|---|---|---|
| Models trained | 1 (shared backbone + lineage head + 3 subtype heads, jointly optimised) | 5 (Flat-14, L1-Lineage, L2-Tumour, L2-Immune, L2-Stromal — each independent) |
| Backbone weights sharing | Across all heads | None (each task fine-tunes its own copy) |
| Train-time lineage signal | Teacher-forced ground truth selects the subtype head | L2 models only see in-lineage rows; L1 model is unaware of subtypes |
| Inference path | Single forward; predicted lineage selects subtype head | L1 forward picks lineage; chosen L2 forward picks subtype |
| Loss | Combined `lineage_loss + α × subtype_loss` | Plain CE on each task's labels (with task-specific class weights) |
| What it answers | "Does joint optimisation help?" | "Is staging easier to debug / does it match joint training?" |

## Data flow

```
Data/<class>/<image>.png
       │
       ▼  (one-time)
prepare_splits.py        # spatial or stratified-random; writes splits/
       │
       ▼  (per backbone)
run_train.py             # 5 flat classifiers, all sharing the same train/val/test
       │
       ▼  (per backbone)
run_evaluation.py        # L1 → L2 chained inference + baseline-style metrics
       │
       ▼
results/stagewise_eval_<backbone>/
       │
       ▼
scripts/compare_pipelines.py     # Side-by-side report against baseline outputs
```

## Why pre-split the data on disk?

The end-to-end pipeline trains a single model, so it can build train/val loaders in
memory directly from the dataset. The stagewise pipeline, however, trains five models
that must share the *same* train/val/test partition for the comparison to be valid.
Splitting once and writing CSVs to `splits/` is the cleanest way to enforce that, at
the cost of one extra script. The split logic itself reuses
`pipeline.lib.data_utils.load_cell_centers` / `group_id_for_sample` / `extract_cell_id`
verbatim, so spatial tiling matches baseline byte-for-byte.

## What's shared (and where)

Both pipelines now live under `pipeline/` and import a real Python package
`pipeline.lib` for everything they share — no `sys.path` hacks.

```
pipeline/
├── lib/                                            shared across baseline + stagewise
│   ├── config.py                                   imported by all entry points
│   ├── data_utils.py
│   │   ├── build_loaders                           used by baseline.run_train / run_evaluation
│   │   ├── load_cell_centers                       used by stagewise.prepare_splits
│   │   ├── group_id_for_sample                     used by stagewise.prepare_splits
│   │   └── extract_cell_id                         used by stagewise.prepare_splits
│   ├── losses.py
│   │   └── classification_loss                     used by baseline + stagewise train loops
│   ├── scheduler.py
│   │   └── build_scheduler                         used by baseline + stagewise train loops
│   ├── checkpoint.py
│   │   ├── save_last_checkpoint                    used by baseline train loop
│   │   ├── resolve_checkpoint_path
│   │   ├── build_fallback_checkpoint_candidates
│   │   └── load_checkpoint                         used by baseline + stagewise resume
│   └── evaluation/
│       ├── metrics.py                              fully imported by both run_evaluation.py
│       ├── visualization.py                        fully imported by both run_evaluation.py
│       └── gradcam.py (ScoreCAM, select_target_layer)
│
├── baseline/                                       end-to-end hierarchical pipeline
│   ├── run_train.py / run_evaluation.py
│   ├── models/                                     hierarchical models (lineage + subtype heads)
│   └── train/train_end_to_end.py
│
└── stagewise/                                      5 flat classifiers + chained inference
    ├── prepare_splits.py
    ├── run_train.py / run_evaluation.py
    └── models/flat_classifier.py                   FlatClassifier + create_flat_model
```

The stagewise pipeline does not redefine any of the shared functions — every
difference between the two final reports is therefore an architectural one, not
an implementation accident.

## What's stagewise-only

| Component | Why it can't be reused as-is |
|---|---|
| `FlatClassifier` (in `stagewise/models/flat_classifier.py`) | Backbone + single linear head, returns `{"logits": ...}`. Baseline's models return `{"lineage": ..., "subtype_logits": {...}}`. |
| Per-task DataLoader filtering | Each L2 model must see only its lineage's rows. |
| `StagewiseTestDataset` (in `run_evaluation.py`) | Returns `(image, lineage_idx, subtype_local_idx)` from CSV rows so it lines up with baseline's metric format. |
| `_CAMAdapter` (in `run_evaluation.py`) | Makes Score-CAM (which reads `output["lineage"]`) work on a flat model. |
| Logit permutations (in `run_evaluation.py`) | The trained label order on disk may differ from `baseline.config.LINEAGES` / `SUBTYPE_MAP[...]`; logits are reordered before being handed to baseline metrics. |

## Naming alignment

The stagewise pipeline follows baseline's naming exactly so things grep / diff cleanly:

- `Tumour` not `Tumor` (British spelling, same as `pipeline/lib/config.py`).
- `LINEAGES`, `SUBTYPE_MAP`, `HYBRID_SUBTYPES`, `EXCLUDED_FOLDERS` (no `HIERARCHY` /
  `EXCLUDE_CLASSES` / `HYBRID_CLASSES` / `RARE_CLASSES`).
- Backbone identifiers are `resnet` / `vit` / `mobilenet` (no `resnet18` / `vit_b16`).
- Output directory `<task>_<backbone>/` (e.g. `l2_tumour_vit/`).

## Notes for future work

- **Augmentation reuse**: `stagewise/run_train.py::_build_transforms` still duplicates
  the augmentation chain from `HierarchicalCellDataset`. If both pipelines later need
  additional transforms (e.g. multi-scale), extract a shared helper into
  `pipeline/lib/transforms.py` rather than maintain divergent copies.
- **Hybrid handling**: hybrid samples are written to `splits/hybrid_holdout.csv` but
  not currently consumed. If end-to-end results suggest hybrid samples help, mirror
  baseline's `--hybrid` flag here (a per-lineage L2 model can only consume hybrids if
  the lineage label is unambiguous).
- **Checkpoint resume**: implemented via `--resume <previous-checkpoint-dir>`; both
  pipelines delegate to `pipeline.lib.checkpoint.load_checkpoint`, so any checkpoint
  format change is picked up automatically.
