# Hierarchical Cell Classification Design

## Overview

The codebase currently supports two distinct training pipelines:

1. Stagewise training (`run_train.py --type 0`, default)
2. End-to-end hierarchical training (`run_train.py --type 1`)

Both pipelines target the same label hierarchy (lineage and subtype), but optimize differently.

## Label Hierarchy

At runtime, lineage and subtype sets are built from `config.py` and `data_utils.py`.

- Level 1: lineage classes
- Level 2: subtype classes (lineage-specific)
- Optional hybrid classes can be included with `--hybrid`

## Pipeline A: Stagewise (`--type 0`)

Implemented in `train/train_stagewise.py`.

### Training flow

1. Build train/val/test samples from split folders
2. Train flat classifier
3. Train lineage classifier
4. Train subtype classifiers per lineage subset

### Data strategy

- Uses class-balanced sampling via `WeightedRandomSampler`
- Uses different augmentation intensity per task:
    - lineage: auto-selected strategy (`minimal`, `moderate`, `strong`)
    - subtype: stronger augmentation
- Augmentation strategy is selected from dataset size and class-imbalance ratio

### Practical behavior

- Best checkpoint is stored per trained model
- Per-model reports and confusion matrices are exported
- A stagewise summary table is exported at the end

## Pipeline B: End-to-End (`--type 1`)

Implemented in `train/train_end_to_end.py`.

### Model flow

```text
Input image
    -> shared backbone
    -> lineage head
    -> subtype head selected by lineage index
```

### Loss

The training objective combines lineage and subtype cross-entropy:

```text
total_loss = lineage_loss + subtype_weight * subtype_loss
```

Teacher forcing is used during training: ground-truth lineage chooses the subtype head.

### Optimization and runtime features

- AdamW optimizer
- Warmup + cosine schedule
- Checkpoint save/resume support
- Batch-level train and eval logging
- Dynamic learning-rate adjustment based on recent history

## Evaluation Status

`run_evaluation.py` currently evaluates the end-to-end path only.

- `--type 1`: implemented
- `--type 0`: currently prints "not yet implemented"

Evaluation exports confusion matrix, reliability diagram, summary metrics, and Grad-CAM outputs.

## Choosing Between Pipelines

Use stagewise (`--type 0`) when:

- You want explicit control over each stage
- You want separate artifacts for lineage and subtype models
- You want automatic lineage augmentation policy selection

Use end-to-end (`--type 1`) when:

- You want a single hierarchical model artifact
- You want joint optimization of lineage and subtype objectives
- You want warmup/cosine schedule and dynamic LR adjustment in one training run

## Current Defaults (As Implemented)

- `run_train.py` default: `--type 0` and `--model resnet`
- `run_evaluation.py` default: `--type 0` but only `--type 1` is implemented
- Hybrid classes are off by default and enabled with `--hybrid`

## Notes for Future Alignment

To make the UX fully consistent with CLI defaults, next updates should include:

1. Implement stagewise evaluation path for `run_evaluation.py --type 0`
2. Keep README and this design file synchronized whenever arguments or defaults change

**Recommended:** Continue with the current end-to-end training approach.

---

## References

- Multi-task learning benefits from shared representations (Ruder et al., 2017)
- Hierarchical classification requires joint optimization (Silla & Freitas, 2011)
- Knowledge sharing between related tasks improves generalization (Bengio et al., 2013)
