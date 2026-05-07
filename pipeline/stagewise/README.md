# Stagewise ResNet18 Pipeline

This folder contains Jianhao's final **stagewise hierarchical ResNet18** track.
It is the counterpart to `pipeline/e2e/`: instead of one shared hierarchical
model, it trains separate classifiers and chains them at inference time.

## Pipeline

```bash
# 1. Build leakage-safe spatial splits.
python -m pipeline.stagewise.split \
  --split-mode spatial \
  --metadata-dir Data/metadata_code \
  --spatial-tile-size 1024

# 2. Train the final hierarchy models.
python -m pipeline.stagewise.train

# 3. Run chained L1 -> L2 evaluation.
python -m pipeline.stagewise.e2e_test
```

Default training matches Jianhao's final ResNet18 recipe:

- ResNet18 ImageNet transfer learning
- 224x224 ImageNet normalization
- `flip_only` augmentation
- batch size `128`
- `sqrt_inverse` class weights
- L1 selected by validation accuracy
- Immune L2 uses static weights and no gradient clipping
- Tumour/Stromal L2 use deferred weights, starting epoch 5 with a 3-epoch ramp
- Adam optimizer, differential LR `backbone=1e-4`, `head=1e-3`
- cosine scheduler, patience `8`

## Tasks

Default `python -m pipeline.stagewise.train` trains only the chained hierarchy:

- `l1_lineage`
- `l2_immune`
- `l2_stromal`
- `l2_tumour`

Optional aliases:

```bash
python -m pipeline.stagewise.train --tasks l1
python -m pipeline.stagewise.train --tasks immune stromal tumour
python -m pipeline.stagewise.train --tasks all   # includes optional flat-13
```

## Output

Each task writes to `saved_models/stagewise/<task>/`:

- `best_checkpoint.pt`: wrapped checkpoint with metadata for this repo
- `best_model.pth`: raw ResNet18 state_dict compatible with Jianhao's standalone scripts
- `last_checkpoint.pt`
- `training_history.csv`
- `classification_report.txt`
- `confusion_matrix.csv`
- `per_class_metrics.csv`
- `run_summary.csv`

## Final Checkpoint Overrides

The evaluator can also reproduce Jianhao's previous best combination by loading
raw `.pth` files directly:

```bash
python -m pipeline.stagewise.e2e_test \
  --model-dir saved_models/stagewise \
  --save-dir results/stagewise/final_best_override \
  --routing soft \
  --l1-checkpoint ../h_model_outputs_l1_v2/flip_only/l1_sqrt_inverse/best_acc_model.pth \
  --l2-immune-checkpoint ../h_model_outputs_immune_subhier_restored/stage1_b_t_mac1_mac2/best_model.pth \
  --l2-stromal-checkpoint ../h_model_outputs_final_13_bestrecipe/l2_stromal/best_model.pth \
  --l2-tumour-checkpoint ../h_model_outputs_final_13_bestrecipe/l2_tumor/best_model.pth
```

`e2e_test.py` defaults to soft routing and validation-set L1 calibration:

- target: `hierarchical_accuracy`
- Immune/Stromal bias search: `[-1.25, -0.55]`, step `0.02`
- Tumour bias fixed at `0`

Use `--no-calibrate` for a plain uncalibrated test run.
