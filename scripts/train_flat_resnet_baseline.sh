#!/usr/bin/env bash
set -euo pipefail

# Fair ResNet18 flat baseline for comparison against the stagewise ResNet18 pipeline.
# Defaults match the stagewise C-spatial setting as closely as possible:
# same 13-class spatial split, weak augmentation, inverse-sqrt weights, batch128,
# macro-F1 checkpoint selection, metadata branch, and hflip TTA at evaluation.

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
FEATURE_SET="${FEATURE_SET:-spatial}"
SELECTION_METRIC="${SELECTION_METRIC:-accuracy}"
OUTPUT_DIR="${OUTPUT_DIR:-saved_models/flat/resnet_${FEATURE_SET}_baseline_${SELECTION_METRIC}}"
RESULT_DIR="${RESULT_DIR:-results/flat/resnet_${FEATURE_SET}_baseline_${SELECTION_METRIC}}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EPOCHS="${EPOCHS:-40}"

"${PYTHON_BIN}" run_train.py \
  --type 2 \
  --model resnet \
  --head linear \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --lr 1e-3 \
  --weight-decay 1e-4 \
  --warmup-ratio 0.1 \
  --grad-clip-norm 1.0 \
  --patience 8 \
  --selection-metric "${SELECTION_METRIC}" \
  --splits-dir pipeline/stagewise/splits \
  --feature-set "${FEATURE_SET}" \
  --cbr-path Data/metadata_code/cbr.csv \
  --augmentation flip_only \
  --input-mode full \
  --class-weights inverse-sqrt \
  --checkpoint-dir "${OUTPUT_DIR}" \
  --output "${OUTPUT_DIR}/final_model.pt"

"${PYTHON_BIN}" -m pipeline.flat.run_evaluation \
  --model resnet \
  --head linear \
  --weights "${OUTPUT_DIR}/best_checkpoint.pt" \
  --save-dir "${RESULT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --splits-dir pipeline/stagewise/splits \
  --feature-set "${FEATURE_SET}" \
  --cbr-path Data/metadata_code/cbr.csv \
  --input-mode full \
  --tta hflip \
  --cam-count 0
