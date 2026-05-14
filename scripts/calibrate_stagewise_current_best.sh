#!/usr/bin/env bash
set -euo pipefail

# Bias-calibrate the pinned current-best stagewise model on val, then score test.
# Only L1 logits are shifted; no model weights are retrained.

TARGET="${TARGET:-hierarchical_accuracy}"
BIAS_MIN="${BIAS_MIN:--1.25}"
BIAS_MAX="${BIAS_MAX:--0.55}"
BIAS_STEP="${BIAS_STEP:-0.02}"
SAVE_DIR="${SAVE_DIR:-results/stagewise/C_l2_l1_multiseed_shape_calibrated_${TARGET}}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-8}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "/root/miniconda3/bin/python" ]]; then
    PYTHON_BIN="/root/miniconda3/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

"${PYTHON_BIN}" run_evaluation.py --type 0 \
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
  --save-dir "${SAVE_DIR}" \
  --routing soft \
  --tta hflip \
  --calibrate \
  --target "${TARGET}" \
  --bias-min "${BIAS_MIN}" \
  --bias-max "${BIAS_MAX}" \
  --bias-step "${BIAS_STEP}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}"
