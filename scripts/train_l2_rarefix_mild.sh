#!/usr/bin/env bash
set -euo pipefail

# Train only the three L2 subtype heads with mild targeted weights for the
# collapsed rare classes, then evaluate them with the current-best L1 ensemble.

OUTPUT_DIR="${OUTPUT_DIR:-saved_models/stagewise_l2_rarefix_mild}"
SAVE_DIR="${SAVE_DIR:-results/stagewise/C_l1_multiseed_l2_rarefix_mild}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EPOCHS="${EPOCHS:-40}"
PATIENCE="${PATIENCE:-8}"
MULTIPLIERS="${MULTIPLIERS:-Prolif_Invasive_Tumor=2.0,Macrophages_2=2.0,Perivascular-Like=2.0}"
EVAL_ONLY="${EVAL_ONLY:-0}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "/root/miniconda3/bin/python" ]]; then
    PYTHON_BIN="/root/miniconda3/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

if [[ "${EVAL_ONLY}" != "1" ]]; then
  "${PYTHON_BIN}" run_train.py --type 0 \
    --tasks l2 \
    --output-dir "${OUTPUT_DIR}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --feature-set spatial \
    --input-mode full \
    --augmentation flip_only \
    --l2-weight-scheme sqrt_inverse \
    --l2-selection macro_f1 \
    --immune-l2-weight-schedule deferred \
    --other-l2-weight-schedule deferred \
    --deferred-start 5 \
    --deferred-ramp-epochs 3 \
    --grad-clip-norm 1.0 \
    --immune-grad-clip-norm 1.0 \
    --l2-class-weight-multipliers "${MULTIPLIERS}" \
    --force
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
  --l2-immune-checkpoint "${OUTPUT_DIR}/l2_immune/best_checkpoint.pt" \
  --l2-stromal-checkpoint "${OUTPUT_DIR}/l2_stromal/best_checkpoint.pt" \
  --l2-tumour-checkpoint "${OUTPUT_DIR}/l2_tumour/best_checkpoint.pt" \
  --save-dir "${SAVE_DIR}" \
  --routing soft \
  --tta hflip \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}"
