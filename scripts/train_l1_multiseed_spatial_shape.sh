#!/usr/bin/env bash
set -euo pipefail

# Train additional L1-only seeds with the strongest low-risk recipe, then
# evaluate them as an ensemble on top of the pinned current-best L2 models.
#
# Usage examples:
#   bash scripts/train_l1_multiseed_spatial_shape.sh
#   SEEDS="4101 4102" bash scripts/train_l1_multiseed_spatial_shape.sh
#   EVAL_ONLY=1 bash scripts/train_l1_multiseed_spatial_shape.sh

SEEDS="${SEEDS:-4101 4102 4103}"
BASE_OUTPUT_PREFIX="${BASE_OUTPUT_PREFIX:-saved_models/stagewise_l1_spatial_shape_seed}"
RESULT_PREFIX="${RESULT_PREFIX:-results/stagewise/C_l2_l1_multiseed_shape}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EPOCHS="${EPOCHS:-40}"
PATIENCE="${PATIENCE:-8}"
EVAL_ONLY="${EVAL_ONLY:-0}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "/root/miniconda3/bin/python" ]]; then
    PYTHON_BIN="/root/miniconda3/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

BASE_L1_CHECKPOINTS=(
  "saved_models/stagewise_spatial/l1_lineage/best_checkpoint.pt"
  "saved_models/stagewise_spatial_retrain_v1/l1_lineage/best_checkpoint.pt"
  "saved_models/stagewise_l1_lr5e5_head5e4/l1_lineage/best_checkpoint.pt"
  "saved_models/stagewise_l1_jitter005/l1_lineage/best_checkpoint.pt"
  "saved_models/stagewise_l1_spatial_shape_full/l1_lineage/best_checkpoint.pt"
)

NEW_L1_CHECKPOINTS=()

for seed in ${SEEDS}; do
  output_dir="${BASE_OUTPUT_PREFIX}_${seed}"
  checkpoint="${output_dir}/l1_lineage/best_checkpoint.pt"

  if [[ "${EVAL_ONLY}" != "1" ]]; then
    "${PYTHON_BIN}" run_train.py --type 0 \
      --tasks l1 \
      --output-dir "${output_dir}" \
      --batch-size "${BATCH_SIZE}" \
      --num-workers "${NUM_WORKERS}" \
      --epochs "${EPOCHS}" \
      --patience "${PATIENCE}" \
      --seed "${seed}" \
      --feature-set spatial_shape \
      --input-mode full \
      --augmentation flip_only \
      --l1-weight-scheme sqrt_inverse \
      --l1-selection accuracy \
      --grad-clip-norm 1.0 \
      --force
  fi

  if [[ -f "${checkpoint}" ]]; then
    NEW_L1_CHECKPOINTS+=("${checkpoint}")
  else
    echo "Missing checkpoint after seed ${seed}: ${checkpoint}" >&2
    exit 1
  fi
done

"${PYTHON_BIN}" run_evaluation.py --type 0 \
  --model-dir saved_models/stagewise_spatial \
  --l1-checkpoints "${BASE_L1_CHECKPOINTS[@]}" "${NEW_L1_CHECKPOINTS[@]}" \
  --save-dir "${RESULT_PREFIX}_seeds_${SEEDS// /_}" \
  --routing soft \
  --tta hflip \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}"
