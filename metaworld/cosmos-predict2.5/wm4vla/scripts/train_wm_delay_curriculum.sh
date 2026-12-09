#!/usr/bin/env bash
set -euo pipefail

: "${CONFIG:=wm4vla/configs/action_conditioned/config.py}"
: "${EXPERIMENT:=ac_pi_libero_256_pixels_2b_10}"
: "${MASTER_PORT:=12341}"
: "${NPROC_PER_NODE:=8}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
: "${BATCH_SIZE:=24}"
: "${CURRICULUM_DELAY_MIN:=1}"
: "${CURRICULUM_DELAY_START:=2}"
: "${CURRICULUM_DELAY_END:=8}"
: "${STAGE_ITERS:=2000}"
: "${POST_CURRICULUM_MAX_ITER:=0}"

if (( CURRICULUM_DELAY_MIN < 1 )); then
  echo "CURRICULUM_DELAY_MIN must be >= 1" >&2
  exit 1
fi

if (( CURRICULUM_DELAY_START < CURRICULUM_DELAY_MIN )); then
  echo "CURRICULUM_DELAY_START must be >= CURRICULUM_DELAY_MIN" >&2
  exit 1
fi

if (( CURRICULUM_DELAY_END < CURRICULUM_DELAY_START )); then
  echo "CURRICULUM_DELAY_END must be >= CURRICULUM_DELAY_START" >&2
  exit 1
fi

DELAY_MIN_ARGS=()
if (( CURRICULUM_DELAY_MIN != 1 )); then
  DELAY_MIN_ARGS+=(
    "dataloader_train.dataset.sampled_delay_min=${CURRICULUM_DELAY_MIN}"
    "dataloader_val.dataset.sampled_delay_min=${CURRICULUM_DELAY_MIN}"
  )
fi

for delay_max in $(seq "${CURRICULUM_DELAY_START}" "${CURRICULUM_DELAY_END}"); do
  stage_index=$((delay_max - CURRICULUM_DELAY_START + 1))
  target_iter=$((stage_index * STAGE_ITERS))

  echo "[curriculum] delay range [${CURRICULUM_DELAY_MIN},${delay_max}] -> trainer.max_iter=${target_iter}"
  echo "[curriculum] experiment=${EXPERIMENT}"

  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" -m scripts.train \
    --config="${CONFIG}" -- \
    experiment="${EXPERIMENT}" \
    dataloader_train.batch_size="${BATCH_SIZE}" \
    trainer.max_iter="${target_iter}" \
    "${DELAY_MIN_ARGS[@]}" \
    "dataloader_train.dataset.sampled_delay_max=${delay_max}" \
    "dataloader_val.dataset.sampled_delay_max=${delay_max}" \
    '~dataloader_train.dataloaders' \
    "$@"
done

final_curriculum_iter=$(((CURRICULUM_DELAY_END - CURRICULUM_DELAY_START + 1) * STAGE_ITERS))

if (( POST_CURRICULUM_MAX_ITER > final_curriculum_iter )); then
  echo "[curriculum] continue delay range [${CURRICULUM_DELAY_MIN},${CURRICULUM_DELAY_END}] -> trainer.max_iter=${POST_CURRICULUM_MAX_ITER}"
  echo "[curriculum] experiment=${EXPERIMENT}"

  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" -m scripts.train \
    --config="${CONFIG}" -- \
    experiment="${EXPERIMENT}" \
    dataloader_train.batch_size="${BATCH_SIZE}" \
    trainer.max_iter="${POST_CURRICULUM_MAX_ITER}" \
    "${DELAY_MIN_ARGS[@]}" \
    "dataloader_train.dataset.sampled_delay_max=${CURRICULUM_DELAY_END}" \
    "dataloader_val.dataset.sampled_delay_max=${CURRICULUM_DELAY_END}" \
    '~dataloader_train.dataloaders' \
    "$@"
fi
