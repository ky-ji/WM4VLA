#!/usr/bin/env bash
# MetaWorld teacher curriculum over random sampled delay ranges.
# bash wm4vla/scripts/train_wm_delay_curriculum_metaworld.sh
set -euo pipefail
: "${COSMOS_PREDICT2_DEFAULT_LOAD_PATH:=../checkpoints/cosmos_predict2.5_2b/base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt}"
export COSMOS_PREDICT2_DEFAULT_LOAD_PATH

: "${IMAGINAIRE_OUTPUT_ROOT:=./outputs/cosmos-output/teacher/metaworld/metaworld_cross_atten_curriculum5-8}"
export IMAGINAIRE_OUTPUT_ROOT

: "${CURRICULUM_DELAY_MIN:=5}"
: "${CURRICULUM_DELAY_START:=5}"
: "${CURRICULUM_DELAY_END:=8}"
: "${MODEL_MIN_DELAY:=5}"
: "${MODEL_MAX_DELAY:=8}"
: "${STAGE_ITERS:=2000}"
: "${POST_CURRICULUM_MAX_ITER:=10000}"
: "${FIXED_DELAY:=}"

if [[ -n "${FIXED_DELAY}" ]]; then
  echo "FIXED_DELAY must be empty for random-delay curriculum training." >&2
  exit 1
fi

if (( CURRICULUM_DELAY_MIN < MODEL_MIN_DELAY )); then
  echo "CURRICULUM_DELAY_MIN must be >= MODEL_MIN_DELAY (${MODEL_MIN_DELAY})" >&2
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

if (( CURRICULUM_DELAY_END > MODEL_MAX_DELAY )); then
  echo "CURRICULUM_DELAY_END must be <= MODEL_MAX_DELAY (${MODEL_MAX_DELAY})" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for delay_max in $(seq "${CURRICULUM_DELAY_START}" "${CURRICULUM_DELAY_END}"); do
  stage_index=$((delay_max - CURRICULUM_DELAY_START + 1))
  target_iter=$((stage_index * STAGE_ITERS))

  echo "[curriculum][metaworld] delay range [${CURRICULUM_DELAY_MIN},${delay_max}] -> trainer.max_iter=${target_iter}"

  SAMPLED_DELAY_MIN="${CURRICULUM_DELAY_MIN}" \
  SAMPLED_DELAY_MAX="${delay_max}" \
  MODEL_MIN_DELAY="${MODEL_MIN_DELAY}" \
  MODEL_MAX_DELAY="${MODEL_MAX_DELAY}" \
  bash "${SCRIPT_DIR}/train_wm_metaworld.sh" \
    "trainer.max_iter=${target_iter}" \
    "$@"
done

final_curriculum_iter=$(((CURRICULUM_DELAY_END - CURRICULUM_DELAY_START + 1) * STAGE_ITERS))

if (( POST_CURRICULUM_MAX_ITER > final_curriculum_iter )); then
  echo "[curriculum][metaworld] continue delay range [${CURRICULUM_DELAY_MIN},${CURRICULUM_DELAY_END}] -> trainer.max_iter=${POST_CURRICULUM_MAX_ITER}"

  SAMPLED_DELAY_MIN="${CURRICULUM_DELAY_MIN}" \
  SAMPLED_DELAY_MAX="${CURRICULUM_DELAY_END}" \
  MODEL_MIN_DELAY="${MODEL_MIN_DELAY}" \
  MODEL_MAX_DELAY="${MODEL_MAX_DELAY}" \
  bash "${SCRIPT_DIR}/train_wm_metaworld.sh" \
    "trainer.max_iter=${POST_CURRICULUM_MAX_ITER}" \
    "$@"
fi
