#!/usr/bin/env bash
# Train a MetaWorld world model for 20k iterations with mixed delays 1-6.
# bash wm4vla/scripts/train_wm_mixed_delay_metaworld.sh
set -euo pipefail

: "${SAMPLED_DELAY_MIN:=1}"
: "${SAMPLED_DELAY_MAX:=6}"
: "${MODEL_MIN_DELAY:=1}"
: "${MODEL_MAX_DELAY:=6}"
: "${MAX_ITER:=20000}"
: "${LR_SCHEDULE_END_ITER:=${MAX_ITER}}"
: "${NPROC_PER_NODE:=8}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
: "${BATCH_SIZE:=64}"
: "${FSDP_SHARD_SIZE:=8}"
: "${FIXED_DELAY:=}"
: "${IMAGINAIRE_OUTPUT_ROOT:=./outputs/metaworld_mixed_delay1_6_lightvae_bsz64_8gpu}"
export IMAGINAIRE_OUTPUT_ROOT

if [[ -n "${FIXED_DELAY}" ]]; then
  echo "FIXED_DELAY must be empty for mixed-delay training." >&2
  exit 1
fi

if (( MAX_ITER < 1 )); then
  echo "MAX_ITER must be >= 1" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[mixed-delay][metaworld] delay range [${SAMPLED_DELAY_MIN},${SAMPLED_DELAY_MAX}]"
echo "[mixed-delay][metaworld] trainer.max_iter=${MAX_ITER}"
echo "[mixed-delay][metaworld] nproc_per_node=${NPROC_PER_NODE} local_batch_size=${BATCH_SIZE}"

SAMPLED_DELAY_MIN="${SAMPLED_DELAY_MIN}" \
SAMPLED_DELAY_MAX="${SAMPLED_DELAY_MAX}" \
MODEL_MIN_DELAY="${MODEL_MIN_DELAY}" \
MODEL_MAX_DELAY="${MODEL_MAX_DELAY}" \
MAX_ITER="${MAX_ITER}" \
LR_SCHEDULE_END_ITER="${LR_SCHEDULE_END_ITER}" \
NPROC_PER_NODE="${NPROC_PER_NODE}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
BATCH_SIZE="${BATCH_SIZE}" \
FSDP_SHARD_SIZE="${FSDP_SHARD_SIZE}" \
FIXED_DELAY="" \
bash "${SCRIPT_DIR}/train_wm_metaworld.sh" "$@"
