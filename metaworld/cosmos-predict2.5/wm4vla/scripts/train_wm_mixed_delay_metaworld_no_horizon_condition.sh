#!/usr/bin/env bash
# Train the MetaWorld mixed-delay ablation without explicit horizon conditioning.
# The valid-action mask is intentionally retained as part of the action prefix.
# bash wm4vla/scripts/train_wm_mixed_delay_metaworld_no_horizon_condition.sh
set -euo pipefail

: "${MAX_ITER:=20000}"
: "${LR_SCHEDULE_END_ITER:=${MAX_ITER}}"
: "${NPROC_PER_NODE:=8}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
: "${BATCH_SIZE:=64}"
: "${FSDP_SHARD_SIZE:=8}"
: "${IMAGINAIRE_OUTPUT_ROOT:=./outputs/cosmos-output/metaworld_cross_atten_mixed_delay1_6_no_horizon_condition_lightvae_bsz64_8gpu}"
export MAX_ITER LR_SCHEDULE_END_ITER NPROC_PER_NODE CUDA_VISIBLE_DEVICES
export BATCH_SIZE FSDP_SHARD_SIZE IMAGINAIRE_OUTPUT_ROOT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[ablation][train][metaworld] action_condition=true horizon_condition=false"
echo "[ablation][train][metaworld] trainer.max_iter=${MAX_ITER}"
echo "[ablation][train][metaworld] nproc_per_node=${NPROC_PER_NODE} local_batch_size=${BATCH_SIZE}"
echo "[ablation][train][metaworld] output_root=${IMAGINAIRE_OUTPUT_ROOT}"

exec bash "${SCRIPT_DIR}/train_wm_mixed_delay_metaworld.sh" \
  "$@" \
  "model.config.net.use_action_condition=true" \
  "model.config.net.use_horizon_condition=false"
