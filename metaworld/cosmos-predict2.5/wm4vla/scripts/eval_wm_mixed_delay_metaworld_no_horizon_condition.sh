#!/usr/bin/env bash
# Evaluate the no-horizon-condition MetaWorld world model on six GPUs.
#
# Default checkpoint: the 20k EMA checkpoint produced by
# train_wm_mixed_delay_metaworld_no_horizon_condition.sh.
#
# bash wm4vla/scripts/eval_wm_mixed_delay_metaworld_no_horizon_condition.sh
# CKPT=/path/to/model_ema_bf16.pt GPU_IDS="2 3 4 5 6 7" \
#   bash wm4vla/scripts/eval_wm_mixed_delay_metaworld_no_horizon_condition.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${TRAIN_OUTPUT_ROOT:=./outputs/cosmos-output/metaworld_cross_atten_mixed_delay1_6_no_horizon_condition_lightvae_bsz64_8gpu}"
: "${JOB_NAME:=2b_metaworld_mt50_256_skip_dynamics_single_cam}"
: "${CKPT_ITER_DIR:=iter_000020000}"
: "${CKPT:=${TRAIN_OUTPUT_ROOT}/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/${JOB_NAME}/checkpoints/${CKPT_ITER_DIR}/model_ema_bf16.pt}"
: "${EVAL_OUTPUT_DIR:=${TRAIN_OUTPUT_ROOT}/eval/${CKPT_ITER_DIR}_delay1_6_500/no_horizon_condition}"
: "${EXPERIMENT_OPTS:=model.config.net.use_action_condition=true model.config.net.use_horizon_condition=false}"

export CKPT EVAL_OUTPUT_DIR EXPERIMENT_OPTS

echo "[eval][ablation][metaworld] action_condition=true horizon_condition=false"
exec bash "${SCRIPT_DIR}/eval_wm_mixed_delay_metaworld_parallel.sh"
