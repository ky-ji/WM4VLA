#!/usr/bin/env bash
# Distill the MetaWorld mixed-delay LightVAE teacher without explicit horizon conditioning.
# The valid-action mask is intentionally retained as part of the action prefix.
# bash wm4vla/scripts/train_distill_mixed_delay_metaworld_no_horizon_condition.sh
set -euo pipefail

: "${SAMPLED_DELAY_MIN:=1}"
: "${SAMPLED_DELAY_MAX:=6}"
: "${MAX_ITER:=1000}"
: "${STUDENT_LR_HORIZON:=200}"
: "${FAKE_SCORE_LR_HORIZON:=800}"
: "${TEACHER_ITER:=20000}"
: "${NPROC_PER_NODE:=8}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
: "${BATCH_SIZE:=64}"
: "${FIXED_DELAY:=}"
: "${LIGHTVAE_PTH:=../checkpoints/lightvae_metaworld.safetensors}"
: "${TEACHER_OUTPUT_ROOT:=./outputs/cosmos-output/metaworld_cross_atten_mixed_delay1_6_no_horizon_condition_lightvae_bsz64_8gpu}"
: "${TEACHER_JOB_NAME:=2b_metaworld_mt50_256_skip_dynamics_single_cam}"
printf -v TEACHER_ITER_DIR "iter_%09d" "${TEACHER_ITER}"
: "${TEACHER_CKPT_OVERRIDE:=${TEACHER_OUTPUT_ROOT}/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/${TEACHER_JOB_NAME}/checkpoints/${TEACHER_ITER_DIR}/model_ema_bf16.pt}"
: "${IMAGINAIRE_OUTPUT_ROOT:=./outputs/cosmos-output/student/metaworld_cross_atten_mixed_delay1_6_no_horizon_condition_lightvae_distill1000_bsz64_8gpu}"
export IMAGINAIRE_OUTPUT_ROOT

if [[ -n "${FIXED_DELAY}" ]]; then
  echo "FIXED_DELAY must be empty for mixed-delay distillation." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[ablation][distill][metaworld] action_condition=true horizon_condition=false"
echo "[ablation][distill][metaworld] delay range [${SAMPLED_DELAY_MIN},${SAMPLED_DELAY_MAX}]"
echo "[ablation][distill][metaworld] trainer.max_iter=${MAX_ITER}"
echo "[ablation][distill][metaworld] nproc_per_node=${NPROC_PER_NODE} local_batch_size=${BATCH_SIZE}"
echo "[ablation][distill][metaworld] teacher_ckpt=${TEACHER_CKPT_OVERRIDE}"
echo "[ablation][distill][metaworld] output_root=${IMAGINAIRE_OUTPUT_ROOT}"

TEACHER_CKPT_OVERRIDE="${TEACHER_CKPT_OVERRIDE}" \
TOKENIZER_BACKEND="lightvae" \
LIGHTVAE_PTH="${LIGHTVAE_PTH}" \
MAX_ITER="${MAX_ITER}" \
STUDENT_LR_HORIZON="${STUDENT_LR_HORIZON}" \
FAKE_SCORE_LR_HORIZON="${FAKE_SCORE_LR_HORIZON}" \
NPROC_PER_NODE="${NPROC_PER_NODE}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
BATCH_SIZE="${BATCH_SIZE}" \
exec bash "${SCRIPT_DIR}/train_distill_metaworld.sh" \
  "$@" \
  "dataloader_train.dataset.sampled_delay_min=${SAMPLED_DELAY_MIN}" \
  "dataloader_val.dataset.sampled_delay_min=${SAMPLED_DELAY_MIN}" \
  "dataloader_train.dataset.sampled_delay_max=${SAMPLED_DELAY_MAX}" \
  "dataloader_val.dataset.sampled_delay_max=${SAMPLED_DELAY_MAX}" \
  "model.config.net.use_action_condition=true" \
  "model.config.net.use_horizon_condition=false" \
  "model.config.net_teacher.use_action_condition=true" \
  "model.config.net_teacher.use_horizon_condition=false" \
  "model.config.net_fake_score.use_action_condition=true" \
  "model.config.net_fake_score.use_horizon_condition=false"
