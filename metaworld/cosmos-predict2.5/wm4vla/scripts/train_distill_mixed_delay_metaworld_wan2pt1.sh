#!/usr/bin/env bash
# Distill the MetaWorld mixed-delay teacher trained with Wan2.1 VAE.
# BATCH_SIZE=32 GRAD_ACCUM_ITER=2 \
# TEACHER_CKPT_OVERRIDE=./outputs/metaworld_mixed_delay1_6_wan2pt1/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_metaworld_mt50_256_skip_dynamics_single_cam/checkpoints/iter_000010000/model_ema_bf16.pt \
# bash wm4vla/scripts/train_distill_mixed_delay_metaworld_wan2pt1.sh
set -euo pipefail

: "${TASK:=all}"
: "${BATCH_SIZE:=32}"
: "${GRAD_ACCUM_ITER:=1}"
: "${NPROC_PER_NODE:=8}"
: "${SAMPLED_DELAY_MIN:=1}"
: "${SAMPLED_DELAY_MAX:=6}"
: "${MODEL_MIN_DELAY:=1}"
: "${MODEL_MAX_DELAY:=6}"
: "${MAX_ITER:=1000}"
: "${STUDENT_LR_HORIZON:=200}"
: "${FAKE_SCORE_LR_HORIZON:=800}"
: "${TEACHER_ITER:=10000}"
: "${TEACHER_BATCH_SIZE:=64}"
: "${TEACHER_NPROC_PER_NODE:=8}"
: "${WAN21_VAE_PTH:=${WM4VLA_WAN21_VAE_PATH:-./checkpoints/lightx2v/Wan2.1_VAE.pth}}"
: "${TOKENIZER_VAE_PTH:=${WAN21_VAE_PTH}}"
: "${ENABLE_SAMPLE_CALLBACKS:=false}"
: "${PYTORCH_CUDA_ALLOC_CONF:=expandable_segments:True}"
: "${FIXED_DELAY:=}"
export PYTORCH_CUDA_ALLOC_CONF

if [[ -n "${FIXED_DELAY}" ]]; then
  echo "FIXED_DELAY must be empty for mixed-delay distillation." >&2
  exit 1
fi

if (( SAMPLED_DELAY_MIN < MODEL_MIN_DELAY )); then
  echo "SAMPLED_DELAY_MIN must be >= MODEL_MIN_DELAY (${MODEL_MIN_DELAY})" >&2
  exit 1
fi

if (( SAMPLED_DELAY_MAX < SAMPLED_DELAY_MIN )); then
  echo "SAMPLED_DELAY_MAX must be >= SAMPLED_DELAY_MIN" >&2
  exit 1
fi

if (( SAMPLED_DELAY_MAX > MODEL_MAX_DELAY )); then
  echo "SAMPLED_DELAY_MAX must be <= MODEL_MAX_DELAY (${MODEL_MAX_DELAY})" >&2
  exit 1
fi

if (( MAX_ITER < 1 || TEACHER_ITER < 1 )); then
  echo "MAX_ITER and TEACHER_ITER must be >= 1" >&2
  exit 1
fi

if (( GRAD_ACCUM_ITER < 1 )); then
  echo "GRAD_ACCUM_ITER must be >= 1" >&2
  exit 1
fi

if (( STUDENT_LR_HORIZON + FAKE_SCORE_LR_HORIZON != MAX_ITER )); then
  echo "Student and fake-score LR horizons must sum to MAX_ITER." >&2
  echo "  student=${STUDENT_LR_HORIZON} fake_score=${FAKE_SCORE_LR_HORIZON} max_iter=${MAX_ITER}" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "${TASK}" in
  all|mt50)
    DEFAULT_TEACHER_JOB_NAME="2b_metaworld_mt50_256_skip_dynamics_single_cam"
    ;;
  task0|0)
    DEFAULT_TEACHER_JOB_NAME="2b_metaworld_mt50_256_skip_dynamics_single_cam_task0"
    ;;
  *)
    echo "Unsupported TASK=${TASK}" >&2
    echo "Expected one of: all/mt50, task0/0" >&2
    exit 1
    ;;
esac

: "${TEACHER_JOB_NAME:=${DEFAULT_TEACHER_JOB_NAME}}"
: "${TEACHER_OUTPUT_ROOT:=./outputs/cosmos-predict-outputs/metaworld/metaworld_mixed_delay${SAMPLED_DELAY_MIN}_${SAMPLED_DELAY_MAX}_wan2pt1_bsz${TEACHER_BATCH_SIZE}_${TEACHER_NPROC_PER_NODE}gpu}"
printf -v TEACHER_ITER_DIR "iter_%09d" "${TEACHER_ITER}"
: "${TEACHER_CKPT_OVERRIDE:=${TEACHER_OUTPUT_ROOT}/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/${TEACHER_JOB_NAME}/checkpoints/${TEACHER_ITER_DIR}/model_ema_bf16.pt}"

: "${IMAGINAIRE_OUTPUT_ROOT:=./outputs/cosmos-predict-outputs/metaworld/student/metaworld_mixed_delay${SAMPLED_DELAY_MIN}_${SAMPLED_DELAY_MAX}_wan2pt1_distill${MAX_ITER}_bsz${BATCH_SIZE}_accum${GRAD_ACCUM_ITER}_${NPROC_PER_NODE}gpu}"
export IMAGINAIRE_OUTPUT_ROOT

SAMPLE_CALLBACK_ARGS=()
if [[ "${ENABLE_SAMPLE_CALLBACKS}" != "true" ]]; then
  SAMPLE_CALLBACK_ARGS+=(
    "trainer.callbacks.every_n_sample_reg.is_sample=false"
    "trainer.callbacks.every_n_sample_ema.is_sample=false"
  )
fi

echo "[distill][metaworld][wan2pt1] task=${TASK}"
echo "[distill][metaworld][wan2pt1] delay range [${SAMPLED_DELAY_MIN},${SAMPLED_DELAY_MAX}]"
echo "[distill][metaworld][wan2pt1] teacher_ckpt=${TEACHER_CKPT_OVERRIDE}"
echo "[distill][metaworld][wan2pt1] teacher_output_root=${TEACHER_OUTPUT_ROOT}"
echo "[distill][metaworld][wan2pt1] trainer.max_iter=${MAX_ITER}"
echo "[distill][metaworld][wan2pt1] lr_horizons=student:${STUDENT_LR_HORIZON},fake_score:${FAKE_SCORE_LR_HORIZON}"
echo "[distill][metaworld][wan2pt1] local_batch_size=${BATCH_SIZE}"
echo "[distill][metaworld][wan2pt1] grad_accum_iter=${GRAD_ACCUM_ITER}"
echo "[distill][metaworld][wan2pt1] output_root=${IMAGINAIRE_OUTPUT_ROOT}"
echo "[distill][metaworld][wan2pt1] tokenizer_vae_pth=${TOKENIZER_VAE_PTH}"
echo "[distill][metaworld][wan2pt1] enable_sample_callbacks=${ENABLE_SAMPLE_CALLBACKS}"
echo "[distill][metaworld][wan2pt1] pytorch_cuda_alloc_conf=${PYTORCH_CUDA_ALLOC_CONF}"

TASK="${TASK}" \
BATCH_SIZE="${BATCH_SIZE}" \
GRAD_ACCUM_ITER="${GRAD_ACCUM_ITER}" \
NPROC_PER_NODE="${NPROC_PER_NODE}" \
MAX_ITER="${MAX_ITER}" \
STUDENT_LR_HORIZON="${STUDENT_LR_HORIZON}" \
FAKE_SCORE_LR_HORIZON="${FAKE_SCORE_LR_HORIZON}" \
TEACHER_CKPT_OVERRIDE="${TEACHER_CKPT_OVERRIDE}" \
TOKENIZER_BACKEND="wan2pt1" \
TOKENIZER_VAE_PTH="${TOKENIZER_VAE_PTH}" \
exec bash "${SCRIPT_DIR}/train_distill_metaworld.sh" \
  "$@" \
  "${SAMPLE_CALLBACK_ARGS[@]}" \
  "dataloader_train.dataset.sampled_delay_min=${SAMPLED_DELAY_MIN}" \
  "dataloader_val.dataset.sampled_delay_min=${SAMPLED_DELAY_MIN}" \
  "dataloader_train.dataset.sampled_delay_max=${SAMPLED_DELAY_MAX}" \
  "dataloader_val.dataset.sampled_delay_max=${SAMPLED_DELAY_MAX}"
