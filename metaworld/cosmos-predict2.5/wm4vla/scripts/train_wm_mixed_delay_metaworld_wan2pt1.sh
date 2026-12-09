#!/usr/bin/env bash
# Train a MetaWorld world model with Wan2.1 VAE and mixed delays.
# BATCH_SIZE=64 GRAD_ACCUM_ITER=2 bash wm4vla/scripts/train_wm_mixed_delay_metaworld_wan2pt1.sh \
#  checkpoint.load_path=./outputs/cosmos-predict-outputs/metaworld/metaworld_mixed_delay1_6_wan2pt1_cfgdrop0p2_bsz64_8gpu/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_metaworld_mt50_256_skip_dynamics_single_cam/checkpoints/iter_000002000 \
#  checkpoint.load_training_state=true
# CFG_TRAIN=0 disables classifier-free guidance dropout for a no-CFG control run.
set -euo pipefail

: "${BATCH_SIZE:=${LOCAL_BATCH_SIZE:-64}}"
: "${GRAD_ACCUM_ITER:=2}"
: "${SAMPLED_DELAY_MIN:=1}"
: "${SAMPLED_DELAY_MAX:=6}"
: "${MODEL_MIN_DELAY:=1}"
: "${MODEL_MAX_DELAY:=6}"
: "${MAX_ITER:=20000}"
: "${LR_SCHEDULE_END_ITER:=${MAX_ITER}}"
: "${FIXED_DELAY:=}"
: "${WAN21_VAE_PTH:=${WM4VLA_WAN21_VAE_PATH:-./checkpoints/lightx2v/Wan2.1_VAE.pth}}"
: "${TOKENIZER_VAE_PTH:=${WAN21_VAE_PTH}}"
: "${CFG_TRAIN:=1}"
: "${CFG_DROPOUT_RATE:=0.2}"
: "${CFG_ACTION_DROPOUT_RATE:=${CFG_DROPOUT_RATE}}"
: "${CFG_DELAY_DROPOUT_RATE:=${CFG_DROPOUT_RATE}}"
: "${CFG_TEXT_DROPOUT_RATE:=${CFG_DROPOUT_RATE}}"
: "${CFG_VIDEO_DROPOUT_RATE:=0.0}"

if [[ -n "${FIXED_DELAY}" ]]; then
  echo "FIXED_DELAY must be empty for mixed-delay training." >&2
  exit 1
fi

if (( MAX_ITER < 1 )); then
  echo "MAX_ITER must be >= 1" >&2
  exit 1
fi

if (( BATCH_SIZE < 1 )); then
  echo "BATCH_SIZE must be >= 1" >&2
  exit 1
fi

if (( GRAD_ACCUM_ITER < 1 )); then
  echo "GRAD_ACCUM_ITER must be >= 1" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CFG_ARGS=()
CFG_OUTPUT_TAG="nocfg"
case "${CFG_TRAIN}" in
  1|true|TRUE|yes|YES|on|ON)
    CFG_OUTPUT_TAG="cfgdrop${CFG_DROPOUT_RATE//./p}"
    CFG_ARGS+=(
      "model.config.conditioner.action.dropout_rate=${CFG_ACTION_DROPOUT_RATE}"
      "model.config.conditioner.delay_scalar.dropout_rate=${CFG_DELAY_DROPOUT_RATE}"
      "model.config.conditioner.text.dropout_rate=${CFG_TEXT_DROPOUT_RATE}"
      "model.config.conditioner.use_video_condition.dropout_rate=${CFG_VIDEO_DROPOUT_RATE}"
    )
    ;;
  0|false|FALSE|no|NO|off|OFF)
    ;;
  *)
    echo "CFG_TRAIN must be a boolean: 1/0, true/false, yes/no, on/off" >&2
    exit 1
    ;;
esac

: "${IMAGINAIRE_OUTPUT_ROOT:=./outputs/cosmos-output-paper/metaworld/metaworld_mixed_delay${SAMPLED_DELAY_MIN}_${SAMPLED_DELAY_MAX}_wan2pt1_${CFG_OUTPUT_TAG}_bsz${BATCH_SIZE:-128}_${NPROC_PER_NODE:-8}gpu}"
export IMAGINAIRE_OUTPUT_ROOT

echo "[mixed-delay][metaworld][wan2pt1] delay range [${SAMPLED_DELAY_MIN},${SAMPLED_DELAY_MAX}]"
echo "[mixed-delay][metaworld][wan2pt1] trainer.max_iter=${MAX_ITER}"
echo "[mixed-delay][metaworld][wan2pt1] local_batch_size=${BATCH_SIZE}"
echo "[mixed-delay][metaworld][wan2pt1] grad_accum_iter=${GRAD_ACCUM_ITER}"
echo "[mixed-delay][metaworld][wan2pt1] output_root=${IMAGINAIRE_OUTPUT_ROOT}"
if (( ${#CFG_ARGS[@]} > 0 )); then
  echo "[mixed-delay][metaworld][wan2pt1] cfg_train=enabled action=${CFG_ACTION_DROPOUT_RATE} delay=${CFG_DELAY_DROPOUT_RATE} text=${CFG_TEXT_DROPOUT_RATE} video=${CFG_VIDEO_DROPOUT_RATE}"
else
  echo "[mixed-delay][metaworld][wan2pt1] cfg_train=disabled"
fi
if [[ -n "${TOKENIZER_VAE_PTH}" ]]; then
  echo "[mixed-delay][metaworld][wan2pt1] tokenizer_vae_pth=${TOKENIZER_VAE_PTH}"
else
  echo "[mixed-delay][metaworld][wan2pt1] tokenizer_vae_pth=<upstream default>"
fi

SAMPLED_DELAY_MIN="${SAMPLED_DELAY_MIN}" \
SAMPLED_DELAY_MAX="${SAMPLED_DELAY_MAX}" \
MODEL_MIN_DELAY="${MODEL_MIN_DELAY}" \
MODEL_MAX_DELAY="${MODEL_MAX_DELAY}" \
BATCH_SIZE="${BATCH_SIZE}" \
GRAD_ACCUM_ITER="${GRAD_ACCUM_ITER}" \
MAX_ITER="${MAX_ITER}" \
LR_SCHEDULE_END_ITER="${LR_SCHEDULE_END_ITER}" \
FIXED_DELAY="" \
TOKENIZER_BACKEND="wan2pt1" \
TOKENIZER_VAE_PTH="${TOKENIZER_VAE_PTH}" \
bash "${SCRIPT_DIR}/train_wm_metaworld.sh" "${CFG_ARGS[@]}" "$@"
