#!/usr/bin/env bash
# CKPT=./outputs/cosmos-output/student/metaworld/metaworld_distill_cross_atten_delay5-8_lightvae/cosmos_interactive/cosmos3_interactive/dmd2_trigflow_distill_wm_metaworld_mt50_256/checkpoints/iter_000006000/model_ema_bf16.pt \
# PYTHON=../cosmos-predict2.5/.venv/bin/python bash wm4vla/scripts/eval_distilled_delay8_metaworld.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${METAWORLD_DATA_ROOT:=./data/metaworld_mt50}"
: "${METAWORLD_T5_EMB_PATH:=${METAWORLD_DATA_ROOT}/meta/t5_embeddings.pkl}"
: "${PYTHON:=../cosmos-predict2.5/.venv/bin/python}"
: "${TASK:=all}"
: "${FIXED_DELAY:=8}"
: "${MODEL_MIN_DELAY:=5}"
: "${MODEL_MAX_DELAY:=8}"
: "${CUDA_VISIBLE_DEVICES:=3}"
: "${TOKENIZER_BACKEND:=lightvae}"
: "${TOKENIZER_VAE_PTH:=}"
: "${LIGHTVAE_PTH:=./outputs/wm4vla/vae/metaworld/wan21_lightvae_distill_metaworld/exports/lightvae_step_0013000.safetensors}"
: "${LIGHTX2V_ROOT:=../LightX2V}"
: "${NUM_STEPS:=1}"
: "${SAMPLES_PER_EPISODE:=20}"
: "${SEED:=42}"
: "${OUTPUT:=}"
: "${SAVE_IMAGES:=./outputs/eval/wm_vis/260702}"
: "${CKPT:?Please set CKPT=/path/to/distilled/model_ema_bf16.pt}"
: "${TASK_INDICES:=}"

if (( FIXED_DELAY < MODEL_MIN_DELAY )); then
  echo "FIXED_DELAY must be >= MODEL_MIN_DELAY (${MODEL_MIN_DELAY})" >&2
  exit 1
fi

if (( FIXED_DELAY > MODEL_MAX_DELAY )); then
  echo "FIXED_DELAY must be <= MODEL_MAX_DELAY (${MODEL_MAX_DELAY})" >&2
  exit 1
fi

case "${TASK}" in
  all|mt50)
    DEFAULT_EXPERIMENT="dmd2_trigflow_distill_wm_metaworld_mt50_256"
    ;;
  task0|0)
    DEFAULT_EXPERIMENT="dmd2_trigflow_distill_wm_metaworld_mt50_256_task0"
    if [[ -z "${TASK_INDICES}" ]]; then
      TASK_INDICES="0"
    fi
    ;;
  *)
    echo "Unsupported TASK=${TASK}" >&2
    echo "Expected one of: all/mt50, task0/0" >&2
    exit 1
    ;;
esac

: "${EXPERIMENT:=${DEFAULT_EXPERIMENT}}"

case "${TOKENIZER_BACKEND}" in
  wan2pt1|lightvae)
    ;;
  *)
    echo "Unsupported TOKENIZER_BACKEND=${TOKENIZER_BACKEND}" >&2
    echo "Expected one of: wan2pt1, lightvae" >&2
    exit 1
    ;;
esac

read -r -a NUM_STEPS_ARR <<< "${NUM_STEPS}"

CMD=(
  "${PYTHON}" wm4vla/scripts/eval_distilled_world_model.py
  --ckpt "${CKPT}"
  --data-root "${METAWORLD_DATA_ROOT}"
  --dataset-format metaworld
  --experiment "${EXPERIMENT}"
  --t5-emb-path "${METAWORLD_T5_EMB_PATH}"
  --num-steps "${NUM_STEPS_ARR[@]}"
  --delays "${FIXED_DELAY}"
  --samples-per-episode "${SAMPLES_PER_EPISODE}"
  --seed "${SEED}"
  --tokenizer-backend "${TOKENIZER_BACKEND}"
)

if [[ -n "${TOKENIZER_VAE_PTH}" ]]; then
  CMD+=(--tokenizer-vae-pth "${TOKENIZER_VAE_PTH}")
elif [[ "${TOKENIZER_BACKEND}" == "lightvae" && -n "${LIGHTVAE_PTH}" ]]; then
  CMD+=(--lightvae-pth "${LIGHTVAE_PTH}")
fi

if [[ -n "${LIGHTX2V_ROOT}" ]]; then
  CMD+=(--lightx2v-root "${LIGHTX2V_ROOT}")
fi

if [[ -n "${OUTPUT}" ]]; then
  CMD+=(--output "${OUTPUT}")
fi

if [[ -n "${SAVE_IMAGES}" ]]; then
  CMD+=(--save-images "${SAVE_IMAGES}")
fi

if [[ -n "${TASK_INDICES}" ]]; then
  read -r -a TASK_INDICES_ARR <<< "${TASK_INDICES}"
  CMD+=(--task-indices "${TASK_INDICES_ARR[@]}")
fi

export METAWORLD_DATA_ROOT
export METAWORLD_T5_EMB_PATH
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "[eval][distill][metaworld] task=${TASK}"
echo "[eval][distill][metaworld] experiment=${EXPERIMENT}"
echo "[eval][distill][metaworld] fixed_delay=${FIXED_DELAY}"
echo "[eval][distill][metaworld] ckpt=${CKPT}"
echo "[eval][distill][metaworld] data_root=${METAWORLD_DATA_ROOT}"
echo "[eval][distill][metaworld] tokenizer_backend=${TOKENIZER_BACKEND}"
echo "[eval][distill][metaworld] repo_root=${REPO_ROOT}"

cd "${REPO_ROOT}"
exec "${CMD[@]}" "$@"
