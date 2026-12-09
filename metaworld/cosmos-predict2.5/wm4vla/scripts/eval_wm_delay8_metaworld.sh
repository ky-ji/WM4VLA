#!/usr/bin/env bash
# Evaluate a MetaWorld teacher world model across mixed delays 1-6.
#
# CKPT=/path/to/model_ema_bf16.pt \
# SAVE_IMAGES=outputs/eval_wm/metaworld_delay1_6/images \
# OUTPUT=outputs/eval_wm/metaworld_delay1_6/results.json \
# bash wm4vla/scripts/eval_wm_delay8_metaworld.sh
set -euo pipefail

: "${METAWORLD_DATA_ROOT:=./data/metaworld_mt50}"
: "${METAWORLD_T5_EMB_PATH:=${METAWORLD_DATA_ROOT}/meta/t5_embeddings.pkl}"
: "${EXPERIMENT:=ac_metaworld_mt50_256_pixels_2b}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${CKPT:?Please set CKPT=/path/to/model_ema_bf16.pt}"
: "${DELAYS:=1 2 3 4 5 6}"
: "${MODEL_MIN_DELAY:=1}"
: "${MODEL_MAX_DELAY:=6}"
: "${NUM_STEPS:=35}"
: "${SAMPLES_PER_EPISODE:=5}"
: "${GUIDANCE:=0.0}"
: "${SEED:=42}"
: "${OUTPUT:=}"
: "${SAVE_IMAGES:=}"
: "${TOKENIZER_BACKEND:=lightvae}"
: "${TOKENIZER_VAE_PTH:=}"
: "${LIGHTVAE_PTH:=./outputs/tmp-wm4vla/vae/metaworld/wan21_lightvae_distill_metaworld_delay5_8_ddp8/exports/lightvae_step_0010000.safetensors}"
: "${LIGHTX2V_ROOT:=../LightX2V}"
: "${TASK_INDICES:=}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

for arg in "$@"; do
  if [[ "${arg}" == "--delays" || "${arg}" == --delays=* ]]; then
    echo "Set delays through DELAYS (for example DELAYS='1 3 6') instead of --delays." >&2
    exit 1
  fi
done

read -r -a DELAYS_ARR <<< "${DELAYS}"
if (( ${#DELAYS_ARR[@]} == 0 )); then
  echo "DELAYS must contain at least one delay." >&2
  exit 1
fi

for delay in "${DELAYS_ARR[@]}"; do
  if [[ ! "${delay}" =~ ^[0-9]+$ ]]; then
    echo "Each DELAYS value must be an integer; got ${delay}." >&2
    exit 1
  fi
  if (( delay < MODEL_MIN_DELAY || delay > MODEL_MAX_DELAY )); then
    echo "Each DELAYS value must be in [${MODEL_MIN_DELAY},${MODEL_MAX_DELAY}]; got ${delay}." >&2
    exit 1
  fi
done

CMD=(
  python wm4vla/scripts/eval_world_model.py
  --ckpt "${CKPT}"
  --data-root "${METAWORLD_DATA_ROOT}"
  --experiment "${EXPERIMENT}"
  --t5-emb-path "${METAWORLD_T5_EMB_PATH}"
  --num-steps "${NUM_STEPS}"
  --guidance "${GUIDANCE}"
  --samples-per-episode "${SAMPLES_PER_EPISODE}"
  --seed "${SEED}"
  --delays "${DELAYS_ARR[@]}"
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

echo "[eval][metaworld] experiment=${EXPERIMENT}"
echo "[eval][metaworld] data_root=${METAWORLD_DATA_ROOT}"
echo "[eval][metaworld] delays=${DELAYS_ARR[*]}"
echo "[eval][metaworld] ckpt=${CKPT}"
echo "[eval][metaworld] tokenizer_backend=${TOKENIZER_BACKEND}"

cd "${REPO_ROOT}"
exec "${CMD[@]}" "$@"
