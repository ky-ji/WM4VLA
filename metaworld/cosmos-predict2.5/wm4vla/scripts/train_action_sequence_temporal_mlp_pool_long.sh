#!/usr/bin/env bash
set -euo pipefail

: "${ENV_ACTIVATE:=../cosmos-predict2.5/.venv/bin/activate}"
: "${HF_ENDPOINT:=https://hf-mirror.com}"
: "${LEROBOT_LIBERO_DATA_ROOT:=./data/lerobot--libero_10_image@v2.0}"
: "${LEROBOT_LIBERO_T5_EMB_PATH:=${LEROBOT_LIBERO_DATA_ROOT}/meta/t5_embeddings.pkl}"

: "${CONFIG:=cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py}"
: "${EXPERIMENT:=ac_libero_lerobot_256_pixels_2b_task0}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
: "${NPROC_PER_NODE:=8}"
: "${MASTER_PORT:=12374}"
: "${BATCH_SIZE:=56}"
: "${WANDB_MODE:=online}"
: "${CLEAR_PROXY_FOR_WANDB:=1}"
: "${SYSTEM_CA_BUNDLE:=/etc/ssl/certs/ca-certificates.crt}"

: "${CURRICULUM_DELAY_START:=1}"
: "${CURRICULUM_DELAY_END:=8}"
: "${STAGE_ITERS:=2000}"

: "${LOGGING_ITER:=10}"
: "${SAVE_ITER:=1000}"

if [[ ! -f "${ENV_ACTIVATE}" ]]; then
  echo "ENV_ACTIVATE not found: ${ENV_ACTIVATE}" >&2
  exit 1
fi

source "${ENV_ACTIVATE}"

BRANCH_NAME="$(git branch --show-current)"
: "${RUN_TAG:=$(date +%Y%m%d_%H%M%S)}"
: "${WANDB_RUN_NAME:=2b_libero_10_lerobot_256_skip_dynamics_dual_cam_task0__${BRANCH_NAME}__${RUN_TAG}}"
: "${IMAGINAIRE_OUTPUT_ROOT:=./outputs/wm4vla-${BRANCH_NAME}-${RUN_TAG}}"

if [[ "${WANDB_MODE}" == "online" && -z "${WANDB_API_KEY:-}" ]]; then
  if ! wandb login --verify >/dev/null 2>&1; then
    echo "WANDB_MODE=online requires WANDB_API_KEY or a valid wandb login." >&2
    exit 1
  fi
fi

if [[ "${WANDB_MODE}" == "online" && "${CLEAR_PROXY_FOR_WANDB}" == "1" ]]; then
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
fi

if [[ "${WANDB_MODE}" == "online" && -f "${SYSTEM_CA_BUNDLE}" ]]; then
  export SSL_CERT_FILE="${SYSTEM_CA_BUNDLE}"
  export REQUESTS_CA_BUNDLE="${SYSTEM_CA_BUNDLE}"
  export CURL_CA_BUNDLE="${SYSTEM_CA_BUNDLE}"
fi

export HF_ENDPOINT
export LEROBOT_LIBERO_DATA_ROOT
export LEROBOT_LIBERO_T5_EMB_PATH
export IMAGINAIRE_OUTPUT_ROOT
export CUDA_VISIBLE_DEVICES

echo "Branch: ${BRANCH_NAME}"
echo "Output root: ${IMAGINAIRE_OUTPUT_ROOT}"
echo "W&B mode: ${WANDB_MODE}"
echo "W&B run name: ${WANDB_RUN_NAME}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
if [[ "${WANDB_MODE}" == "online" && "${CLEAR_PROXY_FOR_WANDB}" == "1" ]]; then
  echo "Proxy env cleared for W&B online logging."
fi
if [[ "${WANDB_MODE}" == "online" && -f "${SYSTEM_CA_BUNDLE}" ]]; then
  echo "Using CA bundle: ${SYSTEM_CA_BUNDLE}"
fi
echo "Curriculum: [1,${CURRICULUM_DELAY_START}] -> [1,${CURRICULUM_DELAY_END}], stage_iters=${STAGE_ITERS}"

CONFIG="${CONFIG}" \
EXPERIMENT="${EXPERIMENT}" \
MASTER_PORT="${MASTER_PORT}" \
NPROC_PER_NODE="${NPROC_PER_NODE}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
BATCH_SIZE="${BATCH_SIZE}" \
WANDB_MODE="${WANDB_MODE}" \
CURRICULUM_DELAY_START="${CURRICULUM_DELAY_START}" \
CURRICULUM_DELAY_END="${CURRICULUM_DELAY_END}" \
STAGE_ITERS="${STAGE_ITERS}" \
bash wm4vla/scripts/train_wm_delay_curriculum.sh \
  "job.name=${WANDB_RUN_NAME}" \
  trainer.logging_iter="${LOGGING_ITER}" \
  checkpoint.save_iter="${SAVE_ITER}" \
  "$@"
