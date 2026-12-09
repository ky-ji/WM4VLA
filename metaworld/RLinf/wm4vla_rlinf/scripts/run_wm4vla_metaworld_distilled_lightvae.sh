#! /bin/bash

set -euo pipefail

export WM4VLA_RLINF_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
export REPO_PATH="$(dirname "$WM4VLA_RLINF_PATH")"
export WORKSPACE_ROOT="$(dirname "$REPO_PATH")"
export EMBODIED_PATH="${REPO_PATH}/examples/embodiment"
export SRC_FILE="${WM4VLA_RLINF_PATH}/scripts/eval_wm4vla_metaworld.py"

export DISTILL_WM_ROOT="${DISTILL_WM_ROOT:-${WORKSPACE_ROOT}/cosmos-predict2.5}"
export METAWORLD_DATA_ROOT="${METAWORLD_DATA_ROOT:-${WORKSPACE_ROOT}/data/dataset/lerobot/metaworld_mt50}"
export METAWORLD_T5_EMB_PATH="${METAWORLD_T5_EMB_PATH:-${METAWORLD_DATA_ROOT}/meta/t5_embeddings.pkl}"
export LIGHTX2V_ROOT="${LIGHTX2V_ROOT:-${WORKSPACE_ROOT}/LightX2V}"
export LIGHTVAE_PTH="${LIGHTVAE_PTH:-${LIGHTX2V_ROOT}/save_results/wan21_lightvae_distill_metaworld/exports/lightvae_step_0013000.safetensors}"

export INFERENCE_DELAY="${INFERENCE_DELAY:-1}"
export WM_MAX_DELAY="${WM_MAX_DELAY:-8}"
export WM_NUM_STEPS="${WM_NUM_STEPS:-1}"
export WM_IMAGE_SIZE="${WM_IMAGE_SIZE:-256}"
export METAWORLD_FPS="${METAWORLD_FPS:-80.0}"
export WM_DEVICE="${WM_DEVICE:-cuda:0}"

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export PYTHONPATH="${WM4VLA_RLINF_PATH}/src:${REPO_PATH}:${DISTILL_WM_ROOT}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"

if [[ -z "${WM_CHECKPOINT_PATH:-}" ]]; then
  echo "WM_CHECKPOINT_PATH must be set to the distilled MetaWorld checkpoint." >&2
  exit 1
fi

if [[ ! -e "${WM_CHECKPOINT_PATH}" ]]; then
  echo "WM_CHECKPOINT_PATH does not exist: ${WM_CHECKPOINT_PATH}" >&2
  exit 1
fi

if [[ ! -d "${DISTILL_WM_ROOT}" ]]; then
  echo "DISTILL_WM_ROOT does not exist: ${DISTILL_WM_ROOT}" >&2
  exit 1
fi

if [[ ! -e "${LIGHTVAE_PTH}" ]]; then
  echo "warning: LIGHTVAE_PTH does not exist yet: ${LIGHTVAE_PTH}" >&2
fi

if [[ ! -e "${METAWORLD_T5_EMB_PATH}" ]]; then
  echo "warning: METAWORLD_T5_EMB_PATH not found: ${METAWORLD_T5_EMB_PATH}" >&2
  echo "the accelerated profile uses strict T5 embeddings and will fail unless strict_t5_embeddings=false" >&2
fi

CONFIG_NAME="${1:-metaworld_pi05_wm4vla_distilled_lightvae}"
if [[ $# -gt 0 ]]; then
  shift
fi

LOG_DIR="${LOG_DIR:-${REPO_PATH}/logs/wm4vla_metaworld_distilled_lightvae_$(date +'%Y%m%d-%H:%M:%S')}"
MEGA_LOG_FILE="${LOG_DIR}/eval_wm4vla_metaworld_distilled_lightvae.log"
mkdir -p "${LOG_DIR}"

CMD=(
  python "${SRC_FILE}"
  --config-path "${WM4VLA_RLINF_PATH}/configs"
  --config-name "${CONFIG_NAME}"
  "runner.logger.log_path=${LOG_DIR}"
  "$@"
)

printf '%q ' "${CMD[@]}"
printf '\n'
"${CMD[@]}" 2>&1 | tee "${MEGA_LOG_FILE}"
