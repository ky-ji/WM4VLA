#! /bin/bash

set -euo pipefail

export WM4VLA_RLINF_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
export REPO_PATH="$(dirname "$WM4VLA_RLINF_PATH")"
export EMBODIED_PATH="${REPO_PATH}/examples/embodiment"
export SRC_FILE="${WM4VLA_RLINF_PATH}/scripts/eval_wm4vla_metaworld.py"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export PYTHONPATH="${WM4VLA_RLINF_PATH}/src:${REPO_PATH}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1

CONFIG_NAME="${1:-metaworld_pi05_wm4vla}"
ROBOT_PLATFORM="${2:-${ROBOT_PLATFORM:-LIBERO}}"
export ROBOT_PLATFORM

LOG_DIR="${REPO_PATH}/logs/wm4vla_metaworld_$(date +'%Y%m%d-%H:%M:%S')"
MEGA_LOG_FILE="${LOG_DIR}/eval_wm4vla_metaworld.log"
mkdir -p "${LOG_DIR}"

CMD="python ${SRC_FILE} --config-path ${WM4VLA_RLINF_PATH}/configs --config-name ${CONFIG_NAME} runner.logger.log_path=${LOG_DIR}"
echo "${CMD}"
${CMD} 2>&1 | tee "${MEGA_LOG_FILE}"

