#!/usr/bin/env bash

set -Eeuo pipefail

readonly SCRIPT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)"
readonly RLINF_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
readonly TRAIN_SCRIPT="${SCRIPT_DIR}/train_vla_sft.py"
readonly CONFIG_NAME=metaworld_sft_wm4vla_pi05_8gpu_equivalent

if [[ "$#" -ne 1 ]] || [[ "$1" != "+runner.resume_dir=null" ]]; then
    printf '%s\n' \
        "sealed launcher requires the sole argument +runner.resume_dir=null" >&2
    exit 2
fi
if [[ -z "${WM4VLA_RUN_DIR:-}" ]] || [[ "${WM4VLA_RUN_DIR}" != /* ]]; then
    printf '%s\n' "WM4VLA_RUN_DIR must be an absolute output root" >&2
    exit 2
fi

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="${RLINF_ROOT}:${LIBERO_REPO_PATH}:${PYTHONPATH:-}"
export DREAMZERO_PATH="${DREAMZERO_PATH:-${RLINF_ROOT}}"
export PYTHONPATH="${DREAMZERO_PATH}:${PYTHONPATH}"

readonly PYTHON_BIN="${RLINF_PYTHON:?RLINF_PYTHON is required}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    printf 'RLINF_PYTHON is not executable: %s\n' "${PYTHON_BIN}" >&2
    exit 2
fi

readonly LOG_DIR="${RLINF_LOG_DIR:?RLINF_LOG_DIR is required}"
readonly LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"
readonly COMMAND=(
    "${PYTHON_BIN}"
    "${TRAIN_SCRIPT}"
    --config-path
    "${SCRIPT_DIR}/config/"
    --config-name
    "${CONFIG_NAME}"
    +runner.resume_dir=null
)
printf '%q ' "${COMMAND[@]}" > "${LOG_FILE}"
printf '\n' >> "${LOG_FILE}"
"${COMMAND[@]}" 2>&1 | tee -a "${LOG_FILE}"
