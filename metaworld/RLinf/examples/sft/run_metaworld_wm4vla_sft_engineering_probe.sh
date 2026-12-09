#! /bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$#" -ne 1 ]] || [[ "$1" != "start" && "$1" != "resume" ]]; then
    echo "Usage: $0 {start|resume}" >&2
    exit 2
fi
MODE="$1"

required_variables=(
    CUDA_VISIBLE_DEVICES
    WM4VLA_RUN_DIR
    WM4VLA_LEROBOT_HOME
    WM4VLA_DATASET_PATH
    WM4VLA_DATASET_SHA256
    WM4VLA_BASE_POLICY_PATH
    WM4VLA_BASE_POLICY_SHA256
    WM4VLA_OFFLINE_IMAGE_ROOT
    WM4VLA_OFFLINE_MANIFEST
    WM4VLA_OFFLINE_MANIFEST_INDEX
    WM4VLA_OFFLINE_MANIFEST_INDEX_SHA256
    WM4VLA_DATASET_REVISION
    WM4VLA_CODE_GIT_COMMIT
    WM4VLA_LIGHTVAE_SHA256
    WM4VLA_TEACHER_SHA256
    WM4VLA_DMD2_SHA256
)
for variable_name in "${required_variables[@]}"; do
    if [[ -z "${!variable_name:-}" ]]; then
        echo "Required environment variable is unset: ${variable_name}" >&2
        exit 2
    fi
done

IFS=',' read -r -a visible_devices <<< "${CUDA_VISIBLE_DEVICES}"
if [[ "${#visible_devices[@]}" -ne 4 ]]; then
    echo "The WM4VLA engineering probe requires exactly four visible GPUs." >&2
    exit 2
fi
for device_id in "${visible_devices[@]}"; do
    if [[ -z "${device_id//[[:space:]]/}" ]]; then
        echo "CUDA_VISIBLE_DEVICES contains an empty device ID." >&2
        exit 2
    fi
done

export WM4VLA_ACTOR_PLACEMENT="0-3"
export WM4VLA_SEED="${WM4VLA_SEED:-42}"
export WM4VLA_OFFLINE_SEED="${WM4VLA_OFFLINE_SEED:-42}"
export WM4VLA_DELAY_MIN="${WM4VLA_DELAY_MIN:-5}"
export WM4VLA_DELAY_MAX="${WM4VLA_DELAY_MAX:-8}"
export WM4VLA_EXPERIMENT_NAME="${WM4VLA_EXPERIMENT_NAME:-metaworld_pi05_nonpaper_probe_v1}"
export RLINF_LOG_DIR="${WM4VLA_RUN_DIR}"
export PYTHONHASHSEED="${WM4VLA_SEED}"
if [[ -n "${CUBLAS_WORKSPACE_CONFIG:-}" ]] && \
   [[ "${CUBLAS_WORKSPACE_CONFIG}" != ":4096:8" ]]; then
    echo "The WM4VLA engineering probe requires CUBLAS_WORKSPACE_CONFIG=:4096:8." >&2
    exit 2
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

if [[ ! "${WM4VLA_DELAY_MIN}" =~ ^[0-9]+$ ]] || \
   [[ ! "${WM4VLA_DELAY_MAX}" =~ ^[0-9]+$ ]]; then
    echo "WM4VLA_DELAY_MIN/MAX must be integers." >&2
    exit 2
fi
WM4VLA_DELAY_MIN="$((10#${WM4VLA_DELAY_MIN}))"
WM4VLA_DELAY_MAX="$((10#${WM4VLA_DELAY_MAX}))"
export WM4VLA_DELAY_MIN WM4VLA_DELAY_MAX
if [[ "${WM4VLA_DELAY_MIN}:${WM4VLA_DELAY_MAX}" != "5:8" ]] && \
   [[ "${WM4VLA_DELAY_MIN}:${WM4VLA_DELAY_MAX}" != "8:8" ]]; then
    echo "Delay protocol must be robustness 5:8 or AAAI alignment 8:8." >&2
    exit 2
fi

checkpoint_root="${WM4VLA_RUN_DIR}/${WM4VLA_EXPERIMENT_NAME}/checkpoints"
resume_pointer="${checkpoint_root}/latest_resume.json"
if [[ "${MODE}" == "start" ]]; then
    if [[ -e "${resume_pointer}" || -L "${resume_pointer}" ]]; then
        echo "Probe already has a resume pointer; use resume, not start." >&2
        exit 2
    fi
    resume_override=()
else
    if [[ ! -f "${resume_pointer}" || -L "${resume_pointer}" ]]; then
        echo "Complete probe resume pointer is missing: ${resume_pointer}" >&2
        exit 2
    fi
    resume_override=("runner.resume_dir=${resume_pointer}")
fi

mkdir -p "${WM4VLA_RUN_DIR}"

echo "Launching non-paper MetaWorld WM4VLA engineering probe (${MODE})"
echo "  STATUS: non_paper_engineering_probe; paper registry eligibility: false"
echo "  trajectory: 100 optimizer updates; normal execution stop: 20"
echo "  checkpoints: every 20; keep last 2; full weights only at 100"
echo "  batch: 8/device x 4 devices x accumulation 1 = 32"
echo "  GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "  resume pointer: ${resume_pointer}"

exec bash "${SCRIPT_DIR}/run_vla_sft.sh" \
    metaworld_sft_wm4vla_pi05_engineering_probe \
    "${resume_override[@]}"
