#! /bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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
    WM4VLA_SEED
    WM4VLA_OFFLINE_SEED
    WM4VLA_DELAY_MIN
    WM4VLA_DELAY_MAX
    WM4VLA_HISTORY_FRAMES
    WM4VLA_EXPERIMENT_NAME
    WM4VLA_TRAINER
    WM4VLA_OPTIMIZER_STEPS
    WM4VLA_WORLD_SIZE
    WM4VLA_PER_DEVICE_BATCH
    WM4VLA_GRADIENT_ACCUMULATION
    WM4VLA_GLOBAL_BATCH
    WM4VLA_DATA_LOADER_WORKERS
    WM4VLA_CHECKPOINT_INTERVAL
    PYTHONHASHSEED
    CUBLAS_WORKSPACE_CONFIG
    NVIDIA_TF32_OVERRIDE
    RLINF_PYTHON
)
for variable_name in "${required_variables[@]}"; do
    if [[ -z "${!variable_name:-}" ]]; then
        echo "Required environment variable is unset: ${variable_name}" >&2
        exit 2
    fi
done

IFS=',' read -r -a visible_devices <<< "${CUDA_VISIBLE_DEVICES}"
if [[ "${#visible_devices[@]}" -ne 4 ]]; then
    echo "Canonical WM4VLA SFT requires exactly four visible GPUs." >&2
    exit 2
fi
for device_id in "${visible_devices[@]}"; do
    if [[ -z "${device_id//[[:space:]]/}" ]]; then
        echo "CUDA_VISIBLE_DEVICES contains an empty device ID." >&2
        exit 2
    fi
done

export WM4VLA_ACTOR_PLACEMENT="0-3"
export RLINF_LOG_DIR="${WM4VLA_RUN_DIR}"
if [[ "${PYTHONHASHSEED}" != "${WM4VLA_SEED}" ]]; then
    echo "Canonical WM4VLA SFT requires PYTHONHASHSEED to equal WM4VLA_SEED." >&2
    exit 2
fi
if [[ "${CUBLAS_WORKSPACE_CONFIG}" != ":4096:8" ]]; then
    echo "Canonical WM4VLA SFT requires CUBLAS_WORKSPACE_CONFIG=:4096:8." >&2
    exit 2
fi
if [[ "${NVIDIA_TF32_OVERRIDE}" != "0" ]]; then
    echo "Canonical WM4VLA SFT requires NVIDIA_TF32_OVERRIDE=0." >&2
    exit 2
fi

if [[ ! "${WM4VLA_DELAY_MIN}" =~ ^[0-9]+$ ]] || \
   [[ ! "${WM4VLA_DELAY_MAX}" =~ ^[0-9]+$ ]]; then
    echo "WM4VLA_DELAY_MIN/MAX must be integers." >&2
    exit 2
fi
WM4VLA_DELAY_MIN="$((10#${WM4VLA_DELAY_MIN}))"
WM4VLA_DELAY_MAX="$((10#${WM4VLA_DELAY_MAX}))"
export WM4VLA_DELAY_MIN WM4VLA_DELAY_MAX
if [[ "${WM4VLA_DELAY_MIN}:${WM4VLA_DELAY_MAX}" != "1:6" ]] && \
   [[ "${WM4VLA_DELAY_MIN}:${WM4VLA_DELAY_MAX}" != "5:8" ]] && \
   [[ "${WM4VLA_DELAY_MIN}:${WM4VLA_DELAY_MAX}" != "8:8" ]]; then
    echo "Canonical delay protocol must be DreamDojo 1:6, robustness 5:8, or AAAI alignment 8:8." >&2
    exit 2
fi
if [[ ! "${WM4VLA_HISTORY_FRAMES}" =~ ^[0-9]+$ ]]; then
    echo "WM4VLA_HISTORY_FRAMES must be an integer." >&2
    exit 2
fi
WM4VLA_HISTORY_FRAMES="$((10#${WM4VLA_HISTORY_FRAMES}))"
export WM4VLA_HISTORY_FRAMES
if [[ "${WM4VLA_HISTORY_FRAMES}" -ne "${WM4VLA_DELAY_MAX}" ]]; then
    echo "WM4VLA_HISTORY_FRAMES must equal WM4VLA_DELAY_MAX." >&2
    exit 2
fi
if [[ "${WM4VLA_DELAY_MIN}:${WM4VLA_DELAY_MAX}" == "1:6" ]]; then
    if [[ ! "${WM4VLA_DREAMDOJO_CR1_SHA256:-}" =~ ^[0-9a-f]{64}$ ]]; then
        echo "DreamDojo 1:6 SFT requires WM4VLA_DREAMDOJO_CR1_SHA256." >&2
        exit 2
    fi
elif [[ -n "${WM4VLA_DREAMDOJO_CR1_SHA256:-}" ]]; then
    echo "WM4VLA_DREAMDOJO_CR1_SHA256 is only valid for DreamDojo 1:6." >&2
    exit 2
fi

"${RLINF_PYTHON}" "${SCRIPT_DIR}/wm4vla_canonical_launch_contract.py" "$@"

mkdir -p "${WM4VLA_RUN_DIR}"

echo "Launching canonical MetaWorld WM4VLA SFT"
echo "  GPUs: ${CUDA_VISIBLE_DEVICES} (four local FSDP full_shard ranks)"
echo "  optimizer steps: 30000"
echo "  batch: 8/device x 4 devices x accumulation 1 = 32"
echo "  offline delay range: [${WM4VLA_DELAY_MIN}, ${WM4VLA_DELAY_MAX}]"
echo "  real-history prefix: ${WM4VLA_HISTORY_FRAMES} frames"
echo "  seed: ${WM4VLA_SEED}"
echo "  run directory: ${WM4VLA_RUN_DIR}"

exec bash "${SCRIPT_DIR}/run_vla_sft.sh" \
    metaworld_sft_wm4vla_pi05 \
    "$@"
