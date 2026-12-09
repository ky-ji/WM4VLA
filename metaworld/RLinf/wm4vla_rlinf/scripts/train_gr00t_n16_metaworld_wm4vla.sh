#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

VENV_PATH=${VENV_PATH:-./.venv}
DATASET_PATH=${DATASET_PATH:-./data/metaworld_mt50}
BASE_MODEL_PATH=${BASE_MODEL_PATH:-./outputs/gr00t_n16_metaworld_30k/checkpoint-30000}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/gr00t_n16_metaworld_wm4vla+_a_t_minus_d_30k_from_30k_replace_with_action}

WM_IMAGE_ROOT=${WM_IMAGE_ROOT:-./data/offline_datasets/metaworld_cross_atten_lightweight_delay1_6_random_lightvae08_bsz64_8gpu_20k}
WM_MANIFEST_PATH=${WM_MANIFEST_PATH:-$WM_IMAGE_ROOT/manifest.jsonl}
FALLBACK_TO_REAL_FOR_MISSING=${FALLBACK_TO_REAL_FOR_MISSING:-true}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NUM_GPUS=${NUM_GPUS:-4}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
MAX_STEPS=${MAX_STEPS:-30000}
SAVE_STEPS=${SAVE_STEPS:-2000}
USE_WANDB=${USE_WANDB:-1}
ALLOW_BUSY_GPUS=${ALLOW_BUSY_GPUS:-0}
GPU_BUSY_MEMORY_THRESHOLD_MB=${GPU_BUSY_MEMORY_THRESHOLD_MB:-1024}

NCCL_DEBUG=${NCCL_DEBUG:-WARN}
TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}
TORCH_NCCL_DUMP_ON_TIMEOUT=${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}

if [ ! -d "$WM_IMAGE_ROOT" ]; then
    echo "WM4VLA offline image root does not exist: $WM_IMAGE_ROOT" >&2
    echo "Generate the random-delay offline images before GR00T WM4VLA SFT." >&2
    exit 1
fi
if [ ! -f "$WM_MANIFEST_PATH" ]; then
    echo "WM4VLA manifest does not exist: $WM_MANIFEST_PATH" >&2
    exit 1
fi
if ! [[ "$GPU_BUSY_MEMORY_THRESHOLD_MB" =~ ^[0-9]+$ ]]; then
    echo "GPU_BUSY_MEMORY_THRESHOLD_MB must be a non-negative integer." >&2
    exit 1
fi

if [ "$ALLOW_BUSY_GPUS" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
    IFS=',' read -r -a visible_gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
    busy_gpus=()
    for gpu_id in "${visible_gpu_ids[@]}"; do
        used_memory_mb=$(
            nvidia-smi \
                --id="$gpu_id" \
                --query-gpu=memory.used \
                --format=csv,noheader,nounits
        )
        used_memory_mb=${used_memory_mb//[[:space:]]/}
        if [[ "$used_memory_mb" =~ ^[0-9]+$ ]] && \
            [ "$used_memory_mb" -ge "$GPU_BUSY_MEMORY_THRESHOLD_MB" ]; then
            busy_gpus+=("$gpu_id:${used_memory_mb}MiB")
        fi
    done
    if [ "${#busy_gpus[@]}" -gt 0 ]; then
        echo "Refusing to start distributed GR00T on busy GPUs: ${busy_gpus[*]}" >&2
        echo "Select idle GPUs with CUDA_VISIBLE_DEVICES, or intentionally override with ALLOW_BUSY_GPUS=1." >&2
        exit 1
    fi
fi

export VENV_PATH
export DATASET_PATH
export BASE_MODEL_PATH
export OUTPUT_DIR
export CUDA_VISIBLE_DEVICES
export NUM_GPUS
export PER_DEVICE_BATCH_SIZE
export GRADIENT_ACCUMULATION_STEPS
export MAX_STEPS
export SAVE_STEPS
export USE_WANDB
export NCCL_DEBUG
export TORCH_NCCL_ASYNC_ERROR_HANDLING
export TORCH_NCCL_TRACE_BUFFER_SIZE
export TORCH_NCCL_DUMP_ON_TIMEOUT
export GR00T_WM4VLA_IMAGE_ROOT=$WM_IMAGE_ROOT
export GR00T_WM4VLA_MANIFEST_PATH=$WM_MANIFEST_PATH
export GR00T_WM4VLA_FALLBACK_TO_REAL=$FALLBACK_TO_REAL_FOR_MISSING

cat <<EOF
GR00T N1.6 MetaWorld WM4VLA SFT
  offline images:       $WM_IMAGE_ROOT
  manifest:             $WM_MANIFEST_PATH
  fallback to real:     $FALLBACK_TO_REAL_FOR_MISSING
  policy state slot:    source action a[t-D]
  output:               $OUTPUT_DIR
  per-device batch:     $PER_DEVICE_BATCH_SIZE
  gradient accumulation: $GRADIENT_ACCUMULATION_STEPS
  max steps:            $MAX_STEPS
EOF

mkdir -p "$OUTPUT_DIR"
latest_checkpoint=$(
    find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -type d \
        -name 'checkpoint-*' -printf '%f\n' | sort -V | tail -n 1
)
if [ -n "$latest_checkpoint" ]; then
    echo "  automatic resume:     $OUTPUT_DIR/$latest_checkpoint"
fi

exec "$REPO_ROOT/examples/sft/train_gr00t_n16_metaworld.sh" "$@"
