#!/usr/bin/env bash
set -euo pipefail

# Generate WM policy datasets with one process per GPU.
#
# Required:
#   WM_CHECKPOINT_PATH=/path/to/action_sequence_temporal_mlp/checkpoints/best.pkl
#
# Optional overrides:
#   RUN_PATH=./expert
#   OUTPUT_DIR=./wm_policy_data/env_delay_datasets
#   MIN_DELAY=1
#   MAX_DELAY=12
#   ACTION_CHUNK_SIZE=16
#   MAX_SAMPLES_PER_LEVEL=200000
#   NUM_PARTITIONS=4
#   GPU_IDS="0 1 2 3"

WM_CHECKPOINT_PATH="${WM_CHECKPOINT_PATH:-}"


RUN_PATH="${RUN_PATH:-./expert}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/offline_dataset/env_delay_datasets}"
MIN_DELAY="${MIN_DELAY:-1}"
MAX_DELAY="${MAX_DELAY:-12}"
ACTION_CHUNK_SIZE="${ACTION_CHUNK_SIZE:-16}"
MAX_SAMPLES_PER_LEVEL="${MAX_SAMPLES_PER_LEVEL:-200000}"
NUM_PARTITIONS="${NUM_PARTITIONS:-4}"
GPU_IDS="${GPU_IDS:-0 1 2 3}"

if [[ -z "${WM_CHECKPOINT_PATH:-}" ]]; then
  echo "ERROR: WM_CHECKPOINT_PATH is required." >&2
  echo "Example:" >&2
  echo "  WM_CHECKPOINT_PATH=/path/to/checkpoints/best.pkl bash scripts/generate_wm_delay_datasets_4gpu.sh" >&2
  exit 1
fi

read -r -a GPU_ID_ARRAY <<< "${GPU_IDS}"
if [[ "${#GPU_ID_ARRAY[@]}" -ne "${NUM_PARTITIONS}" ]]; then
  echo "ERROR: GPU_IDS must contain NUM_PARTITIONS entries." >&2
  echo "GPU_IDS=${GPU_IDS}" >&2
  echo "NUM_PARTITIONS=${NUM_PARTITIONS}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

pids=()
for partition_index in $(seq 0 "$((NUM_PARTITIONS - 1))"); do
  gpu_id="${GPU_ID_ARRAY[$partition_index]}"
  log_path="${OUTPUT_DIR}/generate_partition_${partition_index}_of_${NUM_PARTITIONS}.log"

  cmd=(
    uv run src/generate_wm_delay_datasets.py
    --config.run-path "${RUN_PATH}"
    --config.wm-checkpoint-path "${WM_CHECKPOINT_PATH}"
    --config.output-dir "${OUTPUT_DIR}"
    --config.min-delay "${MIN_DELAY}"
    --config.max-delay "${MAX_DELAY}"
    --config.action-chunk-size "${ACTION_CHUNK_SIZE}"
    --config.num-partitions "${NUM_PARTITIONS}"
    --config.partition-index "${partition_index}"
  )

  if [[ -n "${MAX_SAMPLES_PER_LEVEL}" ]]; then
    cmd+=(--config.max-samples-per-level "${MAX_SAMPLES_PER_LEVEL}")
  fi

  echo "Starting partition ${partition_index}/${NUM_PARTITIONS} on GPU ${gpu_id}. Log: ${log_path}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" >"${log_path}" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done

if [[ "${failed}" -ne 0 ]]; then
  echo "At least one partition failed. Check logs in ${OUTPUT_DIR}." >&2
  exit 1
fi

echo "All partitions finished. Output: ${OUTPUT_DIR}"
