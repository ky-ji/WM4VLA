#!/usr/bin/env bash
#
# Evaluate WM4VLA (frozen) and/or WM4VLA+ (adapted) across multiple seeds and
# forecast horizons on Meta-World MT50. Each job shares one physical GPU
# between the policy and world-model subprocess and jobs are dispatched in
# parallel waves across the configured GPUs.
#
# Examples:
#   # Evaluate adapted WM4VLA+ across seeds 0, 1, 2 and horizons 2, 3, 5, 6:
#   WM4VLA_PLUS_CKPT=/path/to/wm4vla_plus/full_weights.pt \
#   bash wm4vla_rlinf/scripts/eval_openpi_metaworld_wm4vla_vs_plus_8gpu.sh
#
#   # Evaluate both frozen WM4VLA and adapted WM4VLA+:
#   WM4VLA_CKPT=/path/to/pi05_base/full_weights.pt \
#   WM4VLA_PLUS_CKPT=/path/to/wm4vla_plus/full_weights.pt \
#   bash wm4vla_rlinf/scripts/eval_openpi_metaworld_wm4vla_vs_plus_8gpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKSPACE_ROOT="$(dirname "${REPO_PATH}")"
EVAL_SCRIPT="${SCRIPT_DIR}/run_openpi_metaworld_wm4vla_subprocess.sh"

WM4VLA_CKPT="${WM4VLA_CKPT:-}"
WM4VLA_PLUS_CKPT="${WM4VLA_PLUS_CKPT:-${WORKSPACE_ROOT}/checkpoints/pi05_metaworld_wm4vla_plus/full_weights.pt}"
SEEDS_STRING="${SEEDS:-0 1 2}"
DELAYS_STRING="${DELAYS:-2 3 5 6}"
GPUS_STRING="${GPUS:-0 1 2 3 4 5 6 7}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-10}"
RUN_ID="${RUN_ID:-$(date +'%Y%m%d-%H%M%S')}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_PATH}/logs/wm4vla_sweep_${RUN_ID}}"

read -r -a SEED_VALUES <<<"${SEEDS_STRING}"
read -r -a DELAY_VALUES <<<"${DELAYS_STRING}"
read -r -a GPU_VALUES <<<"${GPUS_STRING}"

if [[ ${#SEED_VALUES[@]} -lt 1 || ${#DELAY_VALUES[@]} -lt 1 || ${#GPU_VALUES[@]} -lt 1 ]]; then
  echo "SEEDS, DELAYS, and GPUS must each contain at least one value." >&2
  exit 1
fi

METHODS=()
CHECKPOINTS=()
if [[ -n "${WM4VLA_CKPT}" ]]; then
  if [[ ! -f "${WM4VLA_CKPT}" ]]; then
    echo "WM4VLA_CKPT does not exist: ${WM4VLA_CKPT}" >&2
    exit 1
  fi
  METHODS+=("wm4vla")
  CHECKPOINTS+=("${WM4VLA_CKPT}")
fi
if [[ -n "${WM4VLA_PLUS_CKPT}" ]]; then
  if [[ ! -f "${WM4VLA_PLUS_CKPT}" ]]; then
    echo "WM4VLA_PLUS_CKPT does not exist: ${WM4VLA_PLUS_CKPT}" >&2
    exit 1
  fi
  METHODS+=("wm4vla_plus")
  CHECKPOINTS+=("${WM4VLA_PLUS_CKPT}")
fi
if [[ ${#METHODS[@]} -eq 0 ]]; then
  echo "Set at least one of WM4VLA_CKPT or WM4VLA_PLUS_CKPT." >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}"

JOB_METHODS=()
JOB_CKPTS=()
JOB_SEEDS=()
JOB_DELAYS=()
for m_idx in "${!METHODS[@]}"; do
  for seed in "${SEED_VALUES[@]}"; do
    for delay in "${DELAY_VALUES[@]}"; do
      JOB_METHODS+=("${METHODS[${m_idx}]}")
      JOB_CKPTS+=("${CHECKPOINTS[${m_idx}]}")
      JOB_SEEDS+=("${seed}")
      JOB_DELAYS+=("${delay}")
    done
  done
done

total_jobs=${#JOB_METHODS[@]}
max_parallel=${#GPU_VALUES[@]}
echo "Running ${total_jobs} evaluations across ${max_parallel} GPUs (seeds=${SEEDS_STRING}, horizons=${DELAYS_STRING})"

evaluation_failed=0
job_cursor=0
while (( job_cursor < total_jobs )); do
  pids=()
  job_names=()
  wave_count=0
  while (( job_cursor < total_jobs && wave_count < max_parallel )); do
    method="${JOB_METHODS[${job_cursor}]}"
    checkpoint="${JOB_CKPTS[${job_cursor}]}"
    seed="${JOB_SEEDS[${job_cursor}]}"
    delay="${JOB_DELAYS[${job_cursor}]}"
    gpu="${GPU_VALUES[${wave_count}]}"
    seed_dir="${OUTPUT_ROOT}/seed${seed}"
    job_name="${method}_seed${seed}_h${delay}"
    job_dir="${seed_dir}/${method}_h${delay}"
    mkdir -p "${job_dir}"

    echo "Launching ${job_name} on GPU ${gpu} (WM_DELAY=${delay})"
    (
      export POLICY_GPU="${gpu}"
      export WM_GPU="${gpu}"
      export OPENPI_CKPT="${checkpoint}"
      export EVAL_SEED="${seed}"
      export WM_DELAY="${delay}"
      export WM_MAX_DELAY="${WM_MAX_DELAY:-6}"
      export NUM_TRIALS_PER_TASK
      export EXP_NAME="${job_name}"
      export LOG_DIR="${job_dir}"
      export MAIN_LOG_PATH="${job_dir}/evaluation.log"
      export WM_LOG_PATH="${job_dir}/world_model.log"
      bash "${EVAL_SCRIPT}"
    ) >"${job_dir}/launcher.log" 2>&1 &
    pids+=("$!")
    job_names+=("${job_name}")
    job_cursor=$((job_cursor + 1))
    wave_count=$((wave_count + 1))
  done

  for index in "${!pids[@]}"; do
    if wait "${pids[${index}]}"; then
      echo "Completed ${job_names[${index}]}"
    else
      echo "Failed ${job_names[${index}]} (see its launcher.log)" >&2
      evaluation_failed=1
    fi
  done
done

echo "Logs saved under: ${OUTPUT_ROOT}"
exit "${evaluation_failed}"
