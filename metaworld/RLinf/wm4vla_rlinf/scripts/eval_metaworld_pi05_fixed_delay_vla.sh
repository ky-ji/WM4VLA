#!/usr/bin/env bash
# Evaluate a Pi0.5 VLA trained with a fixed observation/action-label delay.
#
# By default this evaluates the delay-4 run produced by
# train_metaworld_pi05_fixed_delay_vla.sh and selects its latest checkpoint:
#
#   bash wm4vla_rlinf/scripts/eval_metaworld_pi05_fixed_delay_vla.sh
#
# Select another delay/checkpoint with environment variables:
#
#   FIXED_DELAY_STEPS=3 CHECKPOINT_STEP=30000 \
#     bash wm4vla_rlinf/scripts/eval_metaworld_pi05_fixed_delay_vla.sh
#
# OPENPI_CKPT may point to a global_step directory, actor directory, or directly
# to full_weights.pt. Additional CLI arguments are forwarded to metaworld_eval.py.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_PATH}"

RLINF_PY="${RLINF_PY:-${REPO_PATH}/.venv/bin/python}"
FIXED_DELAY_STEPS="${FIXED_DELAY_STEPS:-4}"
SAVE_ROOT="${SAVE_ROOT:-./outputs/ablation/ablation_official_d3}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-metaworld_sft_pi05_vla_fixed_delay${FIXED_DELAY_STEPS}}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${SAVE_ROOT}/${EXPERIMENT_NAME}/checkpoints}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-latest}"
MODEL_PATH="${MODEL_PATH:-./checkpoints/pi05_base_pytorch}"
NORM_STATS_DIR="${NORM_STATS_DIR:-${MODEL_PATH}}"

NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-10}"
MAX_STEPS="${MAX_STEPS:-160}"
ACTION_CHUNK="${ACTION_CHUNK:-5}"
POLICY_NUM_STEPS="${POLICY_NUM_STEPS:-5}"
NUM_SAVE_VIDEOS="${NUM_SAVE_VIDEOS:-10}"
VIDEO_TEMP_SUBSAMPLE="${VIDEO_TEMP_SUBSAMPLE:-10}"
GPU_ID="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}"

EVAL_NAME="${EVAL_NAME:-metaworld_pi05_fixed_delay${FIXED_DELAY_STEPS}}"
LOG_ROOT="${LOG_ROOT:-${REPO_PATH}/eval_logs}"
LOG_DIR="${LOG_DIR:-${LOG_ROOT}/${EVAL_NAME}-$(date +'%Y%m%d-%H%M%S')}"
EVAL_SCRIPT="${REPO_PATH}/toolkits/eval_scripts_openpi/metaworld_eval.py"

export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HOME}/.cache/huggingface/datasets}"
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export OTEL_SDK_DISABLED="${OTEL_SDK_DISABLED:-true}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

if ! [[ "${FIXED_DELAY_STEPS}" =~ ^[0-9]+$ ]]; then
  echo "FIXED_DELAY_STEPS must be a non-negative integer: ${FIXED_DELAY_STEPS}" >&2
  exit 1
fi

if [[ ! -x "${RLINF_PY}" ]]; then
  echo "RLinf Python is not executable: ${RLINF_PY}" >&2
  exit 1
fi

if [[ ! -f "${EVAL_SCRIPT}" ]]; then
  echo "MetaWorld evaluation entrypoint not found: ${EVAL_SCRIPT}" >&2
  exit 1
fi

if [[ -z "${OPENPI_CKPT:-}" ]]; then
  if [[ "${CHECKPOINT_STEP}" == "latest" ]]; then
    shopt -s nullglob
    checkpoint_dirs=("${CHECKPOINT_ROOT}"/global_step_*)
    shopt -u nullglob
    if (( ${#checkpoint_dirs[@]} == 0 )); then
      echo "No global_step_* checkpoints found under: ${CHECKPOINT_ROOT}" >&2
      exit 1
    fi
    OPENPI_CKPT="$(printf '%s\n' "${checkpoint_dirs[@]}" | sort -V | tail -n 1)"
  elif [[ "${CHECKPOINT_STEP}" =~ ^[0-9]+$ ]]; then
    OPENPI_CKPT="${CHECKPOINT_ROOT}/global_step_${CHECKPOINT_STEP}"
  else
    echo "CHECKPOINT_STEP must be 'latest' or a non-negative integer: ${CHECKPOINT_STEP}" >&2
    exit 1
  fi
fi

if [[ ! -e "${OPENPI_CKPT}" ]]; then
  echo "OpenPI checkpoint not found: ${OPENPI_CKPT}" >&2
  exit 1
fi

NORM_STATS="${NORM_STATS_DIR}/lerobot/metaworld_mt50/norm_stats.json"
if [[ ! -f "${NORM_STATS}" ]]; then
  echo "MetaWorld normalization statistics not found: ${NORM_STATS}" >&2
  exit 1
fi

mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${LOG_DIR}"

CMD=(
  "${RLINF_PY}" "${EVAL_SCRIPT}"
  --log_dir "${LOG_DIR}"
  --exp_name "${EVAL_NAME}"
  --config_name pi05_metaworld
  --pretrained_path "${OPENPI_CKPT}"
  --norm_stats_dir "${NORM_STATS_DIR}"
  --num_trials_per_task "${NUM_TRIALS_PER_TASK}"
  --max_steps "${MAX_STEPS}"
  --action_chunk "${ACTION_CHUNK}"
  --num_steps "${POLICY_NUM_STEPS}"
  --vlash_delay_steps "${FIXED_DELAY_STEPS}"
  --vlash_state_source previous_action
  --num_save_videos "${NUM_SAVE_VIDEOS}"
  --video_temp_subsample "${VIDEO_TEMP_SUBSAMPLE}"
  "$@"
)

echo "[eval_fixed_delay_vla] delay=${FIXED_DELAY_STEPS}"
echo "[eval_fixed_delay_vla] checkpoint=${OPENPI_CKPT}"
echo "[eval_fixed_delay_vla] norm_stats=${NORM_STATS}"
echo "[eval_fixed_delay_vla] gpu=${GPU_ID}"
echo "[eval_fixed_delay_vla] log_dir=${LOG_DIR}"
echo "[eval_fixed_delay_vla] command:"
printf '  %q' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${CMD[@]}"
