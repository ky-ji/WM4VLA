#!/usr/bin/env bash
# Fine-tune the OpenPI Pi0.5 VLA on MetaWorld with one fixed observation delay.
# The image is taken at t and the supervised action chunk starts at t + delay.
#
# ray start --head --num-gpus=4
# FIXED_DELAY_STEPS=4 \
# RESUME_DIR=./outputs/ablation/ablation_official_d4/metaworld_sft_pi05_vla_fixed_delay4/checkpoints/global_step_28000 \
# bash wm4vla_rlinf/scripts/train_metaworld_pi05_fixed_delay_vla.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_PATH}"

DATASET_ROOT="${DATASET_ROOT:-../data/lerobot/metaworld_mt50}"
MODEL_PATH="${MODEL_PATH:-../checkpoints/pi05_base_pytorch}"
FIXED_DELAY_STEPS="${FIXED_DELAY_STEPS:-1}"
SAVE_ROOT="${SAVE_ROOT:-./outputs/ablation/ablation_official_d4}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-metaworld_sft_pi05_vla_fixed_delay${FIXED_DELAY_STEPS}}"
SAVE_INTERVAL="${SAVE_INTERVAL:-2000}"
GPU_RANKS="${GPU_RANKS:-4-7}"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-../data}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HOME}/.cache/huggingface/datasets}"
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export OTEL_SDK_DISABLED="${OTEL_SDK_DISABLED:-true}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

if [[ ! -f "${DATASET_ROOT}/meta/info.json" ]]; then
  echo "MetaWorld LeRobot dataset not found: ${DATASET_ROOT}" >&2
  exit 1
fi

if [[ ! -f "${MODEL_PATH}/model.safetensors" ]]; then
  echo "OpenPI Pi0.5 checkpoint not found: ${MODEL_PATH}" >&2
  exit 1
fi

NORM_STATS="${MODEL_PATH}/lerobot/metaworld_mt50/norm_stats.json"
if [[ ! -f "${NORM_STATS}" ]]; then
  echo "MetaWorld normalization statistics not found: ${NORM_STATS}" >&2
  exit 1
fi

if ! [[ "${FIXED_DELAY_STEPS}" =~ ^[0-9]+$ ]]; then
  echo "FIXED_DELAY_STEPS must be a non-negative integer: ${FIXED_DELAY_STEPS}" >&2
  exit 1
fi

mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${SAVE_ROOT}"

CMD=(
  bash examples/sft/run_vla_sft.sh metaworld_sft_vlash_pi05
  "data.train_data_paths=${DATASET_ROOT}"
  "runner.logger.log_path=${SAVE_ROOT}"
  "runner.logger.experiment_name=${EXPERIMENT_NAME}"
  "runner.save_interval=${SAVE_INTERVAL}"
  "actor.model.model_path=${MODEL_PATH}"
  "actor.model.vlash.assets_dir=${MODEL_PATH}"
  "actor.model.vlash.dataset_root=${DATASET_ROOT}"
  "actor.model.vlash.fixed_delay_steps=${FIXED_DELAY_STEPS}"
  "cluster.component_placement={actor\\,env\\,rollout:${GPU_RANKS}}"
)

if [[ -n "${RESUME_DIR:-}" ]]; then
  CMD+=("+runner.resume_dir=${RESUME_DIR}")
fi

CMD+=("$@")

echo "[train_fixed_delay_vla] delay=${FIXED_DELAY_STEPS}"
echo "[train_fixed_delay_vla] dataset=${DATASET_ROOT}"
echo "[train_fixed_delay_vla] model=${MODEL_PATH}"
echo "[train_fixed_delay_vla] command:"
printf '  %q' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

"${CMD[@]}"
