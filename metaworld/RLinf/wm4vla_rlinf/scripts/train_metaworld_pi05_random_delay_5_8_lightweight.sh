#! /usr/bin/env bash
# Train OpenPI Pi0.5 MetaWorld SFT with the lightweight random-delay WM4VLA
# offline dataset using delay in [1, 6]. The legacy filename is retained so
# existing launch commands continue to work.
# CUDA_VISIBLE_DEVICES=0,1,2,3 ray start --head --num-gpus=4
# RESUME_DIR=./outputs/rlinf/metaworld_sft_wm4vla_pi05_delay1_6_random_lightweight/checkpoints/global_step_8000 \
# bash wm4vla_rlinf/scripts/train_metaworld_pi05_random_delay_5_8_lightweight.sh


set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKSPACE_ROOT="$(dirname "${REPO_PATH}")"

cd "${REPO_PATH}"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${WORKSPACE_ROOT}/data}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HOME}/.cache/huggingface/datasets}"
export PYTHONPATH="${REPO_PATH}:${REPO_PATH}/wm4vla_rlinf/src:${PYTHONPATH:-}"
export OTEL_SDK_DISABLED="${OTEL_SDK_DISABLED:-true}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

WM_IMAGE_ROOT="${WM_IMAGE_ROOT:-./outputs/wm4vla_offline}"
RANDOM_MANIFEST="${RANDOM_MANIFEST:-${WM_IMAGE_ROOT}/manifest.jsonl}"
TRAIN_DATA_PATHS="${TRAIN_DATA_PATHS:-${HF_LEROBOT_HOME}}"
MODEL_PATH="${MODEL_PATH:-${WORKSPACE_ROOT}/checkpoints/RLinf-Pi05-MetaWorld-SFT}"
SAVE_ROOT="${SAVE_ROOT:-./outputs/rlinf}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-metaworld_sft_wm4vla_pi05_delay1_6_random_lightweight}"
SAVE_INTERVAL="${SAVE_INTERVAL:-2000}"
WM4VLA_DELAY_FALLBACK="${WM4VLA_DELAY_FALLBACK:-6}"
FALLBACK_TO_REAL_FOR_MISSING="${FALLBACK_TO_REAL_FOR_MISSING:-true}"

if [[ ! -f "${RANDOM_MANIFEST}" ]]; then
  echo "RANDOM_MANIFEST does not exist: ${RANDOM_MANIFEST}" >&2
  echo "Run wm4vla_rlinf/scripts/generate_metaworld_random_delay_5_8_lightweight.sh first." >&2
  exit 1
fi

mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}"

CMD=(
  bash examples/sft/run_vla_sft.sh metaworld_sft_wm4vla_pi05
  "data.train_data_paths=${TRAIN_DATA_PATHS}"
  "runner.logger.log_path=${SAVE_ROOT}"
  "runner.logger.experiment_name=${EXPERIMENT_NAME}"
  "runner.save_interval=${SAVE_INTERVAL}"
  "actor.model.model_path=${MODEL_PATH}"
  "actor.model.wm4vla_train.enabled=true"
  "actor.model.wm4vla_train.delay=${WM4VLA_DELAY_FALLBACK}"
  "actor.model.wm4vla_train.wm_image_root=${WM_IMAGE_ROOT}"
  "actor.model.wm4vla_train.manifest_path=${RANDOM_MANIFEST}"
  "actor.model.wm4vla_train.fallback_to_real_for_missing=${FALLBACK_TO_REAL_FOR_MISSING}"
)

if [[ -n "${RESUME_DIR:-}" ]]; then
  CMD+=("+runner.resume_dir=${RESUME_DIR}")
fi

CMD+=("$@")

echo "[train_random_delay_lightweight] wm_image_root=${WM_IMAGE_ROOT}"
echo "[train_random_delay_lightweight] manifest=${RANDOM_MANIFEST}"
echo "[train_random_delay_lightweight] command:"
printf '  %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"
