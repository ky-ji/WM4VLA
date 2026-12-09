#! /usr/bin/env bash
# Train OpenPI Pi0.5 MetaWorld SFT with one fixed-delay WM4VLA offline dataset.
#
# CUDA_VISIBLE_DEVICES=0,1,2,3 ray start --head --num-gpus=4
# bash wm4vla_rlinf/scripts/train_metaworld_pi05_fixed_delay_cross_atten.sh
#
# Resume example:
# RESUME_DIR=./outputs/rlinf/metaworld_sft_wm4vla_pi05_delay8_fixed_cross_atten/checkpoints/global_step_2000 \
# bash wm4vla_rlinf/scripts/train_metaworld_pi05_fixed_delay_cross_atten.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_PATH}"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-../data}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HOME}/.cache/huggingface/datasets}"
export PYTHONPATH="${REPO_PATH}:${REPO_PATH}/wm4vla_rlinf/src:${PYTHONPATH:-}"
export OTEL_SDK_DISABLED="${OTEL_SDK_DISABLED:-true}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

WM4VLA_DELAY="${WM4VLA_DELAY:-6}"
WM_IMAGE_ROOT="${WM_IMAGE_ROOT:-./outputs/wm4vla_offline/metaworld_delay${WM4VLA_DELAY}_cross_atten}"
WM_MANIFEST="${WM_MANIFEST:-${WM_IMAGE_ROOT}/manifest.jsonl}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
TRAIN_DATA_PATHS="${TRAIN_DATA_PATHS:-${HF_LEROBOT_HOME}}"
MODEL_PATH="${MODEL_PATH:-../checkpoints/RLinf-Pi05-MetaWorld-SFT}"
SAVE_ROOT="${SAVE_ROOT:-./outputs/rlinf}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-metaworld_sft_wm4vla_pi05_delay8_fixed_cross_atten}"
SAVE_INTERVAL="${SAVE_INTERVAL:-2000}"
FALLBACK_TO_REAL_FOR_MISSING="${FALLBACK_TO_REAL_FOR_MISSING:-true}"
VALIDATE_MANIFEST_DELAY="${VALIDATE_MANIFEST_DELAY:-true}"

if [[ ! -d "${WM_IMAGE_ROOT}" ]]; then
  echo "WM_IMAGE_ROOT does not exist: ${WM_IMAGE_ROOT}" >&2
  exit 1
fi

if [[ ! -f "${WM_MANIFEST}" ]]; then
  echo "WM_MANIFEST does not exist: ${WM_MANIFEST}" >&2
  exit 1
fi

if [[ "${VALIDATE_MANIFEST_DELAY}" == "true" ]]; then
  WM_MANIFEST="${WM_MANIFEST}" WM4VLA_DELAY="${WM4VLA_DELAY}" "${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

manifest_path = Path(os.environ["WM_MANIFEST"])
expected_delay = int(os.environ["WM4VLA_DELAY"])
delays: set[int] = set()
rows = 0

with manifest_path.open() as file:
    for line in file:
        line = line.strip()
        if not line:
            continue
        rows += 1
        record = json.loads(line)
        delays.add(int(record["delay"]))
        if len(delays) > 1:
            break

if rows == 0:
    print(f"WM_MANIFEST is empty: {manifest_path}", file=sys.stderr)
    sys.exit(1)

if delays != {expected_delay}:
    print(
        "WM_MANIFEST delay mismatch: "
        f"expected delay={expected_delay}, found delays={sorted(delays)} in {manifest_path}.",
        file=sys.stderr,
    )
    print(
        "Set WM_IMAGE_ROOT/WM_MANIFEST to the fixed-delay dataset that matches "
        "WM4VLA_DELAY, or set WM4VLA_DELAY to the dataset delay if that is intended.",
        file=sys.stderr,
    )
    sys.exit(1)
PY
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
  "actor.model.wm4vla_train.delay=${WM4VLA_DELAY}"
  "actor.model.wm4vla_train.wm_image_root=${WM_IMAGE_ROOT}"
  "actor.model.wm4vla_train.manifest_path=${WM_MANIFEST}"
  "actor.model.wm4vla_train.fallback_to_real_for_missing=${FALLBACK_TO_REAL_FOR_MISSING}"
)

if [[ -n "${RESUME_DIR:-}" ]]; then
  CMD+=("+runner.resume_dir=${RESUME_DIR}")
fi

CMD+=("$@")

echo "[train_fixed_delay7_cross_atten] wm4vla_delay=${WM4VLA_DELAY}"
echo "[train_fixed_delay7_cross_atten] wm_image_root=${WM_IMAGE_ROOT}"
echo "[train_fixed_delay7_cross_atten] manifest=${WM_MANIFEST}"
echo "[train_fixed_delay7_cross_atten] command:"
printf '  %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"
