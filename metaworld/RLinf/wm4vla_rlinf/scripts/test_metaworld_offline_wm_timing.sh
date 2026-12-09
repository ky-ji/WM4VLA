#! /usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export RLINF_PY="${RLINF_PY:-./.venv/bin/python}"
export WM_PY="${WM_PY:-../cosmos-predict2.5/.venv/bin/python}"
export WM_REPO="${WM_REPO:-../cosmos-predict2.5}"
export LIGHTX2V_ROOT="${LIGHTX2V_ROOT:-../LightX2V}"
export LIGHTVAE_PTH="${LIGHTVAE_PTH:-./outputs/wm4vla/vae/metaworld/5-12/50000/lightvae_step_0050000.safetensors}"
export WM_CHECKPOINT_PATH="${WM_CHECKPOINT_PATH:-./outputs/cosmos-output/metaworld_delay5-12-new_lightvae/20260516/cosmos_interactive/cosmos3_interactive/dmd2_trigflow_distill_wm_metaworld_mt50_256/checkpoints/iter_000020000/model_ema_bf16.pt}"
export METAWORLD_T5_EMB_PATH="${METAWORLD_T5_EMB_PATH:-../data/lerobot/metaworld_mt50/meta/t5_embeddings.pkl}"
export METAWORLD_DATA_ROOT="${METAWORLD_DATA_ROOT:-../data/lerobot/metaworld_mt50}"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-../data}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HOME}/.cache/huggingface/datasets}"
export PYTHONPATH="${REPO_PATH}:${REPO_PATH}/wm4vla_rlinf/src:${PYTHONPATH:-}"

RUN_ID="${RUN_ID:-$(date +'%Y%m%d-%H%M%S')}"
TIMING_OUTPUT_ROOT="${TIMING_OUTPUT_ROOT:-./outputs/wm4vla_offline_timing/${RUN_ID}}"
LOG_DIR="${LOG_DIR:-${REPO_PATH}/logs/wm4vla_offline_timing_test/${RUN_ID}}"
LIMIT_FRAMES="${LIMIT_FRAMES:-1}"
EPISODES="${EPISODES:-0}"
TIMING_GPU="${TIMING_GPU:-0}"

if [[ "${ALLOW_CONCURRENT:-0}" != "1" ]]; then
  if pgrep -af "generate_metaworld_offline_wm_images.py" >/dev/null; then
    echo "Existing offline generation process detected; timing test was not started." >&2
    echo "This avoids competing with the running generation job." >&2
    echo "Run explicitly with ALLOW_CONCURRENT=1 TIMING_GPU=<gpu_id> $0 if you want to test anyway." >&2
    pgrep -af "generate_metaworld_offline_wm_images.py" >&2 || true
    exit 2
  fi
fi

mkdir -p "${TIMING_OUTPUT_ROOT}" "${LOG_DIR}" "${HF_HOME}" "${HF_DATASETS_CACHE}"

CMD=(
  "${RLINF_PY}" "${REPO_PATH}/wm4vla_rlinf/scripts/generate_metaworld_offline_wm_images.py"
  --repo-id lerobot/metaworld_mt50
  --output-root "${TIMING_OUTPUT_ROOT}"
  --delay-min 5
  --delay-max 12
  --manifest-name manifest.timing.jsonl
  --output-pattern "episode_{episode_index:06d}/frame_{frame_index:06d}_delay_{delay:02d}.png"
  --episodes "${EPISODES}"
  --limit-frames "${LIMIT_FRAMES}"
  --overwrite
  --no-progress
  --wm-python "${WM_PY}"
  --wm-checkpoint-path "${WM_CHECKPOINT_PATH}"
  --distill-wm-root "${WM_REPO}"
  --lightvae-pth "${LIGHTVAE_PTH}"
  --lightx2v-root "${LIGHTX2V_ROOT}"
  --t5-emb-path "${METAWORLD_T5_EMB_PATH}"
  --metaworld-data-root "${METAWORLD_DATA_ROOT}"
  --wm-log-path "${LOG_DIR}/wm_server.log"
  --wm-device cuda:0
  --wm-num-steps 1
  --wm-max-delay 12
)

echo "[timing_test] output_root=${TIMING_OUTPUT_ROOT}"
echo "[timing_test] log_dir=${LOG_DIR}"
echo "[timing_test] cuda_visible_devices=${TIMING_GPU}"
printf '[timing_test] command='
printf '%q ' "${CMD[@]}"
printf '\n'

CUDA_VISIBLE_DEVICES="${TIMING_GPU}" "${CMD[@]}" 2>&1 | tee "${LOG_DIR}/generate_timing.log"

echo "[timing_test] frame timing lines:"
if command -v rg >/dev/null 2>&1; then
  rg "\\[frame_timing\\]" "${LOG_DIR}/generate_timing.log" || true
else
  grep "\\[frame_timing\\]" "${LOG_DIR}/generate_timing.log" || true
fi
