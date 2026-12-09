#!/usr/bin/env bash
# Usage: bash wm4vla_rlinf/scripts/run_openpi_metaworld_wm4vla_subprocess.sh
#
# Supports both Cosmos-Predict2.5-2B (default: WM_BACKEND=cosmos) and
# DreamDojo (WM_BACKEND=dreamdojo, requires DREAMDOJO_CR1_EMB_PATH).
# Set WM_ACCELERATED=true to enable full-graph torch.compile + source-only
# encoding + selective decoding inside the world-model subprocess.

set -euo pipefail


# Honor run-local seed cancellation before loading any model or using a GPU.
if [[ -n "${LOG_DIR:-}" ]]; then
  bash "$(dirname -- "${BASH_SOURCE[0]}")/check_eval_seed_selection.sh" \
    "${LOG_DIR}" "${EVAL_SEED:-0}" || exit "$?"
fi

first_existing() {
  for candidate in "$@"; do
    if [[ -e "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  printf '%s\n' "$1"
}

require_path() {
  local name="$1"
  local path="$2"
  if [[ ! -e "${path}" ]]; then
    echo "${name} does not exist: ${path}" >&2
    exit 1
  fi
}

export WM4VLA_RLINF_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
export REPO_PATH="$(dirname "${WM4VLA_RLINF_PATH}")"
export WORKSPACE_ROOT="$(dirname "${REPO_PATH}")"
export RLINF_PY="${RLINF_PY:-${REPO_PATH}/.venv/bin/python}"
export OPENPI_EVAL_SCRIPT="${REPO_PATH}/toolkits/eval_scripts_openpi/metaworld_eval.py"
export WM4VLA_SRC="${WM4VLA_RLINF_PATH}/src"
export WM_SERVER="${WM4VLA_RLINF_PATH}/scripts/wm4vla_world_model_server.py"

export POLICY_GPU="${POLICY_GPU:-0}"
export WM_GPU="${WM_GPU:-0}"

export OPENPI_CKPT="${OPENPI_CKPT:-${CKPT:-${WORKSPACE_ROOT}/checkpoints/pi05_metaworld_wm4vla_plus/full_weights.pt}}"
export NORM_STATS_DIR="${NORM_STATS_DIR:-${WORKSPACE_ROOT}/checkpoints/RLinf-Pi05-MetaWorld-SFT}"

export WM_BACKEND="${WM_BACKEND:-cosmos}"
export WM_ACCELERATED="${WM_ACCELERATED:-false}"
export WM_REPO="${WM_REPO:-${DISTILL_WM_ROOT:-${WORKSPACE_ROOT}/cosmos-predict2.5}}"
export DEFAULT_WM_PY="${WM_REPO}/.venv/bin/python"
export WM_PY="${WM_PY:-${DEFAULT_WM_PY}}"
export LIGHTX2V_ROOT="${LIGHTX2V_ROOT:-${WORKSPACE_ROOT}/LightX2V}"
export LIGHTVAE_PTH="${LIGHTVAE_PTH:-$(first_existing \
  "${WORKSPACE_ROOT}/checkpoints/lightvae_metaworld.safetensors"
)}"
export WM_CHECKPOINT_PATH="${WM_CHECKPOINT_PATH:-$(first_existing \
  "${WORKSPACE_ROOT}/checkpoints/wm_metaworld_distilled/model_ema_bf16.pt"
)}"
export METAWORLD_T5_EMB_PATH="${METAWORLD_T5_EMB_PATH:-$(first_existing \
  "${WORKSPACE_ROOT}/data/lerobot/metaworld_mt50/meta/t5_embeddings.pkl"
)}"
export DREAMDOJO_CR1_EMB_PATH="${DREAMDOJO_CR1_EMB_PATH:-${WORKSPACE_ROOT}/checkpoints/dreamdojo_2b_pretrain/cr1_empty_string_text_embeddings.pt}"

export EXP_NAME="${EXP_NAME:-metaworld_wm4vla_pi05_${WM_BACKEND}_h${WM_DELAY:-2}_subprocess}"
export CONFIG_NAME="${CONFIG_NAME:-pi05_metaworld}"
export NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-10}"
export MAX_STEPS="${MAX_STEPS:-160}"
export ACTION_CHUNK="${ACTION_CHUNK:-5}"
export POLICY_NUM_STEPS="${POLICY_NUM_STEPS:-5}"
export NUM_SAVE_VIDEOS="${NUM_SAVE_VIDEOS:-10}"
export VIDEO_TEMP_SUBSAMPLE="${VIDEO_TEMP_SUBSAMPLE:-10}"
export EVAL_SEED="${EVAL_SEED:-0}"

export WM_DELAY="${WM_DELAY:-2}"
export WM_MAX_DELAY="${WM_MAX_DELAY:-6}"
export WM_NUM_STEPS="${WM_NUM_STEPS:-1}"
export WM_IMAGE_SIZE="${WM_IMAGE_SIZE:-256}"
export WM_FPS="${WM_FPS:-80}"
export WM_DEVICE="${WM_DEVICE:-cuda:0}"
export WM_STARTUP_TIMEOUT="${WM_STARTUP_TIMEOUT:-600}"
export WM_REQUEST_TIMEOUT="${WM_REQUEST_TIMEOUT:-600}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
# Some minimal images install NVIDIA's EGL library without registering its
# GLVND vendor file, causing Mesa to be selected and DRI2 initialization to fail.
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-${WM4VLA_RLINF_PATH}/configs/10_nvidia_egl.json}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export OTEL_SDK_DISABLED="${OTEL_SDK_DISABLED:-true}"
# OpenPI evaluation uses PyTorch. Prevent Transformers from importing an
# unrelated TensorFlow installation (which may also contain stale bytecode).
export USE_TF="${USE_TF:-0}"
export PYTHONPATH="${WM4VLA_SRC}:${REPO_PATH}:${PYTHONPATH:-}"

export LOG_DIR="${LOG_DIR:-${REPO_PATH}/logs/openpi_metaworld_wm4vla_subprocess_$(date +'%Y%m%d-%H:%M:%S')}"
export WM_LOG_PATH="${WM_LOG_PATH:-${LOG_DIR}/wm4vla_world_model_server.log}"
export MAIN_LOG_PATH="${MAIN_LOG_PATH:-${LOG_DIR}/openpi_metaworld_wm4vla_eval.log}"
mkdir -p "${LOG_DIR}"

require_path "OPENPI_EVAL_SCRIPT" "${OPENPI_EVAL_SCRIPT}"
require_path "RLINF_PY" "${RLINF_PY}"
require_path "OPENPI_CKPT" "${OPENPI_CKPT}"
require_path "NORM_STATS_DIR" "${NORM_STATS_DIR}"

CMD=(
  "${RLINF_PY}" "${OPENPI_EVAL_SCRIPT}"
  --exp_name "${EXP_NAME}"
  --config_name "${CONFIG_NAME}"
  --pretrained_path "${OPENPI_CKPT}"
  --norm_stats_dir "${NORM_STATS_DIR}"
  --seed "${EVAL_SEED}"
  --num_trials_per_task "${NUM_TRIALS_PER_TASK}"
  --max_steps "${MAX_STEPS}"
  --action_chunk "${ACTION_CHUNK}"
  --num_steps "${POLICY_NUM_STEPS}"
  --wm4vla_delay_steps "${WM_DELAY}"
  --num_save_videos "${NUM_SAVE_VIDEOS}"
  --video_temp_subsample "${VIDEO_TEMP_SUBSAMPLE}"
)

if (( WM_DELAY > 0 )); then
  case "${WM_BACKEND}" in
    cosmos|dreamdojo) ;;
    *)
      echo "Unsupported WM_BACKEND=${WM_BACKEND}. Expected 'cosmos' or 'dreamdojo'." >&2
      exit 1
      ;;
  esac

  require_path "WM_REPO" "${WM_REPO}"
  require_path "WM_PY" "${WM_PY}"
  require_path "WM_SERVER" "${WM_SERVER}"
  require_path "WM_CHECKPOINT_PATH" "${WM_CHECKPOINT_PATH}"
  require_path "LIGHTX2V_ROOT" "${LIGHTX2V_ROOT}"

  if [[ "${WM_BACKEND}" == "dreamdojo" ]]; then
    require_path "DREAMDOJO_CR1_EMB_PATH" "${DREAMDOJO_CR1_EMB_PATH}"
  elif [[ ! -e "${METAWORLD_T5_EMB_PATH}" ]]; then
    echo "warning: METAWORLD_T5_EMB_PATH not found; adapter will use zero embeddings: ${METAWORLD_T5_EMB_PATH}" >&2
  fi

  if [[ -f "${WM_CHECKPOINT_PATH}" ]]; then
    if ! "${WM_PY}" - "${WM_CHECKPOINT_PATH}" <<'PY'; then
import sys

import torch

checkpoint = torch.load(
    sys.argv[1],
    map_location="cpu",
    weights_only=False,
    mmap=True,
)
if isinstance(checkpoint, dict) and isinstance(checkpoint.get("model"), dict):
    checkpoint = checkpoint["model"]
if not isinstance(checkpoint, dict) or not any(
    key.startswith(("net.", "net_ema.")) for key in checkpoint
):
    raise ValueError(
        "expected a Cosmos/DreamDojo world-model checkpoint with net.* or net_ema.* keys"
    )
PY
      echo "WM_CHECKPOINT_PATH is not a distilled world-model checkpoint: ${WM_CHECKPOINT_PATH}" >&2
      exit 1
    fi
  fi

  if [[ ! -e "${LIGHTVAE_PTH}" ]]; then
    echo "warning: LIGHTVAE_PTH does not exist yet: ${LIGHTVAE_PTH}" >&2
  else
    if ! "${WM_PY}" - "${LIGHTVAE_PTH}" <<'PY'; then
import sys
from safetensors import safe_open

with safe_open(sys.argv[1], framework="pt", device="cpu") as handle:
    keys = list(handle.keys())
if not keys:
    raise RuntimeError(f"no tensors found in {sys.argv[1]}")
PY
      echo "LIGHTVAE_PTH is not a readable safetensors file: ${LIGHTVAE_PTH}" >&2
      exit 1
    fi
  fi

  WM_KWARGS="$("${RLINF_PY}" - <<'PY'
import glob
import json
import os
import subprocess

wm_py = os.environ["WM_PY"]
wm_site = subprocess.check_output(
    [wm_py, "-c", "import site; print(site.getsitepackages()[0])"],
    text=True,
).strip()

ld_paths = []
ld_paths.extend(glob.glob(f"{wm_site}/nvidia/*/lib"))
ld_paths.extend(glob.glob(f"{wm_site}/nvidia/*/lib64"))
if os.environ.get("LD_LIBRARY_PATH"):
    ld_paths.append(os.environ["LD_LIBRARY_PATH"])

payload = {
    "python": wm_py,
    "server_path": os.environ["WM_SERVER"],
    "env": {
        "CUDA_VISIBLE_DEVICES": os.environ["WM_GPU"],
        "PYTHONPATH": os.pathsep.join(
            [
                os.environ["WM4VLA_SRC"],
                os.environ["WM_REPO"],
                os.environ["LIGHTX2V_ROOT"],
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
        "LD_LIBRARY_PATH": os.pathsep.join(path for path in ld_paths if path),
    },
    "startup_timeout": float(os.environ["WM_STARTUP_TIMEOUT"]),
    "request_timeout": float(os.environ["WM_REQUEST_TIMEOUT"]),
    "log_path": os.environ["WM_LOG_PATH"],
}

if os.environ.get("WM_BACKEND") == "dreamdojo":
    payload["inner_class_path"] = (
        "wm4vla_rlinf.adapters.metaworld_distilled_lightvae."
        "MetaWorldDreamDojoDistilledLightVAEWorldModel"
    )
    payload["inner_init_kwargs"] = {
        "conditioning_contract": "dreamdojo_cr1_union_v1",
        "dreamdojo_cr1_emb_path": os.environ["DREAMDOJO_CR1_EMB_PATH"],
        "t5_emb_path": None,
    }

if os.environ.get("WM_ACCELERATED", "false").lower() in ("1", "true", "yes"):
    inner = payload.setdefault("inner_init_kwargs", {})
    inner["posttrain_acceleration"] = {
        "enabled": True,
        "compile_net": "reduce-overhead",
        "compile_fullgraph": True,
        "compile_dynamic": False,
        "compile_compatible_rmsnorm": True,
        "compile_compatible_rope": True,
        "source_only_vae_encode": True,
        "single_frame_vae_decode": True,
        "warmup_calls": 3,
    }

print(json.dumps(payload))
PY
  )"
  export WM_KWARGS

  CMD+=(
    --wm4vla_world_model_class "wm4vla_rlinf.adapters.subprocess_world_model.SubprocessMetaWorldWorldModel"
    --wm4vla_world_model_init_kwargs_json "${WM_KWARGS}"
    --wm4vla_checkpoint_path "${WM_CHECKPOINT_PATH}"
    --wm4vla_distill_wm_root "${WM_REPO}"
    --wm4vla_lightvae_pth "${LIGHTVAE_PTH}"
    --wm4vla_lightx2v_root "${LIGHTX2V_ROOT}"
    --wm4vla_image_size "${WM_IMAGE_SIZE}"
    --wm4vla_fps "${WM_FPS}"
    --wm4vla_max_delay "${WM_MAX_DELAY}"
    --wm4vla_num_steps "${WM_NUM_STEPS}"
    --wm4vla_device "${WM_DEVICE}"
  )
  if [[ "${WM_BACKEND}" == "cosmos" ]]; then
    CMD+=(--wm4vla_t5_emb_path "${METAWORLD_T5_EMB_PATH}")
  fi
fi

CMD+=("$@")

echo "policy_gpu=${POLICY_GPU} wm_gpu=${WM_GPU} wm_backend=${WM_BACKEND} wm_delay=${WM_DELAY} wm_accelerated=${WM_ACCELERATED}"
echo "wm_repo=${WM_REPO}"
echo "wm_python=${WM_PY}"
echo "main_log=${MAIN_LOG_PATH}"
echo "wm_log=${WM_LOG_PATH}"
printf '%q ' "${CMD[@]}"
printf '\n'

CUDA_VISIBLE_DEVICES="${POLICY_GPU}" "${CMD[@]}" 2>&1 | tee "${MAIN_LOG_PATH}"
