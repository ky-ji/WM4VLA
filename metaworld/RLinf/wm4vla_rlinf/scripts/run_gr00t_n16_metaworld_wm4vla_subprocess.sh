#!/usr/bin/env bash

set -euo pipefail

first_existing() {
    for candidate in "$@"; do
        if [ -e "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    printf '%s\n' "$1"
}

require_path() {
    local name=$1
    local path=$2
    if [ ! -e "$path" ]; then
        echo "$name does not exist: $path" >&2
        exit 1
    fi
}

WM4VLA_RLINF_PATH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO_ROOT=$(dirname "$WM4VLA_RLINF_PATH")
WORKSPACE_ROOT=$(dirname "$REPO_ROOT")

POLICY_PY=${POLICY_PY:-$REPO_ROOT/.venv/bin/python}
POLICY_MODEL_PATH=${POLICY_MODEL_PATH:-$WORKSPACE_ROOT/checkpoints/gr00t_n16_metaworld_wm4vla_plus/checkpoint-30000}
GR00T_EVAL_SCRIPT=$REPO_ROOT/toolkits/eval_scripts_gr00t/metaworld_eval.py

POLICY_GPU=${POLICY_GPU:-0}
POLICY_DEVICE=${POLICY_DEVICE:-cuda:0}
WM_GPU=${WM_GPU:-0}

WM_REPO=${WM_REPO:-$WORKSPACE_ROOT/cosmos-predict2.5}
WM_PY=${WM_PY:-$WM_REPO/.venv/bin/python}
WM_APEX_OVERLAY=${WM_APEX_OVERLAY:-}
LIGHTX2V_ROOT=${LIGHTX2V_ROOT:-$WORKSPACE_ROOT/LightX2V}
LIGHTVAE_PTH=${LIGHTVAE_PTH:-$(first_existing \
    "$WORKSPACE_ROOT/checkpoints/lightvae_metaworld.safetensors")}
WM_CHECKPOINT_PATH=${WM_CHECKPOINT_PATH:-$WORKSPACE_ROOT/checkpoints/wm_metaworld_distilled/model_ema_bf16.pt}
METAWORLD_T5_EMB_PATH=${METAWORLD_T5_EMB_PATH:-$WORKSPACE_ROOT/data/lerobot/metaworld_mt50/meta/t5_embeddings.pkl}

WM_DELAY=${WM_DELAY:-2}
WM_MAX_DELAY=${WM_MAX_DELAY:-6}
WM_NUM_STEPS=${WM_NUM_STEPS:-1}
WM_IMAGE_SIZE=${WM_IMAGE_SIZE:-256}
WM_FPS=${WM_FPS:-80}
WM_DEVICE=${WM_DEVICE:-cuda:0}
WM_STARTUP_TIMEOUT=${WM_STARTUP_TIMEOUT:-600}
WM_REQUEST_TIMEOUT=${WM_REQUEST_TIMEOUT:-600}
WM_MAX_REQUEST_RETRIES=${WM_MAX_REQUEST_RETRIES:-1}

NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-10}
MAX_STEPS=${MAX_STEPS:-160}
ACTION_CHUNK=${ACTION_CHUNK:-5}
SETTLE_STEPS=${SETTLE_STEPS:-15}
SEED=${SEED:-0}
WM_SEED=${WM_SEED:-0}
NUM_SAVE_VIDEOS=${NUM_SAVE_VIDEOS:-10}

EVAL_TIME=${EVAL_TIME:-$(date +'%Y%m%d-%H%M%S')}
EVAL_RUN_NAME=${EVAL_RUN_NAME:-delay${WM_DELAY}_trials${NUM_TRIALS_PER_TASK}_maxsteps${MAX_STEPS}_chunk${ACTION_CHUNK}_seed${SEED}_wmseed${WM_SEED}_${EVAL_TIME}}
OUTPUT_ROOT=${OUTPUT_ROOT:-$REPO_ROOT/outputs/gr00t_n16_metaworld_wm4vla_eval}
OUTPUT_DIR=${OUTPUT_DIR:-$OUTPUT_ROOT/$EVAL_RUN_NAME}
WM_LOG_PATH=${WM_LOG_PATH:-$OUTPUT_DIR/wm4vla_world_model_server.log}
MAIN_LOG_PATH=${MAIN_LOG_PATH:-$OUTPUT_DIR/gr00t_wm4vla_eval.log}
WM_SERVER=$WM4VLA_RLINF_PATH/scripts/wm4vla_world_model_server.py
WM4VLA_SRC=$WM4VLA_RLINF_PATH/src

require_path POLICY_PY "$POLICY_PY"
require_path POLICY_MODEL_PATH "$POLICY_MODEL_PATH"
require_path GR00T_EVAL_SCRIPT "$GR00T_EVAL_SCRIPT"

export MUJOCO_GL=${MUJOCO_GL:-egl}
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export NO_ALBUMENTATIONS_UPDATE=${NO_ALBUMENTATIONS_UPDATE:-1}
export PYTHONPATH=$WM4VLA_SRC:$REPO_ROOT:${PYTHONPATH:-}

mkdir -p "$OUTPUT_DIR"
WM_KWARGS=""
if [ "$WM_DELAY" -gt 0 ]; then
    if [ -z "$WM_CHECKPOINT_PATH" ]; then
        echo "WM_CHECKPOINT_PATH must be set when WM_DELAY > 0." >&2
        exit 1
    fi
    require_path WM_REPO "$WM_REPO"
    require_path WM_PY "$WM_PY"
    if [ -n "$WM_APEX_OVERLAY" ]; then
        require_path WM_APEX_OVERLAY "$WM_APEX_OVERLAY"
    fi
    require_path WM_SERVER "$WM_SERVER"
    require_path WM_CHECKPOINT_PATH "$WM_CHECKPOINT_PATH"
    require_path LIGHTVAE_PTH "$LIGHTVAE_PTH"
    require_path LIGHTX2V_ROOT "$LIGHTX2V_ROOT"
    require_path METAWORLD_T5_EMB_PATH "$METAWORLD_T5_EMB_PATH"

    WM_COSMOS_OSS=$WM_REPO/packages/cosmos-oss
    require_path WM_COSMOS_OSS "$WM_COSMOS_OSS"
    WM_PYTHONPATH=$WM_COSMOS_OSS:$WM4VLA_SRC:$WM_REPO:$LIGHTX2V_ROOT:${PYTHONPATH:-}
    if [ -n "$WM_APEX_OVERLAY" ]; then
        WM_PYTHONPATH=$WM_APEX_OVERLAY:$WM_PYTHONPATH
    fi

    PYTHONPATH="$WM_PYTHONPATH" "$WM_PY" - <<'PY'
import apex
import cosmos_oss
import numpy
import torch
from cosmos_predict2._src.interactive.configs import registry_predict2p5
from cosmos_predict2._src.imaginaire.config import Config  # noqa: F401
from megatron.core import ModelParallelConfig  # noqa: F401

print(
    "WM4VLA environment check passed: "
    f"numpy={numpy.__version__} torch={torch.__version__} "
    f"apex={apex.__file__} cosmos_oss={cosmos_oss.__file__} "
    f"registry={registry_predict2p5.__file__}"
)
PY

    export WM_PY WM_SERVER WM_GPU WM4VLA_SRC WM_REPO LIGHTX2V_ROOT WM_PYTHONPATH
    export WM_STARTUP_TIMEOUT WM_REQUEST_TIMEOUT WM_MAX_REQUEST_RETRIES WM_LOG_PATH
    WM_KWARGS=$(
        "$POLICY_PY" - <<'PY'
import glob
import json
import os
import subprocess

wm_site = subprocess.check_output(
    [os.environ["WM_PY"], "-c", "import site; print(site.getsitepackages()[0])"],
    text=True,
).strip()
ld_paths = glob.glob(f"{wm_site}/nvidia/*/lib")
ld_paths.extend(glob.glob(f"{wm_site}/nvidia/*/lib64"))
if os.environ.get("LD_LIBRARY_PATH"):
    ld_paths.append(os.environ["LD_LIBRARY_PATH"])

print(
    json.dumps(
        {
            "python": os.environ["WM_PY"],
            "server_path": os.environ["WM_SERVER"],
            "env": {
                "CUDA_VISIBLE_DEVICES": os.environ["WM_GPU"],
                "PYTHONPATH": os.environ["WM_PYTHONPATH"],
                "LD_LIBRARY_PATH": os.pathsep.join(ld_paths),
            },
            "startup_timeout": float(os.environ["WM_STARTUP_TIMEOUT"]),
            "request_timeout": float(os.environ["WM_REQUEST_TIMEOUT"]),
            "max_request_retries": int(os.environ["WM_MAX_REQUEST_RETRIES"]),
            "log_path": os.environ["WM_LOG_PATH"],
        }
    )
)
PY
    )
fi

CMD=(
    "$POLICY_PY"
    "$GR00T_EVAL_SCRIPT"
    --model-path "$POLICY_MODEL_PATH"
    --output-dir "$OUTPUT_DIR"
    --device "$POLICY_DEVICE"
    --num-trials-per-task "$NUM_TRIALS_PER_TASK"
    --max-steps "$MAX_STEPS"
    --action-chunk "$ACTION_CHUNK"
    --settle-steps "$SETTLE_STEPS"
    --seed "$SEED"
    --num-save-videos "$NUM_SAVE_VIDEOS"
    --wm4vla-delay-steps "$WM_DELAY"
    --wm4vla-seed "$WM_SEED"
)

if [ "$WM_DELAY" -gt 0 ]; then
    CMD+=(
        --wm4vla-world-model-class wm4vla_rlinf.adapters.subprocess_world_model.SubprocessMetaWorldWorldModel
        --wm4vla-world-model-init-kwargs-json "$WM_KWARGS"
        --wm4vla-checkpoint-path "$WM_CHECKPOINT_PATH"
        --wm4vla-distill-wm-root "$WM_REPO"
        --wm4vla-lightvae-pth "$LIGHTVAE_PTH"
        --wm4vla-lightx2v-root "$LIGHTX2V_ROOT"
        --wm4vla-t5-emb-path "$METAWORLD_T5_EMB_PATH"
        --wm4vla-image-size "$WM_IMAGE_SIZE"
        --wm4vla-fps "$WM_FPS"
        --wm4vla-max-delay "$WM_MAX_DELAY"
        --wm4vla-num-steps "$WM_NUM_STEPS"
        --wm4vla-device "$WM_DEVICE"
    )
fi
CMD+=("$@")

echo "policy_gpu=$POLICY_GPU wm_gpu=$WM_GPU wm_delay=$WM_DELAY"
echo "policy_model=$POLICY_MODEL_PATH"
echo "output=$OUTPUT_DIR"
echo "main_log=$MAIN_LOG_PATH"
echo "wm_log=$WM_LOG_PATH"
printf 'Launching:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [ "${DRY_RUN:-0}" = "1" ]; then
    exit 0
fi

CUDA_VISIBLE_DEVICES=$POLICY_GPU "${CMD[@]}" 2>&1 | tee "$MAIN_LOG_PATH"
