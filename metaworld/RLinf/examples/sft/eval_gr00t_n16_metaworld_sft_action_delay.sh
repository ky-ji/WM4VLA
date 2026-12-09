#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

VENV_PATH=${VENV_PATH:-./.venv}
DEFAULT_MODEL_PATH=./outputs/gr00t_n16_metaworld_30k/checkpoint-30000
MODEL_PATH=${MODEL_PATH:-$DEFAULT_MODEL_PATH}
PYTHON_BIN=${PYTHON_BIN:-python}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4}
DEVICE=${DEVICE:-cuda:0}
ACTION_DELAY=${ACTION_DELAY:-3}
NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-10}
MAX_STEPS=${MAX_STEPS:-160}
ACTION_CHUNK=${ACTION_CHUNK:-5}
SETTLE_STEPS=${SETTLE_STEPS:-15}
SEED=${SEED:-0}
NUM_SAVE_VIDEOS=${NUM_SAVE_VIDEOS:-10}
EVAL_TIME=${EVAL_TIME:-$(date +'%Y%m%d-%H%M%S')}
OUTPUT_ROOT=${OUTPUT_ROOT:-./outputs/gr00t_n16_metaworld_sft_action_delay_eval}
OUTPUT_DIR=${OUTPUT_DIR:-$OUTPUT_ROOT/delay${ACTION_DELAY}_${EVAL_TIME}}

if ! [[ "$ACTION_DELAY" =~ ^[1-9][0-9]*$ ]]; then
    echo "ACTION_DELAY must be a positive integer, got: $ACTION_DELAY" >&2
    exit 2
fi
if [ ! -f "$VENV_PATH/bin/activate" ]; then
    echo "GR00T N1.6 environment not found: $VENV_PATH" >&2
    exit 1
fi
if [ ! -d "$MODEL_PATH" ]; then
    echo "GR00T checkpoint not found: $MODEL_PATH" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "$VENV_PATH/bin/activate"

if ! "$PYTHON_BIN" -c \
    'from importlib.util import find_spec; assert find_spec("gr00t") and find_spec("metaworld")' \
    >/dev/null 2>&1; then
    echo "The selected environment does not contain GR00T N1.6 and MetaWorld: $VENV_PATH" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES
export MUJOCO_GL=${MUJOCO_GL:-egl}
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
export NO_ALBUMENTATIONS_UPDATE=${NO_ALBUMENTATIONS_UPDATE:-1}

mkdir -p "$OUTPUT_DIR"

CMD=(
    "$PYTHON_BIN"
    "$REPO_ROOT/toolkits/eval_scripts_gr00t/metaworld_eval.py"
    --model-path "$MODEL_PATH"
    --output-dir "$OUTPUT_DIR"
    --device "$DEVICE"
    --num-trials-per-task "$NUM_TRIALS_PER_TASK"
    --max-steps "$MAX_STEPS"
    --action-chunk "$ACTION_CHUNK"
    --settle-steps "$SETTLE_STEPS"
    --seed "$SEED"
    --num-save-videos "$NUM_SAVE_VIDEOS"
    --wm4vla-delay-steps 0
    --policy-state-action-delay-steps "$ACTION_DELAY"
    "$@"
)

cat <<EOF
GR00T N1.6 standard-SFT action-state ablation
  model:             $MODEL_PATH
  policy image:      current real image I[t]
  policy state slot: executed action a[t-$ACTION_DELAY]
  normalization:     unchanged standard-SFT state statistics
  output:            $OUTPUT_DIR
  visible GPU:       $CUDA_VISIBLE_DEVICES
  policy device:     $DEVICE
  trials per task:   $NUM_TRIALS_PER_TASK
  max episode steps: $MAX_STEPS
  executed chunk:    $ACTION_CHUNK
  seed:              $SEED
  saved videos:      $NUM_SAVE_VIDEOS
EOF

printf 'Launching:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [ "${DRY_RUN:-0}" = "1" ]; then
    exit 0
fi

exec "${CMD[@]}"
