#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RTC_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
REPO_ROOT=$(cd "$RTC_ROOT/.." && pwd)

VENV_PATH=${VENV_PATH:-./.venv}
MODEL_PATH=${MODEL_PATH:-./outputs/gr00t_n16_metaworld_30k/checkpoint-30000}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}
DEVICE=${DEVICE:-cuda:0}
PYTHON_BIN=${PYTHON_BIN:-python}

RTC_DELAY=${RTC_DELAY:-2}
EXECUTE_HORIZON=${EXECUTE_HORIZON:-5}
POLICY_NUM_STEPS=${POLICY_NUM_STEPS:-4}
PREFIX_ATTENTION_SCHEDULE=${PREFIX_ATTENTION_SCHEDULE:-exp}
MAX_GUIDANCE_WEIGHT=${MAX_GUIDANCE_WEIGHT:-5.0}

NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-10}
MAX_STEPS=${MAX_STEPS:-160}
SETTLE_STEPS=${SETTLE_STEPS:-15}
SEED=${SEED:-1}
NUM_SAVE_VIDEOS=${NUM_SAVE_VIDEOS:-10}
VIDEO_TEMP_SUBSAMPLE=${VIDEO_TEMP_SUBSAMPLE:-10}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/gr00t_n16_metaworld_rtc_eval/delay${RTC_DELAY}_h${EXECUTE_HORIZON}_seed${SEED}}

if [ ! -f "$VENV_PATH/bin/activate" ]; then
    echo "GR00T N1.6 environment not found: $VENV_PATH" >&2
    exit 1
fi
if [ ! -d "$MODEL_PATH" ]; then
    echo "GR00T checkpoint not found: $MODEL_PATH" >&2
    exit 1
fi
if [ "$RTC_DELAY" -gt "$EXECUTE_HORIZON" ]; then
    echo "RTC_DELAY=$RTC_DELAY must be <= EXECUTE_HORIZON=$EXECUTE_HORIZON." >&2
    exit 2
fi

# shellcheck disable=SC1090
source "$VENV_PATH/bin/activate"

if ! "$PYTHON_BIN" -c \
    'from importlib.util import find_spec; assert find_spec("gr00t") and find_spec("metaworld") and find_spec("torch")' \
    >/dev/null 2>&1; then
    echo "The selected environment does not contain GR00T N1.6, MetaWorld, and Torch: $VENV_PATH" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES
export MUJOCO_GL=${MUJOCO_GL:-egl}
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export NO_ALBUMENTATIONS_UPDATE=${NO_ALBUMENTATIONS_UPDATE:-1}
export PYTHONPATH=$RTC_ROOT/src:$REPO_ROOT:${PYTHONPATH:-}

mkdir -p "$OUTPUT_DIR"

CMD=(
    "$PYTHON_BIN"
    "$SCRIPT_DIR/eval_gr00t_n16_metaworld_rtc.py"
    --model-path "$MODEL_PATH"
    --output-dir "$OUTPUT_DIR"
    --device "$DEVICE"
    --num-trials-per-task "$NUM_TRIALS_PER_TASK"
    --max-steps "$MAX_STEPS"
    --settle-steps "$SETTLE_STEPS"
    --seed "$SEED"
    --num-save-videos "$NUM_SAVE_VIDEOS"
    --video-temp-subsample "$VIDEO_TEMP_SUBSAMPLE"
    --inference-delay "$RTC_DELAY"
    --execute-horizon "$EXECUTE_HORIZON"
    --num-steps "$POLICY_NUM_STEPS"
    --prefix-attention-schedule "$PREFIX_ATTENTION_SCHEDULE"
    --max-guidance-weight "$MAX_GUIDANCE_WEIGHT"
    "$@"
)

cat <<EOF
GR00T N1.6 MetaWorld RTC evaluation
  model:              $MODEL_PATH
  output:             $OUTPUT_DIR
  visible GPU:        $CUDA_VISIBLE_DEVICES
  policy device:      $DEVICE
  RTC delay:          $RTC_DELAY
  execute horizon:    $EXECUTE_HORIZON
  policy flow steps:  $POLICY_NUM_STEPS
  prefix schedule:    $PREFIX_ATTENTION_SCHEDULE
  max guidance:       $MAX_GUIDANCE_WEIGHT
  trials per task:    $NUM_TRIALS_PER_TASK
  max episode steps:  $MAX_STEPS
  seed:               $SEED
EOF

printf 'Launching:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [ "${DRY_RUN:-0}" = "1" ]; then
    exit 0
fi

exec "${CMD[@]}"
