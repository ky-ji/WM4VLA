#!/usr/bin/env bash

# Train ordinary GR00T SFT first, then continue from the stage checkpoint with
# training-time RTC prefix conditioning.  The official GR00T trainer keeps the
# global step in checkpoint-{N}; both phases intentionally share OUTPUT_DIR.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RTC_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
REPO_ROOT=$(cd "$RTC_ROOT/.." && pwd)

VENV_PATH=${VENV_PATH:-./.venv}
DATASET_PATH=${DATASET_PATH:-./data/metaworld_mt50}
BASE_MODEL_PATH=${BASE_MODEL_PATH:-./checkpoints/GR00T-N1.6-3B}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/gr00t_n16_metaworld_training_time_rtc_30k}
NUM_GPUS=${NUM_GPUS:-4}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
SFT_STEPS=${SFT_STEPS:-22500}
RTC_STEPS=${RTC_STEPS:-7500}
SAVE_STEPS=${SAVE_STEPS:-500}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((NUM_GPUS * 8))}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
LEARNING_RATE=${LEARNING_RATE:-1e-4}
USE_WANDB=${USE_WANDB:-0}
RTC_MAX_DELAY=${RTC_MAX_DELAY:-5}
RTC_DELAY_DISTRIBUTION=${RTC_DELAY_DISTRIBUTION:-exponential}
START_PHASE=${START_PHASE:-sft}
SFT_RESUME_DIR=${SFT_RESUME_DIR:-}
RTC_RESUME_DIR=${RTC_RESUME_DIR:-}
PYTHON_BIN=${PYTHON_BIN:-python}
FINETUNE_LAUNCHER=${FINETUNE_LAUNCHER:-$REPO_ROOT/toolkits/lerobot/launch_gr00t_n16_training_time_rtc.py}

is_positive_integer() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
is_checkpoint() {
    [[ -f "$1/config.json" && ( -f "$1/model.safetensors" || -f "$1/pytorch_model.bin" || -f "$1/model.safetensors.index.json" ) ]]
}
require_path() {
    if [ "${DRY_RUN:-0}" = "1" ]; then return 0; fi
    if [ ! -e "$1" ]; then echo "$2: $1" >&2; exit 1; fi
}

for value_name in SFT_STEPS RTC_STEPS SAVE_STEPS NUM_GPUS GLOBAL_BATCH_SIZE RTC_MAX_DELAY; do
    if ! is_positive_integer "${!value_name}"; then
        echo "$value_name must be a positive integer, got ${!value_name}." >&2
        exit 2
    fi
done
if [ "$RTC_MAX_DELAY" -gt 16 ]; then
    echo "RTC_MAX_DELAY must not exceed GR00T's 16-step MetaWorld horizon." >&2
    exit 2
fi
if [[ "$RTC_DELAY_DISTRIBUTION" != "uniform" && "$RTC_DELAY_DISTRIBUTION" != "exponential" ]]; then
    echo "RTC_DELAY_DISTRIBUTION must be uniform or exponential, got $RTC_DELAY_DISTRIBUTION." >&2
    exit 2
fi
if [[ "$START_PHASE" != "sft" && "$START_PHASE" != "rtc" ]]; then
    echo "START_PHASE must be sft or rtc, got $START_PHASE." >&2
    exit 2
fi

TOTAL_STEPS=$((SFT_STEPS + RTC_STEPS))
if [ $((SFT_STEPS % SAVE_STEPS)) -ne 0 ] || [ $((TOTAL_STEPS % SAVE_STEPS)) -ne 0 ]; then
    echo "SAVE_STEPS=$SAVE_STEPS must divide both SFT_STEPS=$SFT_STEPS and TOTAL_STEPS=$TOTAL_STEPS." >&2
    echo "The official trainer needs checkpoints at both phase boundaries." >&2
    exit 2
fi
SFT_CHECKPOINT="$OUTPUT_DIR/checkpoint-$SFT_STEPS"
FINAL_CHECKPOINT="$OUTPUT_DIR/checkpoint-$TOTAL_STEPS"
require_path "$VENV_PATH/bin/activate" "GR00T environment not found"
require_path "$DATASET_PATH/meta/info.json" "Prepared dataset is missing meta/info.json"
require_path "$DATASET_PATH/meta/modality.json" "Prepared dataset is missing meta/modality.json"
require_path "$DATASET_PATH/meta/stats.json" "Prepared dataset is missing meta/stats.json"
if [ "$START_PHASE" = "sft" ] && [ -z "$SFT_RESUME_DIR" ]; then
    require_path "$BASE_MODEL_PATH" "GR00T base checkpoint not found"
fi

# shellcheck disable=SC1090
if [ -f "$VENV_PATH/bin/activate" ]; then source "$VENV_PATH/bin/activate"; fi
mkdir -p "$OUTPUT_DIR"
export CUDA_VISIBLE_DEVICES
export NUM_GPUS GLOBAL_BATCH_SIZE DATALOADER_NUM_WORKERS LEARNING_RATE USE_WANDB
export GRADIENT_ACCUMULATION_STEPS SAVE_STEPS PYTHON_BIN
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export PYTHONPATH="$RTC_ROOT/src:$REPO_ROOT:${PYTHONPATH:-}"

run_phase() {
    local name="$1" enabled="$2" model_path="$3" max_steps="$4" log_file="$5" resume_dir="$6"
    shift 6
    local cmd=(
        env
        "BASE_MODEL_PATH=$model_path"
        "GR00T_TRAINING_TIME_RTC_ENABLED=$enabled"
        "GR00T_TRAINING_TIME_RTC_MAX_DELAY=$RTC_MAX_DELAY"
        "GR00T_TRAINING_TIME_RTC_DELAY_DISTRIBUTION=$RTC_DELAY_DISTRIBUTION"
        "GR00T_TRAINING_TOTAL_STEPS=$TOTAL_STEPS"
        "GR00T_RESUME_DIR=$resume_dir"
        "FINETUNE_LAUNCHER=$FINETUNE_LAUNCHER"
        "MAX_STEPS=$max_steps"
        bash "$REPO_ROOT/examples/sft/run_gr00t_n16_metaworld_sft.sh"
        "$DATASET_PATH" "$OUTPUT_DIR"
        "$@"
    )
    {
        printf 'Starting %s phase:\n' "$name"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        if [ "${DRY_RUN:-0}" != "1" ]; then "${cmd[@]}"; fi
    } 2>&1 | tee "$OUTPUT_DIR/$log_file"
}

if [ "$START_PHASE" = "sft" ]; then
    SFT_MODEL_PATH="$BASE_MODEL_PATH"
    if [ -n "$SFT_RESUME_DIR" ]; then
        if ! is_checkpoint "$SFT_RESUME_DIR"; then
            echo "SFT_RESUME_DIR is not a GR00T checkpoint: $SFT_RESUME_DIR" >&2
            exit 1
        fi
        SFT_MODEL_PATH="$SFT_RESUME_DIR"
    fi
    run_phase "ordinary SFT (steps 0-$SFT_STEPS)" 0 "$SFT_MODEL_PATH" "$SFT_STEPS" \
        "gr00t_metaworld_sft_phase.log" "$SFT_RESUME_DIR"
    if [ "${DRY_RUN:-0}" != "1" ] && ! is_checkpoint "$SFT_CHECKPOINT"; then
        echo "SFT phase did not produce checkpoint: $SFT_CHECKPOINT" >&2
        exit 1
    fi
fi

if [ -z "$RTC_RESUME_DIR" ]; then RTC_RESUME_DIR="$SFT_CHECKPOINT"; fi
if [ "${DRY_RUN:-0}" != "1" ] && ! is_checkpoint "$RTC_RESUME_DIR"; then
    echo "RTC_RESUME_DIR is not a GR00T checkpoint: $RTC_RESUME_DIR" >&2
    exit 1
fi

run_phase "training-time RTC (steps $SFT_STEPS-$TOTAL_STEPS)" 1 "$RTC_RESUME_DIR" "$TOTAL_STEPS" \
    "gr00t_metaworld_training_time_rtc_phase.log" "$RTC_RESUME_DIR"
if [ "${DRY_RUN:-0}" != "1" ] && ! is_checkpoint "$FINAL_CHECKPOINT"; then
    echo "RTC phase did not produce checkpoint: $FINAL_CHECKPOINT" >&2
    exit 1
fi
printf 'Training complete. Final checkpoint: %s\n' "$FINAL_CHECKPOINT"
