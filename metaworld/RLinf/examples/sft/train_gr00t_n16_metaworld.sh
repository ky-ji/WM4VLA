#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

VENV_PATH=${VENV_PATH:-./.venv}
DATASET_PATH=${DATASET_PATH:-./data/metaworld_mt50}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/gr00t_n16_metaworld_30k}
HF_HOME=${HF_HOME:-${HOME}/.cache/huggingface}
BASE_MODEL_PATH=${BASE_MODEL_PATH:-./checkpoints/GR00T-N1.6-3B}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NUM_GPUS=${NUM_GPUS:-4}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((NUM_GPUS * PER_DEVICE_BATCH_SIZE))}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
MAX_STEPS=${MAX_STEPS:-30000}
SAVE_STEPS=${SAVE_STEPS:-1000}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
USE_WANDB=${USE_WANDB:-0}
PYTHON_BIN=${PYTHON_BIN:-python}

if [ ! -f "$VENV_PATH/bin/activate" ]; then
    cat >&2 <<EOF
GR00T N1.6 environment not found: $VENV_PATH
Install it first with:
  cd $REPO_ROOT
  bash requirements/install.sh embodied \\
    --model gr00t-n1.6 --env metaworld --venv $VENV_PATH
EOF
    exit 1
fi

for required_file in \
    "$DATASET_PATH/meta/info.json" \
    "$DATASET_PATH/meta/modality.json" \
    "$DATASET_PATH/meta/stats.json"; do
    if [ ! -f "$required_file" ]; then
        echo "Prepared dataset file is missing: $required_file" >&2
        exit 1
    fi
done

IFS=',' read -r -a visible_gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
if [ "${#visible_gpu_ids[@]}" -ne "$NUM_GPUS" ]; then
    echo "CUDA_VISIBLE_DEVICES exposes ${#visible_gpu_ids[@]} GPUs, but NUM_GPUS=$NUM_GPUS." >&2
    exit 1
fi
if [ $((GLOBAL_BATCH_SIZE % NUM_GPUS)) -ne 0 ]; then
    echo "GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS." >&2
    exit 1
fi

# shellcheck disable=SC1090
source "$VENV_PATH/bin/activate"

if ! "$PYTHON_BIN" -c "import gr00t.model.gr00t_n1d6" >/dev/null 2>&1; then
    cat >&2 <<EOF
GR00T N1.6 is not installed completely in: $VENV_PATH
Install or resume it with:
  cd $REPO_ROOT
  bash requirements/install.sh embodied \
    --model gr00t-n1.6 --env metaworld --venv $VENV_PATH
EOF
    exit 1
fi

export CUDA_VISIBLE_DEVICES
export NUM_GPUS
export GLOBAL_BATCH_SIZE
export MAX_STEPS
export SAVE_STEPS
export DATALOADER_NUM_WORKERS
export USE_WANDB
export HF_HOME
export BASE_MODEL_PATH
export PYTHON_BIN

mkdir -p "$HF_HOME" "$OUTPUT_DIR"

cat <<EOF
GR00T N1.6 MetaWorld SFT
  dataset:               $DATASET_PATH
  base model:            $BASE_MODEL_PATH
  output:                $OUTPUT_DIR
  visible GPUs:          $CUDA_VISIBLE_DEVICES
  number of GPUs:        $NUM_GPUS
  per-device batch:      $((GLOBAL_BATCH_SIZE / NUM_GPUS))
  gradient accumulation: $GRADIENT_ACCUMULATION_STEPS
  effective batch:       $((GLOBAL_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
  max steps:             $MAX_STEPS
  save steps:            $SAVE_STEPS
  wandb:                 $USE_WANDB
EOF

exec bash "$SCRIPT_DIR/run_gr00t_n16_metaworld_sft.sh" \
    "$DATASET_PATH" \
    "$OUTPUT_DIR" \
    --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
    "$@"
