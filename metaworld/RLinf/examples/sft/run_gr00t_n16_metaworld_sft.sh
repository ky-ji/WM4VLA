#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash examples/sft/run_gr00t_n16_metaworld_sft.sh \
  <prepared_dataset_path> <output_dir> [extra launch_finetune.py arguments...]

The active Python environment must contain NVIDIA Isaac-GR00T n1.6.1.
Install it with:
  bash requirements/install.sh embodied \
    --model gr00t-n1.6 --env metaworld --venv .venv-gr00t-n16
EOF
}

if [ "$#" -lt 2 ]; then
    usage >&2
    exit 2
fi

DATASET_PATH=$(realpath "$1")
OUTPUT_DIR=$(realpath -m "$2")
shift 2

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
MODALITY_CONFIG_PATH="$SCRIPT_DIR/gr00t_n16/metaworld_config.py"
FINETUNE_LAUNCHER=${FINETUNE_LAUNCHER:-$REPO_ROOT/toolkits/lerobot/launch_gr00t_n16_finetune.py}
PYTHON_BIN=${PYTHON_BIN:-python}
BASE_MODEL_PATH=${BASE_MODEL_PATH:-nvidia/GR00T-N1.6-3B}
NUM_GPUS=${NUM_GPUS:-1}
MASTER_PORT=${MASTER_PORT:-29500}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-32}
MAX_STEPS=${MAX_STEPS:-10000}
SAVE_STEPS=${SAVE_STEPS:-1000}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-8}
LEARNING_RATE=${LEARNING_RATE:-1e-4}
EPISODE_SAMPLING_RATE=${EPISODE_SAMPLING_RATE:-0.1}
SHARD_SIZE=${SHARD_SIZE:-1024}
NUM_SHARDS_PER_EPOCH=${NUM_SHARDS_PER_EPOCH:-100000}
USE_WANDB=${USE_WANDB:-1}

for required_file in \
    "$DATASET_PATH/meta/info.json" \
    "$DATASET_PATH/meta/modality.json" \
    "$DATASET_PATH/meta/stats.json"; do
    if [ ! -f "$required_file" ]; then
        echo "Prepared dataset file is missing: $required_file" >&2
        exit 1
    fi
done

if ! "$PYTHON_BIN" -c "import gr00t.model.gr00t_n1d6" >/dev/null 2>&1; then
    echo "The selected Python does not contain GR00T N1.6: $PYTHON_BIN" >&2
    exit 1
fi

WANDB_ARGS=()
if [ "$USE_WANDB" = "1" ]; then
    WANDB_ARGS+=(--use-wandb)
fi

FINETUNE_ARGS=(
    --base-model-path "$BASE_MODEL_PATH"
    --dataset-path "$DATASET_PATH"
    --embodiment-tag NEW_EMBODIMENT
    --modality-config-path "$MODALITY_CONFIG_PATH"
    --num-gpus "$NUM_GPUS"
    --output-dir "$OUTPUT_DIR"
    --save-total-limit 5
    --save-steps "$SAVE_STEPS"
    --max-steps "$MAX_STEPS"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --learning-rate "$LEARNING_RATE"
    --dataloader-num-workers "$DATALOADER_NUM_WORKERS"
    --episode-sampling-rate "$EPISODE_SAMPLING_RATE"
    --shard-size "$SHARD_SIZE"
    --num-shards-per-epoch "$NUM_SHARDS_PER_EPOCH"
    --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08
    "${WANDB_ARGS[@]}"
    "$@"
)

if [ "$NUM_GPUS" -gt 1 ]; then
    CMD=(
        "$PYTHON_BIN" -m torch.distributed.run
        --nproc-per-node "$NUM_GPUS"
        --master-port "$MASTER_PORT"
        "$FINETUNE_LAUNCHER"
        "${FINETUNE_ARGS[@]}"
    )
else
    CMD=(
        "$PYTHON_BIN"
        "$FINETUNE_LAUNCHER"
        "${FINETUNE_ARGS[@]}"
    )
fi

mkdir -p "$OUTPUT_DIR"
printf 'Launching:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [ "${DRY_RUN:-0}" = "1" ]; then
    exit 0
fi

exec "${CMD[@]}"
