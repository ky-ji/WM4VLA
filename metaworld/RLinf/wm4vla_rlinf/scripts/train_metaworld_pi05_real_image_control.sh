#!/usr/bin/env bash
# Continue MetaWorld SFT on real observations with the WM4VLA+ training recipe.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_PATH"

VENV_PATH="${VENV_PATH:-./.venv}"
TRAIN_DATA_PATHS="${TRAIN_DATA_PATHS:-./data}"
SAVE_ROOT="${SAVE_ROOT:-./outputs/rlinf_rebuttal}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-metaworld_pi05_real_image_control_30k_seed0}"
INITIAL_CHECKPOINT="${INITIAL_CHECKPOINT:-./checkpoints/pi05_metaworld_sft/full_weights.pt}"
NORM_STATS_DIR="${NORM_STATS_DIR:-./checkpoints/pi05_base_pytorch}"
MODEL_PATH="${MODEL_PATH:-$SAVE_ROOT/$EXPERIMENT_NAME/initial_model}"
TOTAL_STEPS="${TOTAL_STEPS:-30000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
GPU_RANKS="${GPU_RANKS:-6-7}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"

for value in "$TOTAL_STEPS" "$SAVE_INTERVAL" "$GLOBAL_BATCH_SIZE" "$MICRO_BATCH_SIZE"; do
  if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Training steps, save interval, and batch sizes must be positive integers.\n' >&2
    exit 1
  fi
done
if [[ ! -x "$VENV_PATH/bin/python" ]]; then
  printf 'Training Python not found: %s/bin/python\n' "$VENV_PATH" >&2
  exit 1
fi
if [[ ! -f "$TRAIN_DATA_PATHS/lerobot/metaworld_mt50/meta/info.json" ]]; then
  printf 'Official MetaWorld dataset not found under cache root: %s\n' "$TRAIN_DATA_PATHS" >&2
  exit 1
fi
if [[ ! -f "$INITIAL_CHECKPOINT" ]]; then
  printf 'Own 30k SFT checkpoint missing: %s\n' "$INITIAL_CHECKPOINT" >&2
  exit 1
fi
if [[ ! -f "$NORM_STATS_DIR/lerobot/metaworld_mt50/norm_stats.json" ]]; then
  printf 'Original MetaWorld normalization statistics missing: %s\n' "$NORM_STATS_DIR" >&2
  exit 1
fi

export PATH="$VENV_PATH/bin:$PATH"
export HF_LEROBOT_HOME="$TRAIN_DATA_PATHS"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HOME}/.cache/huggingface/datasets}"
export PYTHONPATH="$REPO_PATH:${PYTHONPATH:-}"
export OTEL_SDK_DISABLED="${OTEL_SDK_DISABLED:-true}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

CMD=(
  bash -o pipefail examples/sft/run_vla_sft.sh metaworld_sft_wm4vla_pi05
  "data.train_data_paths=$TRAIN_DATA_PATHS"
  "actor.model.model_path=$MODEL_PATH"
  "actor.model.wm4vla_train.enabled=false"
  "actor.global_batch_size=$GLOBAL_BATCH_SIZE"
  "actor.micro_batch_size=$MICRO_BATCH_SIZE"
  "runner.max_epochs=$TOTAL_STEPS"
  "runner.max_steps=$TOTAL_STEPS"
  "actor.optim.total_training_steps=$TOTAL_STEPS"
  "runner.logger.log_path=$SAVE_ROOT"
  "runner.logger.experiment_name=$EXPERIMENT_NAME"
  "runner.logger.logger_backends=[tensorboard]"
  "runner.save_interval=$SAVE_INTERVAL"
  "cluster.component_placement={actor\\,env\\,rollout:$GPU_RANKS}"
)
if [[ -n "${RESUME_DIR:-}" ]]; then
  if [[ ! -d "$RESUME_DIR/actor" ]]; then
    printf 'Resume actor checkpoint missing: %s/actor\n' "$RESUME_DIR" >&2
    exit 1
  fi
  CMD+=("+runner.resume_dir=$RESUME_DIR")
fi
CMD+=("$@")

printf '[real_image_control] real images; no forecast replacement or target-time shift\n'
printf '[real_image_control] steps=%s global_batch=%s micro_batch=%s gpu_ranks=%s\n' "$TOTAL_STEPS" "$GLOBAL_BATCH_SIZE" "$MICRO_BATCH_SIZE" "$GPU_RANKS"
printf '[real_image_control] command:\n'
printf '  %q' "${CMD[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

# Expose the saved weights and original normalization assets together without
# changing or copying the source checkpoint. The model loader accepts this layout.
python - "$INITIAL_CHECKPOINT" "$NORM_STATS_DIR" "$MODEL_PATH" <<'PY'
import sys
from pathlib import Path

weights, norm_root, bundle = map(Path, sys.argv[1:])
sources = {
    Path("model_state_dict/full_weights.pt"): weights,
    Path("lerobot/metaworld_mt50/norm_stats.json"): (
        norm_root / "lerobot/metaworld_mt50/norm_stats.json"
    ),
}
for relative, source in sources.items():
    target = bundle / relative
    source = source.resolve(strict=True)
    if target.exists() or target.is_symlink():
        if target.resolve(strict=True) != source:
            raise FileExistsError(f"Refusing to replace a different asset: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source)
print(f"[real_image_control] initial weights: {weights}", flush=True)
print(f"[real_image_control] model assets: {bundle}", flush=True)
PY

mkdir -p "$SAVE_ROOT"
exec "${CMD[@]}"
