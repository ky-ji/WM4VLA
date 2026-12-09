#!/usr/bin/env bash
# DMD2 distillation for the DreamDojo Meta-World MT50 (6-slot action + CR1) teacher.
#
# Example:
#   WM4VLA_DREAMDOJO_TEACHER_CKPT=/path/to/teacher/model_ema_bf16.pt \
#   LIGHTVAE_PTH=/path/to/lightvae_metaworld.safetensors \
#   DREAMDOJO_CR1_EMB_PATH=/path/to/cr1_empty_string_text_embeddings.pt \
#   IMAGINAIRE_OUTPUT_ROOT=./outputs/dreamdojo_metaworld_distill \
#   bash wm4vla/scripts/train_distill_dreamdojo_metaworld.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COSMOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
METAWORLD_ROOT="$(cd "${COSMOS_ROOT}/.." && pwd)"

die() {
  echo "[distill][dreamdojo] error: $*" >&2
  exit 1
}

require_positive_int() {
  [[ "$2" =~ ^[1-9][0-9]*$ ]] || die "$1 must be a positive integer, got '$2'"
}

require_bool() {
  [[ "$2" == "true" || "$2" == "false" ]] || die "$1 must be true or false, got '$2'"
}

: "${RUN_MODE:=formal}"
: "${CONFIG:=cosmos_predict2/_src/interactive/configs/registry_predict2p5.py}"
: "${EXPERIMENT:=dmd2_trigflow_distill_dreamdojo_metaworld_mt50_256}"
: "${MASTER_PORT:=12348}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3}"
: "${NPROC_PER_NODE:=4}"
: "${WORLD_SIZE:=${NPROC_PER_NODE}}"
: "${PER_RANK_BATCH_SIZE:=16}"
: "${VAL_PER_RANK_BATCH_SIZE:=1}"
: "${GRAD_ACCUM_ITER:=1}"
: "${NUM_WORKERS:=0}"
: "${SEED:=0}"
: "${SPLIT_SEED:=0}"
: "${WANDB_MODE:=offline}"
: "${USE_BATCHED_VAE:=true}"
: "${VALIDATE_TEACHER_SHAPE:=true}"
: "${PYTHON:=}"

if [[ -z "${PYTHON}" ]]; then
  if [[ -x "${COSMOS_ROOT}/.venv/bin/python" ]]; then
    PYTHON="${COSMOS_ROOT}/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

case "${RUN_MODE}" in
  canary)
    : "${MAX_ITER:=20}"
    : "${STUDENT_LR_HORIZON:=4}"
    : "${FAKE_SCORE_LR_HORIZON:=16}"
    : "${SCHEDULER_WARMUP_STEPS:=1}"
    : "${CHECKPOINT_INTERVAL:=1000}"
    : "${EXPORT_EMA_AT_TRAIN_END:=false}"
    : "${LOGGING_ITER:=1}"
    ;;
  formal)
    : "${MAX_ITER:=1000}"
    : "${STUDENT_LR_HORIZON:=200}"
    : "${FAKE_SCORE_LR_HORIZON:=800}"
    : "${SCHEDULER_WARMUP_STEPS:=100}"
    : "${CHECKPOINT_INTERVAL:=1000}"
    : "${EXPORT_EMA_AT_TRAIN_END:=true}"
    : "${LOGGING_ITER:=5}"
    ;;
  *)
    die "RUN_MODE must be canary or formal, got '${RUN_MODE}'"
    ;;
esac

: "${METAWORLD_DATA_ROOT:=${METAWORLD_ROOT}/data/lerobot/metaworld_mt50}"
: "${DREAMDOJO_CR1_EMB_PATH:=${METAWORLD_ROOT}/checkpoints/dreamdojo_2b_pretrain/cr1_empty_string_text_embeddings.pt}"
: "${LIGHTVAE_PTH:=${METAWORLD_ROOT}/checkpoints/lightvae_metaworld.safetensors}"
: "${LIGHTX2V_ROOT:=${METAWORLD_ROOT}/LightX2V}"
: "${WM4VLA_DREAMDOJO_TEACHER_CKPT:=}"
: "${IMAGINAIRE_OUTPUT_ROOT:=${COSMOS_ROOT}/outputs/dreamdojo_metaworld_distill}"

for pair in \
  "NPROC_PER_NODE:${NPROC_PER_NODE}" \
  "WORLD_SIZE:${WORLD_SIZE}" \
  "PER_RANK_BATCH_SIZE:${PER_RANK_BATCH_SIZE}" \
  "VAL_PER_RANK_BATCH_SIZE:${VAL_PER_RANK_BATCH_SIZE}" \
  "GRAD_ACCUM_ITER:${GRAD_ACCUM_ITER}" \
  "MAX_ITER:${MAX_ITER}" \
  "STUDENT_LR_HORIZON:${STUDENT_LR_HORIZON}" \
  "FAKE_SCORE_LR_HORIZON:${FAKE_SCORE_LR_HORIZON}" \
  "SCHEDULER_WARMUP_STEPS:${SCHEDULER_WARMUP_STEPS}" \
  "CHECKPOINT_INTERVAL:${CHECKPOINT_INTERVAL}" \
  "LOGGING_ITER:${LOGGING_ITER}"; do
  require_positive_int "${pair%%:*}" "${pair#*:}"
done
require_bool "USE_BATCHED_VAE" "${USE_BATCHED_VAE}"
require_bool "VALIDATE_TEACHER_SHAPE" "${VALIDATE_TEACHER_SHAPE}"
require_bool "EXPORT_EMA_AT_TRAIN_END" "${EXPORT_EMA_AT_TRAIN_END}"

[[ -n "${WM4VLA_DREAMDOJO_TEACHER_CKPT}" ]] || die \
  "Set WM4VLA_DREAMDOJO_TEACHER_CKPT to the DreamDojo Meta-World teacher checkpoint."
(( STUDENT_LR_HORIZON + FAKE_SCORE_LR_HORIZON == MAX_ITER )) || die \
  "student and fake-score LR horizons must sum to MAX_ITER"
(( STUDENT_LR_HORIZON > SCHEDULER_WARMUP_STEPS )) || die \
  "student LR horizon must exceed scheduler warm-up"
(( FAKE_SCORE_LR_HORIZON > SCHEDULER_WARMUP_STEPS )) || die \
  "fake-score LR horizon must exceed scheduler warm-up"

if [[ "${WM4VLA_DREAMDOJO_TEACHER_CKPT}" != /* && -e "${WM4VLA_DREAMDOJO_TEACHER_CKPT}" ]]; then
  WM4VLA_DREAMDOJO_TEACHER_CKPT="$(cd "$(dirname "${WM4VLA_DREAMDOJO_TEACHER_CKPT}")" && pwd)/$(basename "${WM4VLA_DREAMDOJO_TEACHER_CKPT}")"
fi
export WM4VLA_DREAMDOJO_TEACHER_CKPT

if [[ "${VALIDATE_TEACHER_SHAPE}" == "true" ]]; then
  "${PYTHON}" - "${WM4VLA_DREAMDOJO_TEACHER_CKPT}" <<'PY'
import sys
from pathlib import Path

import torch

checkpoint = Path(sys.argv[1])
if not checkpoint.exists():
    raise SystemExit(f"Teacher checkpoint does not exist: {checkpoint}")
try:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
except TypeError:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)


def tensor_by_suffix(suffix: str) -> tuple[str, torch.Tensor]:
    matches = [(key, value) for key, value in state.items() if key.endswith(suffix)]
    if len(matches) != 1:
        raise SystemExit(f"expected one checkpoint key ending in {suffix!r}, found {len(matches)}")
    return matches[0]


required_shapes = {
    "action_position_embedding": (1, 6, 512),
    "action_slot_embedder.fc1.weight": (4096, 5),
    "action_context_proj.fc1.weight": (4096, 512),
    "crossattn_proj.0.weight": (1024, 100352),
    "delay_embedder_B_D.fc1.weight": (8192, 1),
    "delay_embedder_B_3D.fc1.weight": (8192, 1),
}
for suffix, expected_shape in required_shapes.items():
    key, tensor = tensor_by_suffix(suffix)
    shape = tuple(tensor.shape)
    if shape != expected_shape:
        raise SystemExit(f"{key} shape mismatch: expected={expected_shape} actual={shape}")

for forbidden_suffix in (
    "action_summary_to_B_D.fc1.weight",
    "action_temporal_mixer.0.token_mlp.fc1.weight",
):
    if any(key.endswith(forbidden_suffix) for key in state):
        raise SystemExit(f"teacher contains incompatible legacy key suffix: {forbidden_suffix}")

print(
    "[distill][dreamdojo] teacher contract passed: "
    f"action_slots=6 action_dim=5 cr1_projection=100352->1024 keys={len(state)}"
)
PY
fi

echo "[distill][dreamdojo] mode=${RUN_MODE}"
echo "[distill][dreamdojo] teacher=${WM4VLA_DREAMDOJO_TEACHER_CKPT}"
echo "[distill][dreamdojo] data_root=${METAWORLD_DATA_ROOT}"
echo "[distill][dreamdojo] lightvae=${LIGHTVAE_PTH} cr1=${DREAMDOJO_CR1_EMB_PATH}"
echo "[distill][dreamdojo] output=${IMAGINAIRE_OUTPUT_ROOT}"
echo "[distill][dreamdojo] world_size=${WORLD_SIZE} per_rank_batch=${PER_RANK_BATCH_SIZE}"
echo "[distill][dreamdojo] iterations=${MAX_ITER} lr_horizons=${STUDENT_LR_HORIZON}/${FAKE_SCORE_LR_HORIZON}"

export METAWORLD_DATA_ROOT DREAMDOJO_CR1_EMB_PATH WM4VLA_DREAMDOJO_TEACHER_CKPT
export IMAGINAIRE_OUTPUT_ROOT WANDB_MODE
export WM4VLA_METAWORLD_SPLIT_SEED="${SPLIT_SEED}"
export WM4VLA_METAWORLD_SAMPLER_SEED="${SEED}"
export PYTHONPATH="${COSMOS_ROOT}:${LIGHTX2V_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
: "${WANDB_API_KEY:=}"
export WANDB_API_KEY

HYDRA_ARGS=(
  "experiment=${EXPERIMENT}"
  "job.wandb_mode=${WANDB_MODE}"
  "trainer.max_iter=${MAX_ITER}"
  "trainer.seed=${SEED}"
  "trainer.grad_accum_iter=${GRAD_ACCUM_ITER}"
  "trainer.logging_iter=${LOGGING_ITER}"
  "trainer.run_validation=false"
  "trainer.callbacks.grad_clip.force_finite=true"
  "~trainer.callbacks.every_n_sample_reg"
  "~trainer.callbacks.every_n_sample_ema"
  "checkpoint.save_iter=${CHECKPOINT_INTERVAL}"
  "checkpoint.dcp_async_mode_enabled=false"
  "model.config.fsdp_shard_size=${WORLD_SIZE}"
  "model.config.teacher_load_from.load_path=${WM4VLA_DREAMDOJO_TEACHER_CKPT}"
  "model.config.net_discriminator_head=null"
  "model.config.student_lr_scheduler_cycle_length=${STUDENT_LR_HORIZON}"
  "model.config.fake_score_lr_scheduler_cycle_length=${FAKE_SCORE_LR_HORIZON}"
  "model.config.conditioner.text.dropout_rate=0.0"
  "model.config.conditioner.use_video_condition.dropout_rate=0.0"
  "model.config.conditioner.action.dropout_rate=0.0"
  "model.config.conditioner.delay_scalar.dropout_rate=0.0"
  "scheduler.warm_up_steps=[${SCHEDULER_WARMUP_STEPS}]"
  "dataloader_train.batch_size=${PER_RANK_BATCH_SIZE}"
  "dataloader_val.batch_size=${VAL_PER_RANK_BATCH_SIZE}"
  "dataloader_train.num_workers=${NUM_WORKERS}"
  "dataloader_val.num_workers=${NUM_WORKERS}"
  "dataloader_train.dataset.sampled_delay_min=1"
  "dataloader_train.dataset.sampled_delay_max=6"
  "dataloader_val.dataset.sampled_delay_min=1"
  "dataloader_val.dataset.sampled_delay_max=6"
  "tokenizer=wan2pt1_lightvae_tokenizer"
  "++model.config.tokenizer.vae_pth=${LIGHTVAE_PTH}"
  "++model.config.tokenizer.use_batched_vae=${USE_BATCHED_VAE}"
  "++model.config.tokenizer.lightx2v_root=${LIGHTX2V_ROOT}"
  "$@"
)

if [[ "${EXPORT_EMA_AT_TRAIN_END}" == "true" ]]; then
  HYDRA_ARGS+=(
    "++trainer.callbacks.wm4vla_ema_export._target_=wm4vla.callbacks.ema_export.EmaExportCallback"
    "++trainer.callbacks.wm4vla_ema_export.every_n=${MAX_ITER}"
    "++trainer.callbacks.wm4vla_ema_export.export_at_train_end=true"
  )
fi

cd "${COSMOS_ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
"${PYTHON}" -m torch.distributed.run \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  -m scripts.train \
  --config="${CONFIG}" -- "${HYDRA_ARGS[@]}"
