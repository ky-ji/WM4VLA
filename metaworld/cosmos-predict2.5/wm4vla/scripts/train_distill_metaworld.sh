#!/usr/bin/env bash
# DMD2 distillation for MetaWorld MT50 world models.
# bash wm4vla/scripts/train_distill_metaworld.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COSMOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
METAWORLD_ROOT="$(cd "${COSMOS_ROOT}/.." && pwd)"

: "${WM4VLA_METAWORLD_TEACHER_CKPT:=}"
export WM4VLA_METAWORLD_TEACHER_CKPT
: "${IMAGINAIRE_OUTPUT_ROOT:=${COSMOS_ROOT}/outputs/metaworld_student_distill}"
export IMAGINAIRE_OUTPUT_ROOT

: "${CONFIG:=cosmos_predict2/_src/interactive/configs/registry_predict2p5.py}"
: "${METAWORLD_DATA_ROOT:=${METAWORLD_ROOT}/data/lerobot/metaworld_mt50}"
: "${METAWORLD_T5_EMB_PATH:=${METAWORLD_DATA_ROOT}/meta/t5_embeddings.pkl}"
: "${TASK:=all}"
: "${MASTER_PORT:=12346}"
: "${NPROC_PER_NODE:=8}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
: "${BATCH_SIZE:=64}"
: "${GRAD_ACCUM_ITER:=1}"
: "${NUM_WORKERS:=10}"
: "${PREFETCH_FACTOR:=2}"
: "${PIN_MEMORY:=true}"
: "${PERSISTENT_WORKERS:=true}"
: "${MAX_ITER:=1000}"
: "${STUDENT_LR_HORIZON:=200}"
: "${FAKE_SCORE_LR_HORIZON:=800}"
: "${TEACHER_CKPT_OVERRIDE:=}"
: "${TOKENIZER_BACKEND:=lightvae}"
: "${TOKENIZER_VAE_PTH:=}"
: "${LIGHTVAE_PTH:=${METAWORLD_ROOT}/checkpoints/lightvae_metaworld.safetensors}"
: "${LIGHTX2V_ROOT:=${METAWORLD_ROOT}/LightX2V}"
: "${USE_BATCHED_VAE:=true}"
: "${VALIDATE_TEACHER_SHAPE:=true}"
: "${PYTHON:=}"

: "${WANDB_API_KEY:=}"
export WANDB_API_KEY

if (( STUDENT_LR_HORIZON <= 0 || FAKE_SCORE_LR_HORIZON <= 0 )); then
  echo "STUDENT_LR_HORIZON and FAKE_SCORE_LR_HORIZON must be positive." >&2
  exit 1
fi
if (( STUDENT_LR_HORIZON + FAKE_SCORE_LR_HORIZON != MAX_ITER )); then
  echo "Student and fake-score LR horizons must sum to MAX_ITER." >&2
  echo "  student=${STUDENT_LR_HORIZON} fake_score=${FAKE_SCORE_LR_HORIZON} max_iter=${MAX_ITER}" >&2
  exit 1
fi

if (( GRAD_ACCUM_ITER < 1 )); then
  echo "GRAD_ACCUM_ITER must be >= 1" >&2
  exit 1
fi

if (( NUM_WORKERS < 0 )); then
  echo "NUM_WORKERS must be >= 0" >&2
  exit 1
fi

DATALOADER_ARGS=(
  "dataloader_train.num_workers=${NUM_WORKERS}"
  "dataloader_train.pin_memory=${PIN_MEMORY}"
)
if (( NUM_WORKERS > 0 )); then
  DATALOADER_ARGS+=(
    "dataloader_train.prefetch_factor=${PREFETCH_FACTOR}"
    "dataloader_train.persistent_workers=${PERSISTENT_WORKERS}"
  )
fi

if [[ -z "${PYTHON}" ]]; then
  if [[ -x "${COSMOS_ROOT}/.venv/bin/python" ]]; then
    PYTHON="${COSMOS_ROOT}/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

case "${TASK}" in
  all|mt50)
    DEFAULT_EXPERIMENT="dmd2_trigflow_distill_wm_metaworld_mt50_256"
    TEACHER_ENV_VAR="WM4VLA_METAWORLD_TEACHER_CKPT"
    ;;
  task0|0)
    DEFAULT_EXPERIMENT="dmd2_trigflow_distill_wm_metaworld_mt50_256_task0"
    TEACHER_ENV_VAR="WM4VLA_METAWORLD_TASK0_TEACHER_CKPT"
    ;;
  *)
    echo "Unsupported TASK=${TASK}" >&2
    echo "Expected one of: all/mt50, task0/0" >&2
    exit 1
    ;;
esac

: "${EXPERIMENT:=${DEFAULT_EXPERIMENT}}"
TEACHER_CKPT="${TEACHER_CKPT_OVERRIDE:-${!TEACHER_ENV_VAR:-}}"

if [[ -z "${TEACHER_CKPT}" ]]; then
  echo "Teacher checkpoint is required." >&2
  echo "Set TEACHER_CKPT_OVERRIDE or ${TEACHER_ENV_VAR} before launching distillation." >&2
  exit 1
fi

if [[ "${VALIDATE_TEACHER_SHAPE}" == "true" && "${TEACHER_CKPT}" == *.pt ]]; then
  "${PYTHON}" - "${TEACHER_CKPT}" <<'PY'
import sys
from pathlib import Path

import torch

from wm4vla.configs.wm_conditioning import METAWORLD_ACTION_CHUNK_LEN, METAWORLD_ACTION_SLOT_DIM

ckpt_path = Path(sys.argv[1])
if not ckpt_path.exists():
    raise SystemExit(f"Teacher checkpoint does not exist: {ckpt_path}")

try:
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
except TypeError:
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)


def find_by_suffix(suffix: str):
    for key, value in state_dict.items():
        if key.endswith(suffix):
            return key, value
    return None, None


pos_key, pos = find_by_suffix("action_position_embedding")
slot_key, slot = find_by_suffix("action_slot_embedder.fc1.weight")
if pos is None or slot is None:
    raise SystemExit(
        "Could not infer teacher action shape from checkpoint. "
        "Missing action_position_embedding or action_slot_embedder.fc1.weight."
    )

ckpt_chunk_len = int(pos.shape[1])
ckpt_action_dim = int(slot.shape[1])
if ckpt_chunk_len != METAWORLD_ACTION_CHUNK_LEN or ckpt_action_dim != METAWORLD_ACTION_SLOT_DIM:
    raise SystemExit(
        "Teacher checkpoint action shape does not match current MetaWorld distill config.\n"
        f"  checkpoint: num_action_per_chunk={ckpt_chunk_len}, action_dim={ckpt_action_dim}\n"
        f"  expected  : num_action_per_chunk={METAWORLD_ACTION_CHUNK_LEN}, action_dim={METAWORLD_ACTION_SLOT_DIM}\n"
        f"  source keys: {pos_key}, {slot_key}\n"
        "Use a MetaWorld teacher trained with the current action contract."
    )

context_key, _ = find_by_suffix("action_context_proj.fc1.weight")
summary_key, _ = find_by_suffix("action_summary_to_B_D.fc1.weight")
mixer_key, _ = find_by_suffix("action_temporal_mixer.0.token_mlp.fc1.weight")
if context_key is None:
    raise SystemExit(
        "Teacher checkpoint is not a cross-attention action-context-token teacher.\n"
        "Missing action_context_proj.fc1.weight.\n"
        "Train or select a teacher after the ActionConditionedMinimalV1LVGDiT "
        "cross-attention-token change."
    )
if summary_key is not None or mixer_key is not None:
    raise SystemExit(
        "Teacher checkpoint appears to use the old temporal-mixer/action-summary path.\n"
        f"  found summary key: {summary_key}\n"
        f"  found mixer key  : {mixer_key}\n"
        "Use a teacher trained with action context tokens appended to cross-attention."
    )

print(
    "[distill][metaworld] teacher_action_shape="
    f"num_action_per_chunk={ckpt_chunk_len}, action_dim={ckpt_action_dim}"
)
print(f"[distill][metaworld] teacher_action_context_key={context_key}")
PY
fi

case "${TOKENIZER_BACKEND}" in
  wan2pt1|lightvae)
    ;;
  *)
    echo "TOKENIZER_BACKEND must be one of: wan2pt1, lightvae" >&2
    exit 1
    ;;
esac

TOKENIZER_ARGS=()
case "${TOKENIZER_BACKEND}" in
  wan2pt1)
    if [[ -n "${TOKENIZER_VAE_PTH}" ]]; then
      TOKENIZER_ARGS+=("++model.config.tokenizer.vae_pth=${TOKENIZER_VAE_PTH}")
    fi
    ;;
  lightvae)
    TOKENIZER_CKPT="${TOKENIZER_VAE_PTH:-${LIGHTVAE_PTH}}"
    if [[ -z "${TOKENIZER_CKPT}" ]]; then
      echo "LightVAE checkpoint is required when TOKENIZER_BACKEND=lightvae." >&2
      echo "Set LIGHTVAE_PTH or TOKENIZER_VAE_PTH." >&2
      exit 1
    fi
    TOKENIZER_ARGS+=(
      "tokenizer=wan2pt1_lightvae_tokenizer"
      "++model.config.tokenizer.vae_pth=${TOKENIZER_CKPT}"
      "++model.config.tokenizer.use_batched_vae=${USE_BATCHED_VAE}"
    )
    if [[ -n "${LIGHTX2V_ROOT}" ]]; then
      TOKENIZER_ARGS+=("++model.config.tokenizer.lightx2v_root=${LIGHTX2V_ROOT}")
    fi
    ;;
esac

export METAWORLD_DATA_ROOT
export METAWORLD_T5_EMB_PATH

echo "[distill][metaworld] task=${TASK}"
echo "[distill][metaworld] experiment=${EXPERIMENT}"
echo "[distill][metaworld] data_root=${METAWORLD_DATA_ROOT}"
echo "[distill][metaworld] teacher_ckpt=${TEACHER_CKPT}"
echo "[distill][metaworld] max_iter=${MAX_ITER}"
echo "[distill][metaworld] lr_horizons=student:${STUDENT_LR_HORIZON},fake_score:${FAKE_SCORE_LR_HORIZON}"
echo "[distill][metaworld] local_batch_size=${BATCH_SIZE} grad_accum_iter=${GRAD_ACCUM_ITER}"
echo "[distill][metaworld] dataloader_workers=${NUM_WORKERS} pin_memory=${PIN_MEMORY} prefetch_factor=${PREFETCH_FACTOR} persistent_workers=${PERSISTENT_WORKERS}"
echo "[distill][metaworld] tokenizer_backend=${TOKENIZER_BACKEND}"
if [[ "${TOKENIZER_BACKEND}" == "lightvae" ]]; then
  echo "[distill][metaworld] lightvae_pth=${TOKENIZER_CKPT}"
  echo "[distill][metaworld] lightx2v_root=${LIGHTX2V_ROOT}"
  echo "[distill][metaworld] use_batched_vae=${USE_BATCHED_VAE}"
fi

cd "${COSMOS_ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" \
  -m scripts.train \
  --config="${CONFIG}" -- \
  experiment="${EXPERIMENT}" \
  dataloader_train.batch_size="${BATCH_SIZE}" \
  "${DATALOADER_ARGS[@]}" \
  trainer.max_iter="${MAX_ITER}" \
  trainer.grad_accum_iter="${GRAD_ACCUM_ITER}" \
  "model.config.student_lr_scheduler_cycle_length=${STUDENT_LR_HORIZON}" \
  "model.config.fake_score_lr_scheduler_cycle_length=${FAKE_SCORE_LR_HORIZON}" \
  "model.config.teacher_load_from.load_path=${TEACHER_CKPT}" \
  "${TOKENIZER_ARGS[@]}" \
  "$@"
