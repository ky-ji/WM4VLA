#!/usr/bin/env bash
# bash wm4vla/scripts/train_distill_pi_libero.sh
set -euo pipefail

: "${CONFIG:=cosmos_predict2/_src/interactive/configs/registry_predict2p5.py}"
: "${PI_LIBERO_DATA_ROOT:=./data/physical-intelligence/libero}"
: "${PI_LIBERO_T5_EMB_PATH:=${PI_LIBERO_DATA_ROOT}/meta/t5_embeddings.pkl}"
: "${BENCHMARK:=all}"
: "${MASTER_PORT:=12347}"
: "${NPROC_PER_NODE:=4}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3}"
: "${BATCH_SIZE:=8}"
: "${TEACHER_CKPT_OVERRIDE:=./outputs/wm4vla/cosmos-predict2.5/oneforall/model_ema_bf16.pt}"
: "${TOKENIZER_BACKEND:=lightvae}"
: "${TOKENIZER_VAE_PTH:=}"
: "${LIGHTVAE_PTH:=}"
: "${LIGHTX2V_ROOT:=../LightX2V}"
: "${USE_BATCHED_VAE:=true}"
: "${VALIDATE_TEACHER_SHAPE:=true}"
: "${PYTHON:=}"

if [[ -z "${PYTHON}" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON=".venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

case "${BENCHMARK}" in
  all)
    DEFAULT_EXPERIMENT="dmd2_trigflow_distill_wm_pi_libero_256_all"
    TEACHER_ENV_VAR="WM4VLA_PI_LIBERO_TEACHER_CKPT_ALL"
    ;;
  10|libero_10)
    DEFAULT_EXPERIMENT="dmd2_trigflow_distill_wm_pi_libero_256_10"
    TEACHER_ENV_VAR="WM4VLA_PI_LIBERO_TEACHER_CKPT_10"
    ;;
  goal|libero_goal)
    DEFAULT_EXPERIMENT="dmd2_trigflow_distill_wm_pi_libero_256_goal"
    TEACHER_ENV_VAR="WM4VLA_PI_LIBERO_TEACHER_CKPT_GOAL"
    ;;
  object|libero_object)
    DEFAULT_EXPERIMENT="dmd2_trigflow_distill_wm_pi_libero_256_object"
    TEACHER_ENV_VAR="WM4VLA_PI_LIBERO_TEACHER_CKPT_OBJECT"
    ;;
  spatial|libero_spatial)
    DEFAULT_EXPERIMENT="dmd2_trigflow_distill_wm_pi_libero_256_spatial"
    TEACHER_ENV_VAR="WM4VLA_PI_LIBERO_TEACHER_CKPT_SPATIAL"
    ;;
  *)
    echo "Unsupported BENCHMARK=${BENCHMARK}" >&2
    echo "Expected one of: all, 10/libero_10, goal/libero_goal, object/libero_object, spatial/libero_spatial" >&2
    exit 1
    ;;
esac

: "${EXPERIMENT:=${DEFAULT_EXPERIMENT}}"
if [[ -n "${TEACHER_CKPT:-}" && -z "${TEACHER_CKPT_OVERRIDE}" ]]; then
  echo "[distill][pi_libero] ignoring legacy TEACHER_CKPT=${TEACHER_CKPT}" >&2
  echo "[distill][pi_libero] use TEACHER_CKPT_OVERRIDE or ${TEACHER_ENV_VAR} instead" >&2
fi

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

from wm4vla.configs.wm_conditioning import ACTION_CHUNK_LEN, LIBERO_ACTION_SLOT_DIM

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
if ckpt_chunk_len != ACTION_CHUNK_LEN or ckpt_action_dim != LIBERO_ACTION_SLOT_DIM:
    raise SystemExit(
        "Teacher checkpoint action shape does not match current wm4vla distill config.\n"
        f"  checkpoint: num_action_per_chunk={ckpt_chunk_len}, action_dim={ckpt_action_dim}\n"
        f"  expected  : num_action_per_chunk={ACTION_CHUNK_LEN}, action_dim={LIBERO_ACTION_SLOT_DIM}\n"
        f"  source keys: {pos_key}, {slot_key}\n"
        "Use a teacher checkpoint trained with the current action contract, or change the distill/data config together."
    )

print(
    "[distill][pi_libero] teacher_action_shape="
    f"num_action_per_chunk={ckpt_chunk_len}, action_dim={ckpt_action_dim}"
)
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

export PI_LIBERO_DATA_ROOT
export PI_LIBERO_T5_EMB_PATH

echo "[distill][pi_libero] benchmark=${BENCHMARK}"
echo "[distill][pi_libero] experiment=${EXPERIMENT}"
echo "[distill][pi_libero] data_root=${PI_LIBERO_DATA_ROOT}"
echo "[distill][pi_libero] teacher_ckpt=${TEACHER_CKPT}"
echo "[distill][pi_libero] tokenizer_backend=${TOKENIZER_BACKEND}"
if [[ "${TOKENIZER_BACKEND}" == "wan2pt1" && -n "${TOKENIZER_VAE_PTH}" ]]; then
  echo "[distill][pi_libero] tokenizer_vae_pth=${TOKENIZER_VAE_PTH}"
elif [[ "${TOKENIZER_BACKEND}" == "lightvae" ]]; then
  echo "[distill][pi_libero] lightvae_pth=${TOKENIZER_CKPT}"
  echo "[distill][pi_libero] lightx2v_root=${LIGHTX2V_ROOT}"
  echo "[distill][pi_libero] use_batched_vae=${USE_BATCHED_VAE}"
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" \
  -m scripts.train \
  --config="${CONFIG}" -- \
  experiment="${EXPERIMENT}" \
  dataloader_train.batch_size="${BATCH_SIZE}" \
  "model.config.teacher_load_from.load_path=${TEACHER_CKPT}" \
  "${TOKENIZER_ARGS[@]}" \
  "$@"
