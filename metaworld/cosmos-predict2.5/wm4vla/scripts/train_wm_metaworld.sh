#!/usr/bin/env bash
# Train a MetaWorld MT50 teacher world model.
# FIXED_DELAY=3 bash wm4vla/scripts/train_wm_metaworld.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COSMOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
METAWORLD_ROOT="$(cd "${COSMOS_ROOT}/.." && pwd)"

# Set COSMOS_PREDICT2_DEFAULT_LOAD_PATH to your local Cosmos-Predict2.5-2B
# pretrained checkpoint (e.g., downloaded from nvidia/Cosmos-Predict2.5-2B).
: "${COSMOS_PREDICT2_DEFAULT_LOAD_PATH:=${METAWORLD_ROOT}/checkpoints/cosmos_predict2.5_2b/base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt}"
export COSMOS_PREDICT2_DEFAULT_LOAD_PATH


: "${CONFIG:=wm4vla/configs/action_conditioned/config.py}"
: "${EXPERIMENT:=ac_metaworld_mt50_256_pixels_2b}"
: "${METAWORLD_DATA_ROOT:=${METAWORLD_ROOT}/data/lerobot/metaworld_mt50}"
: "${METAWORLD_T5_EMB_PATH:=${METAWORLD_DATA_ROOT}/meta/t5_embeddings.pkl}"
: "${MASTER_PORT:=12347}"
: "${MASTER_ADDR:=127.0.0.1}"
: "${NNODES:=1}"
: "${NODE_RANK:=0}"
: "${NPROC_PER_NODE:=8}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
: "${BATCH_SIZE:=64}"
: "${NUM_WORKERS:=10}"
: "${PREFETCH_FACTOR:=2}"
: "${PIN_MEMORY:=true}"
: "${PERSISTENT_WORKERS:=true}"
: "${FSDP_SHARD_SIZE:=8}"
: "${CONTEXT_PARALLEL_SIZE:=1}"
: "${GRAD_ACCUM_ITER:=1}"
: "${MAX_ITER:=20000}"
: "${LOGGING_ITER:=20}"
: "${ITER_SPEED_HIT_THRES:=5}"
: "${CHECKPOINT_SAVE_ITER:=2000}"
: "${SAMPLE_EVERY_N:=2000}"
: "${LR_SCHEDULE_END_ITER:=20000}"
: "${SAMPLED_DELAY_MIN:=1}"
: "${SAMPLED_DELAY_MAX:=6}"
: "${MODEL_MIN_DELAY:=1}"
: "${MODEL_MAX_DELAY:=6}"
: "${FIXED_DELAY:=}"
: "${TOKENIZER_BACKEND:=lightvae}"
: "${TOKENIZER_VAE_PTH:=}"
: "${LIGHTVAE_PTH:=${METAWORLD_ROOT}/checkpoints/lightvae_metaworld.safetensors}"
: "${LIGHTX2V_ROOT:=${METAWORLD_ROOT}/LightX2V}"
: "${USE_BATCHED_VAE:=true}"
: "${OMP_NUM_THREADS:=1}"
: "${MKL_NUM_THREADS:=1}"
export OMP_NUM_THREADS MKL_NUM_THREADS

: "${WANDB_API_KEY:=}"
export WANDB_API_KEY
: "${WANDB_MODE:=offline}"
case "${WANDB_MODE}" in
  online|offline|disabled) ;;
  *)
    echo "WANDB_MODE must be one of: online, offline, disabled" >&2
    exit 1
    ;;
esac
export WANDB_MODE
: "${IMAGINAIRE_OUTPUT_ROOT:=${COSMOS_ROOT}/outputs/metaworld_teacher}"
export IMAGINAIRE_OUTPUT_ROOT

if (( SAMPLED_DELAY_MIN < MODEL_MIN_DELAY )); then
  echo "SAMPLED_DELAY_MIN must be >= MODEL_MIN_DELAY (${MODEL_MIN_DELAY})" >&2
  exit 1
fi

if (( SAMPLED_DELAY_MAX < SAMPLED_DELAY_MIN )); then
  echo "SAMPLED_DELAY_MAX must be >= SAMPLED_DELAY_MIN" >&2
  exit 1
fi

if (( SAMPLED_DELAY_MAX > MODEL_MAX_DELAY )); then
  echo "SAMPLED_DELAY_MAX must be <= MODEL_MAX_DELAY (${MODEL_MAX_DELAY})" >&2
  exit 1
fi

if (( LR_SCHEDULE_END_ITER < MAX_ITER )); then
  echo "LR_SCHEDULE_END_ITER must be >= MAX_ITER to cover every scheduler step" >&2
  exit 1
fi

if (( NPROC_PER_NODE < 1 )); then
  echo "NPROC_PER_NODE must be >= 1" >&2
  exit 1
fi

if (( NNODES < 1 )); then
  echo "NNODES must be >= 1" >&2
  exit 1
fi

if (( NODE_RANK < 0 || NODE_RANK >= NNODES )); then
  echo "NODE_RANK must be in [0,$((NNODES - 1))]" >&2
  exit 1
fi

if [[ -z "${MASTER_ADDR}" ]]; then
  echo "MASTER_ADDR must not be empty" >&2
  exit 1
fi

if (( NUM_WORKERS < 0 )); then
  echo "NUM_WORKERS must be >= 0" >&2
  exit 1
fi

if (( CONTEXT_PARALLEL_SIZE < 1 || NPROC_PER_NODE % CONTEXT_PARALLEL_SIZE != 0 )); then
  echo "CONTEXT_PARALLEL_SIZE must be >= 1 and divide NPROC_PER_NODE" >&2
  exit 1
fi

if (( FSDP_SHARD_SIZE < 1 || NPROC_PER_NODE % FSDP_SHARD_SIZE != 0 )); then
  echo "FSDP_SHARD_SIZE must be >= 1 and divide NPROC_PER_NODE" >&2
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

DATASET_ARGS=(
  "dataloader_train.dataset.sampled_delay_min=${SAMPLED_DELAY_MIN}"
  "dataloader_val.dataset.sampled_delay_min=${SAMPLED_DELAY_MIN}"
  "dataloader_train.dataset.sampled_delay_max=${SAMPLED_DELAY_MAX}"
  "dataloader_val.dataset.sampled_delay_max=${SAMPLED_DELAY_MAX}"
)

if [[ -n "${FIXED_DELAY}" ]]; then
  if (( FIXED_DELAY < MODEL_MIN_DELAY || FIXED_DELAY > MODEL_MAX_DELAY )); then
    echo "FIXED_DELAY must be in [${MODEL_MIN_DELAY},${MODEL_MAX_DELAY}]" >&2
    exit 1
  fi
  DATASET_ARGS+=(
    "dataloader_train.dataset.fixed_delay=${FIXED_DELAY}"
    "dataloader_val.dataset.fixed_delay=${FIXED_DELAY}"
  )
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



echo "[train][metaworld] experiment=${EXPERIMENT}"
echo "[train][metaworld] data_root=${METAWORLD_DATA_ROOT}"
echo "[train][metaworld] output_root=${IMAGINAIRE_OUTPUT_ROOT}"
echo "[train][metaworld] nnodes=${NNODES} node_rank=${NODE_RANK} world_size=$((NNODES * NPROC_PER_NODE)) local_batch_size=${BATCH_SIZE} grad_accum=${GRAD_ACCUM_ITER}"
echo "[train][metaworld] max_iter=${MAX_ITER}"
echo "[train][metaworld] fsdp_shard_size=${FSDP_SHARD_SIZE} context_parallel_size=${CONTEXT_PARALLEL_SIZE}"
echo "[train][metaworld] lr_schedule_end_iter=${LR_SCHEDULE_END_ITER}"
echo "[train][metaworld] dataloader_workers=${NUM_WORKERS} pin_memory=${PIN_MEMORY} prefetch_factor=${PREFETCH_FACTOR} persistent_workers=${PERSISTENT_WORKERS}"
echo "[train][metaworld] sampled_delay=[${SAMPLED_DELAY_MIN},${SAMPLED_DELAY_MAX}]"
if [[ -n "${FIXED_DELAY}" ]]; then
  echo "[train][metaworld] fixed_delay=${FIXED_DELAY}"
fi
echo "[train][metaworld] tokenizer_backend=${TOKENIZER_BACKEND}"
if [[ "${TOKENIZER_BACKEND}" == "lightvae" ]]; then
  echo "[train][metaworld] lightvae_pth=${TOKENIZER_CKPT}"
  echo "[train][metaworld] lightx2v_root=${LIGHTX2V_ROOT}"
  echo "[train][metaworld] use_batched_vae=${USE_BATCHED_VAE}"
fi

cd "${COSMOS_ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" \
  --nnodes="${NNODES}" --node_rank="${NODE_RANK}" --master_addr="${MASTER_ADDR}" \
  -m scripts.train \
  --config="${CONFIG}" -- \
  experiment="${EXPERIMENT}" \
  job.wandb_mode="${WANDB_MODE}" \
  dataloader_train.batch_size="${BATCH_SIZE}" \
  "${DATALOADER_ARGS[@]}" \
  model.config.fsdp_shard_size="${FSDP_SHARD_SIZE}" \
  model_parallel.context_parallel_size="${CONTEXT_PARALLEL_SIZE}" \
  trainer.grad_accum_iter="${GRAD_ACCUM_ITER}" \
  trainer.max_iter="${MAX_ITER}" \
  trainer.logging_iter="${LOGGING_ITER}" \
  trainer.callbacks.iter_speed.hit_thres="${ITER_SPEED_HIT_THRES}" \
  checkpoint.save_iter="${CHECKPOINT_SAVE_ITER}" \
  trainer.callbacks.every_n_sample_reg.every_n="${SAMPLE_EVERY_N}" \
  trainer.callbacks.every_n_sample_ema.every_n="${SAMPLE_EVERY_N}" \
  "scheduler.cycle_lengths=[${LR_SCHEDULE_END_ITER}]" \
  "${DATASET_ARGS[@]}" \
  '~dataloader_train.dataloaders' \
  "${TOKENIZER_ARGS[@]}" \
  "$@"
