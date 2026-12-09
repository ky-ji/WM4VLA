#!/usr/bin/env bash
# Train a DreamDojo-2B multi-horizon world model teacher on Meta-World MT50.
#
# Required environment variables (or override defaults below):
#   DREAMDOJO_2B_PRETRAIN_PATH  Path to DreamDojo 2B pretrained checkpoint directory
#   DREAMDOJO_CR1_EMB_PATH      Path to cr1_empty_string_text_embeddings.pt
#   METAWORLD_DATA_ROOT         Path to LeRobot Meta-World MT50 dataset root
#   LIGHTVAE_PTH                Path to distilled LightVAE checkpoint (.safetensors)
#   IMAGINAIRE_OUTPUT_ROOT      Output directory for logs and checkpoints
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COSMOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
METAWORLD_ROOT="$(cd "${COSMOS_ROOT}/.." && pwd)"

: "${CONFIG:=wm4vla/configs/action_conditioned/config.py}"
: "${EXPERIMENT:=dreamdojo_2b_metaworld_mt50_256_external_lightvae}"
: "${MASTER_PORT:=29555}"
: "${MASTER_ADDR:=127.0.0.1}"
: "${NNODES:=1}"
: "${NODE_RANK:=0}"
: "${NPROC_PER_NODE:=8}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
: "${LOCAL_BATCH_SIZE:=64}"
: "${GRAD_ACCUM_ITER:=1}"
: "${FSDP_SHARD_SIZE:=${NPROC_PER_NODE}}"
: "${MAX_ITER:=20000}"
: "${LR_SCHEDULE_END_ITER:=${MAX_ITER}}"
: "${CHECKPOINT_SAVE_ITER:=2000}"
: "${LOGGING_ITER:=20}"
: "${NUM_WORKERS:=10}"
: "${PREFETCH_FACTOR:=2}"
: "${PIN_MEMORY:=true}"
: "${PERSISTENT_WORKERS:=true}"
: "${SAC_CHECKPOINT_MODE:=predict2_2b_720_aggressive}"
: "${USE_BATCHED_VAE:=true}"
: "${WANDB_MODE:=offline}"
: "${WANDB_API_KEY:=}"
: "${SEED:=0}"

: "${METAWORLD_DATA_ROOT:=${METAWORLD_ROOT}/data/lerobot/metaworld_mt50}"
: "${DREAMDOJO_2B_PRETRAIN_PATH:=${METAWORLD_ROOT}/checkpoints/dreamdojo_2b_pretrain/iter_000140000}"
: "${DREAMDOJO_CR1_EMB_PATH:=${METAWORLD_ROOT}/checkpoints/dreamdojo_2b_pretrain/cr1_empty_string_text_embeddings.pt}"
: "${LIGHTVAE_PTH:=${METAWORLD_ROOT}/checkpoints/lightvae_metaworld.safetensors}"
: "${LIGHTX2V_ROOT:=${METAWORLD_ROOT}/LightX2V}"
: "${IMAGINAIRE_OUTPUT_ROOT:=${COSMOS_ROOT}/outputs/dreamdojo_metaworld_teacher}"

WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
GLOBAL_BATCH_SIZE=$((WORLD_SIZE * LOCAL_BATCH_SIZE))

export METAWORLD_DATA_ROOT DREAMDOJO_2B_PRETRAIN_PATH DREAMDOJO_CR1_EMB_PATH
export IMAGINAIRE_OUTPUT_ROOT WANDB_MODE WANDB_API_KEY
export PYTHONPATH="${COSMOS_ROOT}:${LIGHTX2V_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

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

echo "[train][dreamdojo] experiment=${EXPERIMENT}"
echo "[train][dreamdojo] data_root=${METAWORLD_DATA_ROOT}"
echo "[train][dreamdojo] pretrain_path=${DREAMDOJO_2B_PRETRAIN_PATH}"
echo "[train][dreamdojo] lightvae_pth=${LIGHTVAE_PTH}"
echo "[train][dreamdojo] output_root=${IMAGINAIRE_OUTPUT_ROOT}"
echo "[train][dreamdojo] world_size=${WORLD_SIZE} local_batch=${LOCAL_BATCH_SIZE} global_batch=${GLOBAL_BATCH_SIZE} grad_accum=${GRAD_ACCUM_ITER}"

cd "${COSMOS_ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" \
  --nnodes="${NNODES}" --node_rank="${NODE_RANK}" --master_addr="${MASTER_ADDR}" \
  -m scripts.train \
  --config="${CONFIG}" -- \
  experiment="${EXPERIMENT}" \
  job.wandb_mode="${WANDB_MODE}" \
  trainer.seed="${SEED}" \
  trainer.max_iter="${MAX_ITER}" \
  "scheduler.cycle_lengths=[${LR_SCHEDULE_END_ITER}]" \
  trainer.grad_accum_iter="${GRAD_ACCUM_ITER}" \
  trainer.logging_iter="${LOGGING_ITER}" \
  checkpoint.load_path="${DREAMDOJO_2B_PRETRAIN_PATH}" \
  checkpoint.save_iter="${CHECKPOINT_SAVE_ITER}" \
  model.config.fsdp_shard_size="${FSDP_SHARD_SIZE}" \
  model.config.exact_global_batch_size="${GLOBAL_BATCH_SIZE}" \
  model.config.expected_data_parallel_world_size="${WORLD_SIZE}" \
  model.config.net.sac_config.mode="${SAC_CHECKPOINT_MODE}" \
  dataloader_train.global_batch_size="${GLOBAL_BATCH_SIZE}" \
  dataloader_train.expected_world_size="${WORLD_SIZE}" \
  "${DATALOADER_ARGS[@]}" \
  tokenizer=wan2pt1_lightvae_tokenizer \
  "++model.config.tokenizer.vae_pth=${LIGHTVAE_PTH}" \
  "++model.config.tokenizer.use_batched_vae=${USE_BATCHED_VAE}" \
  "++model.config.tokenizer.lightx2v_root=${LIGHTX2V_ROOT}" \
  "$@"
