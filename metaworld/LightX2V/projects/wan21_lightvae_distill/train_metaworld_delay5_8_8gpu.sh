#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${SCRIPT_DIR}/config.metaworld.delay5_8.8gpu.json}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29518}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

if [[ -z "${TORCHRUN:-}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/torchrun" ]]; then
    TORCHRUN="${REPO_ROOT}/.venv/bin/torchrun"
  elif command -v torchrun >/dev/null 2>&1; then
    TORCHRUN="$(command -v torchrun)"
  else
    echo "torchrun not found. Activate an environment with PyTorch installed, or set TORCHRUN=/path/to/torchrun." >&2
    exit 1
  fi
elif [[ "${TORCHRUN}" != */* ]] && command -v "${TORCHRUN}" >/dev/null 2>&1; then
  TORCHRUN="$(command -v "${TORCHRUN}")"
fi

if [[ "${TORCHRUN}" == */* && ! -x "${TORCHRUN}" ]]; then
  echo "torchrun is not executable: ${TORCHRUN}" >&2
  exit 1
fi

if [[ ! -f "${CONFIG}" ]]; then
  echo "Config file not found: ${CONFIG}" >&2
  exit 1
fi

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#GPU_IDS[@]} != NPROC_PER_NODE )); then
  echo "CUDA_VISIBLE_DEVICES exposes ${#GPU_IDS[@]} GPUs but NPROC_PER_NODE=${NPROC_PER_NODE}" >&2
  exit 1
fi

echo "[lightvae][metaworld] repo_root=${REPO_ROOT}"
echo "[lightvae][metaworld] torchrun=${TORCHRUN}"
echo "[lightvae][metaworld] config=${CONFIG}"
echo "[lightvae][metaworld] cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "[lightvae][metaworld] world_size=${NPROC_PER_NODE}"

cd "${REPO_ROOT}"
exec env \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  OMP_NUM_THREADS="${OMP_NUM_THREADS}" \
  "${TORCHRUN}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  projects/wan21_lightvae_distill/train.py \
  --config "${CONFIG}"
