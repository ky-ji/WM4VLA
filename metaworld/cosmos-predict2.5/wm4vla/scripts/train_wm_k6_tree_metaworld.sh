#!/usr/bin/env bash
# Train the Cosmos Predict 2.5 K6 Tree ablation with main-branch conditioning.
set -euo pipefail

EXPERIMENT=ac_metaworld_mt50_256_pixels_2b_k6_tree_main_conditioning
: "${CONTEXT_PARALLEL_SIZE:=1}"
: "${SAMPLED_DELAY_MIN:=1}"
: "${SAMPLED_DELAY_MAX:=6}"
: "${MODEL_MIN_DELAY:=1}"
: "${MODEL_MAX_DELAY:=6}"
: "${FIXED_DELAY:=}"
: "${BATCH_SIZE:=1}"
: "${NNODES:=1}"
: "${NPROC_PER_NODE:=8}"
: "${GRAD_ACCUM_ITER:=1}"
: "${K6_TARGET_FUTURE_GLOBAL_BATCH:=}"
: "${K6_MAX_FUTURE_BATCH_DELTA:=0}"
: "${IMAGINAIRE_OUTPUT_ROOT:=\
./outputs/cosmos-output/metaworld_k6_tree_main_conditioning}"

if (( CONTEXT_PARALLEL_SIZE != 1 )); then
  echo "K6 Tree attention requires CONTEXT_PARALLEL_SIZE=1." >&2
  exit 1
fi
if (( SAMPLED_DELAY_MIN != 1 || SAMPLED_DELAY_MAX != 6 )); then
  echo "K6 Tree packs the complete delay range, so sampled delay must be [1,6]." >&2
  exit 1
fi
if [[ -n "${FIXED_DELAY}" ]]; then
  echo "K6 Tree packs all six delays and does not accept FIXED_DELAY." >&2
  exit 1
fi
if (( BATCH_SIZE < 1 )); then
  echo "BATCH_SIZE must be at least 1 anchor (six future targets)." >&2
  exit 1
fi
if (( NNODES < 1 || NPROC_PER_NODE < 1 || GRAD_ACCUM_ITER < 1 )); then
  echo "NNODES, NPROC_PER_NODE, and GRAD_ACCUM_ITER must be positive." >&2
  exit 1
fi

ANCHOR_GLOBAL_BATCH=$((NNODES * NPROC_PER_NODE * BATCH_SIZE * GRAD_ACCUM_ITER))
EFFECTIVE_FUTURE_GLOBAL_BATCH=$((6 * ANCHOR_GLOBAL_BATCH))
if [[ -n "${K6_TARGET_FUTURE_GLOBAL_BATCH}" ]]; then
  if (( K6_TARGET_FUTURE_GLOBAL_BATCH < 1 || K6_MAX_FUTURE_BATCH_DELTA < 0 )); then
    echo "K6 target batch and tolerance must be valid non-negative integers." >&2
    exit 1
  fi
  batch_delta=$((EFFECTIVE_FUTURE_GLOBAL_BATCH - K6_TARGET_FUTURE_GLOBAL_BATCH))
  (( batch_delta < 0 )) && batch_delta=$((-batch_delta))
  if (( batch_delta > K6_MAX_FUTURE_BATCH_DELTA )); then
    echo "K6 effective future batch ${EFFECTIVE_FUTURE_GLOBAL_BATCH} differs from target ${K6_TARGET_FUTURE_GLOBAL_BATCH} by ${batch_delta}, exceeding tolerance ${K6_MAX_FUTURE_BATCH_DELTA}." >&2
    exit 1
  fi
fi

export EXPERIMENT CONTEXT_PARALLEL_SIZE
export SAMPLED_DELAY_MIN SAMPLED_DELAY_MAX MODEL_MIN_DELAY MODEL_MAX_DELAY
export FIXED_DELAY BATCH_SIZE IMAGINAIRE_OUTPUT_ROOT
export NNODES NPROC_PER_NODE GRAD_ACCUM_ITER
export K6_TARGET_FUTURE_GLOBAL_BATCH K6_MAX_FUTURE_BATCH_DELTA

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[k6-tree][metaworld] local_anchor_batch=${BATCH_SIZE} optimizer_anchor_global_batch=${ANCHOR_GLOBAL_BATCH} optimizer_future_global_batch=${EFFECTIVE_FUTURE_GLOBAL_BATCH}"
exec bash "${SCRIPT_DIR}/train_wm_metaworld.sh" "$@"
