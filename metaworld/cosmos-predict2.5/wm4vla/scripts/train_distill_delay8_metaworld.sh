#!/usr/bin/env bash
set -euo pipefail

: "${TASK:=all}"
: "${FIXED_DELAY:=5}"
: "${MODEL_MIN_DELAY:=1}"
: "${MODEL_MAX_DELAY:=6}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if (( FIXED_DELAY < MODEL_MIN_DELAY )); then
  echo "FIXED_DELAY must be >= MODEL_MIN_DELAY (${MODEL_MIN_DELAY})" >&2
  exit 1
fi

if (( FIXED_DELAY > MODEL_MAX_DELAY )); then
  echo "FIXED_DELAY must be <= MODEL_MAX_DELAY (${MODEL_MAX_DELAY})" >&2
  exit 1
fi

echo "[distill][metaworld] task=${TASK}"
echo "[distill][metaworld] fixed_delay=${FIXED_DELAY}"

TASK="${TASK}" \
exec bash "${SCRIPT_DIR}/train_distill_metaworld.sh" \
  "$@" \
  "dataloader_train.dataset.fixed_delay=${FIXED_DELAY}" \
  "dataloader_val.dataset.fixed_delay=${FIXED_DELAY}" \
  "dataloader_train.dataset.sampled_delay_max=${FIXED_DELAY}" \
  "dataloader_val.dataset.sampled_delay_max=${FIXED_DELAY}"
