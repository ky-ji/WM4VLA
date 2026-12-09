#!/usr/bin/env bash
# Run one fixed-delay MetaWorld evaluation per GPU (six GPUs, delays 1..6).
#
# The two condition-ablation entry points call this script with different
# EXPERIMENT_OPTS values.  All other settings are intentionally environment
# variables so a checkpoint/data location can be changed without editing code.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON="${REPO_ROOT}/.venv/bin/python"
  elif [[ -x "../cosmos-predict2.5/.venv/bin/python" ]]; then
    PYTHON="../cosmos-predict2.5/.venv/bin/python"
  else
    PYTHON=python
  fi
fi
METAWORLD_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
: "${METAWORLD_DATA_ROOT:=${METAWORLD_ROOT}/data/lerobot/metaworld_mt50}"
: "${METAWORLD_T5_EMB_PATH:=${METAWORLD_DATA_ROOT}/meta/t5_embeddings.pkl}"
: "${EXPERIMENT:=ac_metaworld_mt50_256_pixels_2b}"
: "${GPU_IDS:=0 1 2 3 4 5}"
: "${DELAYS:=1 2 3 4 5 6}"
: "${MODEL_MIN_DELAY:=1}"
: "${MODEL_MAX_DELAY:=6}"
: "${NUM_STEPS:=35}"
: "${SAMPLES_PER_EPISODE:=2}"
: "${MAX_SAMPLES:=500}"
: "${GUIDANCE:=0.0}"
: "${SEED:=42}"
: "${TOKENIZER_BACKEND:=lightvae}"
: "${TOKENIZER_VAE_PTH:=}"
: "${LIGHTVAE_PTH:=${METAWORLD_ROOT}/checkpoints/lightvae_metaworld.safetensors}"
: "${LIGHTX2V_ROOT:=${METAWORLD_ROOT}/LightX2V}"
: "${TASK_INDICES:=}"
: "${SAVE_IMAGES_ROOT:=}"
: "${EVAL_OUTPUT_DIR:?Set EVAL_OUTPUT_DIR to the directory for per-delay JSON/log files.}"
: "${CKPT:?Set CKPT=/path/to/model_ema_bf16.pt.}"
: "${EXPERIMENT_OPTS:=}"

if [[ ! -f "${CKPT}" ]]; then
  echo "[eval][parallel] checkpoint does not exist: ${CKPT}" >&2
  exit 1
fi
if [[ ! -d "${METAWORLD_DATA_ROOT}/data" ]]; then
  echo "[eval][parallel] MetaWorld data directory does not exist: ${METAWORLD_DATA_ROOT}/data" >&2
  exit 1
fi
if [[ ! -f "${METAWORLD_T5_EMB_PATH}" ]]; then
  echo "[eval][parallel] T5 embedding file does not exist: ${METAWORLD_T5_EMB_PATH}" >&2
  exit 1
fi

case "${TOKENIZER_BACKEND}" in
  wan2pt1|lightvae) ;;
  *)
    echo "[eval][parallel] TOKENIZER_BACKEND must be wan2pt1 or lightvae" >&2
    exit 1
    ;;
esac

if [[ "${TOKENIZER_BACKEND}" == "lightvae" ]]; then
  tokenizer_checkpoint="${TOKENIZER_VAE_PTH:-${LIGHTVAE_PTH}}"
  if [[ -z "${tokenizer_checkpoint}" || ! -f "${tokenizer_checkpoint}" ]]; then
    echo "[eval][parallel] LightVAE checkpoint does not exist: ${tokenizer_checkpoint}" >&2
    exit 1
  fi
  if [[ -n "${LIGHTX2V_ROOT}" && ! -d "${LIGHTX2V_ROOT}" ]]; then
    echo "[eval][parallel] LightX2V root does not exist: ${LIGHTX2V_ROOT}" >&2
    exit 1
  fi
fi

read -r -a GPU_ARR <<< "${GPU_IDS}"
read -r -a DELAY_ARR <<< "${DELAYS}"
if (( ${#GPU_ARR[@]} != 6 )); then
  echo "[eval][parallel] GPU_IDS must contain exactly 6 IDs; got ${#GPU_ARR[@]}" >&2
  exit 1
fi
if (( ${#DELAY_ARR[@]} != 6 )); then
  echo "[eval][parallel] DELAYS must contain exactly 6 values; got ${#DELAY_ARR[@]}" >&2
  exit 1
fi
if (( SAMPLES_PER_EPISODE < 1 )); then
  echo "[eval][parallel] SAMPLES_PER_EPISODE must be >= 1" >&2
  exit 1
fi
if (( MAX_SAMPLES < 1 )); then
  echo "[eval][parallel] MAX_SAMPLES must be >= 1" >&2
  exit 1
fi

declare -A SEEN_DELAYS=()
for delay in "${DELAY_ARR[@]}"; do
  if [[ ! "${delay}" =~ ^[0-9]+$ ]] || (( delay < MODEL_MIN_DELAY || delay > MODEL_MAX_DELAY )); then
    echo "[eval][parallel] delay=${delay} is outside [${MODEL_MIN_DELAY},${MODEL_MAX_DELAY}]" >&2
    exit 1
  fi
  if [[ -n "${SEEN_DELAYS[${delay}]:-}" ]]; then
    echo "[eval][parallel] duplicate delay=${delay}" >&2
    exit 1
  fi
  SEEN_DELAYS["${delay}"]=1
done

declare -A SEEN_GPUS=()
for gpu in "${GPU_ARR[@]}"; do
  if [[ -n "${SEEN_GPUS[${gpu}]:-}" ]]; then
    echo "[eval][parallel] duplicate GPU ID: ${gpu}" >&2
    exit 1
  fi
  SEEN_GPUS["${gpu}"]=1
done

mkdir -p "${EVAL_OUTPUT_DIR}/logs"
read -r -a EXPERIMENT_OPTS_ARR <<< "${EXPERIMENT_OPTS}"

echo "[eval][parallel] experiment=${EXPERIMENT}"
echo "[eval][parallel] ckpt=${CKPT}"
echo "[eval][parallel] data_root=${METAWORLD_DATA_ROOT}"
echo "[eval][parallel] delays=${DELAY_ARR[*]}"
echo "[eval][parallel] gpu_ids=${GPU_ARR[*]}"
echo "[eval][parallel] samples_per_episode=${SAMPLES_PER_EPISODE} max_samples=${MAX_SAMPLES}"
echo "[eval][parallel] output_dir=${EVAL_OUTPUT_DIR}"
echo "[eval][parallel] logs are prefixed with [delay=...][gpu=...] and written to ${EVAL_OUTPUT_DIR}/logs"

run_delay() {
  local delay="$1"
  local gpu="$2"
  local output_file="${EVAL_OUTPUT_DIR}/delay_${delay}.json"
  local log_file="${EVAL_OUTPUT_DIR}/logs/delay_${delay}.log"
  local save_dir=""

  if [[ -n "${SAVE_IMAGES_ROOT}" ]]; then
    save_dir="${SAVE_IMAGES_ROOT}/delay_${delay}"
  fi

  local cmd=(
    "${PYTHON}" -u wm4vla/scripts/eval_world_model.py
    --ckpt "${CKPT}"
    --data-root "${METAWORLD_DATA_ROOT}"
    --experiment "${EXPERIMENT}"
    --t5-emb-path "${METAWORLD_T5_EMB_PATH}"
    --num-steps "${NUM_STEPS}"
    --guidance "${GUIDANCE}"
    --samples-per-episode "${SAMPLES_PER_EPISODE}"
    --max-samples "${MAX_SAMPLES}"
    --require-exact-samples
    --seed "${SEED}"
    --delays "${delay}"
    --tokenizer-backend "${TOKENIZER_BACKEND}"
    --output "${output_file}"
  )

  if [[ -n "${TOKENIZER_VAE_PTH}" ]]; then
    cmd+=(--tokenizer-vae-pth "${TOKENIZER_VAE_PTH}")
  elif [[ "${TOKENIZER_BACKEND}" == "lightvae" && -n "${LIGHTVAE_PTH}" ]]; then
    cmd+=(--lightvae-pth "${LIGHTVAE_PTH}")
  fi
  if [[ "${TOKENIZER_BACKEND}" == "lightvae" && -n "${LIGHTX2V_ROOT}" ]]; then
    cmd+=(--lightx2v-root "${LIGHTX2V_ROOT}")
  fi
  if [[ -n "${TASK_INDICES}" ]]; then
    local -a task_indices_arr
    read -r -a task_indices_arr <<< "${TASK_INDICES}"
    cmd+=(--task-indices "${task_indices_arr[@]}")
  fi
  if [[ -n "${save_dir}" ]]; then
    cmd+=(--save-images "${save_dir}")
  fi

  echo "[eval][parallel] launching delay=${delay} on gpu=${gpu}; output=${output_file}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export PYTHONUNBUFFERED=1
    export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    cd "${REPO_ROOT}"
    "${cmd[@]}" --experiment-opts "${EXPERIMENT_OPTS_ARR[@]}"
  ) 2>&1 \
    | stdbuf -oL tee "${log_file}" \
    | stdbuf -oL sed -u "s/^/[delay=${delay}][gpu=${gpu}] /"
}

pids=()
for index in "${!DELAY_ARR[@]}"; do
  run_delay "${DELAY_ARR[${index}]}" "${GPU_ARR[${index}]}" &
  pids+=("$!")
done

status=0
for index in "${!pids[@]}"; do
  if wait "${pids[${index}]}"; then
    echo "[eval][parallel] delay=${DELAY_ARR[${index}]} gpu=${GPU_ARR[${index}]} finished"
  else
    echo "[eval][parallel] delay=${DELAY_ARR[${index}]} gpu=${GPU_ARR[${index}]} FAILED; see ${EVAL_OUTPUT_DIR}/logs/delay_${DELAY_ARR[${index}]}.log" >&2
    status=1
  fi
done

if (( status != 0 )); then
  echo "[eval][parallel] one or more delay evaluations failed" >&2
  exit "${status}"
fi

echo "[eval][parallel] all six delays completed"
for delay in "${DELAY_ARR[@]}"; do
  echo "[eval][parallel] delay=${delay} result=${EVAL_OUTPUT_DIR}/delay_${delay}.json"
done
