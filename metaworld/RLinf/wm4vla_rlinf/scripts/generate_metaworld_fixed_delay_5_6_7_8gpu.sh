#! /usr/bin/env bash
# bash wm4vla_rlinf/scripts/generate_metaworld_fixed_delay_5_6_7_8gpu.sh
# OVERWRITE=0 bash wm4vla_rlinf/scripts/generate_metaworld_fixed_delay_5_6_7_8gpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_PATH}/.." && pwd)"

first_executable() {
  for candidate in "$@"; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

require_path() {
  local name="$1"
  local path="$2"
  if [[ ! -e "${path}" ]]; then
    echo "${name} does not exist: ${path}" >&2
    exit 1
  fi
}

require_executable() {
  local name="$1"
  local path="$2"
  if [[ ! -x "${path}" ]]; then
    echo "${name} is not executable: ${path}" >&2
    exit 1
  fi
}

RLINF_PY="${RLINF_PY:-$(first_executable \
  "${REPO_PATH}/.venv/bin/python" \
  "./.venv/bin/python" \
  "$(command -v python)")}"
WM_PY="${WM_PY:-../cosmos-predict2.5/.venv/bin/python}"
WM_REPO="${WM_REPO:-${WORKSPACE_ROOT}/cosmos-predict2.5}"
LIGHTX2V_ROOT="${LIGHTX2V_ROOT:-${WORKSPACE_ROOT}/LightX2V}"
LIGHTVAE_PTH="${LIGHTVAE_PTH:-${WORKSPACE_ROOT}/checkpoints/lightvae_metaworld.safetensors}"
WM_CHECKPOINT_PATH="${WM_CHECKPOINT_PATH:-${WORKSPACE_ROOT}/checkpoints/wm_metaworld_distilled/model_ema_bf16.pt}"
METAWORLD_T5_EMB_PATH="${METAWORLD_T5_EMB_PATH:-${WORKSPACE_ROOT}/data/lerobot/metaworld_mt50/meta/t5_embeddings.pkl}"
METAWORLD_DATA_ROOT="${METAWORLD_DATA_ROOT:-${WORKSPACE_ROOT}/data/lerobot/metaworld_mt50}"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${WORKSPACE_ROOT}/data}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HOME}/.cache/huggingface/datasets}"
export PYTHONPATH="${REPO_PATH}:${REPO_PATH}/wm4vla_rlinf/src:${PYTHONPATH:-}"
export OTEL_SDK_DISABLED="${OTEL_SDK_DISABLED:-true}"

DELAYS="${DELAYS:- 6}"
GPU_IDS="${GPU_IDS:-4 5 6 7}"
PROCS_PER_GPU="${PROCS_PER_GPU:-1}"
BASE_OUTPUT_ROOT="${BASE_OUTPUT_ROOT:-./outputs/wm4vla_offline}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-metaworld_delay}"
OUTPUT_SUFFIX="${OUTPUT_SUFFIX:-cross_atten}"
RUN_ID="${RUN_ID:-$(date +'%Y%m%d-%H%M%S')}"
LOG_ROOT="${LOG_ROOT:-${REPO_PATH}/logs/wm4vla_offline_random_wm_fixed_vla/${RUN_ID}}"
OVERWRITE="${OVERWRITE:-0}"
REPO_ID="${REPO_ID:-lerobot/metaworld_mt50}"
WM_NUM_STEPS="${WM_NUM_STEPS:-1}"
WM_MAX_DELAY="${WM_MAX_DELAY:-8}"
WM_DEVICE="${WM_DEVICE:-cuda:0}"
WM_STARTUP_TIMEOUT="${WM_STARTUP_TIMEOUT:-600}"
WM_REQUEST_TIMEOUT="${WM_REQUEST_TIMEOUT:-600}"
WM_MAX_REQUEST_RETRIES="${WM_MAX_REQUEST_RETRIES:-2}"
WM_REQUEST_RETRY_BACKOFF="${WM_REQUEST_RETRY_BACKOFF:-5}"

EXTRA_ARGS=()
if [[ -n "${EPISODES:-}" ]]; then
  EXTRA_ARGS+=(--episodes "${EPISODES}")
fi
if [[ -n "${MAX_EPISODES:-}" ]]; then
  EXTRA_ARGS+=(--max-episodes "${MAX_EPISODES}")
fi
if [[ -n "${LIMIT_FRAMES:-}" ]]; then
  EXTRA_ARGS+=(--limit-frames "${LIMIT_FRAMES}")
fi
if [[ "${NO_PROGRESS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--no-progress)
fi
if [[ -n "${LOG_EVERY:-}" ]]; then
  EXTRA_ARGS+=(--log-every "${LOG_EVERY}")
fi

if [[ "${OVERWRITE}" == "1" ]]; then
  EXTRA_ARGS+=(--overwrite)
fi

read -r -a DELAY_ARRAY <<< "${DELAYS}"
read -r -a GPU_ARRAY <<< "${GPU_IDS}"

if [[ "${#GPU_ARRAY[@]}" -lt 1 ]]; then
  echo "GPU_IDS must contain at least one GPU id." >&2
  exit 1
fi

if ! [[ "${PROCS_PER_GPU}" =~ ^[1-9][0-9]*$ ]]; then
  echo "PROCS_PER_GPU must be a positive integer, got '${PROCS_PER_GPU}'." >&2
  exit 1
fi

if ! [[ "${WM_MAX_DELAY}" =~ ^[1-9][0-9]*$ ]]; then
  echo "WM_MAX_DELAY must be a positive integer, got '${WM_MAX_DELAY}'." >&2
  exit 1
fi

if [[ -n "${NUM_SHARDS:-}" ]]; then
  if ! [[ "${NUM_SHARDS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_SHARDS must be a positive integer, got '${NUM_SHARDS}'." >&2
    exit 1
  fi
else
  NUM_SHARDS=$(( ${#GPU_ARRAY[@]} * PROCS_PER_GPU ))
fi

if (( NUM_SHARDS % ${#GPU_ARRAY[@]} != 0 )); then
  echo "NUM_SHARDS must be divisible by the number of GPU_IDS for balanced mapping. GPU_IDS='${GPU_IDS}', NUM_SHARDS=${NUM_SHARDS}" >&2
  exit 1
fi

if [[ "${ALLOW_MULTI_PROC_PER_GPU:-0}" != "1" ]] && (( NUM_SHARDS > ${#GPU_ARRAY[@]} )); then
  echo "NUM_SHARDS=${NUM_SHARDS} would start more than one WM subprocess per GPU (${#GPU_ARRAY[@]} GPUs)." >&2
  echo "This often causes WM server exits and ConnectionRefusedError. Reduce NUM_SHARDS/PROCS_PER_GPU or set ALLOW_MULTI_PROC_PER_GPU=1 explicitly." >&2
  exit 1
fi

for delay in "${DELAY_ARRAY[@]}"; do
  if ! [[ "${delay}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Every delay must be a positive integer, got '${delay}'." >&2
    exit 1
  fi
  if (( delay > WM_MAX_DELAY )); then
    echo "delay=${delay} is larger than WM_MAX_DELAY=${WM_MAX_DELAY}." >&2
    exit 1
  fi
done

require_executable "RLINF_PY" "${RLINF_PY}"
require_executable "WM_PY" "${WM_PY}"
require_path "WM_REPO" "${WM_REPO}"
require_path "LIGHTX2V_ROOT" "${LIGHTX2V_ROOT}"
require_path "LIGHTVAE_PTH" "${LIGHTVAE_PTH}"
require_path "WM_CHECKPOINT_PATH" "${WM_CHECKPOINT_PATH}"
require_path "METAWORLD_T5_EMB_PATH" "${METAWORLD_T5_EMB_PATH}"
require_path "METAWORLD_DATA_ROOT" "${METAWORLD_DATA_ROOT}"

mkdir -p "${BASE_OUTPUT_ROOT}" "${LOG_ROOT}" "${HF_HOME}" "${HF_DATASETS_CACHE}"

echo "[fixed_delay_gen] repo=${REPO_PATH}"
echo "[fixed_delay_gen] rlinf_python=${RLINF_PY}"
echo "[fixed_delay_gen] wm_python=${WM_PY}"
echo "[fixed_delay_gen] wm_checkpoint=${WM_CHECKPOINT_PATH}"
echo "[fixed_delay_gen] run_id=${RUN_ID}"
echo "[fixed_delay_gen] delays=${DELAYS}"
echo "[fixed_delay_gen] gpu_ids=${GPU_IDS}"
echo "[fixed_delay_gen] procs_per_gpu=${PROCS_PER_GPU}"
echo "[fixed_delay_gen] num_shards=${NUM_SHARDS}"
echo "[fixed_delay_gen] overwrite=${OVERWRITE}"
echo "[fixed_delay_gen] wm_startup_timeout=${WM_STARTUP_TIMEOUT}"
echo "[fixed_delay_gen] wm_request_timeout=${WM_REQUEST_TIMEOUT}"
echo "[fixed_delay_gen] wm_max_request_retries=${WM_MAX_REQUEST_RETRIES}"
echo "[fixed_delay_gen] wm_request_retry_backoff=${WM_REQUEST_RETRY_BACKOFF}"
echo "[fixed_delay_gen] base_output_root=${BASE_OUTPUT_ROOT}"
echo "[fixed_delay_gen] log_root=${LOG_ROOT}"

for delay in "${DELAY_ARRAY[@]}"; do
  output_root="${BASE_OUTPUT_ROOT}/${OUTPUT_PREFIX}${delay}_${OUTPUT_SUFFIX}"
  log_dir="${LOG_ROOT}/delay${delay}"
  mkdir -p "${output_root}" "${log_dir}"

  echo "[fixed_delay_gen] start delay=${delay} output_root=${output_root}"

  pids=()
  gpu_count="${#GPU_ARRAY[@]}"
  for shard_index in $(seq 0 $((NUM_SHARDS - 1))); do
    gpu_id="${GPU_ARRAY[$((shard_index % gpu_count))]}"
    gpu_proc_index=$((shard_index / gpu_count))
    shard_log="${log_dir}/shard_${shard_index}.log"
    wm_log="${log_dir}/wm_server_shard_${shard_index}.log"

    (
      set -euo pipefail
      echo "[fixed_delay_gen:shard] start delay=${delay} shard=${shard_index}/${NUM_SHARDS} gpu=${gpu_id} output_root=${output_root}"
      CUDA_VISIBLE_DEVICES="${gpu_id}" PYTHONUNBUFFERED=1 "${RLINF_PY}" \
        "${REPO_PATH}/wm4vla_rlinf/scripts/generate_metaworld_offline_wm_images.py" \
        --repo-id "${REPO_ID}" \
        --output-root "${output_root}" \
        --delay "${delay}" \
        --delay-min "${delay}" \
        --delay-max "${delay}" \
        --manifest-name manifest.jsonl \
        --output-pattern "episode_{episode_index:06d}/frame_{frame_index:06d}.png" \
        --num-shards "${NUM_SHARDS}" \
        --shard-index "${shard_index}" \
        --wm-python "${WM_PY}" \
        --wm-checkpoint-path "${WM_CHECKPOINT_PATH}" \
        --distill-wm-root "${WM_REPO}" \
        --lightvae-pth "${LIGHTVAE_PTH}" \
        --lightx2v-root "${LIGHTX2V_ROOT}" \
        --t5-emb-path "${METAWORLD_T5_EMB_PATH}" \
        --metaworld-data-root "${METAWORLD_DATA_ROOT}" \
        --wm-log-path "${wm_log}" \
        --wm-device "${WM_DEVICE}" \
        --wm-num-steps "${WM_NUM_STEPS}" \
        --wm-max-delay "${WM_MAX_DELAY}" \
        --world-model-init-kwargs-json "{\"startup_timeout\": ${WM_STARTUP_TIMEOUT}, \"request_timeout\": ${WM_REQUEST_TIMEOUT}, \"max_request_retries\": ${WM_MAX_REQUEST_RETRIES}, \"request_retry_backoff\": ${WM_REQUEST_RETRY_BACKOFF}}" \
        "${EXTRA_ARGS[@]}"
    ) > "${shard_log}" 2>&1 &
    pids+=("$!")

    echo "[fixed_delay_gen] launched delay=${delay} shard=${shard_index}/${NUM_SHARDS} gpu=${gpu_id} gpu_proc=${gpu_proc_index} log=${shard_log}"
  done

  failed=0
  for idx in "${!pids[@]}"; do
    if ! wait "${pids[${idx}]}"; then
      echo "[fixed_delay_gen] failed delay=${delay} shard=${idx} log=${log_dir}/shard_${idx}.log" >&2
      echo "[fixed_delay_gen] tail ${log_dir}/shard_${idx}.log" >&2
      tail -n 40 "${log_dir}/shard_${idx}.log" >&2 || true
      wm_log="${log_dir}/wm_server_shard_${idx}.log"
      if [[ -f "${wm_log}" ]]; then
        echo "[fixed_delay_gen] tail ${wm_log}" >&2
        tail -n 40 "${wm_log}" >&2 || true
      else
        echo "[fixed_delay_gen] WM server log was not created: ${wm_log}" >&2
      fi
      failed=1
    fi
  done

  if [[ "${failed}" != "0" ]]; then
    echo "[fixed_delay_gen] delay=${delay} failed; later delays were not started." >&2
    exit 1
  fi

  manifest_files=()
  for shard_index in $(seq 0 $((NUM_SHARDS - 1))); do
    shard_manifest="${output_root}/manifest.shard_$(printf '%05d' "${shard_index}").jsonl"
    if [[ ! -f "${shard_manifest}" ]]; then
      echo "[fixed_delay_gen] missing manifest shard: ${shard_manifest}" >&2
      exit 1
    fi
    manifest_files+=("${shard_manifest}")
  done
  cat "${manifest_files[@]}" > "${output_root}/manifest.jsonl"
  echo "[fixed_delay_gen] done delay=${delay} manifest=${output_root}/manifest.jsonl"
done

echo "[fixed_delay_gen] all requested fixed-delay datasets are done."
