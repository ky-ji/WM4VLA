#! /usr/bin/env bash
# Generate one lightweight MetaWorld WM4VLA offline dataset with a stable random
# delay in [1, 6] per target frame. The legacy filename is retained so existing
# launch commands continue to work.
#
# bash wm4vla_rlinf/scripts/generate_metaworld_random_delay_5_8_lightweight.sh
# OVERWRITE=0 bash wm4vla_rlinf/scripts/generate_metaworld_random_delay_5_8_lightweight.sh # 0跳过已生成图片，1覆盖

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
WM_REPO="${WM_REPO:-${WORKSPACE_ROOT}/cosmos-predict2.5}"
WM_PY="${WM_PY:-${WM_REPO}/.venv/bin/python}"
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

OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/wm4vla_offline}"
MANIFEST_NAME="${MANIFEST_NAME:-manifest.jsonl}"
DELAY_MIN="${DELAY_MIN:-1}"
DELAY_MAX="${DELAY_MAX:-6}"
RANDOM_SEED="${RANDOM_SEED:-0}"
GPU_IDS="${GPU_IDS:-0 1 2 3 4 5 6 7}"
PROCS_PER_GPU="${PROCS_PER_GPU:-1}"
RUN_ID="${RUN_ID:-$(date +'%Y%m%d-%H%M%S')}"
LOG_ROOT="${LOG_ROOT:-${REPO_PATH}/logs/wm4vla_offline_random_delay_1_6/${RUN_ID}}"
OVERWRITE="${OVERWRITE:-0}"
REPO_ID="${REPO_ID:-lerobot/metaworld_mt50}"
WM_NUM_STEPS="${WM_NUM_STEPS:-1}"
WM_MAX_DELAY="${WM_MAX_DELAY:-6}"
WM_DEVICE="${WM_DEVICE:-cuda:0}"
WM_STARTUP_TIMEOUT="${WM_STARTUP_TIMEOUT:-600}"
WM_REQUEST_TIMEOUT="${WM_REQUEST_TIMEOUT:-600}"
WM_MAX_REQUEST_RETRIES="${WM_MAX_REQUEST_RETRIES:-2}"
WM_REQUEST_RETRY_BACKOFF="${WM_REQUEST_RETRY_BACKOFF:-5}"
REQUIRE_MAX_DELAY_HISTORY="${REQUIRE_MAX_DELAY_HISTORY:-1}"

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
if [[ "${REQUIRE_MAX_DELAY_HISTORY}" == "1" ]]; then
  EXTRA_ARGS+=(--require-max-delay-history)
fi

read -r -a GPU_ARRAY <<< "${GPU_IDS}"

if [[ "${#GPU_ARRAY[@]}" -lt 1 ]]; then
  echo "GPU_IDS must contain at least one GPU id." >&2
  exit 1
fi

for value_name in PROCS_PER_GPU DELAY_MIN DELAY_MAX WM_MAX_DELAY; do
  value="${!value_name}"
  if ! [[ "${value}" =~ ^[1-9][0-9]*$ ]]; then
    echo "${value_name} must be a positive integer, got '${value}'." >&2
    exit 1
  fi
done

if (( DELAY_MAX < DELAY_MIN )); then
  echo "DELAY_MAX must be >= DELAY_MIN, got ${DELAY_MAX} < ${DELAY_MIN}." >&2
  exit 1
fi

if (( DELAY_MAX > WM_MAX_DELAY )); then
  echo "DELAY_MAX=${DELAY_MAX} is larger than WM_MAX_DELAY=${WM_MAX_DELAY}." >&2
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
  echo "Reduce NUM_SHARDS/PROCS_PER_GPU or set ALLOW_MULTI_PROC_PER_GPU=1 explicitly." >&2
  exit 1
fi

require_executable "RLINF_PY" "${RLINF_PY}"
require_executable "WM_PY" "${WM_PY}"
require_path "WM_REPO" "${WM_REPO}"
require_path "LIGHTX2V_ROOT" "${LIGHTX2V_ROOT}"
require_path "LIGHTVAE_PTH" "${LIGHTVAE_PTH}"
require_path "WM_CHECKPOINT_PATH" "${WM_CHECKPOINT_PATH}"
require_path "METAWORLD_T5_EMB_PATH" "${METAWORLD_T5_EMB_PATH}"
require_path "METAWORLD_DATA_ROOT" "${METAWORLD_DATA_ROOT}"

mkdir -p "${OUTPUT_ROOT}" "${LOG_ROOT}" "${HF_HOME}" "${HF_DATASETS_CACHE}"

manifest_path_for_shard() {
  local shard_index="$1"
  local manifest_path="${MANIFEST_NAME}"
  local manifest_dir
  local manifest_file
  local manifest_stem
  local manifest_suffix

  manifest_dir="$(dirname "${manifest_path}")"
  manifest_file="$(basename "${manifest_path}")"
  manifest_stem="${manifest_file%.*}"
  manifest_suffix=".${manifest_file##*.}"
  if [[ "${manifest_file}" != *.* ]]; then
    manifest_stem="${manifest_file}"
    manifest_suffix=""
  fi

  if [[ "${manifest_dir}" == "." ]]; then
    printf '%s/%s.shard_%05d%s\n' "${OUTPUT_ROOT}" "${manifest_stem}" "${shard_index}" "${manifest_suffix}"
  else
    printf '%s/%s/%s.shard_%05d%s\n' "${OUTPUT_ROOT}" "${manifest_dir}" "${manifest_stem}" "${shard_index}" "${manifest_suffix}"
  fi
}

echo "[random_delay_gen] repo=${REPO_PATH}"
echo "[random_delay_gen] rlinf_python=${RLINF_PY}"
echo "[random_delay_gen] wm_python=${WM_PY}"
echo "[random_delay_gen] wm_checkpoint=${WM_CHECKPOINT_PATH}"
echo "[random_delay_gen] output_root=${OUTPUT_ROOT}"
echo "[random_delay_gen] manifest=${OUTPUT_ROOT}/${MANIFEST_NAME}"
echo "[random_delay_gen] delay_min=${DELAY_MIN}"
echo "[random_delay_gen] delay_max=${DELAY_MAX}"
echo "[random_delay_gen] random_seed=${RANDOM_SEED}"
echo "[random_delay_gen] gpu_ids=${GPU_IDS}"
echo "[random_delay_gen] procs_per_gpu=${PROCS_PER_GPU}"
echo "[random_delay_gen] num_shards=${NUM_SHARDS}"
echo "[random_delay_gen] overwrite=${OVERWRITE}"
echo "[random_delay_gen] require_max_delay_history=${REQUIRE_MAX_DELAY_HISTORY}"
echo "[random_delay_gen] log_root=${LOG_ROOT}"

pids=()
gpu_count="${#GPU_ARRAY[@]}"
for shard_index in $(seq 0 $((NUM_SHARDS - 1))); do
  gpu_id="${GPU_ARRAY[$((shard_index % gpu_count))]}"
  gpu_proc_index=$((shard_index / gpu_count))
  shard_log="${LOG_ROOT}/shard_${shard_index}.log"
  wm_log="${LOG_ROOT}/wm_server_shard_${shard_index}.log"

  (
    set -euo pipefail
    echo "[random_delay_gen:shard] start shard=${shard_index}/${NUM_SHARDS} gpu=${gpu_id} output_root=${OUTPUT_ROOT}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" PYTHONUNBUFFERED=1 "${RLINF_PY}" \
      "${REPO_PATH}/wm4vla_rlinf/scripts/generate_metaworld_offline_wm_images.py" \
      --repo-id "${REPO_ID}" \
      --output-root "${OUTPUT_ROOT}" \
      --delay-min "${DELAY_MIN}" \
      --delay-max "${DELAY_MAX}" \
      --seed "${RANDOM_SEED}" \
      --manifest-name "${MANIFEST_NAME}" \
      --output-pattern "episode_{episode_index:06d}/frame_{frame_index:06d}_delay_{delay:02d}.png" \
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

  echo "[random_delay_gen] launched shard=${shard_index}/${NUM_SHARDS} gpu=${gpu_id} gpu_proc=${gpu_proc_index} log=${shard_log}"
done

failed=0
for idx in "${!pids[@]}"; do
  if ! wait "${pids[${idx}]}"; then
    echo "[random_delay_gen] failed shard=${idx} log=${LOG_ROOT}/shard_${idx}.log" >&2
    echo "[random_delay_gen] tail ${LOG_ROOT}/shard_${idx}.log" >&2
    tail -n 40 "${LOG_ROOT}/shard_${idx}.log" >&2 || true
    echo "[random_delay_gen] tail ${LOG_ROOT}/wm_server_shard_${idx}.log" >&2
    tail -n 40 "${LOG_ROOT}/wm_server_shard_${idx}.log" >&2 || true
    failed=1
  fi
done

if [[ "${failed}" != "0" ]]; then
  echo "[random_delay_gen] generation failed; manifest was not merged." >&2
  exit 1
fi

manifest_files=()
for shard_index in $(seq 0 $((NUM_SHARDS - 1))); do
  shard_manifest="$(manifest_path_for_shard "${shard_index}")"
  if [[ ! -f "${shard_manifest}" ]]; then
    echo "[random_delay_gen] missing manifest shard: ${shard_manifest}" >&2
    exit 1
  fi
  manifest_files+=("${shard_manifest}")
done

cat "${manifest_files[@]}" > "${OUTPUT_ROOT}/${MANIFEST_NAME}"
echo "[random_delay_gen] done manifest=${OUTPUT_ROOT}/${MANIFEST_NAME}"
echo "[random_delay_gen] dataset=${OUTPUT_ROOT}"
