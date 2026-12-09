#!/usr/bin/env bash
#
# Generate the complete canonical DreamDojo WM4VLA MetaWorld image set.
# One independent DMD world-model process is pinned to each of eight GPUs.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RLINF_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
GIT_ROOT="$(cd "${RLINF_ROOT}/.." && pwd)"
GENERATOR="${SCRIPT_DIR}/generate_metaworld_offline_wm_images.py"
INDEX_BUILDER="${SCRIPT_DIR}/build_wm4vla_manifest_index.py"

required_variables=(
  RLINF_PY
  WM_PY
  OUTPUT_ROOT
  LOG_ROOT
  HF_DATASETS_CACHE
  WM4VLA_TMPDIR
  DATASET_PATH
  DATASET_REVISION
  DATASET_SHA256
  CODE_GIT_COMMIT
  DISTILL_WM_ROOT
  LIGHTX2V_ROOT
  LIGHTVAE_PTH
  LIGHTVAE_SHA256
  TEACHER_ARTIFACT_PATH
  TEACHER_SHA256
  DMD2_CHECKPOINT_PATH
  DMD2_SHA256
  DREAMDOJO_CR1_PATH
  DREAMDOJO_CR1_SHA256
)
for variable_name in "${required_variables[@]}"; do
  if [[ -z "${!variable_name:-}" ]]; then
    echo "Required environment variable is unset: ${variable_name}" >&2
    exit 2
  fi
done

GPU_IDS="${GPU_IDS:-0 1 2 3 4 5 6 7}"
RANDOM_SEED="${RANDOM_SEED:-0}"
REPO_ID="${REPO_ID:-lerobot/metaworld_mt50}"
WM_STARTUP_TIMEOUT="${WM_STARTUP_TIMEOUT:-1800}"
WM_REQUEST_TIMEOUT="${WM_REQUEST_TIMEOUT:-900}"
WM_MAX_REQUEST_RETRIES="${WM_MAX_REQUEST_RETRIES:-2}"
WM_REQUEST_RETRY_BACKOFF="${WM_REQUEST_RETRY_BACKOFF:-5}"
LOG_EVERY="${LOG_EVERY:-100}"
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"

read -r -a gpu_array <<< "${GPU_IDS}"
if [[ "${#gpu_array[@]}" -ne 8 ]]; then
  echo "Canonical DreamDojo generation requires exactly eight GPU IDs." >&2
  exit 2
fi
declare -A seen_gpus=()
for gpu_id in "${gpu_array[@]}"; do
  if [[ ! "${gpu_id}" =~ ^[0-9]+$ ]] || [[ -n "${seen_gpus[${gpu_id}]:-}" ]]; then
    echo "GPU_IDS must contain eight distinct numeric IDs: ${GPU_IDS}" >&2
    exit 2
  fi
  seen_gpus["${gpu_id}"]=1
done

for path_name in RLINF_PY WM_PY; do
  if [[ ! -x "${!path_name}" ]]; then
    echo "${path_name} is not executable: ${!path_name}" >&2
    exit 2
  fi
done
for path_name in \
  DATASET_PATH DISTILL_WM_ROOT LIGHTX2V_ROOT LIGHTVAE_PTH \
  TEACHER_ARTIFACT_PATH DMD2_CHECKPOINT_PATH DREAMDOJO_CR1_PATH; do
  if [[ ! -e "${!path_name}" ]]; then
    echo "${path_name} does not exist: ${!path_name}" >&2
    exit 2
  fi
done
for digest_name in \
  DATASET_SHA256 LIGHTVAE_SHA256 TEACHER_SHA256 DMD2_SHA256 \
  DREAMDOJO_CR1_SHA256; do
  if [[ ! "${!digest_name}" =~ ^[0-9a-f]{64}$ ]]; then
    echo "${digest_name} must be a lowercase SHA-256 digest." >&2
    exit 2
  fi
done
if [[ ! "${DATASET_REVISION}" =~ ^[0-9a-f]{40,64}$ ]] || \
   [[ ! "${CODE_GIT_COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "DATASET_REVISION and CODE_GIT_COMMIT must be immutable hex IDs." >&2
  exit 2
fi

actual_commit="$(git -C "${GIT_ROOT}" rev-parse HEAD)"
if [[ "${actual_commit}" != "${CODE_GIT_COMMIT}" ]]; then
  echo "CODE_GIT_COMMIT does not match this worktree: ${CODE_GIT_COMMIT} != ${actual_commit}" >&2
  exit 2
fi
if [[ -n "$(git -C "${GIT_ROOT}" status --porcelain --untracked-files=all)" ]]; then
  echo "Canonical generation requires a clean Git worktree." >&2
  exit 2
fi

mkdir -p "${OUTPUT_ROOT}" "${LOG_ROOT}" "${HF_DATASETS_CACHE}" "${WM4VLA_TMPDIR}"
if [[ -n "$(find "${OUTPUT_ROOT}" -mindepth 1 -print -quit)" ]]; then
  echo "Canonical output root must be empty: ${OUTPUT_ROOT}" >&2
  exit 2
fi
available_kib="$(df -Pk "${OUTPUT_ROOT}" | awk 'NR==2 {print $4}')"
required_kib="$((MIN_FREE_GIB * 1024 * 1024))"
if (( available_kib < required_kib )); then
  echo "Insufficient free space under ${OUTPUT_ROOT}: require ${MIN_FREE_GIB} GiB." >&2
  exit 2
fi

export HF_DATASETS_CACHE
export TMPDIR="${WM4VLA_TMPDIR}"
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export PYTHONPATH="${RLINF_ROOT}:${RLINF_ROOT}/wm4vla_rlinf/src:${PYTHONPATH:-}"
export OTEL_SDK_DISABLED=true
export PYTHONUNBUFFERED=1

echo "[dreamdojo_offline] commit=${CODE_GIT_COMMIT}"
echo "[dreamdojo_offline] output_root=${OUTPUT_ROOT}"
echo "[dreamdojo_offline] GPUs=${GPU_IDS} shards=8 delay=1..6 history=6"

pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup INT TERM

for shard_index in $(seq 0 7); do
  gpu_id="${gpu_array[${shard_index}]}"
  shard_log="${LOG_ROOT}/shard_${shard_index}.log"
  wm_log="${LOG_ROOT}/wm_server_shard_${shard_index}.log"
  (
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${RLINF_PY}" "${GENERATOR}" \
      --repo-id "${REPO_ID}" \
      --dataset-path "${DATASET_PATH}" \
      --output-root "${OUTPUT_ROOT}" \
      --delay-min 1 \
      --delay-max 6 \
      --require-max-delay-history \
      --seed "${RANDOM_SEED}" \
      --manifest-name manifest.jsonl \
      --output-pattern "episode_{episode_index:06d}/frame_{frame_index:06d}_delay_{delay:02d}.png" \
      --num-shards 8 \
      --shard-index "${shard_index}" \
      --canonical-manifest \
      --domain metaworld \
      --dataset-revision "${DATASET_REVISION}" \
      --dataset-sha256 "${DATASET_SHA256}" \
      --code-git-commit "${CODE_GIT_COMMIT}" \
      --lightvae-sha256 "${LIGHTVAE_SHA256}" \
      --teacher-sha256 "${TEACHER_SHA256}" \
      --dmd2-sha256 "${DMD2_SHA256}" \
      --dreamdojo-cr1-path "${DREAMDOJO_CR1_PATH}" \
      --dreamdojo-cr1-sha256 "${DREAMDOJO_CR1_SHA256}" \
      --lightvae-artifact-path "${LIGHTVAE_PTH}" \
      --teacher-artifact-path "${TEACHER_ARTIFACT_PATH}" \
      --dmd2-artifact-path "${DMD2_CHECKPOINT_PATH}" \
      --inner-world-model-class wm4vla_rlinf.adapters.metaworld_distilled_lightvae.MetaWorldDreamDojoDistilledLightVAEWorldModel \
      --world-model-init-kwargs-json "{\"startup_timeout\":${WM_STARTUP_TIMEOUT},\"request_timeout\":${WM_REQUEST_TIMEOUT},\"max_request_retries\":${WM_MAX_REQUEST_RETRIES},\"request_retry_backoff\":${WM_REQUEST_RETRY_BACKOFF}}" \
      --wm-python "${WM_PY}" \
      --wm-cwd "${DISTILL_WM_ROOT}" \
      --wm-log-path "${wm_log}" \
      --wm-checkpoint-path "${DMD2_CHECKPOINT_PATH}" \
      --distill-wm-root "${DISTILL_WM_ROOT}" \
      --lightvae-pth "${LIGHTVAE_PTH}" \
      --lightx2v-root "${LIGHTX2V_ROOT}" \
      --metaworld-data-root "${DATASET_PATH}" \
      --wm-device cuda:0 \
      --wm-num-steps 1 \
      --wm-max-delay 6 \
      --wm-image-size 256 \
      --wm-fps 80 \
      --no-progress \
      --log-every "${LOG_EVERY}"
  ) >"${shard_log}" 2>&1 &
  pids+=("$!")
  launched_pid="${pids[$((${#pids[@]} - 1))]}"
  echo "[dreamdojo_offline] launched shard=${shard_index}/8 gpu=${gpu_id} pid=${launched_pid} log=${shard_log}"
done

failed=0
for shard_index in $(seq 0 7); do
  if ! wait "${pids[${shard_index}]}"; then
    echo "[dreamdojo_offline] shard ${shard_index} failed." >&2
    tail -n 80 "${LOG_ROOT}/shard_${shard_index}.log" >&2 || true
    tail -n 80 "${LOG_ROOT}/wm_server_shard_${shard_index}.log" >&2 || true
    failed=1
  fi
done
trap - INT TERM
if [[ "${failed}" != "0" ]]; then
  echo "[dreamdojo_offline] generation failed; index was not created." >&2
  exit 1
fi

"${RLINF_PY}" "${INDEX_BUILDER}" \
  --image-root "${OUTPUT_ROOT}" \
  --manifest-glob "manifest.shard_*.jsonl" \
  --output-name manifest.index.json \
  --expected-shards 8 | tee "${LOG_ROOT}/manifest_index.log"

echo "[dreamdojo_offline] complete output_root=${OUTPUT_ROOT}"
