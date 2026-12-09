#!/usr/bin/env bash
# Evaluate a DMD2-distilled MetaWorld mixed-delay (1--6) student without
# action conditioning; horizon conditioning is retained. One delay is evaluated on each of six GPUs.
#
# CKPT=/path/to/model_ema_bf16.pt \
#   bash wm4vla/scripts/eval_distilled_mixed_delay_metaworld_no_action_condition.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${CKPT:=./outputs/cosmos-output/student/metaworld_cross_atten_mixed_delay1_6_no_action_condition_lightvae_distill1000_bsz64_8gpu/cosmos_interactive/cosmos3_interactive/dmd2_trigflow_distill_wm_metaworld_mt50_256/checkpoints/iter_000001000/model_ema_bf16.pt}"
: "${METAWORLD_DATA_ROOT:=../data/lerobot/metaworld_mt50}"
: "${METAWORLD_T5_EMB_PATH:=${METAWORLD_DATA_ROOT}/meta/t5_embeddings.pkl}"
: "${EXPERIMENT:=dmd2_trigflow_distill_wm_metaworld_mt50_256}"
: "${GPU_IDS:=0 1 2 3 4 5}"
: "${NUM_STEPS:=1}"
: "${SAMPLES_PER_EPISODE:=2}"
: "${SEED:=42}"
: "${TOKENIZER_BACKEND:=lightvae}"
: "${TOKENIZER_VAE_PTH:=}"
: "${LIGHTVAE_PTH:=../checkpoints/lightvae_metaworld.safetensors}"
: "${LIGHTX2V_ROOT:=../LightX2V}"
: "${TASK_INDICES:=}"
: "${OUTPUT_DIR:=${REPO_ROOT}/outputs/eval_distilled_wm/metaworld_mixed_delay1_6_no_action_condition}"
: "${SAVE_IMAGES_DIR:=}"
: "${PYTHON:=python}"

if (( $# != 0 )); then
  case "$1" in
    -h|--help)
      printf '%s\n' \
        'Usage: bash wm4vla/scripts/eval_distilled_mixed_delay_metaworld_no_action_condition.sh' \
        '' \
        'Evaluates delays 1--6 concurrently on six GPUs.' \
        'Configure runs through environment variables, e.g.:' \
        '  CKPT=/path/to/model_ema_bf16.pt GPU_IDS="0 1 2 3 4 5" NUM_STEPS="1 2 4" bash ...' \
        '' \
        'Common overrides: CKPT, PYTHON, GPU_IDS, NUM_STEPS, SAMPLES_PER_EPISODE,' \
        'METAWORLD_DATA_ROOT, LIGHTVAE_PTH, LIGHTX2V_ROOT, OUTPUT_DIR, SAVE_IMAGES_DIR, TASK_INDICES.'
      exit 0
      ;;
    *)
      echo "This launcher accepts no positional arguments. Use environment variables; pass --help for usage." >&2
      exit 2
      ;;
  esac
fi

read -r -a GPU_ID_ARR <<< "${GPU_IDS}"
read -r -a NUM_STEPS_ARR <<< "${NUM_STEPS}"
if (( ${#GPU_ID_ARR[@]} != 6 )); then
  echo "GPU_IDS must contain exactly six GPU IDs; got: ${GPU_IDS}" >&2
  exit 1
fi
if (( ${#NUM_STEPS_ARR[@]} == 0 )); then
  echo "NUM_STEPS must contain at least one inference step count." >&2
  exit 1
fi
if (( SAMPLES_PER_EPISODE < 1 )); then
  echo "SAMPLES_PER_EPISODE must be >= 1; got: ${SAMPLES_PER_EPISODE}" >&2
  exit 1
fi

if [[ ! -f "${CKPT}" ]]; then
  echo "Distilled checkpoint does not exist: ${CKPT}" >&2
  exit 1
fi
if ! "${PYTHON}" -c "import numpy, torch" >/dev/null 2>&1; then
  echo "PYTHON=${PYTHON} cannot import both numpy and torch." >&2
  echo "Activate the training environment or set PYTHON=/path/to/its/python before running." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}/logs"
if [[ -n "${SAVE_IMAGES_DIR}" ]]; then
  mkdir -p "${SAVE_IMAGES_DIR}"
fi

export METAWORLD_DATA_ROOT METAWORLD_T5_EMB_PATH
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# The DMD2 registry defaults enable action conditioning. All three networks
# must match the architecture that was used during no-action distillation,
# even though teacher and fake-score are released after checkpoint loading.
CONDITION_OPTS=(
  "model.config.net.use_action_condition=false"
  "model.config.net.use_horizon_condition=true"
  "model.config.net_teacher.use_action_condition=false"
  "model.config.net_teacher.use_horizon_condition=true"
  "model.config.net_fake_score.use_action_condition=false"
  "model.config.net_fake_score.use_horizon_condition=true"
)

pids=()
cleanup() {
  if (( ${#pids[@]} > 0 )); then
    kill "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

cd "${REPO_ROOT}"
for index in "${!GPU_ID_ARR[@]}"; do
  delay=$((index + 1))
  gpu_id="${GPU_ID_ARR[index]}"
  output_path="${OUTPUT_DIR}/delay${delay}.json"
  log_path="${OUTPUT_DIR}/logs/delay${delay}.log"

  cmd=(
    "${PYTHON}" wm4vla/scripts/eval_distilled_world_model.py
    --ckpt "${CKPT}"
    --data-root "${METAWORLD_DATA_ROOT}"
    --dataset-format metaworld
    --experiment "${EXPERIMENT}"
    --t5-emb-path "${METAWORLD_T5_EMB_PATH}"
    --num-steps "${NUM_STEPS_ARR[@]}"
    --delays "${delay}"
    --samples-per-episode "${SAMPLES_PER_EPISODE}"
    --seed "${SEED}"
    --output "${output_path}"
    --tokenizer-backend "${TOKENIZER_BACKEND}"
  )

  if [[ -n "${TOKENIZER_VAE_PTH}" ]]; then
    cmd+=(--tokenizer-vae-pth "${TOKENIZER_VAE_PTH}")
  elif [[ "${TOKENIZER_BACKEND}" == "lightvae" ]]; then
    cmd+=(--tokenizer-vae-pth "${LIGHTVAE_PTH}")
  fi
  if [[ -n "${LIGHTX2V_ROOT}" ]]; then
    cmd+=(--lightx2v-root "${LIGHTX2V_ROOT}")
  fi
  if [[ -n "${TASK_INDICES}" ]]; then
    read -r -a TASK_INDEX_ARR <<< "${TASK_INDICES}"
    cmd+=(--task-indices "${TASK_INDEX_ARR[@]}")
  fi
  if [[ -n "${SAVE_IMAGES_DIR}" ]]; then
    cmd+=(--save-images "${SAVE_IMAGES_DIR}/delay${delay}")
  fi
  cmd+=(--experiment-opts "${CONDITION_OPTS[@]}")

  echo "[eval][distill][no-action] delay=${delay} gpu=${gpu_id} output=${output_path} log=${log_path}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" >"${log_path}" 2>&1 &
  pids+=("$!")
done

status=0
for index in "${!pids[@]}"; do
  delay=$((index + 1))
  if wait "${pids[index]}"; then
    echo "[eval][distill][no-action] delay=${delay} completed"
  else
    child_status=$?
    echo "[eval][distill][no-action] delay=${delay} failed (status=${child_status}); see ${OUTPUT_DIR}/logs/delay${delay}.log" >&2
    status=1
  fi
done
pids=()
trap - INT TERM

if (( status != 0 )); then
  exit "${status}"
fi
echo "[eval][distill][no-action] all delays completed; results=${OUTPUT_DIR}"
