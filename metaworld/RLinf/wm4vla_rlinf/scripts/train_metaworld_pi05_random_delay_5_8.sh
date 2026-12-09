#! /usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_PATH}"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-./data}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HOME}/.cache/huggingface/datasets}"
export PYTHONPATH="${REPO_PATH}:${REPO_PATH}/wm4vla_rlinf/src:${PYTHONPATH:-}"
export OTEL_SDK_DISABLED="${OTEL_SDK_DISABLED:-true}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
WM_IMAGE_ROOT="${WM_IMAGE_ROOT:-./outputs/wm4vla_offline}"
RANDOM_MANIFEST_ROOT="${RANDOM_MANIFEST_ROOT:-${WM_IMAGE_ROOT}/metaworld_delay5_8_random_from_fixed_ckpt9500}"
RANDOM_MANIFEST="${RANDOM_MANIFEST:-${RANDOM_MANIFEST_ROOT}/manifest.jsonl}"
RANDOM_SEED="${RANDOM_SEED:-0}"
RANDOM_MANIFEST_USE_INTERSECTION="${RANDOM_MANIFEST_USE_INTERSECTION:-1}"
FORCE_REBUILD_RANDOM_MANIFEST="${FORCE_REBUILD_RANDOM_MANIFEST:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
export WM_IMAGE_ROOT
export RANDOM_MANIFEST
export RANDOM_SEED
export RANDOM_MANIFEST_USE_INTERSECTION

TRAIN_DATA_PATHS="${TRAIN_DATA_PATHS:-./data}"
MODEL_PATH="${MODEL_PATH:-./checkpoints/RLinf-Pi05-MetaWorld-SFT}"
SAVE_ROOT="${SAVE_ROOT:-./outputs/rlinf}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-metaworld_sft_wm4vla_pi05_delay5_8_random}"
WM4VLA_DELAY_FALLBACK="${WM4VLA_DELAY_FALLBACK:-8}"

build_random_manifest() {
  "${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

base = Path(os.environ["WM_IMAGE_ROOT"])
output_path = Path(os.environ["RANDOM_MANIFEST"])
seed = int(os.environ.get("RANDOM_SEED", "0"))
use_intersection = os.environ.get("RANDOM_MANIFEST_USE_INTERSECTION", "1") != "0"
delays = (5, 6, 7, 8)


def stable_choice(options: list[int], *, episode_index: int, frame_index: int) -> int:
    key = f"{seed}:{episode_index}:{frame_index}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="big", signed=False)
    return options[value % len(options)]


def manifest_files(root: Path) -> list[Path]:
    merged = root / "manifest.jsonl"
    if merged.exists():
        return [merged]
    shards = sorted(root.glob("manifest.shard_*.jsonl"))
    if not shards:
        raise FileNotFoundError(f"No manifest files found in {root}")
    return shards


def load_delay(delay: int) -> dict[tuple[int, int], dict[str, object]]:
    root = base / f"metaworld_delay{delay}_fixed_ckpt9500"
    files = manifest_files(root)
    records: dict[tuple[int, int], dict[str, object]] = {}
    rows = 0
    duplicates = 0
    missing = 0

    for manifest_path in files:
        with manifest_path.open() as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                rows += 1
                record = json.loads(line)
                episode_index = int(record["episode_index"])
                frame_index = int(record["frame_index"])
                key = (episode_index, frame_index)
                if key in records:
                    duplicates += 1
                    continue

                image_path = Path(record["path"])
                if image_path.is_absolute():
                    resolved_image_path = image_path
                    manifest_image_path = image_path.as_posix()
                else:
                    resolved_image_path = root / image_path
                    manifest_image_path = (
                        Path(root.name) / image_path
                    ).as_posix()

                if not resolved_image_path.exists():
                    missing += 1
                    continue

                records[key] = {
                    "delay": delay,
                    "episode_index": episode_index,
                    "frame_index": frame_index,
                    "path": manifest_image_path,
                    "repo_id": record.get("repo_id", "lerobot/metaworld_mt50"),
                    "source_frame_index": int(record.get("source_frame_index", frame_index - delay)),
                }

    print(
        f"[random_manifest] delay={delay} files={len(files)} rows={rows} "
        f"unique={len(records)} duplicates={duplicates} missing_images={missing}",
        flush=True,
    )
    if missing:
        raise FileNotFoundError(f"delay={delay} has {missing} missing images")
    return records


records_by_delay = {delay: load_delay(delay) for delay in delays}
key_sets = [set(records) for records in records_by_delay.values()]
if use_intersection:
    selected_keys = set.intersection(*key_sets)
    print(f"[random_manifest] using all-delay intersection: {len(selected_keys)} samples", flush=True)
else:
    selected_keys = set.union(*key_sets)
    print(f"[random_manifest] using available-delay union: {len(selected_keys)} samples", flush=True)

output_path.parent.mkdir(parents=True, exist_ok=True)
tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
delay_counts: Counter[int] = Counter()

with tmp_path.open("w") as file:
    for episode_index, frame_index in sorted(selected_keys):
        available_delays = [
            delay
            for delay in delays
            if (episode_index, frame_index) in records_by_delay[delay]
        ]
        if not available_delays:
            continue
        chosen_delay = stable_choice(
            available_delays,
            episode_index=episode_index,
            frame_index=frame_index,
        )
        delay_counts[chosen_delay] += 1
        file.write(json.dumps(records_by_delay[chosen_delay][(episode_index, frame_index)], sort_keys=True) + "\n")

tmp_path.replace(output_path)
print(f"[random_manifest] wrote {output_path}", flush=True)
print(f"[random_manifest] delay_counts={dict(sorted(delay_counts.items()))}", flush=True)
PY
}

if [[ "${FORCE_REBUILD_RANDOM_MANIFEST}" == "1" || ! -f "${RANDOM_MANIFEST}" ]]; then
  echo "[train_random_delay] building random manifest: ${RANDOM_MANIFEST}"
  build_random_manifest
else
  echo "[train_random_delay] reuse existing random manifest: ${RANDOM_MANIFEST}"
fi

if [[ "${SKIP_TRAIN}" == "1" ]]; then
  echo "[train_random_delay] SKIP_TRAIN=1, stop after manifest preparation."
  exit 0
fi

CMD=(
  bash examples/sft/run_vla_sft.sh metaworld_sft_wm4vla_pi05
  "data.train_data_paths=${TRAIN_DATA_PATHS}"
  "runner.logger.log_path=${SAVE_ROOT}"
  "runner.logger.experiment_name=${EXPERIMENT_NAME}"
  "actor.model.model_path=${MODEL_PATH}"
  "actor.model.wm4vla_train.enabled=true"
  "actor.model.wm4vla_train.delay=${WM4VLA_DELAY_FALLBACK}"
  "actor.model.wm4vla_train.wm_image_root=${WM_IMAGE_ROOT}"
  "actor.model.wm4vla_train.manifest_path=${RANDOM_MANIFEST}"
  "actor.model.wm4vla_train.fallback_to_real_for_missing=true"
)

if [[ -n "${RESUME_DIR:-}" ]]; then
  CMD+=("+runner.resume_dir=${RESUME_DIR}")
fi

CMD+=("$@")

echo "[train_random_delay] command:"
printf '  %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"
