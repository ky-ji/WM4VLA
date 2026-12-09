# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from toolkits.lerobot.gr00t_n16_inline_images import decode_inline_image
from toolkits.lerobot.prepare_metaworld_gr00t_n16 import (
    ACTION_KEY,
    IMAGE_KEY,
    STATE_KEY,
    build_modality_metadata,
    calculate_array_statistics,
    prepare_dataset,
)


def _png_bytes(value: int) -> bytes:
    image = Image.fromarray(np.full((16, 16, 3), value, dtype=np.uint8))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _write_jsonl(path: Path, values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{json.dumps(value)}\n" for value in values))


def _make_dataset(root: Path) -> None:
    episodes = [
        {"episode_index": 0, "tasks": ["press the button"], "length": 2},
        {"episode_index": 1, "tasks": ["open the drawer"], "length": 2},
    ]
    info = {
        "codebase_version": "v2.1",
        "robot_type": "metaworld",
        "total_episodes": 2,
        "total_frames": 4,
        "total_tasks": 2,
        "total_videos": 0,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 20,
        "splits": {"train": "0:2"},
        "data_path": (
            "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        ),
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/"
            "episode_{episode_index:06d}.mp4"
        ),
        "features": {
            STATE_KEY: {"dtype": "float32", "shape": [4], "names": None},
            ACTION_KEY: {"dtype": "float32", "shape": [4], "names": None},
            IMAGE_KEY: {
                "dtype": "image",
                "shape": [3, 16, 16],
                "names": ["channels", "height", "width"],
            },
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    _write_json(root / "meta/info.json", info)
    _write_jsonl(root / "meta/episodes.jsonl", episodes)
    _write_jsonl(
        root / "meta/tasks.jsonl",
        [
            {"task_index": 0, "task": "press the button"},
            {"task_index": 1, "task": "open the drawer"},
        ],
    )

    for episode_index in range(2):
        values = [episode_index * 2, episode_index * 2 + 1]
        frame = pd.DataFrame(
            {
                STATE_KEY: [
                    np.array([value, value + 1, value + 2, 0.5], dtype=np.float32)
                    for value in values
                ],
                ACTION_KEY: [
                    np.array([value, -value, value / 2, 1.0], dtype=np.float32)
                    for value in values
                ],
                IMAGE_KEY: [
                    {"bytes": _png_bytes(40 + value), "path": None} for value in values
                ],
                "task_index": [episode_index, episode_index],
            }
        )
        path = root / f"data/chunk-000/episode_{episode_index:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)


def test_modality_metadata_preserves_metaworld_action_semantics():
    metadata = build_modality_metadata()

    assert metadata["state"]["eef_position"] == {
        "start": 0,
        "end": 3,
        "original_key": STATE_KEY,
    }
    assert metadata["action"]["eef_delta"]["start"] == 0
    assert metadata["action"]["gripper"]["end"] == 4
    assert metadata["video"]["front"]["original_key"] == IMAGE_KEY
    assert (
        metadata["annotation"]["human.action.task_description"]["original_key"]
        == "task_index"
    )


def test_array_statistics_include_percentiles():
    stats = calculate_array_statistics(
        np.array([[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]], dtype=np.float32)
    )

    assert set(stats) == {"mean", "std", "min", "max", "q01", "q99"}
    assert stats["mean"] == [1.0, 20.0]
    assert stats["q01"] == [0.02, 10.2]
    assert stats["q99"] == [1.98, 29.8]


def test_decode_inline_image_supports_lerobot_bytes_and_chw_arrays(tmp_path):
    from_bytes = decode_inline_image(
        {"bytes": _png_bytes(73), "path": None},
        tmp_path,
    )
    chw = np.full((3, 8, 9), 0.5, dtype=np.float32)
    from_array = decode_inline_image(chw, tmp_path)

    assert from_bytes.shape == (16, 16, 3)
    assert from_bytes.dtype == np.uint8
    assert np.all(from_bytes == 73)
    assert from_array.shape == (8, 9, 3)
    assert from_array.dtype == np.uint8
    assert np.all(from_array == 127)


def test_prepare_dataset_keeps_inline_images_and_is_idempotent(tmp_path):
    _make_dataset(tmp_path)
    original_info = (tmp_path / "meta/info.json").read_bytes()

    summary = prepare_dataset(tmp_path)

    assert summary == {
        "dataset_root": str(tmp_path),
        "episodes": 2,
        "frames": 4,
        "tasks": 2,
        "image_storage": "parquet",
        "image_shape": [3, 16, 16],
        "action_dim": 4,
        "state_dim": 4,
    }
    assert not (tmp_path / "videos").exists()
    assert (tmp_path / "meta/info.json").read_bytes() == original_info
    info = json.loads((tmp_path / "meta/info.json").read_text())
    stats = json.loads((tmp_path / "meta/stats.json").read_text())
    assert info["features"][IMAGE_KEY]["dtype"] == "image"
    assert set(stats) == {STATE_KEY, ACTION_KEY}
    assert all("q01" in feature_stats for feature_stats in stats.values())

    second_summary = prepare_dataset(tmp_path)
    assert second_summary == summary


def test_sft_launcher_builds_n16_command_in_dry_run(tmp_path):
    dataset_root = tmp_path / "dataset"
    for name in ("info.json", "modality.json", "stats.json"):
        _write_json(dataset_root / "meta" / name, {})

    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)

    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "examples/sft/run_gr00t_n16_metaworld_sft.sh"
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "PYTHON_BIN": str(fake_python),
            "USE_WANDB": "0",
            "MAX_STEPS": "12",
            "GLOBAL_BATCH_SIZE": "4",
        }
    )
    result = subprocess.run(
        ["bash", str(script), str(dataset_root), str(tmp_path / "output")],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "launch_gr00t_n16_finetune.py" in result.stdout
    assert "--embodiment-tag NEW_EMBODIMENT" in result.stdout
    assert "--max-steps 12" in result.stdout
    assert "--global-batch-size 4" in result.stdout
    assert "metaworld_config.py" in result.stdout


def test_sft_launcher_uses_torch_distributed_for_multiple_gpus(tmp_path):
    dataset_root = tmp_path / "dataset"
    for name in ("info.json", "modality.json", "stats.json"):
        _write_json(dataset_root / "meta" / name, {})

    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "examples/sft/run_gr00t_n16_metaworld_sft.sh"
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "PYTHON_BIN": str(fake_python),
            "USE_WANDB": "0",
            "NUM_GPUS": "2",
        }
    )
    result = subprocess.run(
        ["bash", str(script), str(dataset_root), str(tmp_path / "output")],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "torch.distributed.run" in result.stdout
    assert "--nproc-per-node 2" in result.stdout
    assert "launch_gr00t_n16_finetune.py" in result.stdout


def test_zero_argument_sft_launcher_uses_configured_defaults(tmp_path):
    dataset_root = tmp_path / "dataset"
    for name in ("info.json", "modality.json", "stats.json"):
        _write_json(dataset_root / "meta" / name, {})

    venv_path = tmp_path / "venv"
    activate = venv_path / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    activate.write_text("")

    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)

    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "examples/sft/train_gr00t_n16_metaworld.sh"
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "VENV_PATH": str(venv_path),
            "DATASET_PATH": str(dataset_root),
            "OUTPUT_DIR": str(tmp_path / "output"),
            "HF_HOME": str(tmp_path / "huggingface"),
            "PYTHON_BIN": str(fake_python),
            "CUDA_VISIBLE_DEVICES": "0,1",
            "NUM_GPUS": "2",
            "PER_DEVICE_BATCH_SIZE": "2",
            "GRADIENT_ACCUMULATION_STEPS": "3",
            "USE_WANDB": "0",
        }
    )
    result = subprocess.run(
        ["bash", str(script)],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "effective batch:       12" in result.stdout
    assert "torch.distributed.run" in result.stdout
    assert "--nproc-per-node 2" in result.stdout
    assert "--global-batch-size 4" in result.stdout
    assert "--gradient-accumulation-steps 3" in result.stdout
