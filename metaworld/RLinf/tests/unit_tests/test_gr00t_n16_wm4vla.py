# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from toolkits.lerobot.gr00t_n16_inline_images import (
    _decode_image_column,
    _replace_wm4vla_state_with_source_actions,
    _replace_wm4vla_state_statistics,
)
from toolkits.lerobot.gr00t_n16_wm4vla_images import WM4VLAImageManifest


def _png_bytes(value: int) -> bytes:
    buffer = BytesIO()
    Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(
        buffer, format="PNG"
    )
    return buffer.getvalue()


def _write_manifest(path, records) -> None:
    path.write_text("".join(f"{json.dumps(record)}\n" for record in records))


def test_inline_loader_replaces_manifest_image_and_falls_back(tmp_path, monkeypatch):
    replacement_path = tmp_path / "episode_000001/frame_000005_delay_03.png"
    replacement_path.parent.mkdir()
    Image.fromarray(np.full((8, 8, 3), 99, dtype=np.uint8)).save(replacement_path)
    _write_manifest(
        tmp_path / "manifest.jsonl",
        [
            {
                "episode_index": 1,
                "frame_index": 5,
                "source_frame_index": 2,
                "delay": 3,
                "path": replacement_path.relative_to(tmp_path).as_posix(),
            }
        ],
    )
    manifest = WM4VLAImageManifest(
        tmp_path,
        "manifest.jsonl",
        fallback_to_real=True,
    )
    monkeypatch.setattr(
        "toolkits.lerobot.gr00t_n16_wm4vla_images.get_wm4vla_image_manifest_from_env",
        lambda: manifest,
    )
    frame = pd.DataFrame(
        {
            "frame_index": [5, 6],
            "observation.image": [_png_bytes(10), _png_bytes(20)],
        }
    )

    decoded = _decode_image_column(
        frame,
        "observation.image",
        tmp_path,
        episode_index=1,
    )

    assert decoded.iloc[0][0, 0, 0] == 99
    assert decoded.iloc[1][0, 0, 0] == 20
    assert decoded.iloc[0].shape == (8, 8, 3)

    state_frame = pd.DataFrame(
        {
            "frame_index": [2, 5, 6],
            "observation.state": [
                np.full(4, 2, dtype=np.float32),
                np.full(4, 5, dtype=np.float32),
                np.full(4, 6, dtype=np.float32),
            ],
            "action": [
                np.full(4, 20, dtype=np.float32),
                np.full(4, 50, dtype=np.float32),
                np.full(4, 60, dtype=np.float32),
            ],
        }
    )
    policy_rows = _replace_wm4vla_state_with_source_actions(
        state_frame,
        episode_index=1,
    )
    np.testing.assert_array_equal(
        policy_rows["observation.state"].iloc[1],
        np.full(4, 20, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        policy_rows["observation.state"].iloc[2],
        np.zeros(4, dtype=np.float32),
    )


def test_manifest_raises_for_missing_record_when_fallback_disabled(tmp_path):
    _write_manifest(
        tmp_path / "manifest.jsonl",
        [
            {
                "episode_index": 1,
                "frame_index": 5,
                "delay": 3,
                "path": "missing.png",
            }
        ],
    )
    manifest = WM4VLAImageManifest(
        tmp_path,
        "manifest.jsonl",
        fallback_to_real=False,
    )

    with pytest.raises(FileNotFoundError, match="manifest record not found"):
        manifest.resolve(episode_index=1, frame_index=6)
    with pytest.raises(FileNotFoundError, match="WM4VLA image not found"):
        manifest.resolve(episode_index=1, frame_index=5)


def test_wm4vla_state_statistics_use_action_statistics():
    statistics = {
        "state": {
            "eef_position": {"mean": [0.1, 0.2, 0.3]},
            "gripper": {"mean": [0.4]},
        },
        "action": {
            "eef_delta": {"mean": [1.0, 2.0, 3.0]},
            "gripper": {"mean": [-1.0]},
        },
    }

    updated = _replace_wm4vla_state_statistics(statistics)

    assert updated["state"] == {
        "eef_position": {"mean": [1.0, 2.0, 3.0]},
        "gripper": {"mean": [-1.0]},
    }
    assert updated["action"] == statistics["action"]
    assert statistics["state"]["eef_position"]["mean"] == [0.1, 0.2, 0.3]


def test_gr00t_wm4vla_training_launcher_builds_30k_command(tmp_path):
    venv_path = tmp_path / "venv"
    activate = venv_path / "bin/activate"
    activate.parent.mkdir(parents=True)
    activate.write_text("")
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)

    dataset_root = tmp_path / "dataset"
    for name in ("info.json", "modality.json", "stats.json"):
        path = dataset_root / "meta" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    image_root = tmp_path / "wm_images"
    image_root.mkdir()
    manifest_path = image_root / "manifest.jsonl"
    manifest_path.write_text("{}\n")
    output_dir = tmp_path / "output"

    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "wm4vla_rlinf/scripts/train_gr00t_n16_metaworld_wm4vla.sh"
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "VENV_PATH": str(venv_path),
            "PYTHON_BIN": str(fake_python),
            "DATASET_PATH": str(dataset_root),
            "BASE_MODEL_PATH": str(tmp_path / "base_model"),
            "OUTPUT_DIR": str(output_dir),
            "WM_IMAGE_ROOT": str(image_root),
            "WM_MANIFEST_PATH": str(manifest_path),
            "ALLOW_BUSY_GPUS": "1",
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

    assert "GR00T N1.6 MetaWorld WM4VLA SFT" in result.stdout
    assert "policy state slot:    source action a[t-D]" in result.stdout
    assert "max steps:            30000" in result.stdout
    assert "--max-steps 30000" in result.stdout
    assert "--global-batch-size 32" in result.stdout


def test_gr00t_wm4vla_subprocess_launcher_builds_separate_gpu_command(tmp_path):
    policy_model = tmp_path / "policy"
    policy_model.mkdir()
    wm_repo = tmp_path / "cosmos"
    wm_repo.mkdir()
    lightx2v_root = tmp_path / "LightX2V"
    lightx2v_root.mkdir()
    wm_checkpoint = tmp_path / "wm.pt"
    wm_checkpoint.write_bytes(b"checkpoint")
    lightvae = tmp_path / "lightvae.safetensors"
    lightvae.write_bytes(b"weights")
    t5_embeddings = tmp_path / "t5.pkl"
    t5_embeddings.write_bytes(b"embeddings")

    repo_root = Path(__file__).resolve().parents[2]
    script = (
        repo_root / "wm4vla_rlinf/scripts/run_gr00t_n16_metaworld_wm4vla_subprocess.sh"
    )
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "POLICY_PY": sys.executable,
            "POLICY_MODEL_PATH": str(policy_model),
            "POLICY_GPU": "2",
            "WM_GPU": "3",
            "WM_PY": sys.executable,
            "WM_REPO": str(wm_repo),
            "WM_CHECKPOINT_PATH": str(wm_checkpoint),
            "LIGHTVAE_PTH": str(lightvae),
            "LIGHTX2V_ROOT": str(lightx2v_root),
            "METAWORLD_T5_EMB_PATH": str(t5_embeddings),
            "OUTPUT_DIR": str(tmp_path / "eval"),
        }
    )
    result = subprocess.run(
        ["bash", str(script), "--tasks", "reach-v3"],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "policy_gpu=2 wm_gpu=3 wm_delay=6" in result.stdout
    assert "SubprocessMetaWorldWorldModel" in result.stdout
    assert "--wm4vla-delay-steps 6" in result.stdout
    assert "--tasks reach-v3" in result.stdout
