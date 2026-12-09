"""Tests for DreamDojo's full-concat CR1 text-conditioning contract."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from wm4vla.datasets.dataset_metaworld import MetaWorldDataset


def _asset_path(tmp_path: Path) -> Path:
    path = tmp_path / "cr1.pt"
    path.write_bytes(b"test placeholder")
    return path


def test_cr1_loader_accepts_exact_meta_tensor(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    expected = torch.empty((1, 512, 100352), dtype=torch.bfloat16, device="meta")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: expected)

    loaded = MetaWorldDataset._load_dreamdojo_cr1_embedding(str(_asset_path(tmp_path)))

    assert loaded is expected


def test_cr1_loader_rejects_wrong_shape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wrong = torch.empty((1, 512, 1024), dtype=torch.bfloat16, device="meta")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: wrong)

    with pytest.raises(ValueError, match="shape"):
        MetaWorldDataset._load_dreamdojo_cr1_embedding(str(_asset_path(tmp_path)))


def test_cr1_loader_rejects_wrong_dtype(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wrong = torch.empty((1, 512, 100352), dtype=torch.float32, device="meta")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: wrong)

    with pytest.raises(TypeError, match="bfloat16"):
        MetaWorldDataset._load_dreamdojo_cr1_embedding(str(_asset_path(tmp_path)))
