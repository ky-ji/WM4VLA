"""CPU-only tests for DreamDojo loss-only validation."""

from __future__ import annotations

import random
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from cosmos_predict2._src.imaginaire import trainer as trainer_module
from cosmos_predict2._src.imaginaire.trainer import ImaginaireTrainer
from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import (
    Text2WorldModelRectifiedFlow,
)


def test_train_and_validation_share_loss_but_only_train_records_stats() -> None:
    data = {"video": torch.zeros(1)}
    output = {"edm_loss": torch.tensor(1.25)}
    loss = torch.tensor(1.25)
    model = SimpleNamespace(
        _update_train_stats=Mock(),
        _compute_loss_step=Mock(return_value=(output, loss)),
    )

    train_result = Text2WorldModelRectifiedFlow.training_step(model, data, 3)
    validation_result = Text2WorldModelRectifiedFlow.validation_step(model, data, 3)

    assert train_result == (output, loss)
    assert validation_result == (output, loss)
    model._update_train_stats.assert_called_once_with(data)
    assert model._compute_loss_step.call_args_list == [
        ((data, 3), {}),
        ((data, 3), {}),
    ]


class _Callbacks:
    def __init__(self) -> None:
        self.events: list[tuple[str, int]] = []

    def on_validation_start(self, model, dataloader, *, iteration: int) -> None:
        self.events.append(("start", iteration))

    def on_validation_step_start(self, model, data, *, iteration: int) -> None:
        self.events.append(("step_start", iteration))

    def on_validation_step_end(self, model, data, output, loss, *, iteration: int) -> None:
        self.events.append(("step_end", iteration))

    def on_validation_end(self, model, *, iteration: int) -> None:
        self.events.append(("end", iteration))


class _LossOnlyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.config = SimpleNamespace(ema=SimpleNamespace(enabled=True))
        self.ema_active = False
        self.loss_inputs: list[tuple[float, float, float]] = []

    @contextmanager
    def ema_scope(self, context: str):
        assert context == "validation"
        original = self.weight.detach().clone()
        self.ema_active = True
        with torch.no_grad():
            self.weight.fill_(11.0)
        try:
            yield
        finally:
            with torch.no_grad():
                self.weight.copy_(original)
            self.ema_active = False

    def validation_step(self, data, iteration: int):
        assert not self.training
        assert self.ema_active
        assert self.weight.item() == pytest.approx(11.0)
        self.loss_inputs.append((random.random(), float(np.random.random()), torch.rand(()).item()))
        loss = data["value"].float().mean()
        return {"edm_loss": loss}, loss

    def generate_samples_from_batch(self, *args, **kwargs):  # pragma: no cover - must never be reached
        raise AssertionError("loss-only validation must not generate samples")


def _mock_trainer(*, max_val_iter: int) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(trainer=SimpleNamespace(seed=17, max_val_iter=max_val_iter)),
        callbacks=_Callbacks(),
    )


def _assert_numpy_rng_state_equal(left, right) -> None:
    assert left[0] == right[0]
    np.testing.assert_array_equal(left[1], right[1])
    assert left[2:] == right[2:]


def test_validate_is_bounded_loss_only_and_restores_ema_mode_and_rng(monkeypatch) -> None:
    monkeypatch.setattr(trainer_module.misc, "to", lambda batch, **kwargs: batch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    trainer = _mock_trainer(max_val_iter=2)
    model = _LossOnlyModel().train()
    dataloader = [{"value": torch.tensor([value])} for value in range(4)]

    random.seed(101)
    np.random.seed(102)
    torch.manual_seed(103)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()

    ImaginaireTrainer.validate(trainer, model, dataloader, iteration=600)

    assert len(model.loss_inputs) == 2
    assert model.training
    assert not model.ema_active
    assert model.weight.item() == pytest.approx(2.0)
    assert random.getstate() == python_state
    _assert_numpy_rng_state_equal(np.random.get_state(), numpy_state)
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    assert trainer.callbacks.events == [
        ("start", 600),
        ("step_start", 600),
        ("step_end", 600),
        ("step_start", 600),
        ("step_end", 600),
        ("end", 600),
    ]

    first_inputs = list(model.loss_inputs)
    ImaginaireTrainer.validate(trainer, model, dataloader, iteration=601)
    assert model.loss_inputs[2:] == first_inputs


def test_validate_restores_state_when_loss_evaluation_fails(monkeypatch) -> None:
    monkeypatch.setattr(trainer_module.misc, "to", lambda batch, **kwargs: batch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    trainer = _mock_trainer(max_val_iter=1)
    model = _LossOnlyModel().eval()
    model.validation_step = Mock(side_effect=RuntimeError("validation failed"))

    torch.manual_seed(33)
    torch_state = torch.random.get_rng_state()
    with pytest.raises(RuntimeError, match="validation failed"):
        ImaginaireTrainer.validate(trainer, model, [{"value": torch.tensor([1])}], iteration=0)

    assert not model.training
    assert not model.ema_active
    assert model.weight.item() == pytest.approx(2.0)
    assert torch.equal(torch.random.get_rng_state(), torch_state)


@pytest.mark.parametrize(
    ("environment_value", "expected_save_count"),
    [
        (None, 1),
        ("true", 0),
    ],
)
def test_generic_dcp_checkpoint_skip_is_explicit_and_default_off(
    monkeypatch, environment_value: str | None, expected_save_count: int
) -> None:
    if environment_value is None:
        monkeypatch.delenv("WM4VLA_SKIP_DCP_CHECKPOINTS", raising=False)
    else:
        monkeypatch.setenv("WM4VLA_SKIP_DCP_CHECKPOINTS", environment_value)

    trainer = object.__new__(ImaginaireTrainer)
    trainer.checkpointer = SimpleNamespace(save=Mock())
    model = object()
    optimizer = object()
    scheduler = object()
    grad_scaler = object()

    trainer._save_training_checkpoint(
        model,
        optimizer,
        scheduler,
        grad_scaler,
        iteration=600,
    )

    assert trainer.checkpointer.save.call_count == expected_save_count
    if expected_save_count:
        trainer.checkpointer.save.assert_called_once_with(
            model,
            optimizer,
            scheduler,
            grad_scaler,
            iteration=600,
        )


class _SearchDataset:
    def __init__(
        self,
        *,
        search_ids: frozenset[int],
        formal_ids: frozenset[int],
        selected_ids: frozenset[int] | None = None,
        file_sha256: str = "a" * 64,
        length: int = 7,
    ) -> None:
        self.model_search_split = {
            "file_sha256": file_sha256,
            "search_validation_episode_ids": search_ids,
        }
        self._selected_episode_ids = search_ids if selected_ids is None else selected_ids
        self.external_validation = {"validation_episode_ids": formal_ids}
        self.length = length

    def __len__(self) -> int:
        return self.length


def test_model_search_validation_gate_checks_primary_and_sampler_copy(monkeypatch) -> None:
    monkeypatch.setenv("WM4VLA_MODEL_SEARCH_CANARY_MANIFEST", "/sealed/canary.json")
    monkeypatch.setenv("WM4VLA_MODEL_SEARCH_CANARY_FILE_SHA256", "a" * 64)
    search_ids = frozenset({11, 12})
    formal_ids = frozenset({90, 91})
    primary = _SearchDataset(search_ids=search_ids, formal_ids=formal_ids)
    sampler_copy = _SearchDataset(search_ids=search_ids, formal_ids=formal_ids)
    dataloader = SimpleNamespace(
        dataset=primary,
        sampler=SimpleNamespace(dataset=sampler_copy),
    )

    ImaginaireTrainer._assert_model_search_validation_split(dataloader)

    sampler_copy.model_search_split = None
    with pytest.raises(RuntimeError, match="sampler.dataset.*did not load"):
        ImaginaireTrainer._assert_model_search_validation_split(dataloader)


def test_model_search_validation_gate_rejects_formal_overlap(monkeypatch) -> None:
    monkeypatch.setenv("WM4VLA_MODEL_SEARCH_CANARY_MANIFEST", "/sealed/canary.json")
    monkeypatch.setenv("WM4VLA_MODEL_SEARCH_CANARY_FILE_SHA256", "a" * 64)
    contaminated = frozenset({12, 90})
    dataset = _SearchDataset(
        search_ids=contaminated,
        formal_ids=frozenset({90, 91}),
    )
    dataloader = SimpleNamespace(dataset=dataset, sampler=SimpleNamespace(dataset=dataset))

    with pytest.raises(RuntimeError, match="overlaps the formal external"):
        ImaginaireTrainer._assert_model_search_validation_split(dataloader)
