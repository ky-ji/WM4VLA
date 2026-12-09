"""Distributed, optimizer-free EMA exports at a cadence independent of DCP."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

from cosmos_predict2._src.imaginaire.utils import distributed, log
from cosmos_predict2._src.imaginaire.utils.callback import Callback


class EmaExportCallback(Callback):
    """Write a consolidated bf16 student-EMA file without optimizer state.

    Every rank participates in FSDP state-dict gathering.  Only rank zero gets
    the CPU-offloaded full state and writes the atomic ``torch.save`` output.
    Existing exports are retained, which makes a resume from an earlier sparse
    full checkpoint non-destructive.
    """

    def __init__(self, every_n: int = 500, export_at_train_end: bool = True) -> None:
        super().__init__()
        if not isinstance(every_n, int) or every_n <= 0:
            raise ValueError(f"EMA export every_n must be a positive integer, got {every_n!r}")
        self.every_n = every_n
        self.export_at_train_end = bool(export_at_train_end)
        self._last_exported_iteration: int | None = None

    def _output_path(self, iteration: int) -> Path:
        return (
            Path(self.config.job.path_local)
            / "checkpoints"
            / f"iter_{iteration:09d}"
            / "model_ema_bf16.pt"
        )

    @staticmethod
    def _bf16_student_state(state: dict[str, Any]) -> dict[str, Any]:
        exported: dict[str, Any] = {}
        for key, value in state.items():
            normalized_key = key
            if normalized_key.startswith("net_ema."):
                normalized_key = normalized_key.removeprefix("net_ema.")
            if not normalized_key.startswith("net."):
                normalized_key = f"net.{normalized_key}"
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu()
                if value.dtype == torch.float32:
                    value = value.bfloat16()
            exported[normalized_key] = value
        if not exported:
            raise RuntimeError("EMA export produced an empty student state dict")
        return exported

    def _export(self, model: Any, iteration: int) -> None:
        if not getattr(model.config.ema, "enabled", False) or not hasattr(model, "net_ema"):
            raise RuntimeError("Paper EMA export requires model.config.ema.enabled and model.net_ema")
        output = self._output_path(iteration)
        already_exists = output.is_file() if distributed.is_rank0() else False
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            backend = str(torch.distributed.get_backend()).lower()
            flag_device = (
                torch.device("cuda", torch.cuda.current_device())
                if "nccl" in backend
                else torch.device("cpu")
            )
            flag = torch.tensor(int(already_exists), device=flag_device, dtype=torch.int32)
            torch.distributed.broadcast(flag, src=0)
            already_exists = bool(flag.item())
        if already_exists:
            log.warning(f"Retaining existing EMA export during resume: {output}", rank0_only=True)
            self._last_exported_iteration = iteration
            distributed.barrier()
            return

        full_state = get_model_state_dict(
            model.net_ema,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if distributed.is_rank0():
            output.parent.mkdir(parents=True, exist_ok=True)
            exported = self._bf16_student_state(full_state)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
            )
            os.close(descriptor)
            temporary = Path(temporary_name)
            try:
                torch.save(exported, temporary)
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
            log.critical(
                f"Saved optimizer-free bf16 EMA export at iteration {iteration}: {output}",
                rank0_only=True,
            )
        self._last_exported_iteration = iteration
        distributed.barrier()

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del data_batch, output_batch, loss
        if iteration > 0 and iteration % self.every_n == 0:
            self._export(model, iteration)

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        if self.export_at_train_end and self._last_exported_iteration != iteration:
            self._export(model, iteration)
