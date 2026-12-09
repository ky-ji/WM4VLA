"""Runtime verification and attestation of the paper numerical policy."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

import torch

from cosmos_predict2._src.imaginaire.utils import distributed, log
from cosmos_predict2._src.imaginaire.utils.callback import Callback


class NumericsContractCallback(Callback):
    """Fail before step one if the effective backend policy has drifted."""

    def __init__(
        self,
        *,
        stage: str,
        tf32: bool = True,
        cudnn_deterministic: bool = True,
        cudnn_benchmark: bool = False,
        deterministic_algorithms: bool = True,
        float32_matmul_precision: str = "high",
        cublas_workspace_config: str = ":4096:8",
    ) -> None:
        super().__init__()
        if stage not in {"teacher", "dmd2"}:
            raise ValueError(f"Unsupported numerics-contract stage: {stage!r}")
        if float32_matmul_precision not in {"highest", "high", "medium"}:
            raise ValueError(
                f"Invalid float32_matmul_precision: {float32_matmul_precision!r}"
            )
        self.stage = stage
        self.expected = {
            "tf32": bool(tf32),
            "cudnn_deterministic": bool(cudnn_deterministic),
            "cudnn_benchmark": bool(cudnn_benchmark),
            "deterministic_algorithms": bool(deterministic_algorithms),
            "float32_matmul_precision": float32_matmul_precision,
            "cublas_workspace_config": cublas_workspace_config,
        }

    @staticmethod
    def _actual_state() -> dict[str, Any]:
        return {
            "tf32": bool(
                torch.backends.cudnn.allow_tf32
                and torch.backends.cuda.matmul.allow_tf32
            ),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
            "deterministic_warn_only": bool(
                torch.is_deterministic_algorithms_warn_only_enabled()
            ),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        }

    @staticmethod
    def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            temporary = Path(handle.name)
        temporary.replace(path)

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        del model
        actual = self._actual_state()
        mismatches = {
            key: {"actual": actual.get(key), "expected": expected}
            for key, expected in self.expected.items()
            if actual.get(key) != expected
        }
        if actual["deterministic_warn_only"]:
            mismatches["deterministic_warn_only"] = {
                "actual": True,
                "expected": False,
            }
        if mismatches:
            raise RuntimeError(
                "Paper numerical-backend contract mismatch: "
                + json.dumps(mismatches, sort_keys=True)
            )

        if distributed.is_rank0():
            gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
            gpu_capability = list(
                torch.cuda.get_device_capability(torch.cuda.current_device())
            )
            report = {
                "schema_version": 1,
                "status": "runtime_validated",
                "stage": self.stage,
                "iteration_at_validation": iteration,
                "trainer_seed": int(self.config.trainer.seed),
                "trainer_max_iter": int(self.config.trainer.max_iter),
                "job_path": self.config.job.path,
                "actual": actual,
                "expected": self.expected,
                "runtime": {
                    "torch_version": torch.__version__,
                    "cuda_runtime": torch.version.cuda,
                    "cudnn_version": torch.backends.cudnn.version(),
                    "gpu_name": gpu_name,
                    "gpu_compute_capability": gpu_capability,
                    "world_size": (
                        torch.distributed.get_world_size()
                        if torch.distributed.is_available()
                        and torch.distributed.is_initialized()
                        else 1
                    ),
                },
            }
            output = Path(self.config.job.path_local) / "protocol" / "numerics_runtime.json"
            self._atomic_json(output, report)
            log.critical(
                f"Validated and recorded paper numerical backend: {output}",
                rank0_only=True,
            )
        distributed.barrier()
