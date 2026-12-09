# Copyright 2025 The RLinf Authors.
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

"""MetaWorld DMD2 distilled LightVAE world-model adapter."""

from __future__ import annotations

import contextlib
import logging
import os
import pickle
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from pkgutil import extend_path
from typing import Any

import numpy as np
import torch
from PIL import Image

from wm4vla_rlinf.adapters.posttrain_acceleration import (
    PostTrainAccelerationConfig,
    PostTrainAccelerationRuntime,
    install_posttrain_acceleration,
)

logger = logging.getLogger(__name__)

_DISTILL_CONFIG_FILE = "cosmos_predict2/_src/interactive/configs/registry_predict2p5.py"
_DEFAULT_EXPERIMENT_NAME = "dmd2_trigflow_distill_wm_metaworld_mt50_256"
_DREAMDOJO_EXPERIMENT_NAME = (
    "dmd2_trigflow_distill_dreamdojo_metaworld_mt50_256"
)
_METAWORLD_ROOT = Path(__file__).resolve().parents[5]
_DEFAULT_DATA_ROOT = str(_METAWORLD_ROOT / "data" / "lerobot" / "metaworld_mt50")
_DEFAULT_LIGHTVAE_PTH = str(
    _METAWORLD_ROOT / "checkpoints" / "lightvae_metaworld.safetensors"
)
_DEFAULT_LIGHTX2V_ROOT = str(_METAWORLD_ROOT / "LightX2V")

_NUM_LATENT_COND = 1
_NUM_VIDEO_FRAMES = 5
_PRED_FRAME_IDX = 1
_T5_EMB_LEN = 512
_T5_EMB_DIM = 1024
_DREAMDOJO_CR1_EMB_DIM = 100352
_DREAMDOJO_ACTION_TOKEN_COUNT = 4
_DREAMDOJO_UNION_ACTION_DIM = 384
_DREAMDOJO_ACTION_SLOT_COUNT = 6
_DREAMDOJO_ACTION_SLOT_DIM = 5
_DREAMDOJO_RESERVED_ACTION_START = 169
_DREAMDOJO_ODD_SLOT_OFFSET = (
    _DREAMDOJO_RESERVED_ACTION_START + _DREAMDOJO_ACTION_SLOT_DIM
)
_DREAMDOJO_PACKED_ACTION_END = (
    _DREAMDOJO_ODD_SLOT_OFFSET + _DREAMDOJO_ACTION_SLOT_DIM
)
_MASKED_T5_CONDITIONING = "wm4vla_masked_t5_v1"
_DREAMDOJO_CR1_UNION_CONDITIONING = "dreamdojo_cr1_union_v1"
_CONDITIONING_CONTRACTS = {
    _MASKED_T5_CONDITIONING,
    _DREAMDOJO_CR1_UNION_CONDITIONING,
}
_BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR


def _format_timing_fields(**fields: object) -> str:
    parts = []
    for key, value in fields.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.2f}")
        else:
            parts.append(f"{key}={value}")
    return " ".join(parts)


def _log_timing(event: str, **fields: object) -> None:
    logger.info("[timing] event=%s %s", event, _format_timing_fields(**fields))


def _resolve_distill_root(distill_wm_root: str | os.PathLike[str] | None) -> Path:
    if distill_wm_root:
        return Path(distill_wm_root).expanduser().resolve()

    env_value = os.environ.get("DISTILL_WM_ROOT")
    if env_value:
        return Path(env_value).expanduser().resolve()

    current = Path(__file__).resolve()
    candidates = ("cosmos-predict2.5",)
    for parent in current.parents:
        for candidate in candidates:
            path = parent / candidate
            if path.exists():
                return path.resolve()

    return Path("cosmos-predict2.5").resolve()


def _refresh_namespace_package(package_name: str, distill_root: Path) -> None:
    module = sys.modules.get(package_name)
    if module is None:
        return

    package_path = getattr(module, "__path__", None)
    if package_path is None:
        return

    module.__path__ = extend_path(package_path, package_name)
    local_path = distill_root.joinpath(*package_name.split("."))
    if local_path.exists() and str(local_path) not in module.__path__:
        module.__path__.append(str(local_path))


def _ensure_distill_repo_on_syspath(distill_root: Path) -> Path:
    if not distill_root.exists():
        raise FileNotFoundError(f"Distilled WM repo root not found: {distill_root}")

    if str(distill_root) not in sys.path:
        sys.path.insert(0, str(distill_root))
    _refresh_namespace_package("wm4vla", distill_root)
    _refresh_namespace_package("wm4vla.configs", distill_root)
    return distill_root


def _normalize_delay_scalar(delay: int, max_delay: int) -> np.ndarray:
    if max_delay <= 1:
        raise ValueError(f"max_delay must be > 1, got {max_delay}")
    if delay < 1 or delay > max_delay:
        raise ValueError(f"delay must be in [1, {max_delay}], got {delay}")
    return np.asarray([(delay - 1) / (max_delay - 1)], dtype=np.float32)


def _pack_masked_action_sequence(
    actions: np.ndarray,
    delay: int,
    chunk_len: int,
) -> np.ndarray:
    if delay < 0 or delay > chunk_len:
        raise ValueError(f"delay must be in [0, {chunk_len}], got {delay}")

    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions[None, :]
    if actions.ndim != 2:
        raise ValueError(
            f"actions must have shape [N, action_dim], got {actions.shape}"
        )
    if actions.shape[0] < delay:
        raise ValueError(f"expected at least {delay} actions, got {actions.shape[0]}")

    action_dim = int(actions.shape[1])
    packed = np.zeros((chunk_len, action_dim + 1), dtype=np.float32)
    if delay > 0:
        packed[:delay, :action_dim] = actions[:delay]
        packed[:delay, action_dim] = 1.0
    return packed


def _coerce_action_rows(action: np.ndarray, delay: int, action_dim: int) -> np.ndarray:
    actions = np.asarray(action, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions[None, :]
    if actions.ndim != 2:
        raise ValueError(
            f"action must have shape [action_dim] or [delay, action_dim], got {actions.shape}"
        )
    if actions.shape[1] != action_dim:
        raise ValueError(f"expected action_dim={action_dim}, got {actions.shape[1]}")
    if actions.shape[0] < delay:
        raise ValueError(f"expected at least {delay} actions, got {actions.shape[0]}")
    return actions[:delay]


def _build_action_inputs(
    action: np.ndarray,
    delay: int,
    action_dim: int,
    max_delay: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    action_rows = _coerce_action_rows(action=action, delay=delay, action_dim=action_dim)
    packed = _pack_masked_action_sequence(
        actions=action_rows,
        delay=delay,
        chunk_len=max_delay,
    )
    delay_scalar = _normalize_delay_scalar(delay=delay, max_delay=max_delay)
    action_tensor = (
        torch.from_numpy(packed).float().unsqueeze(0).repeat(batch_size, 1, 1)
    )
    delay_tensor = (
        torch.from_numpy(delay_scalar).float().unsqueeze(0).repeat(batch_size, 1)
    )
    return action_tensor, delay_tensor


def _pack_dreamdojo_union_action(action_slots: torch.Tensor) -> torch.Tensor:
    """Pack ``[B, 6, 5]`` masked MetaWorld slots into DreamDojo union actions."""

    expected_shape = (
        _DREAMDOJO_ACTION_SLOT_COUNT,
        _DREAMDOJO_ACTION_SLOT_DIM,
    )
    if action_slots.ndim != 3 or tuple(action_slots.shape[1:]) != expected_shape:
        raise ValueError(
            "DreamDojo action slots must have shape "
            f"[B, {expected_shape[0]}, {expected_shape[1]}], "
            f"got {tuple(action_slots.shape)}"
        )
    if not torch.is_floating_point(action_slots):
        raise TypeError(
            f"DreamDojo action slots must use a floating dtype, got {action_slots.dtype}"
        )
    if not torch.isfinite(action_slots).all():
        raise ValueError("DreamDojo action slots must contain only finite values")

    paired = action_slots.reshape(
        action_slots.shape[0],
        _DREAMDOJO_ACTION_SLOT_COUNT // 2,
        2,
        _DREAMDOJO_ACTION_SLOT_DIM,
    )
    packed = torch.zeros(
        (
            action_slots.shape[0],
            _DREAMDOJO_ACTION_TOKEN_COUNT,
            _DREAMDOJO_UNION_ACTION_DIM,
        ),
        dtype=action_slots.dtype,
        device=action_slots.device,
    )
    packed[
        ...,
        : _DREAMDOJO_ACTION_SLOT_COUNT // 2,
        _DREAMDOJO_RESERVED_ACTION_START:_DREAMDOJO_ODD_SLOT_OFFSET,
    ] = paired[..., 0, :]
    packed[
        ...,
        : _DREAMDOJO_ACTION_SLOT_COUNT // 2,
        _DREAMDOJO_ODD_SLOT_OFFSET:_DREAMDOJO_PACKED_ACTION_END,
    ] = paired[..., 1, :]
    return packed


def _to_uint8_hwc(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected RGB image with shape [H,W,3], got {array.shape}")
    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)
    if np.issubdtype(array.dtype, np.floating) and array.size and array.max() <= 1.0:
        array = array * 255.0
    return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))


def _resize_image(image: np.ndarray, image_size: int) -> np.ndarray:
    height, width = image.shape[:2]
    if height == image_size and width == image_size:
        return np.ascontiguousarray(image)
    pil = Image.fromarray(image)
    return np.asarray(pil.resize((image_size, image_size), _BILINEAR), dtype=np.uint8)


def _resize_to_shape(image: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_hw
    height, width = image.shape[:2]
    if height == target_h and width == target_w:
        return np.ascontiguousarray(image)
    pil = Image.fromarray(image)
    return np.asarray(pil.resize((target_w, target_h), _BILINEAR), dtype=np.uint8)


def _build_input_video(image_t: np.ndarray) -> torch.Tensor:
    height, width = image_t.shape[:2]
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    frames = np.stack([image_t, blank, blank, blank, blank], axis=0)
    return torch.from_numpy(frames[None]).permute(0, 4, 1, 2, 3).contiguous()


def _tensor_frame_to_uint8(frame: torch.Tensor) -> np.ndarray:
    image = ((frame.float() + 1.0) / 2.0).clamp(0, 1)
    image = (image * 255.0).round().to(torch.uint8)
    return image.permute(1, 2, 0).cpu().numpy()


def _build_data_batch(
    video: torch.Tensor,
    t5_emb: torch.Tensor,
    action: torch.Tensor,
    delay_scalar: torch.Tensor,
    fps: float,
    device: torch.device,
) -> dict[str, torch.Tensor | str | int]:
    batch_size, _, _, height, width = video.shape
    data_batch: dict[str, torch.Tensor | str | int] = {
        "dataset_name": "video_data",
        "video": video.to(device),
        "fps": torch.full(
            (batch_size,), float(fps), dtype=torch.float32, device=device
        ),
        "padding_mask": torch.zeros(batch_size, 1, height, width, device=device),
        "image_size": torch.full(
            (batch_size, 4), float(height), dtype=torch.float32, device=device
        ),
        "num_frames": _NUM_VIDEO_FRAMES,
        "num_conditional_frames": _NUM_LATENT_COND,
        "t5_text_embeddings": t5_emb.to(device),
        "action": action.to(device),
        "delay_scalar": delay_scalar.to(device),
    }
    for key, value in list(data_batch.items()):
        if isinstance(value, torch.Tensor) and torch.is_floating_point(value):
            data_batch[key] = value.to(device=device, dtype=torch.bfloat16)
    return data_batch


def _unwrap_model_state_dict(state_dict: Mapping[str, object]) -> dict[str, object]:
    model_state = state_dict.get("model")
    if isinstance(model_state, Mapping):
        return dict(model_state)
    return dict(state_dict)


def _load_pt_state_dict(path: Path) -> dict[str, object]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _extract_eval_ready_state_dict(
    state_dict: Mapping[str, object],
    *,
    use_ema: bool,
) -> dict[str, object]:
    flat_state_dict = _unwrap_model_state_dict(state_dict)
    prefix = "net_ema." if use_ema else "net."
    extracted = {
        key.replace(prefix, "net.", 1): value
        for key, value in flat_state_dict.items()
        if key.startswith(prefix)
    }
    if extracted:
        return extracted

    net_state = {
        key: value for key, value in flat_state_dict.items() if key.startswith("net.")
    }
    if net_state:
        return net_state

    if use_ema:
        raise ValueError("Distilled checkpoint does not contain EMA student weights")
    raise ValueError("Distilled checkpoint does not contain student weights")


def _cast_fp32_to_bf16(state_dict: dict[str, object]) -> dict[str, object]:
    casted: dict[str, object] = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor) and value.dtype == torch.float32:
            value = value.to(dtype=torch.bfloat16)
        casted[key] = value
    return casted


def _is_dtensor(value: object) -> bool:
    cls = value.__class__
    return cls.__name__ == "DTensor" and cls.__module__.startswith(
        "torch.distributed.tensor"
    )


def _contains_dtensor(state_dict: Mapping[str, object]) -> bool:
    return any(_is_dtensor(value) for value in state_dict.values())


def _resolve_export_parent(checkpoint_path: Path) -> Path:
    if (checkpoint_path / "model").is_dir():
        return checkpoint_path
    if checkpoint_path.name == "model":
        return checkpoint_path.parent
    return checkpoint_path


def _find_existing_eval_checkpoint(
    export_parent: Path, *, use_ema: bool
) -> Path | None:
    if use_ema:
        candidates = (
            export_parent / "model_ema_bf16.pt",
            export_parent / "model_ema_fp32.pt",
            export_parent / "eval_exports" / "model_ema_bf16.pt",
            export_parent / "eval_exports" / "model_ema_fp32.pt",
        )
    else:
        candidates = (export_parent / "eval_exports" / "model.pt",)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _resolve_source_pt_checkpoint(checkpoint_path: Path) -> tuple[Path, Path]:
    if not checkpoint_path.is_dir():
        return checkpoint_path, checkpoint_path.parent / "eval_exports"

    try:
        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Distilled WM evaluation needs torch.distributed.checkpoint to export "
            "directory checkpoints. Install a PyTorch build that includes it, or "
            "pass an already exported .pt checkpoint."
        ) from exc

    export_parent = _resolve_export_parent(checkpoint_path)
    distcp_dir = (
        checkpoint_path / "model"
        if (checkpoint_path / "model").is_dir()
        else checkpoint_path
    )
    pt_path = export_parent / "model.pt"
    if not pt_path.exists():
        logger.info("Exporting distcp checkpoint %s to %s", distcp_dir, pt_path)
        dcp_to_torch_save(distcp_dir, pt_path)
    return pt_path, export_parent / "eval_exports"


def _export_eval_checkpoint(checkpoint_path: str, *, use_ema: bool = True) -> Path:
    source_path = Path(checkpoint_path)
    if source_path.is_dir():
        export_parent = _resolve_export_parent(source_path)
        existing_eval_checkpoint = _find_existing_eval_checkpoint(
            export_parent,
            use_ema=use_ema,
        )
        if existing_eval_checkpoint is not None:
            logger.info(
                "Reusing distilled eval checkpoint %s", existing_eval_checkpoint
            )
            return existing_eval_checkpoint

    pt_path, export_dir = _resolve_source_pt_checkpoint(source_path)
    state_dict = _load_pt_state_dict(pt_path)
    flat_state_dict = _unwrap_model_state_dict(state_dict)

    has_direct_net_weights = any(
        key.startswith("net.") for key in flat_state_dict
    ) and not any(key.startswith("net_ema.") for key in flat_state_dict)
    if pt_path == source_path and has_direct_net_weights:
        return pt_path

    export_dir.mkdir(parents=True, exist_ok=True)
    export_name = "model_ema_bf16.pt" if use_ema else "model.pt"
    export_path = export_dir / export_name
    if export_path.exists():
        return export_path

    logger.info("Exporting distilled eval checkpoint to %s", export_path)
    eval_state_dict = _extract_eval_ready_state_dict(state_dict, use_ema=use_ema)
    if _contains_dtensor(eval_state_dict):
        raise ValueError(
            f"Checkpoint {source_path} stores rank-local DTensor shards and cannot "
            "be exported for offline evaluation. Use a DCP iter_xxxxxxxxx directory "
            "or export an eval checkpoint first."
        )
    if use_ema and "bf16" in export_path.name:
        eval_state_dict = _cast_fp32_to_bf16(eval_state_dict)
    torch.save(eval_state_dict, export_path)
    return export_path


def _build_lightvae_experiment_opts(
    lightvae_pth: str,
    lightx2v_root: str,
    use_batched_vae: bool,
    extra_experiment_opts: Sequence[str] | None = None,
) -> list[str]:
    opts = [
        "tokenizer=wan2pt1_lightvae_tokenizer",
        f"+model.config.tokenizer.vae_pth={lightvae_pth}",
        f"model.config.tokenizer.use_batched_vae={str(use_batched_vae).lower()}",
    ]
    if lightx2v_root:
        opts.append(f"+model.config.tokenizer.lightx2v_root={lightx2v_root}")
    opts.extend(extra_experiment_opts or [])
    return opts


def _build_metaworld_model_contract_opts(
    *,
    action_dim: int,
    max_delay: int,
) -> list[str]:
    """Pin checkpoint-shape options independently of training-config defaults."""

    if action_dim <= 0:
        raise ValueError(f"action_dim must be positive, got {action_dim}")
    if max_delay <= 1:
        raise ValueError(f"max_delay must be greater than one, got {max_delay}")
    # Each action slot is [raw action, valid-action mask].  The upstream
    # MetaWorld training range can evolve (for example, 1..6), while an older
    # deployment checkpoint can still have an eight-slot position embedding.
    # Make the adapter parameters authoritative so the checkpoint architecture
    # cannot silently inherit a same-named experiment's newer shape.
    return [
        f"++model.config.net.action_dim={action_dim + 1}",
        f"++model.config.net.num_action_per_chunk={max_delay}",
    ]


def _validate_metaworld_action_contract(
    model: Any,
    *,
    action_dim: int,
    max_delay: int,
) -> None:
    """Reject a loaded or injected model whose action prefix shape can drift."""

    observed = (
        int(getattr(model.net, "_action_slot_dim", -1)),
        int(getattr(model.net, "_num_action_slots", -1)),
    )
    expected = (action_dim + 1, max_delay)
    if observed != expected:
        raise RuntimeError(
            f"Loaded MetaWorld action contract mismatch: expected {expected}, got {observed}"
        )


def _normalize_t5_cache_entry(
    prompt: str,
    value: object,
    *,
    strict: bool,
) -> torch.Tensor:
    """Convert one cached embedding and enforce the serving shape when strict."""

    embedding = torch.as_tensor(value, dtype=torch.float32)
    if not strict:
        return embedding
    if embedding.ndim == 2 and tuple(embedding.shape) == (
        _T5_EMB_LEN,
        _T5_EMB_DIM,
    ):
        embedding = embedding.unsqueeze(0)
    if tuple(embedding.shape) != (1, _T5_EMB_LEN, _T5_EMB_DIM):
        raise ValueError(
            f"T5 embedding for {prompt!r} must have shape "
            f"[1, {_T5_EMB_LEN}, {_T5_EMB_DIM}], got {tuple(embedding.shape)}"
        )
    if not bool(torch.isfinite(embedding).all().item()):
        raise ValueError(f"T5 embedding for {prompt!r} contains NaN or Inf")
    return embedding


def _clear_cosmos_omegaconf_resolvers() -> None:
    """Avoid duplicate OmegaConf resolver registration during Cosmos imports."""

    try:
        from omegaconf import OmegaConf
    except ImportError:
        return

    for name in ("add", "subtract"):
        if OmegaConf.has_resolver(name):
            OmegaConf.clear_resolver(name)


class MetaWorldDistilledLightVAEWorldModel:
    """DMD2-distilled LightVAE adapter for RLinf MetaWorld delayed replanning."""

    def __init__(
        self,
        checkpoint_path: str,
        experiment_name: str = _DEFAULT_EXPERIMENT_NAME,
        distill_wm_root: str | None = None,
        lightvae_pth: str | None = None,
        lightx2v_root: str | None = None,
        t5_emb_path: str | None = None,
        data_root: str | None = None,
        image_size: int | str = 256,
        fps: float | str = 80.0,
        action_dim: int | str = 4,
        max_delay: int | str = 8,
        num_steps: int | str = 1,
        use_batched_vae: bool | str = True,
        extra_experiment_opts: Sequence[str] | None = None,
        posttrain_acceleration: Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        require_cuda: bool = True,
        model: Any | None = None,
        *,
        conditioning_contract: str = _MASKED_T5_CONDITIONING,
        dreamdojo_cr1_emb_path: str | None = None,
    ):
        init_start = time.perf_counter()
        self._distill_wm_root = _ensure_distill_repo_on_syspath(
            _resolve_distill_root(distill_wm_root)
        )
        self._checkpoint_path = str(checkpoint_path)
        self._experiment_name = str(experiment_name)
        self._lightvae_pth = str(
            lightvae_pth or os.environ.get("LIGHTVAE_PTH", _DEFAULT_LIGHTVAE_PTH)
        )
        self._lightx2v_root = str(
            lightx2v_root or os.environ.get("LIGHTX2V_ROOT", _DEFAULT_LIGHTX2V_ROOT)
        )
        self._data_root = str(
            data_root or os.environ.get("METAWORLD_DATA_ROOT", _DEFAULT_DATA_ROOT)
        )
        self._image_size = int(image_size)
        self._fps = float(fps)
        self._action_dim = int(action_dim)
        self._max_delay = int(max_delay)
        self._num_steps = int(num_steps)
        self._use_batched_vae = _to_bool(use_batched_vae)
        self._acceleration_config = PostTrainAccelerationConfig.from_mapping(
            posttrain_acceleration
        )
        if self._acceleration_config.single_step_fastpath and (
            self._acceleration_config.enabled and self._num_steps != 1
        ):
            raise ValueError(
                f"single_step_fastpath requires num_steps=1, got {self._num_steps}"
            )
        self._debug_timing = self._acceleration_config.debug_timing
        self._inference_lock = threading.Lock()
        self._conditioning_contract = str(conditioning_contract)
        if self._conditioning_contract not in _CONDITIONING_CONTRACTS:
            raise ValueError(
                "conditioning_contract must be one of "
                f"{sorted(_CONDITIONING_CONTRACTS)}, "
                f"got {self._conditioning_contract!r}"
            )
        if self._conditioning_contract == _DREAMDOJO_CR1_UNION_CONDITIONING:
            if (self._action_dim, self._max_delay) != (4, 6):
                raise ValueError(
                    "DreamDojo MetaWorld inference requires "
                    f"(action_dim, max_delay)=(4, 6), got "
                    f"{(self._action_dim, self._max_delay)}"
                )
            self._dreamdojo_cr1_embedding = (
                self._load_dreamdojo_cr1_embedding(dreamdojo_cr1_emb_path)
            )
            self._t5_cache: dict[str, torch.Tensor] = {}
        else:
            if dreamdojo_cr1_emb_path is not None:
                raise ValueError(
                    "dreamdojo_cr1_emb_path requires "
                    f"conditioning_contract={_DREAMDOJO_CR1_UNION_CONDITIONING!r}"
                )
            self._dreamdojo_cr1_embedding = None
            self._t5_cache = self._load_t5_cache(t5_emb_path)
        self._device = torch.device(
            device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        if self._device.type == "cuda" and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())

        if require_cuda and not torch.cuda.is_available():
            raise RuntimeError(
                "MetaWorld distilled LightVAE WM inference requires CUDA."
            )
        if require_cuda and self._device.type != "cuda":
            raise ValueError(
                f"MetaWorld distilled LightVAE WM inference requires a CUDA device, got {self._device}"
            )
        if self._device.type == "cuda":
            torch.cuda.set_device(self._device)

        if (
            self._conditioning_contract != _DREAMDOJO_CR1_UNION_CONDITIONING
            and self._acceleration_config.enabled
            and self._acceleration_config.strict_t5_embeddings
            and not self._t5_cache
        ):
            raise FileNotFoundError(
                "strict_t5_embeddings requires a non-empty MetaWorld T5 cache"
            )
        self._model = (
            model
            if model is not None
            else self._load_distilled_model(extra_experiment_opts=extra_experiment_opts)
        )
        _validate_metaworld_action_contract(
            self._model,
            action_dim=self._action_dim,
            max_delay=self._max_delay,
        )
        fixed_t5_embedding = None
        if self._acceleration_config.precompute_t5_prefix_kv:
            fixed_t5_embedding = self._get_t5_embeddings(
                self._acceleration_config.fixed_t5_prompt or ""
            )
        self._acceleration: PostTrainAccelerationRuntime = (
            install_posttrain_acceleration(
                self._model,
                self._acceleration_config,
                batch_size=1,
                image_size=self._image_size,
                pixel_frames=_NUM_VIDEO_FRAMES,
                fps=self._fps,
                fixed_t5_embedding=fixed_t5_embedding,
            )
        )
        self._warmup_acceleration()
        if self._debug_timing:
            _log_timing(
                "metaworld_wm_init_total",
                checkpoint_path=self._checkpoint_path,
                experiment=self._experiment_name,
                image_size=self._image_size,
                max_delay=self._max_delay,
                num_steps=self._num_steps,
                total_ms=(time.perf_counter() - init_start) * 1000.0,
            )

    @staticmethod
    def _load_dreamdojo_cr1_embedding(
        cr1_emb_path: str | None,
    ) -> torch.Tensor:
        path_value = cr1_emb_path or os.environ.get("DREAMDOJO_CR1_EMB_PATH")
        if not path_value:
            raise ValueError(
                "DreamDojo inference requires dreamdojo_cr1_emb_path or "
                "DREAMDOJO_CR1_EMB_PATH"
            )
        path = Path(path_value)
        if not path.is_file():
            raise FileNotFoundError(f"DreamDojo CR1 embedding not found: {path}")
        try:
            embedding = torch.load(
                path,
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
        except TypeError:
            embedding = torch.load(path, map_location="cpu")
        if not isinstance(embedding, torch.Tensor):
            raise TypeError(
                "DreamDojo CR1 asset must contain one tensor, "
                f"got {type(embedding)}"
            )
        expected_shape = (1, _T5_EMB_LEN, _DREAMDOJO_CR1_EMB_DIM)
        if tuple(embedding.shape) != expected_shape:
            raise ValueError(
                f"DreamDojo CR1 embedding must have shape {expected_shape}, "
                f"got {tuple(embedding.shape)}"
            )
        if embedding.dtype != torch.bfloat16:
            raise TypeError(
                "DreamDojo CR1 embedding must be bfloat16, "
                f"got {embedding.dtype}"
            )
        if not torch.isfinite(embedding).all():
            raise ValueError("DreamDojo CR1 embedding must contain only finite values")
        logger.info("Loaded DreamDojo CR1 empty-string embedding from %s", path)
        return embedding

    def _load_t5_cache(self, t5_emb_path: str | None) -> dict[str, torch.Tensor]:
        if t5_emb_path == "":
            logger.warning("T5 embedding path is empty; using zero embeddings.")
            return {}

        path: Path | None = None
        if t5_emb_path:
            path = Path(t5_emb_path)
        elif os.environ.get("METAWORLD_T5_EMB_PATH"):
            path = Path(os.environ["METAWORLD_T5_EMB_PATH"])
        elif self._data_root:
            path = Path(self._data_root) / "meta" / "t5_embeddings.pkl"

        if path is None or not path.exists():
            logger.warning("MetaWorld T5 embeddings not found; using zero embeddings.")
            return {}

        with path.open("rb") as handle:
            embeddings = pickle.load(handle)
        cache = {
            str(key): _normalize_t5_cache_entry(
                str(key),
                value,
                strict=(
                    self._acceleration_config.enabled
                    and self._acceleration_config.strict_t5_embeddings
                ),
            )
            for key, value in embeddings.items()
        }
        logger.info("Loaded %s MetaWorld T5 embeddings from %s", len(cache), path)
        return cache

    def _load_distilled_model(
        self,
        extra_experiment_opts: Sequence[str] | None,
    ) -> Any:
        _clear_cosmos_omegaconf_resolvers()
        try:
            from cosmos_predict2._src.interactive.utils.model_loader import (
                load_model_from_checkpoint,
            )
        except RuntimeError as exc:
            if "CUDA extra not installed" not in str(exc):
                raise
            raise RuntimeError(
                "Distilled DMD2 eval requires `cosmos_predict2` with its CUDA extra "
                "in the current Python environment. Activate the distilled eval venv "
                f"and run `cd {self._distill_wm_root} && uv sync --active --extra cu130`."
            ) from exc

        effective_experiment_opts = list(extra_experiment_opts or [])
        effective_experiment_opts.extend(
            _build_metaworld_model_contract_opts(
                action_dim=self._action_dim,
                max_delay=self._max_delay,
            )
        )
        effective_experiment_opts.extend(self._acceleration_config.experiment_opts())
        experiment_opts = _build_lightvae_experiment_opts(
            lightvae_pth=self._lightvae_pth,
            lightx2v_root=self._lightx2v_root,
            use_batched_vae=self._use_batched_vae,
            extra_experiment_opts=effective_experiment_opts,
        )

        export_start = time.perf_counter()
        eval_checkpoint_path = _export_eval_checkpoint(
            self._checkpoint_path,
            use_ema=True,
        )
        export_ms = (time.perf_counter() - export_start) * 1000.0

        load_start = time.perf_counter()
        model, _ = load_model_from_checkpoint(
            experiment_name=self._experiment_name,
            s3_checkpoint_dir=str(eval_checkpoint_path),
            config_file=_DISTILL_CONFIG_FILE,
            load_ema_to_reg=True,
            skip_teacher_init=True,
            experiment_opts=experiment_opts,
        )
        model.eval()
        if hasattr(model, "to"):
            model = model.to(self._device)
        if self._device.type == "cuda" and hasattr(model, "tensor_kwargs"):
            model.tensor_kwargs["device"] = self._device
        if hasattr(model, "net_fake_score") and model.net_fake_score is not None:
            del model.net_fake_score
            model.net_fake_score = None
        if hasattr(model, "net_teacher") and model.net_teacher is not None:
            del model.net_teacher
            model.net_teacher = None
        if self._device.type == "cuda":
            with contextlib.suppress(RuntimeError):
                torch.cuda.empty_cache()

        if self._debug_timing:
            _log_timing(
                "metaworld_wm_load_model",
                checkpoint_path=self._checkpoint_path,
                eval_checkpoint_path=eval_checkpoint_path,
                experiment=self._experiment_name,
                export_ms=export_ms,
                load_ms=(time.perf_counter() - load_start) * 1000.0,
            )
        return model

    def _sync_cuda(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

    def _now(self) -> float:
        if self._debug_timing:
            self._sync_cuda()
        return time.perf_counter()

    def _get_t5_embeddings(self, task_description: str) -> torch.Tensor:
        if self._dreamdojo_cr1_embedding is not None:
            return self._dreamdojo_cr1_embedding.to(
                device=self._device,
                dtype=torch.bfloat16,
            )

        cached = self._t5_cache.get(task_description)
        if cached is None:
            if (
                self._acceleration_config.enabled
                and self._acceleration_config.strict_t5_embeddings
            ):
                raise KeyError(
                    f"No cached T5 embedding for task prompt {task_description!r}"
                )
            return torch.zeros(
                1,
                _T5_EMB_LEN,
                _T5_EMB_DIM,
                dtype=torch.float32,
                device=self._device,
            )

        if cached.dim() == 2:
            cached = cached.unsqueeze(0)
        elif cached.dim() == 3 and cached.shape[0] != 1:
            cached = cached[:1]
        return cached.to(device=self._device, dtype=torch.float32)

    def _warmup_acceleration(self) -> None:
        """Compile and run fast-path canaries before the worker starts serving."""

        requests = self._acceleration_config.warmup_requests
        if not self._acceleration_config.enabled or requests == 0:
            return
        if self._acceleration_config.fixed_t5_prompt:
            prompt = self._acceleration_config.fixed_t5_prompt
        else:
            prompt = next(iter(self._t5_cache), "")
        image = np.zeros(
            (self._image_size, self._image_size, 3),
            dtype=np.uint8,
        )
        action = np.zeros((1, self._action_dim), dtype=np.float32)
        started = time.perf_counter()
        for seed in range(requests):
            self.predict(
                image=image,
                action=action,
                d=1,
                task_description=prompt,
                seed=seed,
            )
        self._sync_cuda()
        logger.info(
            "Completed %s post-training acceleration warmup requests in %.2fs",
            requests,
            time.perf_counter() - started,
        )

    @torch.inference_mode()
    def predict(
        self,
        image: np.ndarray,
        action: np.ndarray,
        d: int,
        task_description: str = "",
        seed: int = 0,
    ) -> np.ndarray:
        with self._inference_lock:
            if self._device.type == "cuda":
                with torch.cuda.device(self._device):
                    return self._predict_locked(
                        image=image,
                        action=action,
                        d=d,
                        task_description=task_description,
                        seed=seed,
                    )
            return self._predict_locked(
                image=image,
                action=action,
                d=d,
                task_description=task_description,
                seed=seed,
            )

    def _predict_locked(
        self,
        image: np.ndarray,
        action: np.ndarray,
        d: int,
        task_description: str,
        seed: int,
    ) -> np.ndarray:
        """Run one serialized prediction for the stateful LightVAE decoder."""

        total_start = self._now()
        if not 1 <= d <= self._max_delay:
            raise ValueError(f"d must be in [1, {self._max_delay}], got {d}")

        image_hwc = _to_uint8_hwc(image)
        original_hw = image_hwc.shape[:2]

        input_start = self._now()
        wm_image = _resize_image(image_hwc, self._image_size)
        video_input = _build_input_video(wm_image)
        build_input_ms = (self._now() - input_start) * 1000.0

        action_start = self._now()
        action_tensor, delay_scalar = _build_action_inputs(
            action=action,
            delay=d,
            action_dim=self._action_dim,
            max_delay=self._max_delay,
            batch_size=1,
        )
        if self._conditioning_contract == _DREAMDOJO_CR1_UNION_CONDITIONING:
            action_tensor = _pack_dreamdojo_union_action(action_tensor)
        build_action_ms = (self._now() - action_start) * 1000.0

        t5_start = self._now()
        t5_embeddings = self._get_t5_embeddings(task_description)
        t5_embeddings = self._acceleration.prepare_t5_embeddings(
            task_description,
            t5_embeddings,
        )
        get_t5_ms = (self._now() - t5_start) * 1000.0

        batch_start = self._now()
        data_batch = _build_data_batch(
            video=video_input,
            t5_emb=t5_embeddings,
            action=action_tensor,
            delay_scalar=delay_scalar,
            fps=self._fps,
            device=self._device,
        )
        build_batch_ms = (self._now() - batch_start) * 1000.0

        sample_start = self._now()
        sample_kwargs = {
            "n_sample": 1,
            "seed": seed,
            "num_steps": self._num_steps,
            **self._acceleration.sample_kwargs,
        }
        latents = self._model.generate_samples_from_batch(
            data_batch,
            **sample_kwargs,
        )
        sample_ms = (self._now() - sample_start) * 1000.0

        decode_start = self._now()
        video_out = self._model.decode(latents)
        decode_ms = (self._now() - decode_start) * 1000.0

        convert_start = self._now()
        pred_image = _tensor_frame_to_uint8(video_out[0, :, _PRED_FRAME_IDX])
        pred_image = _resize_to_shape(pred_image, original_hw)
        convert_ms = (self._now() - convert_start) * 1000.0

        if self._debug_timing:
            _log_timing(
                "metaworld_wm_predict",
                delay=d,
                num_steps=self._num_steps,
                input_h=original_hw[0],
                input_w=original_hw[1],
                wm_image_size=self._image_size,
                build_input_ms=build_input_ms,
                build_action_ms=build_action_ms,
                get_t5_ms=get_t5_ms,
                build_batch_ms=build_batch_ms,
                sample_ms=sample_ms,
                decode_ms=decode_ms,
                convert_ms=convert_ms,
                total_ms=(self._now() - total_start) * 1000.0,
            )
        return pred_image

    def predict_for_eval(
        self,
        image: np.ndarray,
        action: np.ndarray,
        inference_delay: int,
        task_description: str = "",
        seed: int = 0,
    ) -> np.ndarray:
        if inference_delay < 1:
            raise ValueError(
                "For D=0, skip the WM and use the real observation directly."
            )
        return self.predict(
            image=image,
            action=action,
            d=int(inference_delay),
            task_description=task_description,
            seed=seed,
        )


class MetaWorldDreamDojoDistilledLightVAEWorldModel(
    MetaWorldDistilledLightVAEWorldModel
):
    """DreamDojo 6-slot/CR1 specialization of the distilled MetaWorld adapter."""

    def __init__(
        self,
        checkpoint_path: str,
        experiment_name: str = _DREAMDOJO_EXPERIMENT_NAME,
        action_dim: int | str = 4,
        max_delay: int | str = 6,
        dreamdojo_cr1_emb_path: str | None = None,
        **kwargs: Any,
    ):
        super().__init__(
            checkpoint_path=checkpoint_path,
            experiment_name=experiment_name,
            action_dim=action_dim,
            max_delay=max_delay,
            conditioning_contract=_DREAMDOJO_CR1_UNION_CONDITIONING,
            dreamdojo_cr1_emb_path=dreamdojo_cr1_emb_path,
            **kwargs,
        )


def _to_bool(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


__all__ = [
    "MetaWorldDreamDojoDistilledLightVAEWorldModel",
    "MetaWorldDistilledLightVAEWorldModel",
]
