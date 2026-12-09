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

"""Production installer for the distilled world-model acceleration pipeline."""

from __future__ import annotations

import hashlib
import logging
import math
import types
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import torch

logger = logging.getLogger(__name__)

_BOOL_FIELDS = {
    "enabled",
    "compile_fullgraph",
    "compile_dynamic",
    "compile_compatible_rmsnorm",
    "compile_compatible_rope",
    "precompute_rope_cos_sin",
    "disable_sac",
    "encode_conditional_prefix_only",
    "decode_first_prediction_only",
    "precompute_t5_prefix_kv",
    "single_step_fastpath",
    "verify_fastpaths",
    "strict_t5_embeddings",
    "debug_timing",
}
_COMPILE_MODES = {"none", "reduce-overhead"}
_VERIFIED_TOKEN_SHAPE = (2, 16, 16)
_VERIFIED_IMAGE_SIZE = 256
_VERIFIED_PIXEL_FRAMES = 5
_VERIFIED_FPS = 80.0
_VERIFIED_T5_SHAPE = (1, 512, 1024)


def _to_bool(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


@dataclass(frozen=True)
class PostTrainAccelerationConfig:
    """Explicit switches for the measured DMD2 post-training pipeline."""

    enabled: bool = False
    compile_net: str = "reduce-overhead"
    compile_fullgraph: bool = True
    compile_dynamic: bool = False
    compile_compatible_rmsnorm: bool = True
    compile_compatible_rope: bool = True
    precompute_rope_cos_sin: bool = True
    disable_sac: bool = True
    encode_conditional_prefix_only: bool = True
    decode_first_prediction_only: bool = True
    precompute_t5_prefix_kv: bool = False
    fixed_t5_prompt: str | None = None
    single_step_fastpath: bool = True
    warmup_requests: int = 0
    verify_fastpaths: bool = True
    strict_t5_embeddings: bool = True
    debug_timing: bool = False

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any] | None,
    ) -> "PostTrainAccelerationConfig":
        """Build a validated config and reject misspelled switches."""

        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise TypeError("posttrain_acceleration must be a mapping or null")

        known = {field.name for field in fields(cls)}
        unknown = sorted(set(value) - known)
        if unknown:
            raise ValueError(
                "Unknown posttrain_acceleration option(s): " + ", ".join(unknown)
            )

        parsed = dict(value)
        for key in _BOOL_FIELDS.intersection(parsed):
            parsed[key] = _to_bool(parsed[key])
        if "warmup_requests" in parsed:
            parsed["warmup_requests"] = int(parsed["warmup_requests"])
        if "compile_net" in parsed:
            parsed["compile_net"] = str(parsed["compile_net"])
        if parsed.get("fixed_t5_prompt") is not None:
            parsed["fixed_t5_prompt"] = str(parsed["fixed_t5_prompt"])

        config = cls(**parsed)
        config.validate()
        return config

    def validate(self) -> None:
        """Validate option dependencies before loading the multi-billion-param model."""

        if self.compile_net not in _COMPILE_MODES:
            raise ValueError(
                f"compile_net must be one of {sorted(_COMPILE_MODES)}, "
                f"got {self.compile_net!r}"
            )
        if self.warmup_requests < 0:
            raise ValueError("warmup_requests must be non-negative")
        if not self.enabled:
            return
        if self.compile_fullgraph and self.compile_net == "none":
            raise ValueError("compile_fullgraph requires compile_net != 'none'")
        if self.precompute_rope_cos_sin and not self.compile_compatible_rope:
            raise ValueError("precompute_rope_cos_sin requires compile_compatible_rope")
        if self.precompute_t5_prefix_kv and not self.fixed_t5_prompt:
            raise ValueError(
                "precompute_t5_prefix_kv requires a non-empty fixed_t5_prompt"
            )

    def experiment_opts(self) -> list[str]:
        """Return model-construction overrides that must precede checkpoint load."""

        if not self.enabled:
            return []
        opts = [
            "++model.config.inference_student_only=true",
            "++model.config.load_teacher_weights=false",
            "++model.config.fsdp_shard_size=1",
        ]
        if self.disable_sac:
            opts.append("++model.config.net.sac_config.mode=none")
        return opts


@dataclass
class PostTrainAccelerationRuntime:
    """Installed acceleration state shared by adapter requests."""

    config: PostTrainAccelerationConfig
    stats: dict[str, Any]
    fixed_t5_prompt: str | None = None
    fixed_projected_t5: torch.Tensor | None = None

    def prepare_t5_embeddings(
        self,
        prompt: str,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Return request embeddings after enforcing the fixed-prefix contract."""

        if self.fixed_projected_t5 is None:
            return embeddings
        if prompt != self.fixed_t5_prompt:
            raise ValueError(
                "The T5 K/V cache is fixed to prompt "
                f"{self.fixed_t5_prompt!r}; received {prompt!r}"
            )
        return self.fixed_projected_t5

    @property
    def sample_kwargs(self) -> dict[str, Any]:
        """Extra sampler arguments required by the optimized DMD2 endpoint."""

        if not self.config.enabled:
            return {}
        kwargs: dict[str, Any] = {"net_type": "student"}
        if self.config.single_step_fastpath:
            kwargs["single_step_fast_path"] = True
        return kwargs


def _tensor_sha256(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().contiguous().view(torch.uint8).cpu()
    return hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()


def _validate_fastpath_difference(
    name: str,
    difference: torch.Tensor,
    *,
    allowed_max_abs_diff: float,
) -> tuple[float, float]:
    """Validate a canary difference without allowing NaN or a failed retry."""

    if difference.numel() == 0 or not bool(torch.isfinite(difference).all().item()):
        raise RuntimeError(f"{name} canary produced a non-finite or empty difference")
    max_abs_diff = float(difference.max().item())
    mean_abs_diff = float(difference.mean().item())
    if max_abs_diff > allowed_max_abs_diff:
        raise RuntimeError(
            f"{name} canary failed: {max_abs_diff} > {allowed_max_abs_diff}"
        )
    return max_abs_diff, mean_abs_diff


def _replace_te_rmsnorm(module: torch.nn.Module) -> int:
    """Replace Transformer Engine RMSNorm with traceable PyTorch RMSNorm."""

    import transformer_engine.pytorch as te

    replacements = 0
    for name, child in list(module.named_children()):
        if isinstance(child, te.RMSNorm):
            if child.zero_centered_gamma:
                raise ValueError(
                    "Cannot replace zero-centered Transformer Engine RMSNorm"
                )
            replacement = torch.nn.RMSNorm(
                tuple(child.weight.shape),
                eps=child.eps,
                elementwise_affine=True,
                device=child.weight.device,
                dtype=child.weight.dtype,
            )
            replacement.weight = child.weight
            replacement.train(child.training)
            setattr(module, name, replacement)
            replacements += 1
        else:
            replacements += _replace_te_rmsnorm(child)
    return replacements


def _install_compile_compatible_rope() -> bool:
    """Install TE's traceable RoPE algebra once for the serving process."""

    import cosmos_predict2._src.predict2.networks.minimal_v4_dit as minimal_v4_dit

    current = minimal_v4_dit.apply_rotary_pos_emb
    if getattr(current, "_wm4vla_compile_compatible", False):
        return False
    original = current

    def compile_compatible_rope(
        tensor: torch.Tensor,
        freqs: torch.Tensor,
        tensor_format: str = "sbhd",
        fused: bool = True,
        cu_seqlens: torch.Tensor | None = None,
        cp_size: int = 1,
        cp_rank: int = 0,
    ) -> torch.Tensor:
        del fused
        if freqs.shape[-1] == 2 * tensor.shape[-1]:
            if tensor_format not in ("sbhd", "bshd"):
                raise ValueError(f"Static RoPE cache does not support {tensor_format=}")
            if cu_seqlens is not None or cp_size != 1 or cp_rank != 0:
                raise ValueError("Static RoPE requires CP=1 without cu_seqlens")
            sequence_length = (
                tensor.shape[1] if tensor_format == "bshd" else tensor.shape[0]
            )
            if sequence_length > freqs.shape[0]:
                raise ValueError(
                    f"RoPE sequence {sequence_length} exceeds cache {freqs.shape[0]}"
                )
            packed = freqs[:sequence_length]
            if tensor_format == "bshd":
                packed = packed.transpose(0, 1)
            cosine, sine = packed.chunk(2, dim=-1)
            cosine = cosine.to(tensor.dtype)
            sine = sine.to(tensor.dtype)
            rotary_dim = cosine.shape[-1]
            tensor_rotary = tensor[..., :rotary_dim]
            tensor_pass = tensor[..., rotary_dim:]
            first, second = tensor_rotary.view(
                *tensor_rotary.shape[:-1],
                2,
                rotary_dim // 2,
            ).unbind(-2)
            rotated = torch.cat((-second, first), dim=-1)
            tensor_rotary = tensor_rotary * cosine + rotated * sine
            return torch.cat((tensor_rotary, tensor_pass), dim=-1)
        return original(
            tensor,
            freqs,
            tensor_format=tensor_format,
            fused=False,
            cu_seqlens=cu_seqlens,
            cp_size=cp_size,
            cp_rank=cp_rank,
        )

    compile_compatible_rope._wm4vla_compile_compatible = True  # type: ignore[attr-defined]
    minimal_v4_dit.apply_rotary_pos_emb = compile_compatible_rope
    return True


@torch.no_grad()
def _install_static_rope(
    net: torch.nn.Module,
    *,
    token_shape: tuple[int, int, int],
    batch_size: int,
    fps: float,
) -> int:
    """Cache RoPE cos/sin for the verified fixed deployment shape."""

    pos_embedder = net.pos_embedder
    if pos_embedder._cp_group is not None:
        raise ValueError("Static RoPE requires context parallel size 1")
    embedded_shape = torch.Size((batch_size, *token_shape, int(net.model_channels)))
    fps_tensor = torch.full(
        (batch_size,),
        fps,
        device=pos_embedder.seq.device,
        dtype=torch.bfloat16,
    )
    freqs = pos_embedder.generate_embeddings(
        embedded_shape,
        fps=fps_tensor if pos_embedder.enable_fps_modulation else None,
    )
    packed = torch.cat((torch.cos(freqs), torch.sin(freqs)), dim=-1).contiguous()
    pos_embedder.register_buffer(
        "_wm4vla_inference_rope_cos_sin",
        packed,
        persistent=False,
    )

    def static_forward(
        instance: torch.nn.Module,
        x_b_t_h_w_c: torch.Tensor,
        fps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tuple(x_b_t_h_w_c.shape[1:4]) != token_shape:
            raise ValueError(
                f"Static RoPE expects token shape {token_shape}, "
                f"got {tuple(x_b_t_h_w_c.shape[1:4])}"
            )
        if x_b_t_h_w_c.shape[0] != batch_size:
            raise ValueError(
                f"Static RoPE expects batch {batch_size}, got {x_b_t_h_w_c.shape[0]}"
            )
        if instance.enable_fps_modulation and (
            fps is None or fps.shape != (batch_size,)
        ):
            raise ValueError(
                f"Static RoPE expects FPS shape {(batch_size,)}, "
                f"got {getattr(fps, 'shape', None)}"
            )
        return instance._wm4vla_inference_rope_cos_sin

    pos_embedder.forward = types.MethodType(static_forward, pos_embedder)
    return packed.numel() * packed.element_size()


def _derive_token_shape(
    model: Any,
    *,
    image_size: int,
    pixel_frames: int,
) -> tuple[int, int, int]:
    tokenizer = model.tokenizer
    net = model.net
    latent_frames = int(tokenizer.get_latent_num_frames(pixel_frames))
    spatial_compression = int(tokenizer.spatial_compression_factor)
    latent_spatial = image_size // spatial_compression
    patch_temporal = int(net.patch_temporal)
    patch_spatial = int(net.patch_spatial)
    if latent_frames % patch_temporal or latent_spatial % patch_spatial:
        raise ValueError("Latent shape is not divisible by the DiT patch shape")
    return (
        latent_frames // patch_temporal,
        latent_spatial // patch_spatial,
        latent_spatial // patch_spatial,
    )


def _validate_static_contract(
    model: Any,
    *,
    batch_size: int,
    image_size: int,
    pixel_frames: int,
    fps: float,
) -> tuple[int, int, int]:
    if batch_size != 1:
        raise ValueError(
            f"Verified acceleration profile requires batch 1, got {batch_size}"
        )
    if image_size != _VERIFIED_IMAGE_SIZE:
        raise ValueError(
            f"Verified acceleration profile requires image_size=256, got {image_size}"
        )
    if pixel_frames != _VERIFIED_PIXEL_FRAMES:
        raise ValueError(
            f"Verified acceleration profile requires five pixel frames, got {pixel_frames}"
        )
    if not math.isclose(fps, _VERIFIED_FPS, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"Verified acceleration profile requires FPS 80, got {fps}")
    token_shape = _derive_token_shape(
        model,
        image_size=image_size,
        pixel_frames=pixel_frames,
    )
    if token_shape != _VERIFIED_TOKEN_SHAPE:
        raise ValueError(
            f"Verified acceleration profile requires token shape "
            f"{_VERIFIED_TOKEN_SHAPE}, got {token_shape}"
        )
    return token_shape


def _install_conditional_prefix_encoder(
    model: Any,
    *,
    verify: bool,
) -> dict[str, Any]:
    """Encode only the causal visible prefix while preserving latent shape."""

    original_encode = model.encode
    tokenizer = model.tokenizer
    first_frame_encode = getattr(tokenizer, "encode_first_frame", None)
    if not callable(first_frame_encode):
        raise TypeError("The tokenizer does not implement encode_first_frame")
    sigma_data = float(model.sigma_data)
    stats: dict[str, Any] = {
        "calls": 0,
        "verified": False,
        "allowed_max_abs_diff": 0.001953125,
        "max_abs_diff": None,
        "mean_abs_diff": None,
    }

    def encode_prefix_only(_self: Any, state: torch.Tensor) -> torch.Tensor:
        if state.ndim != 5 or state.shape[2] <= 1:
            return original_encode(state)
        prefix = first_frame_encode(state[:, :, :1]) * sigma_data
        target_frames = int(tokenizer.get_latent_num_frames(int(state.shape[2])))
        if verify and not stats["verified"]:
            full = original_encode(state)
            if full.shape[2] != target_frames:
                raise RuntimeError(
                    f"Full LightVAE returned T={full.shape[2]}, expected {target_frames}"
                )
            difference = (prefix - full[:, :, : prefix.shape[2]]).abs().float()
            max_abs_diff, mean_abs_diff = _validate_fastpath_difference(
                "Conditional-prefix encoder",
                difference,
                allowed_max_abs_diff=stats["allowed_max_abs_diff"],
            )
            stats["max_abs_diff"] = max_abs_diff
            stats["mean_abs_diff"] = mean_abs_diff
            stats["verified"] = True
        if prefix.shape[2] > target_frames:
            raise RuntimeError("Prefix latent is longer than the target latent")
        if prefix.shape[2] < target_frames:
            padding = prefix.new_zeros(
                prefix.shape[0],
                prefix.shape[1],
                target_frames - prefix.shape[2],
                prefix.shape[3],
                prefix.shape[4],
            )
            prefix = torch.cat((prefix, padding), dim=2)
        stats["calls"] += 1
        return prefix

    model.encode = types.MethodType(encode_prefix_only, model)
    return stats


def _install_first_prediction_decoder(
    tokenizer: Any,
    *,
    verify: bool,
) -> dict[str, Any]:
    """Replace full decoding with the verified first-prediction contract."""

    original_decode = tokenizer.decode
    first_prediction_decode = getattr(tokenizer, "decode_first_prediction", None)
    if not callable(first_prediction_decode):
        raise TypeError("The tokenizer does not implement decode_first_prediction")
    stats: dict[str, Any] = {
        "calls": 0,
        "verified": False,
        "allowed_max_abs_diff": 0.02,
        "max_abs_diff": None,
        "mean_abs_diff": None,
        "full_frames": None,
        "fast_frames": None,
    }

    def decode_first_prediction_only(
        _self: Any,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        fast = first_prediction_decode(latent)
        if verify and not stats["verified"]:
            full = original_decode(latent)
            if fast.shape[2] < 2 or full.shape[2] < 2:
                raise RuntimeError(
                    f"Unexpected decoder shapes: fast={fast.shape}, full={full.shape}"
                )
            difference = (fast[:, :, 1] - full[:, :, 1]).abs().float()
            max_abs_diff, mean_abs_diff = _validate_fastpath_difference(
                "First-prediction decoder",
                difference,
                allowed_max_abs_diff=stats["allowed_max_abs_diff"],
            )
            stats["max_abs_diff"] = max_abs_diff
            stats["mean_abs_diff"] = mean_abs_diff
            stats["full_frames"] = int(full.shape[2])
            stats["fast_frames"] = int(fast.shape[2])
            stats["verified"] = True
        stats["calls"] += 1
        return fast

    tokenizer.decode = types.MethodType(decode_first_prediction_only, tokenizer)
    return stats


@torch.no_grad()
def _install_t5_prefix_kv_cache(
    net: torch.nn.Module,
    embedding: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Cache immutable T5 K/V while leaving action tokens dynamic."""

    if tuple(embedding.shape) != _VERIFIED_T5_SHAPE:
        raise ValueError(
            f"T5-prefix K/V cache expects shape {_VERIFIED_T5_SHAPE}, "
            f"got {tuple(embedding.shape)}"
        )
    if not bool(torch.isfinite(embedding).all().item()):
        raise ValueError("T5-prefix K/V cache requires finite embeddings")

    encode_action = getattr(net, "_encode_action_prefix", None)
    action_tokens = int(getattr(net, "_num_action_slots", -1))
    if not callable(encode_action) or action_tokens <= 0:
        raise TypeError(
            "T5-prefix caching requires an action-conditioned network with "
            "a dynamic action-token suffix"
        )
    project = getattr(net, "project_crossattn_embedding", None)
    if not callable(project):
        raise TypeError("The network does not support cross-attention projection")
    projected = project(embedding).contiguous()
    module_count = 0
    cache_bytes = 0
    for child in net.modules():
        setter = getattr(child, "set_inference_crossattn_prefix_cache", None)
        if setter is None or getattr(child, "is_selfattn", True):
            continue
        setter(projected)
        key = child._inference_cross_k
        value = child._inference_cross_v
        cache_bytes += key.numel() * key.element_size()
        cache_bytes += value.numel() * value.element_size()
        module_count += 1
    if module_count == 0:
        raise RuntimeError("No cross-attention modules accepted the T5 K/V cache")
    return projected, {
        "embedding_sha256": _tensor_sha256(embedding),
        "shape": list(embedding.shape),
        "dtype": str(embedding.dtype),
        "device": str(embedding.device),
        "prefix_tokens": int(embedding.shape[1]),
        "dynamic_action_tokens": action_tokens,
        "modules": module_count,
        "bytes": cache_bytes,
    }


def install_posttrain_acceleration(
    model: Any,
    config: PostTrainAccelerationConfig,
    *,
    batch_size: int,
    image_size: int,
    pixel_frames: int,
    fps: float,
    fixed_t5_embedding: torch.Tensor | None = None,
) -> PostTrainAccelerationRuntime:
    """Install the configured production acceleration stages in trace order."""

    runtime = PostTrainAccelerationRuntime(config=config, stats={"enabled": False})
    if not config.enabled:
        return runtime
    if model.training:
        raise ValueError("Post-training acceleration requires model.eval()")

    token_shape = _validate_static_contract(
        model,
        batch_size=batch_size,
        image_size=image_size,
        pixel_frames=pixel_frames,
        fps=fps,
    )
    stats: dict[str, Any] = {
        "enabled": True,
        "token_shape": list(token_shape),
        "batch_size": batch_size,
        "image_size": image_size,
        "pixel_frames": pixel_frames,
        "fps": fps,
    }

    if config.encode_conditional_prefix_only:
        stats["conditional_prefix_encoder"] = _install_conditional_prefix_encoder(
            model,
            verify=config.verify_fastpaths,
        )
    if config.decode_first_prediction_only:
        stats["first_prediction_decoder"] = _install_first_prediction_decoder(
            model.tokenizer,
            verify=config.verify_fastpaths,
        )

    if config.compile_compatible_rmsnorm:
        replacement_count = _replace_te_rmsnorm(model.net)
        if replacement_count == 0:
            raise RuntimeError("No Transformer Engine RMSNorm modules were found")
        stats["rmsnorm_replacements"] = replacement_count
    if config.compile_compatible_rope:
        stats["compile_compatible_rope_installed"] = _install_compile_compatible_rope()
    if config.precompute_rope_cos_sin:
        stats["static_rope_bytes"] = _install_static_rope(
            model.net,
            token_shape=token_shape,
            batch_size=batch_size,
            fps=fps,
        )

    fixed_projected_t5 = None
    if config.precompute_t5_prefix_kv:
        if fixed_t5_embedding is None:
            raise ValueError("fixed_t5_embedding is required for T5-prefix K/V")
        tensor_kwargs = getattr(model, "tensor_kwargs", {})
        fixed_t5_embedding = fixed_t5_embedding.to(
            device=tensor_kwargs.get("device", fixed_t5_embedding.device),
            dtype=tensor_kwargs.get("dtype", fixed_t5_embedding.dtype),
        )
        fixed_projected_t5, stats["t5_prefix_kv"] = _install_t5_prefix_kv_cache(
            model.net, fixed_t5_embedding
        )

    if config.compile_net != "none":
        model.net = torch.compile(
            model.net,
            mode=config.compile_net,
            dynamic=config.compile_dynamic,
            fullgraph=config.compile_fullgraph,
        )
    if not hasattr(model, "denoiser_nets") or "student" not in model.denoiser_nets:
        raise TypeError("The loaded model does not expose a DMD2 student denoiser")
    model.denoiser_nets["student"] = model.net
    if model.denoiser_nets["student"] is not model.net:
        raise RuntimeError("Failed to update the compiled DMD2 student dispatch")

    stats["compile_net"] = config.compile_net
    stats["compile_fullgraph"] = config.compile_fullgraph
    stats["compile_dynamic"] = config.compile_dynamic
    runtime = PostTrainAccelerationRuntime(
        config=config,
        stats=stats,
        fixed_t5_prompt=config.fixed_t5_prompt,
        fixed_projected_t5=fixed_projected_t5,
    )
    logger.info("Installed post-training acceleration: %s", stats)
    return runtime


__all__ = [
    "PostTrainAccelerationConfig",
    "PostTrainAccelerationRuntime",
    "install_posttrain_acceleration",
]
