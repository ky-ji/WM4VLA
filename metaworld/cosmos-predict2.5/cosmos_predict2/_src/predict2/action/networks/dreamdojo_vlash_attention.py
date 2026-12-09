# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DreamDojo-only VLASH prefix-causal attention.

This module replaces only parameter-free attention operations. Existing
projections and Q/K normalization remain in ``Attention.compute_qkv``; the
self-attention path also retains its original 3D RoPE. Consequently enabling
these modes neither adds checkpoint tensors nor changes the original ``T=2``
positional semantics.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

FULL_SELF_ATTENTION_MODE = "full"
VLASH_PREFIX_CAUSAL_FLEX_V1 = "vlash_prefix_causal_flex_v1"
VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1 = "vlash_prefix_causal_flex_k1_iso_v1"
VLASH_K6_SHARED_ACTION_EXACT_V1 = "vlash_k6_shared_action_exact_v1"
VLASH_K6_BRANCHES = 6
DREAMDOJO_SELF_ATTENTION_MODES = frozenset(
    {
        FULL_SELF_ATTENTION_MODE,
        VLASH_PREFIX_CAUSAL_FLEX_V1,
        VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
        VLASH_K6_SHARED_ACTION_EXACT_V1,
    }
)
_SUPPORTED_FLEX_DTYPES = frozenset({torch.bfloat16, torch.float16})


def validate_dreamdojo_self_attention_mode(mode: str) -> None:
    if mode not in DREAMDOJO_SELF_ATTENTION_MODES:
        choices = ", ".join(sorted(DREAMDOJO_SELF_ATTENTION_MODES))
        raise ValueError(f"Unsupported DreamDojo self_attention_mode {mode!r}; expected: {choices}")


def vlash_prefix_causal_mask(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    *,
    tokens_per_frame: int,
) -> torch.Tensor:
    """Return the VLASH ``T=2`` prefix-causal visibility predicate.

    All tokens within frame ``t0`` attend bidirectionally to ``t0``.  Tokens
    in future frame ``t1`` attend to both ``t0`` and ``t1``.  The prefix never
    observes future tokens.
    """

    if tokens_per_frame <= 0:
        raise ValueError(f"tokens_per_frame must be positive, got {tokens_per_frame}")
    query_frame = torch.div(query_index, tokens_per_frame, rounding_mode="floor")
    key_frame = torch.div(key_index, tokens_per_frame, rounding_mode="floor")
    return query_frame >= key_frame


def vlash_k6_shared_prefix_mask(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    *,
    tokens_per_frame: int,
) -> torch.Tensor:
    """Return the exact ``[O, F1, ..., F6]`` shared-prefix tree mask.

    The source frame attends only to itself.  Future branch ``Fd`` attends to
    the source and to ``Fd``; different futures are mutually invisible.
    """

    if tokens_per_frame <= 0:
        raise ValueError(f"tokens_per_frame must be positive, got {tokens_per_frame}")
    query_frame = torch.div(query_index, tokens_per_frame, rounding_mode="floor")
    key_frame = torch.div(key_index, tokens_per_frame, rounding_mode="floor")
    return (key_frame == 0) | (key_frame == query_frame)


def vlash_conditioning_isolation_mask(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    *,
    tokens_per_frame: int,
    context_length: int,
    action_context_tokens: int,
) -> torch.Tensor:
    """Keep action K/V invisible to prefix queries in a ``T=2`` K1 clip."""

    if tokens_per_frame <= 0:
        raise ValueError(f"tokens_per_frame must be positive, got {tokens_per_frame}")
    if action_context_tokens <= 0:
        raise ValueError(
            f"action_context_tokens must be positive, got {action_context_tokens}"
        )
    if context_length <= action_context_tokens:
        raise ValueError(
            "context_length must contain CR1 tokens before the action suffix; "
            f"got context_length={context_length}, action_context_tokens={action_context_tokens}"
        )

    is_prefix_query = query_index < tokens_per_frame
    is_action_key = key_index >= context_length - action_context_tokens
    return ~(is_prefix_query & is_action_key)


def _require_flex_attention() -> tuple[Callable[..., torch.Tensor], Callable[..., Any]]:
    version = torch.__version__.split("+", 1)[0].split(".")
    try:
        major_minor = tuple(int(part) for part in version[:2])
    except ValueError as exc:
        raise RuntimeError(f"Cannot parse PyTorch version {torch.__version__!r}") from exc
    if major_minor < (2, 7):
        raise RuntimeError(f"{VLASH_PREFIX_CAUSAL_FLEX_V1} requires PyTorch >= 2.7, got {torch.__version__}")

    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except ImportError as exc:
        raise RuntimeError(f"{VLASH_PREFIX_CAUSAL_FLEX_V1} requires torch.nn.attention.flex_attention") from exc
    return flex_attention, create_block_mask


def _normalize_flex_qkv_dtype(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match MinimalA2A's compute dtype contract before entering FlexAttention."""

    if v.dtype not in _SUPPORTED_FLEX_DTYPES:
        supported = ", ".join(str(dtype) for dtype in sorted(_SUPPORTED_FLEX_DTYPES, key=str))
        raise TypeError(
            f"{mode} requires V to use one of ({supported}), got {v.dtype}"
        )
    if not torch.is_floating_point(q) or not torch.is_floating_point(k):
        raise TypeError(f"{mode} requires floating-point Q/K tensors")
    return q.to(dtype=v.dtype), k.to(dtype=v.dtype), v


@functools.lru_cache(maxsize=16)
def _compiled_flex_attention(
    *,
    device: str,
    dtype: torch.dtype,
    sequence_length: int,
    kv_sequence_length: int,
    num_heads: int,
    head_dim: int,
) -> Callable[..., torch.Tensor]:
    # DreamDojo trains with a static signature.  Keep separately compiled
    # wrappers for small canaries that exercise another shape or dtype.
    del device, dtype, sequence_length, kv_sequence_length, num_heads, head_dim
    flex_attention, _ = _require_flex_attention()
    return torch.compile(flex_attention, dynamic=False)


@functools.lru_cache(maxsize=16)
def _cached_vlash_block_mask(
    *,
    height: int,
    width: int,
    device: str,
) -> Any:
    _, create_block_mask = _require_flex_attention()
    tokens_per_frame = height * width
    sequence_length = 2 * tokens_per_frame

    def mask_mod(
        batch_index: torch.Tensor,
        head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        del batch_index, head_index
        return vlash_prefix_causal_mask(
            query_index,
            key_index,
            tokens_per_frame=tokens_per_frame,
        )

    return create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=sequence_length,
        KV_LEN=sequence_length,
        device=device,
        BLOCK_SIZE=128,
    )


class VLASHPrefixCausalFlexAttentionOp(nn.Module):
    """Parameter-free PyTorch 2.7 FlexAttention operator for a ``T=2`` clip."""

    requires_video_size = True

    def __init__(self) -> None:
        super().__init__()
        self._context_parallel_size = 1
        # Fail during explicit model construction rather than much later in a
        # training forward if the selected environment cannot provide FlexAttention.
        _require_flex_attention()

    def set_context_parallel_group(self, process_group, ranks, stream) -> None:
        del process_group, stream
        context_parallel_size = 1 if ranks is None else len(ranks)
        if context_parallel_size != 1:
            raise RuntimeError(
                f"{VLASH_PREFIX_CAUSAL_FLEX_V1} requires context parallel size 1, got {context_parallel_size}"
            )
        self._context_parallel_size = context_parallel_size

    def forward(
        self,
        q_B_S_H_D: torch.Tensor,
        k_B_S_H_D: torch.Tensor,
        v_B_S_H_D: torch.Tensor,
        *,
        video_size: Any,
    ) -> torch.Tensor:
        if self._context_parallel_size != 1:
            raise RuntimeError(
                f"{VLASH_PREFIX_CAUSAL_FLEX_V1} requires context parallel size 1, got {self._context_parallel_size}"
            )
        if video_size is None:
            raise ValueError(f"{VLASH_PREFIX_CAUSAL_FLEX_V1} requires video_size")
        if q_B_S_H_D.ndim != 4 or k_B_S_H_D.ndim != 4 or v_B_S_H_D.ndim != 4:
            raise ValueError("VLASH FlexAttention expects Q/K/V with shape [B, S, H, D]")
        if q_B_S_H_D.shape != k_B_S_H_D.shape or q_B_S_H_D.shape != v_B_S_H_D.shape:
            raise ValueError(
                "VLASH FlexAttention requires equal Q/K/V shapes, got "
                f"{tuple(q_B_S_H_D.shape)}, {tuple(k_B_S_H_D.shape)}, "
                f"{tuple(v_B_S_H_D.shape)}"
            )
        if q_B_S_H_D.device.type != "cuda":
            raise RuntimeError(f"{VLASH_PREFIX_CAUSAL_FLEX_V1} requires CUDA tensors")
        if q_B_S_H_D.device != k_B_S_H_D.device or q_B_S_H_D.device != v_B_S_H_D.device:
            raise ValueError("VLASH FlexAttention requires Q/K/V on one device")

        q_B_S_H_D, k_B_S_H_D, v_B_S_H_D = _normalize_flex_qkv_dtype(
            q_B_S_H_D,
            k_B_S_H_D,
            v_B_S_H_D,
            mode=VLASH_PREFIX_CAUSAL_FLEX_V1,
        )

        time = int(video_size.T)
        height = int(video_size.H)
        width = int(video_size.W)
        if time != 2:
            raise ValueError(f"{VLASH_PREFIX_CAUSAL_FLEX_V1} requires video_size.T == 2, got {time}")
        if height <= 0 or width <= 0:
            raise ValueError(f"video_size H/W must be positive, got {(height, width)}")
        expected_sequence_length = time * height * width
        if q_B_S_H_D.shape[1] != expected_sequence_length:
            raise ValueError(
                "VLASH FlexAttention sequence/video_size mismatch: "
                f"S={q_B_S_H_D.shape[1]} versus T*H*W={expected_sequence_length}"
            )

        block_mask = _cached_vlash_block_mask(
            height=height,
            width=width,
            device=str(q_B_S_H_D.device),
        )
        result_B_H_S_D = _compiled_flex_attention(
            device=str(q_B_S_H_D.device),
            dtype=q_B_S_H_D.dtype,
            sequence_length=q_B_S_H_D.shape[1],
            kv_sequence_length=k_B_S_H_D.shape[1],
            num_heads=q_B_S_H_D.shape[2],
            head_dim=q_B_S_H_D.shape[3],
        )(
            q_B_S_H_D.transpose(1, 2),
            k_B_S_H_D.transpose(1, 2),
            v_B_S_H_D.transpose(1, 2),
            block_mask=block_mask,
        )
        return result_B_H_S_D.transpose(1, 2).contiguous().flatten(2)


@functools.lru_cache(maxsize=16)
def _cached_vlash_k6_block_mask(
    *,
    height: int,
    width: int,
    device: str,
) -> Any:
    _, create_block_mask = _require_flex_attention()
    tokens_per_frame = height * width
    sequence_length = (VLASH_K6_BRANCHES + 1) * tokens_per_frame

    def mask_mod(
        batch_index: torch.Tensor,
        head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        del batch_index, head_index
        return vlash_k6_shared_prefix_mask(
            query_index,
            key_index,
            tokens_per_frame=tokens_per_frame,
        )

    return create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=sequence_length,
        KV_LEN=sequence_length,
        device=device,
        BLOCK_SIZE=128,
    )


class VLASHK6SharedPrefixFlexAttentionOp(nn.Module):
    """Parameter-free exact K6 self-attention over ``[O, F1, ..., F6]``."""

    requires_video_size = True

    def __init__(self) -> None:
        super().__init__()
        self._context_parallel_size = 1
        _require_flex_attention()

    def set_context_parallel_group(self, process_group, ranks, stream) -> None:
        del process_group, stream
        context_parallel_size = 1 if ranks is None else len(ranks)
        if context_parallel_size != 1:
            raise RuntimeError(
                f"{VLASH_K6_SHARED_ACTION_EXACT_V1} requires context parallel size 1, "
                f"got {context_parallel_size}"
            )
        self._context_parallel_size = context_parallel_size

    def forward(
        self,
        q_B_S_H_D: torch.Tensor,
        k_B_S_H_D: torch.Tensor,
        v_B_S_H_D: torch.Tensor,
        *,
        video_size: Any,
    ) -> torch.Tensor:
        mode = VLASH_K6_SHARED_ACTION_EXACT_V1
        if self._context_parallel_size != 1:
            raise RuntimeError(
                f"{mode} requires context parallel size 1, got {self._context_parallel_size}"
            )
        if video_size is None:
            raise ValueError(f"{mode} requires video_size")
        if q_B_S_H_D.ndim != 4 or k_B_S_H_D.ndim != 4 or v_B_S_H_D.ndim != 4:
            raise ValueError("K6 FlexAttention expects Q/K/V with shape [B, S, H, D]")
        if q_B_S_H_D.shape != k_B_S_H_D.shape or q_B_S_H_D.shape != v_B_S_H_D.shape:
            raise ValueError("K6 FlexAttention requires equal Q/K/V shapes")
        if q_B_S_H_D.device.type != "cuda":
            raise RuntimeError(f"{mode} requires CUDA tensors")
        if q_B_S_H_D.device != k_B_S_H_D.device or q_B_S_H_D.device != v_B_S_H_D.device:
            raise ValueError("K6 FlexAttention requires Q/K/V on one device")

        q_B_S_H_D, k_B_S_H_D, v_B_S_H_D = _normalize_flex_qkv_dtype(
            q_B_S_H_D,
            k_B_S_H_D,
            v_B_S_H_D,
            mode=mode,
        )
        time = int(video_size.T)
        height = int(video_size.H)
        width = int(video_size.W)
        expected_time = VLASH_K6_BRANCHES + 1
        if time != expected_time:
            raise ValueError(f"{mode} requires video_size.T == {expected_time}, got {time}")
        if height <= 0 or width <= 0:
            raise ValueError(f"video_size H/W must be positive, got {(height, width)}")
        expected_sequence_length = time * height * width
        if q_B_S_H_D.shape[1] != expected_sequence_length:
            raise ValueError(
                "K6 FlexAttention sequence/video_size mismatch: "
                f"S={q_B_S_H_D.shape[1]} versus T*H*W={expected_sequence_length}"
            )

        block_mask = _cached_vlash_k6_block_mask(
            height=height,
            width=width,
            device=str(q_B_S_H_D.device),
        )
        result_B_H_S_D = _compiled_flex_attention(
            device=str(q_B_S_H_D.device),
            dtype=q_B_S_H_D.dtype,
            sequence_length=q_B_S_H_D.shape[1],
            kv_sequence_length=k_B_S_H_D.shape[1],
            num_heads=q_B_S_H_D.shape[2],
            head_dim=q_B_S_H_D.shape[3],
        )(
            q_B_S_H_D.transpose(1, 2),
            k_B_S_H_D.transpose(1, 2),
            v_B_S_H_D.transpose(1, 2),
            block_mask=block_mask,
        )
        return result_B_H_S_D.transpose(1, 2).contiguous().flatten(2)


class VLASHConditioningIsolatedCrossAttentionOp(nn.Module):
    """Exact split-SDPA cross-attention for the K1 shared-prefix gate.

    The context contract is ``[CR1 tokens, six action tokens]``. Prefix-frame
    queries see only CR1, while future-frame queries see the complete context.
    Two rectangular SDPA calls implement this mask without compiling a large
    FlexAttention cross-attention kernel on L20 GPUs.
    """

    requires_video_size = True
    requires_context_parallel_setup = True

    def __init__(self, *, action_context_tokens: int) -> None:
        super().__init__()
        if action_context_tokens <= 0:
            raise ValueError(
                f"action_context_tokens must be positive, got {action_context_tokens}"
            )
        self.action_context_tokens = action_context_tokens
        self._context_parallel_size = 1
        _require_flex_attention()

    def set_context_parallel_group(self, process_group, ranks, stream) -> None:
        del process_group, stream
        context_parallel_size = 1 if ranks is None else len(ranks)
        if context_parallel_size != 1:
            raise RuntimeError(
                f"{VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1} requires context parallel size 1, "
                f"got {context_parallel_size}"
            )
        self._context_parallel_size = context_parallel_size

    def forward(
        self,
        q_B_S_H_D: torch.Tensor,
        k_B_L_H_D: torch.Tensor,
        v_B_L_H_D: torch.Tensor,
        *,
        video_size: Any,
    ) -> torch.Tensor:
        if self._context_parallel_size != 1:
            raise RuntimeError(
                f"{VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1} requires context parallel size 1, "
                f"got {self._context_parallel_size}"
            )
        if video_size is None:
            raise ValueError(f"{VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1} requires video_size")
        if q_B_S_H_D.ndim != 4 or k_B_L_H_D.ndim != 4 or v_B_L_H_D.ndim != 4:
            raise ValueError("K1-ISO FlexAttention expects Q/K/V with shape [B, S, H, D]")
        if k_B_L_H_D.shape != v_B_L_H_D.shape:
            raise ValueError(
                "K1-ISO FlexAttention requires equal K/V shapes, got "
                f"{tuple(k_B_L_H_D.shape)} and {tuple(v_B_L_H_D.shape)}"
            )
        if q_B_S_H_D.shape[0] != k_B_L_H_D.shape[0]:
            raise ValueError("K1-ISO FlexAttention requires equal Q/K/V batch sizes")
        if q_B_S_H_D.shape[2:] != k_B_L_H_D.shape[2:]:
            raise ValueError("K1-ISO FlexAttention requires equal Q/K/V head shapes")
        if q_B_S_H_D.device.type != "cuda":
            raise RuntimeError(f"{VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1} requires CUDA tensors")
        if q_B_S_H_D.device != k_B_L_H_D.device or q_B_S_H_D.device != v_B_L_H_D.device:
            raise ValueError("K1-ISO FlexAttention requires Q/K/V on one device")

        q_B_S_H_D, k_B_L_H_D, v_B_L_H_D = _normalize_flex_qkv_dtype(
            q_B_S_H_D,
            k_B_L_H_D,
            v_B_L_H_D,
            mode=VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
        )

        time = int(video_size.T)
        height = int(video_size.H)
        width = int(video_size.W)
        if time != 2:
            raise ValueError(
                f"{VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1} requires video_size.T == 2, got {time}"
            )
        if height <= 0 or width <= 0:
            raise ValueError(f"video_size H/W must be positive, got {(height, width)}")
        expected_query_length = time * height * width
        if q_B_S_H_D.shape[1] != expected_query_length:
            raise ValueError(
                "K1-ISO FlexAttention query/video_size mismatch: "
                f"S={q_B_S_H_D.shape[1]} versus T*H*W={expected_query_length}"
            )
        context_length = k_B_L_H_D.shape[1]
        if context_length <= self.action_context_tokens:
            raise ValueError(
                "K1-ISO context must contain CR1 tokens followed by action tokens; "
                f"got {context_length} total and {self.action_context_tokens} action tokens"
            )

        tokens_per_frame = height * width
        cr1_context_length = context_length - self.action_context_tokens
        q_B_H_S_D = q_B_S_H_D.transpose(1, 2)
        k_B_H_L_D = k_B_L_H_D.transpose(1, 2)
        v_B_H_L_D = v_B_L_H_D.transpose(1, 2)
        prefix_B_H_S_D = F.scaled_dot_product_attention(
            q_B_H_S_D[:, :, :tokens_per_frame],
            k_B_H_L_D[:, :, :cr1_context_length],
            v_B_H_L_D[:, :, :cr1_context_length],
        )
        future_B_H_S_D = F.scaled_dot_product_attention(
            q_B_H_S_D[:, :, tokens_per_frame:],
            k_B_H_L_D,
            v_B_H_L_D,
        )
        result_B_H_S_D = torch.cat((prefix_B_H_S_D, future_B_H_S_D), dim=2)
        return result_B_H_S_D.transpose(1, 2).contiguous().flatten(2)


class VLASHK6SharedActionCrossAttentionOp(nn.Module):
    """Exact K6 cross-attention with tied PAD multiplicity.

    Context must be ``[CR1, A1..A6, P1..P6]``.  The source sees CR1 only.
    Future ``Fd`` sees ``[CR1, A1..Ad, P(d+1)..P6]``, which is exactly the
    six-token context of an isolated K1 delay-d branch.  PAD copies remain
    distinct K/V positions so their softmax multiplicity is preserved.
    """

    requires_video_size = True
    requires_context_parallel_setup = True

    def __init__(self, *, action_context_tokens: int) -> None:
        super().__init__()
        if action_context_tokens != VLASH_K6_BRANCHES:
            raise ValueError(
                f"K6 requires {VLASH_K6_BRANCHES} action slots, got {action_context_tokens}"
            )
        self.action_context_tokens = action_context_tokens
        self._context_parallel_size = 1

    def set_context_parallel_group(self, process_group, ranks, stream) -> None:
        del process_group, stream
        context_parallel_size = 1 if ranks is None else len(ranks)
        if context_parallel_size != 1:
            raise RuntimeError(
                f"{VLASH_K6_SHARED_ACTION_EXACT_V1} requires context parallel size 1, "
                f"got {context_parallel_size}"
            )
        self._context_parallel_size = context_parallel_size

    def forward(
        self,
        q_B_S_H_D: torch.Tensor,
        k_B_L_H_D: torch.Tensor,
        v_B_L_H_D: torch.Tensor,
        *,
        video_size: Any,
    ) -> torch.Tensor:
        mode = VLASH_K6_SHARED_ACTION_EXACT_V1
        if self._context_parallel_size != 1:
            raise RuntimeError(
                f"{mode} requires context parallel size 1, got {self._context_parallel_size}"
            )
        if video_size is None:
            raise ValueError(f"{mode} requires video_size")
        if q_B_S_H_D.ndim != 4 or k_B_L_H_D.ndim != 4 or v_B_L_H_D.ndim != 4:
            raise ValueError("K6 cross-attention expects Q/K/V with shape [B, S, H, D]")
        if k_B_L_H_D.shape != v_B_L_H_D.shape:
            raise ValueError("K6 cross-attention requires equal K/V shapes")
        if q_B_S_H_D.shape[0] != k_B_L_H_D.shape[0]:
            raise ValueError("K6 cross-attention requires equal Q/K/V batch sizes")
        if q_B_S_H_D.shape[2:] != k_B_L_H_D.shape[2:]:
            raise ValueError("K6 cross-attention requires equal Q/K/V head shapes")
        if q_B_S_H_D.device.type != "cuda":
            raise RuntimeError(f"{mode} requires CUDA tensors")
        if q_B_S_H_D.device != k_B_L_H_D.device or q_B_S_H_D.device != v_B_L_H_D.device:
            raise ValueError("K6 cross-attention requires Q/K/V on one device")

        q_B_S_H_D, k_B_L_H_D, v_B_L_H_D = _normalize_flex_qkv_dtype(
            q_B_S_H_D,
            k_B_L_H_D,
            v_B_L_H_D,
            mode=mode,
        )
        time = int(video_size.T)
        height = int(video_size.H)
        width = int(video_size.W)
        expected_time = VLASH_K6_BRANCHES + 1
        if time != expected_time:
            raise ValueError(f"{mode} requires video_size.T == {expected_time}, got {time}")
        if height <= 0 or width <= 0:
            raise ValueError(f"video_size H/W must be positive, got {(height, width)}")
        tokens_per_frame = height * width
        if q_B_S_H_D.shape[1] != time * tokens_per_frame:
            raise ValueError(
                "K6 cross-attention query/video_size mismatch: "
                f"S={q_B_S_H_D.shape[1]} versus T*H*W={time * tokens_per_frame}"
            )

        suffix_tokens = 2 * self.action_context_tokens
        context_length = k_B_L_H_D.shape[1]
        if context_length <= suffix_tokens:
            raise ValueError(
                "K6 context must contain CR1, six actions, and six PAD copies; "
                f"got length {context_length}"
            )
        cr1_length = context_length - suffix_tokens
        action_start = cr1_length
        pad_start = action_start + self.action_context_tokens

        q_B_H_S_D = q_B_S_H_D.transpose(1, 2)
        k_B_H_L_D = k_B_L_H_D.transpose(1, 2)
        v_B_H_L_D = v_B_L_H_D.transpose(1, 2)
        outputs = [
            F.scaled_dot_product_attention(
                q_B_H_S_D[:, :, :tokens_per_frame],
                k_B_H_L_D[:, :, :cr1_length],
                v_B_H_L_D[:, :, :cr1_length],
            )
        ]
        for delay in range(1, self.action_context_tokens + 1):
            branch_k = torch.cat(
                (
                    k_B_H_L_D[:, :, :cr1_length],
                    k_B_H_L_D[:, :, action_start : action_start + delay],
                    k_B_H_L_D[
                        :,
                        :,
                        pad_start + delay : pad_start + self.action_context_tokens,
                    ],
                ),
                dim=2,
            )
            branch_v = torch.cat(
                (
                    v_B_H_L_D[:, :, :cr1_length],
                    v_B_H_L_D[:, :, action_start : action_start + delay],
                    v_B_H_L_D[
                        :,
                        :,
                        pad_start + delay : pad_start + self.action_context_tokens,
                    ],
                ),
                dim=2,
            )
            branch_start = delay * tokens_per_frame
            outputs.append(
                F.scaled_dot_product_attention(
                    q_B_H_S_D[:, :, branch_start : branch_start + tokens_per_frame],
                    branch_k,
                    branch_v,
                )
            )
        result_B_H_S_D = torch.cat(outputs, dim=2)
        return result_B_H_S_D.transpose(1, 2).contiguous().flatten(2)


def install_dreamdojo_self_attention_mode(
    net: nn.Module,
    mode: str,
    *,
    action_context_tokens: int = 6,
) -> None:
    """Install one DreamDojo self-attention mode without changing state keys."""

    validate_dreamdojo_self_attention_mode(mode)
    if mode == FULL_SELF_ATTENTION_MODE:
        return

    for block in net.blocks:
        if mode == VLASH_K6_SHARED_ACTION_EXACT_V1:
            block.self_attn.register_module("attn_op", VLASHK6SharedPrefixFlexAttentionOp())
        else:
            block.self_attn.register_module("attn_op", VLASHPrefixCausalFlexAttentionOp())
        if mode in {
            VLASH_PREFIX_CAUSAL_FLEX_K1_ISO_V1,
            VLASH_K6_SHARED_ACTION_EXACT_V1,
        }:
            if hasattr(block.cross_attn, "k_img"):
                raise ValueError(
                    f"{mode} does not support extra image context"
                )
            cross_attention_op: nn.Module
            if mode == VLASH_K6_SHARED_ACTION_EXACT_V1:
                cross_attention_op = VLASHK6SharedActionCrossAttentionOp(
                    action_context_tokens=action_context_tokens
                )
            else:
                cross_attention_op = VLASHConditioningIsolatedCrossAttentionOp(
                    action_context_tokens=action_context_tokens
                )
            block.cross_attn.register_module("attn_op", cross_attention_op)
