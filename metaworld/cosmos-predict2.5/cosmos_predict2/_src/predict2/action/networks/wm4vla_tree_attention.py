# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parameter-free tree attention for the Cosmos Predict 2.5 WM4VLA model.

The tree self-attention layout is ``[O, F1, ..., Fd]``.  The observation
frame attends only to itself, while each future branch attends to the shared
observation and to itself.  Future branches are mutually isolated::

    O  -> O
    Fd -> O, Fd

The K6 joint cross-attention context is ``[base, A1, ..., A6]``.  The clean
observation ``O`` sees only ``base`` and future branch ``Fd`` additionally sees
the real action prefix ``A1..Ad``.  No PAD keys or branch-specific copies exist.

Only attention operators are replaced.  Q/K/V projections, normalization,
3D RoPE, and all checkpoint tensors remain unchanged.
"""

from __future__ import annotations

import functools
import operator
from typing import Any, Callable

import torch
import torch.nn as nn

FULL_SELF_ATTENTION_MODE = "full"
WM4VLA_TREE_JOINT_SELF_V1 = "wm4vla_tree_joint_self_v1"
WM4VLA_TREE_SELF_ATTENTION_MODES = frozenset(
    {FULL_SELF_ATTENTION_MODE, WM4VLA_TREE_JOINT_SELF_V1}
)
WM4VLA_K6_ACTION_SLOTS = 6
WM4VLA_K6_ACTION_PREFIX_CROSS_V1 = "wm4vla_k6_action_prefix_cross_v1"

_SUPPORTED_FLEX_DTYPES = frozenset({torch.bfloat16, torch.float16})

# L20 has 99 KiB of shared memory per block.  PyTorch's default rectangular
# head-dim-128 FlexAttention choice needs more, so use the production kernel
# already validated by the original K6 Tree experiment.  Every row is safe and
# its visible cross-attention keys form one contiguous prefix.
_K6_ACTION_PREFIX_FLEX_KERNEL_OPTIONS = {
    "fwd_BLOCK_M": 64,
    "fwd_BLOCK_N": 64,
    "fwd_num_warps": 4,
    "fwd_num_stages": 1,
    "bwd_BLOCK_M1": 64,
    "bwd_BLOCK_N1": 64,
    "bwd_BLOCK_M2": 64,
    "bwd_BLOCK_N2": 64,
    "bwd_num_warps": 4,
    "bwd_num_stages": 1,
    "ROWS_GUARANTEED_SAFE": True,
    "BLOCKS_ARE_CONTIGUOUS": True,
}

__all__ = [
    "FULL_SELF_ATTENTION_MODE",
    "WM4VLA_K6_ACTION_SLOTS",
    "WM4VLA_K6_ACTION_PREFIX_CROSS_V1",
    "WM4VLA_TREE_JOINT_SELF_V1",
    "WM4VLA_TREE_SELF_ATTENTION_MODES",
    "WM4VLAK6ActionPrefixCrossAttentionOp",
    "WM4VLATreeJointFlexAttentionOp",
    "install_wm4vla_k6_action_prefix_cross_attention",
    "install_wm4vla_k6_tree_attention",
    "install_wm4vla_tree_self_attention_mode",
    "validate_wm4vla_tree_self_attention_mode",
    "wm4vla_k6_action_prefix_cross_mask",
    "wm4vla_tree_joint_mask",
]


def validate_wm4vla_tree_self_attention_mode(mode: str) -> None:
    """Validate a WM4VLA self-attention mode."""

    if mode not in WM4VLA_TREE_SELF_ATTENTION_MODES:
        choices = ", ".join(sorted(WM4VLA_TREE_SELF_ATTENTION_MODES))
        raise ValueError(
            f"Unsupported WM4VLA self_attention_mode {mode!r}; expected: {choices}"
        )


def wm4vla_tree_joint_mask(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    *,
    tokens_per_frame: int,
) -> torch.Tensor:
    """Return the ``O -> O; Fd -> O, Fd`` visibility predicate."""

    if tokens_per_frame <= 0:
        raise ValueError(
            f"tokens_per_frame must be positive, got {tokens_per_frame}"
        )
    query_frame = torch.div(
        query_index, tokens_per_frame, rounding_mode="floor"
    )
    key_frame = torch.div(key_index, tokens_per_frame, rounding_mode="floor")
    return (key_frame == 0) | (key_frame == query_frame)


def wm4vla_k6_action_prefix_cross_mask(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    *,
    tokens_per_frame: int,
    base_context_tokens: int,
    action_context_tokens: int = WM4VLA_K6_ACTION_SLOTS,
) -> torch.Tensor:
    """Return visibility for one compact ``[base, A1, ..., A6]`` context.

    Packed query frame zero is the shared clean observation and sees only the
    base text context.  Query frame ``d`` is future ``Fd`` and additionally sees
    the real action prefix ``A1..Ad``.  PAD tokens are intentionally absent.
    """

    if tokens_per_frame <= 0:
        raise ValueError(
            f"tokens_per_frame must be positive, got {tokens_per_frame}"
        )
    if base_context_tokens <= 0:
        raise ValueError(
            f"base_context_tokens must be positive, got {base_context_tokens}"
        )
    if action_context_tokens != WM4VLA_K6_ACTION_SLOTS:
        raise ValueError(
            f"K6 requires {WM4VLA_K6_ACTION_SLOTS} action tokens, "
            f"got {action_context_tokens}"
        )

    query_frame = torch.div(
        query_index, tokens_per_frame, rounding_mode="floor"
    )
    is_base_key = key_index < base_context_tokens
    action_index = key_index - base_context_tokens
    is_visible_action = (
        (query_frame > 0)
        & (action_index >= 0)
        & (action_index < action_context_tokens)
        & (action_index < query_frame)
    )
    return is_base_key | is_visible_action


def _require_flex_attention() -> tuple[
    Callable[..., torch.Tensor], Callable[..., Any]
]:
    version = torch.__version__.split("+", 1)[0].split(".")
    try:
        major_minor = tuple(int(part) for part in version[:2])
    except ValueError as exc:
        raise RuntimeError(
            f"Cannot parse PyTorch version {torch.__version__!r}"
        ) from exc
    if len(major_minor) != 2 or major_minor < (2, 7):
        raise RuntimeError(
            f"{WM4VLA_TREE_JOINT_SELF_V1} requires PyTorch >= 2.7, "
            f"got {torch.__version__}"
        )

    try:
        from torch.nn.attention.flex_attention import (
            create_block_mask,
            flex_attention,
        )
    except ImportError as exc:
        raise RuntimeError(
            f"{WM4VLA_TREE_JOINT_SELF_V1} requires "
            "torch.nn.attention.flex_attention"
        ) from exc
    return flex_attention, create_block_mask


def _normalize_half_qkv_dtype(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize Q/K to V's BF16/FP16 compute dtype."""

    if v.dtype not in _SUPPORTED_FLEX_DTYPES:
        supported = ", ".join(
            str(dtype) for dtype in sorted(_SUPPORTED_FLEX_DTYPES, key=str)
        )
        raise TypeError(
            f"{mode} requires V to use one of ({supported}), got {v.dtype}"
        )
    if not torch.is_floating_point(q) or not torch.is_floating_point(k):
        raise TypeError(f"{mode} requires floating-point Q/K tensors")
    return q.to(dtype=v.dtype), k.to(dtype=v.dtype), v


def _video_dimensions(video_size: Any, *, mode: str) -> tuple[int, int, int]:
    if video_size is None:
        raise ValueError(f"{mode} requires video_size")
    try:
        time = operator.index(video_size.T)
        height = operator.index(video_size.H)
        width = operator.index(video_size.W)
    except (AttributeError, TypeError) as exc:
        raise ValueError(
            f"{mode} requires video_size with integer T/H/W fields"
        ) from exc
    if time <= 0 or height <= 0 or width <= 0:
        raise ValueError(
            f"{mode} requires positive video_size T/H/W, "
            f"got {(time, height, width)}"
        )
    return time, height, width


def _context_parallel_size(process_group: Any, ranks: Any) -> int:
    if ranks is not None:
        try:
            return len(ranks)
        except TypeError as exc:
            raise TypeError("context-parallel ranks must be a sized collection") from exc
    if process_group is not None:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            raise RuntimeError(
                "Cannot verify a non-null context-parallel process group because "
                "torch.distributed is not initialized"
            )
        try:
            return torch.distributed.get_world_size(process_group)
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(
                "Cannot determine the context-parallel process-group size"
            ) from exc
    return 1


def _validate_same_device(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mode: str,
) -> None:
    if q.device.type != "cuda":
        raise RuntimeError(f"{mode} requires CUDA tensors")
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"{mode} requires Q/K/V on one device")


@functools.lru_cache(maxsize=32)
def _compiled_flex_attention(
    *,
    device: str,
    dtype: torch.dtype,
    sequence_length: int,
    kv_sequence_length: int,
    num_heads: int,
    head_dim: int,
) -> Callable[..., torch.Tensor]:
    # Keep a static compiled callable per production signature.  The explicit
    # cache key also isolates canaries that use another shape or dtype.
    del device, dtype, sequence_length, kv_sequence_length, num_heads, head_dim
    flex_attention, _ = _require_flex_attention()
    return torch.compile(flex_attention, dynamic=False)


@functools.lru_cache(maxsize=32)
def _cached_tree_block_mask(
    *,
    time: int,
    height: int,
    width: int,
    device: str,
) -> Any:
    _, create_block_mask = _require_flex_attention()
    tokens_per_frame = height * width
    sequence_length = time * tokens_per_frame

    def mask_mod(
        batch_index: torch.Tensor,
        head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        del batch_index, head_index
        return wm4vla_tree_joint_mask(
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


@functools.lru_cache(maxsize=32)
def _cached_k6_action_prefix_cross_block_mask(
    *,
    height: int,
    width: int,
    context_length: int,
    action_context_tokens: int,
    device: str,
) -> Any:
    _, create_block_mask = _require_flex_attention()
    tokens_per_frame = height * width
    sequence_length = (action_context_tokens + 1) * tokens_per_frame
    base_context_tokens = context_length - action_context_tokens

    def mask_mod(
        batch_index: torch.Tensor,
        head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        del batch_index, head_index
        return wm4vla_k6_action_prefix_cross_mask(
            query_index,
            key_index,
            tokens_per_frame=tokens_per_frame,
            base_context_tokens=base_context_tokens,
            action_context_tokens=action_context_tokens,
        )

    return create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=sequence_length,
        KV_LEN=context_length,
        device=device,
        BLOCK_SIZE=128,
    )


class WM4VLATreeJointFlexAttentionOp(nn.Module):
    """Parameter-free FlexAttention tree self-attention for any ``T >= 2``."""

    requires_video_size = True
    requires_context_parallel_setup = True

    def __init__(self) -> None:
        super().__init__()
        self._context_parallel_size = 1
        # Fail at model construction instead of at the first training forward.
        _require_flex_attention()

    def set_context_parallel_group(
        self, process_group: Any, ranks: Any, stream: Any
    ) -> None:
        del stream
        context_parallel_size = _context_parallel_size(process_group, ranks)
        if context_parallel_size != 1:
            raise RuntimeError(
                f"{WM4VLA_TREE_JOINT_SELF_V1} requires context parallel size 1, "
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
        mode = WM4VLA_TREE_JOINT_SELF_V1
        if self._context_parallel_size != 1:
            raise RuntimeError(
                f"{mode} requires context parallel size 1, "
                f"got {self._context_parallel_size}"
            )
        if (
            q_B_S_H_D.ndim != 4
            or k_B_S_H_D.ndim != 4
            or v_B_S_H_D.ndim != 4
        ):
            raise ValueError(
                f"{mode} expects Q/K/V with shape [B, S, H, D]"
            )
        if (
            q_B_S_H_D.shape != k_B_S_H_D.shape
            or q_B_S_H_D.shape != v_B_S_H_D.shape
        ):
            raise ValueError(
                f"{mode} requires equal Q/K/V shapes, got "
                f"{tuple(q_B_S_H_D.shape)}, {tuple(k_B_S_H_D.shape)}, "
                f"{tuple(v_B_S_H_D.shape)}"
            )
        if any(dimension <= 0 for dimension in q_B_S_H_D.shape):
            raise ValueError(
                f"{mode} requires non-empty Q/K/V dimensions, "
                f"got {tuple(q_B_S_H_D.shape)}"
            )
        _validate_same_device(
            q_B_S_H_D, k_B_S_H_D, v_B_S_H_D, mode=mode
        )
        q_B_S_H_D, k_B_S_H_D, v_B_S_H_D = _normalize_half_qkv_dtype(
            q_B_S_H_D, k_B_S_H_D, v_B_S_H_D, mode=mode
        )

        time, height, width = _video_dimensions(video_size, mode=mode)
        if time < 2:
            raise ValueError(f"{mode} requires video_size.T >= 2, got {time}")
        expected_sequence_length = time * height * width
        if q_B_S_H_D.shape[1] != expected_sequence_length:
            raise ValueError(
                f"{mode} sequence/video_size mismatch: "
                f"S={q_B_S_H_D.shape[1]} versus "
                f"T*H*W={expected_sequence_length}"
            )

        block_mask = _cached_tree_block_mask(
            time=time,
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


class WM4VLAK6ActionPrefixCrossAttentionOp(nn.Module):
    """One joint FlexAttention call over ``[base, A1, ..., A6]``."""

    requires_video_size = True
    requires_context_parallel_setup = True

    def __init__(self, *, action_context_tokens: int = WM4VLA_K6_ACTION_SLOTS) -> None:
        super().__init__()
        if action_context_tokens != WM4VLA_K6_ACTION_SLOTS:
            raise ValueError(
                f"K6 requires {WM4VLA_K6_ACTION_SLOTS} action slots, "
                f"got {action_context_tokens}"
            )
        self.action_context_tokens = action_context_tokens
        self._context_parallel_size = 1
        _require_flex_attention()

    def set_context_parallel_group(
        self, process_group: Any, ranks: Any, stream: Any
    ) -> None:
        del stream
        context_parallel_size = _context_parallel_size(process_group, ranks)
        if context_parallel_size != 1:
            raise RuntimeError(
                "WM4VLA K6 action-prefix cross-attention requires context parallel "
                f"size 1, got {context_parallel_size}"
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
        mode = WM4VLA_K6_ACTION_PREFIX_CROSS_V1
        if self._context_parallel_size != 1:
            raise RuntimeError(
                "WM4VLA K6 action-prefix cross-attention requires context parallel "
                f"size 1, got {self._context_parallel_size}"
            )
        if (
            q_B_S_H_D.ndim != 4
            or k_B_L_H_D.ndim != 4
            or v_B_L_H_D.ndim != 4
        ):
            raise ValueError(
                "WM4VLA K6 action-prefix cross-attention expects Q/K/V with shape "
                "[B, S, H, D]"
            )
        if k_B_L_H_D.shape != v_B_L_H_D.shape:
            raise ValueError(
                "WM4VLA K6 action-prefix cross-attention requires equal K/V shapes, "
                f"got {tuple(k_B_L_H_D.shape)} and {tuple(v_B_L_H_D.shape)}"
            )
        if q_B_S_H_D.shape[0] != k_B_L_H_D.shape[0]:
            raise ValueError(
                "WM4VLA K6 action-prefix cross-attention requires equal Q/K/V "
                "batch sizes"
            )
        if q_B_S_H_D.shape[2:] != k_B_L_H_D.shape[2:]:
            raise ValueError(
                "WM4VLA K6 action-prefix cross-attention requires equal Q/K/V "
                "head shapes"
            )
        if any(dimension <= 0 for dimension in q_B_S_H_D.shape) or any(
            dimension <= 0 for dimension in k_B_L_H_D.shape
        ):
            raise ValueError(
                "WM4VLA K6 action-prefix cross-attention requires non-empty Q/K/V "
                "dimensions"
            )
        _validate_same_device(
            q_B_S_H_D, k_B_L_H_D, v_B_L_H_D, mode=mode
        )
        q_B_S_H_D, k_B_L_H_D, v_B_L_H_D = _normalize_half_qkv_dtype(
            q_B_S_H_D, k_B_L_H_D, v_B_L_H_D, mode=mode
        )

        time, height, width = _video_dimensions(video_size, mode=mode)
        expected_time = self.action_context_tokens + 1
        if time != expected_time:
            raise ValueError(
                "WM4VLA K6 action-prefix cross-attention requires "
                f"video_size.T == {expected_time}, got {time}"
            )
        tokens_per_frame = height * width
        expected_sequence_length = time * tokens_per_frame
        if q_B_S_H_D.shape[1] != expected_sequence_length:
            raise ValueError(
                "WM4VLA K6 action-prefix cross-attention query/video_size mismatch: "
                f"S={q_B_S_H_D.shape[1]} versus "
                f"T*H*W={expected_sequence_length}"
            )

        context_length = k_B_L_H_D.shape[1]
        if context_length <= self.action_context_tokens:
            raise ValueError(
                "K6 context must be [base, A1,...,A6] with a non-empty base; "
                f"got length {context_length}"
            )
        block_mask = _cached_k6_action_prefix_cross_block_mask(
            height=height,
            width=width,
            context_length=context_length,
            action_context_tokens=self.action_context_tokens,
            device=str(q_B_S_H_D.device),
        )
        result_B_H_S_D = _compiled_flex_attention(
            device=str(q_B_S_H_D.device),
            dtype=q_B_S_H_D.dtype,
            sequence_length=q_B_S_H_D.shape[1],
            kv_sequence_length=context_length,
            num_heads=q_B_S_H_D.shape[2],
            head_dim=q_B_S_H_D.shape[3],
        )(
            q_B_S_H_D.transpose(1, 2),
            k_B_L_H_D.transpose(1, 2),
            v_B_L_H_D.transpose(1, 2),
            block_mask=block_mask,
            kernel_options=_K6_ACTION_PREFIX_FLEX_KERNEL_OPTIONS,
        )
        return result_B_H_S_D.transpose(1, 2).contiguous().flatten(2)


def _validated_blocks(net: nn.Module, *, require_cross_attention: bool) -> list[Any]:
    try:
        blocks = list(net.blocks)
    except (AttributeError, TypeError) as exc:
        raise ValueError("WM4VLA network must expose an iterable net.blocks") from exc
    if not blocks:
        raise ValueError("WM4VLA network must contain at least one transformer block")

    for index, block in enumerate(blocks):
        self_attention = getattr(block, "self_attn", None)
        if not isinstance(self_attention, nn.Module) or not hasattr(
            self_attention, "attn_op"
        ):
            raise ValueError(
                f"net.blocks[{index}] must expose self_attn.attn_op"
            )
        if require_cross_attention:
            cross_attention = getattr(block, "cross_attn", None)
            if not isinstance(cross_attention, nn.Module) or not hasattr(
                cross_attention, "attn_op"
            ):
                raise ValueError(
                    f"net.blocks[{index}] must expose cross_attn.attn_op"
                )
            if hasattr(cross_attention, "k_img"):
                raise ValueError(
                    "WM4VLA K6 action-prefix cross-attention does not support extra "
                    f"image context (net.blocks[{index}])"
                )
    return blocks


def install_wm4vla_tree_self_attention_mode(net: nn.Module, mode: str) -> None:
    """Install a tree self-attention mode without changing checkpoint keys."""

    validate_wm4vla_tree_self_attention_mode(mode)
    if mode == FULL_SELF_ATTENTION_MODE:
        return

    blocks = _validated_blocks(net, require_cross_attention=False)
    # Construct all operators before mutation so unsupported environments fail
    # without leaving the model partially converted.
    operators = [WM4VLATreeJointFlexAttentionOp() for _ in blocks]
    for block, attention_op in zip(blocks, operators, strict=True):
        block.self_attn.register_module("attn_op", attention_op)


def install_wm4vla_k6_action_prefix_cross_attention(
    net: nn.Module,
    *,
    action_context_tokens: int = WM4VLA_K6_ACTION_SLOTS,
) -> None:
    """Install no-PAD K6 action-prefix cross-attention only."""

    blocks = _validated_blocks(net, require_cross_attention=True)
    operators = [
        WM4VLAK6ActionPrefixCrossAttentionOp(
            action_context_tokens=action_context_tokens
        )
        for _ in blocks
    ]
    for block, attention_op in zip(blocks, operators, strict=True):
        block.cross_attn.register_module("attn_op", attention_op)


def install_wm4vla_k6_tree_attention(
    net: nn.Module,
    mode: str = WM4VLA_TREE_JOINT_SELF_V1,
    *,
    action_context_tokens: int = WM4VLA_K6_ACTION_SLOTS,
) -> None:
    """Install the complete K6 tree-self/action-prefix attention pair."""

    validate_wm4vla_tree_self_attention_mode(mode)
    if mode == FULL_SELF_ATTENTION_MODE:
        return
    if action_context_tokens != WM4VLA_K6_ACTION_SLOTS:
        raise ValueError(
            f"K6 requires {WM4VLA_K6_ACTION_SLOTS} action slots, "
            f"got {action_context_tokens}"
        )

    blocks = _validated_blocks(net, require_cross_attention=True)
    # Preconstruct both sets to make installation atomic with respect to
    # validation and FlexAttention availability.
    self_operators = [WM4VLATreeJointFlexAttentionOp() for _ in blocks]
    cross_operators = [
        WM4VLAK6ActionPrefixCrossAttentionOp(
            action_context_tokens=action_context_tokens
        )
        for _ in blocks
    ]
    for block, self_attention_op, cross_attention_op in zip(
        blocks, self_operators, cross_operators, strict=True
    ):
        block.self_attn.register_module("attn_op", self_attention_op)
        block.cross_attn.register_module("attn_op", cross_attention_op)
