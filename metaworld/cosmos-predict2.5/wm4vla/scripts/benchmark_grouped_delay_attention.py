#!/usr/bin/env python3
"""Benchmark a grouped-delay, two-stream block-like prototype.

This file is intentionally standalone and is not imported by the DreamDojo
training path.  It compares two different attention semantics:

* ``dense``: K independent, bidirectional (prefix + future) branches.
* ``grouped``: one shared prefix stream plus K isolated future streams.  Prefix
  queries see only the prefix; each future query sees the prefix and its own
  future.  Both SDPA calls use ``attn_mask=None``.

By default, both paths continue through a shared LayerNorm + 4x GELU MLP
residual.  Dense evaluates it on K * (P+F) tokens, while grouped evaluates only
the P + K*F unique tokens.  ``--mlp-ratio 0`` retains attention-only behavior.

The dense path is a performance baseline, not a numerical reference.  K=1
grouped correctness is checked against a separate implementation of the same
prefix-causal semantics.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DreamDojoAttentionPrototype(nn.Module):
    """Attention plus optional block-like LayerNorm/GELU MLP residual."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_norm_eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError(f"model_dim={model_dim} must be divisible by num_heads={num_heads}")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.mlp_ratio = mlp_ratio
        self.mlp_hidden_dim = int(round(model_dim * mlp_ratio)) if mlp_ratio > 0 else 0

        self.q_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.out_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=qk_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=qk_norm_eps)
        if self.mlp_hidden_dim > 0:
            self.mlp_norm: nn.LayerNorm | None = nn.LayerNorm(model_dim)
            self.mlp_up: nn.Linear | None = nn.Linear(
                model_dim, self.mlp_hidden_dim, bias=False
            )
            self.mlp_down: nn.Linear | None = nn.Linear(
                self.mlp_hidden_dim, model_dim, bias=False
            )
        else:
            self.mlp_norm = None
            self.mlp_up = None
            self.mlp_down = None

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        leading = x.shape[:-1]
        q = self.q_proj(x).reshape(*leading, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(*leading, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(*leading, self.num_heads, self.head_dim)
        return self.q_norm(q), self.k_norm(k), v

    @staticmethod
    def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # Input layout is [batch, tokens, heads, head_dim].  There is deliberately
        # no attention mask: the grouping is expressed by separate SDPA calls.
        result = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
        )
        return result.transpose(1, 2).contiguous().flatten(2)

    def _mlp_residual(self, x: torch.Tensor) -> torch.Tensor:
        if self.mlp_norm is None:
            return x
        assert self.mlp_up is not None
        assert self.mlp_down is not None
        hidden = F.gelu(self.mlp_up(self.mlp_norm(x)), approximate="none")
        return x + self.mlp_down(hidden)

    def dense_bidirectional(self, branches: torch.Tensor) -> torch.Tensor:
        """K independent full-attention branches, shape [B*K, P+F, D]."""
        q, k, v = self._project(branches)
        attention_output = branches + self.out_proj(self._attention(q, k, v))
        return self._mlp_residual(attention_output)

    def grouped(
        self, prefix: torch.Tensor, futures: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One prefix plus K futures, with branch isolation and no dense mask.

        Args:
            prefix: [B, P, D]
            futures: [B, K, F, D]
        """
        if prefix.ndim != 3 or futures.ndim != 4:
            raise ValueError("expected prefix [B,P,D] and futures [B,K,F,D]")
        batch, branches, future_tokens, dim = futures.shape
        if prefix.shape[0] != batch or prefix.shape[-1] != dim or dim != self.model_dim:
            raise ValueError("prefix/future batch and hidden dimensions must match")

        # Pack all unique tokens so Q/K/V remain three large GEMMs rather than
        # six smaller prefix/future GEMMs.  Projection is token-wise, so this
        # packing does not introduce any cross-branch dependency.
        packed_input = torch.cat(
            (prefix, futures.reshape(batch, branches * future_tokens, dim)), dim=1
        )
        packed_q, packed_k, packed_v = self._project(packed_input)
        prefix_tokens = prefix.shape[1]
        prefix_q = packed_q[:, :prefix_tokens]
        prefix_k = packed_k[:, :prefix_tokens]
        prefix_v = packed_v[:, :prefix_tokens]
        prefix_context = self._attention(prefix_q, prefix_k, prefix_v)

        future_q = packed_q[:, prefix_tokens:].reshape(
            batch * branches, future_tokens, self.num_heads, self.head_dim
        )
        future_k = packed_k[:, prefix_tokens:].reshape(
            batch * branches, future_tokens, self.num_heads, self.head_dim
        )
        future_v = packed_v[:, prefix_tokens:].reshape(
            batch * branches, future_tokens, self.num_heads, self.head_dim
        )

        # Expand only K/V.  Prefix queries were already evaluated exactly once.
        shared_k = (
            prefix_k[:, None]
            .expand(batch, branches, prefix_tokens, self.num_heads, self.head_dim)
            .reshape(batch * branches, prefix_tokens, self.num_heads, self.head_dim)
        )
        shared_v = (
            prefix_v[:, None]
            .expand(batch, branches, prefix_tokens, self.num_heads, self.head_dim)
            .reshape(batch * branches, prefix_tokens, self.num_heads, self.head_dim)
        )
        future_context = self._attention(
            future_q,
            torch.cat((shared_k, future_k), dim=1),
            torch.cat((shared_v, future_v), dim=1),
        )
        packed_context = torch.cat(
            (prefix_context, future_context.reshape(batch, branches * future_tokens, dim)),
            dim=1,
        )
        projected_context = self.out_proj(packed_context)
        prefix_attention_output = prefix + projected_context[:, :prefix_tokens]
        future_attention_output = futures + projected_context[:, prefix_tokens:].reshape(
            batch, branches, future_tokens, dim
        )
        if self.mlp_norm is None:
            return prefix_attention_output, future_attention_output

        # The MLP is token-wise. Pack only the unique prefix and future tokens so
        # LayerNorm/up/GELU/down are each launched once without recomputing K
        # copies of the prefix.
        packed_attention_output = torch.cat(
            (
                prefix_attention_output,
                future_attention_output.reshape(batch, branches * future_tokens, dim),
            ),
            dim=1,
        )
        packed_block_output = self._mlp_residual(packed_attention_output)
        prefix_output = packed_block_output[:, :prefix_tokens]
        future_output = packed_block_output[:, prefix_tokens:].reshape(
            batch, branches, future_tokens, dim
        )
        return prefix_output, future_output

    def causal_reference(
        self, prefix: torch.Tensor, future: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Independent K=1 reference for the grouped prefix-causal semantics."""
        prefix_tokens = prefix.shape[1]
        joined = torch.cat((prefix, future), dim=1)
        q, k, v = self._project(joined)

        prefix_context = self._attention(
            q[:, :prefix_tokens], k[:, :prefix_tokens], v[:, :prefix_tokens]
        )
        future_context = self._attention(q[:, prefix_tokens:], k, v)

        # A single output projection makes this implementation independent from
        # grouped(), while retaining the same token-wise mathematical operation.
        context = torch.cat((prefix_context, future_context), dim=1)
        attention_output = joined + self.out_proj(context)
        output = self._mlp_residual(attention_output)
        return output[:, :prefix_tokens], output[:, prefix_tokens:]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="cuda, cuda:N, or cpu")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--k", type=int, nargs="+", default=(1, 6), dest="k_values")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--model-dim", type=int, default=2048)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument(
        "--mlp-ratio",
        type=float,
        default=4.0,
        help="LayerNorm/GELU MLP expansion ratio; 0 reproduces attention-only mode",
    )
    parser.add_argument("--prefix-tokens", type=int, default=256)
    parser.add_argument("--future-tokens", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--sdpa-backend", choices=("auto", "flash", "math"), default="auto"
    )
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--rtol", type=float, default=None)
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--json-only", action="store_true")
    return parser.parse_args(argv)


def resolve_dtype(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


@contextlib.contextmanager
def requested_sdpa_backend(name: str, device: torch.device) -> Iterator[None]:
    if name == "auto":
        yield
        return
    if device.type != "cuda":
        if name == "flash":
            raise RuntimeError("--sdpa-backend flash requires a CUDA device")
        yield
        return

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        backend = (
            SDPBackend.FLASH_ATTENTION if name == "flash" else SDPBackend.MATH
        )
        with sdpa_kernel(backends=[backend]):
            yield
    except ImportError:
        # Compatibility fallback for older PyTorch versions.
        with torch.backends.cuda.sdp_kernel(
            enable_flash=name == "flash",
            enable_math=name == "math",
            enable_mem_efficient=False,
        ):
            yield


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)


def max_abs(tensor: torch.Tensor | None) -> float:
    if tensor is None or tensor.numel() == 0:
        return 0.0
    return float(tensor.detach().abs().max().float().cpu())


def comparison(
    actual: torch.Tensor, expected: torch.Tensor, *, atol: float, rtol: float
) -> dict[str, Any]:
    delta = max_abs(actual.detach().float() - expected.detach().float())
    scale = max(max_abs(expected), torch.finfo(torch.float32).tiny)
    return {
        "pass": bool(torch.allclose(actual, expected, atol=atol, rtol=rtol)),
        "max_abs": delta,
        "max_abs_over_reference_max": delta / scale,
    }


def gradient_comparison(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    relative_l2_tolerance: float,
    cosine_min: float,
    norm_ratio_tolerance: float,
) -> dict[str, Any]:
    """Compare gradients without letting a large absolute tolerance hide zeros.

    BF16 output tolerances such as ``atol=0.05`` are much larger than typical
    parameter gradients.  Elementwise ``allclose`` alone can therefore accept
    an all-zero gradient.  The scale-aware checks below make that failure mode
    explicit while retaining the elementwise diagnostic.
    """

    result = comparison(actual, expected, atol=atol, rtol=rtol)
    actual_f = actual.detach().float().reshape(-1)
    expected_f = expected.detach().float().reshape(-1)
    difference_f = actual_f - expected_f
    actual_norm = float(torch.linalg.vector_norm(actual_f).cpu())
    expected_norm = float(torch.linalg.vector_norm(expected_f).cpu())
    difference_norm = float(torch.linalg.vector_norm(difference_f).cpu())
    tiny = torch.finfo(torch.float32).tiny

    relative_l2 = difference_norm / max(expected_norm, tiny)
    if actual_norm <= tiny and expected_norm <= tiny:
        cosine = 1.0
        norm_ratio = 1.0
    elif actual_norm <= tiny or expected_norm <= tiny:
        cosine = 0.0
        norm_ratio = actual_norm / max(expected_norm, tiny)
    else:
        cosine = float(
            torch.dot(actual_f, expected_f).div(actual_norm * expected_norm).cpu()
        )
        norm_ratio = actual_norm / expected_norm

    scale_aware_pass = (
        math.isfinite(relative_l2)
        and math.isfinite(cosine)
        and math.isfinite(norm_ratio)
        and relative_l2 <= relative_l2_tolerance
        and cosine >= cosine_min
        and abs(norm_ratio - 1.0) <= norm_ratio_tolerance
    )
    result.update(
        {
            "pass": bool(result["pass"] and scale_aware_pass),
            "actual_l2": actual_norm,
            "reference_l2": expected_norm,
            "relative_l2_error": relative_l2,
            "relative_l2_tolerance": relative_l2_tolerance,
            "cosine_similarity": cosine,
            "cosine_min": cosine_min,
            "norm_ratio": norm_ratio,
            "norm_ratio_tolerance": norm_ratio_tolerance,
            "scale_aware_pass": scale_aware_pass,
        }
    )
    return result


def weighted_grouped_loss(
    prefix_output: torch.Tensor, future_output: torch.Tensor, branches: int
) -> torch.Tensor:
    logical_elements = branches * (
        prefix_output.numel() + future_output.numel() // branches
    )
    return (
        branches * prefix_output.square().sum() + future_output.square().sum()
    ) / logical_elements


def validate_causal_k1(
    module: DreamDojoAttentionPrototype,
    *,
    batch_size: int,
    prefix_tokens: int,
    future_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    gradient_relative_l2_tolerance: float,
    gradient_cosine_min: float,
    gradient_norm_ratio_tolerance: float,
    sdpa_backend: str,
) -> dict[str, Any]:
    shape_prefix = (batch_size, prefix_tokens, module.model_dim)
    shape_future = (batch_size, future_tokens, module.model_dim)
    base_prefix = torch.randn(shape_prefix, device=device, dtype=dtype)
    base_future = torch.randn(shape_future, device=device, dtype=dtype)
    parameters = tuple(module.parameters())
    parameter_names = tuple(name for name, _ in module.named_parameters())

    grouped_prefix = base_prefix.detach().clone().requires_grad_(True)
    grouped_future = base_future.detach().clone().requires_grad_(True)
    with requested_sdpa_backend(sdpa_backend, device):
        grouped_prefix_out, grouped_future_out = module.grouped(
            grouped_prefix, grouped_future[:, None]
        )
        grouped_future_out = grouped_future_out[:, 0]
        grouped_loss = grouped_prefix_out.float().square().mean()
        grouped_loss = grouped_loss + grouped_future_out.float().square().mean()
        grouped_grads = torch.autograd.grad(
            grouped_loss, (grouped_prefix, grouped_future, *parameters)
        )

    reference_prefix = base_prefix.detach().clone().requires_grad_(True)
    reference_future = base_future.detach().clone().requires_grad_(True)
    with requested_sdpa_backend(sdpa_backend, device):
        reference_prefix_out, reference_future_out = module.causal_reference(
            reference_prefix, reference_future
        )
        reference_loss = reference_prefix_out.float().square().mean()
        reference_loss = reference_loss + reference_future_out.float().square().mean()
        reference_grads = torch.autograd.grad(
            reference_loss, (reference_prefix, reference_future, *parameters)
        )

    output_checks = {
        "prefix": comparison(
            grouped_prefix_out, reference_prefix_out, atol=atol, rtol=rtol
        ),
        "future": comparison(
            grouped_future_out, reference_future_out, atol=atol, rtol=rtol
        ),
    }
    gradient_names = ("input.prefix", "input.future") + tuple(
        f"parameter.{name}" for name in parameter_names
    )
    gradient_checks = {
        name: gradient_comparison(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
            relative_l2_tolerance=gradient_relative_l2_tolerance,
            cosine_min=gradient_cosine_min,
            norm_ratio_tolerance=gradient_norm_ratio_tolerance,
        )
        for name, actual, expected in zip(
            gradient_names, grouped_grads, reference_grads, strict=True
        )
    }
    zero_guard_reference = reference_grads[0]
    zero_guard_comparison = gradient_comparison(
        torch.zeros_like(zero_guard_reference),
        zero_guard_reference,
        atol=atol,
        rtol=rtol,
        relative_l2_tolerance=gradient_relative_l2_tolerance,
        cosine_min=gradient_cosine_min,
        norm_ratio_tolerance=gradient_norm_ratio_tolerance,
    )
    zero_gradient_guard = {
        "pass": not zero_guard_comparison["pass"],
        "reference": "input.prefix",
        "all_zero_candidate_rejected": not zero_guard_comparison["pass"],
        "diagnostic": zero_guard_comparison,
    }
    passed = all(check["pass"] for check in output_checks.values()) and all(
        check["pass"] for check in gradient_checks.values()
    ) and zero_gradient_guard["pass"]
    return {
        "pass": passed,
        "reference": "independent prefix-causal K=1 implementation (not dense bidirectional)",
        "atol": atol,
        "rtol": rtol,
        "gradient_scale_aware_thresholds": {
            "relative_l2_tolerance": gradient_relative_l2_tolerance,
            "cosine_min": gradient_cosine_min,
            "norm_ratio_tolerance": gradient_norm_ratio_tolerance,
        },
        "outputs": output_checks,
        "gradients": gradient_checks,
        "zero_gradient_guard": zero_gradient_guard,
    }


def validate_isolation(
    module: DreamDojoAttentionPrototype,
    *,
    branches: int,
    batch_size: int,
    prefix_tokens: int,
    future_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    isolation_atol: float,
    sdpa_backend: str,
) -> dict[str, Any]:
    prefix = torch.randn(
        batch_size, prefix_tokens, module.model_dim, device=device, dtype=dtype
    )
    futures = torch.randn(
        batch_size, branches, future_tokens, module.model_dim, device=device, dtype=dtype
    )
    changed_branch = branches - 1

    with torch.no_grad(), requested_sdpa_backend(sdpa_backend, device):
        prefix_out, futures_out = module.grouped(prefix, futures)
        modified = futures.clone()
        modified[:, changed_branch].add_(
            0.5 * torch.randn_like(modified[:, changed_branch])
        )
        modified_prefix_out, modified_futures_out = module.grouped(prefix, modified)

    other_branch_delta = 0.0
    if branches > 1:
        other_indices = [index for index in range(branches) if index != changed_branch]
        other_branch_delta = max_abs(
            futures_out[:, other_indices] - modified_futures_out[:, other_indices]
        )
    prefix_delta = max_abs(prefix_out - modified_prefix_out)
    changed_branch_delta = max_abs(
        futures_out[:, changed_branch] - modified_futures_out[:, changed_branch]
    )

    grad_prefix = prefix.detach().clone().requires_grad_(True)
    grad_futures = futures.detach().clone().requires_grad_(True)
    with requested_sdpa_backend(sdpa_backend, device):
        _, grad_future_out = module.grouped(grad_prefix, grad_futures)
        selected_loss = grad_future_out[:, changed_branch].float().square().mean()
        selected_prefix_grad, selected_future_grad = torch.autograd.grad(
            selected_loss, (grad_prefix, grad_futures)
        )

    other_grad = 0.0
    if branches > 1:
        other_indices = [index for index in range(branches) if index != changed_branch]
        other_grad = max_abs(selected_future_grad[:, other_indices])
    selected_grad = max_abs(selected_future_grad[:, changed_branch])
    selected_prefix_grad_max = max_abs(selected_prefix_grad)

    prefix_only_input = prefix.detach().clone().requires_grad_(True)
    prefix_only_futures = futures.detach().clone().requires_grad_(True)
    with requested_sdpa_backend(sdpa_backend, device):
        prefix_only_out, _ = module.grouped(prefix_only_input, prefix_only_futures)
        prefix_only_loss = prefix_only_out.float().square().mean()
        (future_grad_from_prefix_loss,) = torch.autograd.grad(
            prefix_only_loss,
            (prefix_only_futures,),
            allow_unused=True,
        )
    prefix_loss_future_grad = max_abs(future_grad_from_prefix_loss)

    checks = {
        "modified_future_does_not_change_prefix": {
            "pass": prefix_delta <= isolation_atol,
            "max_abs": prefix_delta,
        },
        "modified_future_does_not_change_other_futures": {
            "pass": other_branch_delta <= isolation_atol,
            "max_abs": other_branch_delta,
            "not_applicable_for_k1": branches == 1,
        },
        "modified_future_changes_itself": {
            "pass": changed_branch_delta > isolation_atol,
            "max_abs": changed_branch_delta,
        },
        "selected_future_loss_has_no_other_future_gradient": {
            "pass": other_grad <= isolation_atol,
            "max_abs": other_grad,
            "not_applicable_for_k1": branches == 1,
        },
        "selected_future_loss_uses_selected_future": {
            "pass": selected_grad > 0.0,
            "max_abs": selected_grad,
        },
        "selected_future_loss_uses_prefix": {
            "pass": selected_prefix_grad_max > 0.0,
            "max_abs": selected_prefix_grad_max,
        },
        "prefix_loss_has_no_future_gradient": {
            "pass": prefix_loss_future_grad <= isolation_atol,
            "max_abs": prefix_loss_future_grad,
        },
    }
    return {
        "pass": all(check["pass"] for check in checks.values()),
        "changed_branch": changed_branch,
        "isolation_atol": isolation_atol,
        "checks": checks,
    }


def benchmark_mode(
    module: DreamDojoAttentionPrototype,
    *,
    mode: str,
    branches: int,
    batch_size: int,
    prefix_tokens: int,
    future_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iterations: int,
    sdpa_backend: str,
) -> dict[str, Any]:
    if mode == "dense_bidirectional":
        inputs: tuple[torch.Tensor, ...] = (
            torch.randn(
                batch_size * branches,
                prefix_tokens + future_tokens,
                module.model_dim,
                device=device,
                dtype=dtype,
                requires_grad=True,
            ),
        )
    elif mode == "grouped_two_stream":
        inputs = (
            torch.randn(
                batch_size,
                prefix_tokens,
                module.model_dim,
                device=device,
                dtype=dtype,
                requires_grad=True,
            ),
            torch.randn(
                batch_size,
                branches,
                future_tokens,
                module.model_dim,
                device=device,
                dtype=dtype,
                requires_grad=True,
            ),
        )
    else:
        raise ValueError(f"unknown benchmark mode: {mode}")

    def one_step() -> None:
        module.zero_grad(set_to_none=True)
        for tensor in inputs:
            tensor.grad = None
        if mode == "dense_bidirectional":
            output = module.dense_bidirectional(inputs[0])
            loss = output.square().mean()
        else:
            prefix_output, future_output = module.grouped(inputs[0], inputs[1])
            loss = weighted_grouped_loss(prefix_output, future_output, branches)
        loss.backward()

    with requested_sdpa_backend(sdpa_backend, device):
        for _ in range(warmup):
            one_step()
        synchronize(device)

        module.zero_grad(set_to_none=True)
        for tensor in inputs:
            tensor.grad = None
        clear_cuda(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            start_allocated = torch.cuda.memory_allocated(device)
            start_reserved = torch.cuda.memory_reserved(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            for _ in range(iterations):
                one_step()
            end_event.record()
            synchronize(device)
            elapsed_ms = float(start_event.elapsed_time(end_event))
            peak_allocated = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
        else:
            start_allocated = start_reserved = peak_allocated = peak_reserved = None
            start_time = time.perf_counter()
            for _ in range(iterations):
                one_step()
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    module.zero_grad(set_to_none=True)
    for tensor in inputs:
        tensor.grad = None
    result = {
        "mode": mode,
        "includes": "forward + backward; parameter and input gradients",
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "milliseconds_per_iteration": elapsed_ms / iterations,
        "iterations_per_second": 1000.0 * iterations / elapsed_ms,
        "peak_memory": None,
    }
    if device.type == "cuda":
        assert start_allocated is not None
        assert start_reserved is not None
        assert peak_allocated is not None
        assert peak_reserved is not None
        result["peak_memory"] = {
            "allocated_bytes": peak_allocated,
            "allocated_mib": peak_allocated / (1024.0**2),
            "allocated_delta_bytes": peak_allocated - start_allocated,
            "allocated_delta_mib": (peak_allocated - start_allocated) / (1024.0**2),
            "reserved_bytes": peak_reserved,
            "reserved_mib": peak_reserved / (1024.0**2),
            "reserved_delta_bytes": peak_reserved - start_reserved,
            "reserved_delta_mib": (peak_reserved - start_reserved) / (1024.0**2),
        }
    return result


def analytical_counts(
    branches: int,
    prefix_tokens: int,
    future_tokens: int,
    model_dim: int,
    mlp_ratio: float,
) -> dict[str, Any]:
    dense_projection_tokens = branches * (prefix_tokens + future_tokens)
    grouped_projection_tokens = prefix_tokens + branches * future_tokens
    mlp_hidden_dim = int(round(model_dim * mlp_ratio)) if mlp_ratio > 0 else 0
    dense_attention_pairs = branches * (prefix_tokens + future_tokens) ** 2
    grouped_attention_pairs = prefix_tokens**2 + branches * future_tokens * (
        prefix_tokens + future_tokens
    )
    return {
        "projection_tokens": {
            "dense": dense_projection_tokens,
            "grouped": grouped_projection_tokens,
            "grouped_over_dense": grouped_projection_tokens / dense_projection_tokens,
        },
        "attention_query_key_pairs_per_head": {
            "dense": dense_attention_pairs,
            "grouped": grouped_attention_pairs,
            "grouped_over_dense": grouped_attention_pairs / dense_attention_pairs,
        },
        "mlp": {
            "enabled": mlp_hidden_dim > 0,
            "hidden_dim": mlp_hidden_dim,
            "dense_tokens": dense_projection_tokens if mlp_hidden_dim > 0 else 0,
            "grouped_tokens": grouped_projection_tokens if mlp_hidden_dim > 0 else 0,
            "grouped_over_dense": (
                grouped_projection_tokens / dense_projection_tokens
                if mlp_hidden_dim > 0
                else None
            ),
        },
        "warning": "These counts cover this block-like prototype, not an exact DreamDojo block or end-to-end training.",
    }


def environment_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device": str(device),
    }
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(index),
                "gpu_capability": list(torch.cuda.get_device_capability(index)),
                "gpu_total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
            }
        )
    return info


def validate_arguments(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> None:
    positive = {
        "batch_size": args.batch_size,
        "model_dim": args.model_dim,
        "num_heads": args.num_heads,
        "prefix_tokens": args.prefix_tokens,
        "future_tokens": args.future_tokens,
        "iters": args.iters,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if any(value <= 0 for value in args.k_values):
        raise ValueError("every --k value must be positive")
    if args.model_dim % args.num_heads != 0:
        raise ValueError("--model-dim must be divisible by --num-heads")
    if not math.isfinite(args.mlp_ratio) or args.mlp_ratio < 0:
        raise ValueError("--mlp-ratio must be finite and non-negative")
    if 0 < args.mlp_ratio and round(args.model_dim * args.mlp_ratio) < 1:
        raise ValueError("--mlp-ratio produces an empty hidden dimension")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if args.sdpa_backend == "flash" and dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Flash SDPA requires --dtype bf16 or fp16")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype)
    validate_arguments(args, device, dtype)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("highest")

    if args.atol is None:
        atol = 5.0e-2 if dtype == torch.bfloat16 else (2.0e-2 if dtype == torch.float16 else 2.0e-5)
    else:
        atol = args.atol
    if args.rtol is None:
        rtol = 5.0e-2 if dtype == torch.bfloat16 else (2.0e-2 if dtype == torch.float16 else 2.0e-5)
    else:
        rtol = args.rtol
    isolation_atol = 1.0e-5 if dtype in (torch.bfloat16, torch.float16) else 1.0e-7
    if dtype == torch.bfloat16:
        gradient_relative_l2_tolerance = 1.0e-1
        gradient_cosine_min = 0.99
        gradient_norm_ratio_tolerance = 1.0e-1
    elif dtype == torch.float16:
        gradient_relative_l2_tolerance = 5.0e-2
        gradient_cosine_min = 0.995
        gradient_norm_ratio_tolerance = 5.0e-2
    else:
        gradient_relative_l2_tolerance = 1.0e-4
        gradient_cosine_min = 0.99999
        gradient_norm_ratio_tolerance = 1.0e-3

    result: dict[str, Any] = {
        "schema_version": 2,
        "semantics": {
            "dense_bidirectional": "K independent 512-token-style branches; every query sees prefix and future",
            "grouped_two_stream": "prefix sees prefix only; each future sees shared prefix plus its own future",
            "numerical_equivalence_claim": False,
            "correctness_reference": "K=1 grouped is compared only with the same prefix-causal semantics",
            "mask": "attn_mask=None in both grouped SDPA calls",
        },
        "scope": {
            "included": [
                "Q/K/V/out projections",
                "per-head Q/K RMSNorm",
                "residual add",
                "SDPA forward and backward",
            ]
            + (
                ["shared LayerNorm + GELU MLP residual on unique tokens"]
                if args.mlp_ratio > 0
                else []
            ),
            "excluded": [
                "cross-attention conditioning",
                "AdaLN/modulation and gating",
                "RoPE implementation cost",
                "FSDP/optimizer/communication",
                "activation checkpointing",
                "VAE/data pipeline",
            ]
            + (["MLP (--mlp-ratio 0)"] if args.mlp_ratio == 0 else []),
        },
        "environment": environment_info(device),
        "config": {
            "batch_size": args.batch_size,
            "model_dim": args.model_dim,
            "num_heads": args.num_heads,
            "head_dim": args.model_dim // args.num_heads,
            "mlp_ratio": args.mlp_ratio,
            "mlp_hidden_dim": (
                int(round(args.model_dim * args.mlp_ratio))
                if args.mlp_ratio > 0
                else 0
            ),
            "prefix_tokens": args.prefix_tokens,
            "future_tokens": args.future_tokens,
            "k_values": list(dict.fromkeys(args.k_values)),
            "dtype": args.dtype,
            "sdpa_backend": args.sdpa_backend,
            "warmup": args.warmup,
            "iterations": args.iters,
            "seed": args.seed,
        },
        "correctness": None,
        "runs": [],
    }

    unique_k = list(dict.fromkeys(args.k_values))
    correctness_pass = True
    if not args.skip_correctness:
        validation_model = DreamDojoAttentionPrototype(
            args.model_dim, args.num_heads, args.mlp_ratio
        ).to(device=device, dtype=dtype)
        validation_model.eval()
        causal = validate_causal_k1(
            validation_model,
            batch_size=args.batch_size,
            prefix_tokens=args.prefix_tokens,
            future_tokens=args.future_tokens,
            device=device,
            dtype=dtype,
            atol=atol,
            rtol=rtol,
            gradient_relative_l2_tolerance=gradient_relative_l2_tolerance,
            gradient_cosine_min=gradient_cosine_min,
            gradient_norm_ratio_tolerance=gradient_norm_ratio_tolerance,
            sdpa_backend=args.sdpa_backend,
        )
        isolation = {
            str(branches): validate_isolation(
                validation_model,
                branches=branches,
                batch_size=args.batch_size,
                prefix_tokens=args.prefix_tokens,
                future_tokens=args.future_tokens,
                device=device,
                dtype=dtype,
                isolation_atol=isolation_atol,
                sdpa_backend=args.sdpa_backend,
            )
            for branches in unique_k
        }
        correctness_pass = causal["pass"] and all(
            check["pass"] for check in isolation.values()
        )
        result["correctness"] = {
            "pass": correctness_pass,
            "causal_k1_parity": causal,
            "isolation_by_k": isolation,
        }
        del validation_model
        clear_cuda(device)

    for branches in unique_k:
        module = DreamDojoAttentionPrototype(
            args.model_dim, args.num_heads, args.mlp_ratio
        ).to(device=device, dtype=dtype)
        module.train()
        dense = benchmark_mode(
            module,
            mode="dense_bidirectional",
            branches=branches,
            batch_size=args.batch_size,
            prefix_tokens=args.prefix_tokens,
            future_tokens=args.future_tokens,
            device=device,
            dtype=dtype,
            warmup=args.warmup,
            iterations=args.iters,
            sdpa_backend=args.sdpa_backend,
        )
        clear_cuda(device)
        grouped = benchmark_mode(
            module,
            mode="grouped_two_stream",
            branches=branches,
            batch_size=args.batch_size,
            prefix_tokens=args.prefix_tokens,
            future_tokens=args.future_tokens,
            device=device,
            dtype=dtype,
            warmup=args.warmup,
            iterations=args.iters,
            sdpa_backend=args.sdpa_backend,
        )
        dense_ms = dense["milliseconds_per_iteration"]
        grouped_ms = grouped["milliseconds_per_iteration"]
        comparison_result: dict[str, Any] = {
            "speedup_dense_over_grouped": dense_ms / grouped_ms,
            "time_reduction_fraction": 1.0 - grouped_ms / dense_ms,
        }
        if dense["peak_memory"] is not None and grouped["peak_memory"] is not None:
            dense_peak = dense["peak_memory"]["allocated_bytes"]
            grouped_peak = grouped["peak_memory"]["allocated_bytes"]
            comparison_result.update(
                {
                    "peak_allocated_grouped_over_dense": grouped_peak / dense_peak,
                    "peak_allocated_reduction_fraction": 1.0 - grouped_peak / dense_peak,
                }
            )
        result["runs"].append(
            {
                "k": branches,
                "analytical": analytical_counts(
                    branches,
                    args.prefix_tokens,
                    args.future_tokens,
                    args.model_dim,
                    args.mlp_ratio,
                ),
                "dense": dense,
                "grouped": grouped,
                "comparison": comparison_result,
            }
        )
        del module
        clear_cuda(device)

    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded + "\n", encoding="utf-8")

    if args.json_only:
        print(encoded)
    else:
        correctness_text = (
            "SKIPPED"
            if args.skip_correctness
            else ("PASS" if correctness_pass else "FAIL")
        )
        print(f"Correctness: {correctness_text}")
        print(
            "Dense timing is a bidirectional performance baseline; it is not "
            "numerically equivalent to grouped prefix-causal attention."
        )
        for run in result["runs"]:
            print(
                f"K={run['k']}: dense={run['dense']['milliseconds_per_iteration']:.3f} ms, "
                f"grouped={run['grouped']['milliseconds_per_iteration']:.3f} ms, "
                f"speedup={run['comparison']['speedup_dense_over_grouped']:.3f}x"
            )
            if run["dense"]["peak_memory"] is not None:
                print(
                    "  peak allocated: "
                    f"dense={run['dense']['peak_memory']['allocated_mib']:.1f} MiB, "
                    f"grouped={run['grouped']['peak_memory']['allocated_mib']:.1f} MiB"
                )
        if args.json_out is not None:
            print(f"JSON: {args.json_out}")
        else:
            print("Use --json-only or --json-out PATH for machine-readable output.")

    return 0 if correctness_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
