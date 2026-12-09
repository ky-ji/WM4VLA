#!/usr/bin/env python3
"""Benchmark a VLASH-style block-sparse shared-delay attention mask.

The benchmark models DreamDojo's two latent temporal slices at 256x256:

* one 256-token conditional-frame prefix;
* K isolated 256-token future branches, one for each delay.

The numerical baseline repeats the prefix K times and evaluates K independent
prefix-causal branches.  The packed path stores the prefix once and uses a
PyTorch FlexAttention ``BlockMask`` with the VLASH pattern:

* prefix queries see prefix keys only;
* future branch d sees prefix keys and keys from future branch d;
* no future branch can see another future branch.

Unlike ``benchmark_grouped_delay_attention.py``, the packed path here is a
literal attention-mask implementation.  Both paths include Q/K/V/out
projections, Q/K RMSNorm, a residual connection, and a 4x GELU MLP.  The loss
is computed only on future tokens, matching video-to-world training where the
conditional-frame loss is masked.

This remains a block-level feasibility benchmark.  It does not establish that
changing DreamDojo's bidirectional self-attention to prefix-causal attention is
quality-neutral, nor does it include VAE, cross-attention, FSDP, or optimizer
costs.  In particular, production DreamDojo must make action cross-attention
query-aware and delay/AdaLN modulation token-wise before a hidden prefix can be
shared across delay branches.  Timing retains the allocator cache populated by
warmup; peak allocated memory is measured by a separate untimed step.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _max_abs(tensor: torch.Tensor | None) -> float:
    if tensor is None or tensor.numel() == 0:
        return 0.0
    return float(tensor.detach().abs().max().float().cpu())


def _tensor_comparison(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    actual_f = actual.detach().float()
    expected_f = expected.detach().float()
    difference = actual_f - expected_f
    reference_norm = float(torch.linalg.vector_norm(expected_f).cpu())
    difference_norm = float(torch.linalg.vector_norm(difference).cpu())
    relative_l2 = difference_norm / max(reference_norm, torch.finfo(torch.float32).tiny)
    return {
        "pass": bool(torch.allclose(actual, expected, atol=atol, rtol=rtol)),
        "max_abs": _max_abs(difference),
        "relative_l2_error": relative_l2,
    }


def _gradient_comparison(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    relative_l2_tolerance: float,
    cosine_min: float,
    norm_ratio_tolerance: float,
) -> dict[str, Any]:
    result = _tensor_comparison(actual, expected, atol=atol, rtol=rtol)
    actual_f = actual.detach().float().reshape(-1)
    expected_f = expected.detach().float().reshape(-1)
    actual_norm = float(torch.linalg.vector_norm(actual_f).cpu())
    expected_norm = float(torch.linalg.vector_norm(expected_f).cpu())
    difference_norm = float(torch.linalg.vector_norm(actual_f - expected_f).cpu())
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
    reference_nonzero = expected_norm > tiny
    scale_aware_pass = (
        reference_nonzero
        and math.isfinite(relative_l2)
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
            "reference_nonzero": reference_nonzero,
            "scale_aware_pass": scale_aware_pass,
        }
    )
    return result


class VLASHMaskPrototype(nn.Module):
    """One DreamDojo-width transformer block with two equivalent layouts."""

    def __init__(self, model_dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for rotary position encoding")
        self.mlp_hidden_dim = int(round(model_dim * mlp_ratio))
        self.q_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.out_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1.0e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1.0e-6)
        self.mlp_norm = nn.LayerNorm(model_dim)
        self.mlp_up = nn.Linear(model_dim, self.mlp_hidden_dim, bias=False)
        self.mlp_down = nn.Linear(self.mlp_hidden_dim, model_dim, bias=False)
        self.register_buffer(
            "rope_inv_freq",
            1.0
            / (
                10_000.0
                ** (
                    torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                    / self.head_dim
                )
            ),
            persistent=False,
        )

    def _apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply branch-local 1D RoPE; production uses DreamDojo's 3D RoPE."""
        angles = torch.outer(positions.float(), self.rope_inv_freq.float())
        cosine = angles.cos().to(dtype=q.dtype)[None, :, None, :]
        sine = angles.sin().to(dtype=q.dtype)[None, :, None, :]

        def rotate(x: torch.Tensor) -> torch.Tensor:
            first, second = x.chunk(2, dim=-1)
            return torch.cat(
                (first * cosine - second * sine, first * sine + second * cosine),
                dim=-1,
            )

        return rotate(q), rotate(k)

    def _project(
        self, x: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        leading = x.shape[:-1]
        shape = (*leading, self.num_heads, self.head_dim)
        q = self.q_norm(self.q_proj(x).reshape(shape))
        k = self.k_norm(self.k_proj(x).reshape(shape))
        v = self.v_proj(x).reshape(shape)
        q, k = self._apply_rope(q, k, positions)
        return q, k, v

    def _mlp_residual(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.mlp_up(self.mlp_norm(x)), approximate="none")
        return x + self.mlp_down(hidden)

    def independent_flex(
        self,
        prefix: torch.Tensor,
        futures: torch.Tensor,
        *,
        block_mask: Any,
        flex_op: Callable[..., torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """K independent K=1 Flex branches with repeated prefixes."""
        batch, branches, future_tokens, dim = futures.shape
        prefix_tokens = prefix.shape[1]
        repeated_prefix = (
            prefix[:, None]
            .expand(batch, branches, prefix_tokens, dim)
            .reshape(batch * branches, prefix_tokens, dim)
        )
        future_flat = futures.reshape(batch * branches, future_tokens, dim)
        joined = torch.cat((repeated_prefix, future_flat), dim=1)
        positions = torch.arange(joined.shape[1], device=joined.device)
        q, k, v = self._project(joined, positions)
        context = flex_op(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            block_mask=block_mask,
        )
        context = context.transpose(1, 2).contiguous().flatten(2)
        output = self._mlp_residual(joined + self.out_proj(context))
        prefix_output = output[:, :prefix_tokens].reshape(
            batch, branches, prefix_tokens, dim
        )
        future_output = output[:, prefix_tokens:].reshape(
            batch, branches, future_tokens, dim
        )
        return prefix_output, future_output

    def packed_flex(
        self,
        prefix: torch.Tensor,
        futures: torch.Tensor,
        *,
        block_mask: Any,
        flex_op: Callable[..., torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One packed sequence evaluated with a literal FlexAttention BlockMask."""
        batch, branches, future_tokens, dim = futures.shape
        prefix_tokens = prefix.shape[1]
        packed = torch.cat(
            (prefix, futures.reshape(batch, branches * future_tokens, dim)), dim=1
        )
        prefix_positions = torch.arange(prefix_tokens, device=packed.device)
        future_positions = torch.arange(
            prefix_tokens,
            prefix_tokens + future_tokens,
            device=packed.device,
        ).repeat(branches)
        positions = torch.cat((prefix_positions, future_positions))
        q, k, v = self._project(packed, positions)
        context = flex_op(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            block_mask=block_mask,
        )
        context = context.transpose(1, 2).contiguous().flatten(2)
        output = self._mlp_residual(packed + self.out_proj(context))
        prefix_output = output[:, :prefix_tokens]
        future_output = output[:, prefix_tokens:].reshape(
            batch, branches, future_tokens, dim
        )
        return prefix_output, future_output


def _make_flex_components(
    *,
    prefix_tokens: int,
    future_tokens: int,
    branches: int,
    device: torch.device,
    block_size: int,
) -> tuple[Any, Callable[..., torch.Tensor]]:
    try:
        from torch.nn.attention.flex_attention import (
            create_block_mask,
            flex_attention,
        )
    except ImportError as exc:
        raise RuntimeError("PyTorch FlexAttention is required") from exc

    total_tokens = prefix_tokens + branches * future_tokens

    def mask_mod(
        batch_index: torch.Tensor,
        head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        del batch_index, head_index
        query_is_prefix = query_index < prefix_tokens
        key_is_prefix = key_index < prefix_tokens
        query_branch = (query_index - prefix_tokens) // future_tokens
        key_branch = (key_index - prefix_tokens) // future_tokens
        same_future_branch = query_branch == key_branch
        return (query_is_prefix & key_is_prefix) | (
            (~query_is_prefix) & (key_is_prefix | same_future_branch)
        )

    block_mask = create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=total_tokens,
        KV_LEN=total_tokens,
        device=str(device),
        BLOCK_SIZE=block_size,
    )
    compiled_flex = torch.compile(flex_attention, dynamic=False)
    return block_mask, compiled_flex


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)


def _validate_parity(
    module: VLASHMaskPrototype,
    *,
    prefix: torch.Tensor,
    futures: torch.Tensor,
    independent_block_mask: Any,
    packed_block_mask: Any,
    flex_op: Callable[..., torch.Tensor],
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    parameters = tuple(module.parameters())
    parameter_names = tuple(name for name, _ in module.named_parameters())

    if prefix.dtype == torch.bfloat16:
        relative_l2_tolerance = 0.12
        cosine_min = 0.985
        norm_ratio_tolerance = 0.12
    elif prefix.dtype == torch.float16:
        relative_l2_tolerance = 0.08
        cosine_min = 0.99
        norm_ratio_tolerance = 0.08
    else:
        relative_l2_tolerance = 2.0e-4
        cosine_min = 0.9999
        norm_ratio_tolerance = 2.0e-3

    gradient_names = ("input.prefix", "input.futures") + tuple(
        f"parameter.{name}" for name in parameter_names
    )

    def evaluate_layout(
        *,
        layout: str,
        loss_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        input_prefix = prefix.detach().clone().requires_grad_(True)
        input_futures = futures.detach().clone().requires_grad_(True)
        if layout == "independent":
            prefix_output, future_output = module.independent_flex(
                input_prefix,
                input_futures,
                block_mask=independent_block_mask,
                flex_op=flex_op,
            )
            logical_prefix_copies = 1
        elif layout == "packed":
            prefix_output, future_output = module.packed_flex(
                input_prefix,
                input_futures,
                block_mask=packed_block_mask,
                flex_op=flex_op,
            )
            logical_prefix_copies = input_futures.shape[1]
        else:
            raise ValueError(f"unknown parity layout {layout!r}")

        if loss_mode == "future_only":
            loss = future_output.float().square().mean()
        elif loss_mode == "logical_all_tokens":
            logical_elements = (
                logical_prefix_copies * prefix_output.numel()
                + future_output.numel()
            )
            loss = (
                logical_prefix_copies * prefix_output.float().square().sum()
                + future_output.float().square().sum()
            ) / logical_elements
        else:
            raise ValueError(f"unknown parity loss {loss_mode!r}")

        gradients = torch.autograd.grad(
            loss,
            (input_prefix, input_futures, *parameters),
        )
        return prefix_output, future_output, gradients

    def validate_loss(loss_mode: str) -> dict[str, Any]:
        reference_prefix_output, reference_future_output, reference_grads = (
            evaluate_layout(layout="independent", loss_mode=loss_mode)
        )
        packed_prefix_output, packed_future_output, packed_grads = evaluate_layout(
            layout="packed",
            loss_mode=loss_mode,
        )
        expanded_packed_prefix = packed_prefix_output[:, None].expand_as(
            reference_prefix_output
        )
        output_checks = {
            "prefix": _tensor_comparison(
                expanded_packed_prefix,
                reference_prefix_output,
                atol=atol,
                rtol=rtol,
            ),
            "future": _tensor_comparison(
                packed_future_output,
                reference_future_output,
                atol=atol,
                rtol=rtol,
            ),
        }
        gradient_checks = {
            name: _gradient_comparison(
                actual,
                expected,
                atol=atol,
                rtol=rtol,
                relative_l2_tolerance=relative_l2_tolerance,
                cosine_min=cosine_min,
                norm_ratio_tolerance=norm_ratio_tolerance,
            )
            for name, actual, expected in zip(
                gradient_names, packed_grads, reference_grads, strict=True
            )
        }
        zero_candidate = _gradient_comparison(
            torch.zeros_like(reference_grads[0]),
            reference_grads[0],
            atol=atol,
            rtol=rtol,
            relative_l2_tolerance=relative_l2_tolerance,
            cosine_min=cosine_min,
            norm_ratio_tolerance=norm_ratio_tolerance,
        )
        zero_gradient_guard = {
            "pass": bool(
                zero_candidate["reference_nonzero"]
                and not zero_candidate["pass"]
            ),
            "known_nonzero_reference_l2": zero_candidate["reference_l2"],
            "all_zero_candidate_rejected": not zero_candidate["pass"],
        }
        return {
            "pass": bool(
                all(check["pass"] for check in output_checks.values())
                and all(check["pass"] for check in gradient_checks.values())
                and zero_gradient_guard["pass"]
            ),
            "outputs": output_checks,
            "gradients": gradient_checks,
            "zero_gradient_guard": zero_gradient_guard,
        }

    loss_parity = {
        "future_only": validate_loss("future_only"),
        "logical_all_tokens": validate_loss("logical_all_tokens"),
    }
    return {
        "pass": all(check["pass"] for check in loss_parity.values()),
        "reference": "K independent K=1 FlexAttention branches",
        "loss_parity": loss_parity,
    }


def _validate_branch_isolation(
    module: VLASHMaskPrototype,
    *,
    prefix: torch.Tensor,
    futures: torch.Tensor,
    block_mask: Any,
    flex_op: Callable[..., torch.Tensor],
    isolation_atol: float,
) -> dict[str, Any]:
    changed_branch = futures.shape[1] - 1
    with torch.no_grad():
        baseline_prefix, baseline_futures = module.packed_flex(
            prefix, futures, block_mask=block_mask, flex_op=flex_op
        )
        modified = futures.clone()
        modified[:, changed_branch] += 3.0
        changed_prefix, changed_futures = module.packed_flex(
            prefix, modified, block_mask=block_mask, flex_op=flex_op
        )
    other_indices = [
        index for index in range(futures.shape[1]) if index != changed_branch
    ]
    other_delta = (
        0.0
        if not other_indices
        else _max_abs(
            baseline_futures[:, other_indices] - changed_futures[:, other_indices]
        )
    )
    self_delta = _max_abs(
        baseline_futures[:, changed_branch] - changed_futures[:, changed_branch]
    )
    prefix_delta = _max_abs(baseline_prefix - changed_prefix)

    selected_prefix = prefix.detach().clone().requires_grad_(True)
    selected_futures = futures.detach().clone().requires_grad_(True)
    _, selected_future_output = module.packed_flex(
        selected_prefix,
        selected_futures,
        block_mask=block_mask,
        flex_op=flex_op,
    )
    selected_loss = selected_future_output[:, changed_branch].float().square().mean()
    prefix_grad, futures_grad = torch.autograd.grad(
        selected_loss, (selected_prefix, selected_futures)
    )
    other_grad = (
        0.0
        if not other_indices
        else _max_abs(futures_grad[:, other_indices])
    )
    prefix_only_prefix = prefix.detach().clone().requires_grad_(True)
    prefix_only_futures = futures.detach().clone().requires_grad_(True)
    prefix_only_output, _ = module.packed_flex(
        prefix_only_prefix,
        prefix_only_futures,
        block_mask=block_mask,
        flex_op=flex_op,
    )
    prefix_only_loss = prefix_only_output.float().square().mean()
    (prefix_loss_future_grad,) = torch.autograd.grad(
        prefix_only_loss,
        (prefix_only_futures,),
    )
    checks = {
        "changed_branch_does_not_change_other_branches": {
            "pass": other_delta <= isolation_atol,
            "max_abs": other_delta,
        },
        "changed_branch_changes_itself": {
            "pass": self_delta > isolation_atol,
            "max_abs": self_delta,
        },
        "changed_branch_does_not_change_prefix": {
            "pass": prefix_delta <= isolation_atol,
            "max_abs": prefix_delta,
        },
        "selected_loss_has_no_other_branch_gradient": {
            "pass": other_grad <= isolation_atol,
            "max_abs": other_grad,
        },
        "selected_loss_uses_prefix": {
            "pass": _max_abs(prefix_grad) > 0.0,
            "max_abs": _max_abs(prefix_grad),
        },
        "selected_loss_uses_selected_branch": {
            "pass": _max_abs(futures_grad[:, changed_branch]) > 0.0,
            "max_abs": _max_abs(futures_grad[:, changed_branch]),
        },
        "prefix_loss_has_no_future_gradient": {
            "pass": _max_abs(prefix_loss_future_grad) <= isolation_atol,
            "max_abs": _max_abs(prefix_loss_future_grad),
        },
    }
    return {
        "pass": all(check["pass"] for check in checks.values()),
        "changed_branch": changed_branch,
        "checks": checks,
    }


def _benchmark(
    module: VLASHMaskPrototype,
    *,
    mode: str,
    prefix: torch.Tensor,
    futures: torch.Tensor,
    independent_block_mask: Any,
    packed_block_mask: Any,
    flex_op: Callable[..., torch.Tensor],
    warmup: int,
    iterations: int,
    device: torch.device,
) -> dict[str, Any]:
    def clear_gradients() -> None:
        module.zero_grad(set_to_none=True)
        prefix.grad = None
        futures.grad = None

    def one_step() -> None:
        clear_gradients()
        if mode == "independent_prefix_causal":
            _, output = module.independent_flex(
                prefix,
                futures,
                block_mask=independent_block_mask,
                flex_op=flex_op,
            )
        elif mode == "packed_flex_block_mask":
            _, output = module.packed_flex(
                prefix,
                futures,
                block_mask=packed_block_mask,
                flex_op=flex_op,
            )
        else:
            raise ValueError(f"unknown mode {mode!r}")
        output.float().square().mean().backward()

    for _ in range(warmup):
        one_step()
    clear_gradients()
    gc.collect()
    if device.type == "cuda":
        # Keep allocator caches populated by warmup.  Emptying them here would
        # charge the first measured iteration for cold cudaMalloc calls, which
        # disproportionately penalizes the larger independent layout.
        torch.cuda.synchronize(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for _ in range(iterations):
            one_step()
        end_event.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start_event.elapsed_time(end_event))
    else:
        start = time.perf_counter()
        for _ in range(iterations):
            one_step()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

    # Peak memory is a separate, untimed single-step probe.  Clearing allocator
    # caches is useful for this measurement and cannot bias the timing above.
    clear_gradients()
    _clear_cuda(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        start_allocated = torch.cuda.memory_allocated(device)
        one_step()
        torch.cuda.synchronize(device)
        peak_allocated = torch.cuda.max_memory_allocated(device)
        clear_gradients()
    else:
        start_allocated = peak_allocated = None

    result: dict[str, Any] = {
        "mode": mode,
        "milliseconds_per_iteration": elapsed_ms / iterations,
        "iterations_per_second": 1000.0 * iterations / elapsed_ms,
        "includes": "forward + backward; future-token loss only",
        "timing_allocator_state": "warm allocator cache retained after warmup",
    }
    if peak_allocated is not None and start_allocated is not None:
        result["peak_memory"] = {
            "measurement": "separate untimed single forward + backward",
            "baseline_allocated_mib": start_allocated / (1024.0**2),
            "allocated_mib": peak_allocated / (1024.0**2),
            "allocated_delta_mib": (peak_allocated - start_allocated)
            / (1024.0**2),
        }
    else:
        result["peak_memory"] = None
    return result


def _aggregate_benchmarks(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("benchmark samples must be non-empty")
    milliseconds = [sample["milliseconds_per_iteration"] for sample in samples]
    median_ms = statistics.median(milliseconds)
    peak_samples = [sample["peak_memory"] for sample in samples]
    return {
        "mode": samples[0]["mode"],
        "milliseconds_per_iteration": median_ms,
        "iterations_per_second": 1000.0 / median_ms,
        "includes": samples[0]["includes"],
        "timing_allocator_state": samples[0]["timing_allocator_state"],
        "aggregation": "median across alternating-order repeats",
        "milliseconds_per_iteration_samples": milliseconds,
        "peak_memory_samples": peak_samples,
    }


def _aggregate_paired_speedups(
    independent_samples: list[dict[str, Any]],
    packed_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    if not independent_samples or len(independent_samples) != len(packed_samples):
        raise ValueError(
            "paired benchmark samples must be non-empty and have equal lengths"
        )
    pairs = []
    for repeat, (independent, packed) in enumerate(
        zip(independent_samples, packed_samples, strict=True)
    ):
        independent_ms = float(independent["milliseconds_per_iteration"])
        packed_ms = float(packed["milliseconds_per_iteration"])
        if independent_ms <= 0.0 or packed_ms <= 0.0:
            raise ValueError("paired benchmark timings must be positive")
        speedup = independent_ms / packed_ms
        pairs.append(
            {
                "repeat": repeat,
                "independent_ms": independent_ms,
                "packed_ms": packed_ms,
                "speedup": speedup,
                "time_reduction_fraction": 1.0 - packed_ms / independent_ms,
            }
        )

    speedups = [pair["speedup"] for pair in pairs]
    reductions = [pair["time_reduction_fraction"] for pair in pairs]
    return {
        "aggregation": "paired by repeat index; median is the primary estimate",
        "pairs": pairs,
        "median_speedup": statistics.median(speedups),
        "min_speedup": min(speedups),
        "max_speedup": max(speedups),
        "median_time_reduction_fraction": statistics.median(reductions),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--branches", type=int, default=6)
    parser.add_argument("--prefix-tokens", type=int, default=256)
    parser.add_argument("--future-tokens", type=int, default=256)
    parser.add_argument("--model-dim", type=int, default=2048)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--json-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if min(
        args.batch_size,
        args.branches,
        args.prefix_tokens,
        args.future_tokens,
        args.model_dim,
        args.num_heads,
        args.block_size,
        args.iters,
        args.repeats,
    ) <= 0:
        raise ValueError("all sizes and --iters must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if args.model_dim % args.num_heads:
        raise ValueError("--model-dim must be divisible by --num-heads")
    if args.mlp_ratio <= 0 or not math.isfinite(args.mlp_ratio):
        raise ValueError("--mlp-ratio must be positive and finite")

    device = torch.device(args.device)
    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.dtype]
    if device.type != "cuda":
        raise RuntimeError("FlexAttention benchmark requires CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    module = VLASHMaskPrototype(
        args.model_dim, args.num_heads, args.mlp_ratio
    ).to(device=device, dtype=dtype)
    module.train()
    prefix = torch.randn(
        args.batch_size,
        args.prefix_tokens,
        args.model_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    futures = torch.randn(
        args.batch_size,
        args.branches,
        args.future_tokens,
        args.model_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    packed_block_mask, flex_op = _make_flex_components(
        prefix_tokens=args.prefix_tokens,
        future_tokens=args.future_tokens,
        branches=args.branches,
        device=device,
        block_size=args.block_size,
    )
    independent_block_mask, _ = _make_flex_components(
        prefix_tokens=args.prefix_tokens,
        future_tokens=args.future_tokens,
        branches=1,
        device=device,
        block_size=args.block_size,
    )

    atol = 5.0e-2 if dtype == torch.bfloat16 else (2.0e-2 if dtype == torch.float16 else 2.0e-5)
    rtol = atol
    isolation_atol = 1.0e-5 if dtype != torch.float32 else 1.0e-7

    parity = _validate_parity(
        module,
        prefix=prefix,
        futures=futures,
        independent_block_mask=independent_block_mask,
        packed_block_mask=packed_block_mask,
        flex_op=flex_op,
        atol=atol,
        rtol=rtol,
    )
    isolation = _validate_branch_isolation(
        module,
        prefix=prefix,
        futures=futures,
        block_mask=packed_block_mask,
        flex_op=flex_op,
        isolation_atol=isolation_atol,
    )
    module.zero_grad(set_to_none=True)
    prefix.grad = None
    futures.grad = None
    _clear_cuda(device)

    benchmark_samples: dict[str, list[dict[str, Any]]] = {
        "independent_prefix_causal": [],
        "packed_flex_block_mask": [],
    }
    for repeat in range(args.repeats):
        order = (
            ("independent_prefix_causal", "packed_flex_block_mask")
            if repeat % 2 == 0
            else ("packed_flex_block_mask", "independent_prefix_causal")
        )
        for mode in order:
            sample = _benchmark(
                module,
                mode=mode,
                prefix=prefix,
                futures=futures,
                independent_block_mask=independent_block_mask,
                packed_block_mask=packed_block_mask,
                flex_op=flex_op,
                warmup=args.warmup,
                iterations=args.iters,
                device=device,
            )
            benchmark_samples[mode].append(sample)
            _clear_cuda(device)
    independent = _aggregate_benchmarks(
        benchmark_samples["independent_prefix_causal"]
    )
    packed = _aggregate_benchmarks(
        benchmark_samples["packed_flex_block_mask"]
    )
    paired_speedup = _aggregate_paired_speedups(
        benchmark_samples["independent_prefix_causal"],
        benchmark_samples["packed_flex_block_mask"],
    )

    prefix = args.prefix_tokens
    future = args.future_tokens
    branches = args.branches
    dense_pairs = args.batch_size * branches * (
        prefix**2 + future * (prefix + future)
    )
    packed_pairs = args.batch_size * (
        prefix**2 + branches * future * (prefix + future)
    )
    dense_tokens = args.batch_size * branches * (prefix + future)
    packed_tokens = args.batch_size * (prefix + branches * future)
    result = {
        "schema_version": 2,
        "semantics": {
            "paper": "VLASH arXiv:2512.01031 Section 4.3 / Figure 4",
            "prefix": "queries attend only to the shared prefix",
            "future": "each delay branch attends to the prefix and itself only",
            "position_requirement": "each future branch must reuse the same RoPE coordinates",
            "position_implementation": (
                "branch-reset 1D RoPE in this prototype; production gate requires "
                "DreamDojo's real 3D RoPE coordinates"
            ),
            "implementation": "torch.nn.attention.flex_attention.BlockMask",
        },
        "scope_warning": (
            "Block-level feasibility only. DreamDojo currently uses bidirectional "
            "self-attention and applies action cross-attention plus delay/AdaLN to "
            "all latent tokens. Production sharing additionally requires query-aware "
            "action masking and token-wise delay modulation; quality equivalence is "
            "not claimed."
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "gpu_capability": list(torch.cuda.get_device_capability(device)),
        },
        "config": vars(args) | {"json_out": str(args.json_out) if args.json_out else None},
        "analytical": {
            "projection_and_mlp_tokens": {
                "independent": dense_tokens,
                "packed": packed_tokens,
                "packed_over_independent": packed_tokens / dense_tokens,
            },
            "allowed_attention_pairs_per_head": {
                "independent": dense_pairs,
                "packed": packed_pairs,
                "packed_over_independent": packed_pairs / dense_pairs,
            },
        },
        "correctness": {
            "pass": bool(parity["pass"] and isolation["pass"]),
            "parity": parity,
            "branch_isolation": isolation,
        },
        "timing": {
            "independent": independent,
            "packed_flex": packed,
            "speedup_independent_over_packed": paired_speedup["median_speedup"],
            "time_reduction_fraction": paired_speedup[
                "median_time_reduction_fraction"
            ],
            "paired_repeat_speedup": paired_speedup,
            "speedup_ratio_of_mode_medians": (
                independent["milliseconds_per_iteration"]
                / packed["milliseconds_per_iteration"]
            ),
        },
    }
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded + "\n", encoding="utf-8")
    if args.json_only:
        print(encoded)
    else:
        print(
            f"Correctness: {'PASS' if result['correctness']['pass'] else 'FAIL'}"
        )
        print(
            "independent="
            f"{independent['milliseconds_per_iteration']:.3f} ms, "
            "packed_flex="
            f"{packed['milliseconds_per_iteration']:.3f} ms, "
            "paired_speedup="
            f"{result['timing']['speedup_independent_over_packed']:.3f}x"
        )
        if args.json_out is not None:
            print(f"JSON: {args.json_out}")
    return 0 if result["correctness"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
