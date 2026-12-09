# Grouped-delay block-like prototype benchmark

This standalone benchmark tests sharing one action-conditioned prefix across
several delay futures in attention and in a token-wise MLP. It does **not**
modify or import the DreamDojo training entry point, configuration, or
checkpoint format.

## What is compared

The default dimensions mirror the relevant DreamDojo 2B attention shapes:

- hidden size 2048, 16 heads, head dimension 128;
- 256 prefix tokens and 256 future tokens;
- K=1 and K=6;
- Q/K/V/out projections, per-head Q/K RMSNorm, residual add, SDPA forward and
  backward;
- by default, a shared LayerNorm followed by a 4x GELU MLP and residual add.

`dense_bidirectional` runs K independent 512-token branches. Every query can
see every prefix and future token in its branch. This approximates the present
full self-attention workload.

`grouped_two_stream` computes the 256-token prefix once, then flattens the K
future streams into the batch dimension. It performs:

1. prefix queries against prefix K/V;
2. future queries against shared prefix K/V plus that future's own K/V.

Both calls use `attn_mask=None`; no arbitrary dense mask is materialized. A
future cannot read another future, and the prefix cannot read any future.

After the attention residual, `dense_bidirectional` applies the LayerNorm/GELU
MLP to K × (P+F) tokens. `grouped_two_stream` packs only the P + K×F unique
tokens and applies the same LayerNorm and MLP weights once. `--mlp-ratio 4`
enables the default 4x expansion; `--mlp-ratio 0` disables the entire MLP path
and reproduces the original attention-only microbenchmark.

## Critical semantic boundary

The two timed paths are **not numerically equivalent**. The dense path is only
a performance baseline because it is bidirectional, whereas the grouped path
changes the model to prefix-causal semantics. A speedup from this script does
not establish that the model quality will be preserved.

The numerical test for K=1 therefore compares grouped attention with an
independent implementation of the *same* prefix-causal semantics, never with
the dense bidirectional output. It compares outputs and gradients, including
LayerNorm and both MLP projections when enabled. Isolation tests also verify
that:

- changing one future does not change the prefix or another future;
- a loss on one future has no gradient to other futures;
- a prefix-only loss has no gradient to any future;
- a future loss still has gradients to its own input and to the shared prefix.

Gradient parity is scale-aware. In addition to elementwise diagnostics, the
benchmark requires bounded relative L2 error, high cosine similarity, and a
matching gradient norm. It also explicitly checks that replacing a known
non-zero reference gradient with all zeros is rejected. This is necessary
because a BF16 output tolerance such as 0.05 is much larger than many
parameter gradients.

The script excludes cross-attention conditioning, AdaLN/modulation and gating,
RoPE implementation cost, optimizer/FSDP communication, checkpointing, VAE,
and data loading. Its LayerNorm/GELU MLP is deliberately simple and is not a
claim that the production DreamDojo block has exactly this implementation.
Consequently, this remains a block-like kernel benchmark, not an estimate of
end-to-end DreamDojo training throughput.

## L20 command

From `cosmos-predict2.5`:

```bash
python -m wm4vla.scripts.benchmark_grouped_delay_attention \
  --device cuda \
  --dtype bf16 \
  --k 6 \
  --batch-size 1 \
  --model-dim 2048 \
  --num-heads 16 \
  --prefix-tokens 256 \
  --future-tokens 256 \
  --mlp-ratio 4 \
  --sdpa-backend flash \
  --warmup 5 \
  --iters 20 \
  --json-out /tmp/grouped_delay_attention_l20.json
```

The benchmark synchronizes CUDA after warmup and after every timed region. It
reports forward+backward latency, peak allocated/reserved CUDA memory, analytic
projection-token and attention-pair counts, correctness details, GPU metadata,
MLP token counts, and the exact configuration in JSON. Change
`--batch-size 1` to `--batch-size 2` for the second requested operating point.

For a fast CPU smoke test of control flow and correctness:

```bash
python -m wm4vla.scripts.benchmark_grouped_delay_attention \
  --device cpu --dtype fp32 --k 1 6 \
  --model-dim 64 --num-heads 4 \
  --prefix-tokens 8 --future-tokens 8 \
  --mlp-ratio 4 \
  --warmup 1 --iters 2 --json-out /tmp/grouped_delay_attention_smoke.json
```

On L20, use BF16 and `--sdpa-backend flash`. If forced Flash-SDPA is not
available for the installed PyTorch build, the command should fail rather than
silently time a different kernel; rerun with `--sdpa-backend auto` only when a
backend-agnostic measurement is intentional.

To rerun the attention-only comparison, add:

```bash
--mlp-ratio 0
```

## Initial L20 block-like observation

Validation runs on an NVIDIA L20 with PyTorch 2.6.0+cu124, BF16, forced
Flash-SDPA, K=6, five warmups, and 20 measured forward+backward iterations
produced:

| Batch | Dense | Grouped | Dense/grouped | Time reduction | Peak allocated dense → grouped | Memory reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.384 ms | 9.035 ms | 1.260x | 20.6% | 468.8 → 372.6 MiB | 20.5% |
| 2 | 23.096 ms | 14.016 ms | 1.648x | 39.3% | 793.4 → 610.9 MiB | 23.0% |

K=1 output/gradient parity and K=6 numerical/gradient isolation passed in both
runs. Unlike attention alone, sharing the prefix's 4x MLP work was large enough
to overcome the extra grouped-attention launch and K/V packing overhead at
these two operating points. This demonstrates a kernel-level opportunity, not
model-quality preservation or end-to-end training speedup; grouped attention
still changes bidirectional dense semantics to prefix-causal semantics.

The latency numbers above predate the scale-aware gradient gate. The gate does
not alter either timed path, but the correctness claim must be reconfirmed by a
retained JSON rerun before these measurements are treated as reproducible
evidence.

## Attention-only reference observation

One validation run on an NVIDIA L20 with PyTorch 2.6.0+cu124, BF16, forced
Flash-SDPA, batch size 1, `--mlp-ratio 0`, five warmups, and 20 measured
iterations produced:

| K | Dense forward+backward | Grouped forward+backward | Dense/grouped | Peak allocated dense → grouped |
|---:|---:|---:|---:|---:|
| 1 | 3.102 ms | 6.047 ms | 0.513x | 96.3 → 98.3 MiB |
| 6 | 5.206 ms | 6.792 ms | 0.767x | 296.4 → 227.7 MiB |

All K=1 parity and K=1/K=6 isolation checks passed. In this standard PyTorch
two-SDPA implementation, K=6 reduced peak allocated memory by about 23%, but it
did **not** accelerate forward+backward. The extra SDPA launch, prefix kernel
under-utilization, and K/V packing cost outweighed the analytic FLOP reduction
at batch size 1. Treat grouped-delay attention as a memory/architecture
prototype unless a fused ragged/prefix-sharing kernel or a different operating
point demonstrates a repeatable speedup.

## Decision for the current ultimate training

Do **not** enable grouped-delay execution in the current ultimate run. Select
the six-slot action cross-attention baseline with independently sampled delays
1--6.

The prototype establishes a compute opportunity, but production integration
would additionally require all of the following:

- group each start frame with six future targets in the dataset and sampler;
- share the observed-frame latent and every block's prefix state, not merely
  add a dense attention mask;
- apply delay AdaLN only to future tokens, because a shared prefix cannot carry
  six different delay embeddings;
- preserve future isolation and use the same temporal RoPE position for every
  branch's future frame;
- encode one raw six-action sequence once, then apply each delay's validity/pad
  selection after encoding so cross-attention K/V remain semantically correct;
- pass a K=1 matched-quality test and a real-model K=6 end-to-end throughput
  test under FSDP and activation checkpointing.

Those conditions are not implemented or quality-validated in the production
DreamDojo path. A dense mask alone does not reduce FlashAttention work, and the
attention-only measurement was slower. The stable choice is therefore to keep
this mechanism as a follow-up architecture experiment rather than risk the
new 10,000-step training run.
