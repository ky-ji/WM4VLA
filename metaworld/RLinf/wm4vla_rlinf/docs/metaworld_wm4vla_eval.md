# WM4VLA MetaWorld Evaluation in RLinf

This directory adds a standalone WM4VLA evaluation path without modifying RLinf
model code. The first supported target is MetaWorld + Pi0.5.

## Run

```bash
bash wm4vla_rlinf/scripts/run_wm4vla_metaworld.sh metaworld_pi05_wm4vla
```

## Three-seed WM4VLA versus WM4VLA+ evaluation

Run the two checkpoints with evaluation seeds `0`, `1`, and `2`, at delays
`2`, `3`, `5`, and `6`:

```bash
bash wm4vla_rlinf/scripts/eval_openpi_metaworld_wm4vla_vs_plus_8gpu.sh
```

Each evaluation uses one physical GPU for both the OpenPI policy and the
world-model subprocess. For each seed, the four WM4VLA delays and four WM4VLA+
delays run concurrently on eight GPUs. The three seed batches run sequentially.
By default, each method/seed/delay combination evaluates 10 trials per task.
Logs are written below
`logs/wm4vla_vs_plus_3seed_<timestamp>/`.

The run-level seed controls Python, NumPy, PyTorch, MetaWorld reset, and
world-model sampling. Per-episode environment seeds and per-sample world-model
seeds are deterministically derived from the run-level seed. Use the same seed
set for every compared method.

The GPU and seed lists can be overridden:

```bash
GPUS="0 1 2 3 4 5 6 7" SEEDS="0 1 2" DELAYS="2 3 5 6" \
  bash wm4vla_rlinf/scripts/eval_openpi_metaworld_wm4vla_vs_plus_8gpu.sh
```

For `wm4vla.inference_delay=0`, no world model is loaded and the run acts as a
baseline through the new step-level eval worker.

For `wm4vla.inference_delay>0`, provide a MetaWorld world-model adapter:

```bash
bash wm4vla_rlinf/scripts/run_wm4vla_metaworld.sh metaworld_pi05_wm4vla \
  ROBOT_PLATFORM
```

or override from the command line:

```bash
python wm4vla_rlinf/scripts/eval_wm4vla_metaworld.py \
  --config-path wm4vla_rlinf/configs \
  --config-name metaworld_pi05_wm4vla \
  wm4vla.inference_delay=3 \
  wm4vla.world_model.class_path=my_package.MetaWorldWM \
  wm4vla.world_model.init_kwargs.checkpoint_path=/path/to/wm.pt \
  actor.model.model_path=/path/to/pi05-metaworld \
  rollout.model.model_path=/path/to/pi05-metaworld
```

## Distilled LightVAE MetaWorld WM

The DMD2-distilled MetaWorld LightVAE adapter is available as:

```text
wm4vla_rlinf.adapters.metaworld_distilled_lightvae.MetaWorldDistilledLightVAEWorldModel
```

Use the dedicated launcher for the common setup:

```bash
export WM_CHECKPOINT_PATH=./outputs/distill/metaworld/delay8_14000/cosmos_interactive/cosmos3_interactive/dmd2_trigflow_distill_wm_metaworld_mt50_256/checkpoints/iter_000007500/model_ema_bf16.pt
export ACTOR_MODEL_PATH=/path/to/RLinf-Pi05-MetaWorld-SFT
export DISTILL_WM_ROOT=../cosmos-predict2.5
export LIGHTVAE_PTH=../LightX2V/save_results/wan21_lightvae_distill_metaworld/exports/lightvae_step_0013000.safetensors
export LIGHTX2V_ROOT=../LightX2V
export METAWORLD_T5_EMB_PATH=./data/metaworld_mt50/meta/t5_embeddings.pkl
INFERENCE_DELAY=8 WM_NUM_STEPS=1 \
  bash wm4vla_rlinf/scripts/run_wm4vla_metaworld_distilled_lightvae.sh
```

`INFERENCE_DELAY` follows the OpenPI WM4VLA delayed-replanning semantics. It is
the number of already-executed environment actions used to compensate visual
latency, not the number of Pi0.5 denoising steps and not the replan chunk size.
For delay `D`, the worker looks back to `obs[t-D]`, gathers the executed action
prefix `actions[t-D:t]`, asks the world model to predict the current image, and
then sends that predicted image to Pi0.5 with the current real MetaWorld state
and task text.

`INFERENCE_DELAY` may be larger than `wm4vla.replan_steps`. In that case the
worker accumulates history across multiple action chunks, exactly like
`openpi/wm4vla`. If there is not yet enough history at the beginning of an
episode, the worker uses the real current image until the delay window is
available. The practical upper bound is the world model's `max_delay`
(`WM_MAX_DELAY` for the dedicated launcher), not `replan_steps`.

This adapter follows the MetaWorld training/eval data shape: one
`observation.image` view, 4D MetaWorld actions packed as `[action..., mask]`,
and LightVAE 256x256 world-model inputs. The RLinf worker still replaces only
`main_images`; real MetaWorld state and task text are left untouched.

## Post-train inference acceleration

The distilled LightVAE configuration enables the general multi-task
post-training acceleration profile under
`wm4vla.world_model.init_kwargs.posttrain_acceleration`. The profile performs
the following optimizations before serving evaluation requests:

- replaces Transformer Engine RMSNorm modules and uses a compile-compatible
  RoPE implementation;
- precomputes fixed-shape RoPE cosine/sine values and compiles the complete
  student DiT with `torch.compile(mode="reduce-overhead", fullgraph=True,
  dynamic=False)`;
- disables inference-time selective activation checkpointing;
- encodes only the causal conditional pixel prefix;
- decodes only the condition frame and first predicted frame;
- uses the exact one-step TrigFlow endpoint while retaining one student
  network evaluation.

The checked-in configuration is explicit rather than an implicit benchmark
preset:

```yaml
wm4vla:
  world_model:
    init_kwargs:
      posttrain_acceleration:
        enabled: true
        compile_net: reduce-overhead
        compile_fullgraph: true
        compile_dynamic: false
        compile_compatible_rmsnorm: true
        compile_compatible_rope: true
        precompute_rope_cos_sin: true
        disable_sac: true
        encode_conditional_prefix_only: true
        decode_first_prediction_only: true
        precompute_t5_prefix_kv: false
        fixed_t5_prompt: null
        single_step_fastpath: true
        warmup_requests: 20
        verify_fastpaths: true
        strict_t5_embeddings: true
        debug_timing: false
```

Use the dedicated launcher shown above; no extra flag is needed because this
configuration enables the profile by default. To reconstruct the unaccelerated
adapter path for an ablation, override it explicitly:

```bash
bash wm4vla_rlinf/scripts/run_wm4vla_metaworld_distilled_lightvae.sh \
  metaworld_pi05_wm4vla_distilled_lightvae \
  wm4vla.world_model.init_kwargs.posttrain_acceleration.enabled=false
```

The warmup requests run during world-model startup so graph capture and
fast-path validation do not enter steady-state rollout latency. They increase
startup time and must finish before the worker is declared ready.

### Runtime contracts

The profile is intentionally fail closed. Its current optimized contract is
BF16, batch size 1, 256x256 input, five input pixel frames, two latent frames,
one conditional latent, an eight-slot action prefix (`WM_MAX_DELAY=8`),
context-parallel size 1, fixed FPS metadata, and `WM_NUM_STEPS=1`. The exact
TrigFlow path additionally requires a DMD2 student
whose first endpoint is `pi/2 -> 0`, `sigma_data=1`, and one actual student
forward. Changing these conditions requires disabling the incompatible switch
or revalidating and recompiling a new static profile.

`decode_first_prediction_only=true` narrows the output contract. It computes
the condition frame and frame 1, which is the only prediction consumed by the
current delayed-replanning worker, but it does not produce predicted frames
2--4. Consumers that require the complete five-frame video must set
`decode_first_prediction_only=false`; the sub-40-ms result below does not apply
to that output contract.

The general profile deliberately sets `precompute_t5_prefix_kv=false`.
MetaWorld evaluation can alternate task prompts between environments, whereas
the measured K/V optimization is valid only while the prompt embedding, batch
size, dtype, device, and model weights remain unchanged. A fixed-prompt service
may opt in only by setting both `precompute_t5_prefix_kv=true` and an exact
`fixed_t5_prompt`. A different request prompt must be rejected before the
student forward; silently reusing stale K/V is incorrect. The fixed-prompt
cache uses about 112 MiB, took 0.477 seconds to construct, and broke even only
after approximately 440--468 requests with the same prompt. Unknown T5 prompts
are also rejected when `strict_t5_embeddings=true`; every cached entry must be
finite and have shape `[1, 512, 1024]` (a `[512, 1024]` entry is normalized by
adding the singleton batch axis).

The first-prediction LightVAE decoder uses mutable causal cache state. A single
model instance must therefore serve requests serially; multi-threaded or
multi-stream services must serialize the complete prediction call or make the
decoder cache request-local.

### Measured reference results

The following synchronous end-to-end numbers were measured on one NVIDIA L20
with BF16, batch size 1, 256x256 input, FPS 80, and actual NFE=1. Each latency
point used 20 warmup requests followed by 200 measured requests.

| Configuration | p50 | p95 | p99 | Notes |
|---|---:|---:|---:|---|
| Eager, full encode/decode baseline | 79.601 ms | 82.636 ms | 87.168 ms | Full five-frame output |
| General multi-task profile, no T5 K/V | **36.984 ms** | 37.703 ms | 39.486 ms | Recommended RLinf profile |
| Fixed-prompt profile with T5 K/V | **35.993 ms** | 37.406 ms | 42.704 ms | Immutable prompt only |
| Accelerated full-five-frame contract | 40.555 ms | 41.743 ms | 42.541 ms | Stops before first-frame-only decode |

An independent fixed-prompt confirmation measured p50/p95/p99 of
36.434/37.448/39.140 ms. These results support a steady-state p50 below 40 ms
for the next-frame contract; they are not a hard maximum-latency SLA.

The formal 2,000-sample comparison used the recommended no-K/V profile and the
same fixed manifest and seeds for both arms. The eager baseline obtained
34.423080 dB PSNR and 0.9743078 SSIM; the optimized profile obtained
34.535401 dB and 0.9747677. This is a passed quality gate for the measured
configuration, not evidence that infrastructure optimization generally
improves model quality.

These latency and quality values apply only to the measured artifacts and
software stack: the MetaWorld DMD2 student
`iter_000001000/model_ema_bf16.pt` (SHA256
`3aa5d72710be05cbcc5a99a3ee4d8cf053cc57d61b95ca243279795694c8653d`),
LightVAE `step_0010000` (SHA256
`5dc84607ff2556e9f15f14f4894dd5845452c7c72aab88ffffa583e3579d6843`),
PyTorch 2.7.1+cu128, CUDA 12.8, and the NVIDIA L20. The default paths in this
repository may point at different checkpoints. Final trained/distilled
checkpoints, another PyTorch/CUDA build, another GPU, or changed model shapes
must rerun both latency and equivalence/quality validation before reusing the
numbers above.

The compile-compatible RoPE replacement is process-wide. Run accelerated and
unaccelerated A/B arms in separate Python processes (as the launcher does);
turning `enabled` off on a second adapter in an already accelerated process is
not a clean eager baseline.

## Adapter Contract

The configured class must implement:

```python
def predict_for_eval(
    image: np.ndarray,
    action: np.ndarray,
    inference_delay: int,
    task_description: str = "",
    seed: int = 0,
) -> np.ndarray:
    ...
```

`image` is a historical MetaWorld camera image `[H, W, C]`; `action` is the
executed action prefix `[D, 4]`; the return value is the predicted current image
`[H, W, C]`.

The eval worker always keeps the current real MetaWorld state and task prompt.
Only `main_images` is replaced by the predicted image before querying Pi0.5.
