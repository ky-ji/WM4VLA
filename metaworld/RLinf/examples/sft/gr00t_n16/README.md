# GR00T N1.6 MetaWorld SFT

This workflow fine-tunes GR00T N1.6 directly from the PNG images embedded in
the public MetaWorld LeRobot v2.1 parquet files. It does not create MP4 files
or change `meta/info.json`.

## 1. Install

From the `RLinf` directory:

```bash
bash requirements/install.sh embodied \
  --model gr00t-n1.6 \
  --env metaworld \
  --venv .venv-gr00t-n16

source .venv-gr00t-n16/bin/activate
```

The installer pins the `n1.6.1-release` branch of `RLinf/Isaac-GR00T`, which
matches NVIDIA's N1.6.1 release commit. The environment uses the official Torch
2.7.1/CUDA 12.8 lockfile and must not be shared with the N1.5 integration.

## 2. Prepare Existing Data

The preparation step only writes `meta/modality.json` and `meta/stats.json`.
It computes statistics with low-dimensional column projection, without loading
the image column. State/action/image parquet columns and `meta/info.json` remain
unchanged.

```bash
python toolkits/lerobot/prepare_metaworld_gr00t_n16.py \
  --dataset-root ./data/metaworld_mt50
```

The resulting data contract is:

| Modality | Source | GR00T key | Shape/semantics |
| --- | --- | --- | --- |
| Image | parquet `observation.image` | `front` | RGB, one current frame |
| State | `observation.state[0:3]` | `eef_position` | Cartesian position |
| State | `observation.state[3:4]` | `gripper` | Gripper state |
| Action | `action[0:3]` | `eef_delta` | Existing delta command |
| Action | `action[3:4]` | `gripper` | Absolute gripper command |
| Language | `task_index` | task description | Resolved through `tasks.jsonl` |

`eef_delta` uses `ActionRepresentation.DELTA`. Marking it `RELATIVE` would make
N1.6 subtract the current end-effector state from an action that is already a
delta command.

## 3. Fine-Tune

The launcher installs the inline-image loader before entering NVIDIA's official
fine-tuning module. For multiple GPUs it starts the same launcher on every rank
through `torch.distributed.run`.

For the current workspace and dataset, the zero-argument launcher contains the
recommended 4-GPU L20 configuration:

```bash
bash examples/sft/train_gr00t_n16_metaworld.sh
```

It defaults to the environment at `./.venv` and the
downloaded weights at
`./checkpoints/GR00T-N1.6-3B`.

Its paths and hyperparameters can be overridden with environment variables such
as `VENV_PATH`, `BASE_MODEL_PATH`, `CUDA_VISIBLE_DEVICES`, `NUM_GPUS`,
`MAX_STEPS`, `OUTPUT_DIR`, and `USE_WANDB`.

The lower-level form with explicit paths is:

```bash
bash examples/sft/run_gr00t_n16_metaworld_sft.sh \
  ./data/metaworld_mt50 \
  /path/to/outputs/gr00t_n16_metaworld
```

Useful environment overrides:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NUM_GPUS=4 \
GLOBAL_BATCH_SIZE=32 \
MAX_STEPS=10000 \
SAVE_STEPS=1000 \
USE_WANDB=1 \
bash examples/sft/run_gr00t_n16_metaworld_sft.sh \
  ./data/metaworld_mt50 \
  /path/to/outputs/gr00t_n16_metaworld
```

The default N1.6 fine-tuning configuration freezes the LLM and visual encoder,
and trains the multimodal projector and diffusion action model. Additional
official `launch_finetune.py` options may be appended to the command.

## 4. Open-Loop Check

Use the RLinf wrapper so evaluation also installs the inline-image loader:

```bash
python toolkits/lerobot/launch_gr00t_n16_open_loop_eval.py \
  --dataset-path ./data/metaworld_mt50 \
  --embodiment-tag NEW_EMBODIMENT \
  --model-path /path/to/outputs/gr00t_n16_metaworld/checkpoint-10000 \
  --traj-ids 0 1 2 \
  --action-horizon 16 \
  --steps 200 \
  --modality-keys eef_delta gripper \
  --save-plot-path /tmp/gr00t_n16_metaworld_open_loop.png
```

The public dataset reports 49 language tasks despite its `metaworld_mt50` name.
The two environments `push-v3` and `push-back-v3` share the same instruction,
so this represents 49 unique language strings rather than a missing environment.

## 5. Online MetaWorld Success Rate

Success rate requires online environment rollouts; open-loop action error is not
a substitute. The zero-argument evaluator loads `checkpoint-10000`, evaluates
all 50 environments with 10 deterministic trials each, executes 5 actions from
each predicted 16-step chunk, and stops an episode once success is observed:

```bash
bash examples/sft/eval_gr00t_n16_metaworld.sh
```

For a short smoke test on selected tasks:

```bash
NUM_TRIALS_PER_TASK=1 \
MAX_STEPS=160 \
NUM_SAVE_VIDEOS=2 \
bash examples/sft/eval_gr00t_n16_metaworld.sh \
  --tasks reach-v3 button-press-v3 drawer-open-v3
```

The evaluator writes `evaluation.log`, an incrementally updated `results.json`,
and optional rollout videos under the configured output directory. Override
`MODEL_PATH`, `OUTPUT_DIR`, `CUDA_VISIBLE_DEVICES`, `DEVICE`, `ACTION_CHUNK`,
and the other shell variables to compare checkpoints or protocols.

To test whether a past action can replace the robot state for an unchanged
standard SFT checkpoint, run the action-state ablation:

```bash
ACTION_DELAY=3 \
MODEL_PATH=./outputs/gr00t_n16_metaworld_30k/checkpoint-30000 \
bash examples/sft/eval_gr00t_n16_metaworld_sft_action_delay.sh
```

This is not WM4VLA evaluation and does not start a world model. It keeps the
current real image `I[t]`, loads the standard SFT checkpoint, and keeps its
saved state normalization statistics unchanged. Only GR00T's 4D state input is
replaced by the executed action `a[t-D]`; it uses a zero action until `D`
actions have been collected. The output `results.json` records the state source
and action delay under `protocol`.

## 6. RTC Evaluation

Inference-time Real-Time Chunking (RTC) evaluation is implemented in
[`rtc/README_GR00T_N16.md`](../../../rtc/README_GR00T_N16.md). It applies RTC
guidance directly to the normalized N1.6 flow trajectory while preserving this
evaluator's MetaWorld tasks, seeds, camera, checkpoint processor, and success
criterion. A short run is:

```bash
NUM_TRIALS_PER_TASK=1 \
NUM_SAVE_VIDEOS=1 \
RTC_DELAY=4 \
EXECUTE_HORIZON=5 \
bash rtc/scripts/run_gr00t_n16_metaworld_rtc.sh \
  --tasks reach-v3 button-press-v3
```

The MetaWorld processor exposes 16 valid action steps even though the N1.6 flow
model uses a padded 50-step tensor internally. The RTC launcher validates
`RTC_DELAY <= EXECUTE_HORIZON <= 16` before rollout.

The same integration includes a two-stage training-time RTC workflow:

```bash
SFT_STEPS=22500 \
RTC_STEPS=7500 \
RTC_MAX_DELAY=5 \
bash rtc/scripts/train_gr00t_n16_metaworld_training_time_rtc.sh

MODEL_PATH=/path/to/output/checkpoint-30000 \
RTC_DELAY=4 \
EXECUTE_HORIZON=5 \
bash rtc/scripts/run_gr00t_n16_metaworld_training_time_rtc.sh
```

See [`rtc/README_GR00T_N16.md`](../../../rtc/README_GR00T_N16.md) for the
checkpoint layout, resume controls, and fair evaluation protocol.

## 7. GR00T + WM4VLA

WM4VLA SFT replaces the training image with an offline world-model image and
pairs it with the source-frame action `a[t-D]` in GR00T's 4D policy-state input
slot. The action labels and language remain anchored at target frame `t`. First
use the existing policy-agnostic generator to create a random-delay image tree
and manifest. The current lightweight generator uses delay `[1, 6]` despite its
legacy `5_8` filename:

```bash
RLINF_PY=./.venv/bin/python \
WM_REPO=../cosmos-predict2.5 \
WM_PY=../cosmos-predict2.5/.venv/bin/python \
LIGHTX2V_ROOT=../LightX2V \
LIGHTVAE_PTH=./checkpoints/lightvae_metaworld.safetensors \
WM_CHECKPOINT_PATH=/path/to/model_ema_bf16.pt \
METAWORLD_T5_EMB_PATH=./data/metaworld_mt50/meta/t5_embeddings.pkl \
METAWORLD_DATA_ROOT=../data/lerobot/metaworld_mt50 \
DELAY_MIN=1 \
DELAY_MAX=6 \
WM_MAX_DELAY=6 \
OUTPUT_ROOT=./outputs/wm4vla_offline \
bash wm4vla_rlinf/scripts/generate_metaworld_random_delay_5_8_lightweight.sh
```

Then fine-tune GR00T N1.6 for 30,000 steps. The launcher defaults to the local
N1.6 environment and keeps the effective batch at `8 * 4 * 1 = 32`:

```bash
WM_IMAGE_ROOT=./outputs/wm4vla_offline \
WM_MANIFEST_PATH=./outputs/wm4vla_offline/manifest.jsonl \
bash wm4vla_rlinf/scripts/train_gr00t_n16_metaworld_wm4vla.sh
```

The loader reads the manifest in every torchrun rank, substitutes the `front`
image, and uses the action at the manifest's `source_frame_index` as policy
state. Its state normalization statistics are also replaced with the dataset's
action statistics, overriding the old state statistics inherited from the base
checkpoint. Set `FALLBACK_TO_REAL_FOR_MISSING=false` to fail fast instead of
using the original image and a zero policy action for missing manifest rows.

For online WM4VLA evaluation, the GR00T policy and world-model subprocess can
use separate Python environments and GPUs:

```bash
POLICY_GPU=0 \
WM_GPU=1 \
POLICY_MODEL_PATH=./outputs/gr00t_n16_metaworld_wm4vla+_a_t_minus_d_30k_from_30k/checkpoint-30000 \
WM_CHECKPOINT_PATH=/path/to/model_ema_bf16.pt \
WM_REPO=../cosmos-predict2.5 \
WM_PY=../cosmos-predict2.5/.venv/bin/python \
LIGHTVAE_PTH=./checkpoints/lightvae_metaworld.safetensors \
LIGHTX2V_ROOT=../LightX2V \
WM_DELAY=6 \
bash wm4vla_rlinf/scripts/run_gr00t_n16_metaworld_wm4vla_subprocess.sh
```

After the history warmup, the evaluator pairs the predicted current image with
the oldest action in the delay window, `a[t-D]`, in GR00T's 4D policy-state
slot. The full executed action window `a[t-D:t]` remains the world-model
condition. It writes the same `results.json` success-rate format as the baseline
evaluator. Use `WM_DELAY=0` for a policy-only baseline without starting the
world-model subprocess. `DRY_RUN=1` prints the resolved training or evaluation
command without loading a model. Before the delay history is ready, the policy
state slot uses a zero action and the real current image.
