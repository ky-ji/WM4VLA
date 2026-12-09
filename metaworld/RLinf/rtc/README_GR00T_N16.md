# RTC Training and Evaluation for GR00T N1.6 on MetaWorld

This evaluator applies inference-time Real-Time Chunking (RTC) to an unchanged
GR00T N1.6 MetaWorld checkpoint. It reuses the standard GR00T evaluator's task
list, camera, reset seeds, success criterion, video writer, and `results.json`
format.

RTC operates on the normalized action tensor inside the N1.6 flow sampler. At
each Euler step it estimates the clean endpoint, computes its weighted overlap
error against the shifted previous chunk, maps that error back to the current
noisy action with a vector-Jacobian product, and corrects the predicted flow
velocity. Only after sampling does the checkpoint processor decode the action to
MetaWorld's 4D control space.

Training-time RTC is also supported. It runs ordinary SFT first and then resumes
the same official GR00T checkpoint with prefix-conditioned flow matching. Each
RTC sample draws a delay, inserts the clean ground-truth action prefix, assigns
the prefix GR00T forward-flow time one, and computes loss only on the valid
postfix. No model parameters or checkpoint keys are added. GR00T's DiT AdaNorm
exposes one global timestep per batch, so the adapter uses the postfix timestep
for that global condition and supplies the clean-prefix time per token through
the action encoder. This keeps the upstream DiT and checkpoint contract
unchanged.

## Training-Time RTC

The default split matches the Pi0.5 reference: 22,500 ordinary SFT steps followed
by 7,500 training-time RTC steps. Both phases share one output directory so the
official Hugging Face trainer preserves optimizer, scheduler, and global-step
state. The launcher fixes the LR scheduler budget at the combined 30,000 steps
in both phases.

```bash
VENV_PATH=./.venv \
DATASET_PATH=./data/metaworld_mt50 \
BASE_MODEL_PATH=./checkpoints/GR00T-N1.6-3B \
OUTPUT_DIR=./outputs/gr00t_n16_metaworld_training_time_rtc_30k \
SFT_STEPS=22500 \
RTC_STEPS=7500 \
RTC_MAX_DELAY=5 \
RTC_DELAY_DISTRIBUTION=exponential \
bash rtc/scripts/train_gr00t_n16_metaworld_training_time_rtc.sh
```

`RTC_MAX_DELAY` is exclusive: `5` samples delays 0 through 4. Set
`RTC_DELAY_DISTRIBUTION=uniform` for uniform prefix lengths. To resume the RTC
phase after the SFT checkpoint exists under `OUTPUT_DIR`, use:

```bash
START_PHASE=rtc \
bash rtc/scripts/train_gr00t_n16_metaworld_training_time_rtc.sh
```

For an interrupted run with a checkpoint in another directory, set
`RTC_RESUME_DIR=/path/to/checkpoint-N`; the launcher passes it to the official
trainer for both model and optimizer state loading.

The final checkpoint is `OUTPUT_DIR/checkpoint-30000` with the default split.
`SAVE_STEPS` defaults to 500 and must divide both phase boundaries so the
official trainer emits resumable checkpoints at those exact steps.

If ordinary 30k GR00T SFT is already available, continue it directly with a
7,500-step RTC phase:

```bash
START_PHASE=rtc \
SFT_STEPS=30000 \
RTC_STEPS=7500 \
RTC_RESUME_DIR=./outputs/gr00t_n16_metaworld_30k/checkpoint-30000 \
OUTPUT_DIR=./outputs/gr00t_n16_metaworld_30k \
bash rtc/scripts/train_gr00t_n16_metaworld_training_time_rtc.sh
```

Evaluate it without inference-time VJP guidance:

```bash
MODEL_PATH=./outputs/gr00t_n16_metaworld_training_time_rtc_30k/checkpoint-30000 \
RTC_DELAY=4 \
EXECUTE_HORIZON=5 \
NUM_TRIALS_PER_TASK=1 \
bash rtc/scripts/run_gr00t_n16_metaworld_training_time_rtc.sh \
  --tasks reach-v3 button-press-v3
```

For a fair comparison, use the same checkpoint, task list, episode seeds,
`RTC_DELAY`, `EXECUTE_HORIZON`, and number of policy flow steps for inference-time
and training-time RTC.

## Horizons

The N1.6 checkpoint has two distinct horizons:

- the internal padded flow tensor has shape `[batch, 50, 128]`;
- the MetaWorld processor exposes 16 valid 4D actions.

RTC samples the full internal tensor so it does not change the checkpoint model
contract. Temporal overlap and execution are bounded by the processor-visible
16-step horizon. Every run must satisfy:

```text
0 <= RTC_DELAY <= EXECUTE_HORIZON <= 16
```

## Inference-Time Smoke Test

From the `RLinf` directory:

```bash
NUM_TRIALS_PER_TASK=1 \
NUM_SAVE_VIDEOS=1 \
RTC_DELAY=4 \
EXECUTE_HORIZON=5 \
bash rtc/scripts/run_gr00t_n16_metaworld_rtc.sh \
  --tasks reach-v3 button-press-v3
```

The launcher defaults to:

- environment: `./.venv`;
- checkpoint: `.../gr00t_n16_metaworld_30k/checkpoint-30000`;
- four policy flow steps, matching the checkpoint configuration;
- delay 4 and execute horizon 5;
- 10 trials for every MetaWorld task and seed 0.

Override `VENV_PATH`, `MODEL_PATH`, `OUTPUT_DIR`, `CUDA_VISIBLE_DEVICES`,
`DEVICE`, `RTC_DELAY`, `EXECUTE_HORIZON`, `POLICY_NUM_STEPS`,
`PREFIX_ATTENTION_SCHEDULE`, or `MAX_GUIDANCE_WEIGHT` as needed.

## Multi-Seed Evaluation

Run the baseline and RTC with identical checkpoint, task, trial, episode, camera,
and seed settings. For example:

```bash
for seed in 0 1 2 3 4; do
  SEED=$seed \
  RTC_DELAY=4 \
  EXECUTE_HORIZON=5 \
  OUTPUT_DIR=./outputs/gr00t_n16_metaworld_rtc_eval/d4_h5_seed"$seed" \
  bash rtc/scripts/run_gr00t_n16_metaworld_rtc.sh
done
```

Each output directory contains `evaluation.log`, incrementally updated
`results.json`, and optional rollout videos. RTC performs one VJP per flow step,
so report inference latency separately from simulated delay in environment
steps.

## Tests

```bash
PYTHONPATH="$PWD/rtc/src:$PWD" pytest -q rtc/tests/test_gr00t_n16_rtc.py
```
