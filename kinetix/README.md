# WM4VLA on Kinetix

This directory contains the Kinetix 2D physics benchmark implementation for **WM4VLA: Real-Time VLAs with World Model Foresight**, built on [real-time-chunking-kinetix](https://github.com/Physical-Intelligence/real-time-chunking-kinetix).

It supports:
- Horizon-conditioned state world model training with uniform mixed-delay sampling ($h \sim \mathcal{U}\{1, \dots, 12\}$) and progressive curriculum variants.
- Frozen **WM4VLA** evaluation across 12 dynamic Kinetix environments (2,048 episodes per environment).
- Offline mixed-delay forecast dataset generation and **WM4VLA+** flow-policy fine-tuning.
- Baseline evaluation (Naive Async, RTC, Training-Time RTC, and stale/oracle observation controls) and result plotting.

---

## 1. Installation

Initialize the Kinetix simulator submodule from the repository root, then sync dependencies with `uv`:

```bash
# From the WM4VLA repository root
git submodule update --init --recursive

cd kinetix
uv sync
```

For scripts sharded across the 12 Kinetix environments, choose a GPU count that divides 12 (for example 1, 2, 3, 4, or 6 GPUs).

---

## 2. Expert Data and Base Flow Policies

You can download the official RTC expert trajectories (`gs://rtc-assets/expert/`) and imitation learning policies (`gs://rtc-assets/bc/`), or regenerate them from scratch. Point `EXPERT_RUN` to the directory containing `data/` (for example `./expert` or `./logs-expert/<run-name>`):

```bash
EXPERT_RUN="./expert"

# 1. Train expert RL policies (optional if using gs://rtc-assets/expert)
uv run src/train_expert.py

# 2. Collect 1M-transition datasets per environment (written to "${EXPERT_RUN}/data/")
uv run src/generate_data.py --config.run-path "${EXPERT_RUN}"

# 3. Train base chunk-16 flow matching BC policies
uv run src/train_flow.py \
  --config.run-path "${EXPERT_RUN}" \
  --config.output-dir ./outputs/train/bc_chunk16 \
  --config.eval.model.action-chunk-size 16
```

---

## 3. Train the Horizon-Conditioned State World Model

The main paper setup trains an environment-state world model with uniform mixed-delay sampling over horizons $h \in \{1, \dots, 12\}$ (`src/mlp_action_sequence_env_mixed_delay.py`):

```bash
CUDA_VISIBLE_DEVICES=0 uv run src/mlp_action_sequence_env_mixed_delay.py \
  --config.run-path "${EXPERT_RUN}" \
  --config.output-dir ./outputs/train/wm_mixed_delay_d1_12 \
  --config.num-epochs 55 \
  --config.batch-size 4096 \
  --config.min-delay 1 \
  --config.max-delay 12
```

For the progressive curriculum and full-state ablation variants, see `src/mlp_action_sequence_env_progressive_curriculum.py` and `src/mlp_action_sequence_all_progressive_curriculum.py`.

---

## 4. Evaluate Frozen WM4VLA

Evaluate the frozen base flow policy with world model foresight across world-model delays $d_{\mathrm{WM}} \in \{1, 2, 3, 4\}$ and policy delays $d_{\pi} \in \{0, \dots, 8\}$ subject to $d_{\mathrm{WM}} + d_{\pi} \le 12$ (2,048 episodes per environment):

```bash
BC_RUN="./outputs/train/bc_chunk16/run0"

CUDA_VISIBLE_DEVICES=0 uv run src/eval_wm4vla_env.py \
  --run-path "${BC_RUN}" \
  --wm-checkpoint-path ./outputs/train/wm_mixed_delay_d1_12/checkpoints/best.pkl \
  --config.model.action-chunk-size 16 \
  --output-dir ./outputs/eval/wm4vla_frozen
```

---

## 5. Offline Forecast Generation and WM4VLA+ Adaptation

### 5.1 Generate Mixed-Delay Forecast Dataset

```bash
CUDA_VISIBLE_DEVICES=0 uv run src/generate_wm_random_delay_dataset.py \
  --config.run-path "${EXPERT_RUN}" \
  --config.wm-checkpoint-path ./outputs/train/wm_mixed_delay_d1_12/checkpoints/best.pkl \
  --config.output-dir ./outputs/offline_dataset/random_delay_chunk16_d0_12 \
  --config.min-delay 0 \
  --config.max-delay 12 \
  --config.action-chunk-size 16 \
  --config.num-samples-per-level 200000
```

### 5.2 Fine-Tune the Flow Policy (WM4VLA+)

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run src/train_flow_on_wm_delay_datasets.py \
  --config.data-root ./outputs/offline_dataset/random_delay_chunk16_d0_12 \
  --config.load-dir "${BC_RUN}/31" \
  --config.output-dir ./outputs/train/wm4vla_plus_chunk16_d0_12 \
  --config.min-delay 0 \
  --config.max-delay 12 \
  --config.num-epochs 32 \
  --config.model.action-chunk-size 16 \
  --config.batch-size 256 \
  --config.learning-rate 1e-4
```

### 5.3 Evaluate WM4VLA+

```bash
CUDA_VISIBLE_DEVICES=0 uv run src/eval_wm4vla_env.py \
  --run-path ./outputs/train/wm4vla_plus_chunk16_d0_12 \
  --wm-checkpoint-path ./outputs/train/wm_mixed_delay_d1_12/checkpoints/best.pkl \
  --config.model.action-chunk-size 16 \
  --output-dir ./outputs/eval/wm4vla_plus
```

---

## 6. Baselines, Controls, and Plotting

- **Naive Async and RTC baselines**: `uv run src/eval_flow.py --run-path "${BC_RUN}" --config.model.action-chunk-size 16 --output-dir ./outputs/eval/flow_baselines`
- **Stale and oracle observation controls**: see [doc/observation_controls.md](doc/observation_controls.md) and `src/eval_observation_controls.py` (unit tests in `tests/test_observation_controls.py`).
- **Plotting**: `src/plot_wm4vla.py` plots Kinetix solve rates across inference delays and execution horizons from evaluation CSVs.
