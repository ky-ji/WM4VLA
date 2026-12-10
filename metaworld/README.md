# WM4VLA on Meta-World MT50

This directory contains the full visual world model, acceleration, policy adaptation, and closed-loop evaluation codebase for Meta-World MT50 in **WM4VLA: Real-Time VLAs with World Model Foresight**.

The stack keeps three sibling workspaces under `metaworld/` so relative paths resolve cleanly out of the box:

- `LightX2V/`: LightVAE distillation (`projects/wan21_lightvae_distill/`) for fast video encoding and decoding.
- `cosmos-predict2.5/`: Multi-horizon action-conditioned world model training, DMD2 few-step distillation, 31.3 ms acceleration benchmarking, DreamDojo transfer, and conditioning ablations (`wm4vla/`).
- `RLinf/`: Meta-World MT50 closed-loop evaluation (`wm4vla_rlinf/`, `toolkits/eval_scripts_openpi/`, `toolkits/eval_scripts_gr00t/`) and offline WM4VLA+ policy adaptation for $\pi_{0.5}$ and GR00T-N1.6.

---

## 1. Environments and Prerequisites

Because `cosmos-predict2.5` (PyTorch / TransformerEngine / Cosmos stack) and `RLinf` (MuJoCo / OpenPI / GR00T stack) have separate dependency pins, maintain separate virtual environments inside each subdirectory:

1. **World model environment** (`metaworld/cosmos-predict2.5/.venv`): follow [cosmos-predict2.5/README.md](cosmos-predict2.5/README.md) and install LightX2V dependencies from [LightX2V/requirements.txt](LightX2V/requirements.txt).
2. **Policy and simulation environment** (`metaworld/RLinf/.venv`): follow [RLinf/README.md](RLinf/README.md) with Meta-World and OpenPI support (and optional Isaac-GR00T support for Section 7).

### Official WM4VLA Checkpoints (Hugging Face)

If you want to benchmark the 31.3 ms world model or reproduce the Meta-World MT50 evaluation tables directly without retraining from scratch, download the verified checkpoints from [**`Kerwin0001/WM4VLA`**](https://huggingface.co/Kerwin0001/WM4VLA):

| Artifact | Path in [`Kerwin0001/WM4VLA`](https://huggingface.co/Kerwin0001/WM4VLA) | Size | Used For |
| :--- | :--- | :---: | :--- |
| Meta-World LightVAE (`step 10k`) | `metaworld/lightvae/lightvae_step_0010000.safetensors` | 16 MB | `LIGHTVAE_PTH` (Cosmos & DreamDojo) |
| Cosmos-Predict2.5-2B 1-step Student | `metaworld/cosmos_predict2_5_2b_dmd2_1step/model_ema_bf16.pt` | 3.8 GB | `WM_CHECKPOINT_PATH` (Table 1, 2, 4) |
| Meta-World T5 Task Embeddings | `metaworld/cosmos_predict2_5_2b_dmd2_1step/t5_embeddings.pkl` | 50 MB | `METAWORLD_T5_EMB_PATH` |
| Base $\pi_{0.5}$ Meta-World SFT (`30k`) | `metaworld/pi05_base_sft_30k/full_weights.pt` | 8.0 GB | `OPENPI_CKPT` for Table 1 & DreamDojo frozen `WM4VLA` |
| $\pi_{0.5}$ `WM4VLA+` (`30k`, Cosmos) | `metaworld/pi05_wm4vla_plus_cosmos_30k/full_weights.pt` | 8.0 GB | `OPENPI_CKPT` for Table 2 `WM4VLA+` |
| DreamDojo-2B Teacher (`20k`) | `metaworld/dreamdojo_2b_teacher_20k/model_ema_bf16.pt` | 4.0 GB | `WM4VLA_DREAMDOJO_TEACHER_CKPT` |
| DreamDojo-2B 1-step Student | `metaworld/dreamdojo_2b_dmd2_1step/model_ema_bf16.pt` | 4.0 GB | `WM_CHECKPOINT_PATH` (`WM_BACKEND=dreamdojo`) |
| DreamDojo CR1 Empty Text Embedding | `metaworld/dreamdojo_2b_dmd2_1step/cr1_empty_string_text_embeddings.pt` | 98 MB | `DREAMDOJO_CR1_EMB_PATH` |
| $\pi_{0.5}$ `WM4VLA+` (`15k`, DreamDojo) | `metaworld/pi05_wm4vla_plus_dreamdojo_15k/full_weights.pt` | 8.0 GB | `OPENPI_CKPT` for DreamDojo `WM4VLA+` |

Each released $\pi_{0.5}$ directory bundles `lerobot/metaworld_mt50/norm_stats.json`, so you can pass that same directory as `NORM_STATS_DIR`. To download the full suite (~36 GB) and verify checksums:

```bash
huggingface-cli download Kerwin0001/WM4VLA --local-dir metaworld/checkpoints/wm4vla_hf
cd metaworld/checkpoints/wm4vla_hf && sha256sum --ignore-missing -c SHA256SUMS.txt
```

### Upstream Datasets and Base Weights (for Training from Scratch)

Place downloaded datasets under `metaworld/data/lerobot/metaworld_mt50` (matching LeRobot cache layout `HF_LEROBOT_HOME=metaworld/data` for `repo_id="lerobot/metaworld_mt50"`) and pretrained checkpoints under `metaworld/checkpoints/`:

| Artifact | Source | Default Variable |
| :--- | :--- | :--- |
| Meta-World MT50 dataset (LeRobot v2.1 format, with `meta/tasks.jsonl`) | `lerobot/metaworld_mt50` (v2.1 revision) on Hugging Face | `HF_LEROBOT_HOME=../data`, `METAWORLD_DATA_ROOT=../data/lerobot/metaworld_mt50` |
| T5-11B text encoder | `google-t5/t5-11b` on Hugging Face | `--t5-model ../checkpoints/google-t5-11b` |
| Cosmos-Predict2.5-2B base weights | `nvidia/Cosmos-Predict2.5-2B` on Hugging Face | `COSMOS_PREDICT2_DEFAULT_LOAD_PATH` |
| Wan2.1 VAE and LightVAE init weights | `lightx2v/Autoencoders` on Hugging Face | `../checkpoints/lightx2v/Wan2.1_VAE.pth`, `lightvaew2_1.pth` |
| Pretrained $\pi_{0.5}$ Meta-World SFT policy | `RLinf/RLinf-Pi05-MetaWorld-SFT` on Hugging Face | `OPENPI_CKPT`, `NORM_STATS_DIR` |

> **Note on LeRobot v2.1 metadata**: The T5 precomputation script (`precompute_libero_t5.py`) and Meta-World dataset loaders read LeRobot v2.1 parquet files together with `meta/tasks.jsonl`. If downloading `lerobot/metaworld_mt50` from Hugging Face, check out a v2.1 revision that includes `meta/tasks.jsonl` (prior to the v3 `meta/tasks.parquet` migration).

---

## 2. Stage 1: Distill LightVAE

Distill the Wan2.1 VAE into a fast domain-adapted LightVAE on Meta-World MT50 frames. Update paths in `projects/wan21_lightvae_distill/config.metaworld.delay0_8.8gpu.json` if your dataset or pretrained VAE lives elsewhere.

```bash
cd metaworld/LightX2V
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 \
bash projects/wan21_lightvae_distill/train_metaworld_delay0_8_8gpu.sh

# Copy or symlink the exported LightVAE weights to the shared checkpoints directory
mkdir -p ../checkpoints
cp ./outputs/vae/metaworld/wan21_lightvae_distill_metaworld_delay0_8_ddp8/exports/lightvae_step_0010000.safetensors \
   ../checkpoints/lightvae_metaworld.safetensors
```

See [LightX2V/projects/wan21_lightvae_distill/README.md](LightX2V/projects/wan21_lightvae_distill/README.md) for reconstruction evaluation details.

---

## 3. Stage 2: Precompute T5 Embeddings and Train the World Model Teacher

### 3.1 Precompute Task Text Embeddings

```bash
cd metaworld/cosmos-predict2.5
CUDA_VISIBLE_DEVICES=0 python wm4vla/scripts/precompute_libero_t5.py \
  --data-root ../data/lerobot/metaworld_mt50 \
  --t5-model ../checkpoints/google-t5-11b
```

This writes `t5_embeddings.pkl` into `${METAWORLD_DATA_ROOT}/meta/t5_embeddings.pkl`.

### 3.2 Train the Multi-Horizon World Model Teacher

The paper teacher trains with uniform horizon sampling $h \in \{1, \dots, 6\}$, 6-slot action-prefix cross-attention conditioning, and the distilled LightVAE tokenizer:

```bash
cd metaworld/cosmos-predict2.5
COSMOS_PREDICT2_DEFAULT_LOAD_PATH=../checkpoints/cosmos_predict2.5_2b/base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt \
METAWORLD_DATA_ROOT=../data/lerobot/metaworld_mt50 \
LIGHTVAE_PTH=../checkpoints/lightvae_metaworld.safetensors \
LIGHTX2V_ROOT=../LightX2V \
IMAGINAIRE_OUTPUT_ROOT=./outputs/metaworld_teacher_delay1_6 \
SAMPLED_DELAY_MIN=1 \
SAMPLED_DELAY_MAX=6 \
MAX_ITER=20000 \
BATCH_SIZE=64 \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash wm4vla/scripts/train_wm_metaworld.sh
```

Export the consolidated EMA weights (`model_ema_bf16.pt`) from the saved DCP checkpoint directory:

```bash
TEACHER_ITER_DIR=./outputs/metaworld_teacher_delay1_6/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_metaworld_mt50_256_skip_dynamics_single_cam/checkpoints/iter_000020000
python scripts/convert_distcp_to_pt.py "${TEACHER_ITER_DIR}/model" "${TEACHER_ITER_DIR}"
```

To evaluate the teacher across horizons on the validation split:

```bash
CKPT="${TEACHER_ITER_DIR}/model_ema_bf16.pt" \
EVAL_OUTPUT_DIR=./outputs/teacher_eval \
METAWORLD_DATA_ROOT=../data/lerobot/metaworld_mt50 \
LIGHTVAE_PTH=../checkpoints/lightvae_metaworld.safetensors \
LIGHTX2V_ROOT=../LightX2V \
bash wm4vla/scripts/eval_wm_mixed_delay_metaworld_parallel.sh
```

---

## 4. Stage 3: DMD2 Distillation and 31.3 ms Acceleration Benchmark

### 4.1 DMD2 Distillation

Distill the multi-step teacher into a guidance-free few-step student (evaluated at 1 denoising step for 31.3 ms deployment):

```bash
cd metaworld/cosmos-predict2.5
WM4VLA_METAWORLD_TEACHER_CKPT="${TEACHER_ITER_DIR}/model_ema_bf16.pt" \
METAWORLD_DATA_ROOT=../data/lerobot/metaworld_mt50 \
LIGHTVAE_PTH=../checkpoints/lightvae_metaworld.safetensors \
LIGHTX2V_ROOT=../LightX2V \
IMAGINAIRE_OUTPUT_ROOT=./outputs/metaworld_student_dmd2 \
MAX_ITER=1000 \
STUDENT_LR_HORIZON=200 \
FAKE_SCORE_LR_HORIZON=800 \
BATCH_SIZE=64 \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash wm4vla/scripts/train_distill_metaworld.sh

STUDENT_ITER_DIR=./outputs/metaworld_student_dmd2/cosmos_interactive/cosmos3_interactive/dmd2_trigflow_distill_wm_metaworld_mt50_256/checkpoints/iter_000001000
python scripts/convert_distcp_to_pt.py "${STUDENT_ITER_DIR}/model" "${STUDENT_ITER_DIR}"
```

### 4.2 Benchmark the 31.3 ms Accelerated Runtime

The post-training acceleration runtime (full-graph compilation, source-only encoding, and selective decoding) is implemented in [`RLinf/wm4vla_rlinf/src/wm4vla_rlinf/adapters/posttrain_acceleration.py`](RLinf/wm4vla_rlinf/src/wm4vla_rlinf/adapters/posttrain_acceleration.py). Benchmark steady-state eager vs. accelerated image-to-image latency on a single GPU:

```bash
cd metaworld/cosmos-predict2.5
CUDA_VISIBLE_DEVICES=0 python wm4vla/scripts/benchmark_accelerated_metaworld_wm.py \
  --mode compare \
  --checkpoint-path "${STUDENT_ITER_DIR}/model_ema_bf16.pt" \
  --lightvae-pth ../checkpoints/lightvae_metaworld.safetensors \
  --lightx2v-root ../LightX2V \
  --data-root ../data/lerobot/metaworld_mt50 \
  --t5-emb-path ../data/lerobot/metaworld_mt50/meta/t5_embeddings.pkl
```

To measure visual fidelity (PSNR and SSIM) of the distilled student on Meta-World validation pairs, use `wm4vla/scripts/eval_distilled_world_model.py`.

---

## 5. Stage 4: Offline Forecast Generation and WM4VLA+ Policy Adaptation

### 5.1 Generate Mixed-Horizon World Model Forecasts

Generate offline predicted observations across delays $h \in \{1, \dots, 6\}$ using the distilled world model:

```bash
cd metaworld/RLinf
WM_CHECKPOINT_PATH=/path/to/student/iter_000001000/model_ema_bf16.pt \
LIGHTVAE_PTH=../checkpoints/lightvae_metaworld.safetensors \
METAWORLD_DATA_ROOT=../data/lerobot/metaworld_mt50 \
METAWORLD_T5_EMB_PATH=../data/lerobot/metaworld_mt50/meta/t5_embeddings.pkl \
HF_LEROBOT_HOME=../data \
OUTPUT_ROOT=./outputs/wm4vla_offline_delay1_6 \
bash wm4vla_rlinf/scripts/generate_metaworld_random_delay_5_8_lightweight.sh
```

### 5.2 Fine-Tune $\pi_{0.5}$ for WM4VLA+

Adapt the pretrained $\pi_{0.5}$ policy on the generated world-model forecasts (8 GPUs, micro-batch 4, global batch 32, 30,000 optimizer updates, seed 0):

```bash
cd metaworld/RLinf
WM_IMAGE_ROOT=./outputs/wm4vla_offline_delay1_6 \
HF_LEROBOT_HOME=../data \
TRAIN_DATA_PATHS=../data \
MODEL_PATH=../checkpoints/RLinf-Pi05-MetaWorld-SFT \
SAVE_ROOT=./outputs/rlinf_wm4vla_plus \
bash wm4vla_rlinf/scripts/train_metaworld_pi05_random_delay_5_8_lightweight.sh
```

See [RLinf/wm4vla_rlinf/docs/metaworld_real_image_control_train.md](RLinf/wm4vla_rlinf/docs/metaworld_real_image_control_train.md) for matched real-image control runs.

---

## 6. Stage 5: Closed-Loop Meta-World MT50 Evaluation

WM4VLA runs the distilled world model in a dedicated subprocess communicating with the RLinf Meta-World MT50 evaluator. This isolates the Cosmos and RLinf Python environments and evaluates across VLA delays $d \in \{1, 2, 3, 4\}$. With measured latencies $\delta_{\mathrm{WM}} = 31.3\,\mathrm{ms}$ and $\delta_{\mathrm{VLA}} = 63.7\,\mathrm{ms}$ ($\rho = 0.491$), the calibrated forecast horizons $h(d) = \lceil 1.491\,d \rceil$ map $(d, h) \in \{(1, 2), (2, 3), (3, 5), (4, 6)\}$. Pass the forecast horizon $h$ via `WM_DELAY` (and set `WM_ACCELERATED=true` to enable the compiled LightVAE runtime inside the subprocess):

```bash
cd metaworld/RLinf
OPENPI_CKPT=/path/to/pi05_checkpoint/full_weights.pt \
NORM_STATS_DIR=../checkpoints/RLinf-Pi05-MetaWorld-SFT \
WM_CHECKPOINT_PATH=/path/to/student/iter_000001000/model_ema_bf16.pt \
LIGHTVAE_PTH=../checkpoints/lightvae_metaworld.safetensors \
METAWORLD_T5_EMB_PATH=../data/lerobot/metaworld_mt50/meta/t5_embeddings.pkl \
WM_DELAY=2 \
EVAL_SEED=0 \
POLICY_GPU=0 \
WM_GPU=0 \
bash wm4vla_rlinf/scripts/run_openpi_metaworld_wm4vla_subprocess.sh
```

For multi-GPU sweeps across seeds (`0 1 2`) and horizons (`2 3 5 6`) comparing frozen `WM4VLA` and adapted `WM4VLA+`, use `RLinf/wm4vla_rlinf/scripts/eval_openpi_metaworld_wm4vla_vs_plus_8gpu.sh`.

---

## 7. Transferability and Ablations

### 7.1 DreamDojo World Model Transfer

Train, export, distill, and evaluate DreamDojo on Meta-World MT50 using `DREAMDOJO_2B_PRETRAIN_PATH` and `DREAMDOJO_CR1_EMB_PATH` from the official NVIDIA DreamDojo release:

```bash
cd metaworld/cosmos-predict2.5

# 1. Teacher fine-tuning & EMA export
DREAMDOJO_2B_PRETRAIN_PATH=/path/to/dreamdojo_2b_pretrain/iter_000140000 \
DREAMDOJO_CR1_EMB_PATH=/path/to/cr1_empty_string_text_embeddings.pt \
METAWORLD_DATA_ROOT=../data/lerobot/metaworld_mt50 \
LIGHTVAE_PTH=../checkpoints/lightvae_metaworld.safetensors \
IMAGINAIRE_OUTPUT_ROOT=./outputs/dreamdojo_teacher \
bash wm4vla/scripts/train_dreamdojo_metaworld.sh

DD_TEACHER_DIR=./outputs/dreamdojo_teacher/wm4vla_dreamdojo_action_conditioned/dreamdojo_2b_external_lightvae_crossattn/dreamdojo_2b_metaworld_mt50_256_delay1_6_crossattn/checkpoints/iter_000020000
python scripts/convert_distcp_to_pt.py "${DD_TEACHER_DIR}/model" "${DD_TEACHER_DIR}"

# 2. DMD2 distillation (exports model_ema_bf16.pt at train end)
WM4VLA_DREAMDOJO_TEACHER_CKPT="${DD_TEACHER_DIR}/model_ema_bf16.pt" \
DREAMDOJO_CR1_EMB_PATH=/path/to/cr1_empty_string_text_embeddings.pt \
METAWORLD_DATA_ROOT=../data/lerobot/metaworld_mt50 \
LIGHTVAE_PTH=../checkpoints/lightvae_metaworld.safetensors \
IMAGINAIRE_OUTPUT_ROOT=./outputs/dreamdojo_student \
bash wm4vla/scripts/train_distill_dreamdojo_metaworld.sh
```

Evaluate the distilled DreamDojo world model in Meta-World MT50 via the subprocess launcher with `WM_BACKEND=dreamdojo`:

```bash
cd metaworld/RLinf
WM_BACKEND=dreamdojo \
DREAMDOJO_CR1_EMB_PATH=/path/to/cr1_empty_string_text_embeddings.pt \
OPENPI_CKPT=/path/to/pi05_checkpoint/full_weights.pt \
NORM_STATS_DIR=../checkpoints/RLinf-Pi05-MetaWorld-SFT \
WM_CHECKPOINT_PATH=/path/to/dreamdojo_student/.../model_ema_bf16.pt \
LIGHTVAE_PTH=../checkpoints/lightvae_metaworld.safetensors \
WM_DELAY=2 WM_MAX_DELAY=6 EVAL_SEED=0 POLICY_GPU=0 WM_GPU=0 \
bash wm4vla_rlinf/scripts/run_openpi_metaworld_wm4vla_subprocess.sh
```

### 7.2 GR00T-N1.6 VLA Generalization

Full setup, Meta-World SFT, WM4VLA+ adaptation, RTC / TT-RTC baselines, and subprocess evaluation for NVIDIA GR00T-N1.6 are documented in:

- [RLinf/examples/sft/gr00t_n16/README.md](RLinf/examples/sft/gr00t_n16/README.md)
- [RLinf/rtc/README_GR00T_N16.md](RLinf/rtc/README_GR00T_N16.md)
- Main evaluation launcher: `RLinf/wm4vla_rlinf/scripts/run_gr00t_n16_metaworld_wm4vla_subprocess.sh`

### 7.3 Conditioning and Architecture Ablations

Ablation launchers under `metaworld/cosmos-predict2.5/wm4vla/scripts/`:

| Ablation | Teacher Script | Distillation / Eval Scripts |
| :--- | :--- | :--- |
| Horizon-Specific Teachers ($h \in \{1, \dots, 6\}$) | `FIXED_DELAY=k IMAGINAIRE_OUTPUT_ROOT=./outputs/metaworld_fixed_h${k} bash wm4vla/scripts/train_wm_metaworld.sh` | `eval_wm_mixed_delay_metaworld_parallel.sh` |
| No Action Conditioning | `train_wm_mixed_delay_metaworld_no_action_condition.sh` | `train_distill_mixed_delay_metaworld_no_action_condition.sh`, `eval_distilled_mixed_delay_metaworld_no_action_condition.sh` |
| No Horizon Conditioning | `train_wm_mixed_delay_metaworld_no_horizon_condition.sh` | `train_distill_mixed_delay_metaworld_no_horizon_condition.sh`, `eval_wm_mixed_delay_metaworld_no_horizon_condition.sh` |
| Wan2.1 VAE (No LightVAE) | `train_wm_mixed_delay_metaworld_wan2pt1.sh` | `train_distill_mixed_delay_metaworld_wan2pt1.sh` |
| Causal Multi-Horizon Attention (K6 Tree) | `train_wm_k6_tree_metaworld.sh` | See [cosmos-predict2.5/wm4vla/doc/k6_tree_main_conditioning_ablation.md](cosmos-predict2.5/wm4vla/doc/k6_tree_main_conditioning_ablation.md) |
