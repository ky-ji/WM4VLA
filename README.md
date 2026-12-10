<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner_light.svg">
    <img src="assets/banner_light.svg" alt="WM4VLA: Real-Time VLAs with World Model Foresight" width="580">
  </picture>
</p>

<p>
  <strong>Accelerate visual world models from 4.18 s to 31.3 ms (133.5&times;) on a single RTX 4090<br>
  and enable execution-aligned asynchronous VLA control.</strong>
</p>

<p>
  <a href="https://huggingface.co/Kerwin0001/WM4VLA"><img src="https://img.shields.io/badge/Checkpoints-Hugging_Face-F59E0B?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Checkpoints"></a>
  <a href="#world-model-acceleration-on-one-nvidia-rtx-4090"><img src="https://img.shields.io/badge/RTX_4090_Latency-31.3_ms_(133.5x)-1D4ED8?style=for-the-badge" alt="RTX 4090 Latency 31.3 ms"></a>
  <a href="#meta-world-mt50-success-rate"><img src="https://img.shields.io/badge/Real--Time_VLA-SOTA_vs._RTC_%26_VLASH-15803D?style=for-the-badge" alt="SOTA Real-Time VLA"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-4338CA?style=for-the-badge" alt="AAAI 2027"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-334155?style=for-the-badge" alt="Apache 2.0 License"></a>
</p>

<p>
  <a href="#what-this-repository-provides">Features</a> &nbsp;&bull;&nbsp;
  <a href="#method--acceleration-architecture">Method</a> &nbsp;&bull;&nbsp;
  <a href="#model-zoo">Model Zoo</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&bull;&nbsp;
  <a href="#repository-structure">Structure</a> &nbsp;&bull;&nbsp;
  <a href="#citation">Citation</a>
</p>

<br>

<table>
  <tr>
    <td align="center" valign="top" width="25%">
      <strong>&#9889; 31.3 ms</strong><br>
      <sub>Image-to-image latency<br>Single NVIDIA RTX 4090</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <strong>&#128640; 133.5&times; Speedup</strong><br>
      <sub>4178.7 ms &rarr; 31.3 ms<br>PSNR 34.43 &rarr; 37.33 dB</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <strong>&#127942; SOTA Real-Time</strong><br>
      <sub>Beats RTC, VLASH &amp; REMAC<br>+7.4 to +12.7 pp avg</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <strong>&#129513; Generalizable</strong><br>
      <sub>WMs: Cosmos, DreamDojo<br>VLAs: &pi;<sub>0.5</sub>, GR00T-N1.6</sub>
    </td>
  </tr>
</table>

<br>

<img src="assets/teaser.png" alt="WM4VLA: Synchronous vs. Asynchronous vs. World Model Foresight" width="92%">

<p>
  <em>WM4VLA mitigates observation&ndash;execution misalignment in real-time asynchronous VLA control by forecasting the execution-time observation in 31.3 ms before policy inference.</em>
</p>

</div>

---

## What This Repository Provides

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>&#9889; Visual World Model Acceleration</h3>
      <p>Turn heavy video diffusion world models into <strong>31.3 ms</strong> single-GPU predictors without sacrificing visual fidelity:</p>
      <ul>
        <li><strong>Skip-dynamics multi-horizon DiT</strong> that directly predicts the execution-time frame without rolling out intermediate video frames.</li>
        <li><strong>Six cumulative optimizations</strong>: guidance-free inference, DMD2 few-step distillation, LightVAE distillation, full-graph <code>torch.compile</code>, source-only encoding, and selective decoding.</li>
        <li><strong>Reusable runtime &amp; profiler</strong>: drop-in acceleration wrapper (<a href="metaworld/RLinf/wm4vla_rlinf/src/wm4vla_rlinf/adapters/posttrain_acceleration.py"><code>posttrain_acceleration.py</code></a>) and isolated eager-vs-accelerated latency benchmark (<a href="metaworld/cosmos-predict2.5/wm4vla/scripts/benchmark_accelerated_metaworld_wm.py"><code>benchmark_accelerated_metaworld_wm.py</code></a>).</li>
        <li>Supports training and transfer on <strong>Cosmos-Predict2.5-2B</strong> and <strong>DreamDojo</strong>.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>&#129302; Real-Time Asynchronous VLA Execution</h3>
      <p>Align visual observations with action execution time for delayed closed-loop manipulation and control:</p>
      <ul>
        <li><strong>Zero-retraining foresight (<code>WM4VLA</code>)</strong>: plug a fast world model in front of any frozen VLA policy to forecast execution-time observations.</li>
        <li><strong>Foresight-aware adaptation (<code>WM4VLA+</code>)</strong>: offline mixed-horizon forecast generation and policy fine-tuning to close the real-to-predicted image gap.</li>
        <li><strong>Subprocess isolation</strong>: run Cosmos/LightX2V world models and RLinf/OpenPI/GR00T policies in separate Python environments cleanly.</li>
        <li>Ready-to-run stacks for <strong>&pi;<sub>0.5</sub></strong>, <strong>GR00T-N1.6</strong>, and <strong>Kinetix flow policies</strong>.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Method & Acceleration Architecture

### Execution-Aligned Forecast-then-Act Schedule

Asynchronous action chunking hides VLA latency by overlapping inference with robot motion, yet each new chunk is still planned from a stale observation. **WM4VLA** places fast world-model forecasting directly ahead of VLA inference: starting from observation $o_{t-h}$ and committed action prefix $M_{t,h}$, the world model predicts the execution-time frame $\hat{o}_t$, and the VLA plans the next chunk $U_t$ aligned to execution start $t$.

<div align="center">
  <img src="assets/pipeline.png" alt="Execution-aligned WM4VLA scheduling pipeline" width="92%">
  <p><em>Execution-aligned scheduling coordinates ongoing robot execution with sequential world-model forecasting and VLA inference at horizon <i>h</i> = <i>d</i><sub>WM</sub> + <i>d</i>.</em></p>
</div>

### Horizon-Conditioned DiT & 6-Stage Acceleration Stack

<table>
  <tr>
    <td width="42%" align="center" valign="middle">
      <img src="assets/arch.png" alt="Horizon and action conditioning in the DiT block" width="92%">
      <p><sub><em>Normalized horizon modulates AdaLN pathways while masked committed actions enter cross-attention.</em></sub></p>
    </td>
    <td width="58%" valign="top">
      <h4>End-to-End Latency Waterfall (Single RTX 4090)</h4>
      <ol>
        <li><strong>Base world model</strong> &mdash; <code>4178.7 ms</code> (<code>1.0&times;</code>)</li>
        <li><strong>+ No classifier-free guidance</strong> &mdash; <code>2259.7 ms</code> (<code>1.8&times;</code>): drops the unconditional DiT branch at every step.</li>
        <li><strong>+ DMD2 distillation</strong> &mdash; <code>127.4 ms</code> (<code>32.8&times;</code>): distills multi-step rectified flow into a 1-step inference student.</li>
        <li><strong>+ Distilled LightVAE</strong> &mdash; <code>96.2 ms</code> (<code>43.4&times;</code>): replaces Wan2.1 VAE with a pruned, domain-adapted tokenizer while raising PSNR to <code>37.34 dB</code>.</li>
        <li><strong>+ Full-graph compilation</strong> &mdash; <code>42.9 ms</code> (<code>97.4&times;</code>): compiles the static-shape student DiT with CUDA graphs.</li>
        <li><strong>+ Source-only encoding</strong> &mdash; <code>34.9 ms</code> (<code>119.7&times;</code>): encodes only the conditioning frame and zero-pads unused latent slots.</li>
        <li><strong>+ Selective decoding</strong> &mdash; <strong><code>31.3 ms</code> (<code>133.5&times;</code>)</strong>: decodes only the predicted target frame needed by the VLA.</li>
      </ol>
    </td>
  </tr>
</table>

---

## Model Zoo

Official SHA-256 verified Meta-World MT50 checkpoints (Cosmos-Predict2.5-2B core suite and DreamDojo transfer suite) are hosted on Hugging Face at [**`Kerwin0001/WM4VLA`**](https://huggingface.co/Kerwin0001/WM4VLA):

| Suite | Component | Path in [`Kerwin0001/WM4VLA`](https://huggingface.co/Kerwin0001/WM4VLA) | Size | Paper Result |
| :--- | :--- | :--- | :---: | :--- |
| **Cosmos Core** | LightVAE Tokenizer (`step 10k`) | `metaworld/lightvae/lightvae_step_0010000.safetensors` | 16 MB | Shared tokenizer (Table 1, 2, 4 & DreamDojo) |
| | Cosmos-Predict2.5-2B Student (1-step DMD2) | `metaworld/cosmos_predict2_5_2b_dmd2_1step/model_ema_bf16.pt` | 3.8 GB | **31.3 ms** on 1&times; RTX 4090 (Table 1 & 2 WM) |
| | Meta-World T5 Task Embeddings | `metaworld/cosmos_predict2_5_2b_dmd2_1step/t5_embeddings.pkl` | 50 MB | Conditioning embeddings for Cosmos inference |
| | Base &pi;<sub>0.5</sub> SFT Policy (`30k`) + `norm_stats` | `metaworld/pi05_base_sft_30k/full_weights.pt` | 8.0 GB | Table 1 frozen `WM4VLA` (**55.91%** avg) |
| | &pi;<sub>0.5</sub> `WM4VLA+` Policy (`30k`) + `norm_stats` | `metaworld/pi05_wm4vla_plus_cosmos_30k/full_weights.pt` | 8.0 GB | Table 2 adapted `WM4VLA+` (**63.16%** avg) |
| **DreamDojo** | DreamDojo-2B Teacher (`20k`) | `metaworld/dreamdojo_2b_teacher_20k/model_ema_bf16.pt` | 4.0 GB | Multi-horizon teacher (`h=1..6`) |
| | DreamDojo-2B Student (1-step DMD2) + CR1 Emb | `metaworld/dreamdojo_2b_dmd2_1step/model_ema_bf16.pt` | 4.1 GB | Frozen `WM4VLA` (**58.43%** avg) |
| | &pi;<sub>0.5</sub> `WM4VLA+` Policy (`15k`, `gbs=64`) + `norm_stats` | `metaworld/pi05_wm4vla_plus_dreamdojo_15k/full_weights.pt` | 8.0 GB | Adapted `WM4VLA+` (**62.78%** avg) |

```bash
# Download the full Meta-World + DreamDojo suite (~36 GB)
huggingface-cli download Kerwin0001/WM4VLA --local-dir ./metaworld/checkpoints/wm4vla_hf
```

See the [Model Card](https://huggingface.co/Kerwin0001/WM4VLA) and [`metaworld/README.md`](metaworld/README.md#official-wm4vla-checkpoints-hugging-face) for selective downloads, SHA-256 verification, and upstream license terms.

---

## Quick Start

> [!TIP]
> **Reusing the 31.3 ms acceleration stack in your own project?** Start directly from [`posttrain_acceleration.py`](metaworld/RLinf/wm4vla_rlinf/src/wm4vla_rlinf/adapters/posttrain_acceleration.py) (full-graph `torch.compile`, compile-safe RMSNorm/RoPE, source-only VAE encoding, and selective target-frame decoding) and [`benchmark_accelerated_metaworld_wm.py`](metaworld/cosmos-predict2.5/wm4vla/scripts/benchmark_accelerated_metaworld_wm.py).

### 1. Clone the Repository

```bash
git clone --recurse-submodules https://github.com/ky-ji/WM4VLA.git
cd WM4VLA
```

### 2. World Model Acceleration Pipeline (Meta-World MT50)

```bash
# Step 1: Distill LightVAE tokenizer
cd metaworld/LightX2V
bash projects/wan21_lightvae_distill/train_metaworld_delay0_8_8gpu.sh

# Step 2: Train multi-horizon skip-dynamics teacher & export consolidated EMA checkpoint
cd ../cosmos-predict2.5
bash wm4vla/scripts/train_wm_metaworld.sh
python scripts/convert_distcp_to_pt.py /path/to/teacher/iter_000020000/model /path/to/teacher/iter_000020000

# Step 3: Guidance-free DMD2 distillation & export consolidated EMA checkpoint
WM4VLA_METAWORLD_TEACHER_CKPT=/path/to/teacher/iter_000020000/model_ema_bf16.pt \
bash wm4vla/scripts/train_distill_metaworld.sh
python scripts/convert_distcp_to_pt.py /path/to/student/iter_000001000/model /path/to/student/iter_000001000

# Step 4: Benchmark eager vs. accelerated image-to-image latency
python wm4vla/scripts/benchmark_accelerated_metaworld_wm.py \
  --mode compare \
  --checkpoint-path /path/to/student/iter_000001000/model_ema_bf16.pt \
  --lightvae-pth ../checkpoints/lightvae_metaworld.safetensors \
  --data-root ../data/lerobot/metaworld_mt50 \
  --t5-emb-path ../data/lerobot/metaworld_mt50/meta/t5_embeddings.pkl
```

### 3. Delayed Closed-Loop VLA Evaluation (Meta-World MT50)

`WM_DELAY` sets the forecast horizon $h \in \{2, 3, 5, 6\}$ calibrated to VLA delays $d \in \{1, 2, 3, 4\}$ (add `WM_ACCELERATED=true` to enable compiled inference inside the subprocess, or `WM_BACKEND=dreamdojo` for DreamDojo):

```bash
cd metaworld/RLinf
OPENPI_CKPT=/path/to/pi05_checkpoint/full_weights.pt \
WM_CHECKPOINT_PATH=/path/to/student/iter_000001000/model_ema_bf16.pt \
LIGHTVAE_PTH=../checkpoints/lightvae_metaworld.safetensors \
WM_DELAY=2 POLICY_GPU=0 WM_GPU=0 \
bash wm4vla_rlinf/scripts/run_openpi_metaworld_wm4vla_subprocess.sh
```

### 4. Kinetix Dynamic 2D Control

```bash
cd kinetix
uv sync

# Train uniform mixed-delay state world model (h in 1..12)
uv run src/mlp_action_sequence_env_mixed_delay.py --config.run-path ./expert

# Evaluate frozen WM4VLA or adapted WM4VLA+
uv run src/eval_wm4vla_env.py \
  --run-path /path/to/flow_policy_run \
  --wm-checkpoint-path /path/to/wm/checkpoints/best.pkl \
  --config.model.action-chunk-size 16 \
  --output-dir ./outputs/eval/wm4vla
```

---

## Benchmarks

### World Model Acceleration on One NVIDIA RTX 4090

| Cumulative Configuration | Latency (ms) &darr; | Speedup | PSNR (dB) &uarr; | SSIM &uarr; |
| :--- | :---: | :---: | :---: | :---: |
| Base world model | 4178.7 | 1.0&times; | 34.4253 | 0.9589 |
| + No classifier-free guidance | 2259.7 | 1.8&times; | 34.6639 | 0.9598 |
| + DMD2 distillation | 127.4 | 32.8&times; | 35.1295 | 0.9637 |
| + LightVAE | 96.2 | 43.4&times; | 37.3378 | 0.9807 |
| + Full-graph compilation | 42.9 | 97.4&times; | 37.3296 | 0.9807 |
| + Source-only encoding | 34.9 | 119.7&times; | 37.3297 | 0.9807 |
| **+ Selective decoding** | **31.3** | **133.5&times;** | **37.3296** | **0.9807** |

### Meta-World MT50 Success Rate

Difficulty-balanced macro average (%) across all 50 tasks (10 trials per task over Easy, Medium, Hard, and Very Hard groups). Pretrained no-delay $\pi_{0.5}$ reference: **62.67%**.

| Setting | Method | $d=1$ | $d=2$ | $d=3$ | $d=4$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Frozen VLA** | Naive Async | 55.19 | 53.67 | 51.52 | 49.51 |
| | RTC | 56.83 | 53.33 | 51.75 | 48.16 |
| | **WM4VLA (Ours)** | **58.93** | **56.61** | **55.27** | **52.82** |
| **Adapted VLA** | Training-Time RTC | 56.77 | 53.88 | 52.37 | 48.40 |
| | VLASH | 47.99 | 51.95 | 53.36 | 48.38 |
| | REMAC | 59.55 | 58.02 | 54.60 | 50.78 |
| | **WM4VLA+ (Ours)** | **67.06** | **65.65** | **60.99** | **58.95** |

<details>
<summary><strong>&#128202; Kinetix 12-Environment Curves, DreamDojo Transfer, and GR00T-N1.6 Generalization</strong></summary>

<br>

#### Kinetix (12 Dynamic Environments, 2,048 Episodes per Setting)

With a frozen flow policy at $d_{\pi}=8$, **WM4VLA** achieves about **68%** solve rate compared to about **36%** for Naive Async.

<div align="center">
  <img src="assets/kinetix_results.png" alt="Kinetix solve rates across policy delay, world-model delay, and execution horizon" width="95%">
</div>

<br>

#### World-Model Transfer (DreamDojo on Meta-World MT50)

Replacing Cosmos-Predict2.5-2B with DreamDojo raises the frozen `WM4VLA` across-delay macro average on Meta-World MT50 from **55.91%** to **58.43%** (+2.52 points).

#### VLA Backbone Generalization (GR00T-N1.6 on Meta-World MT50, Seeds 0&ndash;2)

Base policy no-delay reference: **52.27%**.

| Method | $d=1$ | $d=2$ | $d=3$ | $d=4$ |
| :--- | :---: | :---: | :---: | :---: |
| RTC | 25.66 | 26.55 | 23.67 | 23.80 |
| VLASH | 31.86 | 35.30 | 35.09 | 35.39 |
| **WM4VLA (Ours)** | 46.22 | 45.28 | 41.20 | 40.43 |
| **WM4VLA+ (Ours)** | **46.80** | **46.90** | **42.79** | **43.91** |

</details>

---

## Repository Structure

```text
WM4VLA/
├── assets/                     # Visual diagrams and benchmark figures
├── metaworld/                  # Visual world model acceleration & Meta-World MT50 VLA stack
│   ├── README.md               # End-to-end setup, distillation, 31.3 ms acceleration, and eval guide
│   ├── LightX2V/               # LightVAE tokenizer distillation
│   ├── cosmos-predict2.5/      # Multi-horizon DiT, DMD2 distillation, RTX 4090 benchmark, DreamDojo
│   └── RLinf/                  # Meta-World MT50 eval (pi0.5, GR00T-N1.6) & WM4VLA+ adaptation
└── kinetix/                    # Low-dimensional dynamic physics benchmark
    ├── README.md               # Kinetix setup, state world model, WM4VLA / WM4VLA+ guide
    ├── src/                    # State world models, flow policies, evaluation, controls, plots
    ├── scripts/                # Multi-GPU offline dataset generation scripts
    ├── tests/                  # Observation control unit tests
    └── third_party/kinetix/    # Kinetix simulator submodule
```

---

## Citation

```bibtex
@inproceedings{ji2027wm4vla,
  title     = {Real-Time VLAs with World Model Foresight},
  author    = {Ji, Kangye and Bai, Lei and Liu, Huanan and Li, Ye and Cui, Hanyun and Song, Liuyang and Wu, Chenglei and Zhang, Hongbo and Meng, Yuan and Wang, Zhi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License and Acknowledgments

This repository is licensed under the [Apache License 2.0](LICENSE) unless noted otherwise in subdirectories. We gratefully build upon [NVIDIA Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5), [LightX2V](https://github.com/ModelTC/LightX2V), [RLinf](https://github.com/RLinf/RLinf), [OpenPI](https://github.com/Physical-Intelligence/openpi), [real-time-chunking-kinetix](https://github.com/Physical-Intelligence/real-time-chunking-kinetix) (MIT, see [kinetix/LICENSE](kinetix/LICENSE)), [Kinetix](https://github.com/FlairOx/Kinetix), [NVIDIA DreamDojo](https://github.com/NVIDIA/DreamDojo), and [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T).

Contact: `jky25@mails.tsinghua.edu.cn` &middot; `wangzhi@sz.tsinghua.edu.cn`
