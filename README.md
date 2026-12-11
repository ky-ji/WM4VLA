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
  <a href="https://wm4vla.github.io/"><img src="https://img.shields.io/badge/Project_Page-wm4vla.github.io-0EA5E9?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/pdf/2612.17132"><img src="https://img.shields.io/badge/arXiv-2612.17132-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Paper"></a>
  <a href="https://huggingface.co/Kerwin0001/WM4VLA"><img src="https://img.shields.io/badge/Checkpoints-Hugging_Face-F59E0B?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Checkpoints"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-4338CA?style=for-the-badge" alt="AAAI 2027"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-334155?style=for-the-badge" alt="Apache 2.0 License"></a>
</p>

<p>
  <a href="#highlights">Highlights</a> &nbsp;&bull;&nbsp;
  <a href="#method">Method</a> &nbsp;&bull;&nbsp;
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
  <em>WM4VLA eliminates observation&ndash;execution misalignment in asynchronous VLA control by forecasting the execution-time observation in 31.3 ms before policy inference.</em>
</p>

</div>

---

## Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>&#9889; Visual World Model Acceleration</h3>
      <ul>
        <li><strong>Skip-dynamics multi-horizon DiT</strong> predicts the target execution-time frame directly without intermediate rollout.</li>
        <li><strong>6-stage acceleration stack</strong>: CFG removal, 1-step DMD2 distillation, LightVAE distillation, full-graph <code>torch.compile</code>, source-only encoding, and selective decoding (<code>4178.7 ms &rarr; 31.3 ms</code>).</li>
        <li><strong>Reusable runtime</strong>: drop-in wrapper (<a href="metaworld/RLinf/wm4vla_rlinf/src/wm4vla_rlinf/adapters/posttrain_acceleration.py"><code>posttrain_acceleration.py</code></a>) and latency profiler (<a href="metaworld/cosmos-predict2.5/wm4vla/scripts/benchmark_accelerated_metaworld_wm.py"><code>benchmark_accelerated_metaworld_wm.py</code></a>).</li>
        <li>Supports both <strong>Cosmos-Predict2.5-2B</strong> and <strong>DreamDojo</strong>.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>&#129302; Real-Time Asynchronous VLA Execution</h3>
      <ul>
        <li><strong>Plug-and-play foresight (<code>WM4VLA</code>)</strong>: place a fast world model ahead of any frozen VLA policy with zero policy retraining.</li>
        <li><strong>Foresight-aware adaptation (<code>WM4VLA+</code>)</strong>: fine-tune policies on mixed-horizon offline forecasts to close the real-to-predicted image gap.</li>
        <li><strong>Subprocess isolation</strong>: cleanly decouples world-model and policy Python environments for deployment.</li>
        <li>Ready-to-run stacks for <strong>&pi;<sub>0.5</sub></strong>, <strong>GR00T-N1.6</strong>, and <strong>Kinetix</strong>.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Method

Asynchronous action chunking overlaps VLA inference with robot execution, yet every new chunk is planned from a stale observation. **WM4VLA** places a 31.3 ms world model directly ahead of VLA inference: given observation $o_{t-h}$ and committed action prefix $M_{t,h}$, it predicts the execution-time view $\hat{o}_t$ so the VLA plans chunk $U_t$ aligned to execution start $t$.

<div align="center">
  <img src="assets/pipeline.png" alt="Execution-aligned WM4VLA scheduling pipeline" width="92%">
  <p><sub><em>Execution-aligned scheduling coordinates ongoing execution with sequential world-model forecasting and VLA inference at horizon h = d<sub>WM</sub> + d.</em></sub></p>
</div>

<br>

<table>
  <tr>
    <td width="44%" align="center" valign="middle">
      <img src="assets/arch.png" alt="Horizon and action conditioning in the DiT block" width="94%">
    </td>
    <td width="56%" valign="middle">
      <h4>Horizon-Conditioned DiT &amp; Acceleration</h4>
      <ul>
        <li><strong>Horizon &amp; action conditioning</strong>: normalized forecast horizon <i>h</i> modulates AdaLN pathways while masked committed actions enter cross-attention.</li>
        <li><strong>Model-level compression</strong>: removing CFG, applying 1-step DMD2 distillation, and replacing Wan2.1 VAE with a domain-adapted LightVAE cut latency from <code>4178.7 ms</code> to <code>96.2 ms</code> while improving PSNR to <code>37.34 dB</code>.</li>
        <li><strong>Inference-time optimization</strong>: static-shape CUDA-graph compilation, source-only frame encoding, and selective target-frame decoding bring steady-state latency down to <strong><code>31.3 ms</code></strong> with virtually zero quality loss.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Model Zoo

All SHA-256 verified Meta-World MT50 checkpoints are hosted on Hugging Face at [**`Kerwin0001/WM4VLA`**](https://huggingface.co/Kerwin0001/WM4VLA) (with `norm_stats.json` bundled in every policy folder):

| Model | Description | Size | Link |
| :--- | :--- | :---: | :---: |
| **LightVAE** | Meta-World 10k distilled tokenizer (shared across Cosmos &amp; DreamDojo) | 16 MB | [HF](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld/lightvae) |
| **Cosmos 1-Step WM** | Distilled Cosmos-Predict2.5-2B student (`31.3 ms`) + T5 embeddings | 3.9 GB | [HF](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld/cosmos_predict2_5_2b_dmd2_1step) |
| **&pi;<sub>0.5</sub> Policies (Cosmos)** | Frozen base SFT (`30k`) &amp; adapted `WM4VLA+` (`30k`) | 8.0 GB each | [Base](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld/pi05_base_sft_30k) &middot; [WM4VLA+](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld/pi05_wm4vla_plus_cosmos_30k) |
| **DreamDojo Suite** | 20k teacher, 1-step student + CR1 emb, adapted &pi;<sub>0.5</sub> `WM4VLA+` (`15k`) | 16.1 GB | [HF](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld) |

```bash
huggingface-cli download Kerwin0001/WM4VLA --local-dir ./metaworld/checkpoints/wm4vla_hf
```

---

## Quick Start

> [!TIP]
> **Only need the 31.3 ms acceleration code?** Start directly from [`posttrain_acceleration.py`](metaworld/RLinf/wm4vla_rlinf/src/wm4vla_rlinf/adapters/posttrain_acceleration.py) and [`benchmark_accelerated_metaworld_wm.py`](metaworld/cosmos-predict2.5/wm4vla/scripts/benchmark_accelerated_metaworld_wm.py).

### 1. Clone and Download Checkpoints

```bash
git clone --recurse-submodules https://github.com/ky-ji/WM4VLA.git
cd WM4VLA
huggingface-cli download Kerwin0001/WM4VLA --local-dir ./metaworld/checkpoints/wm4vla_hf
```

### 2. Benchmark the 31.3 ms World Model (Meta-World MT50)

```bash
cd metaworld/cosmos-predict2.5
CKPT_ROOT=../checkpoints/wm4vla_hf/metaworld

CUDA_VISIBLE_DEVICES=0 python wm4vla/scripts/benchmark_accelerated_metaworld_wm.py \
  --mode compare \
  --checkpoint-path "${CKPT_ROOT}/cosmos_predict2_5_2b_dmd2_1step/model_ema_bf16.pt" \
  --lightvae-pth "${CKPT_ROOT}/lightvae/lightvae_step_0010000.safetensors" \
  --lightx2v-root ../LightX2V \
  --data-root ../data/lerobot/metaworld_mt50 \
  --t5-emb-path "${CKPT_ROOT}/cosmos_predict2_5_2b_dmd2_1step/t5_embeddings.pkl"
```

### 3. Evaluate `WM4VLA` / `WM4VLA+` on Meta-World MT50

Set `WM_DELAY` to `2, 3, 5, 6` for VLA delays `d = 1, 2, 3, 4` (use `pi05_base_sft_30k` for frozen `WM4VLA`, or `pi05_wm4vla_plus_cosmos_30k` for adapted `WM4VLA+`; add `WM_ACCELERATED=true` for compiled inference or `WM_BACKEND=dreamdojo` for DreamDojo):

```bash
cd metaworld/RLinf
CKPT_ROOT=../checkpoints/wm4vla_hf/metaworld
POLICY_DIR="${CKPT_ROOT}/pi05_wm4vla_plus_cosmos_30k"

OPENPI_CKPT="${POLICY_DIR}/full_weights.pt" \
NORM_STATS_DIR="${POLICY_DIR}" \
WM_CHECKPOINT_PATH="${CKPT_ROOT}/cosmos_predict2_5_2b_dmd2_1step/model_ema_bf16.pt" \
LIGHTVAE_PTH="${CKPT_ROOT}/lightvae/lightvae_step_0010000.safetensors" \
METAWORLD_T5_EMB_PATH="${CKPT_ROOT}/cosmos_predict2_5_2b_dmd2_1step/t5_embeddings.pkl" \
WM_DELAY=2 EVAL_SEED=0 POLICY_GPU=0 WM_GPU=0 \
bash wm4vla_rlinf/scripts/run_openpi_metaworld_wm4vla_subprocess.sh
```

For full training from scratch (LightVAE distillation, teacher training, DMD2 distillation, offline forecast generation, `WM4VLA+` fine-tuning, DreamDojo, and GR00T-N1.6), see [**`metaworld/README.md`**](metaworld/README.md).

### 4. Kinetix Dynamic 2D Control

```bash
cd kinetix && uv sync
uv run src/mlp_action_sequence_env_mixed_delay.py --config.run-path ./expert
uv run src/eval_wm4vla_env.py \
  --run-path /path/to/flow_policy_run \
  --wm-checkpoint-path /path/to/wm/checkpoints/best.pkl \
  --config.model.action-chunk-size 16 \
  --output-dir ./outputs/eval/wm4vla
```

See [**`kinetix/README.md`**](kinetix/README.md) for data generation, `WM4VLA+` adaptation, and observation controls.

---

## Benchmarks

### World Model Acceleration (Single NVIDIA RTX 4090)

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

Difficulty-balanced macro average (%) across all 50 tasks (3 seeds, 10 trials/task). No-delay $\pi_{0.5}$ reference: **62.67%**.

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
<summary><strong>&#128202; Kinetix Curves, DreamDojo Transfer, and GR00T-N1.6 Generalization</strong></summary>

<br>

#### Kinetix (12 Environments, 2,048 Episodes per Setting)

With a frozen flow policy at $d_{\pi}=8$, **WM4VLA** achieves about **68%** solve rate compared to about **36%** for Naive Async.

<div align="center">
  <img src="assets/kinetix_results.png" alt="Kinetix solve rates across policy delay, world-model delay, and execution horizon" width="95%">
</div>

<br>

#### World-Model Transfer (DreamDojo on Meta-World MT50)

Replacing Cosmos-Predict2.5-2B with DreamDojo raises the frozen `WM4VLA` across-delay macro average from **55.91%** to **58.43%** (+2.52 pp), and adapted `WM4VLA+` reaches **62.78%** across delays.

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
│   ├── README.md               # Full training, distillation, 31.3 ms acceleration, and eval guide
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
