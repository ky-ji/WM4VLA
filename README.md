<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner_light.svg">
    <img src="assets/banner_light.svg" alt="WM4VLA: Real-Time VLAs with World Model Foresight" width="580">
  </picture>
</p>

<p>
  <strong>Real-time asynchronous VLA control by forecasting execution-time observations in 31.3 ms.</strong>
</p>

<p>
  <a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-1C5994?style=flat&labelColor=0F2942" alt="AAAI 2027"></a>
  <a href="https://wm4vla.github.io/"><img src="https://img.shields.io/badge/Project_Page-wm4vla.github.io-0EA5E9?style=flat&logo=googlechrome&logoColor=white&labelColor=0F2942" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.17132"><img src="https://img.shields.io/badge/arXiv-2612.17132-B31B1B?style=flat&logo=arxiv&logoColor=white&labelColor=0F2942" alt="arXiv 2612.17132"></a>
  <a href="https://www.alphaxiv.org/abs/2612.17132"><img src="https://img.shields.io/badge/alphaXiv-Discuss-6366F1?style=flat&labelColor=0F2942" alt="alphaXiv"></a>
  <br>
  <a href="https://huggingface.co/Kerwin0001/WM4VLA"><img src="https://img.shields.io/badge/Checkpoints-Hugging_Face-FFD21E?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=0F2942" alt="Hugging Face Checkpoints"></a>
  <a href="https://huggingface.co/papers/2612.17132"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fpapers%2F2612.17132&query=%24.upvotes&label=Daily%20Papers&suffix=%20upvotes&color=FFD21E&labelColor=0F2942&logo=huggingface&logoColor=FFD21E&style=flat" alt="Hugging Face Daily Papers"></a>
  <a href="https://daily.leanrobo.com/?ref=badge"><img src="https://daily.leanrobo.com/badge.svg" alt="Featured in RoboDaily"></a>
  <a href="https://github.com/ky-ji/WM4VLA"><img src="https://img.shields.io/github/stars/ky-ji/WM4VLA?style=flat&logo=github&logoColor=white&label=Stars&labelColor=0F2942&color=1C5994" alt="GitHub Stars"></a>
</p>

<p>
  <a href="#news">News</a> &nbsp;&bull;&nbsp;
  <a href="#highlights">Highlights</a> &nbsp;&bull;&nbsp;
  <a href="#results">Results</a> &nbsp;&bull;&nbsp;
  <a href="#method">Method</a> &nbsp;&bull;&nbsp;
  <a href="#model-zoo">Model Zoo</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

**WM4VLA** is a real-time asynchronous execution framework for vision-language-action (VLA) models. It consistently outperforms prior real-time methods, including **RTC**, **Training-Time RTC**, **VLASH**, and **REMAC**, across [Meta-World MT50](#meta-world-mt50) with &pi;<sub>0.5</sub> and [GR00T-N1.6](#gr00t-n16-backbone) backbones as well as dynamic physics control on [Kinetix](#kinetix).

The key is **World Model Foresight**. Asynchronous execution keeps the robot moving during inference, but every new action chunk is planned from a frame captured before inference began. By the time the chunk runs, the scene has moved on. WM4VLA forecasts the camera view at the moment the next chunk will start executing, and the VLA plans from that forecast instead of the stale frame.

The forecast sits on the critical path before every VLA call, so it has to be fast. We release a **standalone world-model acceleration pipeline** that cuts forecasting from 4.18 s to **31.3 ms (133.5&times;) on a single RTX 4090**, together with **pretrained checkpoints** for Cosmos-Predict2.5-2B, DreamDojo, LightVAE, and &pi;<sub>0.5</sub> on [Hugging Face](https://huggingface.co/Kerwin0001/WM4VLA).

<div align="center">
  <img src="assets/teaser.png" alt="Synchronous inference stalls, asynchronous inference plans from a misaligned frame, and WM4VLA forecasts the execution-time frame with World Model Foresight" width="92%">
  <p><sub><em>Synchronous inference stalls while the VLA runs. Asynchronous inference keeps moving but plans from an outdated frame.<br>WM4VLA forecasts the execution-time frame first, so each plan matches the scene it acts on.</em></sub></p>
</div>

## News

- &#127881; **WM4VLA is accepted to AAAI 2027!**
- &#127942; **Dec 11, 2026**: featured as the **#6 pick** in [RoboDaily](https://daily.leanrobo.com/2026-12-11/#p6) and in [Hugging Face Daily Papers](https://huggingface.co/papers/2612.17132).
- &#128196; The paper is out on [arXiv](https://arxiv.org/abs/2612.17132) and [alphaXiv](https://www.alphaxiv.org/abs/2612.17132), and the interactive [project page](https://wm4vla.github.io/) is live.
- &#128640; **Code and weights are open**: the full `WM4VLA` / `WM4VLA+` stack, the standalone [31.3 ms world-model acceleration pipeline](#world-model-acceleration), and [pretrained checkpoints](https://huggingface.co/Kerwin0001/WM4VLA) on Hugging Face.

## Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>&#129302; Real-time async execution</h3>
      <ul>
        <li><strong>Plug-and-play <code>WM4VLA</code></strong>: place the world model in front of any frozen VLA. No policy retraining.</li>
        <li><strong>Foresight-aware <code>WM4VLA+</code></strong>: fine-tune the policy on mixed-horizon offline forecasts to close the gap between real and predicted images.</li>
        <li><strong>Execution-aligned scheduling</strong>: one forecast horizon spans world-model and VLA latency, so every chunk is planned for the moment it starts.</li>
        <li><strong>Backbone-agnostic</strong>: ready-to-run stacks for <strong>&pi;<sub>0.5</sub></strong>, <strong>GR00T-N1.6</strong>, and <strong>Kinetix</strong> flow policies, with world model and policy isolated in separate subprocesses.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>&#9889; 31.3 ms world model, open-sourced</h3>
      <ul>
        <li><strong>Standalone acceleration pipeline</strong>: six cumulative optimizations, from 1-step DMD2 distillation to selective decoding, profiled stage by stage (<a href="#world-model-acceleration">breakdown</a>).</li>
        <li><strong>Drop-in runtime</strong>: reuse the accelerated model in any controller via <a href="metaworld/RLinf/wm4vla_rlinf/src/wm4vla_rlinf/adapters/posttrain_acceleration.py"><code>posttrain_acceleration.py</code></a> and profile it with <a href="metaworld/cosmos-predict2.5/wm4vla/scripts/benchmark_accelerated_metaworld_wm.py"><code>benchmark_accelerated_metaworld_wm.py</code></a>.</li>
        <li><strong>Two world-model backends</strong>: <strong>Cosmos-Predict2.5-2B</strong> and <strong>NVIDIA DreamDojo</strong>, sharing one domain-adapted LightVAE tokenizer.</li>
        <li><strong>Pretrained checkpoints</strong>: world models, LightVAE, and &pi;<sub>0.5</sub> policies, all SHA-256 verified (<a href="#model-zoo">Model Zoo</a>).</li>
      </ul>
    </td>
  </tr>
</table>

## Results

### Meta-World MT50

With a frozen &pi;<sub>0.5</sub>, **WM4VLA** beats every frozen baseline at every delay, and its average is higher than that of every baseline that fine-tunes the policy. With adaptation, **WM4VLA+** leads at every delay and averages 63.17%, above the 62.67% that &pi;<sub>0.5</sub> reaches with no delay at all.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Policy</th>
      <th rowspan="2" align="left">Method</th>
      <th colspan="4" align="center">VLA delay <i>d</i> (steps)</th>
      <th rowspan="2" align="center">Avg. &uarr;</th>
    </tr>
    <tr>
      <th align="center">1</th>
      <th align="center">2</th>
      <th align="center">3</th>
      <th align="center">4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4">Frozen &pi;<sub>0.5</sub></td>
      <td>Naive Async</td>
      <td align="center">55.19</td><td align="center">53.67</td><td align="center">51.52</td><td align="center">49.51</td><td align="center">52.47</td>
    </tr>
    <tr>
      <td>RTC</td>
      <td align="center">56.83</td><td align="center">53.33</td><td align="center">51.75</td><td align="center">48.16</td><td align="center">52.52</td>
    </tr>
    <tr>
      <td><b>WM4VLA</b> &middot; Cosmos</td>
      <td align="center">58.93</td><td align="center"><b>56.61</b></td><td align="center">55.27</td><td align="center">52.82</td><td align="center">55.91</td>
    </tr>
    <tr>
      <td><b>WM4VLA</b> &middot; DreamDojo</td>
      <td align="center"><b>62.27</b></td><td align="center">56.13</td><td align="center"><b>57.45</b></td><td align="center"><b>57.86</b></td><td align="center"><b>58.43</b></td>
    </tr>
    <tr>
      <td rowspan="4">Adapted &pi;<sub>0.5</sub></td>
      <td>Training-Time RTC</td>
      <td align="center">56.77</td><td align="center">53.88</td><td align="center">52.37</td><td align="center">48.40</td><td align="center">52.86</td>
    </tr>
    <tr>
      <td>VLASH</td>
      <td align="center">47.99</td><td align="center">51.95</td><td align="center">53.36</td><td align="center">48.38</td><td align="center">50.42</td>
    </tr>
    <tr>
      <td>REMAC</td>
      <td align="center">59.55</td><td align="center">58.02</td><td align="center">54.60</td><td align="center">50.78</td><td align="center">55.74</td>
    </tr>
    <tr>
      <td><b>WM4VLA+</b> &middot; Cosmos</td>
      <td align="center"><b>67.06</b></td><td align="center"><b>65.65</b></td><td align="center"><b>60.99</b></td><td align="center"><b>58.95</b></td><td align="center"><b>63.17</b></td>
    </tr>
  </tbody>
</table>

<sub>Difficulty-balanced macro success rate (%) over 50 tasks, 3 seeds &times; 10 trials per task. Bold marks the best result in each group. Avg. is the macro mean over unrounded per-delay results, as reported in the paper. With DreamDojo, WM4VLA+ averages 62.78%. Other visual-foresight methods averaged over the same delays: Jetson-PI 31.06%, AHEAD 34.39%, F2F-AP 58.92%.</sub>

### GR00T-N1.6 Backbone

Replacing &pi;<sub>0.5</sub> with GR00T-N1.6 on Meta-World MT50 preserves the ranking. Both WM4VLA variants beat RTC and VLASH at every delay (seeds 0&ndash;2, no-delay reference 52.27%).

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="4" align="center">VLA delay <i>d</i> (steps)</th>
      <th rowspan="2" align="center">Avg. &uarr;</th>
    </tr>
    <tr>
      <th align="center">1</th>
      <th align="center">2</th>
      <th align="center">3</th>
      <th align="center">4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>RTC</td>
      <td align="center">25.66</td><td align="center">26.55</td><td align="center">23.67</td><td align="center">23.80</td><td align="center">24.92</td>
    </tr>
    <tr>
      <td>VLASH</td>
      <td align="center">31.86</td><td align="center">35.30</td><td align="center">35.09</td><td align="center">35.39</td><td align="center">34.41</td>
    </tr>
    <tr>
      <td><b>WM4VLA</b></td>
      <td align="center">46.22</td><td align="center">45.28</td><td align="center">41.20</td><td align="center">40.43</td><td align="center">43.28</td>
    </tr>
    <tr>
      <td><b>WM4VLA+</b></td>
      <td align="center"><b>46.80</b></td><td align="center"><b>46.90</b></td><td align="center"><b>42.79</b></td><td align="center"><b>43.91</b></td><td align="center"><b>45.10</b></td>
    </tr>
  </tbody>
</table>

### Kinetix

Across 12 dynamic environments with 2,048 episodes per setting, a frozen flow policy at policy delay <i>d</i><sub>&pi;</sub> = 8 solves about **68%** of episodes with WM4VLA, against about **36%** with Naive Async. A controlled test changes only the observation: with policy and schedule fixed (<i>d</i><sub>&pi;</sub> = 8, <i>d</i><sub>WM</sub> = 1&ndash;4), replacing the stale observation with the WM4VLA forecast lifts the solve rate from **12.05%** to **66.80%**, against **87.59%** with the true future observation.

<details>
<summary><strong>Kinetix solve-rate curves across policy delay, world-model delay, and execution horizon</strong></summary>

<br>

<div align="center">
  <img src="assets/kinetix_results.png" alt="Kinetix solve rates across policy delay, world-model delay, and execution horizon" width="95%">
</div>

</details>

## Method

Asynchronous action chunking hides VLA latency by planning the next chunk while the robot executes the current one, so each plan is computed from an observation taken $h$ steps before its chunk starts. WM4VLA inserts a world model ahead of the VLA. From the latest observation $o_{t-h}$ and the committed action prefix $M_{t,h}$, it forecasts the execution-time view $\hat{o}_t$, and the VLA plans chunk $U_t$ from that forecast. The horizon $h = d_{\text{WM}} + d$ covers world-model and VLA latency together.

<div align="center">
  <img src="assets/pipeline.png" alt="Execution-aligned WM4VLA scheduling: world-model forecasting and VLA inference run in sequence while the robot executes the current chunk" width="92%">
  <p><sub><em>Execution-aligned scheduling. While the robot executes one chunk, the world model forecasts the frame at the next chunk boundary<br>and the VLA plans from that forecast, so the new chunk is ready exactly when the current one ends.</em></sub></p>
</div>

<table>
  <tr>
    <td width="40%" align="center" valign="middle">
      <img src="assets/arch.png" alt="DiT block with horizon conditioning through scale and shift, and masked committed actions through cross-attention" width="92%">
    </td>
    <td width="60%" valign="middle">
      <h4>One DiT for every horizon</h4>
      <ul>
        <li><strong>Horizon conditioning</strong>: the normalized forecast horizon <i>h</i> drives the scale-and-shift (AdaLN) modulation before self-attention, cross-attention, and the FFN.</li>
        <li><strong>Action conditioning</strong>: the committed actions <i>a</i><sub>1</sub>&hellip;<i>a</i><sub><i>h</i></sub>, padded and masked to a fixed length, enter through cross-attention.</li>
        <li><strong>Skip dynamics</strong>: the model predicts the target frame in one jump at any scheduled horizon, so no error accumulates over an intermediate rollout.</li>
      </ul>
    </td>
  </tr>
</table>

### World-Model Acceleration

Each row adds one optimization to the row above. Latency is a single image-to-image forecast on one NVIDIA RTX 4090. The first three steps shrink the model: no classifier-free guidance, 1-step DMD2 distillation, and a domain-adapted LightVAE in place of the Wan2.1 VAE. The last three remove runtime overhead: static-shape full-graph compilation, encoding only the source frame, and decoding only the target frame.

| Cumulative configuration | Latency (ms) &darr; | Speedup | PSNR (dB) &uarr; | SSIM &uarr; |
| :--- | :---: | :---: | :---: | :---: |
| Base world model | 4178.7 | 1.0&times; | 34.4253 | 0.9589 |
| + No classifier-free guidance | 2259.7 | 1.8&times; | 34.6639 | 0.9598 |
| + DMD2 distillation | 127.4 | 32.8&times; | 35.1295 | 0.9637 |
| + LightVAE | 96.2 | 43.4&times; | 37.3378 | 0.9807 |
| + Full-graph compilation | 42.9 | 97.4&times; | 37.3296 | 0.9807 |
| + Source-only encoding | 34.9 | 119.7&times; | 37.3297 | 0.9807 |
| **+ Selective decoding** | **31.3** | **133.5&times;** | **37.3296** | **0.9807** |

<sub>In closed loop on Meta-World MT50, WM4VLA+ with the 31.3 ms model lands within 0.23 pp of WM4VLA+ with the 4.18 s teacher (63.40%).</sub>

## Model Zoo

All SHA-256 verified Meta-World MT50 checkpoints are hosted on Hugging Face at [**`Kerwin0001/WM4VLA`**](https://huggingface.co/Kerwin0001/WM4VLA), with `norm_stats.json` bundled in every policy folder.

| Model | Contents | Size | Download |
| :--- | :--- | :---: | :---: |
| **LightVAE** | Meta-World tokenizer distilled for 10k steps, shared by Cosmos and DreamDojo | 16 MB | [&#129303; HF](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld/lightvae) |
| **Cosmos 1-step WM** | DMD2-distilled Cosmos-Predict2.5-2B student (the 31.3 ms model) + T5 embeddings | 3.9 GB | [&#129303; HF](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld/cosmos_predict2_5_2b_dmd2_1step) |
| **&pi;<sub>0.5</sub> base** | Frozen base SFT policy (`30k`) for `WM4VLA` | 8.0 GB | [&#129303; HF](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld/pi05_base_sft_30k) |
| **&pi;<sub>0.5</sub> WM4VLA+** | Policy adapted on Cosmos forecasts (`30k`) for `WM4VLA+` | 8.0 GB | [&#129303; HF](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld/pi05_wm4vla_plus_cosmos_30k) |
| **DreamDojo suite** | 20k teacher, 1-step student + CR1 embeddings, adapted &pi;<sub>0.5</sub> `WM4VLA+` (`15k`) | 16.1 GB | [&#129303; HF](https://huggingface.co/Kerwin0001/WM4VLA/tree/main/metaworld) |

```bash
huggingface-cli download Kerwin0001/WM4VLA --local-dir ./metaworld/checkpoints/wm4vla_hf
```

## Quick Start

> [!TIP]
> **Only need the 31.3 ms world model?** Jump to [step 3](#3-benchmark-the-313-ms-world-model), or start directly from [`posttrain_acceleration.py`](metaworld/RLinf/wm4vla_rlinf/src/wm4vla_rlinf/adapters/posttrain_acceleration.py) and [`benchmark_accelerated_metaworld_wm.py`](metaworld/cosmos-predict2.5/wm4vla/scripts/benchmark_accelerated_metaworld_wm.py).

### 1. Clone and Download Checkpoints

```bash
git clone --recurse-submodules https://github.com/ky-ji/WM4VLA.git
cd WM4VLA
huggingface-cli download Kerwin0001/WM4VLA --local-dir ./metaworld/checkpoints/wm4vla_hf
```

### 2. Evaluate `WM4VLA` / `WM4VLA+` on Meta-World MT50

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

### 3. Benchmark the 31.3 ms World Model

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

## Citation

If WM4VLA or the 31.3 ms world-model pipeline helps your work, please consider starring &#11088; the repository and citing our paper:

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
