# Cosmos Predict 2.5 K6 Tree PSNR/SSIM 评估协议

本文定义 K6 no-PAD Tree checkpoint 的可复现离线评估。目标是让不同机器、GPU
数量和运行时间下的结果可直接比较，并保留足够的元数据用于审计。

## 为什么不能复用普通 K1 evaluator

K6 Tree 一次 forward 联合生成六个 delay：

```text
latent: [O, F1, F2, F3, F4, F5, F6]
```

六个分支共享观测 token，但各自使用独立的 future noise、diffusion timestep、
delay conditioning 和 action-prefix mask。评估必须：

1. 使用 `joint_delay_tree=True` 构造同一观测下的 d=1..6 target；
2. 一次执行 K6 forward；
3. 使用 `decode_tree_branches()` 恢复 `[B,6,C,5,H,W]`；
4. 分别将每个分支的 future frame 与对应 d 的 ground truth 比较。

通用 `decode()` 返回的 30 帧只是六段 clip 的拼接，不是连续视频，不能直接计算
时序指标。把 K6 checkpoint 当作 K1 checkpoint 运行也会改变 no-PAD
action-prefix 语义。

可以从联合输出中只取或汇报某一个 delay，但当前 evaluator 会保存六个分支，
DiT forward 也仍会联合计算六个分支。若要真正减少单个 delay 的推理计算，需要
实现保持 K6 no-PAD mask 语义的 selected-branch forward；不能直接改用普通 K1
路径。

## 固定评估 setup

正式结果使用以下合同：

- dataset：MetaWorld MT50 LeRobot 数据，与训练相同的 RGB resize 和 action packing；
- validation split：episode-level `val_ratio=0.1`，`split_seed=0`；
- window sampling：每个 validation episode 最多 20 个 start frame，
  `sample_seed=42`；
- delay：d=1..6，共享同一个 source frame；
- tokenizer：训练时使用的同一个 LightVAE checkpoint；
- text conditioning：训练时使用的同一个预计算 T5 embedding；
- sampler：UniPC，35 steps，guidance=0，`sampler_seed=42`；
- image domain：decoded RGB 先从 `[-1,1]` clamp 并量化到 uint8；
- PSNR：RGB 三通道、`data_range=255`，单位 dB；
- SSIM：`skimage.metrics.structural_similarity`，
  `channel_axis=-1, data_range=255`；
- aggregation：先对每个 `(window, delay)` 计算指标，再按 delay 报告均值、
  sample standard deviation 和 SEM，同时输出 per-task breakdown。

validation split、窗口抽样和 diffusion seed 都是固定的，因此同一软件栈和硬件上的
输入集合没有随机性。GPU kernel、依赖版本或硬件不同仍可能造成很小的数值差异；
正式对比应记录代码 commit、checkpoint SHA256、CUDA/PyTorch 版本和 GPU 型号。

## 输入身份与 preflight

以下路径必须显式传参，或通过同名环境变量提供；脚本不含集群私有默认路径：

```bash
export METAWORLD_DATA_ROOT=/path/to/lerobot/metaworld_mt50
export METAWORLD_T5_EMB_PATH=/path/to/metaworld_t5_embeddings.pkl
export LIGHTVAE_PTH=/path/to/lightvae.safetensors
export LIGHTX2V_ROOT=/path/to/LightX2V
export K6_CKPT=/path/to/model_ema_bf16.pt
```

正式启动前只计算一次 checkpoint hash，并把同一个值传给全部 shard：

```bash
export K6_CKPT_SHA256="$(sha256sum "$K6_CKPT" | awk '{print $1}')"
```

若系统只有 `shasum`，可使用 `shasum -a 256 "$K6_CKPT"`。如果训练保存的是
distributed checkpoint，先按训练代码提供的转换流程生成单文件 EMA checkpoint；
所有 shard 必须读取同一个不可变文件。

## 单 GPU smoke test

从 `cosmos-predict2.5/` 目录运行：

```bash
CUDA_VISIBLE_DEVICES=0 python wm4vla/scripts/eval_cosmos_k6_tree.py run \
  --ckpt "$K6_CKPT" \
  --checkpoint-sha256 "$K6_CKPT_SHA256" \
  --samples-per-episode 1 \
  --max-windows 1 \
  --output /path/to/eval/smoke.json
```

`--max-windows` 只用于 smoke test。带该选项的输出会被 aggregator 拒绝，避免把
截断结果误报为正式结果。

## 多 GPU 正式评估

每个 GPU 运行一个独立进程。`N` 是总进程数，`RANK` 是全局
`0..N-1`；不同节点也使用同一全局编号：

```bash
CUDA_VISIBLE_DEVICES="$LOCAL_GPU" \
python wm4vla/scripts/eval_cosmos_k6_tree.py run \
  --ckpt "$K6_CKPT" \
  --checkpoint-sha256 "$K6_CKPT_SHA256" \
  --samples-per-episode 20 \
  --num-steps 35 \
  --seed 42 \
  --sampler-seed 42 \
  --num-shards "$N" \
  --shard-index "$RANK" \
  --output "/shared/eval/shard-$(printf '%03d' "$RANK").json"
```

输出采用 atomic replace，并每 5 个 window 写一次 checkpoint。进程中断后用相同
命令增加 `--resume` 即可续跑；脚本会核对 checkpoint、seed、shard 和 sampler
元数据。数据读取使用 strict indexing，坏样本会直接失败，而不会随机替换成另一个
window。

全部 shard 完成后聚合：

```bash
python wm4vla/scripts/eval_cosmos_k6_tree.py aggregate \
  --inputs '/shared/eval/shard-*.json' \
  --output /shared/eval/result.json
```

aggregator 会拒绝以下情况：缺 shard、未完成 shard、合同或关键元数据不一致、
重复 sample、记录数量不等于 `selected_windows × 6`。`result.json` 包含总体
per-delay summary、per-task summary 和逐样本记录。

## 报告要求

论文或实验表至少同时报告：

- 代码 commit；
- checkpoint iteration 和 SHA256；
- dataset 版本或 manifest hash；
- LightVAE 与 T5 embedding 身份；
- validation episode 数、selected window 数和实际覆盖 task 数；
- d=1..6 的样本数、PSNR mean/SEM、SSIM mean/SEM；
- GPU 型号/数量、PyTorch/CUDA 版本、sampler steps、guidance 和 seed。

如需衡量生成随机性，应保持同一批 validation windows，改变
`--sampler-seed` 重复完整评估，并分别报告 seed 内方差与 seed 间方差；不要同时
改变 validation window seed。
