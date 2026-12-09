# Cosmos Predict 2.5：K6 no-PAD Tree + main delay injection ablation

这个实验把 K6 no-PAD joint Tree attention 迁移到 Cosmos Predict 2.5 `main` 的 action-conditioned world model。数据、T5、action encoder、delay MLP/AdaLN、rectified-flow 和 LiteVAE 均沿用 `main`；DreamDojo/O-CR1 训练栈不迁移。`main` 的 learned PAD 参数为了 checkpoint 兼容仍然存在，但在六个 action 全有效时不会形成 PAD K/V，对输出和梯度的贡献均为零。

## 精确定义

六个普通 K1 样本共享同一个观测帧，经过一次 batched LiteVAE encode 后组成：

```text
latent: [O, F1, F2, F3, F4, F5, F6]
```

Self-attention 的可见性为：

```text
O  -> O
Fd -> O, Fd
```

Cross-attention context 为：

```text
[T5, A1, A2, A3, A4, A5, A6]
```

六个 action 只编码一次，不创建 PAD key，也不复制 branch-specific context。可见性为：

```text
O  -> T5
Fd -> T5 + A1..Ad
```

对应的论文矢量图见 [SVG](k6_attention_mask.svg) / [PDF](k6_attention_mask.pdf)，绘图脚本见
[plot_k6_attention_mask.py](../scripts/plot_k6_attention_mask.py)。图中每个方格是
一个 frame/context group；self-attention 方格展开为 `(Hp*Wp)²` 个 token pair，
cross-attention 的 T5 列代表全部 base text token，action 列各代表一个 action token。

这与原始 K6 delay-prefix Tree 的 cross-attention truth table 一致。`main` 的 delay scalar 仍按 `[d1,...,d6]` 经过原有两个 MLP，并分别注入每个 `Fd` 的 timestep/AdaLN 路径。六个 future 使用彼此独立的 noise 和 diffusion timestep；所有 `Fd` 复用普通 K1 future 的 temporal RoPE 位置。

共享的 `O` 无法同时携带六套互相冲突的 delay/action 条件，所以它使用 T5-only cross-attention，并在 delay MLP 之后显式置零。这是 shared-source Tree 的必要边界。

普通 `main` delay=`d` 的 action-side context 是 `[A1..Ad, PAD×(6-d)]`；本 Tree context 是变长可见前缀 `[A1..Ad]`。删除 PAD 会改变 softmax 归一化，因此论文必须把它描述成 **no-PAD action-prefix Tree conditioning ablation**，不能宣称它只改变了 self-attention mask，也不能宣称它与六次独立 `main` forward 数学等价。

## Loss 与样本预算

loss 使用六个 future 各自的 T=2 normalization 后取均值：

```text
L = 0.5 * mean_d(w_d * MSE(Fd))
```

系数 `0.5` 来自普通 T=2 objective 对 `[conditional source, future]` 两帧取均值，而 source residual 被 frame replacement 精确置零。

一个 K6 anchor 包含 6 个 future supervision targets。比较 control 与 ablation 时应同时报告：

- anchor batch；
- effective future batch = `6 * anchor batch`；
- 每个 optimizer step 的 effective future samples；
- GPU 数、gradient accumulation、训练 iteration 和 wall-clock。

若要保持每步 future 样本预算近似不变，可从 `K6 anchor batch ≈ main pair batch / 6` 开始，再用 gradient accumulation 处理不能整除的情况。启动脚本默认 `BATCH_SIZE=1` 只是安全 canary，不是论文训练预算。

## Checkpoint 兼容性

Tree self/cross attention operator 均无参数；网络仍保留 `main` 的全部 projection、action、PAD 和 delay 参数，因而 state-dict keys 与 `main` 相同。PAD 参数只为 strict checkpoint 兼容而保留，在 Tree forward 中应无梯度。应从与 control 完全相同的 Cosmos Predict 2.5 foundation/main checkpoint 初始化，并用 strict load 验证 `0 missing / 0 unexpected`。

旧 DreamDojo K6-10k checkpoint 来自不同的 O-CR1/conditioning objective，不能作为这个 ablation 的论文结果，也不应直接拿来续训。

## LiteVAE encode/decode

每个分支先构造成与 `main` 相同的五帧 pixel clip `[O,Fd,Fd,Fd,Fd]`，再把六个 clips 折到 VAE batch 维一次 encode。这样不会把不同 delay 分支误当作连续视频。

解码时执行逆操作：把 `[O,F1..F6]` 还原成六个 `[O,Fd]` latent clips，再批量 decode。论文评估必须使用 `decode_tree_branches()` 返回的 `[B,6,C,5,H,W]`，逐 delay 计算指标。通用 `decode()` 只是为了兼容训练 callback 而把六个 clips 拼成 30 帧的 5D tensor；它不是物理时间序列，也不能直接用于时序指标。禁止把 T=7 Tree latent 当成一段连续视频解码。

完整的确定性 PSNR/SSIM setup、分片运行和聚合合同见
[`eval_cosmos_k6_tree.md`](eval_cosmos_k6_tree.md)。

## 启动

```bash
cd cosmos-predict2.5
BATCH_SIZE=1 \
MAX_ITER=10 \
CHECKPOINT_SAVE_ITER=10 \
bash wm4vla/scripts/train_wm_k6_tree_metaworld.sh
```

生产训练需要显式设置与 control 对齐的 batch/accumulation、输出目录、LiteVAE 路径和集群参数。该 launcher 强制完整 delay `[1,6]`、禁止 fixed delay，并强制 context parallel size 为 1。
