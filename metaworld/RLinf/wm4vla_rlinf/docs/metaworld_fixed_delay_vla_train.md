# MetaWorld Pi0.5 固定延迟 VLA 训练

使用 `wm4vla_rlinf/scripts/train_metaworld_pi05_fixed_delay_vla.sh` 在官方
MetaWorld MT50 LeRobot 数据集上微调 OpenPI Pi0.5。默认路径为：

- 数据集：`./data/metaworld_mt50`
- 基础权重：`./checkpoints/pi05_base_pytorch`
- 固定延迟：`FIXED_DELAY_STEPS=1`

固定延迟数据对齐方式为：图像使用时刻 `t` 的真实观测，监督 action chunk 从
`t + FIXED_DELAY_STEPS` 开始。MetaWorld state 按现有 VLASH 规则使用目标时刻前一条
action 作为代理。OpenPI Pi0.5 模型结构和 SFT loss 不变，仅训练数据的时间对齐发生
变化。

## 启动训练

先在当前 OpenPI 训练环境中启动 Ray：

```bash
cd ./RLinf
ray start --head --num-gpus=4
bash wm4vla_rlinf/scripts/train_metaworld_pi05_fixed_delay_vla.sh
```

只检查路径和最终命令，不启动训练：

```bash
DRY_RUN=1 bash wm4vla_rlinf/scripts/train_metaworld_pi05_fixed_delay_vla.sh
```

覆盖常用参数：

```bash
FIXED_DELAY_STEPS=1 \
GPU_RANKS=0-3 \
SAVE_ROOT=/path/to/output \
bash wm4vla_rlinf/scripts/train_metaworld_pi05_fixed_delay_vla.sh \
  runner.max_steps=30000
```

续训时，`RESUME_DIR` 指向 `global_step_<N>` 目录：

```bash
RESUME_DIR=/path/to/checkpoints/global_step_2000 \
bash wm4vla_rlinf/scripts/train_metaworld_pi05_fixed_delay_vla.sh
```

该训练与 WM4VLA 离线预测图训练不同，不需要 `WM_IMAGE_ROOT` 或 manifest。不要用
`max_delay_steps=1` 代替 `fixed_delay_steps=1`，前者会在 delay 0 和 1 之间随机采样。
