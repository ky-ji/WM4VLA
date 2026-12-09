"""
提取潜空间特征的推理脚本

基于 examples/inference.py，添加了 latent 特征提取功能。

功能：
- 运行视频生成推理
- 提取 35/36 步去噪过程中的 latent features
- 保存最终 latent 和中间 latents 到 .pkl 文件

使用方法：
    python -m analysis.extract_latents \
        -i assets/base/robot_pouring.json \
        -o analyze_outputs/latents \
        --inference-type video2world

参数说明：
    -i, --input-files: 推理配置文件路径（JSON 格式，包含 prompt, input_path, inference_type 等）
    -o, --output-dir: 输出目录
    --inference-type: 推理类型，如 video2world, text2world, image2world
输出文件：
    - {prefix}_final.pkl: 最终 latent (B, C, T, H, W)，如 [1, 16, 24, 88, 160]
    - {prefix}_intermediate.pkl: 中间步骤 [{"timestep": t, "latent": tensor}, ...]
"""

import torch
from pathlib import Path
from typing import Annotated

import pydantic
import tyro
from cosmos_oss.init import cleanup_environment, init_environment, init_output_dir

from cosmos_predict2.config import (
    InferenceArguments,
    InferenceOverrides,
    SetupArguments,
    handle_tyro_exception,
    is_rank0,
)

from analysis.latents_extractor import LatentExtractorHook


class Args(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    input_files: Annotated[list[Path], tyro.conf.arg(aliases=("-i",))]
    """Path to the inference parameter files."""
    setup: SetupArguments
    """Setup arguments."""
    overrides: InferenceOverrides
    """Inference parameter overrides."""
    latent_prefix: str = "experiment"
    """Prefix for saved latent files."""


def main(args: Args):
    # 加载推理样本配置
    inference_samples = InferenceArguments.from_files(args.input_files, overrides=args.overrides)
    init_output_dir(args.setup.output_dir, profile=args.setup.profile)

    from cosmos_predict2.inference import Inference

    # 初始化推理管道
    print("=" * 60)
    print("初始化推理管道...")
    print("=" * 60)
    inference = Inference(args.setup)

    # 创建 latent 提取器
    extractor = LatentExtractorHook()
    
    # 关键：正确的模型路径
    # Inference 类结构:
    #   inference.pipe -> Video2WorldInference
    #   inference.pipe.model -> 实际的 Video2WorldModelRectifiedFlow (有 decode 和 sample_scheduler)
    model = inference.pipe.model
    
    # 安装 hooks
    print("\n" + "=" * 60)
    print("安装 Latent 提取 Hooks...")
    print("=" * 60)
    extractor.install_hooks(model)
    
    # 运行推理
    print("\n" + "=" * 60)
    print("开始推理并提取 Latents...")
    print("=" * 60)
    output_paths = inference.generate(inference_samples, output_dir=args.setup.output_dir)
    
    # 保存提取的 latents
    print("\n" + "=" * 60)
    print("保存提取的 Latents...")
    print("=" * 60)
    saved_files = extractor.save_latents(args.setup.output_dir, prefix=args.latent_prefix)
    
    # 打印提取信息
    latent_info = extractor.get_latent_info()
    print("\n" + "=" * 60)
    print("Latent 提取信息:")
    print("=" * 60)
    for key, value in latent_info.items():
        print(f"  {key}: {value}")
    
    # 清理：卸载 hooks
    print("\n" + "=" * 60)
    print("清理...")
    print("=" * 60)
    extractor.uninstall_hooks(model)
    
    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)
    print(f"生成的视频: {output_paths}")
    print(f"保存的 Latent 文件: {list(saved_files.values())}")


if __name__ == "__main__":
    init_environment()

    try:
        args = tyro.cli(
            Args, 
            description=__doc__, 
            console_outputs=is_rank0(), 
            config=(tyro.conf.OmitArgPrefixes,)
        )
    except Exception as e:
        handle_tyro_exception(e)
    
    # pyrefly: ignore  # unbound-name
    main(args)

    cleanup_environment()
