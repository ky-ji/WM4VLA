"""Profile base model inference time script.(单卡)"""
"""
python analysis/profile_time.py -i assets/base/robot_pouring.json -o outputs/base_video2world --inference-type=video2world
python analysis/profile_time.py -i assets/base/robot_pouring.json -o outputs/base_text2world --inference-type=text2world
python analysis/profile_time.py -i assets/base/robot_pouring.json -o outputs/base_image2world --inference-type=image2world
"""

#导入 torch profiler
import torch
from torch.profiler import ProfilerActivity, profile, record_function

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


class Args(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    input_files: Annotated[list[Path], tyro.conf.arg(aliases=("-i",))]
    """Path to the inference parameter files."""
    setup: SetupArguments
    """Setup arguments."""
    overrides: InferenceOverrides
    """Inference parameter overrides."""


def main(
    args: Args,
):
    inference_samples = InferenceArguments.from_files(args.input_files, overrides=args.overrides)
    init_output_dir(args.setup.output_dir, profile=args.setup.profile)

    from cosmos_predict2.inference import Inference

    inference = Inference(args.setup)

    # 创建 profiler trace 输出目录
    trace_dir = args.setup.output_dir / "torch_profiler"
    trace_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[Profiler] 开始性能分析...")
    print(f"[Profiler] Trace 保存路径: {trace_dir}")

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,  # 记录内存分配（分析显存占用）
        with_stack=False,  # 单卡可关闭，减少开销
        with_modules=True,  # 记录模块名称（方便定位瓶颈）
    ) as prof:
        with record_function("inference_pipeline"):
            inference.generate(inference_samples, output_dir=args.setup.output_dir)

    # 打印性能统计表
    print("\n" + "=" * 80)
    print("[Profiler] Top 30 操作（按 CUDA 时间排序）:")
    print("=" * 80)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))

    print("\n" + "=" * 80)
    print("[Profiler] Top 20 操作（按 CPU 时间排序）:")
    print("=" * 80)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))

    # 按内存排序（找显存占用大户）
    print("\n" + "=" * 80)
    print("[Profiler] Top 15 操作（按 CUDA 内存排序）:")
    print("=" * 80)
    print(prof.key_averages().table(sort_by="cuda_memory_usage", row_limit=15))

    # 导出 Chrome trace（可视化时间线）
    trace_file = trace_dir / "trace.json"
    prof.export_chrome_trace(str(trace_file))
    print(f"\n[Profiler] Chrome trace 已保存: {trace_file}")
    print(f"[提示] 在浏览器打开 chrome://tracing 并加载该文件可视化")
    
    # 导出为表格格式（便于后续分析）
    import json
    stats_file = trace_dir / "profiler_stats.json"
    with open(stats_file, "w") as f:
        json.dump(
            [
                {
                    "name": event.key,
                    "cuda_time_total_us": event.cuda_time_total,
                    "cpu_time_total_us": event.cpu_time_total,
                    "cuda_memory_usage_bytes": event.cuda_memory_usage,
                    "count": event.count,
                }
                for event in prof.key_averages()
            ],
            f,
            indent=2,
        )
    print(f"[Profiler] 统计数据已保存: {stats_file}")
    print("=" * 80)
    


if __name__ == "__main__":
    init_environment()

    try:
        args = tyro.cli(Args, description=__doc__, console_outputs=is_rank0(), config=(tyro.conf.OmitArgPrefixes,))
    except Exception as e:
        handle_tyro_exception(e)
    # pyrefly: ignore  # unbound-name
    main(args)

    cleanup_environment()
