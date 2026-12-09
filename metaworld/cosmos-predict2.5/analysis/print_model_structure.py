"""打印 Cosmos-Predict2.5 模型结构的脚本。
（与 examples/inference.py 一致 SetupArguments/model 路径）:

    python analysis/print_model_structure.py \
        -o outputs/inspect_model \
        --model 2B/post-trained
"""
from typing import Annotated

import pydantic
import torch
import tyro
from cosmos_oss.init import cleanup_environment, init_environment

from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference
from cosmos_predict2.config import SetupArguments, handle_tyro_exception, is_rank0

try:
    from torchinfo import summary
except ImportError:
    summary = None


# 参数参考：cosmos_predict2/_src/predict2/inference/video2world.py
class PrintModelArgs(pydantic.BaseModel):
    """打印模型结构的参数配置"""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    # 与 examples/inference.py 相同的模型设置（会自动填充 model/experiment/checkpoint 等）
    setup: SetupArguments

    print_net_only: bool = False
    """仅打印 WanModel 主干"""

    use_torchinfo: bool = True
    """使用 torchinfo 生成详细的模型统计信息"""

# 确定加载模型
def main(args: PrintModelArgs):
    """加载模型并打印结构"""
    setup = args.setup

    if is_rank0(): #ddp中仅rank0打印
        print(f"[Info] 加载模型配置:")
        print(f"  - Model: {setup.model}")
        print(f"  - Experiment: {setup.experiment}")
        print(f"  - Checkpoint: {setup.checkpoint_path}")
        print(f"  - Config: {setup.config_file}")
        print(f"  - Context Parallel: {setup.context_parallel_size}")
        print("=" * 80)

    torch.set_grad_enabled(False)

    # 参考：cosmos_predict2\inference.py
    # 通过 Video2WorldInference 按官方推理路径加载模型（内部会处理 ~data_train、上下文并行等），不需要inference ,只需要加载推理模型
    pipe = Video2WorldInference(
        experiment_name=setup.experiment,
        ckpt_path=setup.checkpoint_path,
        s3_credential_path="",
        context_parallel_size=setup.context_parallel_size,
        config_file=setup.config_file,
    )
    model = pipe.model
    #model.eval()

    if is_rank0():
        # 打印模型结构
        if args.print_net_only:
            print("\n[WanModel 主干结构]")
            print(model.net)
        else:
            print("\n[完整模型结构 (ImaginaireModel)]")
            print(model)
            print("=" * 80)
            print("\n[WanModel 主干结构]")
            print(model.net)

        # 使用 torchinfo 生成详细统计
        if args.use_torchinfo and summary:
            print("=" * 80)
            print("\n[TorchInfo 模型统计]")
            try:
                summary(model.net, verbose=1)
            except Exception as e:
                print(f"警告: torchinfo summary 失败: {e}")
        elif args.use_torchinfo and not summary:
            print("\n提示: 未安装 torchinfo，运行 'pip install torchinfo' 启用详细统计。")


if __name__ == "__main__":
    init_environment()

    try:
        args = tyro.cli(
            PrintModelArgs,
            description=__doc__,
            console_outputs=is_rank0(),
            config=(tyro.conf.OmitArgPrefixes,),
        )
    except Exception as e:
        handle_tyro_exception(e)

    # pyrefly: ignore  # unbound-name
    main(args)

    cleanup_environment()