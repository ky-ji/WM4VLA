"""
定义了 Latent feature 提取器

功能：
- 可提取 35/36 次去噪过程中的 latent feature
- Latent 形状: (B, C, T, H, W) 例如 [1, 16, 24, 88, 160]
- 存储结构：[{"timestep": timestep, "latent": latent}]  List[Dict] 36x(0~1, (B, C, T, H, W))
- 保存为 .pkl 文件，使用 pickle 库保存

使用方法：
    from analysis.latents_extractor import LatentExtractorHook
    
    extractor = LatentExtractorHook()
    extractor.install_hooks(model)
    
    # 运行推理...
    video = inference.generate_vid2world(...)
    
    # 保存提取的 latents
    extractor.save_latents(output_dir, prefix="experiment")
    
    # 清理
    extractor.uninstall_hooks(model)
"""

import torch
from pathlib import Path
import pickle
from typing import Optional, List, Dict


class LatentExtractorHook:
    """
    通过 Hook 机制提取推理过程中的 latent features
    
    Attributes:
        final_latent: 最终去噪完成的 latent (B, C, T, H, W)
        intermediate_latents: 采样过程中每一步的 latent 列表
                            [{"timestep": float, "latent": Tensor}, ...]
    """

    def __init__(self):
        self.final_latent: Optional[torch.Tensor] = None
        self.intermediate_latents: List[Dict] = []
        self._original_decode = None
        self._original_step = None
        self._hooks_installed = False

    def install_hooks(self, model) -> None:
        """
        安装 hooks 来捕获 latent features

        Args:
            model: Video2WorldModel 实例（或其他带有 decode 和 sample_scheduler 的模型）
        """
        if self._hooks_installed:
            print("Hooks 已安装，跳过重复安装")
            return
            
        print("安装 Latent 提取 hooks...")

        # Hook 1: 捕获最终的 latent（在 decode 之前）
        self._original_decode = model.decode

        def decode_with_capture(latent, *args, **kwargs):
            self.final_latent = latent.clone().cpu()
            print(f"捕获最终 latent: {self.final_latent.shape}")
            return self._original_decode(latent, *args, **kwargs)

        model.decode = decode_with_capture

        # Hook 2: 捕获采样过程中的中间 latents
        if hasattr(model, "sample_scheduler") and hasattr(model.sample_scheduler, "step"):
            self._original_step = model.sample_scheduler.step

            def step_with_capture(model_output, timestep, sample, *args, **kwargs):
                # 保存当前的 latent（采样过程中的状态）
                timestep_value = timestep.item() if isinstance(timestep, torch.Tensor) else timestep
                self.intermediate_latents.append({
                    "timestep": timestep_value,
                    "latent": sample.clone().cpu(),
                })
                return self._original_step(model_output, timestep, sample, *args, **kwargs)

            model.sample_scheduler.step = step_with_capture
            print("已安装 sample_scheduler.step hook")
        else:
            print("未找到 sample_scheduler.step，跳过中间 latent 捕获")

        self._hooks_installed = True
        print("Hooks 安装完成！")

    def uninstall_hooks(self, model) -> None:
        """
        卸载 hooks，恢复原始函数
        
        Args:
            model: 之前安装 hooks 的模型实例
        """
        if not self._hooks_installed:
            print("Hooks 未安装，无需卸载")
            return
            
        print("卸载 Latent 提取 hooks...")
        
        # 恢复原始 decode 函数
        if self._original_decode is not None:
            model.decode = self._original_decode
            self._original_decode = None
            print("已恢复 model.decode")
        
        # 恢复原始 step 函数
        if self._original_step is not None and hasattr(model, "sample_scheduler"):
            model.sample_scheduler.step = self._original_step
            self._original_step = None
            print("已恢复 sample_scheduler.step")
        
        self._hooks_installed = False
        print("Hooks 卸载完成！")

    def save_latents(self, output_dir: Path | str, prefix: str = "latent") -> Dict[str, Path]:
        """
        保存提取的 latents 到文件
        
        Args:
            output_dir: 输出目录
            prefix: 文件名前缀
            
        Returns:
            保存的文件路径字典
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_files = {}

        # 保存最终 latent
        if self.final_latent is not None:
            final_path = output_dir / f"{prefix}_final.pkl"
            with open(final_path, "wb") as f:
                pickle.dump(self.final_latent, f)
            print(f"最终 latent 已保存: {final_path}")
            print(f"   形状: {self.final_latent.shape}")
            saved_files['final'] = final_path
        else:
            print("没有最终 latent 可保存")

        # 保存中间 latents
        if self.intermediate_latents:
            intermediate_path = output_dir / f"{prefix}_intermediate.pkl"
            with open(intermediate_path, "wb") as f:
                pickle.dump(self.intermediate_latents, f)
            print(f"中间 latents 已保存: {intermediate_path}")
            print(f"   采样步数: {len(self.intermediate_latents)}")
            print(f"   每步 latent 形状: {self.intermediate_latents[0]['latent'].shape}")
            saved_files['intermediate'] = intermediate_path
        else:
            print("没有中间 latents 可保存")
            
        return saved_files

    def clear(self) -> None:
        """清空已捕获的 latents（不卸载 hooks）"""
        self.final_latent = None
        self.intermediate_latents = []
        print("已清空捕获的 latents")

    def get_latent_info(self) -> Dict:
        """获取已捕获 latents 的信息"""
        info = {
            'hooks_installed': self._hooks_installed,
            'has_final_latent': self.final_latent is not None,
            'num_intermediate_steps': len(self.intermediate_latents),
        }
        
        if self.final_latent is not None:
            info['final_latent_shape'] = list(self.final_latent.shape)
            
        if self.intermediate_latents:
            info['intermediate_latent_shape'] = list(self.intermediate_latents[0]['latent'].shape)
            info['timesteps'] = [step['timestep'] for step in self.intermediate_latents]
            
        return info
