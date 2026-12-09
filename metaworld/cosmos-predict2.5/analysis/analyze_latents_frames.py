"""
可执行脚本：分析潜空间 24 帧之间的相似性

功能：
- 加载 .pkl 格式的 latent 文件
- 计算每个去噪步骤中 24 帧之间的相似性矩阵 (24x24)
- 保存相似性矩阵数据 (.npy)
- 绘制并保存相似性矩阵热力图 (.png)
- 输出时间连续性分析指标

使用方法：
    python -m analysis.analyze_latents_frames \
        --input_dir analyze_outputs/latents \
        --output_dir analyze_outputs/analysis_results

输入文件格式：
    - *_final.pkl: 最终 latent tensor (B, C, T, H, W)
    - *_intermediate.pkl: 中间步骤列表 [{"timestep": t, "latent": tensor}, ...]
"""

import argparse
import os
import pickle
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis.analyze_latents_utils import (
    load_latent,
    compute_similarity_matrix,
    draw_and_save_similarity_matrix,
    save_similarity_matrix,
    analyze_temporal_continuity,
)


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="分析潜空间帧间相似性",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input_dir", 
        type=str, 
        required=True, 
        help="包含 .pkl 文件的输入目录"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        required=True, 
        help="输出目录（保存矩阵和图像）"
    )
    parser.add_argument(
        "--final_only",
        action="store_true",
        help="只分析 *_final.pkl 文件，跳过中间步骤"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="最多分析多少个中间步骤（默认全部）"
    )
    return parser.parse_args()


def analyze_final_latent(latent_path: Path, output_dir: Path) -> Dict:
    """
    分析最终 latent 文件
    
    Args:
        latent_path: *_final.pkl 文件路径
        output_dir: 输出目录
        
    Returns:
        分析结果字典
    """
    print(f"\n{'='*60}")
    print(f"分析最终 latent: {latent_path.name}")
    print(f"{'='*60}")
    
    # 加载 latent
    with open(latent_path, 'rb') as f:
        latent = pickle.load(f)
    
    print(f"Latent 形状: {latent.shape}")
    
    # 计算多种相似性 / 距离矩阵
    similarity_matrices = compute_similarity_matrix(latent)
    
    # 1) 统一保存一个汇总 npy（包含所有指标，便于后续一次性加载）
    combined_matrix_path = output_dir / latent_path.name.replace('.pkl', '_all_metrics.npy')
    save_similarity_matrix(similarity_matrices, str(combined_matrix_path))
    
    # 2) 针对每种指标分别保存到不同子目录：output_dir / <metric_name> / ...
    metric_paths: Dict[str, Dict[str, str]] = {}
    for metric_name, matrix in similarity_matrices.items():
        metric_dir = output_dir / "experiment_final" / metric_name
        metric_dir.mkdir(parents=True, exist_ok=True)

        # 单独保存矩阵
        metric_npy_path = metric_dir / latent_path.name.replace('.pkl', f'_{metric_name}_similarity.npy')
        np.save(metric_npy_path, matrix)
        
        # 单独保存图像（每个文件只画一个指标）
        metric_img_path = metric_dir / latent_path.name.replace('.pkl', f'_{metric_name}_similarity.png')
        draw_and_save_similarity_matrix(
            {metric_name: matrix},
            str(metric_img_path),
            title_prefix=f"Final Latent ({metric_name}) - "
        )
        
        metric_paths[metric_name] = {
            "matrix": str(metric_npy_path),
            "image": str(metric_img_path),
        }
    
    # 分析时间连续性（使用 cosine 相似度，值越大越好）
    if "cosine" in similarity_matrices:
        continuity_metrics = analyze_temporal_continuity(similarity_matrices["cosine"], is_distance=False)
    #elif "wasserstein" in similarity_matrices:
        #continuity_metrics = analyze_temporal_continuity(similarity_matrices["wasserstein"], is_distance=True)
    else:
        continuity_metrics = {}
    print("\n时间连续性指标 (基于 cosine 相似度):")
    for key, value in continuity_metrics.items():
        print(f"   {key}: {value:.4f}")
    
    return {
        'file': str(latent_path),
        'shape': list(latent.shape),
        'continuity_metrics': continuity_metrics,
        'combined_matrix_path': str(combined_matrix_path),
        'metric_paths': metric_paths,
    }


def analyze_intermediate_latents(
    latent_path: Path, 
    output_dir: Path,
    max_steps: int = None
) -> Dict:
    """
    分析中间步骤的 latent 文件
    
    Args:
        latent_path: *_intermediate.pkl 文件路径
        output_dir: 输出目录
        max_steps: 最多分析多少步
        
    Returns:
        分析结果字典
    """
    print(f"\n{'='*60}")
    print(f"分析中间 latents: {latent_path.name}")
    print(f"{'='*60}")
    
    # 加载中间 latents
    with open(latent_path, 'rb') as f:
        intermediate_latents = pickle.load(f)
    
    total_steps = len(intermediate_latents)  #36
    print(f"总步数: {total_steps}")
    
    if max_steps is not None:
        # 均匀采样
        step_indices = np.linspace(0, total_steps - 1, min(max_steps, total_steps), dtype=int)
        print(f"采样 {len(step_indices)} 个步骤进行分析")
    else:
        step_indices = range(total_steps) #0-35
    
    # 创建子目录存放中间结果
    intermediate_dir = output_dir / latent_path.stem
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    all_adjacent_sims = []
    
    for idx in step_indices: #0-35
        step_data = intermediate_latents[idx]
        timestep = step_data['timestep']
        latent = step_data['latent']
        
        print(f"\n处理步骤 {idx+1}/{total_steps}, timestep={timestep:.4f}")
        print(f"  Latent 形状: {latent.shape}")
        
        # 计算多种相似性 / 距离矩阵
        similarity_matrices = compute_similarity_matrix(latent)
        
        # 针对每种指标分别保存到不同子目录：intermediate_dir / <metric_name> / ...
        for metric_name, matrix in similarity_matrices.items():
            metric_dir = intermediate_dir / metric_name
            metric_dir.mkdir(parents=True, exist_ok=True)

            # 矩阵
            matrix_path = metric_dir / f"step_{idx:03d}_t{timestep:.4f}_{metric_name}_similarity.npy"
            np.save(matrix_path, matrix)
            
            # 图像（单指标）
            image_path = metric_dir / f"step_{idx:03d}_t{timestep:.4f}_{metric_name}_similarity.png"
            draw_and_save_similarity_matrix(
                {metric_name: matrix},
                str(image_path),
                title_prefix=f"Step {idx}, t={timestep:.4f}, {metric_name} - "
            )
        
        # 分析时间连续性（仍然基于 cosine，相对直观）
        if "cosine" in similarity_matrices:
            continuity_metrics = analyze_temporal_continuity(similarity_matrices["cosine"], is_distance=False)
            all_adjacent_sims.append(continuity_metrics['adjacent_mean'])  # 连续帧间平均相似度
        #elif "wasserstein" in similarity_matrices:
            #continuity_metrics = analyze_temporal_continuity(similarity_matrices["wasserstein"], is_distance=True)
            #all_adjacent_sims.append(continuity_metrics['adjacent_mean'])
        else:
            continuity_metrics = {}
        
        results.append({
            'step': idx,
            'timestep': timestep,
            'continuity_metrics': continuity_metrics,
        })
    
    # 绘制相邻帧相似度随去噪步骤的变化，应是比较平稳的水平线，or连续性较差
    if len(all_adjacent_sims) > 1:
        plt.figure(figsize=(10, 5))
        plt.plot(range(len(all_adjacent_sims)), all_adjacent_sims, marker='o', linewidth=2)
        plt.xlabel('Denoising Step', fontsize=12)
        plt.ylabel('Adjacent Frame Similarity (cosine)', fontsize=12)
        #plt.ylabel('Adjacent Frame Similarity(wasserstein)', fontsize=12)
        plt.title('Temporal Continuity vs Denoising Progress', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        trend_path = output_dir / f"{latent_path.stem}_continuity_trend.png"
        plt.savefig(trend_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n 连续性趋势图已保存: {trend_path}")
    
    return {
        'file': str(latent_path),
        'total_steps': total_steps,
        'analyzed_steps': len(step_indices),
        'step_results': results,
    }


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'#'*60}")
    print(f"# 潜空间帧间相似性分析")
    print(f"{'#'*60}")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    
    # 查找所有 pkl 文件
    pkl_files = list(input_dir.glob("*.pkl"))
    print(f"找到 {len(pkl_files)} 个 .pkl 文件")
    
    if not pkl_files:
        print(" 未找到 .pkl 文件，请检查输入目录")
        return
    
    all_results = {
        'input_dir': str(input_dir),
        'output_dir': str(output_dir),
        'analyses': []
    }
    
    for pkl_file in pkl_files:
        if '_final' in pkl_file.name:
            # 分析最终 latent
            result = analyze_final_latent(pkl_file, output_dir)
            all_results['analyses'].append({'type': 'final', **result})
            
        elif '_intermediate' in pkl_file.name and not args.final_only:
            # 分析中间步骤
            result = analyze_intermediate_latents(pkl_file, output_dir, args.max_steps)
            all_results['analyses'].append({'type': 'intermediate', **result})
            
        else:
            # 尝试作为单个 latent tensor 处理
            print(f"\n处理文件: {pkl_file.name}")
            try:
                with open(pkl_file, 'rb') as f:
                    data = pickle.load(f)
                
                if isinstance(data, torch.Tensor):
                    # 单个 tensor
                    result = analyze_final_latent(pkl_file, output_dir)
                    all_results['analyses'].append({'type': 'single', **result})
                elif isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                    # 步骤列表
                    result = analyze_intermediate_latents(pkl_file, output_dir, args.max_steps)
                    all_results['analyses'].append({'type': 'intermediate', **result})
                else:
                    print(f" 未知数据格式: {type(data)}")
            except Exception as e:
                print(f" 处理失败: {e}")
    
    # 保存汇总报告
    report_path = output_dir / "analysis_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n 分析报告已保存: {report_path}")
    
    print(f"\n{'#'*60}")
    print(f"# 分析完成！")
    print(f"{'#'*60}")
    print(f"结果保存在: {output_dir}")


if __name__ == "__main__":
    main()
