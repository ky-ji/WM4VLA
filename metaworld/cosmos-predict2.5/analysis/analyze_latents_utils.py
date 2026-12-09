"""计算相似矩阵的工具函数"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import pickle


# 未使用
def load_latent(latent_path: str | Path) -> List[Dict]:
    """
    从文件加载 latent pkl文件
    
    存储结构：[{"timestep": timestep, "latent": latent}]
    其中 latent 形状为 (B, C, T, H, W) 例如 [1, 16, 24, 88, 160]

    Args:
        latent_path: .pkl 文件路径

    Returns:
        latents: List[Dict]，每个元素包含 timestep 和 latent tensor
    """
    with open(latent_path, "rb") as f:
        latents = pickle.load(f)
    return latents


def compute_cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> float:
    """
    计算两个张量之间的余弦相似度
    
    Args:
        x, y: 输入张量（任意形状，会被展平）
    
    Returns:
        余弦相似度值 [-1, 1]
    """
    x_flat = x.flatten().float()
    y_flat = y.flatten().float()
    
    # 归一化
    x_norm = F.normalize(x_flat.unsqueeze(0), p=2, dim=1)
    y_norm = F.normalize(y_flat.unsqueeze(0), p=2, dim=1)
    
    # 计算余弦相似度
    similarity = torch.mm(x_norm, y_norm.t()).item()
    return similarity

# 未使用
def wasserstein_distance_torch(x: torch.Tensor, y: torch.Tensor) -> float:
    """
    PyTorch implementation of Wasserstein distance (Earth Mover's Distance)
    
    Args:
        x, y: Tensors representing probability distributions
    
    Returns:
        Wasserstein distance value
    """
    # Ensure inputs are 1D and non-negative
    x = torch.abs(x.flatten().float())
    y = torch.abs(y.flatten().float())
    
    # Normalize to get valid probability distributions
    x = x / (torch.sum(x) + 1e-8)
    y = y / (torch.sum(y) + 1e-8)
    
    # Compute cumulative distribution functions (CDF)
    x_cdf = torch.cumsum(x, dim=0)
    y_cdf = torch.cumsum(y, dim=0)
    
    # Compute absolute difference between CDFs
    cdf_diff = torch.abs(x_cdf - y_cdf)
    
    # Wasserstein distance is the integral of CDF differences
    wasserstein_dist = torch.sum(cdf_diff).item()
    
    return wasserstein_dist


def compute_similarity_metrics(frame_i: torch.Tensor, frame_j: torch.Tensor) -> Dict[str, float]:
    """
    计算两帧之间的多种相似性 / 距离指标
    
    Args:
        frame_i, frame_j: 两帧的 latent 特征，形状 (C, H, W) 或 (B, C, H, W)
    
    Returns:
        指标字典，包括：
            - cosine: 余弦相似度，值越大越相似
            - wasserstein: Wasserstein 距离，值越小越相似
            - l1: L1 距离（平均绝对误差），值越小越相似
            - l2: L2 距离（均方根误差），值越小越相似
            - mse: MSE（均方误差），值越小越相似
    """
    # 展平为 1D
    x = frame_i.flatten().float()
    y = frame_j.flatten().float()
    diff = x - y

    cosine = compute_cosine_similarity(frame_i, frame_j)
    wasserstein = wasserstein_distance_torch(frame_i, frame_j)
    l1 = torch.mean(torch.abs(diff)).item()
    mse = F.mse_loss(x, y).item()
    l2 = float(torch.sqrt(torch.tensor(mse)))

    return {
        "cosine": float(cosine),
        "wasserstein": float(wasserstein),
        "l1": float(l1),
        "l2": float(l2),
        "mse": float(mse),
    }


def compute_similarity_matrix(latent: torch.Tensor) -> Dict[str, np.ndarray]:
    """
    计算单个 latent tensor 中 T 帧之间的相似性 / 距离矩阵 (T x T)
    
    Args:
        latent: 形状为 (B, C, T, H, W) 的 tensor，例如 [1, 16, 24, 88, 160]
                其中 T=24 是时间帧数
    
    Returns:
        matrices: Dict[str, np.ndarray]，包含不同指标的矩阵：
            - cosine: 余弦相似度矩阵
            - wasserstein: Wasserstein 距离矩阵
            - l1: L1 距离矩阵
            - l2: L2 距离矩阵
            - mse: MSE 距离矩阵
    """
    # 处理维度：移除 batch 维度（如果有）
    if latent.ndim == 5:
        latent = latent[0]  # (C, T, H, W)
    
    # latent 形状: (C, T, H, W)
    n_frames = latent.shape[1]  # T 维度
    
    print(f"计算 {n_frames} 帧之间的相似性 / 距离矩阵...")
    
    # 创建矩阵容器
    matrices: Dict[str, np.ndarray] = {
        "cosine": np.zeros((n_frames, n_frames), dtype=np.float32),
        "wasserstein": np.zeros((n_frames, n_frames), dtype=np.float32),
        "l1": np.zeros((n_frames, n_frames), dtype=np.float32),
        "l2": np.zeros((n_frames, n_frames), dtype=np.float32),
        "mse": np.zeros((n_frames, n_frames), dtype=np.float32),
    }
    
    for i in range(n_frames):
        for j in range(n_frames):
            # 提取第 i 帧和第 j 帧: (C, H, W)
            frame_i = latent[:, i, :, :]
            frame_j = latent[:, j, :, :]
            
            # 计算多种指标
            similarities = compute_similarity_metrics(frame_i, frame_j)
            
            for metric_name, value in similarities.items():
                if metric_name in matrices:
                    matrices[metric_name][i, j] = value
    
    print(f"相似性 / 距离矩阵计算完成: {n_frames}x{n_frames}，共 {len(matrices)} 个指标")
    return matrices


# 未使用
def compute_similarity_matrix_for_step(step_data: Dict) -> Dict[str, np.ndarray]:
    """
    计算单个去噪步骤的帧间相似性矩阵
    
    Args:
        step_data: 包含 'timestep' 和 'latent' 的字典
                latent 形状为 (B, C, T, H, W)
    
    Returns:
        matrices: 相似性矩阵字典
    """
    latent = step_data['latent']
    timestep = step_data['timestep']
    print(f"处理 timestep={timestep} 的 latent，形状: {latent.shape}")
    return compute_similarity_matrix(latent)


def save_similarity_matrix(similarity_matrix: Dict[str, np.ndarray], output_path: str) -> None:
    """保存相似性矩阵为 npy 文件"""
    np.save(output_path, similarity_matrix, allow_pickle=True)
    print(f"相似性矩阵已保存: {output_path}")


def draw_and_save_similarity_matrix(
    similarity_matrix: Dict[str, np.ndarray], 
    output_path: str,
    title_prefix: str = ""
) -> None:
    """
    绘制并保存相似性矩阵图像
    
    Args:
        similarity_matrix: 包含不同指标矩阵的字典
        output_path: 输出图像路径
        title_prefix: 标题前缀（如 timestep 信息）
    """
    # 距离指标列表（值越小越相似，使用反转 colormap）
    DISTANCE_METRICS = {'wasserstein', 'mse', 'l1', 'l2', 'euclidean'}
    
    # 创建子图：每个指标一个
    n_metrics = len(similarity_matrix)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))
    
    if n_metrics == 1:
        axes = [axes]
    
    for ax, (metric_name, matrix) in zip(axes, similarity_matrix.items()):
        # 根据指标类型选择 colormap
        # 距离指标：值越小越相似，用 _r (reversed) colormap，使小值显示为暖色
        # 相似度指标：值越大越相似，用正常 colormap
        is_distance = metric_name.lower() in DISTANCE_METRICS
        cmap = 'viridis_r' if is_distance else 'viridis'
        
        im = ax.imshow(matrix, cmap=cmap, aspect='equal')
        plt.colorbar(im, ax=ax, shrink=0.8)
        
        # 标题：区分距离和相似度
        metric_type = "Distance" if is_distance else "Similarity"
        title = f'{title_prefix}{metric_name.capitalize()} {metric_type}'
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Frame Index', fontsize=10)
        ax.set_ylabel('Frame Index', fontsize=10)
        
        # 设置刻度
        n_frames = matrix.shape[0]
        tick_step = max(1, n_frames // 6)
        ax.set_xticks(range(0, n_frames, tick_step))
        ax.set_yticks(range(0, n_frames, tick_step))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"相似性矩阵图像已保存: {output_path}")


# 只传入cosine矩阵
def analyze_temporal_continuity(
    distance_matrix: np.ndarray, 
    is_distance: bool = True
) -> Dict[str, float]:
    """
    分析时间连续性指标
    
    Args:
        distance_matrix: 距离/相似度矩阵 (T, T) #代表i,j帧之间的距离/相似度
        is_distance: True 表示输入是距离矩阵（值越小越相似），
                     False 表示输入是相似度矩阵（值越大越相似）
    
    Returns:
        包含多种时间连续性指标的字典
    """
    T = distance_matrix.shape[0]
    
    # 相邻帧距离/相似度
    adjacent_values = [distance_matrix[i, i + 1] for i in range(T - 1)]
    
    # 间隔帧距离/相似度
    gap_5_values = [distance_matrix[i, i + 5] for i in range(T - 5)] if T > 5 else []
    gap_10_values = [distance_matrix[i, i + 10] for i in range(T - 10)] if T > 10 else []
    
    # 对于距离指标，值越小越好；对于相似度指标，值越大越好
    label = "distance" if is_distance else "similarity"
    
    metrics = {
        f'adjacent_mean': float(np.mean(adjacent_values)),  # 连续帧间平均距离/相似度
        f'adjacent_std': float(np.std(adjacent_values)),    # 连续帧间标准差
        f'adjacent_min': float(np.min(adjacent_values)),    # 连续帧间最小值
        f'adjacent_max': float(np.max(adjacent_values)),    # 连续帧间最大值
    }
    
    if gap_5_values:
        metrics['gap_5_mean'] = float(np.mean(gap_5_values))   # 间隔5帧平均值
    if gap_10_values:
        metrics['gap_10_mean'] = float(np.mean(gap_10_values)) # 间隔10帧平均值
    
    # 连续性分数：衡量相邻帧与远距离帧的差异
    # 对于距离：adjacent_mean 应该 < distant_mean，所以 score = distant / adjacent (>1 表示好)
    # 对于相似度：adjacent_mean 应该 > distant_mean，所以 score = adjacent / distant (>1 表示好)
    if T > T // 4:  # T=24, T // 4 = 6
        distant_values = [
            distance_matrix[i, j]
            for i in range(T)
            for j in range(i + T // 4, T)
        ]
        if distant_values:
            distant_mean = float(np.mean(distant_values))
            metrics['distant_mean'] = distant_mean
            
            if is_distance:
                # 距离指标：远距离帧应该距离更大，所以 distant/adjacent > 1 表示好
                if metrics['adjacent_mean'] > 1e-8:
                    metrics['continuity_score'] = distant_mean / metrics['adjacent_mean']
                else:
                    metrics['continuity_score'] = float('inf')
            else:
                # 相似度指标：相邻帧应该更相似，所以 adjacent/distant > 1 表示好
                if distant_mean > 1e-8:
                    metrics['continuity_score'] = metrics['adjacent_mean'] / distant_mean
                else:
                    metrics['continuity_score'] = float('inf')
    
    return metrics
