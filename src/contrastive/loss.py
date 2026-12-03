"""InfoNCE 对比损失。

对于 batch 内的 N 个样本，每个样本有一个正样本对（同一音频的两种增强），
其余 2N-2 个作为负样本。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """对称 InfoNCE loss。

    Args:
        z1: (N, D) 第一种增强的投影向量
        z2: (N, D) 第二种增强的投影向量
        temperature: 温度系数

    Returns:
        标量 loss
    """
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    N = z1.shape[0]

    # 拼接：[z1, z2]，形状 (2N, D)
    z = torch.cat([z1, z2], dim=0)

    # 相似度矩阵 (2N, 2N)
    sim = z @ z.t() / temperature

    # 每个样本的正样本是另一个视图：第 i 个的正样本是第 i+N 个
    pos_mask = torch.eye(2 * N, device=z.device, dtype=torch.bool)
    pos_mask = pos_mask.roll(N, dims=1)

    # 对角线（自己和自己）置 -inf
    sim.fill_diagonal_(float("-inf"))

    # 对每个样本，正样本是其另一视图，负样本是其余所有
    # 交叉熵：logits 行 = sim[i]，target = 正样本位置
    logits = sim
    labels = pos_mask.float().argmax(dim=1)
    loss = F.cross_entropy(logits, labels)
    return loss


def normalized_info_nce(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """和上面等价，用更直观的写法。"""
    return info_nce_loss(z1, z2, temperature)
