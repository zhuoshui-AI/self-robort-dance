"""节拍对齐自监督 loss。

核心思想：让机器人动作的能量峰值出现在音乐节拍点上。
- 运动能量 = 关节速度的 L2 范数（随时间的曲线）
- 节拍信号 = 节拍时间点上的高斯脉冲
- Loss = 运动能量曲线与节拍信号的负相似度 + 幅度正则

不依赖 MuJoCo 仿真，直接从动作序列计算。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def beats_to_signal(beats: torch.Tensor, n_frames: int, fps: float, sigma: float = 0.1) -> torch.Tensor:
    """把节拍时间（秒）转成高斯脉冲信号。

    Args:
        beats: (B, n_beats) 或 list of 1D tensors，节拍时间（秒），不足的用 -1 填充
        n_frames: 输出信号的帧数
        fps: 动作序列的帧率（帧/秒）
        sigma: 高斯核宽度（秒）

    Returns:
        signal: (B, n_frames)，值在 [0, 1]
    """
    B = beats.shape[0]
    device = beats.device
    t = torch.arange(n_frames, device=device, dtype=torch.float32) / fps  # (n_frames,)
    t = t.unsqueeze(0).unsqueeze(-1)  # (1, n_frames, 1)

    # beats: (B, n_beats) -> (B, 1, n_beats)
    b = beats.unsqueeze(1).float()
    # 有效节拍（>= 0）
    valid = (b >= 0).float()

    # 高斯核
    diff = t - b  # (B, n_frames, n_beats)
    gauss = torch.exp(-0.5 * (diff / sigma) ** 2) * valid  # (B, n_frames, n_beats)
    signal = gauss.sum(dim=-1)  # (B, n_frames)

    # 归一化到 [0, 1]
    max_val = signal.max(dim=1, keepdim=True).values.clamp_min(1e-6)
    signal = signal / max_val
    return signal


def motion_energy(action_seq: torch.Tensor) -> torch.Tensor:
    """从动作序列计算运动能量曲线。

    Args:
        action_seq: (B, n_frames, action_dim) 关节动作

    Returns:
        energy: (B, n_frames-1) 运动能量 = 相邻帧动作差的 L2 范数
    """
    diff = action_seq[:, 1:, :] - action_seq[:, :-1, :]  # (B, n_frames-1, action_dim)
    energy = torch.norm(diff, dim=-1)  # (B, n_frames-1)
    # 归一化到 [0, 1]
    max_val = energy.max(dim=1, keepdim=True).values.clamp_min(1e-6)
    energy = energy / max_val
    return energy


def beat_alignment_loss(
    action_seq: torch.Tensor,
    beats: torch.Tensor,
    fps: float,
    sigma: float = 0.1,
    energy_weight: float = 1.0,
    amplitude_weight: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """节拍对齐 loss。

    Args:
        action_seq: (B, n_frames, action_dim)
        beats: (B, n_beats) 节拍时间（秒），无效位置填 -1
        fps: 动作帧率
        sigma: 高斯核宽度（秒）
        energy_weight: 节拍对齐项权重
        amplitude_weight: 运动幅度正则权重（鼓励一定运动量，防止动作塌缩到不动）

    Returns:
        loss: 标量
        stats: 各项数值
    """
    B, n_frames, _ = action_seq.shape
    device = action_seq.device

    # 运动能量（n_frames-1）
    energy = motion_energy(action_seq)  # (B, n_frames-1)

    # 节拍信号（n_frames-1）
    beat_signal = beats_to_signal(beats, n_frames - 1, fps, sigma)  # (B, n_frames-1)

    # 余弦相似度（越高越好，所以取负）
    cos_sim = F.cosine_similarity(energy, beat_signal, dim=1)  # (B,)
    align_loss = -cos_sim.mean()

    # 幅度正则：鼓励平均运动能量不要太低
    if amplitude_weight > 0:
        mean_energy = energy.mean(dim=1)  # (B,)
        amp_loss = (1.0 - mean_energy).mean()
    else:
        amp_loss = torch.tensor(0.0, device=device)

    loss = energy_weight * align_loss + amplitude_weight * amp_loss

    stats = {
        "loss": float(loss.item()),
        "align_loss": float(align_loss.item()),
        "amp_loss": float(amp_loss.item()),
        "cos_sim": float(cos_sim.mean().item()),
        "mean_energy": float(energy.mean().item()),
    }
    return loss, stats


def multi_scale_beat_loss(
    action_seq: torch.Tensor,
    beats: torch.Tensor,
    fps: float,
    sigmas: tuple[float, ...] = (0.05, 0.1, 0.2),
    energy_weight: float = 1.0,
    amplitude_weight: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """多尺度节拍对齐 loss：用多个 sigma 的高斯核，兼顾精确卡拍和宽泛节奏。"""
    total_loss = 0.0
    stats = {}
    for i, sigma in enumerate(sigmas):
        loss, s = beat_alignment_loss(
            action_seq, beats, fps, sigma=sigma,
            energy_weight=energy_weight / len(sigmas),
            amplitude_weight=amplitude_weight / len(sigmas) if i == 0 else 0.0,
        )
        total_loss = total_loss + loss
        stats[f"sigma_{sigma}"] = s["cos_sim"]
    stats["loss"] = float(total_loss.item())
    return total_loss, stats
