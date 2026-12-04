"""动作生成器：音频 embedding -> 人形机器人关节动作序列。

设计思路：
    输入：预训练音频编码器输出的全局 embedding
    输出：一段固定长度的关节动作序列 (n_frames, action_dim)

不依赖 MuJoCo 物理仿真，直接用动作的速度/加速度作为运动能量，
与节拍标注做对齐（自监督信号）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MotionGenerator(nn.Module):
    """把音频 embedding 映射成动作序列。

    Args:
        embed_dim: 音频 embedding 维度
        action_dim: 关节动作维度（Humanoid-v5 为 17）
        n_frames: 输出动作序列的帧数
        hidden_dim: 隐藏层维度
    """

    def __init__(
        self,
        embed_dim: int = 512,
        action_dim: int = 17,
        n_frames: int = 64,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.n_frames = n_frames

        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_frames * action_dim),
        )

    def forward(self, audio_embed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio_embed: (B, embed_dim)
        Returns:
            action_seq: (B, n_frames, action_dim)，经过 tanh 限制到 [-1, 1]
        """
        x = self.net(audio_embed)
        x = x.view(-1, self.n_frames, self.action_dim)
        return torch.tanh(x)


class SequentialMotionGenerator(nn.Module):
    """逐帧生成动作，更好地捕捉节奏变化。

    输入：音频的时间序列 embedding (B, T, embed_dim)
    输出：对应时间步的动作 (B, T, action_dim)

    需要音频编码器输出时间序列（去掉全局池化）。
    """

    def __init__(self, embed_dim: int = 512, action_dim: int = 17, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(embed_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, action_dim, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, audio_embed_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio_embed_seq: (B, T, embed_dim)
        Returns:
            action_seq: (B, T, action_dim)
        """
        x = audio_embed_seq.transpose(1, 2)  # (B, embed_dim, T)
        x = self.net(x)                       # (B, action_dim, T)
        return x.transpose(1, 2)              # (B, T, action_dim)
