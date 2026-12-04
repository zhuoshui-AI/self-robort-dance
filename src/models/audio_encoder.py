"""音频编码器：2D CNN 处理 log-Mel 频谱，输出节奏感知 embedding。

架构参考 PANNs / AudioMAE 的轻量版：
    log-Mel (n_mels, T) -> 若干 2D 卷积块 -> 全局池化 -> embedding -> projection head
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """2D 卷积块：Conv -> BN -> ReLU -> MaxPool。"""

    def __init__(self, in_ch: int, out_ch: int, pool: tuple[int, int] = (2, 2)):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(pool) if pool != (1, 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


class AudioEncoder(nn.Module):
    """log-Mel 频谱 -> 固定维度 embedding。

    输入形状: (B, n_mels, T)  或  (B, 1, n_mels, T)
    输出: (B, embed_dim)
    """

    def __init__(
        self,
        n_mels: int = 128,
        embed_dim: int = 512,
        channels: tuple[int, ...] = (64, 128, 256, 512),
    ):
        super().__init__()
        self.embed_dim = embed_dim
        layers = []
        in_ch = 1
        for out_ch in channels:
            layers.append(ConvBlock(in_ch, out_ch, pool=(2, 2)))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)

        # 全局池化后接一个投影到 embed_dim
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(channels[-1], channels[-1]),
            nn.ReLU(inplace=True),
            nn.Linear(channels[-1], embed_dim),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        if mel.dim() == 3:
            mel = mel.unsqueeze(1)  # (B, 1, n_mels, T)
        x = self.features(mel)        # (B, C, h, w)
        x = self.pool(x).flatten(1)   # (B, C)
        return self.proj(x)           # (B, embed_dim)


class ProjectionHead(nn.Module):
    """对比学习投影头：embedding -> 对比空间。

    InfoNCE 在这个空间计算，原始 embedding 保留给下游任务。
    """

    def __init__(self, in_dim: int = 512, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AudioContrastiveModel(nn.Module):
    """音频编码器 + 投影头，用于对比学习预训练。"""

    def __init__(self, n_mels: int = 128, embed_dim: int = 512, proj_dim: int = 128):
        super().__init__()
        self.encoder = AudioEncoder(n_mels=n_mels, embed_dim=embed_dim)
        self.proj = ProjectionHead(in_dim=embed_dim, out_dim=proj_dim)

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embed = self.encoder(mel)          # (B, embed_dim)
        proj = self.proj(embed)            # (B, proj_dim)
        return embed, proj
