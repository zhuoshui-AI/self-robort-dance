"""log-Mel 频谱的数据增强，用于对比学习生成正样本对。

增强方式（均在 log-Mel 上操作，不改变节拍结构）：
    - TimeCrop: 随机时间裁剪
    - FreqMask: 随机频率掩码（SpecAugment）
    - TimeMask: 随机时间掩码
    - TimeShift: 随机时间平移（循环）
    - Gain: 随机增益
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TimeCrop(nn.Module):
    """随机裁剪一段连续时间帧。"""

    def __init__(self, min_ratio: float = 0.6, max_ratio: float = 1.0):
        super().__init__()
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: (n_mels, T)
        T = mel.shape[1]
        ratio = torch.empty(1).uniform_(self.min_ratio, self.max_ratio).item()
        length = max(int(T * ratio), 8)
        start = torch.randint(0, max(T - length, 1), (1,)).item()
        return mel[:, start : start + length]


class FreqMask(nn.Module):
    """随机频率掩码。"""

    def __init__(self, n_masks: int = 2, max_width: int = 20):
        super().__init__()
        self.n_masks = n_masks
        self.max_width = max_width

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.clone()
        n_mels = mel.shape[0]
        for _ in range(self.n_masks):
            w = torch.randint(0, self.max_width, (1,)).item()
            f0 = torch.randint(0, max(n_mels - w, 1), (1,)).item()
            mel[f0 : f0 + w, :] = 0.0
        return mel


class TimeMask(nn.Module):
    """随机时间掩码。"""

    def __init__(self, n_masks: int = 2, max_width: int = 30):
        super().__init__()
        self.n_masks = n_masks
        self.max_width = max_width

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.clone()
        T = mel.shape[1]
        for _ in range(self.n_masks):
            w = torch.randint(0, self.max_width, (1,)).item()
            t0 = torch.randint(0, max(T - w, 1), (1,)).item()
            mel[:, t0 : t0 + w] = 0.0
        return mel


class TimeShift(nn.Module):
    """循环时间平移（不改变节拍的相对结构，只改变起始相位）。"""

    def __init__(self, max_shift_ratio: float = 0.3):
        super().__init__()
        self.max_shift_ratio = max_shift_ratio

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        T = mel.shape[1]
        shift = torch.randint(-int(T * self.max_shift_ratio), int(T * self.max_shift_ratio) + 1, (1,)).item()
        return torch.roll(mel, shifts=shift, dims=1)


class Gain(nn.Module):
    """随机增益（音量缩放）。"""

    def __init__(self, low: float = 0.7, high: float = 1.3):
        super().__init__()
        self.low = low
        self.high = high

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        g = torch.empty(1).uniform_(self.low, self.high).item()
        return mel * g


class MelAugment(nn.Module):
    """组合频谱增强，用于对比学习的两个视图。

    每个视图随机应用一组增强，确保两个视图不同但来自同一音频。
    """

    def __init__(
        self,
        crop_min: float = 0.6,
        crop_max: float = 1.0,
        freq_masks: int = 2,
        time_masks: int = 2,
        shift: bool = True,
        gain: bool = True,
    ):
        super().__init__()
        self.crop = TimeCrop(crop_min, crop_max)
        self.freq_mask = FreqMask(freq_masks)
        self.time_mask = TimeMask(time_masks)
        self.shift = TimeShift() if shift else nn.Identity()
        self.gain = Gain() if gain else nn.Identity()

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: (n_mels, T)
        x = self.crop(mel)
        x = self.shift(x)
        x = self.freq_mask(x)
        x = self.time_mask(x)
        x = self.gain(x)
        return x
