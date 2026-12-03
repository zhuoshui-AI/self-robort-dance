"""对比学习数据集：返回同一音频的两个增强视图。

正样本对 = 同一首歌的 log-Mel 经两种不同增强得到的两个视图。
负样本 = batch 内其他歌曲。
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from ..config import AUDIO_DIR
from ..data.audio import load_audio, log_mel_spectrogram
from ..data.musicbench import load_annotations, record_beats, AudioIndex
from .augment import MelAugment


class ContrastiveAudioDataset(Dataset):
    """每条样本返回 (mel_view1, mel_view2)，两者来自同一首歌。

    Args:
        split: 数据集划分
        sample_rate, n_fft, hop_length, n_mels: 音频特征参数
        max_seconds: 每条音频最多取多少秒（太长会 OOM）
        augment: 频谱增强模块
        require_audio: 是否只保留有本地音频的样本
        subset: 取前 N 条（调试用）
    """

    def __init__(
        self,
        split: str = "train",
        data_root: str | Path | None = None,
        audio_root: str | Path | None = None,
        sample_rate: int = 22050,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        max_seconds: float = 15.0,
        augment: MelAugment | None = None,
        require_audio: bool = True,
        subset: int | None = None,
    ):
        from ..config import SPLIT_FILES, split_path

        json_path = split_path(split) if data_root is None else Path(data_root) / SPLIT_FILES[split]
        if not json_path.is_file():
            raise FileNotFoundError(f"标注文件不存在：{json_path}")

        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.max_seconds = max_seconds
        self.augment = augment or MelAugment()
        self.index = AudioIndex(audio_root if audio_root is not None else AUDIO_DIR)

        records = load_annotations(json_path)
        if require_audio:
            records = [r for r in records if self.index.resolve(r.get("location")) is not None]
        if subset is not None:
            records = records[:subset]
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def _load_mel(self, idx: int) -> torch.Tensor:
        rec = self.records[idx]
        audio_path = self.index.resolve(rec.get("location"))
        if audio_path is None:
            raise FileNotFoundError(f"找不到音频：{rec.get('location')}")
        wav = load_audio(audio_path, sample_rate=self.sample_rate)
        if self.max_seconds is not None:
            wav = wav[: int(self.max_seconds * self.sample_rate)]
        mel = log_mel_spectrogram(
            wav,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        return mel

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self._load_mel(idx)
        # 两个不同的增强视图作为正样本对
        view1 = self.augment(mel)
        view2 = self.augment(mel)
        return view1, view2


def collate_variable_mel(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """把不同长度的 mel 对齐到 batch 内最长的那个。"""
    max_len = max(max(v1.shape[1], v2.shape[1]) for v1, v2 in batch)
    n_mels = batch[0][0].shape[0]
    b = len(batch)
    out1 = torch.zeros(b, n_mels, max_len)
    out2 = torch.zeros(b, n_mels, max_len)
    for i, (v1, v2) in enumerate(batch):
        out1[i, :, : v1.shape[1]] = v1
        out2[i, :, : v2.shape[1]] = v2
    return out1, out2
