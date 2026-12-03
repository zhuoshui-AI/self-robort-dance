"""跳舞训练数据集：返回 log-Mel 频谱 + 节拍标注。

每条样本：
    mel: (n_mels, T)
    beats: (n_beats,) 节拍时间（秒）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import AUDIO_DIR, SPLIT_FILES, split_path
from ..data.audio import load_audio, log_mel_spectrogram
from ..data.musicbench import AudioIndex, load_annotations, record_beats


class DanceDataset(Dataset):
    """返回 (mel, beats) 对，用于训练音频->动作映射。"""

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
        max_beats: int = 64,
        require_audio: bool = True,
        subset: int | None = None,
    ):
        json_path = split_path(split) if data_root is None else Path(data_root) / SPLIT_FILES[split]
        if not json_path.is_file():
            raise FileNotFoundError(f"标注文件不存在：{json_path}")

        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.max_seconds = max_seconds
        self.max_beats = max_beats
        self.index = AudioIndex(audio_root if audio_root is not None else AUDIO_DIR)

        records = load_annotations(json_path)
        if require_audio:
            records = [r for r in records if self.index.resolve(r.get("location")) is not None]
        # 只保留节拍数足够的样本
        records = [r for r in records if len(record_beats(r)) >= 4]
        if subset is not None:
            records = records[:subset]
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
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

        beats = record_beats(rec)
        # 裁剪到 max_seconds 内的节拍
        if self.max_seconds is not None:
            beats = beats[beats <= self.max_seconds]
        # 填充或截断到 max_beats
        beats_arr = np.full(self.max_beats, -1.0, dtype=np.float32)
        n = min(len(beats), self.max_beats)
        beats_arr[:n] = beats[:n]

        return {
            "mel": mel,
            "beats": torch.from_numpy(beats_arr),
            "audio_path": str(audio_path),
        }


def collate_dance(batch: list[dict]) -> dict:
    """对齐 mel 的时间维度，beats 已经是定长。"""
    max_len = max(item["mel"].shape[1] for item in batch)
    n_mels = batch[0]["mel"].shape[0]
    b = len(batch)
    mel = torch.zeros(b, n_mels, max_len)
    beats = torch.stack([item["beats"] for item in batch])
    for i, item in enumerate(batch):
        mel[i, :, : item["mel"].shape[1]] = item["mel"]
    return {"mel": mel, "beats": beats}
