"""音频读取与 log-Mel 频谱特征（torch 实现，避免额外引入 librosa/numba）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_audio(path: str | Path, sample_rate: int | None = None, mono: bool = True) -> torch.Tensor:
    """读取音频为 float32 张量，形状 (T,)；mono=False 时返回 (C, T)。

    sample_rate 不为 None 时会做线性重采样。
    """
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.T.copy())  # (C, T)
    if mono:
        wav = wav.mean(dim=0)
    if sample_rate is not None and sr != sample_rate:
        wav = _resample(wav, sr, sample_rate)
    return wav


def _resample(wav: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    leading = wav.shape[:-1]
    new_len = int(round(wav.shape[-1] * target_sr / orig_sr))
    x = wav.reshape(-1, 1, wav.shape[-1])
    x = torch.nn.functional.interpolate(x, size=new_len, mode="linear", align_corners=False)
    return x.reshape(*leading, new_len)


def _hz_to_mel(freq: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None) -> torch.Tensor:
    """构造三角 Mel 滤波器组，形状 (n_mels, n_fft // 2 + 1)。"""
    fmax = float(fmax if fmax is not None else sample_rate / 2)
    n_bins = n_fft // 2 + 1
    mel_points = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_bins - 1)

    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        center = max(center, left + 1)
        right = max(right, center + 1)
        left_ramp = np.linspace(0.0, 1.0, center - left, endpoint=False, dtype=np.float32)
        right_ramp = np.linspace(1.0, 0.0, right - center, endpoint=False, dtype=np.float32)
        fb[m - 1, left:center] = left_ramp
        fb[m - 1, center:right] = right_ramp
    return torch.from_numpy(fb)


def log_mel_spectrogram(
    wav: torch.Tensor,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    """波形 (T,) -> log-Mel 频谱 (n_mels, T_frames)。"""
    if wav.dim() > 1:
        wav = wav.mean(dim=0)
    window = torch.hann_window(n_fft, dtype=wav.dtype)
    spec = torch.stft(wav, n_fft=n_fft, hop_length=hop_length, window=window, center=True, return_complex=True)
    power = spec.abs().pow(2.0)
    fb = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)
    mel = fb @ power
    return torch.log(mel.clamp_min(1e-6))
