"""把 MuJoCo 环境包装成「随音乐节拍跳舞」的 Gymnasium 任务。

观测在原始观测后追加 4 维节拍特征：
    [sin(phase), cos(phase), 当前拍间隔(秒), 距离下一拍(秒)]
奖励 = 原始奖励 + sync_weight * 动作能量 * 拍点对齐度，
其中对齐度在拍点时刻为 1，两拍中间为 0（基础版，可按需替换）。
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym

BEAT_FEATURE_DIM = 4


def synthetic_beat_sequence(bpm: float = 120.0, duration: float = 15.0, offset: float = 0.5) -> np.ndarray:
    """生成恒定 BPM 的节拍时间序列，用于没有音频数据时的自检。"""
    interval = 60.0 / float(bpm)
    return np.arange(offset, duration, interval, dtype=np.float64)


class BeatDanceEnv(gym.Wrapper):
    """节拍同步包装器。beat_sequences 为若干条节拍时间数组（秒，升序）。"""

    def __init__(
        self,
        env: gym.Env,
        beat_sequences: list[np.ndarray],
        sync_weight: float = 0.5,
        motion_scale: float = 1.0,
        max_episode_seconds: float | None = None,
        seed: int | None = None,
    ):
        super().__init__(env)
        self.beat_sequences = [np.asarray(s, dtype=np.float64) for s in beat_sequences if len(s) >= 2]
        if not self.beat_sequences:
            raise ValueError("beat_sequences 为空：至少需要一条包含 2 个以上节拍的序列")

        self.sync_weight = float(sync_weight)
        self.motion_scale = float(motion_scale)
        self.max_episode_seconds = max_episode_seconds
        self.dt = float(getattr(env.unwrapped, "dt", 1.0 / 30.0))
        self._rng = np.random.default_rng(seed)

        base_space = env.observation_space
        if not isinstance(base_space, gym.spaces.Box):
            raise TypeError("BeatDanceEnv 只支持 Box 观测空间")
        low = np.concatenate([base_space.low, np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32)]).astype(np.float32)
        high = np.concatenate([base_space.high, np.array([1.0, 1.0, np.inf, np.inf], dtype=np.float32)]).astype(np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

        self.action_dim = int(np.prod(env.action_space.shape))
        self.beats = self.beat_sequences[0]
        self.t = float(self.beats[0])
        self.elapsed = 0.0

    # ---------- 节拍 ----------
    def _beat_features(self) -> tuple[np.ndarray, float]:
        beats = self.beats
        if self.t >= beats[-1]:
            # 音乐循环播放
            span = max(beats[-1] - beats[0], 1e-3)
            self.t = float(beats[0] + (self.t - beats[-1]) % span)

        i = int(np.searchsorted(beats, self.t, side="right") - 1)
        i = min(max(i, 0), len(beats) - 2)
        prev, nxt = beats[i], beats[i + 1]
        interval = max(nxt - prev, 1e-3)
        frac = float(np.clip((self.t - prev) / interval, 0.0, 1.0))
        phase = 2.0 * np.pi * frac
        feats = np.array([np.sin(phase), np.cos(phase), interval, nxt - self.t], dtype=np.float32)
        return feats, phase

    # ---------- Gym 接口 ----------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.beats = self.beat_sequences[int(self._rng.integers(len(self.beat_sequences)))]
        # 随机从中间某拍起步，避免总是同一段
        start_idx = int(self._rng.integers(0, max(len(self.beats) - 4, 1)))
        self.t = float(self.beats[start_idx])
        self.elapsed = 0.0
        feats, _ = self._beat_features()
        obs = np.concatenate([np.asarray(obs, dtype=np.float32), feats])
        info["beat_index"] = start_idx
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.t += self.dt
        self.elapsed += self.dt

        feats, phase = self._beat_features()
        motion = float(np.linalg.norm(np.asarray(action, dtype=np.float64))) / max(np.sqrt(self.action_dim), 1e-6)
        motion = min(motion * self.motion_scale, 1.0)
        alignment = max(0.0, float(np.cos(phase))) ** 2  # 拍点附近最大
        sync = self.sync_weight * motion * alignment

        info["base_reward"] = float(reward)
        info["sync_reward"] = float(sync)
        info["beat_phase"] = float(phase % (2.0 * np.pi))

        if self.max_episode_seconds is not None and self.elapsed >= self.max_episode_seconds:
            truncated = True

        obs = np.concatenate([np.asarray(obs, dtype=np.float32), feats])
        return obs, float(reward + sync), terminated, truncated, info


def make_env(
    env_id: str = "Humanoid-v5",
    beat_sequences: list[np.ndarray] | None = None,
    sync_weight: float = 0.5,
    motion_scale: float = 1.0,
    max_episode_seconds: float | None = None,
    render_mode: str | None = None,
    seed: int | None = None,
) -> gym.Env:
    """创建（可选的）节拍同步环境；beat_sequences 为 None 时返回原始 MuJoCo 环境。"""
    env = gym.make(env_id, render_mode=render_mode)
    if beat_sequences:
        env = BeatDanceEnv(
            env,
            beat_sequences,
            sync_weight=sync_weight,
            motion_scale=motion_scale,
            max_episode_seconds=max_episode_seconds,
            seed=seed,
        )
    return env
