"""真实仿真转移的回放缓冲。

存储格式（扁平连续数组 + 每条 episode 的长度）：
    states   (Σ(T_i + 1), state_dim)  每条 episode 含 T_i 步转移、T_i+1 个状态
    actions  (ΣT_i, action_dim)
    ep_lengths (E,)                    每条 episode 的转移步数 T_i

这样既能按 episode 采样连续窗口（世界模型训练），
也能从 episode 内任意位置采样起始状态（策略想象训练）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TransitionBuffer:
    states: np.ndarray
    actions: np.ndarray
    ep_lengths: np.ndarray
    dt: float = 0.015

    def __post_init__(self) -> None:
        self.states = np.asarray(self.states, dtype=np.float32)
        self.actions = np.asarray(self.actions, dtype=np.float32)
        self.ep_lengths = np.asarray(self.ep_lengths, dtype=np.int64)
        self.state_offsets = np.zeros(len(self.ep_lengths) + 1, dtype=np.int64)
        self.state_offsets[1:] = np.cumsum(self.ep_lengths + 1)
        self.action_offsets = np.zeros(len(self.ep_lengths) + 1, dtype=np.int64)
        self.action_offsets[1:] = np.cumsum(self.ep_lengths)

    # ---------- 基本信息 ----------
    @property
    def num_episodes(self) -> int:
        return int(len(self.ep_lengths))

    @property
    def num_transitions(self) -> int:
        return int(self.actions.shape[0])

    @property
    def state_dim(self) -> int:
        return int(self.states.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])

    # ---------- 采样 ----------
    def sample_windows(
        self,
        rng: np.random.Generator,
        batch_size: int,
        horizon: int,
        episodes: np.ndarray | list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """采样 (B, horizon+1, state) 与 (B, horizon, action) 的连续窗口。"""
        eps = np.arange(self.num_episodes) if episodes is None else np.asarray(episodes)
        eps = eps[self.ep_lengths[eps] >= horizon]
        if len(eps) == 0:
            raise ValueError(f"没有长度 >= {horizon} 的 episode，无法采样窗口")

        chosen = rng.choice(eps, size=batch_size, replace=True)
        states = np.empty((batch_size, horizon + 1, self.state_dim), dtype=np.float32)
        actions = np.empty((batch_size, horizon, self.action_dim), dtype=np.float32)
        for i, ep in enumerate(chosen):
            length = int(self.ep_lengths[ep])
            start = int(rng.integers(0, length - horizon + 1))
            s0 = int(self.state_offsets[ep])
            a0 = int(self.action_offsets[ep])
            states[i] = self.states[s0 + start : s0 + start + horizon + 1]
            actions[i] = self.actions[a0 + start : a0 + start + horizon]
        return states, actions

    def sample_states(
        self,
        rng: np.random.Generator,
        batch_size: int,
        episodes: np.ndarray | list[int] | None = None,
    ) -> np.ndarray:
        """从 episode 内采样起始状态（排除每条 episode 的终止状态）。"""
        eps = np.arange(self.num_episodes) if episodes is None else np.asarray(episodes)
        chosen = rng.choice(eps, size=batch_size, replace=True)
        out = np.empty((batch_size, self.state_dim), dtype=np.float32)
        for i, ep in enumerate(chosen):
            length = int(self.ep_lengths[ep])
            offset = int(rng.integers(0, max(length, 1)))
            out[i] = self.states[self.state_offsets[ep] + offset]
        return out

    # ---------- 统计量 ----------
    def stats(self, episodes: np.ndarray | list[int] | None = None) -> dict[str, np.ndarray]:
        """状态/动作/增量的均值方差，用于世界模型归一化。

        增量只在 episode 内部配对，避免跨越 episode 边界的伪转移。
        """
        eps = np.arange(self.num_episodes) if episodes is None else np.asarray(episodes)

        mask = np.zeros(max(len(self.states) - 1, 0), dtype=bool)
        for ep in eps:
            start = int(self.state_offsets[ep])
            mask[start : start + int(self.ep_lengths[ep])] = True
        deltas = (self.states[1:] - self.states[:-1])[mask]

        act_idx = np.concatenate(
            [np.arange(self.action_offsets[ep], self.action_offsets[ep] + self.ep_lengths[ep]) for ep in eps]
        ) if len(eps) else np.zeros(0, dtype=np.int64)
        actions = self.actions[act_idx] if len(act_idx) else np.zeros((1, self.action_dim), np.float32)

        s_mean = self.states.mean(axis=0)
        s_std = self.states.std(axis=0)
        s_std = np.maximum(s_std, 1e-3)
        a_std = np.maximum(actions.std(axis=0), 1e-2)
        d_std = np.maximum(deltas.std(axis=0), 1e-2 * s_std)
        return {
            "s_mean": s_mean.astype(np.float32),
            "s_std": s_std.astype(np.float32),
            "a_std": a_std.astype(np.float32),
            "delta_std": d_std.astype(np.float32),
        }

    # ---------- 存取 ----------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            states=self.states,
            actions=self.actions,
            ep_lengths=self.ep_lengths,
            dt=np.float32(self.dt),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TransitionBuffer":
        with np.load(path) as data:
            return cls(
                states=data["states"],
                actions=data["actions"],
                ep_lengths=data["ep_lengths"],
                dt=float(data["dt"]),
            )
