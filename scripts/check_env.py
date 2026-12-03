"""环境自检：创建节拍同步环境，随机策略跑若干步，打印观测/奖励信息。

用法：
    python scripts/check_env.py
    python scripts/check_env.py --env-id Humanoid-v5 --steps 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.envs.beat_dance import BEAT_FEATURE_DIM, make_env, synthetic_beat_sequence  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="节拍同步 MuJoCo 环境自检")
    parser.add_argument("--env-id", default="Humanoid-v5")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--bpm", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    beats = [synthetic_beat_sequence(bpm=args.bpm, duration=15.0)]
    env = make_env(args.env_id, beat_sequences=beats, seed=args.seed)
    print(f"环境: {args.env_id}")
    print(f"观测空间: {env.observation_space.shape}（其中节拍特征 {BEAT_FEATURE_DIM} 维）")
    print(f"动作空间: {env.action_space.shape}")

    obs, info = env.reset(seed=args.seed)
    rewards, base, sync, phases = [], [], [], []
    for _ in range(args.steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        base.append(info["base_reward"])
        sync.append(info["sync_reward"])
        phases.append(info["beat_phase"])
        if terminated or truncated:
            obs, info = env.reset()

    print(f"跑完 {args.steps} 步：")
    print(f"  观测维度        {obs.shape[0]}")
    print(f"  平均总奖励      {np.mean(rewards):.4f}")
    print(f"  平均原始奖励    {np.mean(base):.4f}")
    print(f"  平均同步奖励    {np.mean(sync):.4f}")
    print(f"  节拍相位范围    [{min(phases):.3f}, {max(phases):.3f}] rad")
    env.close()
    print("环境自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
