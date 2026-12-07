"""阶段 1 前置：在真实 MuJoCo 仿真中收集状态转移。

用带高斯噪声的随机动作驱动 Humanoid-v5，记录 (s_t, a_t, s_{t+1})。
这些转移只用于**拟合世界模型**；身体动力学与采集策略无关，
所以随机策略采集的数据足够（与 SuperMimic 的采集思路一致）。

用法（项目根目录）：
    python src/world_model/collect.py --config configs/world_model.yaml
    python src/world_model/collect.py --steps 20000 --envs 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.world_model.buffer import TransitionBuffer  # noqa: E402


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect(
    env_id: str = "Humanoid-v5",
    state_dim: int = 45,
    n_envs: int = 8,
    steps_per_env: int = 20000,
    action_std: float = 0.2,
    action_clip: float = 0.4,
    zero_action_prob: float = 0.1,
    seed: int = 0,
) -> TransitionBuffer:
    import gymnasium as gym
    from gymnasium.vector import SyncVectorEnv

    rng = np.random.default_rng(seed)
    venv = SyncVectorEnv([lambda: gym.make(env_id) for _ in range(n_envs)])
    obs, _ = venv.reset(seed=seed)
    action_dim = int(venv.single_action_space.shape[0])
    dt = float(venv.envs[0].unwrapped.dt)
    print(f"[collect] env={env_id}  n_envs={n_envs}  steps/env={steps_per_env}  dt={dt:.4f}s")
    print(f"[collect] 动作采样：N(0, {action_std:.2f})，裁剪到环境范围 ±{action_clip:.2f}")

    ep_states = [[np.asarray(o, dtype=np.float32)[:state_dim].copy()] for o in obs]
    ep_actions: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    ep_lengths: list[int] = []

    def flush(i: int, final_state: np.ndarray) -> None:
        ep_states[i].append(final_state[:state_dim].astype(np.float32))
        all_states.append(np.stack(ep_states[i]))
        all_actions.append(np.stack(ep_actions[i]))
        ep_lengths.append(len(ep_actions[i]))

    for step in range(1, steps_per_env + 1):
        actions = rng.normal(0.0, action_std, size=(n_envs, action_dim)).astype(np.float32)
        if zero_action_prob > 0:
            actions[rng.random(n_envs) < zero_action_prob] = 0.0
        # 必须落在 Mujoco 执行器的真实控制范围内，否则命令被静默饱和，世界模型学不到区分
        actions = np.clip(actions, -action_clip, action_clip)

        next_obs, _, terms, truncs, infos = venv.step(actions)
        final_obs = infos.get("final_observation") if isinstance(infos, dict) else None
        final_mask = infos.get("_final_observation") if isinstance(infos, dict) else None

        for i in range(n_envs):
            ep_actions[i].append(actions[i].copy())
            done = bool(terms[i]) or bool(truncs[i])
            if done:
                if final_obs is not None and final_mask is not None and bool(final_mask[i]):
                    terminal = np.asarray(final_obs[i], dtype=np.float32)
                else:
                    terminal = np.asarray(next_obs[i], dtype=np.float32)
                flush(i, terminal)
                # 自动重置：next_obs 即新 episode 的初始状态
                ep_states[i] = [np.asarray(next_obs[i], dtype=np.float32)[:state_dim].copy()]
                ep_actions[i] = []
            else:
                ep_states[i].append(np.asarray(next_obs[i], dtype=np.float32)[:state_dim].copy())

        if step % max(steps_per_env // 10, 1) == 0:
            print(f"  step {step}/{steps_per_env}  已收集 episode={len(ep_lengths)}  transition={sum(ep_lengths)}")

    venv.close()
    dropped = sum(len(a) for a in ep_actions)
    if dropped:
        print(f"[collect] 丢弃 {dropped} 条未结束的尾部转移（不跨 episode 采样）")
    if not all_states:
        raise RuntimeError("没有收集到完整 episode，请增大 steps_per_env")

    buf = TransitionBuffer(
        states=np.concatenate(all_states, axis=0),
        actions=np.concatenate(all_actions, axis=0),
        ep_lengths=np.asarray(ep_lengths, dtype=np.int64),
        dt=dt,
    )
    print(
        f"[collect] 完成：episode={buf.num_episodes}  transition={buf.num_transitions}  "
        f"平均 episode 长度={buf.ep_lengths.mean():.1f}  状态维度={buf.state_dim}"
    )
    return buf


def main() -> int:
    parser = argparse.ArgumentParser(description="收集 Humanoid-v5 仿真转移")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "world_model.yaml"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--steps", type=int, default=None, help="每个环境跑多少步")
    parser.add_argument("--envs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    c = cfg.get("collect", {})
    buf = collect(
        env_id=cfg.get("env_id", "Humanoid-v5"),
        state_dim=int(cfg.get("state_dim", 45)),
        n_envs=args.envs if args.envs is not None else int(c.get("n_envs", 8)),
        steps_per_env=args.steps if args.steps is not None else int(c.get("steps_per_env", 20000)),
        action_std=float(c.get("action_std", 0.2)),
        action_clip=float(c.get("action_clip", 0.4)),
        zero_action_prob=float(c.get("zero_action_prob", 0.1)),
        seed=args.seed if args.seed is not None else int(cfg.get("seed", 0)),
    )
    out = Path(args.out) if args.out else PROJECT_ROOT / c.get("data_path", "data/wm_transitions.npz")
    path = buf.save(out)
    print(f"[collect] 已保存：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
