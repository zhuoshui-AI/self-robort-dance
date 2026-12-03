"""PPO 训练入口（stable-baselines3），在 MuJoCo 人形机器人上做节拍同步跳舞。

用法（项目根目录）：
    python src/rl/train_ppo.py --config configs/dance.yaml
    python src/rl/train_ppo.py --timesteps 50000 --device cpu
    python src/rl/train_ppo.py --no-music          # 关闭音乐包装，先验证基础环境

训练日志写入 runs/<时间戳>/，模型写入 models/。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from src.data.musicbench import load_beat_sequences  # noqa: E402
from src.envs.beat_dance import make_env, synthetic_beat_sequence  # noqa: E402


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_beats(cfg: dict) -> list[np.ndarray]:
    data = cfg["data"]
    if data.get("use_music", True):
        sequences = load_beat_sequences(split=data.get("split", "train"), limit=data.get("limit"))
        if sequences:
            print(f"[data] 从 MusicBench 读取到 {len(sequences)} 条节拍序列")
            return sequences
        print("[data] 未找到 MusicBench 标注，回退到合成节拍")
    duration = float(data.get("fallback_duration", 15.0))
    beats = [synthetic_beat_sequence(bpm=bpm, duration=duration) for bpm in data.get("fallback_bpms", [120])]
    print(f"[data] 使用合成节拍：{data.get('fallback_bpms')} BPM")
    return beats


def build_vec_env(cfg: dict, beats: list[np.ndarray], use_music: bool) -> VecNormalize:
    env_cfg = cfg["env"]
    seed = int(cfg.get("seed", 0))

    def thunk():
        env = make_env(
            env_id=env_cfg["id"],
            beat_sequences=beats if use_music else None,
            sync_weight=env_cfg.get("sync_weight", 0.5),
            motion_scale=env_cfg.get("motion_scale", 1.0),
            max_episode_seconds=env_cfg.get("max_episode_seconds"),
            seed=None,
        )
        return Monitor(env)

    vec = DummyVecEnv([thunk for _ in range(int(cfg["ppo"].get("n_envs", 1)))])
    vec.seed(seed)
    return VecNormalize(vec, norm_obs=True, norm_reward=True, gamma=float(cfg["ppo"].get("gamma", 0.99)))


def main() -> int:
    parser = argparse.ArgumentParser(description="训练节拍同步舞蹈 PPO 策略")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "dance.yaml"))
    parser.add_argument("--timesteps", type=int, default=None, help="覆盖配置中的 total_timesteps")
    parser.add_argument("--device", default=None, help="auto / cpu / cuda")
    parser.add_argument("--no-music", action="store_true", help="关闭节拍包装，训练基础环境")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.timesteps is not None:
        cfg["ppo"]["total_timesteps"] = args.timesteps
    if args.device is not None:
        cfg["ppo"]["device"] = args.device
    if args.seed is not None:
        cfg["seed"] = args.seed
    use_music = cfg["data"].get("use_music", True) and not args.no_music

    beats = build_beats(cfg) if use_music else None
    vec_env = build_vec_env(cfg, beats, use_music)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = PROJECT_ROOT / cfg["paths"].get("log_dir", "runs") / stamp
    model_dir = PROJECT_ROOT / cfg["paths"].get("model_dir", "models")
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    ppo = cfg["ppo"]
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=float(ppo.get("learning_rate", 3e-4)),
        n_steps=int(ppo.get("n_steps", 2048)),
        batch_size=int(ppo.get("batch_size", 256)),
        gamma=float(ppo.get("gamma", 0.99)),
        gae_lambda=float(ppo.get("gae_lambda", 0.95)),
        clip_range=float(ppo.get("clip_range", 0.2)),
        ent_coef=float(ppo.get("ent_coef", 0.0)),
        seed=int(cfg.get("seed", 0)),
        device=ppo.get("device", "auto"),
        tensorboard_log=str(log_dir / "tb"),
        verbose=1,
    )

    total = int(ppo.get("total_timesteps", 200_000))
    checkpoint = CheckpointCallback(
        save_freq=max(total // 10 // max(ppo.get("n_envs", 1), 1), 1000),
        save_path=str(model_dir / "checkpoints"),
        name_prefix=f"ppo_dance_{stamp}",
    )
    print(f"[train] 环境={cfg['env']['id']}  音乐={use_music}  总步数={total}  日志={log_dir}")

    model.learn(total_timesteps=total, callback=checkpoint, progress_bar=False)
    model.save(model_dir / "ppo_dance_final")
    vec_env.save(model_dir / "vecnormalize.pkl")
    print(f"[done] 模型已保存：{model_dir / 'ppo_dance_final.zip'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
