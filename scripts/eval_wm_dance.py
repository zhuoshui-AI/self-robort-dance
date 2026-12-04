"""把训练好的策略放回真实 MuJoCo，跟着节拍跳舞并可视化。

用法（项目根目录）：
    python scripts/eval_wm_dance.py --split test_A --idx 0 --render
    python scripts/eval_wm_dance.py --split test_A --idx 0 --video out/dance.mp4
    python scripts/eval_wm_dance.py --bpm 128 --seconds 10 --render
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.world_model.model import SLICE_JOINT_VEL, WorldModel  # noqa: E402
from src.world_model.policy import DancePolicy  # noqa: E402


def load_policy(ckpt_path: Path, device: str) -> tuple[WorldModel, DancePolicy, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    wm_path = Path(ckpt["world_model"])
    wm, _ = WorldModel.load(wm_path, device=device)
    policy = DancePolicy(**ckpt["policy_hp"]).to(device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    return wm, policy, ckpt


def load_beats(split: str | None, idx: int, bpm: float, duration: float) -> np.ndarray:
    if split:
        from src.config import split_path
        from src.data.musicbench import load_annotations, record_beats

        path = split_path(split)
        if path.is_file():
            records = load_annotations(path)
            if records:
                beats = record_beats(records[idx % len(records)])
                if beats.size >= 2:
                    print(f"[beats] 来自 MusicBench {split}[{idx}]，共 {beats.size} 拍")
                    return beats
        print("[beats] MusicBench 标注不可用，回退到固定 BPM")
    interval = 60.0 / bpm
    beats = np.arange(0.5, duration + 1.0, interval, dtype=np.float64)
    print(f"[beats] 合成节拍：{bpm} BPM，共 {beats.size} 拍")
    return beats


def beat_feature(t: float, beats: np.ndarray) -> tuple[np.ndarray, float]:
    """返回 (4 维节拍特征, 对齐相位 cos(2πφ))。"""
    if t <= beats[0]:
        prev = beats[0]
        nxt = beats[1] if len(beats) > 1 else beats[0] + 0.5
    else:
        i = int(np.searchsorted(beats, t, side="right") - 1)
        prev = beats[i]
        if i + 1 < len(beats):
            nxt = beats[i + 1]
        else:
            nxt = prev + (beats[-1] - beats[-2] if len(beats) > 1 else 0.5)
    interval = max(nxt - prev, 1e-3)
    frac = float(np.clip((t - prev) / interval, 0.0, 1.0))
    phase = 2.0 * np.pi * frac
    feat = np.array([np.sin(phase), np.cos(phase), interval, nxt - t], dtype=np.float32)
    return feat, float(np.cos(phase))


def main() -> int:
    parser = argparse.ArgumentParser(description="在真实 MuJoCo 中回放节拍舞蹈策略")
    parser.add_argument("--policy", default=str(PROJECT_ROOT / "models" / "dance_wm_policy.pt"))
    parser.add_argument("--split", default=None, help="MusicBench split，如 test_A")
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--bpm", type=float, default=120.0, help="没有数据标注时使用的 BPM")
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--env-id", default="Humanoid-v5")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--video", default=None, help="输出视频路径，如 out/dance.mp4")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_path = Path(args.policy)
    if not ckpt_path.is_file():
        print(f"找不到策略：{ckpt_path}")
        return 1
    wm, policy, ckpt = load_policy(ckpt_path, device)
    dt = float(ckpt.get("dt", 0.015))
    print(f"[model] 策略={ckpt_path.name}  世界模型={Path(ckpt['world_model']).name}  dt={dt:.4f}s")

    beats = load_beats(args.split, args.idx, args.bpm, args.seconds)

    import gymnasium as gym

    render_mode = "human" if args.render else ("rgb_array" if args.video else None)
    env = gym.make(args.env_id, render_mode=render_mode)
    obs, _ = env.reset(seed=0)

    max_steps = int(args.seconds / dt)
    prev_action = torch.zeros(1, wm.action_dim, device=device)
    frames: list[np.ndarray] = []
    energies: list[float] = []
    aligns: list[float] = []
    heights: list[float] = []
    fell = 0

    for step in range(max_steps):
        t = step * dt
        feat_np, align = beat_feature(t, beats)
        state = torch.from_numpy(np.asarray(obs[: wm.state_dim], dtype=np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            action = policy(wm.encode(state), torch.from_numpy(feat_np).unsqueeze(0).to(device), prev_action)

        obs, _, terminated, truncated, _ = env.step(action.squeeze(0).cpu().numpy())
        prev_action = action

        energy = float(np.sqrt(np.mean(np.square(np.asarray(obs[SLICE_JOINT_VEL], dtype=np.float32)))))
        energies.append(energy)
        aligns.append(align)
        heights.append(float(obs[0]))

        if render_mode == "human":
            env.render()
        elif render_mode == "rgb_array":
            frames.append(env.render())

        if terminated or truncated:
            fell += 1
            obs, _ = env.reset()

    env.close()

    if frames:
        try:
            import imageio

            out = Path(args.video)
            out.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(out), frames, fps=max(int(round(1.0 / dt)), 1))
            print(f"[video] 已保存：{out}（{len(frames)} 帧）")
        except ImportError:
            print("[warn] 未安装 imageio，跳过视频保存：pip install imageio imageio-ffmpeg")

    energy = np.asarray(energies)
    align_arr = np.asarray(aligns)
    if energy.std() > 1e-6 and align_arr.std() > 1e-6:
        corr = float(np.corrcoef(energy, align_arr)[0, 1])
    else:
        corr = 0.0
    print(
        f"[result] 步数={max_steps}  平均高度={np.mean(heights):.3f}m  "
        f"平均关节速度={energy.mean():.2f} rad/s  卡拍相关系数={corr:.3f}  摔倒重置={fell} 次"
    )
    print("  卡拍相关系数越接近 1，说明动作能量越集中在拍点上；为负说明在反拍发力。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
