"""推理与可视化：输入音频 -> 生成动作 -> 在 MuJoCo Humanoid 中渲染跳舞。

用法：
    python scripts/eval_dance.py --audio path/to/song.wav --render
    python scripts/eval_dance.py --audio path/to/song.wav --video out.mp4
    python scripts/eval_dance.py --split test_A --idx 0   # 用数据集里的音频
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AUDIO_DIR, SPLIT_FILES, split_path  # noqa: E402
from src.data.audio import load_audio, log_mel_spectrogram  # noqa: E402
from src.data.musicbench import AudioIndex, load_annotations, record_beats  # noqa: E402
from src.models.audio_encoder import AudioEncoder  # noqa: E402
from src.models.motion_generator import MotionGenerator  # noqa: E402


def load_model(ckpt_path: Path, device: str) -> tuple[AudioEncoder, MotionGenerator, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    audio_cfg = cfg["audio"]
    dance_cfg = cfg["dance"]
    train_cfg = cfg["train"]

    encoder = AudioEncoder(
        n_mels=int(audio_cfg.get("n_mels", 128)),
        embed_dim=int(train_cfg.get("embed_dim", 512)),
    )
    generator = MotionGenerator(
        embed_dim=int(train_cfg.get("embed_dim", 512)),
        action_dim=int(dance_cfg.get("action_dim", 17)),
        n_frames=int(dance_cfg.get("n_frames", 64)),
    )
    encoder.load_state_dict(ckpt["encoder"])
    generator.load_state_dict(ckpt["generator"])
    encoder.eval()
    generator.eval()
    return encoder, generator, cfg


def generate_actions(
    audio_path: Path,
    encoder: AudioEncoder,
    generator: MotionGenerator,
    cfg: dict,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """从音频生成动作序列。

    Returns:
        actions: (n_frames, action_dim) 关节动作 [-1, 1]
        beats: (n_beats,) 节拍时间
    """
    audio_cfg = cfg["audio"]
    sr = int(audio_cfg.get("sample_rate", 22050))
    max_seconds = float(audio_cfg.get("max_seconds", 15.0))

    wav = load_audio(audio_path, sample_rate=sr)
    wav = wav[: int(max_seconds * sr)]
    mel = log_mel_spectrogram(
        wav,
        sample_rate=sr,
        n_fft=int(audio_cfg.get("n_fft", 2048)),
        hop_length=int(audio_cfg.get("hop_length", 512)),
        n_mels=int(audio_cfg.get("n_mels", 128)),
    ).unsqueeze(0)  # (1, n_mels, T)

    with torch.no_grad():
        embed = encoder(mel.to(device))
        actions = generator(embed)  # (1, n_frames, action_dim)

    actions = actions.squeeze(0).cpu().numpy()
    # fps 由配置中的帧数和音频时长决定，与训练时保持一致
    n_frames = int(cfg["dance"].get("n_frames", 64))
    max_seconds = float(cfg["audio"].get("max_seconds", 15.0))
    fps = n_frames / max_seconds
    return actions, wav.numpy()


def play_in_mujoco(
    actions: np.ndarray,
    env_id: str = "Humanoid-v5",
    fps: float = 4.0,
    render: bool = True,
    video_path: Path | None = None,
):
    """在 MuJoCo 环境中回放动作序列。"""
    import gymnasium as gym

    render_mode = "human" if render else ("rgb_array" if video_path else None)
    env = gym.make(env_id, render_mode=render_mode)
    obs, _ = env.reset()

    dt = 1.0 / fps
    frames = []
    for i, act in enumerate(actions):
        obs, reward, terminated, truncated, info = env.step(act)
        if render:
            env.render()
        if video_path is not None:
            frames.append(env.render())
        if terminated or truncated:
            obs, _ = env.reset()
        # 简单延时
        if render:
            import time

            time.sleep(dt * 0.5)  # 倍速播放

    env.close()

    if video_path is not None and frames:
        try:
            import imageio

            imageio.mimsave(str(video_path), frames, fps=25)
            print(f"[video] 已保存：{video_path}")
        except ImportError:
            print("[warn] 未安装 imageio，跳过视频保存。pip install imageio imageio-ffmpeg")


def main() -> int:
    parser = argparse.ArgumentParser(description="跳舞模型推理与可视化")
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "dance_model.pt"))
    parser.add_argument("--audio", default=None, help="音频文件路径")
    parser.add_argument("--split", default=None, help="用数据集 split 里的音频")
    parser.add_argument("--idx", type=int, default=0, help="数据集中的样本索引")
    parser.add_argument("--env-id", default="Humanoid-v5")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--video", default=None, help="输出视频路径")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "auto":
        device = "cpu"

    # 找音频
    if args.audio:
        audio_path = Path(args.audio)
    elif args.split:
        json_path = split_path(args.split)
        records = load_annotations(json_path)
        idx = AudioIndex()
        rec = records[args.idx]
        audio_path = idx.resolve(rec.get("location"))
        if audio_path is None:
            print(f"找不到音频：{rec.get('location')}")
            return 1
        print(f"使用音频：{audio_path}")
    else:
        print("请指定 --audio 或 --split")
        return 1

    # 加载模型
    ckpt_path = Path(args.model)
    if not ckpt_path.is_file():
        print(f"模型不存在：{ckpt_path}")
        return 1
    encoder, generator, cfg = load_model(ckpt_path, device)
    encoder = encoder.to(device)
    generator = generator.to(device)
    print(f"[model] 已加载：{ckpt_path}")

    # 生成动作
    actions, wav = generate_actions(audio_path, encoder, generator, cfg, device)
    # fps 由帧数和音频时长决定（generate_actions 内部已计算）
    n_frames = int(cfg["dance"].get("n_frames", 64))
    max_seconds = float(cfg["audio"].get("max_seconds", 15.0))
    fps = n_frames / max_seconds
    print(f"[gen] 动作序列形状：{actions.shape}，fps={fps:.2f}，时长={actions.shape[0] / fps:.1f}s")
    print(f"[gen] 动作范围：[{actions.min():.3f}, {actions.max():.3f}]")

    # 可选：分析节拍对齐
    try:
        from src.data.musicbench import record_beats

        json_path = split_path(args.split) if args.split else None
        if json_path and json_path.is_file():
            records = load_annotations(json_path)
            beats = record_beats(records[args.idx])
            print(f"[beats] 节拍数：{len(beats)}，前 5 个：{beats[:5]}")
    except Exception:
        pass

    # 回放
    if args.render or args.video:
        video_path = Path(args.video) if args.video else None
        if video_path:
            video_path.parent.mkdir(parents=True, exist_ok=True)
        play_in_mujoco(actions, env_id=args.env_id, fps=fps, render=args.render, video_path=video_path)
    else:
        print("[info] 未指定 --render 或 --video，仅生成动作不回放。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
