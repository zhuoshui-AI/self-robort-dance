"""推理与可视化：输入音频 -> 生成动作 -> 在 MuJoCo Humanoid 中渲染跳舞。

用法：
    # 有显示器的本机：实时窗口
    python scripts/eval_dance.py --split test_A --idx 0 --render
    # 无显示器的服务器：离屏渲染并保存视频
    python scripts/eval_dance.py --split test_A --idx 0 --video outputs/dance.mp4
    # 只生成动作、不渲染
    python scripts/eval_dance.py --split test_A --idx 0
"""

from __future__ import annotations

import argparse
import ctypes.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def has_display() -> bool:
    """判断当前环境是否有可用的图形显示。"""
    if os.name == "nt":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _lib_available(name: str) -> bool:
    try:
        return ctypes.util.find_library(name) is not None
    except Exception:  # noqa: BLE001
        return False


def setup_headless_gl(gl: str = "auto") -> str:
    """在导入 mujoco 前设置离屏渲染后端，返回本次使用的后端名。

    无显示器时必须用 egl / osmesa，否则 MuJoCo 会因缺少 X11 / 没有 GL 上下文而崩溃。
    注意：mujoco 在 import 时读取 MUJOCO_GL，因此必须在 gym.make 之前调用本函数。
    """
    if os.name == "nt":
        return "wgl"
    if gl == "auto":
        if has_display():
            gl = "glfw"
        elif _lib_available("EGL"):
            gl = "egl"
        elif _lib_available("OSMesa"):
            gl = "osmesa"
        else:
            # 两个都没有，先按 osmesa 试一次，失败时给出安装提示
            gl = "osmesa"
    if gl in ("egl", "osmesa"):
        os.environ["MUJOCO_GL"] = gl
        os.environ.setdefault("PYOPENGL_PLATFORM", gl)
    return gl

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
        wav: (T,) 波形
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

    return actions.squeeze(0).cpu().numpy(), wav.numpy()


def play_in_mujoco(
    actions: np.ndarray,
    env_id: str = "Humanoid-v5",
    fps: float = 4.0,
    render: bool = True,
    video_path: Path | None = None,
) -> bool:
    """在 MuJoCo 环境中回放动作序列。

    每个动作保持 1/fps 秒（按仿真步长换算），使动作速率与音频节奏一致。
    render=True 需要图形显示；无显示时请用 video_path 走离屏渲染。
    """
    import gymnasium as gym

    render_mode = "human" if render else ("rgb_array" if video_path else None)
    try:
        env = gym.make(env_id, render_mode=render_mode)
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        print(f"[warn] 创建渲染环境失败（{msg}）")
        if "EGL" in msg.upper() or "GL" in msg.upper():
            print("       可尝试切换离屏后端：--gl osmesa")
            print("       或安装缺失依赖：apt-get install -y libegl1 libgl1 libosmesa6-dev")
        print("       无显示器环境下请用 --video 保存视频")
        return False

    env.reset()
    env_dt = float(getattr(env.unwrapped, "dt", 1.0 / 60.0))
    # 每个动作需要保持的仿真步数
    steps_per_action = max(1, int(round((1.0 / max(fps, 1e-6)) / env_dt)))

    frames: list[np.ndarray] = []
    for act in actions:
        for _ in range(steps_per_action):
            _, _, terminated, truncated, _ = env.step(act)
            if terminated or truncated:
                env.reset()
        if video_path is not None:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        if render:
            env.render()
            time.sleep(1.0 / max(fps, 1e-6) * 0.5)  # 半速便于观察

    env.close()

    if video_path is not None and frames:
        try:
            import imageio

            video_path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(video_path), frames, fps=max(fps, 1.0), macro_block_size=None)
            print(f"[video] 已保存：{video_path}（{len(frames)} 帧 @ {fps:.2f} fps，约 {len(frames) / max(fps, 1e-6):.1f}s）")
        except ImportError:
            print("[warn] 未安装 imageio，跳过视频保存。pip install imageio imageio-ffmpeg")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="跳舞模型推理与可视化")
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "dance_model.pt"))
    parser.add_argument("--audio", default=None, help="音频文件路径")
    parser.add_argument("--split", default=None, help="用数据集 split 里的音频")
    parser.add_argument("--idx", type=int, default=0, help="数据集中的样本索引")
    parser.add_argument("--env-id", default="Humanoid-v5")
    parser.add_argument("--render", action="store_true", help="实时窗口渲染（需要显示器）")
    parser.add_argument("--video", default=None, help="输出视频路径，无显示器时自动离屏渲染")
    parser.add_argument("--gl", default="auto", choices=["auto", "glfw", "egl", "osmesa"],
                        help="MuJoCo 渲染后端；auto 时无显示器自动选 egl")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "auto":
        device = "cpu"

    # 需要渲染时提前设置离屏后端（必须早于 mujoco 初始化）
    render = args.render
    if render and not has_display() and args.video is None:
        print("[warn] 当前环境没有图形显示（DISPLAY 未设置），--render 无法打开窗口。")
        print("       请改用：--video outputs/dance.mp4  （会自动走 egl 离屏渲染）")
        print("       本次先只生成动作、不渲染。")
        render = False
    if render or args.video:
        gl = setup_headless_gl(args.gl)
        print(f"[gl] 渲染后端：{gl}")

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

    if not Path(audio_path).is_file():
        print(f"音频文件不存在：{audio_path}")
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
    # fps 由帧数和音频时长决定（与训练一致）
    n_frames = int(cfg["dance"].get("n_frames", 64))
    max_seconds = float(cfg["audio"].get("max_seconds", 15.0))
    fps = n_frames / max_seconds
    print(f"[gen] 动作序列形状：{actions.shape}，fps={fps:.2f}，时长={actions.shape[0] / fps:.1f}s")
    print(f"[gen] 动作范围：[{actions.min():.3f}, {actions.max():.3f}]")

    # 可选：打印节拍信息
    try:
        json_path = split_path(args.split) if args.split else None
        if json_path and json_path.is_file():
            records = load_annotations(json_path)
            beats = record_beats(records[args.idx])
            print(f"[beats] 节拍数：{len(beats)}，前 5 个：{beats[:5]}")
    except Exception:  # noqa: BLE001
        pass

    # 回放
    if render or args.video:
        video_path = Path(args.video) if args.video else None
        play_in_mujoco(actions, env_id=args.env_id, fps=fps, render=render, video_path=video_path)
    else:
        print("[info] 未指定 --render 或 --video，仅生成动作不回放。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
