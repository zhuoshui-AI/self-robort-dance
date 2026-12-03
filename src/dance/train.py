"""端到端跳舞训练：音频 embedding -> 关节动作，用节拍对齐自监督 loss。

流程：
    1. 加载预训练的音频编码器（可冻结或微调）
    2. 动作生成器把音频 embedding 映射成动作序列
    3. 节拍对齐 loss：让动作能量峰值出现在节拍点

用法（项目根目录）：
    python src/dance/train.py --config configs/dance_train.yaml
    python src/dance/train.py --epochs 50 --freeze-encoder
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dance.dataset import DanceDataset, collate_dance  # noqa: E402
from src.dance.loss import beat_alignment_loss, multi_scale_beat_loss  # noqa: E402
from src.models.audio_encoder import AudioEncoder  # noqa: E402
from src.models.motion_generator import MotionGenerator  # noqa: E402


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="节拍对齐跳舞训练")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "dance_train.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--freeze-encoder", action="store_true", help="冻结音频编码器，只训动作生成器")
    parser.add_argument("--subset", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    audio_cfg = cfg["audio"]
    dance_cfg = cfg["dance"]
    train_cfg = cfg["train"]

    epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 50))
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 16))
    lr = args.lr if args.lr is not None else float(train_cfg.get("lr", 1e-4))
    device = args.device if args.device is not None else train_cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    freeze_encoder = args.freeze_encoder or train_cfg.get("freeze_encoder", True)
    n_frames = int(dance_cfg.get("n_frames", 64))
    action_dim = int(dance_cfg.get("action_dim", 17))
    max_seconds = float(audio_cfg.get("max_seconds", 15.0))
    # 动作帧率由帧数和音频时长自动决定，保证节拍时间轴对齐
    fps = n_frames / max_seconds

    # ---- 数据 ----
    dataset = DanceDataset(
        split=audio_cfg.get("split", "train"),
        sample_rate=int(audio_cfg.get("sample_rate", 22050)),
        n_fft=int(audio_cfg.get("n_fft", 2048)),
        hop_length=int(audio_cfg.get("hop_length", 512)),
        n_mels=int(audio_cfg.get("n_mels", 128)),
        max_seconds=max_seconds,
        max_beats=int(dance_cfg.get("max_beats", 64)),
        subset=args.subset,
    )
    print(f"[data] 跳舞训练样本数：{len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 4)),
        collate_fn=collate_dance,
        drop_last=True,
        pin_memory=(device == "cuda"),
    )

    # ---- 模型 ----
    embed_dim = int(train_cfg.get("embed_dim", 512))
    encoder = AudioEncoder(
        n_mels=int(audio_cfg.get("n_mels", 128)),
        embed_dim=embed_dim,
    ).to(device)

    # 加载预训练权重
    pretrain_path = PROJECT_ROOT / cfg["paths"].get("pretrain_model", "models/audio_contrastive.pt")
    if pretrain_path.is_file():
        ckpt = torch.load(pretrain_path, map_location=device, weights_only=True)
        encoder.load_state_dict(ckpt["encoder"])
        print(f"[model] 已加载预训练音频编码器：{pretrain_path}")
    else:
        print(f"[warn] 未找到预训练模型 {pretrain_path}，使用随机初始化的编码器")

    if freeze_encoder:
        for p in encoder.parameters():
            p.requires_grad = False
        encoder.eval()
        print("[model] 音频编码器已冻结")

    generator = MotionGenerator(
        embed_dim=embed_dim,
        action_dim=action_dim,
        n_frames=n_frames,
    ).to(device)

    params = [p for p in generator.parameters()]
    if not freeze_encoder:
        params += [p for p in encoder.parameters()]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    model_dir = PROJECT_ROOT / cfg["paths"].get("model_dir", "models")
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = model_dir / "dance_model.pt"

    # ---- 训练 ----
    print(f"[train] epochs={epochs}  batch={batch_size}  lr={lr}  freeze_encoder={freeze_encoder}")
    print(f"[train] n_frames={n_frames}  action_dim={action_dim}  fps={fps}")
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        if not freeze_encoder:
            encoder.train()
        generator.train()

        total_loss = 0.0
        total_cos = 0.0
        n_batches = 0
        t0 = time.time()

        for batch in loader:
            mel = batch["mel"].to(device, non_blocking=True)
            beats = batch["beats"].to(device, non_blocking=True)

            with torch.set_grad_enabled(not freeze_encoder):
                audio_embed = encoder(mel)  # (B, embed_dim)

            action_seq = generator(audio_embed)  # (B, n_frames, action_dim)

            loss, stats = beat_alignment_loss(
                action_seq,
                beats,
                fps=fps,
                sigma=float(dance_cfg.get("sigma", 0.15)),
                energy_weight=float(dance_cfg.get("energy_weight", 1.0)),
                amplitude_weight=float(dance_cfg.get("amplitude_weight", 0.01)),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            total_loss += stats["loss"]
            total_cos += stats["cos_sim"]
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        avg_cos = total_cos / max(n_batches, 1)
        elapsed = time.time() - t0
        print(f"[epoch {epoch}/{epochs}] loss={avg_loss:.4f}  cos_sim={avg_cos:.4f}  time={elapsed:.1f}s")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "generator": generator.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "loss": best_loss,
                },
                ckpt_path,
            )
            print(f"  [save] 最优模型已保存：{ckpt_path}（loss={best_loss:.4f}）")

    print(f"[done] 跳舞训练完成，最优 loss={best_loss:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
