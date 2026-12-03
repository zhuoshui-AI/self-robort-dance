"""对比学习预训练脚本：用 InfoNCE 学音频节奏表征。

用法（项目根目录）：
    python src/contrastive/pretrain.py --config configs/contrastive.yaml
    python src/contrastive/pretrain.py --epochs 10 --batch-size 32 --device cuda

训练目标：让同一首歌的两个增强视图在投影空间靠近，不同歌曲远离。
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

from src.contrastive.augment import MelAugment  # noqa: E402
from src.contrastive.dataset import ContrastiveAudioDataset, collate_variable_mel  # noqa: E402
from src.contrastive.loss import info_nce_loss  # noqa: E402
from src.models.audio_encoder import AudioContrastiveModel  # noqa: E402


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="音频对比学习预训练")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "contrastive.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default=None, help="auto / cpu / cuda")
    parser.add_argument("--subset", type=int, default=None, help="只用前 N 条数据调试")
    args = parser.parse_args()

    cfg = load_config(args.config)
    audio_cfg = cfg["audio"]
    train_cfg = cfg["pretrain"]

    epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 20))
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 32))
    lr = args.lr if args.lr is not None else float(train_cfg.get("lr", 3e-4))
    device = args.device if args.device is not None else train_cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- 数据 ----
    augment = MelAugment()
    dataset = ContrastiveAudioDataset(
        split=audio_cfg.get("split", "train"),
        sample_rate=int(audio_cfg.get("sample_rate", 22050)),
        n_fft=int(audio_cfg.get("n_fft", 2048)),
        hop_length=int(audio_cfg.get("hop_length", 512)),
        n_mels=int(audio_cfg.get("n_mels", 128)),
        max_seconds=float(audio_cfg.get("max_seconds", 15.0)),
        augment=augment,
        subset=args.subset,
    )
    print(f"[data] 对比学习样本数：{len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 4)),
        collate_fn=collate_variable_mel,
        drop_last=True,
        pin_memory=(device == "cuda"),
    )

    # ---- 模型 ----
    model = AudioContrastiveModel(
        n_mels=int(audio_cfg.get("n_mels", 128)),
        embed_dim=int(train_cfg.get("embed_dim", 512)),
        proj_dim=int(train_cfg.get("proj_dim", 128)),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    temp = float(train_cfg.get("temperature", 0.1))

    model_dir = PROJECT_ROOT / cfg["paths"].get("model_dir", "models")
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = model_dir / "audio_contrastive.pt"

    # ---- 训练 ----
    print(f"[train] epochs={epochs}  batch={batch_size}  lr={lr}  device={device}")
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        t0 = time.time()
        for batch in loader:
            view1, view2 = batch
            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)

            _, z1 = model(view1)
            _, z2 = model(view2)
            loss = info_nce_loss(z1, z2, temperature=temp)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg = total_loss / max(n_batches, 1)
        elapsed = time.time() - t0
        print(f"[epoch {epoch}/{epochs}] loss={avg:.4f}  time={elapsed:.1f}s")

        if avg < best_loss:
            best_loss = avg
            torch.save(
                {
                    "encoder": model.encoder.state_dict(),
                    "proj": model.proj.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "loss": best_loss,
                },
                ckpt_path,
            )
            print(f"  [save] 最优模型已保存：{ckpt_path}（loss={best_loss:.4f}）")

    print(f"[done] 对比学习预训练完成，最优 loss={best_loss:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
