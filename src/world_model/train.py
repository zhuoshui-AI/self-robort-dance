"""阶段 1：在真实转移上训练可微分世界模型。

损失沿用 SuperMimic 的做法：从 8 步连续窗口出发，**自回归**地把预测状态
喂回下一步（用记录的动作），对所有步的增量一起算 MSE；另加一项单步损失加快收敛。

用法（项目根目录，先运行 collect.py）：
    python src/world_model/train.py --config configs/world_model.yaml
    python src/world_model/train.py --epochs 50 --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.world_model.buffer import TransitionBuffer  # noqa: E402
from src.world_model.model import WorldModel  # noqa: E402


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def multi_step_loss(
    wm: WorldModel,
    states: torch.Tensor,
    actions: torch.Tensor,
    horizon: int,
    one_step_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (总损失, 平均多步 MSE)。"""
    x = wm.encode(states[:, 0])
    first = wm.predict_delta(x, actions[:, 0])
    one_step = F.mse_loss(first, (states[:, 1] - states[:, 0]) / wm.delta_std)

    total = torch.zeros((), device=states.device)
    for t in range(horizon):
        delta = wm.predict_delta(x, actions[:, t])
        target = (states[:, t + 1] - states[:, t]) / wm.delta_std
        total = total + F.mse_loss(delta, target)
        x = x + delta * wm.delta_scale  # 自回归：预测状态喂回下一步
    multi_objective = total / horizon
    return multi_objective + one_step_weight * one_step, multi_objective.detach()


@torch.no_grad()
def evaluate(wm: WorldModel, states: torch.Tensor, actions: torch.Tensor, horizon: int) -> dict[str, float]:
    wm.eval()
    x = wm.encode(states[:, 0])
    one = F.mse_loss(wm.predict_delta(x, actions[:, 0]), (states[:, 1] - states[:, 0]) / wm.delta_std).item()

    mses, z_err = [], []
    for t in range(horizon):
        delta = wm.predict_delta(x, actions[:, t])
        mses.append(F.mse_loss(delta, (states[:, t + 1] - states[:, t]) / wm.delta_std).item())
        x = x + delta * wm.delta_scale
        pred = wm.decode(x)
        z_err.append((pred[:, 0] - states[:, t + 1, 0]).abs().mean().item())
    wm.train()
    return {
        "one_step": one,
        "multi_step": float(np.mean(mses)),
        f"{horizon}_step": float(mses[-1]),
        "z_mae": float(np.mean(z_err)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="训练可微分世界模型")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "world_model.yaml"))
    parser.add_argument("--data", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg.get("train", {})
    ccfg = cfg.get("collect", {})
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    device = args.device or tcfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data_path = Path(args.data) if args.data else PROJECT_ROOT / ccfg.get("data_path", "data/wm_transitions.npz")
    if not data_path.is_file():
        print(f"找不到转移数据：{data_path}\n请先运行：python src/world_model/collect.py --config {args.config}")
        return 1
    buf = TransitionBuffer.load(data_path)
    print(
        f"[data] episode={buf.num_episodes}  transition={buf.num_transitions}  "
        f"state_dim={buf.state_dim}  action_dim={buf.action_dim}  dt={buf.dt:.4f}s"
    )

    # ---------------- 划分 + 统计量 ----------------
    val_ratio = float(tcfg.get("val_ratio", 0.1))
    perm = rng.permutation(buf.num_episodes)
    n_val = max(1, int(round(buf.num_episodes * val_ratio)))
    val_eps, train_eps = perm[:n_val], perm[n_val:]

    stats = buf.stats(train_eps)
    horizon = int(tcfg.get("horizon", 8))
    batch_size = int(tcfg.get("batch_size", 256))
    val_batches = int(tcfg.get("val_batches", 32))
    val_states, val_actions = buf.sample_windows(rng, batch_size * val_batches, horizon, val_eps)
    val_states_t = torch.from_numpy(val_states).to(device)
    val_actions_t = torch.from_numpy(val_actions).to(device)

    wm = WorldModel(
        state_dim=buf.state_dim,
        action_dim=buf.action_dim,
        hidden=int(tcfg.get("hidden", 512)),
        layers=int(tcfg.get("layers", 3)),
        dropout=float(tcfg.get("dropout", 0.0)),
    ).to(device)
    wm.set_stats(**stats)

    optimizer = torch.optim.AdamW(wm.parameters(), lr=float(tcfg.get("lr", 3e-4)), weight_decay=1e-5)
    epochs = args.epochs if args.epochs is not None else int(tcfg.get("epochs", 30))
    steps_per_epoch = int(tcfg.get("steps_per_epoch", 200))

    model_dir = PROJECT_ROOT / cfg.get("paths", {}).get("model_dir", "models")
    ckpt_path = model_dir / "world_model.pt"
    extra = {"dt": buf.dt, "env_id": cfg.get("env_id", "Humanoid-v5"), "state_dim": buf.state_dim}

    print(f"[train] epochs={epochs}  steps/epoch={steps_per_epoch}  batch={batch_size}  H={horizon}  device={device}")
    best = float("inf")
    for epoch in range(1, epochs + 1):
        wm.train()
        t0 = time.time()
        running = 0.0
        for _ in range(steps_per_epoch):
            states_np, actions_np = buf.sample_windows(rng, batch_size, horizon, train_eps)
            states = torch.from_numpy(states_np).to(device)
            actions = torch.from_numpy(actions_np).to(device)
            loss, _ = multi_step_loss(wm, states, actions, horizon, float(tcfg.get("one_step_weight", 0.5)))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item())

        metrics = evaluate(wm, val_states_t, val_actions_t, horizon)
        print(
            f"[epoch {epoch}/{epochs}] train={running / steps_per_epoch:.5f}  "
            f"val_1step={metrics['one_step']:.5f}  val_{horizon}step={metrics['multi_step']:.5f}  "
            f"z_mae={metrics['z_mae']:.4f}m  time={time.time() - t0:.1f}s"
        )

        if metrics["multi_step"] < best:
            best = metrics["multi_step"]
            wm.save(ckpt_path, extra=extra)
            print(f"  [save] 最优世界模型：{ckpt_path}（val_{horizon}step={best:.5f}）")

    wm.save(ckpt_path, extra=extra)
    print(f"[done] 世界模型训练完成，最优 val_{horizon}step={best:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
