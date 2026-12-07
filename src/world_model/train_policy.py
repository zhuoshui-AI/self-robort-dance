"""阶段 2：在世界模型里做 32 步想象 rollout，BPTT 训练舞蹈策略。

严格按「先训练环境模型，再据此完成动作」的两段式流程：
    - 世界模型参数冻结（但保留对状态/动作输入的梯度）
    - 每条 rollout 从回放缓冲的真实状态出发
    - 奖励是纯节拍奖励：拍点处关节运动能量大 + 站立稳定，无参考轨迹

用法（项目根目录，先完成阶段 1）：
    python src/world_model/train_policy.py --config configs/dance_wm.yaml
    python src/world_model/train_policy.py --iters 3000 --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.world_model.buffer import TransitionBuffer  # noqa: E402
from src.world_model.imagine import imagined_rollout, sample_beat_features  # noqa: E402
from src.world_model.model import WorldModel  # noqa: E402
from src.world_model.policy import DancePolicy  # noqa: E402


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="在世界模型内训练节拍舞蹈策略")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "dance_wm.yaml"))
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg.get("train", {})
    pcfg = cfg.get("policy", {})
    rcfg = cfg.get("reward", {})
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    device = args.device or tcfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)

    # ---------------- 加载世界模型与回放缓冲 ----------------
    wm_path = Path(cfg["world_model"])
    if not wm_path.is_absolute():
        wm_path = PROJECT_ROOT / wm_path
    if not wm_path.is_file():
        print(f"找不到世界模型：{wm_path}\n请先运行：python src/world_model/train.py")
        return 1
    wm, extra = WorldModel.load(wm_path, device=device)
    wm.requires_grad_(False)
    wm.eval()

    buffer_path = Path(cfg["buffer"])
    if not buffer_path.is_absolute():
        buffer_path = PROJECT_ROOT / buffer_path
    if not buffer_path.is_file():
        print(f"找不到回放缓冲：{buffer_path}\n请先运行：python src/world_model/collect.py")
        return 1
    buf = TransitionBuffer.load(buffer_path)
    dt = float(extra.get("dt", buf.dt))

    # ---------------- 策略 ----------------
    policy = DancePolicy(
        state_dim=buf.state_dim,
        action_dim=buf.action_dim,
        hidden=int(pcfg.get("hidden", 256)),
        layers=int(pcfg.get("layers", 3)),
        action_scale=float(pcfg.get("action_scale", 0.4)),
    ).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=float(tcfg.get("lr", 3e-4)), weight_decay=1e-5)

    iters = args.iters if args.iters is not None else int(tcfg.get("iters", 5000))
    batch = int(tcfg.get("batch_size", 64))
    horizon = int(tcfg.get("horizon", 32))
    gamma = float(tcfg.get("gamma", 0.99))
    state_noise = float(tcfg.get("state_noise", 0.01))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    log_every = int(tcfg.get("log_every", 50))
    bpms = [float(b) for b in cfg.get("beats", {}).get("bpms", [120.0])]

    gen = torch.Generator(device=torch_device)
    gen.manual_seed(seed)

    model_dir = PROJECT_ROOT / cfg.get("paths", {}).get("model_dir", "models")
    final_path = model_dir / "dance_wm_policy.pt"
    best_path = model_dir / "dance_wm_policy_best.pt"

    print(f"[train] wm={wm_path.name}  iters={iters}  batch={batch}  H={horizon}  gamma={gamma}  dt={dt:.4f}s")
    print(f"[train] 动作范围=±{policy.action_scale:.2f}  通道频率≈{1.0 / dt:.1f}Hz，想象时长≈{horizon * dt:.2f}s  device={device}")

    history: list[dict[str, float]] = []
    best_return = -float("inf")
    best_iter = 0
    t0 = time.time()

    # best ckpt 需要单独保存，避免结尾无条件覆盖
    best_state: dict | None = None

    for it in range(1, iters + 1):
        starts = torch.from_numpy(buf.sample_states(rng, batch)).to(device)
        beat_feats = sample_beat_features(batch, horizon, dt, bpms, device, generator=gen)

        total, stats = imagined_rollout(
            wm, policy, starts, beat_feats,
            gamma=gamma, state_noise=state_noise, reward_cfg=rcfg, generator=gen,
        )
        loss = -total.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        optimizer.step()

        history.append(stats)
        if it % log_every == 0:
            window = history[-log_every:]
            mean = {k: float(np.mean([h[k] for h in window])) for k in window[0]}
            print(
                f"[iter {it}/{iters}] return={mean['return']:.3f}  survival={mean['survival']:.3f}  "
                f"energy={mean['energy']:.2f}  upright={mean['upright']:.3f}  alive={mean['alive']:.3f}  "
                f"time={time.time() - t0:.0f}s"
            )
            if mean["return"] > best_return:
                best_return = mean["return"]
                best_iter = it
                best_state = {
                    "policy": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                    "policy_hp": policy.hp,
                    "world_model": str(wm_path),
                    "dt": dt,
                    "config": cfg,
                    "iter": it,
                    "return": best_return,
                }

    # 保存 best checkpoint（训练中曾出现的最优）
    model_dir.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        torch.save(best_state, best_path)
    # 保存最终 checkpoint（训练结束时的参数）
    final_state = {
        "policy": policy.state_dict(),
        "policy_hp": policy.hp,
        "world_model": str(wm_path),
        "dt": dt,
        "config": cfg,
        "iter": iters,
        "return": best_return,
    }
    torch.save(final_state, final_path)
    if best_state is not None and best_iter == iters:
        print(f"[done] 策略训练完成，最优=最终 iter={best_iter} return={best_return:.3f}")
    else:
        print(
            f"[done] 策略训练完成，最优想象回报={best_return:.3f}（iter {best_iter}）"
            f"  best={best_path}  final={final_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
