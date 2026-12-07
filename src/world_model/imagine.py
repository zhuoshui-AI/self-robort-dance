"""想象 rollout：在世界模型里 BPTT，用「卡拍 + 站立稳定」奖励训练策略。

奖励全部由预测状态解析计算（无需 reward head）：
    r_beat   = beat_weight * energy * beat_window  只在窄窗口拍点附近奖励发力
    r_upright= upright_weight * (1 - 2(x² + y²))
    r_height = height_weight * exp(-((z - z*) / σ)²)
    r_alive  = alive_weight * alive                alive = clamp(min(z-1, 2-z)/M, 0, 1)
    r_fall   = -fall_penalty * (1 - alive)²       临近边界时更强惩罚
    r_reg    = -控制代价 - 小权重动作平滑 - 根节点速度

与旧版的关键差异：
    1. energy 不再 clamp 饱和，改用高 energy_scale 让 RMS≈5 映射到 ~0.5，保留"更用力=更多分"梯度
    2. beat 窗口从 cos² 半波改成窄高斯 / cos⁸ 幂次，只在拍点附近 ±0.065 phase 有奖励
    3. smooth_weight 从 0.5 降到 0.05，不再把「拍间收力→拍点爆发」这种节律动作当作抖动重罚
    4. alive 从 sigmoid(margin/0.03) 改成线性 clamp(margin/0.4, 0, 1)，全段有梯度、不在 z=1.03~1.97 饱和
    5. 想象 rollout 里加硬终止：margin < 0.1 时 survival 直接置 0，避免世界模型乐观偏差被策略利用
"""

from __future__ import annotations

import math

import torch

from .model import SLICE_JOINT_VEL, SLICE_QUAT, SLICE_ROOT_VEL, SLICE_Z, WorldModel
from .policy import DancePolicy


def sample_beat_features(
    batch_size: int,
    horizon: int,
    dt: float,
    bpms: list[float],
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """每条 rollout 随机一个 BPM 与初始相位，返回 (B, H, 4) 节拍特征。"""
    device = torch.device(device)
    bpms_t = torch.as_tensor(bpms, dtype=torch.float32, device=device)
    idx = torch.randint(0, len(bpms), (batch_size,), device=device, generator=generator)
    interval = 60.0 / bpms_t[idx]                              # (B,)
    phase0 = torch.rand(batch_size, device=device, generator=generator)

    steps = torch.arange(horizon, device=device, dtype=torch.float32)
    phi = torch.remainder(phase0[:, None] + steps[None, :] * dt / interval[:, None], 1.0)
    angle = 2.0 * math.pi * phi
    return torch.stack(
        [
            torch.sin(angle),
            torch.cos(angle),
            interval[:, None].expand(-1, horizon),
            (1.0 - phi) * interval[:, None],
        ],
        dim=-1,
    )


def _beat_window(beat_feat: torch.Tensor, power: int = 8) -> torch.Tensor:
    """窄拍点窗口：cos(2πφ)^power 的正半部分，power 越大窗口越窄。

    beat_feat[:, 1] = cos(2πφ)；clamp(0,1)^8 → 半功率宽度 ~±0.065 phase（≈±24°）。
    旧版 power=2 时半功率宽度 ~±0.125 phase（≈±45°），窗口减半。
    """
    cos_val = beat_feat[:, 1].clamp(0.0, 1.0)
    return cos_val.pow(power)


def dance_reward(
    state: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    beat_feat: torch.Tensor,
    cfg: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (每步奖励, 存活因子 alive∈[0,1])。state 为物理状态，形状 (B, 45)。"""
    z = state[:, SLICE_Z].squeeze(-1)
    quat = state[:, SLICE_QUAT]
    qx, qy = quat[:, 1], quat[:, 2]
    upright = (1.0 - 2.0 * (qx.pow(2) + qy.pow(2))).clamp(-1.0, 1.0)

    joint_vel = state[:, SLICE_JOINT_VEL]
    # 不再 clamp 饱和：用较高 energy_scale 让正常 RMS≈5 映射到 ~0.5，保留单调梯度
    energy = torch.sqrt(joint_vel.pow(2).mean(dim=-1) + 1e-8) / float(cfg.get("energy_scale", 10.0))

    beat_power = int(cfg.get("beat_power", 8))
    beat = _beat_window(beat_feat, beat_power)

    height_term = torch.exp(
        -((z - float(cfg.get("height_target", 1.4))) / float(cfg.get("height_sigma", 0.25))).pow(2)
    )
    # 线性不饱和 alive：margin 每减少 0.4，alive 线性降到 0；比 sigmoid 版更早给梯度
    margin = torch.minimum(z - 1.0, 2.0 - z)
    margin_scale = float(cfg.get("margin_scale", 0.4))
    alive = (margin / margin_scale).clamp(0.0, 1.0)

    # Beat sync：能量集中在窄拍点窗口；无 clamp 饱和，更大动作在拍点拿更多分
    beat_weight = float(cfg.get("beat_weight", 2.5))
    reward = beat_weight * beat * energy
    reward = reward + float(cfg.get("upright_weight", 0.5)) * upright
    reward = reward + float(cfg.get("height_weight", 0.3)) * height_term
    reward = reward + float(cfg.get("alive_weight", 2.0)) * alive
    # 临近边界时更强惩罚（(1-alive)^2 让边界附近惩罚陡增）
    reward = reward - float(cfg.get("fall_penalty", 10.0)) * (1.0 - alive).pow(2)
    reward = reward - float(cfg.get("ctrl_weight", 0.1)) * action.pow(2).mean(dim=-1)
    # smooth 降权，避免把节律收/放动作当作抖动惩罚
    reward = reward - float(cfg.get("smooth_weight", 0.05)) * (action - prev_action).pow(2).mean(dim=-1)
    reward = reward - float(cfg.get("root_vel_weight", 0.05)) * state[:, SLICE_ROOT_VEL].pow(2).mean(dim=-1)
    return reward, alive


def imagined_rollout(
    wm: WorldModel,
    policy: DancePolicy,
    start_state: torch.Tensor,
    beat_feats: torch.Tensor,
    gamma: float = 0.99,
    state_noise: float = 0.0,
    reward_cfg: dict | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """在世界模型里展开 H 步，返回每条 rollout 的折扣回报与统计量。"""
    reward_cfg = reward_cfg or {}
    batch, horizon, _ = beat_feats.shape
    device = start_state.device

    state = start_state
    prev_action = torch.zeros(batch, wm.action_dim, device=device)
    survival = torch.ones(batch, device=device)
    total = torch.zeros(batch, device=device)
    discount = 1.0

    energy_sum = torch.zeros((), device=device)
    upright_sum = torch.zeros((), device=device)
    alive_sum = torch.zeros((), device=device)

    hard_margin = float(reward_cfg.get("hard_margin", 0.1))   # margin < 0.1 视为摔倒，硬终止

    for t in range(horizon):
        x = wm.encode(state)
        if state_noise > 0:
            x = x + torch.randn(x.shape, device=device, generator=generator) * state_noise

        action = policy(x, beat_feats[:, t], prev_action)
        next_state = wm.decode(wm.step_norm(x, action))
        reward, alive = dance_reward(next_state, action, prev_action, beat_feats[:, t], reward_cfg)

        # 软存活（保留 alive 梯度）
        total = total + discount * survival * reward
        survival = survival * alive

        # 硬终止：非常接近边界时 survival 直接归零，后续所有步不再累计奖励
        z = next_state[:, SLICE_Z].squeeze(-1)
        margin = torch.minimum(z - 1.0, 2.0 - z)
        hard_alive = (margin > hard_margin).float()
        survival = survival * hard_alive

        discount *= gamma

        quat = next_state[:, SLICE_QUAT]
        upright_sum = upright_sum + (1.0 - 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))).mean()
        # energy 统计：打印原始关节角速度 RMS（未除 energy_scale），与评估脚本口径一致
        energy_sum = energy_sum + next_state[:, SLICE_JOINT_VEL].pow(2).mean().sqrt()
        alive_sum = alive_sum + alive.mean()

        state, prev_action = next_state, action

    stats = {
        "return": float(total.mean().item()),
        "survival": float(survival.mean().item()),
        "energy": float((energy_sum / horizon).item()),
        "upright": float((upright_sum / horizon).item()),
        "alive": float((alive_sum / horizon).item()),
    }
    return total, stats
