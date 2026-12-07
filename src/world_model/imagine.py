"""想象 rollout：在世界模型里 BPTT，用「卡拍 + 站立稳定」奖励训练策略。

奖励全部由预测状态解析计算（无需 reward head）：
    r_beat   = beat_weight * max(cos(2πφ), 0) * energy  只在拍点附近奖励发力
    r_upright= 1 - 2(x² + y²)                          躯干越竖直越好
    r_height = exp(-((z - z*) / σ)²)                   保持站立高度
    r_alive  = sigmoid(min(z-1, 2-z) / 0.03)           远离官方终止边界
    r_fall   = -fall_penalty * (1 - r_alive)           接近摔倒边界时明确惩罚
    r_reg    = -控制代价 - 动作平滑 - 根节点速度
其中 energy 取预测状态下 17 个关节角速度的 RMS（归一化后截断到 [0, 1]）。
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


def dance_reward(
    state: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    beat_feat: torch.Tensor,
    cfg: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (每步奖励, 存活因子)。state 为物理状态，形状 (B, 45)。"""
    z = state[:, SLICE_Z].squeeze(-1)
    quat = state[:, SLICE_QUAT]
    qx, qy = quat[:, 1], quat[:, 2]
    upright = (1.0 - 2.0 * (qx.pow(2) + qy.pow(2))).clamp(-1.0, 1.0)

    joint_vel = state[:, SLICE_JOINT_VEL]
    energy = torch.sqrt(joint_vel.pow(2).mean(dim=-1) + 1e-8) / float(cfg.get("energy_scale", 3.0))
    energy = energy.clamp(0.0, 1.0)

    # 只在拍点附近奖励发力：反拍阶段不奖励也不惩罚，避免为了加分而整段乱挥
    beat = beat_feat[:, 1].clamp(0.0, 1.0)
    height_term = torch.exp(
        -((z - float(cfg.get("height_target", 1.4))) / float(cfg.get("height_sigma", 0.25))).pow(2)
    )
    margin = torch.minimum(z - 1.0, 2.0 - z)
    alive = torch.sigmoid(margin / 0.03)

    reward = float(cfg.get("beat_weight", 1.5)) * (beat + float(cfg.get("motion_bonus", 0.0))) * energy
    reward = reward + float(cfg.get("upright_weight", 1.0)) * upright
    reward = reward + float(cfg.get("height_weight", 1.0)) * height_term
    reward = reward + float(cfg.get("alive_weight", 2.0)) * alive
    reward = reward - float(cfg.get("fall_penalty", 5.0)) * (1.0 - alive)
    reward = reward - float(cfg.get("ctrl_weight", 0.1)) * action.pow(2).mean(dim=-1)
    reward = reward - float(cfg.get("smooth_weight", 0.5)) * (action - prev_action).pow(2).mean(dim=-1)
    reward = reward - float(cfg.get("root_vel_weight", 0.1)) * state[:, SLICE_ROOT_VEL].pow(2).mean(dim=-1)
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

    for t in range(horizon):
        x = wm.encode(state)
        if state_noise > 0:
            x = x + torch.randn(x.shape, device=device, generator=generator) * state_noise

        action = policy(x, beat_feats[:, t], prev_action)
        next_state = wm.decode(wm.step_norm(x, action))
        reward, alive = dance_reward(next_state, action, prev_action, beat_feats[:, t], reward_cfg)

        total = total + discount * survival * reward
        survival = survival * alive
        discount *= gamma

        quat = next_state[:, SLICE_QUAT]
        upright_sum = upright_sum + (1.0 - 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))).mean()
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
