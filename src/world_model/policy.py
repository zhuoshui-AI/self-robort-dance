"""舞蹈策略网络：观测到关节动作。

输入 = 归一化状态 + 节拍特征 + 上一步动作；输出 tanh 后的关节指令。
加入上一步动作是为了让策略能学到动作连续性，同时为可微动力学提供更平滑的输入。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DancePolicy(nn.Module):
    def __init__(
        self,
        state_dim: int = 45,
        beat_dim: int = 4,
        action_dim: int = 17,
        hidden: int = 256,
        layers: int = 3,
        action_scale: float = 0.4,
    ):
        super().__init__()
        self.hp = {
            "state_dim": state_dim,
            "beat_dim": beat_dim,
            "action_dim": action_dim,
            "hidden": hidden,
            "layers": layers,
            "action_scale": action_scale,
        }
        self.action_scale = float(action_scale)
        blocks: list[nn.Module] = []
        in_dim = state_dim + beat_dim + action_dim
        for _ in range(layers):
            blocks.append(nn.Linear(in_dim, hidden))
            blocks.append(nn.SiLU())
            in_dim = hidden
        blocks.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*blocks)

    def forward(
        self,
        state_norm: torch.Tensor,
        beat_feat: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([state_norm, beat_feat, prev_action], dim=-1)
        # 缩放到环境的真实动作范围（Humanoid-v5 为 ±0.4），而不是 ±1
        return self.action_scale * torch.tanh(self.net(x))
