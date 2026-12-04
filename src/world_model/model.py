"""可微分世界模型：学习 s_{t+1} = f(s_t, a_t)。

与 SuperMimic 的 dynamics 网络对应（MLP），但做了两点简化：
    1. 只学动力学，不学 reward / termination head；
       跳舞奖励与存活判定都由预测状态**解析计算**，无需额外拟合。
    2. 状态取 Humanoid-v5 观测的前 45 维（= qpos[2:] + qvel），
       去掉接触力等高频抖动分量，短时域预测更稳定。

全部计算在「归一化状态空间」中进行：
    x = (s - s_mean) / s_std
    u = a / a_std
    增量目标 d = (s' - s) / delta_std
网络预测 d，rollout 时 x' = x + d * (delta_std / s_std)。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

# Humanoid-v5 观测布局（前 45 维）
STATE_DIM = 45
ACTION_DIM = 17
SLICE_Z = slice(0, 1)          # qpos[2] 躯干高度
SLICE_QUAT = slice(1, 5)       # 根节点四元数 (w, x, y, z)
SLICE_JOINT_POS = slice(5, 22)  # 17 个关节角
SLICE_ROOT_VEL = slice(22, 25)  # 根节点线速度
SLICE_JOINT_VEL = slice(28, 45)  # 17 个关节角速度


class DynamicsMLP(nn.Module):
    """MLP：输入 (归一化状态, 归一化动作)，输出归一化状态增量。"""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden: int = 512,
        layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        blocks: list[nn.Module] = []
        in_dim = state_dim + action_dim
        for _ in range(layers):
            blocks.append(nn.Linear(in_dim, hidden))
            blocks.append(nn.SiLU())
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            in_dim = hidden
        head = nn.Linear(in_dim, state_dim)
        # 输出层零初始化：一开始预测「状态不变」，训练更稳
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        blocks.append(head)
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, u], dim=-1))


class WorldModel(nn.Module):
    """动力学网络 + 状态/动作/增量的归一化统计量。"""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden: int = 512,
        layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hp = {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "hidden": hidden,
            "layers": layers,
            "dropout": dropout,
        }
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.dynamics = DynamicsMLP(state_dim, action_dim, hidden, layers, dropout)
        # 归一化统计量作为 buffer，随 state_dict 一起保存
        self.register_buffer("s_mean", torch.zeros(state_dim))
        self.register_buffer("s_std", torch.ones(state_dim))
        self.register_buffer("a_std", torch.ones(action_dim))
        self.register_buffer("delta_std", torch.ones(state_dim))

    # ---------- 归一化 ----------
    def set_stats(
        self,
        s_mean: torch.Tensor,
        s_std: torch.Tensor,
        a_std: torch.Tensor,
        delta_std: torch.Tensor,
    ) -> None:
        with torch.no_grad():
            self.s_mean.copy_(torch.as_tensor(s_mean, dtype=torch.float32))
            self.s_std.copy_(torch.as_tensor(s_std, dtype=torch.float32))
            self.a_std.copy_(torch.as_tensor(a_std, dtype=torch.float32))
            self.delta_std.copy_(torch.as_tensor(delta_std, dtype=torch.float32))

    @property
    def delta_scale(self) -> torch.Tensor:
        """归一化增量 -> 归一化状态的换算系数。"""
        return self.delta_std / self.s_std

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return (s - self.s_mean) / self.s_std

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.s_std + self.s_mean

    # ---------- 预测 ----------
    def predict_delta(self, x: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """x 为归一化状态，action 为物理动作（[-1, 1]）。"""
        return self.dynamics(x, action / self.a_std)

    def step_norm(self, x: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return x + self.predict_delta(x, action) * self.delta_scale

    def forward(self, s: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """物理状态 -> 预测的下一物理状态（可微）。"""
        return self.decode(self.step_norm(self.encode(s), action))

    # ---------- 存取 ----------
    def save(self, path: str | Path, extra: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.state_dict(), "hp": self.hp, "extra": extra or {}}, path)
        return path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> tuple["WorldModel", dict]:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = cls(**ckpt["hp"])
        model.load_state_dict(ckpt["model"])
        model.to(device)
        model.eval()
        return model, dict(ckpt.get("extra", {}))
