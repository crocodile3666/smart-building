"""Hierarchical Lookahead RL policy on top of SmartMPCPolicy v8.0.

Contains:
- HierarchicalLookaheadNet (PyTorch actor-critic, zero-init actor output heads)
- decode_hl_action (shared raw -> physical HL override mapping)
- HierarchicalMPCPolicy (pure-NumPy runtime wrapper with zero PyTorch dependency)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tools.smart_mpc import SmartMPCPolicy
except ImportError:
    from smart_mpc import SmartMPCPolicy

AHU_DIM = 24
PLANT_DIM = 14
CRITIC_DIM = AHU_DIM * 2 + PLANT_DIM  # 62


def decode_hl_action(raw_ahu: np.ndarray, raw_plant: np.ndarray) -> dict[str, Any]:
    """Map raw unbounded actor outputs (K, 4) [or legacy (K, 3)] and (1,) to bounded overrides."""
    raw_ahu = np.asarray(raw_ahu, dtype=np.float64)
    raw_plant = np.asarray(raw_plant, dtype=np.float64).ravel()

    u_dt = np.tanh(raw_ahu[:, 0]) if raw_ahu.size else np.zeros(0, dtype=np.float64)
    u_pre = np.tanh(raw_ahu[:, 1]) if raw_ahu.size else np.zeros(0, dtype=np.float64)
    u_econ = np.tanh(raw_ahu[:, 2]) if raw_ahu.size else np.zeros(0, dtype=np.float64)
    if raw_ahu.ndim == 2 and raw_ahu.shape[1] >= 4:
        u_cw = np.tanh(raw_ahu[:, 3])
        ahu_comf_mult = np.exp(1.2 * u_cw)
    else:
        ahu_comf_mult = np.ones_like(u_dt)

    ahu_dt_shift = 1.5 * u_dt
    ahu_pre_bias = np.where(u_pre < 0.0, 4.5 * u_pre, 1.5 * u_pre)
    ahu_econ_bias = 1.0 * u_econ
    plant_water_bias = float(np.tanh(raw_plant[0])) if raw_plant.size else 0.0

    return {
        "ahu_dt_shift": ahu_dt_shift,
        "ahu_pre_bias": ahu_pre_bias,
        "ahu_econ_bias": ahu_econ_bias,
        "ahu_comf_mult": ahu_comf_mult,
        "plant_water_bias": plant_water_bias,
    }


def _mlp_numpy(x: np.ndarray, w0: np.ndarray, b0: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    h0 = np.tanh(x @ w0.T + b0)
    h1 = np.tanh(h0 @ w1.T + b1)
    return h1 @ w2.T + b2


class HierarchicalMPCPolicy:
    """Pure-NumPy hierarchical controller: macro-step MLP -> SmartMPCPolicy v8.0."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec=None,
        weights_path: str | Path | None = None,
        macro_steps: int = 6,
    ) -> None:
        self.mpc = SmartMPCPolicy(building_meta_data, action_spec)
        self.macro_steps = max(int(macro_steps), 1)
        self._weights: dict[str, np.ndarray] | None = None
        if weights_path is not None:
            data = np.load(str(weights_path))
            self._weights = {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
        self._step_idx = 0
        self._cur_hl_action: dict[str, Any] | None = None

    def reset(self) -> None:
        self.mpc.reset()
        self._step_idx = 0
        self._cur_hl_action = None

    def _infer_hl(self, obs: np.ndarray, ch: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if self._weights is None:
            return None
        x_ahu, x_plant = self.mpc.get_hl_features(obs, ch=ch)
        w = self._weights
        raw_ahu = _mlp_numpy(
            x_ahu.astype(np.float64),
            w["ahu_w0"], w["ahu_b0"],
            w["ahu_w1"], w["ahu_b1"],
            w["ahu_w2"], w["ahu_b2"],
        )
        raw_plant = _mlp_numpy(
            x_plant.astype(np.float64)[None, :],
            w["plant_w0"], w["plant_b0"],
            w["plant_w1"], w["plant_b1"],
            w["plant_w2"], w["plant_b2"],
        )[0]
        return decode_hl_action(raw_ahu, raw_plant)

    def get_action(self, obs) -> dict[str, np.ndarray]:
        obs_arr = np.asarray(obs, dtype=np.float64).ravel()
        ch = None
        if (self._step_idx % self.macro_steps) == 0:
            ch = self.mpc.fs.sample(obs_arr)
            self._cur_hl_action = self._infer_hl(obs_arr, ch=ch)
        self._step_idx += 1
        return self.mpc.get_action(obs_arr, hl_action=self._cur_hl_action, ch=ch)


def build_torch_net():
    """Import torch lazily and return HierarchicalLookaheadNet class."""
    import torch
    import torch.nn as nn

    def _make_mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
        net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        return net

    class HierarchicalLookaheadNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ahu_net = _make_mlp(AHU_DIM, 64, 4)
            self.plant_net = _make_mlp(PLANT_DIM, 48, 1)
            self.critic = nn.Sequential(
                nn.Linear(CRITIC_DIM, 96),
                nn.Tanh(),
                nn.Linear(96, 96),
                nn.Tanh(),
                nn.Linear(96, 1),
            )
            self.ahu_log_std = nn.Parameter(torch.full((4,), -0.50))
            self.plant_log_std = nn.Parameter(torch.full((1,), -0.50))

        def actor_forward(self, x_ahu: torch.Tensor, x_plant: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.ahu_net(x_ahu), self.plant_net(x_plant)

        def critic_forward(self, summ: torch.Tensor) -> torch.Tensor:
            return self.critic(summ).squeeze(-1)

        @staticmethod
        def build_summary(x_ahu: torch.Tensor, x_plant: torch.Tensor) -> torch.Tensor:
            # x_ahu: (K, 24), x_plant: (14,)
            m_ahu = x_ahu.mean(dim=0)
            mx_ahu = x_ahu.max(dim=0).values
            return torch.cat([m_ahu, mx_ahu, x_plant], dim=-1)

        def clamped_stds(self) -> tuple[torch.Tensor, torch.Tensor]:
            sa = torch.exp(torch.clamp(self.ahu_log_std, -2.0, 0.2))
            sp = torch.exp(torch.clamp(self.plant_log_std, -2.0, 0.2))
            return sa, sp

        @torch.no_grad()
        def act_single(
            self, x_ahu_np: np.ndarray, x_plant_np: np.ndarray, deterministic: bool = False
        ) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
            xa = torch.from_numpy(x_ahu_np).float()
            xp = torch.from_numpy(x_plant_np).float()
            mu_a, mu_p = self.actor_forward(xa, xp)
            summ = self.build_summary(xa, xp)
            val = float(self.critic_forward(summ).item())

            if deterministic:
                raw_a = mu_a
                raw_p = mu_p
                logp = 0.0
            else:
                sa, sp = self.clamped_stds()
                raw_a = mu_a + sa * torch.randn_like(mu_a)
                raw_p = mu_p + sp * torch.randn_like(mu_p)
                lp_a = -0.5 * (((raw_a - mu_a) / sa) ** 2 + 2.0 * torch.log(sa) + math.log(2.0 * math.pi))
                lp_p = -0.5 * (((raw_p - mu_p) / sp) ** 2 + 2.0 * torch.log(sp) + math.log(2.0 * math.pi))
                logp = float(lp_a.sum().item() + lp_p.sum().item())

            return (
                raw_a.cpu().numpy(),
                raw_p.cpu().numpy(),
                logp,
                val,
                summ.cpu().numpy(),
            )

        def eval_batch(
            self,
            xa_flat: torch.Tensor,
            xp_batch: torch.Tensor,
            summ_batch: torch.Tensor,
            env_idx_flat: torch.Tensor,
            raw_a_flat: torch.Tensor,
            raw_p_batch: torch.Tensor,
            n_envs: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mu_a = self.ahu_net(xa_flat)
            mu_p = self.plant_net(xp_batch)
            sa, sp = self.clamped_stds()

            lp_a = -0.5 * (((raw_a_flat - mu_a) / sa) ** 2 + 2.0 * torch.log(sa) + math.log(2.0 * math.pi))
            lp_a_sum = lp_a.sum(dim=-1)
            lp_env = torch.zeros(n_envs, dtype=torch.float32, device=xa_flat.device)
            lp_env.index_add_(0, env_idx_flat, lp_a_sum)

            lp_p = -0.5 * (((raw_p_batch - mu_p) / sp) ** 2 + 2.0 * torch.log(sp) + math.log(2.0 * math.pi))
            lp_total = lp_env + lp_p.sum(dim=-1)

            ent_a_elem = (0.5 * (1.0 + math.log(2.0 * math.pi)) + torch.log(sa)).sum()
            ent_p_elem = (0.5 * (1.0 + math.log(2.0 * math.pi)) + torch.log(sp)).sum()
            # Count AHUs per env for mean entropy
            ones = torch.ones(xa_flat.size(0), dtype=torch.float32, device=xa_flat.device)
            k_per_env = torch.zeros(n_envs, dtype=torch.float32, device=xa_flat.device)
            k_per_env.index_add_(0, env_idx_flat, ones)
            entropy = (k_per_env * ent_a_elem + ent_p_elem).mean()

            vals = self.critic_forward(summ_batch)
            anchor_pen = (mu_a ** 2).mean() + (mu_p ** 2).mean()
            return lp_total, vals, entropy, anchor_pen

        def export_numpy(self, path: str | Path) -> None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                str(path),
                ahu_w0=self.ahu_net[0].weight.detach().cpu().numpy(),
                ahu_b0=self.ahu_net[0].bias.detach().cpu().numpy(),
                ahu_w1=self.ahu_net[2].weight.detach().cpu().numpy(),
                ahu_b1=self.ahu_net[2].bias.detach().cpu().numpy(),
                ahu_w2=self.ahu_net[4].weight.detach().cpu().numpy(),
                ahu_b2=self.ahu_net[4].bias.detach().cpu().numpy(),
                plant_w0=self.plant_net[0].weight.detach().cpu().numpy(),
                plant_b0=self.plant_net[0].bias.detach().cpu().numpy(),
                plant_w1=self.plant_net[2].weight.detach().cpu().numpy(),
                plant_b1=self.plant_net[2].bias.detach().cpu().numpy(),
                plant_w2=self.plant_net[4].weight.detach().cpu().numpy(),
                plant_b2=self.plant_net[4].bias.detach().cpu().numpy(),
            )

    return HierarchicalLookaheadNet
