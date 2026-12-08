"""Residual policy on top of a hand-written rule base.

Three variants are selectable, because the first residual-PPO run lost to its rule
base and the loss was traced to the action space rather than to the optimiser:

``free`` (default)
    The zone head emits (damper, reheat) residuals; the AHU head emits (supply
    temperature, static pressure, recirculation); the plant head emits (water
    temperature, pump dP).

``mask_rule_channels=True`` (experiment A)
    The supply-air-temperature and supply-water-temperature residuals are held at
    zero. The ``boost_cold`` base already pins both to their maximum in cold
    weather, so a residual there can only push them back down -- which is what the
    first run learned to do, costing 9.6% on a fairbanks winter.

``zone_mode="band"`` (experiment B)
    The zone head emits a single gain scalar per zone instead of two independent
    actuator residuals. The actuator commands are derived by feedback on the
    distance to the band centre: a cold zone gets more reheat *and* more damper
    opening (so the box is not starved of airflow), a hot zone gets more damper.
    One learned dimension replaces two, and the residual grows exactly where the
    zone is off target.

Architecture, following the shape that worked publicly:

    rule base  (PIDWaterResetPolicy / ColdBoostRule / SmartRulePolicy)  ->  action
            +
    three small nets, weights shared per entity type
            =
    continuous : clip(base + scale * tanh(u), -1, 1)
    discrete   : Bernoulli(sigmoid(prior + delta)),  prior = +/-3 from the base

Every head's last layer is zero-initialised, so at step 0 ``delta == 0`` and the
deterministic policy reproduces the rule base exactly. That is the point: an
untrained policy is a working controller, so training can only move it away from
one. There is no "training collapsed and the agent does nothing" failure mode.

The value head and the optional next-summary predictor (experiment C) share one
``summary_trunk``, so the auxiliary dynamics loss actually shapes the value
representation instead of training a disconnected network.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tools.features import FeatureSpec, RunningNorm
except ImportError:
    from features import FeatureSpec, RunningNorm

# Residual scale per entity head.
ZONE_SCALE = 0.6
AHU_SCALE = 0.4
PLANT_SCALE = 0.3

# Prior logit magnitude for the on/off heads: sigmoid(3) = 0.953, so an untrained
# policy follows the base schedule 95% of the time.
DISCRETE_PRIOR = 3.0

# Scales the net's raw output before it is added to the prior. Without this the
# network would have to emit |delta| > 3.0 just to flip one command, which a
# tanh-trunked net at lr 3e-4 effectively cannot do; with it, |delta| ~ 1.5 is
# enough, and init (delta = 0) still reproduces the base exactly.
DISCRETE_DELTA_SCALE = 2.0

# Bounds on the learned exploration scale. An unbounded log-std receives only the
# entropy gradient on masked/rarely-used dimensions and drifts without limit.
LOG_STD_MIN = -4.0
LOG_STD_MAX = 0.5


def _mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Module:
    net = nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class ResidualNets(nn.Module):
    """Shared per-entity-type encoders plus a value head on the fixed summary."""

    def __init__(self, zone_dim: int, ahu_dim: int, plant_dim: int,
                 summary_dim: int, hidden: int = 128,
                 predict_summary: bool = False,
                 predict_zone_dynamics: bool = False) -> None:
        super().__init__()
        self.zone_trunk = nn.Sequential(
            nn.Linear(zone_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.zone_head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.zone_head.weight)
        nn.init.zeros_(self.zone_head.bias)

        self.predict_zone_dynamics = predict_zone_dynamics
        if predict_zone_dynamics:
            self.zone_dyn_head = nn.Sequential(
                nn.Linear(hidden + 3, hidden), nn.Tanh(),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(self.zone_dyn_head[-1].weight)
            nn.init.zeros_(self.zone_dyn_head[-1].bias)

        # 3 continuous + 1 run logit
        self.ahu = _mlp(ahu_dim, 4, hidden)
        # 2 continuous + 1 pump run logit
        self.plant = _mlp(plant_dim, 3, hidden)
        # Trunk shared by the value head and the dynamics-prediction head.
        self.summary_trunk = nn.Sequential(
            nn.Linear(summary_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.value_head = nn.Linear(hidden, 1)
        self.log_std_zone = nn.Parameter(torch.full((2,), -1.0))
        self.log_std_ahu = nn.Parameter(torch.full((3,), -1.0))
        self.log_std_plant = nn.Parameter(torch.full((2,), -1.0))
        # Experiment C: an auxiliary head that predicts the NEXT summary. It gives
        # the trunk a reason to model dynamics, which the value head alone does
        # not, since V(s) only has to rank states.
        self.predict_summary = predict_summary
        if predict_summary:
            self.predict_head = nn.Linear(hidden, summary_dim)
            nn.init.zeros_(self.predict_head.weight)
            nn.init.zeros_(self.predict_head.bias)

    def zone_out(self, fz: torch.Tensor) -> torch.Tensor:
        """Zone residual logits (Z, 2) from zone features."""
        return self.zone_head(self.zone_trunk(fz))

    def predict_zone_dt(self, fz: torch.Tensor, z_act: torch.Tensor) -> torch.Tensor:
        """Action-conditioned 1-step zone dT prediction in Kelvin."""
        if not self.predict_zone_dynamics:
            raise RuntimeError("nets were built with predict_zone_dynamics=False")
        emb = self.zone_trunk(fz)
        return self.zone_dyn_head(torch.cat([emb, z_act], dim=-1)).squeeze(-1)

    def value_of(self, summ: torch.Tensor) -> torch.Tensor:
        """V(s) for a (B, summary_dim) batch -> (B,)."""
        return self.value_head(self.summary_trunk(summ)).squeeze(-1)

    def predict_next_summary(self, summ: torch.Tensor) -> torch.Tensor:
        """Predicted next summary for a (B, summary_dim) batch."""
        if not self.predict_summary:
            raise RuntimeError("nets were built with predict_summary=False")
        return self.predict_head(self.summary_trunk(summ))

    def clamped_log_stds(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(zone, ahu, plant) log-stds, bounded. Use this everywhere, never raw."""
        return (self.log_std_zone.clamp(LOG_STD_MIN, LOG_STD_MAX),
                self.log_std_ahu.clamp(LOG_STD_MIN, LOG_STD_MAX),
                self.log_std_plant.clamp(LOG_STD_MIN, LOG_STD_MAX))

    def forward(self, fz, fa, fp, summ):
        return self.zone_out(fz), self.ahu(fa), self.plant(fp), self.value_of(summ)


def base_action_from(policy, obs) -> dict[str, np.ndarray]:
    """The rule base's action, normalised into the hybrid action dict."""
    a = policy.get_action(obs)
    return {
        "continuous_action": np.asarray(a["continuous_action"], dtype=np.float32),
        "discrete_action": np.asarray(a["discrete_action"], dtype=np.int32),
    }


class ResidualPolicy:
    """Wraps a rule base with the learnable residual. One instance per building."""

    def __init__(self, building_meta_data: dict[str, Any], nets: ResidualNets,
                 base_policy, deterministic: bool = False,
                 mask_rule_channels: bool = False,
                 zone_mode: str = "free", band_gain: float = 2.0,
                 obs_norm: RunningNorm | None = None,
                 freeze_discrete: bool = False) -> None:
        self.meta = building_meta_data
        self.nets = nets
        self.base = base_policy
        self.deterministic = deterministic
        self.fs = FeatureSpec(building_meta_data)
        self.mask_rule_channels = mask_rule_channels
        self.zone_mode = zone_mode
        self.band_gain = band_gain
        self.obs_norm = obs_norm
        self.freeze_discrete = bool(freeze_discrete)

        # --- experiment A: freeze the channels the rule already saturates ---
        # AHU head dims: (supply temp, static pressure, recirculation)
        # plant head dims: (water temp, pump dP)
        self.mask_a = (torch.tensor([0.0, 1.0, 1.0]) if mask_rule_channels
                       else torch.ones(3))
        self.mask_p = (torch.tensor([0.0, 1.0]) if mask_rule_channels
                       else torch.ones(2))
        # --- experiment B: one band gain scalar instead of two actuator dims ---
        # zone head dims: "free" -> (damper, reheat); "band" -> (gain, unused)
        self.mask_z = (torch.tensor([1.0, 0.0]) if zone_mode == "band"
                       else torch.ones(2))

        m = building_meta_data
        self.temp_idx = list(m.get("temp_indices", []))
        self.press_idx = list(m.get("pressure_indices", []))
        self.recirc_idx = list(m.get("recirculation_indices", []))
        self.water_idx = list(m.get("water_indices", []))
        self.zone_idx = dict(m.get("zone_action_indices", {}))
        self.n_cont = int(m["n_continuous_action"])
        self.n_dis = int(m["n_discrete_action"])

        # An unseen building may not match the shipped topology exactly (no pump,
        # a missing recirculation slot, ...). Guard every write instead of
        # refusing to run: a crash on one hidden scenario costs the whole
        # submission, a skipped actuator costs one residual.
        k = self.fs.n_ahus
        self.has_pump_press = len(self.press_idx) > k
        self.has_water = len(self.water_idx) > 0
        self.has_pump_discrete = self.n_dis > k

    @property
    def dims(self) -> dict[str, int]:
        return {"continuous": self.n_cont, "discrete": self.n_dis}

    def reset(self) -> None:
        """Reset temporal feature buffers and stateful rule base for a new episode."""
        self.fs.reset()
        if hasattr(self.base, "reset"):
            self.base.reset()

    def features(self, obs, update_state: bool = True, update_norm: bool = False) -> dict[str, np.ndarray]:
        raw = self.fs.build(obs, update_state=update_state)
        if update_norm and self.obs_norm is not None:
            self.obs_norm.update(raw)
        if self.obs_norm is not None:
            return self.obs_norm.normalize(raw)
        return raw

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def act(self, obs, update_norm: bool = False, freeze_discrete: bool | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Sample one action. Returns (action, cache); cache feeds the PPO update."""
        fd = self.freeze_discrete if freeze_discrete is None else bool(freeze_discrete)
        base = base_action_from(self.base, obs)
        f = self.features(obs, update_state=True, update_norm=update_norm)
        k = self.fs.n_ahus

        fz = torch.as_tensor(f["zone"], dtype=torch.float32)
        fa = torch.as_tensor(f["ahu"], dtype=torch.float32)
        fp = torch.as_tensor(f["plant"], dtype=torch.float32)
        fs = torch.as_tensor(f["summary"], dtype=torch.float32)

        raw_z, raw_a, raw_p, v = self.nets(fz, fa, fp, fs[None, :])
        mz = raw_z * self.mask_z
        ma = raw_a[:, :3] * self.mask_a
        mp = raw_p[:, :2] * self.mask_p
        logit_a, logit_p = raw_a[:, 3], raw_p[:, 2]

        ls_z, ls_a, ls_p = self.nets.clamped_log_stds()
        lz = ls_z.expand_as(mz)
        la = ls_a.expand_as(ma)
        lp_ = ls_p.expand_as(mp)

        if self.deterministic:
            uz, ua, up = mz, ma, mp
            logp = 0.0
        else:
            uz = (mz + lz.exp() * torch.randn_like(mz)) * self.mask_z
            ua = (ma + la.exp() * torch.randn_like(ma)) * self.mask_a
            up = (mp + lp_.exp() * torch.randn_like(mp)) * self.mask_p
            # masked dims are pinned at (u=0, mu=0), so weight them out of the
            # density instead of letting a constant leak into the log-prob
            logp = float(gaussian_logp(uz, mz, lz, self.mask_z).sum()
                         + gaussian_logp(ua, ma, la, self.mask_a).sum()
                         + gaussian_logp(up, mp, lp_, self.mask_p).sum())

        # ---- discrete: prior from the base action plus a learned deviation ----
        base_d = base["discrete_action"]

        def _prior(i: int) -> float:
            on = bool(base_d[i] == 1) if i < len(base_d) else True
            return DISCRETE_PRIOR if on else -DISCRETE_PRIOR

        prior = torch.tensor([_prior(i) for i in range(k)], dtype=torch.float32)
        pump_prior = _prior(k)
        ahu_logits = prior + DISCRETE_DELTA_SCALE * logit_a          # (K,)
        pump_logit = pump_prior + DISCRETE_DELTA_SCALE * logit_p     # scalar
        all_logits = torch.cat([ahu_logits, pump_logit.reshape(1)])

        if fd:
            d = torch.tensor(
                [int(base_d[i]) if i < len(base_d) else 1 for i in range(k + 1)],
                dtype=torch.int32,
            )
        elif self.deterministic:
            d = (all_logits > 0).to(torch.int32)
        else:
            p = torch.sigmoid(all_logits)
            d = (torch.rand_like(p) < p).to(torch.int32)
            logp += float(bernoulli_logp(all_logits[None, :], d[None, :].float()).sum())

        # ---- build the action ----
        rz, ra, rp = torch.tanh(uz), torch.tanh(ua), torch.tanh(up)
        base_c = base["continuous_action"]
        cont = base_c.copy()

        def _bump(indices: list[int], i: int, scale: float, delta: float) -> None:
            if i < len(indices):
                cont[indices[i]] = base_c[indices[i]] + scale * delta

        for i in range(k):
            _bump(self.temp_idx, i, AHU_SCALE, float(ra[i, 0]))
            _bump(self.press_idx, i, AHU_SCALE, float(ra[i, 1]))
            _bump(self.recirc_idx, i, AHU_SCALE, float(ra[i, 2]))
        if self.has_pump_press:
            _bump(self.press_idx, k, PLANT_SCALE, float(rp[0, 1]))
        if self.has_water:
            _bump(self.water_idx, 0, PLANT_SCALE, float(rp[0, 0]))

        if self.zone_mode == "band":
            # Experiment B: one learned scalar per zone, but a *gain* on a band
            # feedback signal rather than an offset. A band offset would change
            # the action even at delta=0 (any zone below the band centre would get
            # extra reheat), breaking the "untrained == rule base" guarantee and
            # confounding the experiment. A zero gain keeps it exactly.
            #
            #   cold zone (err > 0): reheat += S * g * err ; damper += S/2 * g * err
            #   hot  zone (err < 0): damper += S * g * |err|
            #
            # The damper moves with the reheat on the cold side because a box held
            # at its minimum opening cannot carry the heat (airflow starvation).
            band = self.fs.zone_band(obs)
            temp, heat, cool = band["temp"], band["heat"], band["cool"]
            center = 0.5 * (heat + cool)
            for zi, vav in enumerate(self.fs.zone_ids):
                slots = self.zone_idx.get(vav, {})
                d_i = slots.get("supply_air_damper_percentage_command")
                r_i = slots.get("reheat_valve_percentage_command")
                err = float(np.clip((center[zi] - temp[zi]) / self.band_gain,
                                    -1.0, 1.0))          # + means too cold
                gain = float(rz[zi, 0])                   # tanh, 0 at init
                if err > 0.0:
                    if r_i is not None:
                        cont[r_i] = base_c[r_i] + ZONE_SCALE * gain * err
                    if d_i is not None:
                        cont[d_i] = base_c[d_i] + 0.5 * ZONE_SCALE * gain * err
                elif err < 0.0 and d_i is not None:
                    cont[d_i] = base_c[d_i] + ZONE_SCALE * gain * (-err)
        else:
            for zi, vav in enumerate(self.fs.zone_ids):
                slots = self.zone_idx.get(vav, {})
                d_i = slots.get("supply_air_damper_percentage_command")
                r_i = slots.get("reheat_valve_percentage_command")
                if d_i is not None:
                    cont[d_i] = base_c[d_i] + ZONE_SCALE * float(rz[zi, 0])
                if r_i is not None:
                    cont[r_i] = base_c[r_i] + ZONE_SCALE * float(rz[zi, 1])

        # NaN is not caught by the simulator's bounds check (it fails both `<` and
        # `>`), so a single NaN poisons the whole episode. Scrub before clipping.
        cont = np.nan_to_num(cont, nan=0.0, posinf=1.0, neginf=-1.0)
        cont = np.clip(cont, -1.0, 1.0).astype(np.float32)

        d_np = np.clip(d.numpy(), 0, 1).astype(np.int32)
        disc = np.asarray(base_d, dtype=np.int32).copy()
        if len(disc) != self.n_dis:
            disc = np.ones(self.n_dis, dtype=np.int32)
        m_len = min(self.n_dis, len(d_np))
        disc[:m_len] = d_np[:m_len]

        zone_temp = self.fs.zone_band(obs)["temp"].astype(np.float32)
        z_act = np.zeros((self.fs.n_zones, 3), dtype=np.float32)
        for zi, vav in enumerate(self.fs.zone_ids):
            slots = self.zone_idx.get(vav, {})
            d_i = slots.get("supply_air_damper_percentage_command")
            r_i = slots.get("reheat_valve_percentage_command")
            ai = int(self.fs.zone_ahu[zi])
            t_sp_act = float(cont[self.temp_idx[ai]]) if ai < len(self.temp_idx) else 0.0
            z_act[zi, 0] = float(cont[d_i]) if d_i is not None else 0.0
            z_act[zi, 1] = float(cont[r_i]) if r_i is not None else 0.0
            z_act[zi, 2] = t_sp_act

        action = {"continuous_action": cont, "discrete_action": disc}
        cache = {
            "uz": uz.numpy(), "ua": ua.numpy(), "up": up.numpy(),
            "logits": all_logits.numpy(), "discrete": d.numpy(),
            # The prior is stored separately from the full logit: the PPO update
            # recomputes logit = prior + fresh_delta, so storing the full logit
            # would double-count the delta.
            "prior_a": prior.numpy(), "prior_p": float(pump_prior),
            "value": float(v.reshape(-1)[0]),
            "logp": logp,
            "feat": f,
            "zone_temp": zone_temp,
            "z_act": z_act,
        }
        return action, cache


# --------------------------------------------------------------------------- #
# batched helpers used by the PPO update
# --------------------------------------------------------------------------- #
def gaussian_logp(u: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor,
                  weight: torch.Tensor | None = None) -> torch.Tensor:
    """log N(u; mu, sigma) per entity, summed over the action dims.

    Includes the tanh change-of-variables term, because the residual is
    ``tanh(u)`` and not ``u``: without it the density is wrong by a term that
    varies with the sample.

    ``weight`` zeroes masked dims. A masked dim is pinned at (u=0, mu=0), so its
    density term is a constant; weighing it in would add a term with no gradient
    but a fixed offset, which silently biases the importance ratio.
    """
    log_std = log_std.expand_as(mu)
    var = torch.exp(2 * log_std)
    lp = -0.5 * ((u - mu) ** 2) / var - log_std - 0.9189385332046727
    lp = lp - torch.log(1 - torch.tanh(u) ** 2 + 1e-6)
    if weight is not None:
        lp = lp * weight
    return lp.sum(dim=-1)


def bernoulli_logp_elem(logits: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Element-wise Bernoulli log-probability (logits and labels the same shape)."""
    return -F.binary_cross_entropy_with_logits(logits, d, reduction="none")


def bernoulli_logp(logits: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Bernoulli log-probability per row, summed over the last dim."""
    return -F.binary_cross_entropy_with_logits(logits, d, reduction="none").sum(dim=-1)


def bernoulli_entropy_elem(logits: torch.Tensor) -> torch.Tensor:
    """Element-wise Bernoulli entropy, numerically stable for large |logit|."""
    p = torch.sigmoid(logits)
    return -(p * F.logsigmoid(logits) + (1.0 - p) * F.logsigmoid(-logits))
