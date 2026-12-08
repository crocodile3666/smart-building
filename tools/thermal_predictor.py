"""Pure-NumPy online Recursive Least Squares (RLS) per-zone thermal predictor.

Models each zone's 5-minute temperature change:
    dT = b0 + a_env * (oat - T) + a_air * (t_sup - T) * u_air + a_rh * u_rh + a_mom * dT_prev

Used by SmartRulePolicy for:
1. Adaptive preheat lead-time estimation before occupancy.
2. 2-step free-drift anti-overshoot damping.
3. Short-horizon (4-step = 20 min) AHU (static_pressure, supply_temp) candidate MPC.
"""
from __future__ import annotations

import numpy as np


_D = 5
_THETA_MIN = np.array([-0.15, 0.0, 0.002, 0.0, -0.25], dtype=np.float64)
_THETA_MAX = np.array([0.15, 0.15, 0.35, 0.60, 0.60], dtype=np.float64)


class OnlineZoneRLS:
    """Vectorized per-zone RLS thermal dynamics model with physics-informed priors."""

    def __init__(
        self,
        n_zones: int,
        zone_area: np.ndarray | None = None,
        zone_ext: np.ndarray | None = None,
        lam: float = 0.985,
        p0: float = 0.05,
    ) -> None:
        self.lam = float(lam)
        self.p0 = float(p0)
        self.n_zones = 0
        self.theta = np.zeros((0, _D), dtype=np.float64)
        self.P = np.zeros((0, _D, _D), dtype=np.float64)
        self._prev_temp: np.ndarray | None = None
        self._prev_dT: np.ndarray | None = None
        self._prev_x: np.ndarray | None = None
        self.n_updates = 0
        self.reset(n_zones, zone_area=zone_area, zone_ext=zone_ext)

    def reset(
        self,
        n_zones: int | None = None,
        zone_area: np.ndarray | None = None,
        zone_ext: np.ndarray | None = None,
    ) -> None:
        if n_zones is not None:
            self.n_zones = max(int(n_zones), 1)
        n = self.n_zones

        if zone_area is not None and len(zone_area) == n:
            # zone_area may be area_log_norm (~0..1) or raw m^2; normalize smoothly around 1.0
            a = np.asarray(zone_area, dtype=np.float64)
            scale = np.clip(0.6 + 0.8 * a, 0.35, 2.0) if a.max() <= 2.5 else np.clip(a / 60.0, 0.35, 2.5)
            inv_mass = 1.0 / scale
        else:
            inv_mass = np.ones(n, dtype=np.float64)

        if zone_ext is not None and len(zone_ext) == n:
            ext = np.clip(np.asarray(zone_ext, dtype=np.float64), 0.0, 1.0)
        else:
            ext = np.full(n, 0.25, dtype=np.float64)

        self.theta = np.zeros((n, _D), dtype=np.float64)
        self.theta[:, 0] = 0.002
        self.theta[:, 1] = (0.004 + 0.012 * ext) * inv_mass
        self.theta[:, 2] = 0.040 * inv_mass
        self.theta[:, 3] = 0.120 * inv_mass
        self.theta[:, 4] = 0.15
        self.theta = np.clip(self.theta, _THETA_MIN, _THETA_MAX)

        self.P = np.broadcast_to(self.p0 * np.eye(_D, dtype=np.float64), (n, _D, _D)).copy()
        self._prev_temp = None
        self._prev_dT = np.zeros(n, dtype=np.float64)
        self._prev_x = None
        self.n_updates = 0

    @staticmethod
    def _build_features(
        temp: np.ndarray,
        oat: float,
        t_sup: float,
        damper: np.ndarray,
        reheat: np.ndarray,
        dT_prev: np.ndarray,
    ) -> np.ndarray:
        n = temp.shape[0]
        x = np.empty((n, _D), dtype=np.float64)
        u_air = np.clip(damper, 0.05, 1.0)
        u_rh = np.clip(reheat, 0.0, 1.0)
        x[:, 0] = 1.0
        x[:, 1] = float(oat) - temp
        x[:, 2] = (float(t_sup) - temp) * u_air
        x[:, 3] = u_rh
        x[:, 4] = np.clip(dT_prev, -2.0, 2.0)
        return x

    def update(
        self,
        temp: np.ndarray,
        oat: float,
        t_sup: float,
        damper: np.ndarray,
        reheat: np.ndarray,
    ) -> None:
        temp = np.asarray(temp, dtype=np.float64)
        damper = np.asarray(damper, dtype=np.float64)
        reheat = np.asarray(reheat, dtype=np.float64)
        if temp.shape[0] != self.n_zones:
            self.reset(temp.shape[0])

        if self._prev_temp is not None and self._prev_x is not None:
            y = np.clip(temp - self._prev_temp, -5.0, 5.0)
            x = self._prev_x
            # Batched RLS update:
            # Px = P @ x  -> (N, D)
            Px = np.einsum("nij,nj->ni", self.P, x)
            denom = self.lam + np.einsum("ni,ni->n", x, Px)
            denom = np.maximum(denom, 1e-8)
            K = Px / denom[:, None]
            pred = np.einsum("ni,ni->n", self.theta, x)
            err = y - pred
            self.theta = np.clip(self.theta + K * err[:, None], _THETA_MIN, _THETA_MAX)
            # P = (P - K x^T P) / lam
            K_Px = np.einsum("ni,nj->nij", K, Px)
            self.P = (self.P - K_Px) / self.lam
            # Symmetrize & cap covariance to avoid numerical drift
            self.P = 0.5 * (self.P + np.swapaxes(self.P, 1, 2))
            self.P = np.clip(self.P, -10.0, 10.0)
            self._prev_dT = y
            self.n_updates += 1

        dT_prev = self._prev_dT if self._prev_dT is not None else np.zeros(self.n_zones, dtype=np.float64)
        self._prev_x = self._build_features(temp, oat, t_sup, damper, reheat, dT_prev)
        self._prev_temp = temp.copy()

    def predict_step(
        self,
        temp: np.ndarray,
        oat: float,
        t_sup: float,
        damper: np.ndarray,
        reheat: np.ndarray,
        dT_prev: np.ndarray | None = None,
        idx: np.ndarray | None = None,
    ) -> np.ndarray:
        temp = np.asarray(temp, dtype=np.float64)
        if dT_prev is None:
            if idx is not None and self._prev_dT is not None:
                dT_prev = self._prev_dT[idx]
            elif self._prev_dT is not None:
                dT_prev = self._prev_dT
            else:
                dT_prev = np.zeros_like(temp)
        theta = self.theta[idx] if idx is not None else self.theta
        x = self._build_features(temp, oat, t_sup, damper, reheat, dT_prev)
        dT_hat = np.clip(np.einsum("ni,ni->n", theta, x), -2.5, 2.5)
        return temp + dT_hat

    def predict_free_drift(
        self,
        temp: np.ndarray,
        oat: float,
        steps: int = 2,
        t_sup: float | None = None,
    ) -> np.ndarray:
        cur = np.asarray(temp, dtype=np.float64).copy()
        dT = self._prev_dT.copy() if self._prev_dT is not None else np.zeros_like(cur)
        damper = np.full_like(cur, 0.05)
        reheat = np.zeros_like(cur)
        for _ in range(max(int(steps), 1)):
            sup = float(np.mean(cur)) if t_sup is None else float(t_sup)
            nxt = self.predict_step(cur, oat, sup, damper, reheat, dT_prev=dT)
            dT = nxt - cur
            cur = nxt
        return cur

    def estimate_preheat_hours(
        self,
        temp: np.ndarray,
        target_low: np.ndarray,
        oat: float,
        t_sup_heat: float = 296.15,
        max_hours: float = 3.0,
    ) -> float:
        cur = np.asarray(temp, dtype=np.float64).copy()
        tgt = np.asarray(target_low, dtype=np.float64)
        if np.all(cur >= tgt):
            return 0.25
        max_steps = max(int(round(max_hours * 12)), 1)
        dT = self._prev_dT.copy() if self._prev_dT is not None else np.zeros_like(cur)
        damper = np.full_like(cur, 0.30)
        reheat = np.full_like(cur, 0.80)
        for step in range(1, max_steps + 1):
            nxt = self.predict_step(cur, oat, t_sup_heat, damper, reheat, dT_prev=dT)
            dT = nxt - cur
            cur = nxt
            if np.all(cur >= tgt - 0.15):
                return float(np.clip(step / 12.0, 0.25, max_hours))
        return float(max_hours)

    def select_ahu_mpc(
        self,
        temp: np.ndarray,
        t_low: np.ndarray,
        t_high: np.ndarray,
        oat: float,
        occ: bool,
        base_p_pa: float,
        base_t_sp: float,
        horizon: int = 4,
        zone_idx: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Evaluate a compact grid of AHU (p_pa, t_sp) over a 20-min horizon."""
        temp0 = np.asarray(temp, dtype=np.float64)
        low = np.asarray(t_low, dtype=np.float64)
        high = np.asarray(t_high, dtype=np.float64)
        if self._prev_dT is not None:
            dT0 = self._prev_dT[zone_idx] if zone_idx is not None else self._prev_dT
        else:
            dT0 = np.zeros_like(temp0)

        p_candidates = sorted({
            float(np.clip(base_p_pa * 0.8, 180.0, 750.0)),
            float(np.clip(base_p_pa, 180.0, 750.0)),
            float(np.clip(base_p_pa * 1.25, 180.0, 750.0)),
        })
        t_candidates = sorted({
            float(np.clip(base_t_sp - 1.5, 285.15, 297.15)),
            float(np.clip(base_t_sp, 285.15, 297.15)),
            float(np.clip(base_t_sp + 1.5, 285.15, 297.15)),
        })

        best_cost = float("inf")
        best_pair = (float(base_p_pa), float(base_t_sp))
        occ_w = 1.0 if occ else 0.15

        for p_pa in p_candidates:
            # Higher static pressure increases effective VAV airflow capacity
            p_gain = float(np.clip((p_pa / 300.0) ** 0.5, 0.65, 1.45))
            for t_sp in t_candidates:
                cur = temp0.copy()
                dT = dT0.copy()
                cost = 0.0
                for _ in range(horizon):
                    cold = np.maximum(0.0, low - cur)
                    hot = np.maximum(0.0, cur - high)
                    damper = np.clip(0.08 + hot / 1.5 + cold / 4.0, 0.05, 1.0) * p_gain
                    damper = np.clip(damper, 0.05, 1.0)
                    reheat = np.clip(cold / 2.5, 0.0, 1.0)
                    nxt = self.predict_step(cur, oat, t_sp, damper, reheat, dT_prev=dT, idx=zone_idx)
                    dT = nxt - cur
                    cur = nxt
                    viol = np.maximum(0.0, low - cur) + np.maximum(0.0, cur - high)
                    cost += occ_w * float(np.mean(viol * viol + 0.15 * viol))
                    # Fan + thermal conditioning energy proxy
                    cost += 0.015 * (p_pa / 500.0) + 0.004 * abs(t_sp - oat) / 10.0 + 0.008 * float(np.mean(reheat))
                # Slight tie-breaker toward base rule action to avoid unnecessary chatter
                cost += 1e-4 * (abs(p_pa - base_p_pa) / 100.0 + abs(t_sp - base_t_sp))
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (p_pa, t_sp)

        return best_pair
