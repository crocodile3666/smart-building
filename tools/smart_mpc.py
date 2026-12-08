"""Coupled 2-node air+mass state-space + Multi-Step MPC + Online UA/Cm/DOB ID (SmartMPCPolicy v10.0).

Upgrades over v9.0:
1. Zero-false-positive ASHP detection (zero-draw downward step only) + optional heat_source_type hint.
2. Full free-economizer candidate restoration across all return/OAT regimes.
3. Morning cold-slab suction guard (05:50-06:03) & n_rem<=6 900 Pa preheat rollout.
4. Late End-of-Day (18:30-18:54) exact 1:1 linear-slope early coast.
5. Bounded online per-zone Watt disturbance observer (d_hat[z]).
6. Hard 4.5 K anti-cliff guardrail above 4.2 K.
7. Coil-Saturated Deep-Freeze Adaptive Preheat (LEAD_MAX_H = 5.5, 4.5-5.5h deep-freeze
   extension, z_nh>=30 & OAT<-18C full-P_knee override with anti-early-hold ceiling, and
   non-urgent unoccupied zone exemption; cooling & normal heating kept bit-identical to v9.0).
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

try:
    from tools.features import FeatureSpec
except ImportError:
    from features import FeatureSpec

TWO_PI = 2.0 * math.pi

# Exact simulator physical constants (vav.py, air_handler.py, boiler.py)
AIR_RHO_CP = 1.2 * 1005.0          # 1206.0 W / (m^3/s * K)
WATER_RHO_CP = 1000.0 * 4186.0     # 4.186e6 J / (m^3 * K)
P_DESIGN = 2000.0                  # Pa
MIN_P_PA = 200.0                   # Pa
MIN_DAMPER = 0.1
MAX_RECIRC = 0.7
MAX_DISCHARGE_T = 308.15           # 35 C limit in VAV
VAV_KV = 0.108                     # m^3/h / sqrt(bar)
FAN_EFF = 0.9
CHILLER_COP = 3.5

# Official energy cost & carbon tables (electricity_energy_cost.py, natural_gas_energy_cost.py)
_WEEKDAY_ELEC_CENTS = np.array([
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    16.0, 16.0, 16.0, 16.0, 16.0,
], dtype=np.float64)
_ELEC_CARBON_KG_MWH = np.array([
    88.1967, 87.7919, 87.8761, 87.8305, 88.0028, 88.1965,
    89.7066, 93.9795, 98.8587, 100.7854, 101.3867, 101.7796,
    102.5919, 103.4404, 104.1380, 104.7359, 102.0714, 97.0423,
    93.5790, 92.4636, 91.7291, 90.6921, 89.7655, 88.9995,
], dtype=np.float64)
_GAS_USD_PER_KWH = 8.0 / 293.071
_GAS_CARBON_KG_PER_KWH = 54.87 / 293.071

DEFAULT_PARAMS: dict[str, float] = {
    "horizon_steps": 1.0,
    "h_gamma": 0.90,
    "comf_w": 1.20981,
    "eval_m_day": 0.01,
    "tgt_buf_day": 0.06088,
    "eval_m_am": 0.10,
    "tgt_buf_am": 0.14,
    "eval_m_pm": 0.00,
    "tgt_buf_pm": 0.02,
    "tm_w_heat": 0.00,
    "tm_w_cool": 0.00,
    "pulse_boost": 0.00,
    "use_rollout_preheat": 1.0,
    "pre_margin_h": 0.00000,
    "pre_margin_c": 0.03326,
    "ramp_cut_h": 0.22,
    "ramp_slope": 0.30,
    "ramp_max": 1.80,
    "flush_dt_min": 2.5,  # cooling-day-gated 02:00-05:50 Free Night Flush (v11.4); set >=100 to disable
    "am_econ_tgt": 0.70,
    "water_cold_sp": 330.00000,
    "water_mild_sp": 314.00000,
    "bias_gain": 0.30,
    "dob_gain": 0.10,
    "dob_max_wm2": 10.0,
    "mrs_gain": 0.10440,
    "mrs_max_k": 0.17481,
    "ext_tight_cold": 0.85681,
    "ext_tight_hot": 0.90000,
    # Compact linear per-zone target-trim residual weights
    "wh_ext": 0.06607,
    "wh_cold": 0.01080,
    "wh_hrs": 0.0,
    "wh_mass": 0.0,
    "wc_ext": 0.0,
    "wc_hot": -0.01995,
    "wc_hrs": 0.0,
    "wc_mass": 0.0,
    # Opt-in per-AHU daytime non-saturated pulse-charge + coast-OFF hysteresis
    "pulse_hyst_dt": 0.0,
    "pulse_hyst_exit": 0.0,
    "pulse_hyst_max_steps": 6.0,
    # v11.0 70W causal afternoon empty-zone shedding
    "use_occ_shedding": 1.0,
    "shed_relax_h": 4.0,
    "shed_relax_c": 6.0,
    "use_occ_weight": 1.0,
    # v11.5 morning hot pre-cool + cold-load water hold
    "hot_precool_h": 1.0,
    "cold_tw_hold": 346.0,
    # Opt-in adaptive morning under-temp gating (default 0.0 = v11.5 bit-identical)
    "am_cold_adapt_th": 0.0,
    "am_cold_adapt_p_min": 400.0,
}


def _extract_zone_area_ext(
    building_meta_data: dict[str, Any], zone_ids: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-zone floor area [m^2] and exterior perimeter [m] from zone_map."""
    n = len(zone_ids)
    area_m2 = np.full(n, 60.0, dtype=np.float64)
    ext_perim_m = np.full(n, 8.0, dtype=np.float64)
    if n == 0:
        return area_m2, ext_perim_m

    zm = building_meta_data.get("zone_map")
    if zm is None:
        zm = building_meta_data.get("floor_plan")
    if zm is None:
        return area_m2, ext_perim_m

    zm = np.asarray(zm)
    try:
        from scipy import ndimage as ndi
        labels, n_comp = ndi.label(zm == 0, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        ext_mask = ndi.binary_dilation(zm == 2, iterations=3)
    except Exception:
        return area_m2, ext_perim_m

    if n_comp <= 0:
        return area_m2, ext_perim_m

    comp_stats: dict[int, tuple[float, float]] = {}
    slices = ndi.find_objects(labels)
    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub = labels[sl] == cid
        area_px = float(sub.sum())
        if area_px <= 0.0:
            continue
        boundary = sub & ~ndi.binary_erosion(sub)
        ext_px = float((boundary & ext_mask[sl]).sum())
        comp_stats[cid] = (
            float(np.clip(area_px * 0.04, 15.0, 2000.0)),
            float(ext_px * 0.20),
        )

    for i, zid in enumerate(zone_ids):
        m = re.search(r"(\d+)$", zid)
        if m:
            cid = int(m.group(1))
            if cid in comp_stats:
                area_m2[i], ext_perim_m[i] = comp_stats[cid]
    return area_m2, ext_perim_m


class TwoNodePhysicsModel:
    """Coupled 2-node (fast air + slow mass) state-space model with online (G_m, UA_ext, C_m_dt) ID."""

    def __init__(
        self,
        n_zones: int,
        area_m2: np.ndarray | None = None,
        ext_perim_m: np.ndarray | None = None,
    ) -> None:
        self.n_zones = 0
        self.area_m2 = np.zeros(0, dtype=np.float64)
        self.ext_perim_m = np.zeros(0, dtype=np.float64)
        self.c_air_dt = np.zeros(0, dtype=np.float64)
        self.g_m_init = np.zeros(0, dtype=np.float64)
        self.g_m = np.zeros(0, dtype=np.float64)
        self.ua_init = np.zeros(0, dtype=np.float64)
        self.ua_ext = np.zeros(0, dtype=np.float64)
        self.cm_init = np.zeros(0, dtype=np.float64)
        self.cm_dt = np.zeros(0, dtype=np.float64)
        self.q_int_day = np.zeros(0, dtype=np.float64)
        self.q_int_night = np.zeros(0, dtype=np.float64)
        self.t_m: np.ndarray | None = None
        self.err_ewma = np.zeros(0, dtype=np.float64)
        self.n_updates = 0
        self.reset(n_zones, area_m2=area_m2, ext_perim_m=ext_perim_m)

    def reset(
        self,
        n_zones: int | None = None,
        area_m2: np.ndarray | None = None,
        ext_perim_m: np.ndarray | None = None,
    ) -> None:
        """Reset thermal states and geometric parameters."""
        if n_zones is not None:
            self.n_zones = max(int(n_zones), 1)
        n = self.n_zones

        if area_m2 is not None and len(area_m2) == n:
            self.area_m2 = np.clip(np.asarray(area_m2, dtype=np.float64), 15.0, 2000.0)
        else:
            self.area_m2 = np.full(n, 60.0, dtype=np.float64)

        if ext_perim_m is not None and len(ext_perim_m) == n:
            self.ext_perim_m = np.maximum(np.asarray(ext_perim_m, dtype=np.float64), 0.0)
        else:
            self.ext_perim_m = np.full(n, 8.0, dtype=np.float64)

        self.c_air_dt = 12.06 * self.area_m2
        perim_est = np.maximum(self.ext_perim_m, 4.0 * np.sqrt(self.area_m2))
        int_perim = np.maximum(0.0, perim_est - self.ext_perim_m)
        self.g_m_init = 5.0 * self.area_m2 + 12.0 * int_perim + 9.0 * self.ext_perim_m
        self.g_m = self.g_m_init.copy()
        self.ua_init = 4.5 * self.ext_perim_m
        self.ua_ext = self.ua_init.copy()
        self.cm_init = 600.0 * self.area_m2
        self.cm_dt = self.cm_init.copy()
        self.q_int_day = 10.0 * self.area_m2
        self.q_int_night = 2.0 * self.area_m2
        self.t_m = None
        self.err_ewma = np.zeros(n, dtype=np.float64)
        self.n_updates = 0

    def init_tm(self, t_obs: np.ndarray) -> None:
        """Initialize slow mass temperature lazily from the first observed air temps."""
        if self.t_m is None:
            self.t_m = np.asarray(t_obs, dtype=np.float64).copy()

    def _params(self, idx: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if idx is not None:
            return self.c_air_dt[idx], self.g_m[idx], self.ua_ext[idx], self.cm_dt[idx]
        return self.c_air_dt, self.g_m, self.ua_ext, self.cm_dt

    def _tm_val(self, t_start: np.ndarray, idx: np.ndarray | None, t_m_override: np.ndarray | None) -> np.ndarray:
        if t_m_override is not None:
            return t_m_override
        if self.t_m is None:
            return t_start
        return self.t_m[idx] if idx is not None else self.t_m

    def _q_internal(self, is_comfort: bool, idx: np.ndarray | None, q_occ_w: float | np.ndarray) -> np.ndarray:
        q_int = self.q_int_day if is_comfort else self.q_int_night
        if idx is not None:
            q_int = q_int[idx]
            if isinstance(q_occ_w, np.ndarray) and q_occ_w.size == self.n_zones:
                return q_int + q_occ_w[idx]
        return q_int + q_occ_w

    def step_coupled(
        self,
        t_start: np.ndarray,
        t_m_start: np.ndarray,
        oat: float,
        is_comfort: bool,
        c_air: np.ndarray | float,
        t_sup: np.ndarray | float,
        q_rh_w: np.ndarray | float,
        idx: np.ndarray | None = None,
        q_occ_w: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact simultaneous 2x2 Backward-Euler step for (T_air', T_m')."""
        ca_dt, gm, ua, cm = self._params(idx)
        q_int = self._q_internal(is_comfort, idx, q_occ_w)
        a22 = cm + gm + ua
        alpha = gm / a22
        g_eff = gm * (1.0 - alpha)
        q_m = alpha * (cm * t_m_start + ua * oat)
        t_a_next = (ca_dt * t_start + q_m + q_int + c_air * t_sup + q_rh_w) / (ca_dt + g_eff + c_air)
        t_m_next = (cm * t_m_start + ua * oat + gm * t_a_next) / a22
        return t_a_next, t_m_next

    def step_free_coupled(
        self,
        t_start: np.ndarray,
        t_m_start: np.ndarray,
        oat: float,
        is_comfort: bool,
        idx: np.ndarray | None = None,
        q_occ_w: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact coupled 2x2 Backward-Euler step with AHU OFF."""
        ca_dt, gm, ua, cm = self._params(idx)
        q_int = self._q_internal(is_comfort, idx, q_occ_w)
        a22 = cm + gm + ua
        alpha = gm / a22
        g_eff = gm * (1.0 - alpha)
        q_m = alpha * (cm * t_m_start + ua * oat)
        t_a_next = (ca_dt * t_start + q_m + q_int) / (ca_dt + g_eff)
        t_m_next = (cm * t_m_start + ua * oat + gm * t_a_next) / a22
        return t_a_next, t_m_next

    def update_pair(
        self,
        t_start: np.ndarray,
        t_end: np.ndarray,
        oat_start: float,
        is_comfort_start: bool,
        c_air: np.ndarray,
        t_sup: np.ndarray,
        q_rh_w: np.ndarray,
        q_occ_w: float = 0.0,
    ) -> None:
        """Update online (t_m, g_m, ua_ext, cm_dt, err_ewma) from observed transition."""
        self.init_tm(t_start)
        assert self.t_m is not None
        dT_actual = t_end - t_start
        valid = np.abs(dT_actual) < 6.0
        if not np.any(valid):
            return

        t_pred_1, _ = self.step_coupled(
            t_start, self.t_m, oat_start, is_comfort_start, c_air, t_sup, q_rh_w, q_occ_w=q_occ_w
        )
        quiet = valid & (np.abs(dT_actual) < 0.5)
        if np.any(quiet):
            err_clip = np.clip(t_end[quiet] - t_pred_1[quiet], -0.35, 0.35)
            self.err_ewma[quiet] = np.clip(0.95 * self.err_ewma[quiet] + 0.05 * err_clip, -0.35, 0.35)

        q_int = self._q_internal(is_comfort_start, None, q_occ_w)
        tm_pred = (self.cm_dt * self.t_m + self.g_m * t_end + self.ua_ext * oat_start) / (
            self.cm_dt + self.g_m + self.ua_ext
        )
        q_net = q_int + c_air * (t_sup - t_end) + q_rh_w
        q_to_m = q_net - self.c_air_dt * dT_actual

        dt_am = t_end - tm_pred
        good_g = valid & (np.abs(dt_am) > 1.0) & (q_to_m * dt_am > 600.0)
        if np.any(good_g):
            safe_dt = np.where(good_g, dt_am, 1.0)
            g_obs = np.where(good_g, q_to_m / safe_dt, self.g_m)
            lo_g = 0.35 * self.g_m_init[good_g]
            hi_g = 3.0 * self.g_m_init[good_g]
            self.g_m[good_g] = np.clip(
                0.94 * self.g_m[good_g] + 0.06 * np.clip(g_obs[good_g], lo_g, hi_g),
                lo_g,
                hi_g,
            )

        t_m_obs = np.clip(
            t_end - q_to_m / np.maximum(self.g_m, 100.0),
            min(float(oat_start), 240.0) - 5.0,
            325.0,
        )
        innov_m = np.clip(t_m_obs - tm_pred, -0.5, 0.5)

        quiet_u = valid & (self.ext_perim_m > 0.5) & (np.abs(oat_start - self.t_m) > 4.0) & (np.abs(dT_actual) < 0.6)
        if np.any(quiet_u):
            step_ua = 0.015 * innov_m * self.cm_dt / np.where(quiet_u, oat_start - self.t_m, 1.0)
            self.ua_ext[quiet_u] = np.clip(
                self.ua_ext[quiet_u] + np.clip(step_ua[quiet_u], -0.15 * self.ua_init[quiet_u], 0.15 * self.ua_init[quiet_u]),
                0.25 * self.ua_init[quiet_u],
                4.5 * self.ua_init[quiet_u],
            )

        ramp_c = valid & (np.abs(t_end - self.t_m) > 1.5) & (np.abs(dT_actual) < 5.0)
        if np.any(ramp_c):
            rel_adj = np.clip(-0.04 * innov_m * np.sign(t_end - self.t_m), -0.05, 0.05)
            self.cm_dt[ramp_c] = np.clip(
                self.cm_dt[ramp_c] * (1.0 + rel_adj[ramp_c]),
                150.0 * self.area_m2[ramp_c],
                1500.0 * self.area_m2[ramp_c],
            )

        gb = np.where(np.abs(dT_actual) < 0.8, 0.30, 0.18)
        self.t_m[valid] = tm_pred[valid] + gb[valid] * (t_m_obs[valid] - tm_pred[valid])
        self.n_updates += 1

    def predict_next_implicit(
        self,
        t_start: np.ndarray,
        is_comfort: bool,
        c_air: np.ndarray,
        t_sup: np.ndarray | float,
        q_rh_w: np.ndarray,
        idx: np.ndarray | None = None,
        q_occ_w: float = 0.0,
        oat: float = 290.0,
        t_m_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict next air temperature via exact coupled 2-node balance."""
        tm = self._tm_val(t_start, idx, t_m_override)
        ta_next, _ = self.step_coupled(
            t_start, tm, oat, is_comfort, c_air, t_sup, q_rh_w, idx=idx, q_occ_w=q_occ_w
        )
        return ta_next

    def predict_free(
        self,
        t_start: np.ndarray,
        is_comfort: bool,
        idx: np.ndarray | None = None,
        q_occ_w: float = 0.0,
        oat: float = 290.0,
        t_m_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict next air temperature with AHU OFF (zero airflow and reheat)."""
        tm = self._tm_val(t_start, idx, t_m_override)
        ta_next, _ = self.step_free_coupled(
            t_start, tm, oat, is_comfort, idx=idx, q_occ_w=q_occ_w
        )
        return ta_next

    def equilibrium_temp(
        self,
        is_comfort: bool,
        idx: np.ndarray | None = None,
        q_occ_w: float = 0.0,
    ) -> np.ndarray:
        """Return free-floating 1-step asymptote T_m + Q_int / G_m."""
        _, gm, _, _ = self._params(idx)
        tm = self.t_m[idx] if (self.t_m is not None and idx is not None) else (
            self.t_m if self.t_m is not None else np.full(gm.size, 294.0)
        )
        q_int = self._q_internal(is_comfort, idx, q_occ_w)
        return tm + q_int / np.maximum(gm, 1.0)

    def req_net_heat(
        self,
        t_start: np.ndarray,
        t_target: np.ndarray,
        is_comfort: bool,
        idx: np.ndarray | None = None,
        q_occ_w: float = 0.0,
        oat: float = 290.0,
        t_m_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return exact HVAC watts required to land at t_target on the next step."""
        ca_dt, gm, ua, cm = self._params(idx)
        tm = self._tm_val(t_start, idx, t_m_override)
        q_int = self._q_internal(is_comfort, idx, q_occ_w)
        a22 = cm + gm + ua
        alpha = gm / a22
        g_eff = gm * (1.0 - alpha)
        q_m = alpha * (cm * tm + ua * oat)
        return ca_dt * (t_target - t_start) + g_eff * t_target - q_m - q_int


# Backwards-compatible alias
ZonePhysicsModel = TwoNodePhysicsModel


class SeventyWattsOccupancyTracker:
    """100% legal causal per-zone occupancy tracker from 70 W 1-step ΔQ_res spikes."""

    def __init__(
        self,
        n_zones: int,
        ahu_zones: list[np.ndarray],
        morning: float = 6.0,
        evening: float = 19.0,
    ) -> None:
        self.n_zones = max(int(n_zones), 1)
        self.ahu_zones = ahu_zones
        self.morning = float(morning)
        self.evening = float(evening)
        day_len = max(self.evening - self.morning, 2.0)
        self.dep_earliest_h = self.morning + 0.50 * day_len
        self.dep_fallback_h = self.morning + 0.55 * day_len
        self.dep_late_arr_h = self.morning + 0.56 * day_len
        self.reset()

    def reset(self) -> None:
        n = self.n_zones
        self.occ_min_obs = 0.0
        self.n_hat = np.zeros(n, dtype=np.int32)
        self.dep_confirmed_empty = np.zeros(n, dtype=bool)
        self.dep_count_today = np.zeros(n, dtype=np.int32)
        self.prev_q_res: np.ndarray | None = None
        self.prev_ca2: np.ndarray | None = None
        self.prev_qrh2: np.ndarray | None = None
        self.prev_q_hvac: np.ndarray | None = None
        self.prev_dT: np.ndarray | None = None
        self.occ_hist: list[float] = []
        self.max_occ_day = 0.0
        self.max_occ_ep = 0.0
        self.k_occ_est = 1
        self.k_occ_locked = False
        self.in_departure_phase = False
        self.non_monotonic_day = False
        self.clean_dep = 0
        self.noisy_dep = 0
        self.q_step = 64.0
        self.rls_A = np.eye(4, dtype=np.float64) * 50.0
        self.rls_b = np.zeros(4, dtype=np.float64)
        self.beta = np.zeros(4, dtype=np.float64)
        self.rls_n = 0
        self.sigma_emp = np.full(n, 10.0, dtype=np.float64)

    def on_new_day(self) -> None:
        self.n_hat[:] = 0
        self.dep_confirmed_empty[:] = False
        self.dep_count_today[:] = 0
        self.max_occ_day = 0.0
        self.in_departure_phase = False
        self.non_monotonic_day = False
        self.clean_dep = 0
        self.noisy_dep = 0

    def _center_ahu(self, arr: np.ndarray, m_abs: int) -> np.ndarray:
        out = arr.copy()
        if self.n_zones >= 4:
            if m_abs > 0.30 * self.n_zones:
                pct = min(75.0, 50.0 + 50.0 * m_abs / self.n_zones)
                global_base = float(np.percentile(arr, pct))
                for sel in self.ahu_zones:
                    if sel.size >= 4:
                        out[sel] -= float(np.percentile(arr[sel], pct))
                    elif sel.size > 0:
                        out[sel] -= global_base
            else:
                global_base = float(np.median(arr))
                for sel in self.ahu_zones:
                    if sel.size >= 4:
                        out[sel] -= float(np.median(arr[sel]))
                    elif sel.size > 0:
                        out[sel] -= global_base
        return out

    def decode_occ(self, raw_occ: float) -> float:
        """Auto-unnormalize building headcount regardless of normalization constant."""
        if not math.isfinite(raw_occ):
            return 0.0
        if raw_occ < self.occ_min_obs:
            self.occ_min_obs = float(raw_occ)
        if self.occ_min_obs < -0.001:
            return max(0.0, (raw_occ - self.occ_min_obs) / max(1.0 + self.occ_min_obs, 1e-6))
        return max(0.0, float(raw_occ))

    def update(
        self,
        q_res: np.ndarray | None,
        ca2: np.ndarray | None,
        qrh2: np.ndarray | None,
        ts2: np.ndarray | None,
        t_start: np.ndarray | None,
        dT_obs: np.ndarray | None,
        occ_cnt: float,
        hour: float,
        is_non_workday: bool,
    ) -> None:
        self.max_occ_day = max(self.max_occ_day, occ_cnt)
        self.max_occ_ep = max(self.max_occ_ep, occ_cnt)

        q_hvac: np.ndarray | None = None
        if ca2 is not None and ts2 is not None and t_start is not None and qrh2 is not None:
            q_hvac = ca2 * (ts2 - t_start) + qrh2

        if self.max_occ_ep > 0.0:
            k_min = max(1, int(math.ceil(self.max_occ_ep / self.n_zones)))
            self.k_occ_est = max(self.k_occ_est, k_min)

        if (
            q_res is not None
            and dT_obs is not None
            and self.prev_q_res is not None
            and len(self.occ_hist) >= 2
        ):
            dN = int(round(self.occ_hist[-1] - self.occ_hist[-2]))

            if self.in_departure_phase and (not self.non_monotonic_day) and (not is_non_workday) and dN > 0:
                if occ_cnt >= 0.94 * max(self.max_occ_day, 1.0) and hour < self.dep_late_arr_h:
                    # Late straggling midday arrival near peak: reset and wait for true departure
                    self.in_departure_phase = False
                    self.dep_count_today[:] = 0
                    self.dep_confirmed_empty[:] = False
                else:
                    # Genuine mid-afternoon re-entry (non-monotonic day): permanently disable shedding today
                    self.non_monotonic_day = True
                    self.dep_confirmed_empty[:] = False

            if (not is_non_workday) and (not self.in_departure_phase) and (not self.non_monotonic_day):
                if ((hour >= self.dep_earliest_h and dN < 0) or (hour >= self.dep_fallback_h)) and self.max_occ_day > 0.5:
                    self.in_departure_phase = True
                    if self.max_occ_ep > 0.35 * self.n_zones:
                        k_min = max(1, int(math.ceil(self.max_occ_ep / self.n_zones)))
                        k_est = max(k_min, int(round(self.max_occ_ep / max(0.92 * self.n_zones, 1.0))))
                        self.k_occ_est = max(self.k_occ_est, k_est)
                        self.k_occ_locked = True

            dq = q_res - self.prev_q_res
            dq_c = self._center_ahu(dq, abs(dN))

            dqrh_s = (qrh2 - self.prev_qrh2) if (qrh2 is not None and self.prev_qrh2 is not None) else np.zeros(self.n_zones)
            dca_s = (ca2 - self.prev_ca2) if (ca2 is not None and self.prev_ca2 is not None) else np.zeros(self.n_zones)
            dqh_s = (q_hvac - self.prev_q_hvac) if (q_hvac is not None and self.prev_q_hvac is not None) else np.zeros(self.n_zones)
            ddT = (dT_obs - self.prev_dT) if (self.prev_dT is not None) else np.zeros(self.n_zones)
            d_qrh = np.abs(dqrh_s)
            d_ca = np.abs(dca_s)
            d_qhvac = np.abs(dqh_s)
            dT_abs = np.abs(dT_obs)

            X = np.column_stack([dqrh_s * 0.01, dca_s * 0.01, dqh_s * 0.01, ddT])

            if dN == 0 and (not is_non_workday) and (7.0 <= hour <= 18.8):
                ok = (dT_abs < 0.50) & (d_qhvac < 1000.0) & (np.abs(dq_c) < 120.0)
                if np.any(ok):
                    Xo = X[ok]
                    yo = dq_c[ok]
                    self.rls_A = 0.997 * self.rls_A + Xo.T @ Xo
                    self.rls_b = 0.997 * self.rls_b + Xo.T @ yo
                    self.rls_n += int(np.sum(ok))
                    if self.rls_n >= 100:
                        self.beta = np.linalg.solve(self.rls_A + np.eye(4) * 20.0, self.rls_b)
                    res0 = dq_c - X @ self.beta
                    if self.n_zones >= 4:
                        res0 = res0 - float(np.median(res0))
                    self.sigma_emp = np.where(
                        ok,
                        np.clip(0.95 * self.sigma_emp + 0.05 * np.abs(res0), 6.0, 40.0),
                        self.sigma_emp,
                    )

            if dN < 0 and self.in_departure_phase and (not self.non_monotonic_day) and (not is_non_workday):
                m = -dN
                dq_dn = self._center_ahu(dq_c - (X @ self.beta if self.rls_n >= 100 else 0.0), m)

                sigma_z = (
                    np.maximum(self.sigma_emp, 8.0)
                    + 0.04 * d_qhvac
                    + 0.03 * d_qrh
                    + 0.25 * d_ca
                    + 25.0 * dT_abs
                )
                is_quiet = (dT_abs < 0.30) & (d_qrh < 120.0) & (d_ca < 40.0) & (d_qhvac < 200.0)

                d_z = np.zeros(self.n_zones, dtype=np.int32)
                rem_cap = np.maximum(0, self.k_occ_est - self.dep_count_today)
                mu = self.q_step
                for _ in range(m):
                    elig = ((rem_cap - d_z) > 0) & (~self.dep_confirmed_empty)
                    if not np.any(elig):
                        break
                    r0 = (dq_dn + mu * d_z) / sigma_z
                    r1 = (dq_dn + mu * (d_z + 1.0)) / sigma_z
                    delta = np.log1p(r1 * r1) - np.log1p(r0 * r0)
                    delta = np.where(elig, delta, float("inf"))
                    best = int(np.argmin(delta))
                    d_z[best] += 1

                is_q_mod = (dT_abs < 0.25) & (d_qrh < 550.0) & (d_ca < 200.0) & (d_qhvac < 600.0) & (self.sigma_emp < 18.0)
                unchosen_quiet = (d_z == 0) & (~self.dep_confirmed_empty) & is_quiet
                unchosen_mod = (d_z == 0) & (~self.dep_confirmed_empty) & is_q_mod
                bg_min = float(np.min(dq_dn[unchosen_quiet])) if np.any(unchosen_quiet) else 0.0
                bg_min_mod = float(np.min(dq_dn[unchosen_mod])) if np.any(unchosen_mod) else 0.0

                if self.k_occ_est >= 3:
                    lo_w, hi_w = -85.0, -50.0
                    bg_thresh, bg_margin = -25.0, 14.0
                elif self.k_occ_est == 2:
                    lo_w, hi_w = -85.0, min(-46.0, max(-50.0, -self.q_step + 14.0))
                    bg_thresh, bg_margin = -28.0, 12.0
                else:
                    lo_w, hi_w = -82.0, min(-46.0, max(-50.0, -self.q_step + 14.0))
                    bg_thresh, bg_margin = -30.0, 10.0

                in_tail = 0.5 < occ_cnt <= 6.5
                for z in np.flatnonzero(d_z > 0):
                    dz = int(d_z[z])
                    dq_per = dq_dn[z] / dz
                    if bg_min <= -45.0 or bg_min_mod <= -45.0:
                        bg_ok = False
                    elif bg_min >= bg_thresh:
                        bg_ok = True
                    else:
                        bg_ok = dq_per <= bg_min - bg_margin
                    c1 = bool(is_quiet[z]) and (lo_w <= dq_per <= hi_w) and bg_ok
                    if dz >= 2:
                        clean = c1 and (dq_per <= -52.0)
                    elif (occ_cnt > 10.5) and (self.rls_n >= 100):
                        c2 = (
                            bool(is_q_mod[z])
                            and (-78.0 <= dq_per <= -50.0)
                            and (bg_min_mod > -28.0)
                            and (dq_per <= bg_min_mod - 22.0)
                        )
                        clean = c1 or c2
                    else:
                        clean = c1
                    if in_tail:
                        strict_step = (
                            (float(dT_abs[z]) < 0.15)
                            and (float(d_qhvac[z]) < 100.0)
                            and (float(d_qrh[z]) < 60.0)
                            and (-80.0 <= dq_per <= -50.0)
                            and (bg_min > -30.0)
                        )
                        clean = clean and strict_step
                    if clean:
                        if m == 1 and bool(is_quiet[z]) and bg_min > -20.0 and (-75.0 <= dq_per <= -45.0):
                            self.q_step = float(np.clip(0.92 * self.q_step + 0.08 * (-dq_per), 52.0, 68.0))
                        self.clean_dep += dz
                        self.dep_count_today[z] += dz
                        if self.dep_count_today[z] > self.k_occ_est:
                            self.k_occ_est = int(self.dep_count_today[z])
                            self.dep_confirmed_empty = self.dep_count_today >= self.k_occ_est
                        elif self.dep_count_today[z] >= self.k_occ_est:
                            self.dep_confirmed_empty[z] = True
                    else:
                        self.noisy_dep += dz

            if self.in_departure_phase and (not self.non_monotonic_day) and (not is_non_workday) and occ_cnt <= 0.5 and self.max_occ_day > 0.5:
                self.dep_confirmed_empty[:] = True

        if q_res is not None:
            self.prev_q_res = q_res.copy()
        if ca2 is not None:
            self.prev_ca2 = ca2.copy()
        if qrh2 is not None:
            self.prev_qrh2 = qrh2.copy()
        if q_hvac is not None:
            self.prev_q_hvac = q_hvac.copy()
        if dT_obs is not None:
            self.prev_dT = dT_obs.copy()
        self.occ_hist.append(occ_cnt)
        if len(self.occ_hist) > 4:
            self.occ_hist.pop(0)


class SmartMPCPolicy:
    """Coupled 2-node physics + Multi-step MPC + Night Flush + Rollout Preheat + 70W Shedding."""

    POST_DEP_START_OFFSET_H = 7.05
    LEAD_MAX_H = 5.5

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec=None,
        params: dict[str, float] | None = None,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec
        self.p: dict[str, float] = dict(DEFAULT_PARAMS)
        if params:
            for k, v in params.items():
                self.p[k] = float(v)

        self.fs = FeatureSpec(building_meta_data)
        m = building_meta_data

        _hs = m.get("heat_source_type")
        self._ashp_hint: bool | None = None
        if _hs is not None:
            self._ashp_hint = str(_hs).strip().upper().startswith(("ASHP", "HEAT_PUMP", "HEATPUMP"))

        self.n_cont = int(m["n_continuous_action"])
        self.n_dis = int(m["n_discrete_action"])
        self.temp_idx = list(m.get("temp_indices", []))
        self.press_idx = list(m.get("pressure_indices", []))
        self.recirc_idx = list(m.get("recirculation_indices", []))
        self.water_idx = list(m.get("water_indices", []))
        self.zone_idx = dict(m.get("zone_action_indices", {}))

        self.morning = float(m.get("morning_start_hour", 6))
        self.evening = float(m.get("evening_start_hour", 19))
        lo_c, hi_c = m.get("comfort_temp_window", (294.0, 297.0))
        self.comfort_lo, self.comfort_hi = float(lo_c), float(hi_c)

        self.supply_lo, self.supply_hi = self._bounds("supply_air_temperature_setpoint", (285.0, 305.0))
        self.press_lo, self.press_hi = self._bounds("static_pressure_setpoint", (0.0, 2000.0))
        self.water_lo, self.water_hi = self._bounds("supply_water_temperature_setpoint", (310.0, 350.0))
        self.dp_lo, self.dp_hi = self._bounds("differential_pressure_setpoint", (0.0, 20.0))

        fs = self.fs
        self.k = fs.n_ahus
        self.zone_slots_dz = [
            (
                self.zone_idx.get(v, {}).get("supply_air_damper_percentage_command"),
                self.zone_idx.get(v, {}).get("reheat_valve_percentage_command"),
            )
            for v in fs.zone_ids
        ]
        self.ahu_zones = [np.flatnonzero(fs.zone_ahu == i) for i in range(self.k)]
        self.area_m2, self.ext_perim_m = _extract_zone_area_ext(m, fs.zone_ids)
        rel_area = float(np.median(self.area_m2)) / np.maximum(self.area_m2, 1.0)
        self._size_w_margin = np.clip(np.sqrt(rel_area), 1.0 / 3.0, 3.0)
        self.has_pump_press = len(self.press_idx) > self.k
        self.has_water = len(self.water_idx) > 0
        self.has_pump_discrete = self.n_dis > self.k
        self.max_elec_w = 80_000.0 * max(self.k, 1)
        self.max_gas_w = 205_000.0 * max(self.k, 1)
        self.reset()

    def reset(self) -> None:
        self._cur_day: int | None = None
        self._last_hour = 0.0
        self._saw_occupant_today = False
        self._weekend_active_today: bool = False
        self._ever_weekend_work: bool = False
        self.fs.reset()
        self._model = TwoNodePhysicsModel(
            self.fs.n_zones,
            area_m2=self.area_m2,
            ext_perim_m=self.ext_perim_m,
        )
        self._ahu_mode: list[str] = ["COAST"] * max(self.k, 1)
        self._pulse_state: list[str] = ["COAST"] * max(self.k, 1)
        self._pulse_steps: list[int] = [0] * max(self.k, 1)
        self._pre_latched: list[bool] = [False] * max(self.k, 1)
        self._pre_need_h_cache: list[int] = [0] * max(self.k, 1)
        self._pre_zone_need_h: list[np.ndarray | None] = [None] * max(self.k, 1)
        self._step_count = 0
        self._prev_t_obs: np.ndarray | None = None
        self._prev_step_hvac: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._prev_oat: float = 290.0
        self._prev_comfort: bool = False
        self._prev_oat_km2: float = 290.0
        self._prev_comfort_km2: bool = False
        self._prev_water: float = 340.0
        self._prev_occ_w: float | np.ndarray = 0.0
        self._prev_occ_w_km2: float | np.ndarray = 0.0
        self._empty_comfort_steps: int = 0
        self._cool_steps_today: int = 0
        self._heat_steps_today: int = 0
        self._was_cooling_day: bool = False
        self._was_heating_day: bool = False
        self._is_ashp: bool = bool(self._ashp_hint) if self._ashp_hint is not None else False
        self._prev_hws_on: bool = False
        self._off_steps_consec: int = 0
        self._dp_ema: float = 0.0
        self._am_cold_gate: list[float] = [0.0] * max(self.k, 1)
        self._am_cooldown: list[int] = [0] * max(self.k, 1)
        self._am_rollback_oat: list[float] = [999.0] * max(self.k, 1)
        self._am_prev_short: list[float | None] = [None] * max(self.k, 1)
        self._am_prev_norm: list[float | None] = [None] * max(self.k, 1)
        self._am_prev_oat: list[float | None] = [None] * max(self.k, 1)
        self._am_cold_sum: list[float] = [0.0] * max(self.k, 1)
        self._am_oat_sum: list[float] = [0.0] * max(self.k, 1)
        self._am_cold_cnt: list[int] = [0] * max(self.k, 1)
        self._am_cold_updated: list[bool] = [False] * max(self.k, 1)
        self._am_gate_fired_today: list[bool] = [False] * max(self.k, 1)
        self._am_rollback_cnt: int = 0
        self._am_fired_days: int = 0
        self._cur_tts: float = 0.0
        self._d_hat: np.ndarray = np.zeros(max(self.fs.n_zones, 1), dtype=np.float64)
        self._last_water_cmd: float | None = None
        self.last_temp_hat: np.ndarray | None = None
        self._occ_tracker = SeventyWattsOccupancyTracker(
            self.fs.n_zones, self.ahu_zones, self.morning, self.evening
        )

    @property
    def name(self) -> str:
        return "smart_mpc"

    def _bounds(self, key: str, default: tuple[float, float]) -> tuple[float, float]:
        norm = self.meta.get("action_normalization_metadata", {}) or {}
        for k, v in norm.items():
            if key in str(k):
                try:
                    return float(v["min_native_value"]), float(v["max_native_value"])
                except (KeyError, TypeError, ValueError):
                    break
        return default

    @staticmethod
    def _scale(value: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        return float(np.clip(2.0 * (value - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    @staticmethod
    def _put(cont: np.ndarray, indices: list[int], i: int, value: float) -> None:
        if i < len(indices):
            cont[indices[i]] = value

    def _clock(self, obs: np.ndarray) -> tuple[float, int]:
        a = self.fs.aux
        if min(a["hod_sin"], a["hod_cos"], a["dow_sin"], a["dow_cos"]) < 0:
            return 12.0, 0
        ang_h = math.atan2(obs[a["hod_sin"]], obs[a["hod_cos"]]) % TWO_PI
        ang_d = math.atan2(obs[a["dow_sin"]], obs[a["dow_cos"]]) % TWO_PI
        return 24.0 * ang_h / TWO_PI, int(math.floor(7.0 * ang_d / TWO_PI + 1e-6)) % 7

    def _outside_air(self, obs: np.ndarray, ahu_i: int = 0, fallback: float = 290.0) -> float:
        if 0 <= ahu_i < self.k and self.fs.ahu_slots[ahu_i]["oat"] >= 0:
            return self.fs._v(obs, self.fs.ahu_slots[ahu_i]["oat"])
        for s in self.fs.ahu_slots:
            if s["oat"] >= 0:
                return self.fs._v(obs, s["oat"])
        return fallback

    def _off_action(self, water_sp: float | None = None) -> dict[str, np.ndarray]:
        cont = np.zeros(self.n_cont, dtype=np.float32)
        for i in self.temp_idx:
            cont[i] = 1.0
        for i in self.press_idx:
            cont[i] = -1.0
        for i in self.recirc_idx:
            cont[i] = 1.0
        w_val = -1.0 if water_sp is None else self._scale(water_sp, self.water_lo, self.water_hi)
        for i in self.water_idx:
            cont[i] = w_val
        for d_i, r_i in self.zone_slots_dz:
            if d_i is not None:
                cont[d_i] = -1.0
            if r_i is not None:
                cont[r_i] = -1.0
        return {
            "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.zeros(self.n_dis, dtype=np.int32),
        }

    def _energy_carbon_cost(self, elec_w: float, gas_w: float, hour_int: int, is_weekend: bool) -> float:
        """Exact normalized energy + carbon cost (0.2*Ne + 0.2*Nc) for 1 step."""
        h = hour_int % 24
        e_price = (16.0 if is_weekend else _WEEKDAY_ELEC_CENTS[h]) * 0.01
        e_carb = _ELEC_CARBON_KG_MWH[h] * 1e-3

        e_cost = elec_w * e_price
        g_cost = gas_w * _GAS_USD_PER_KWH
        max_e_cost = self.max_elec_w * e_price
        max_g_cost = self.max_gas_w * _GAS_USD_PER_KWH
        ne = (e_cost + g_cost) / max(max_e_cost + max_g_cost, 1e-6)

        c_em = elec_w * e_carb + gas_w * _GAS_CARBON_KG_PER_KWH
        max_c_em = self.max_elec_w * e_carb + self.max_gas_w * _GAS_CARBON_KG_PER_KWH
        nc = c_em / max(max_c_em, 1e-6)
        return 0.2 * ne + 0.2 * nc

    @staticmethod
    def _comfort_regret(t_next: np.ndarray, lo: np.ndarray, hi: np.ndarray, n_all_zones: int) -> float:
        dev = np.maximum(0.0, np.maximum(lo - t_next, t_next - hi))
        sf = np.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)
        return 0.6 * float(sf.sum()) / max(n_all_zones, 1)

    def _comfort_regret_sel(
        self,
        t_next: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        sel: np.ndarray,
        rem_fac: float = 1.0,
        occ_w_sel: np.ndarray | None = None,
    ) -> float:
        """Smooth area- & time-scaled persistence: eliminates 0.35 K cliff-edge stalls."""
        dev = np.maximum(0.0, np.maximum(lo - t_next, t_next - hi))
        sf = np.where(dev <= 5.0, dev * 0.2, 1.0 + ((dev - 5.0) * 0.2) ** 2)
        area_fac = np.minimum(np.maximum(self.area_m2[sel] * (1.0 / 60.0), 1.0), 8.0)
        ramp = np.minimum(np.maximum((dev - 0.02) * 4.0, 0.0), 1.0)
        deep = np.minimum(np.maximum((dev - 0.25) * (1.0 / 0.75), 0.0), 1.0)
        persist = 1.0 + rem_fac * area_fac * (1.2 * ramp + 2.5 * deep)
        over_guard = np.maximum(0.0, dev - 4.2)
        guard_pen = 3.0 * over_guard * over_guard
        if occ_w_sel is not None:
            return 0.6 * float(((sf * persist + guard_pen) * occ_w_sel).sum())
        return 0.6 * float((sf * persist + guard_pen).sum()) / max(self.fs.n_zones, 1)

    @staticmethod
    def _reheat_from_req(
        q_rh_req: np.ndarray,
        c_air: np.ndarray,
        t_sup: float,
        t_water_avail: float,
        dp_bar: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert desired reheat W -> (actual q_rh_w, valve [0, 1])."""
        q_rh_req = np.maximum(q_rh_req, 0.0)
        if t_water_avail <= t_sup + 0.2 or dp_bar <= 0.01:
            return np.zeros_like(q_rh_req), np.zeros_like(q_rh_req)
        max_cap = c_air * max(0.0, min(t_water_avail, MAX_DISCHARGE_T) - t_sup)
        q_cap = np.minimum(q_rh_req, max_cap)
        gap_w = max(t_water_avail - t_sup, 0.5)
        c_water_req = q_cap / gap_w
        max_water_cap = WATER_RHO_CP * VAV_KV * math.sqrt(dp_bar) / 3600.0
        rh = np.minimum(np.maximum(c_water_req / max(max_water_cap, 1e-6), 0.0), 1.0)
        c_water = rh * max_water_cap
        eff = np.minimum(1.0, c_water / np.maximum(c_air, 1e-6))
        eff = np.minimum(eff, max(0.0, (MAX_DISCHARGE_T - t_sup) / gap_w))
        q_actual = eff * c_air * gap_w
        return q_actual, rh

    def _extract_step_hvac(
        self,
        obs: np.ndarray,
        ch: dict[str, Any],
        t_start: np.ndarray,
        t_water_in: float,
        oat_bldg: float,
        flow_max: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract exact (c_air, t_sup_true, q_rh_w) for the step that started at t_start."""
        z = ch["zone"]
        a = ch["ahu"]
        p = ch["plant"]
        n = self.fs.n_zones
        c_air_all = np.zeros(n, dtype=np.float64)
        t_sup_all = t_start.copy()
        q_rh_all = np.zeros(n, dtype=np.float64)

        dp_bar = max(float(p["dp"]), 0.0)
        hws_on = p["run"] > 0.5 and dp_bar > 0.01
        damper = np.clip(z["damper"], 0.0, 1.0)
        reheat = np.clip(z["reheat"], 0.0, 1.0)

        for ai in range(self.k):
            sel = self.ahu_zones[ai]
            if sel.size == 0 or a["run"][ai] < 0.5:
                continue
            p_pa = max(float(a["sp"][ai]), MIN_P_PA)
            d_eff = np.maximum(damper[sel], MIN_DAMPER)
            raw_flow = d_eff * flow_max[sel] * math.sqrt(p_pa / P_DESIGN)
            tot_raw = float(np.sum(raw_flow))
            ret_t = float(np.sum(raw_flow * t_start[sel]) / max(tot_raw, 1e-9)) if tot_raw > 0 else float(t_start[sel].mean())
            rec = float(np.clip(a["recirc"][ai], 0.0, MAX_RECIRC))
            oat_i = self._outside_air(obs, ai, fallback=oat_bldg)
            t_mix = rec * ret_t + (1.0 - rec) * oat_i
            t_sp = float(a["temp_sp"][ai]) if a["temp_sp"][ai] > 250.0 else float(a["temp"][ai])
            t_sup_true = min(t_sp, t_mix)

            flow_ratio = min(1.0, 20.0 / tot_raw) if tot_raw > 0.0 else 1.0
            c_air = AIR_RHO_CP * raw_flow * flow_ratio
            c_air_all[sel] = c_air
            t_sup_all[sel] = t_sup_true

            if hws_on and t_water_in > t_sup_true:
                w_flow = reheat[sel] * VAV_KV * math.sqrt(dp_bar) / 3600.0
                c_water = WATER_RHO_CP * w_flow
                eff = np.minimum(1.0, c_water / np.maximum(c_air, 1e-6))
                eff_cap = np.maximum(0.0, (MAX_DISCHARGE_T - t_sup_true) / max(t_water_in - t_sup_true, 1e-6))
                eff = np.minimum(eff, eff_cap)
                q_rh_all[sel] = eff * c_air * (t_water_in - t_sup_true)

        return c_air_all, t_sup_all, q_rh_all

    def _needs_rollout_preheat(
        self,
        t_sel: np.ndarray,
        tm_sel: np.ndarray,
        f_sel: np.ndarray,
        sel: np.ndarray,
        oat_i: float,
        t_water_now: float,
        n_rem: int,
        pre_bias: float = 0.0,
        p_cap_override: float = 0.0,
    ) -> tuple[bool, int, np.ndarray]:
        """Fast coupled-rollout preheat check with deep-freeze extension and per-zone lead steps."""
        ext_cold_window = self._cur_tts > 4.5
        if ext_cold_window:
            off_h = self._off_steps_consec / 12.0
            if not (oat_i < 252.0 or (off_h >= 30.0 and oat_i < 258.0)):
                return False, 0, np.zeros(sel.size, dtype=np.int32)
        max_k = 66 if ext_cold_window else 54
        n_rem = max(1, min(int(n_rem), max_k))

        ca_dt, gm, ua, cm = self._model._params(sel)
        q_int = self._model._q_internal(False, sel, 0.0)
        a22 = cm + gm + ua
        alpha = gm / a22
        g_eff = gm * (1.0 - alpha)
        inv_a22 = 1.0 / a22
        ua_oat = ua * oat_i
        denom_free = ca_dt + g_eff

        ta_w = (ca_dt * t_sel + alpha * (cm * tm_sel + ua_oat) + q_int) / denom_free
        tm_w = (cm * tm_sel + ua_oat + gm * ta_w) * inv_a22

        lo_m = self.comfort_lo + self.p["pre_margin_h"] + pre_bias - (1.5 if ext_cold_window else 0.0)
        hi_m = self.comfort_hi - self.p["pre_margin_c"] - pre_bias
        ta_w_min = float(ta_w.min())
        ta_w_max = float(ta_w.max())

        z_need_h = np.zeros(sel.size, dtype=np.int32)
        if ta_w_min >= lo_m and ta_w_max <= hi_m:
            return False, 0, z_need_h

        if n_rem == 1:
            z_need_h[ta_w < lo_m] = 1
            return True, (1 if ta_w_min < lo_m else 0), z_need_h

        need_heat = False
        need_cool = False
        c_air_max = AIR_RHO_CP * f_sel
        tot_raw_max = float(f_sel.sum())
        scale_max = min(1.0, 20.0 / tot_raw_max) if tot_raw_max > 0.0 else 1.0
        c_air_full = c_air_max * scale_max
        dp_hi = max(self.dp_hi, 1.0)
        c_water_max = WATER_RHO_CP * VAV_KV * math.sqrt(dp_hi) / 3600.0
        f_w = f_sel / max(tot_raw_max, 1e-9)

        # 1) Check heating after waiting 1 step OFF + (n_rem - 1) steps full-capacity heating
        if p_cap_override > 0.0 and oat_i < 273.0 and float(tm_sel.min()) < self.comfort_lo - 4.0 and n_rem <= 24:
            p_lim_h = min(p_cap_override, 900.0) if n_rem <= 6 else min(p_cap_override, P_DESIGN)
            c_air_heat_lim = c_air_full * math.sqrt(p_lim_h / P_DESIGN)
        else:
            c_air_heat_lim = c_air_full * math.sqrt(900.0 / P_DESIGN) if (n_rem <= 6) else c_air_full
        lo_m_h = lo_m + (0.20 if (n_rem <= 6 and float(tm_sel.min()) < self.comfort_lo - 1.5) else 0.0)
        if ta_w_min < lo_m_h + 0.5:
            ta, tm = ta_w.copy(), tm_w.copy()
            tw = self.water_hi if self._is_ashp else max(t_water_now, 298.0)
            reached_h = False
            for _ in range(n_rem - 1):
                if not self._is_ashp:
                    tw = min(self.water_hi, tw + 2.0)
                ret_t = float(np.dot(f_w, ta))
                t_mix = MAX_RECIRC * ret_t + (1.0 - MAX_RECIRC) * oat_i
                t_sup = min(self.supply_hi, t_mix)
                c_air = c_air_heat_lim
                if tw > t_sup + 0.5:
                    c_knee = c_water_max * (tw - t_sup) / max(MAX_DISCHARGE_T - t_sup, 1.0)
                    c_air = np.minimum(c_air_heat_lim, max(c_knee, 1.0))
                gap_w = tw - t_sup
                if gap_w > 0.2:
                    q_max = c_air * max(0.0, min(tw, MAX_DISCHARGE_T) - t_sup)
                    eff = np.minimum(1.0, np.minimum(q_max / (gap_w * np.maximum(c_air, 1e-6)), (MAX_DISCHARGE_T - t_sup) / gap_w))
                    q_rh = eff * c_air * gap_w
                else:
                    q_rh = 0.0
                ta = (ca_dt * ta + alpha * (cm * tm + ua_oat) + q_int + c_air * t_sup + q_rh) / (denom_free + c_air)
                tm = (cm * tm + ua_oat + gm * ta) * inv_a22
                if float(ta.min()) >= lo_m_h:
                    reached_h = True
                    break
            if not reached_h and float(ta.min()) < lo_m_h:
                need_heat = True

        # 2) Check cooling after waiting 1 step OFF + (n_rem - 1) steps cooling
        # Within 1.25h of 06:00, cap pre-cool rollout at P=450 Pa for all buildings to avoid 05:50 fan blasts
        if (not ext_cold_window) and ta_w_max > hi_m - 0.5:
            ta, tm = ta_w.copy(), tm_w.copy()
            reached_c = False
            c_air_cool = c_air_full * math.sqrt(450.0 / P_DESIGN) if (n_rem <= 15) else c_air_full
            for _ in range(n_rem - 1):
                ret_t = float(np.dot(f_w, ta))
                rec = 0.0 if oat_i < ret_t - 0.2 else MAX_RECIRC
                t_mix = rec * ret_t + (1.0 - rec) * oat_i
                t_sup = min(self.supply_lo, t_mix)
                ta = (ca_dt * ta + alpha * (cm * tm + ua_oat) + q_int + c_air_cool * t_sup) / (denom_free + c_air_cool)
                tm = (cm * tm + ua_oat + gm * ta) * inv_a22
                if float(ta.max()) <= hi_m:
                    reached_c = True
                    break
            if not reached_c and float(ta.max()) > hi_m:
                need_cool = True

        # Estimate per-zone heating steps needed from now (for boiler tank pre-warm + per-zone ramp)
        n_need_h = 0
        if ta_w_min < lo_m_h:
            z_need_h = np.where(ta_w < lo_m_h, max_k, 0).astype(np.int32)
            ta_n, tm_n = t_sel.copy(), tm_sel.copy()
            tw = self.water_hi if self._is_ashp else max(t_water_now, 298.0)
            for step_k in range(1, max_k + 1):
                if not self._is_ashp:
                    tw = min(self.water_hi, tw + 2.0)
                ret_t = float(np.dot(f_w, ta_n))
                t_mix = MAX_RECIRC * ret_t + (1.0 - MAX_RECIRC) * oat_i
                t_sup = min(self.supply_hi, t_mix)
                c_air = c_air_heat_lim
                if tw > t_sup + 0.5:
                    c_knee = c_water_max * (tw - t_sup) / max(MAX_DISCHARGE_T - t_sup, 1.0)
                    c_air = np.minimum(c_air_heat_lim, max(c_knee, 1.0))
                gap_w = tw - t_sup
                if gap_w > 0.2:
                    q_max = c_air * max(0.0, min(tw, MAX_DISCHARGE_T) - t_sup)
                    eff = np.minimum(1.0, np.minimum(q_max / (gap_w * np.maximum(c_air, 1e-6)), (MAX_DISCHARGE_T - t_sup) / gap_w))
                    q_rh = eff * c_air * gap_w
                else:
                    q_rh = 0.0
                ta_n = (ca_dt * ta_n + alpha * (cm * tm_n + ua_oat) + q_int + c_air * t_sup + q_rh) / (denom_free + c_air)
                tm_n = (cm * tm_n + ua_oat + gm * ta_n) * inv_a22
                newly_done = (z_need_h == max_k) & (ta_n >= lo_m_h)
                if np.any(newly_done):
                    z_need_h[newly_done] = step_k
                if float(ta_n.min()) >= lo_m_h:
                    n_need_h = step_k
                    break
            else:
                n_need_h = max_k
            if need_heat and n_need_h < n_rem:
                n_need_h = n_rem

        return (need_heat or need_cool), n_need_h, z_need_h

    def _eval_one_candidate(
        self,
        t_sel: np.ndarray,
        tm_sel: np.ndarray,
        f_sel: np.ndarray,
        lo_eff: np.ndarray,
        hi_eff: np.ndarray,
        t_tgt_h: np.ndarray,
        t_tgt_c: np.ndarray,
        sel: np.ndarray,
        oat_i: float,
        t_water_avail: float,
        dp_avail_est: float,
        c_water_max: float,
        is_preheat: bool,
        eval_m: float,
        q_occ_pred: float,
        hour_int: int,
        is_weekend: bool,
        rec: float,
        t_sp: float,
        p_pa: float,
        ret_t: float,
        hm: np.ndarray,
        cm: np.ndarray,
        q_net_h_req: np.ndarray,
        q_net_c_req: np.ndarray,
        has_heat: bool,
        comf_w: float | None = None,
        rem_fac: float = 1.0,
        has_hm: bool | None = None,
        has_cm: bool | None = None,
        occ_w_sel: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, tuple[float, float, float, np.ndarray, np.ndarray, float, np.ndarray]]:
        """Evaluate 1-step coupled outcome for (rec, t_sp, p_pa)."""
        t_mix = rec * ret_t + (1.0 - rec) * oat_i
        t_sup = min(t_sp, t_mix)
        c_air_knee = (
            c_water_max * max(0.0, t_water_avail - t_sup) / max(MAX_DISCHARGE_T - t_sup, 1.0)
            if t_water_avail > t_sup + 0.5 else 0.0
        )
        sqrt_p = math.sqrt(p_pa / P_DESIGN)
        c_air_max = AIR_RHO_CP * f_sel * sqrt_p
        d = np.full(sel.size, MIN_DAMPER, dtype=np.float64)
        q_rh_req = np.zeros(sel.size, dtype=np.float64)
        hm_any = bool(np.any(hm)) if has_hm is None else has_hm
        cm_any = bool(np.any(cm)) if has_cm is None else has_cm

        if hm_any:
            c_min_h_p = q_net_h_req / np.maximum(MAX_DISCHARGE_T - t_tgt_h[hm], 1.5)
            if c_air_knee > 1.0:
                c_min_h_p = np.minimum(c_min_h_p, c_air_knee)
            d[hm] = np.minimum(np.maximum(c_min_h_p / np.maximum(c_air_max[hm], 1e-6), MIN_DAMPER), 1.0)
        if cm_any and t_sup < float(t_tgt_c[cm].min()) - 0.2:
            c_req_c = q_net_c_req / np.maximum(t_tgt_c[cm] - t_sup, 0.3)
            d[cm] = np.minimum(np.maximum(c_req_c / np.maximum(c_air_max[cm], 1e-6), MIN_DAMPER), 1.0)
        elif cm_any:
            d[cm] = 1.0

        raw_flow = d * f_sel * sqrt_p
        tot_raw = float(np.sum(raw_flow))
        ret_t_act = float(np.dot(raw_flow, t_sel) / max(tot_raw, 1e-9)) if tot_raw > 0 else ret_t
        t_mix = rec * ret_t_act + (1.0 - rec) * oat_i
        t_sup = min(t_sp, t_mix)
        c_air = AIR_RHO_CP * raw_flow * (min(1.0, 20.0 / tot_raw) if tot_raw > 0 else 1.0)

        if hm_any:
            q_rh_req[hm] = np.maximum(0.0, q_net_h_req + c_air[hm] * (t_tgt_h[hm] - t_sup))

        if has_heat or t_sup < float(lo_eff.max()) - 1.5:
            nm = ~(hm | cm)
            if np.any(nm) and float(t_sel[nm].min()) < float(lo_eff[nm].max()) + 1.2:
                t_no_rh, _ = self._model.step_coupled(
                    t_sel, tm_sel, oat_i, not is_preheat, c_air, t_sup, np.zeros(sel.size), idx=sel, q_occ_w=q_occ_pred
                )
                anti = nm & (t_no_rh < lo_eff + eval_m)
                if np.any(anti):
                    em_anti = eval_m[anti] if isinstance(eval_m, np.ndarray) else eval_m
                    t_a = lo_eff[anti] + em_anti + 0.03
                    q_net_a = np.maximum(
                        0.0,
                        self._model.req_net_heat(
                            t_sel[anti], t_a, not is_preheat, idx=sel[anti], q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm_sel[anti]
                        ),
                    )
                    q_rh_req[anti] = np.maximum(0.0, q_net_a + c_air[anti] * (t_a - t_sup))

        q_rh_act, _ = self._reheat_from_req(q_rh_req, c_air, t_sup, t_water_avail, dp_avail_est)
        ta_1, tm_1 = self._model.step_coupled(
            t_sel, tm_sel, oat_i, not is_preheat, c_air, t_sup, q_rh_act, idx=sel, q_occ_w=q_occ_pred
        )
        flow_tot = float(np.sum(c_air)) / AIR_RHO_CP
        fan_w = flow_tot * p_pa / FAN_EFF * (2.0 - rec)
        chiller_w = flow_tot * AIR_RHO_CP * max(0.0, t_mix - t_sup) / CHILLER_COP
        gas_w = float(np.sum(q_rh_act))

        c_comf = self._comfort_regret_sel(ta_1, lo_eff + eval_m, hi_eff - eval_m, sel, rem_fac=rem_fac, occ_w_sel=occ_w_sel)
        if self._is_ashp:
            cop_ashp = float(np.clip(3.2 + (oat_i - 280.15) * 0.05, 1.0, 5.0))
            c_ec = self._energy_carbon_cost(fan_w + chiller_w + gas_w / cop_ashp, 0.0, hour_int, is_weekend)
        else:
            c_ec = self._energy_carbon_cost(fan_w + chiller_w, gas_w, hour_int, is_weekend)
        cw = self.p["comf_w"] if comf_w is None else comf_w
        j0 = cw * c_comf + c_ec
        return j0, ta_1, tm_1, (p_pa, t_sp, rec, d, c_air, t_sup, q_rh_req)

    def _rollout_tail_cost(
        self,
        ta: np.ndarray,
        tm: np.ndarray,
        f_sel: np.ndarray,
        lo_eff: np.ndarray,
        hi_eff: np.ndarray,
        t_tgt_h: np.ndarray,
        t_tgt_c: np.ndarray,
        sel: np.ndarray,
        oat_i: float,
        t_water_avail: float,
        dp_avail_est: float,
        c_water_max: float,
        t_sup_hint: float,
        eval_m: float,
        q_occ_pred: float,
        hour_int: int,
        is_weekend: bool,
        h_rem: int,
        comf_w: float | None = None,
        rem_fac: float = 1.0,
        occ_w_sel: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Evaluate closed-loop H_eff-1 continuation steps starting from (ta, tm)."""
        total = 0.0
        gamma = self.p["h_gamma"]
        comf_w = self.p["comf_w"] if comf_w is None else comf_w
        n_zones = self.fs.n_zones
        w_pow = gamma

        for _ in range(h_rem):
            ta_f, tm_f = self._model.step_free_coupled(ta, tm, oat_i, True, idx=sel, q_occ_w=q_occ_pred)
            j_off = comf_w * self._comfort_regret_sel(ta_f, lo_eff + eval_m, hi_eff - eval_m, sel, rem_fac=rem_fac, occ_w_sel=occ_w_sel)
            if j_off <= 1e-9:
                ta, tm = ta_f, tm_f
                w_pow *= gamma
                continue

            hm_k = ta_f < t_tgt_h
            cm_k = (ta_f > t_tgt_c) & (~hm_k)
            ret_k = float(ta.mean())
            rec_k = 0.0 if (np.any(cm_k) and oat_i < ret_k - 0.5) else MAX_RECIRC
            t_mix_k = rec_k * ret_k + (1.0 - rec_k) * oat_i
            t_sup_k = min(t_sup_hint, t_mix_k) if np.any(cm_k) else t_mix_k

            p_req = MIN_P_PA
            q_nh_k = np.zeros(0, dtype=np.float64)
            q_nc_k = np.zeros(0, dtype=np.float64)
            if np.any(hm_k):
                q_nh_k = np.maximum(
                    0.0,
                    self._model.req_net_heat(ta[hm_k], t_tgt_h[hm_k], True, idx=sel[hm_k], q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm[hm_k]),
                )
                c_min_h = q_nh_k / np.maximum(MAX_DISCHARGE_T - t_tgt_h[hm_k], 1.5)
                if t_water_avail > t_sup_k + 0.5:
                    c_knee = c_water_max * max(0.0, t_water_avail - t_sup_k) / max(MAX_DISCHARGE_T - t_sup_k, 1.0)
                    c_min_h = np.minimum(c_min_h, max(c_knee, 1.0))
                r_h = c_min_h / np.maximum(AIR_RHO_CP * f_sel[hm_k], 1e-6)
                p_req = max(p_req, float(P_DESIGN * (float(r_h.max()) ** 2)))
            if np.any(cm_k) and t_sup_k < float(t_tgt_c[cm_k].min()) - 0.2:
                q_nc_k = np.maximum(
                    0.0,
                    -self._model.req_net_heat(ta[cm_k], t_tgt_c[cm_k], True, idx=sel[cm_k], q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm[cm_k]),
                )
                c_req_c = q_nc_k / np.maximum(t_tgt_c[cm_k] - t_sup_k, 0.3)
                r_c = c_req_c / np.maximum(AIR_RHO_CP * f_sel[cm_k], 1e-6)
                p_req = max(p_req, float(P_DESIGN * (float(r_c.max()) ** 2)))
            p_k = float(np.clip(p_req, MIN_P_PA, 2000.0))

            sqrt_p = math.sqrt(p_k / P_DESIGN)
            c_air_max = AIR_RHO_CP * f_sel * sqrt_p
            d_k = np.full(sel.size, MIN_DAMPER, dtype=np.float64)
            q_rh_k = np.zeros(sel.size, dtype=np.float64)
            if np.any(hm_k):
                c_min_h = q_nh_k / np.maximum(MAX_DISCHARGE_T - t_tgt_h[hm_k], 1.5)
                if t_water_avail > t_sup_k + 0.5:
                    c_knee = c_water_max * max(0.0, t_water_avail - t_sup_k) / max(MAX_DISCHARGE_T - t_sup_k, 1.0)
                    c_min_h = np.minimum(c_min_h, max(c_knee, 1.0))
                d_k[hm_k] = np.clip(c_min_h / np.maximum(c_air_max[hm_k], 1e-6), MIN_DAMPER, 1.0)
            if np.any(cm_k) and t_sup_k < float(t_tgt_c[cm_k].min()) - 0.2:
                c_req_c = q_nc_k / np.maximum(t_tgt_c[cm_k] - t_sup_k, 0.3)
                d_k[cm_k] = np.clip(c_req_c / np.maximum(c_air_max[cm_k], 1e-6), MIN_DAMPER, 1.0)
            elif np.any(cm_k):
                d_k[cm_k] = 1.0

            raw_flow = d_k * f_sel * sqrt_p
            tot_raw = float(np.sum(raw_flow))
            c_air_k = AIR_RHO_CP * raw_flow * (min(1.0, 20.0 / tot_raw) if tot_raw > 0 else 1.0)
            if np.any(hm_k):
                q_rh_k[hm_k] = np.maximum(0.0, q_nh_k + c_air_k[hm_k] * (t_tgt_h[hm_k] - t_sup_k))
            q_rh_act_k, _ = self._reheat_from_req(q_rh_k, c_air_k, t_sup_k, t_water_avail, dp_avail_est)

            ta_on, tm_on = self._model.step_coupled(
                ta, tm, oat_i, True, c_air_k, t_sup_k, q_rh_act_k, idx=sel, q_occ_w=q_occ_pred
            )
            flow_tot = float(np.sum(c_air_k)) / AIR_RHO_CP
            fan_w = flow_tot * p_k / FAN_EFF * (2.0 - rec_k)
            chiller_w = flow_tot * AIR_RHO_CP * max(0.0, t_mix_k - t_sup_k) / CHILLER_COP
            gas_w = float(np.sum(q_rh_act_k))
            if self._is_ashp:
                cop_ashp = float(np.clip(3.2 + (oat_i - 280.15) * 0.05, 1.0, 5.0))
                c_ec_k = self._energy_carbon_cost(fan_w + chiller_w + gas_w / cop_ashp, 0.0, hour_int, is_weekend)
            else:
                c_ec_k = self._energy_carbon_cost(fan_w + chiller_w, gas_w, hour_int, is_weekend)
            j_on = (
                comf_w * self._comfort_regret_sel(ta_on, lo_eff + eval_m, hi_eff - eval_m, sel, rem_fac=rem_fac, occ_w_sel=occ_w_sel)
                + c_ec_k
            )
            if j_off <= j_on:
                total += w_pow * j_off
                ta, tm = ta_f, tm_f
            else:
                total += w_pow * j_on
                ta, tm = ta_on, tm_on
            w_pow *= gamma

        return total, tm

    def _optimize_ahu(
        self,
        t_sel: np.ndarray,
        tm_sel: np.ndarray,
        f_sel: np.ndarray,
        lo_eff: np.ndarray,
        hi_eff: np.ndarray,
        sel: np.ndarray,
        oat_i: float,
        t_water_avail: float,
        dp_avail_est: float,
        hour: float,
        hour_int: int,
        is_weekend: bool,
        is_preheat: bool,
        eval_m: float,
        tgt_buf: float,
        q_occ_pred: float,
        dt_shift_ahu: float = 0.0,
        comf_mult_ahu: float = 1.0,
        sat_urgent_pre: np.ndarray | None = None,
        ahu_idx: int = 0,
        occ_w_sel: np.ndarray | None = None,
    ) -> tuple[float, float, float, np.ndarray, np.ndarray, float, np.ndarray] | None:
        """Multi-step coupled MPC optimizer for one AHU with bounded DOB; return None if OFF."""
        old_qd = self._model.q_int_day[sel].copy()
        old_qn = self._model.q_int_night[sel].copy()
        self._model.q_int_day[sel] = np.maximum(0.0, old_qd + self._d_hat[sel])
        self._model.q_int_night[sel] = np.maximum(0.0, old_qn + self._d_hat[sel])
        try:
            return self._optimize_ahu_core(
                t_sel=t_sel,
                tm_sel=tm_sel,
                f_sel=f_sel,
                lo_eff=lo_eff,
                hi_eff=hi_eff,
                sel=sel,
                oat_i=oat_i,
                t_water_avail=t_water_avail,
                dp_avail_est=dp_avail_est,
                hour=hour,
                hour_int=hour_int,
                is_weekend=is_weekend,
                is_preheat=is_preheat,
                eval_m=eval_m,
                tgt_buf=tgt_buf,
                q_occ_pred=q_occ_pred,
                dt_shift_ahu=dt_shift_ahu,
                comf_mult_ahu=comf_mult_ahu,
                sat_urgent_pre=sat_urgent_pre,
                ahu_idx=ahu_idx,
                occ_w_sel=occ_w_sel,
            )
        finally:
            self._model.q_int_day[sel] = old_qd
            self._model.q_int_night[sel] = old_qn

    def _optimize_ahu_core(
        self,
        t_sel: np.ndarray,
        tm_sel: np.ndarray,
        f_sel: np.ndarray,
        lo_eff: np.ndarray,
        hi_eff: np.ndarray,
        sel: np.ndarray,
        oat_i: float,
        t_water_avail: float,
        dp_avail_est: float,
        hour: float,
        hour_int: int,
        is_weekend: bool,
        is_preheat: bool,
        eval_m: float,
        tgt_buf: float,
        q_occ_pred: float,
        dt_shift_ahu: float = 0.0,
        comf_mult_ahu: float = 1.0,
        sat_urgent_pre: np.ndarray | None = None,
        ahu_idx: int = 0,
        occ_w_sel: np.ndarray | None = None,
    ) -> tuple[float, float, float, np.ndarray, np.ndarray, float, np.ndarray] | None:
        """Core multi-step coupled MPC optimizer for one AHU; return None if AHU should be OFF."""
        exempt_pre = np.zeros(sel.size, dtype=bool)
        p_cap_lift_pre = False
        if is_preheat and sat_urgent_pre is not None and np.any(sat_urgent_pre):
            exempt_pre = (lo_eff < t_sel - 0.35) & (~sat_urgent_pre)
            lo_true_pre = np.full(sel.size, self.comfort_lo, dtype=np.float64)
            tts_pre = max(0.0, self.morning - hour)
            lo_tgt_u = lo_true_pre - min(2.2, 0.75 * tts_pre)
            lo_eff = np.where(sat_urgent_pre, lo_tgt_u, np.where(exempt_pre, 250.0, lo_eff))
            p_cap_lift_pre = True

        tf_1, tmf_1 = self._model.step_free_coupled(
            t_sel, tm_sel, oat_i, not is_preheat, idx=sel, q_occ_w=q_occ_pred
        )
        if dt_shift_ahu < -0.05:
            lo_rl = lo_eff
            hi_rl = np.maximum(hi_eff + dt_shift_ahu, lo_eff + 0.40)
        elif dt_shift_ahu > 0.05:
            lo_rl = np.minimum(lo_eff + dt_shift_ahu, hi_eff - 0.40)
            hi_rl = hi_eff
        else:
            lo_rl = lo_eff
            hi_rl = hi_eff

        # Morning 05:50-06:03 cold-slab suction guard
        if self.morning - 0.18 <= hour < self.morning + 0.05:
            cold_slab = tm_sel < lo_rl - 1.2
            if np.any(cold_slab):
                lo_rl = np.where(cold_slab, np.minimum(lo_rl + 0.25, hi_rl - 0.40), lo_rl)

        in_am_crit = (self.morning - 0.25 <= hour <= self.morning + 0.20)
        comf_w_eff = (max(self.p["comf_w"], 2.2) if in_am_crit else self.p["comf_w"]) * comf_mult_ahu
        rem_fac = 1.0 if is_preheat else float(np.clip((self.evening - 0.10 - hour) / 2.5, 0.0, 1.0))

        # Late End-of-Day (18:30-18:54): exact 1.0 comfort weight, zero buffer, linear-slope coast
        if (not is_preheat) and (self.evening - 0.50 <= hour < self.evening - 0.10):
            eval_m = 0.0
            tgt_buf = 0.0
            comf_w_eff = 1.0 * comf_mult_ahu
            rem_h_eod = max(0.0, self.evening - 0.10 - hour)
            if rem_h_eod <= 0.30:
                n_rem_eod = max(1.0, rem_h_eod * 12.0)
                e_elec_eod = self._energy_carbon_cost(1.0, 0.0, hour_int, is_weekend)
                if self._is_ashp:
                    cop_eod = float(np.clip(3.2 + (oat_i - 280.15) * 0.05, 1.0, 5.0))
                    e_gas_eod = e_elec_eod / cop_eod
                else:
                    e_gas_eod = self._energy_carbon_cost(0.0, 1.0, hour_int, is_weekend)
                ca_e, gm_e, ua_e, cm_e = self._model._params(sel)
                g_eff_e = gm_e * (1.0 - gm_e / (cm_e + gm_e + ua_e))
                w_per_k_e = ca_e + g_eff_e
                ret_t_e = float(np.dot(f_sel, t_sel) / max(float(f_sel.sum()), 1e-9))
                w_zone_e = occ_w_sel if occ_w_sel is not None else (1.0 / max(self.fs.n_zones, 1))
                mb_rem_e = 0.12 * w_zone_e * n_rem_eod
                mc_h1_e = e_gas_eod * (1.0 + max(0.0, 0.3 * (ret_t_e - oat_i) / 13.0)) * w_per_k_e
                mc_c1_e = (
                    (e_elec_eod / CHILLER_COP) * (1.0 + max(0.0, 0.3 * (oat_i - ret_t_e) / 10.0)) * w_per_k_e
                    if oat_i > ret_t_e - 0.5
                    else 0.0
                )
                rel_h_e = np.where(
                    (mc_h1_e > mb_rem_e) & (lo_rl - t_sel < 3.0) & (mb_rem_e > 1e-9),
                    np.clip(0.8 * (mc_h1_e / np.maximum(mb_rem_e, 1e-9) - 1.0), 0.0, 1.2),
                    0.0,
                )
                rel_c_e = np.where(
                    (mc_c1_e > mb_rem_e) & (t_sel - hi_rl < 3.0) & (mb_rem_e > 1e-9),
                    np.clip(0.8 * (mc_c1_e / np.maximum(mb_rem_e, 1e-9) - 1.0), 0.0, 1.2),
                    0.0,
                )
                lo_rl = lo_rl - rel_h_e
                hi_rl = hi_rl + rel_c_e
        if (not is_preheat) and (hour >= self.morning + 0.35) and (self.evening - hour > 0.50):
            cold_f = float(np.clip((276.0 - oat_i) / 10.0, 0.0, 1.0))
            hot_f = float(np.clip((oat_i - 302.0) / 5.0, 0.0, 1.0))
            tight_buf = max(self.p["ext_tight_cold"] * cold_f, self.p["ext_tight_hot"] * hot_f)
            tight_em = max(cold_f, hot_f)
            if tight_buf > 0.0:
                tgt_buf = tgt_buf * (1.0 - tight_buf)
            if tight_em > 0.0:
                eval_m = eval_m * (1.0 - tight_em)
        if (not is_preheat) and (hour < self.evening - 0.50):
            w_m = self._size_w_margin[sel]
            eval_m = np.clip(eval_m * w_m, 0.0, 0.15)
            tgt_buf = np.clip(tgt_buf * w_m, 0.0, 0.22)

        force_pulse_charge = False
        ph_dt = float(self.p.get("pulse_hyst_dt", 0.0))
        in_pulse_hyst = (
            ph_dt > 0.05
            and (not is_preheat)
            and (hour >= self.morning + 0.35)
            and (self.evening - hour > 0.50)
            and (oat_i < float(lo_rl.min()) - 2.0)
            and (not bool(np.any(tf_1 > hi_rl - 0.35)))
            and (float(np.min(t_sel - lo_rl)) >= -0.8)
            and (self._is_ashp or t_water_avail >= 316.0)
        )
        if in_pulse_hyst:
            exit_dt = float(self.p.get("pulse_hyst_exit", 0.0))
            if exit_dt <= 0.0:
                exit_dt = 0.85 * ph_dt
            max_st = max(1, int(round(self.p.get("pulse_hyst_max_steps", 6.0))))
            if self._pulse_state[ahu_idx] == "CHARGE":
                if (
                    float(np.min(t_sel - lo_rl)) >= exit_dt
                    or float(np.max(t_sel - hi_rl)) >= -0.30
                    or self._pulse_steps[ahu_idx] >= max_st
                ):
                    self._pulse_state[ahu_idx] = "COAST"
                    self._pulse_steps[ahu_idx] = 0
                else:
                    self._pulse_steps[ahu_idx] += 1
                    lo_rl = np.minimum(lo_rl + ph_dt, hi_rl - 0.35)
                    eval_m = 0.0
                    tgt_buf = 0.0
                    force_pulse_charge = True
            elif self._pulse_state[ahu_idx] == "COAST":
                if float(np.min(tf_1 - lo_rl)) < 0.02:
                    self._pulse_state[ahu_idx] = "CHARGE"
                    self._pulse_steps[ahu_idx] = 1
                    lo_rl = np.minimum(lo_rl + ph_dt, hi_rl - 0.35)
                    eval_m = 0.0
                    tgt_buf = 0.0
                    force_pulse_charge = True
                else:
                    return None
        else:
            self._pulse_state[ahu_idx] = "COAST"
            self._pulse_steps[ahu_idx] = 0

        c_off_0 = comf_w_eff * self._comfort_regret_sel(
            tf_1, lo_rl + eval_m, hi_rl - eval_m, sel, rem_fac=rem_fac, occ_w_sel=occ_w_sel
        )

        H_eff = 1 if is_preheat else max(
            1,
            min(
                int(round(self.p["horizon_steps"])),
                max(1, int(round((self.evening - 0.10 - hour) * 12.0))),
            ),
        )
        if c_off_0 <= 1e-9 and H_eff == 1:
            return None

        thresh_m = np.maximum(eval_m, 0.04)
        has_heat = bool(np.any(tf_1 < lo_rl + thresh_m))
        has_cool = bool(np.any(tf_1 > hi_rl - thresh_m))
        if not has_heat and not has_cool:
            if c_off_0 <= 1e-9:
                return None
            return None

        # Compact linear per-zone target-trim residual + optional online err_ewma trim
        ext_ratio = np.clip(self._model.ua_ext[sel] / np.maximum(self._model.c_air_dt[sel], 1.0), 0.0, 2.0)
        oat_cold = float(np.clip((self.comfort_lo - oat_i) / 30.0, 0.0, 2.0))
        oat_hot = float(np.clip((oat_i - self.comfort_hi) / 15.0, 0.0, 2.0))
        hrs_norm = float(np.clip((self.evening - hour) / 12.0, 0.0, 1.0))
        mass_gap = np.clip((tm_sel - t_sel) / 3.0, -1.0, 1.0)
        bias_trim = -self.p["bias_gain"] * self._model.err_ewma[sel]

        dt_h = np.clip(
            self.p["wh_ext"] * ext_ratio
            + self.p["wh_cold"] * oat_cold
            + self.p["wh_hrs"] * hrs_norm
            + self.p["wh_mass"] * mass_gap
            + bias_trim,
            -0.25,
            0.25,
        )
        dt_c = np.clip(
            self.p["wc_ext"] * ext_ratio
            + self.p["wc_hot"] * oat_hot
            + self.p["wc_hrs"] * hrs_norm
            + self.p["wc_mass"] * mass_gap
            + bias_trim,
            -0.25,
            0.25,
        )

        t_tgt_h = np.minimum(lo_rl + tgt_buf + dt_h, hi_rl - 0.35)
        t_tgt_c = np.maximum(hi_rl - tgt_buf + dt_c, lo_rl + 0.35)
        hm = has_heat & (tf_1 < t_tgt_h)
        cm = has_cool & (tf_1 > t_tgt_c) & (~hm)

        # Online per-zone Marginal Rate of Substitution (MRS) Pareto relaxation
        if (self.p["mrs_gain"] > 1e-6) and (not is_preheat) and (not in_am_crit) and (np.any(hm) or np.any(cm)):
            e_elec = self._energy_carbon_cost(1.0, 0.0, hour_int, is_weekend)
            if self._is_ashp:
                cop_ashp = float(np.clip(3.2 + (oat_i - 280.15) * 0.05, 1.0, 5.0))
                e_gas = e_elec / cop_ashp
            else:
                e_gas = self._energy_carbon_cost(0.0, 1.0, hour_int, is_weekend)
            ca_s, gm_s, ua_s, cm_s = self._model._params(sel)
            g_eff_s = gm_s * (1.0 - gm_s / (cm_s + gm_s + ua_s))
            c_air_nom = AIR_RHO_CP * f_sel * math.sqrt(MIN_P_PA / P_DESIGN) * MIN_DAMPER
            w_per_k = ca_s + g_eff_s + c_air_nom
            area_fac_s = np.minimum(np.maximum(self.area_m2[sel] * (1.0 / 60.0), 1.0), 8.0)
            w_zone = occ_w_sel if occ_w_sel is not None else (1.0 / max(self.fs.n_zones, 1))
            mb_z = 0.12 * w_zone * comf_w_eff * (1.0 + rem_fac * area_fac_s * 1.2)
            mrs_cap = self.p["mrs_max_k"] * (1.5 if rem_fac < 0.15 else 1.0)
            ret_t_nom = float(np.dot(f_sel, t_sel) / max(float(f_sel.sum()), 1e-9))
            t_mix_nom = MAX_RECIRC * ret_t_nom + (1.0 - MAX_RECIRC) * oat_i
            if np.any(hm):
                c_heat_open = (
                    e_gas * np.maximum(MAX_DISCHARGE_T - t_mix_nom, 1.0) / np.maximum(MAX_DISCHARGE_T - t_tgt_h, 1.5)
                    + e_elec * (MIN_P_PA * (2.0 - MAX_RECIRC)) / (FAN_EFF * AIR_RHO_CP * np.maximum(MAX_DISCHARGE_T - t_tgt_h, 1.5))
                )
                q_free_def_h = np.maximum(0.0, (t_tgt_h - tf_1) * w_per_k)
                q_floor_h = c_air_nom * np.maximum(MAX_DISCHARGE_T - t_tgt_h, 1.5)
                open_frac_h = np.clip((q_free_def_h - 0.8 * q_floor_h) / np.maximum(0.4 * q_floor_h, 100.0), 0.0, 1.0)
                mc_h = (e_gas * (1.0 - open_frac_h) + c_heat_open * open_frac_h) * w_per_k
                rho_h = mc_h / np.maximum(mb_z, 1e-9)
                relax_h = np.clip(self.p["mrs_gain"] * np.maximum(0.0, rho_h - 1.0), 0.0, mrs_cap)
                t_tgt_h = np.where(hm, t_tgt_h - relax_h, t_tgt_h)
            if np.any(cm) and oat_i >= ret_t_nom - 0.5:
                t_sup_c_nom = min(self.supply_lo, t_mix_nom)
                c_cool_w = (
                    e_elec
                    * (max(0.0, t_mix_nom - t_sup_c_nom) / CHILLER_COP + MIN_P_PA * (2.0 - MAX_RECIRC) / (FAN_EFF * AIR_RHO_CP))
                    / np.maximum(t_tgt_c - t_sup_c_nom, 1.0)
                )
                mc_c = c_cool_w * w_per_k
                rho_c = mc_c / np.maximum(mb_z, 1e-9)
                relax_c = np.clip(self.p["mrs_gain"] * np.maximum(0.0, rho_c - 1.0), 0.0, mrs_cap)
                t_tgt_c = np.where(cm, t_tgt_c + relax_c, t_tgt_c)
            hm = has_heat & (tf_1 < t_tgt_h)
            cm = has_cool & (tf_1 > t_tgt_c) & (~hm)

        if not np.any(hm) and not np.any(cm):
            if c_off_0 <= 1e-9:
                return None

        ret_t = float(np.dot(f_sel, t_sel) / max(float(f_sel.sum()), 1e-9))
        t_mix_max = MAX_RECIRC * ret_t + (1.0 - MAX_RECIRC) * oat_i
        if not has_cool:
            rt_cands: list[tuple[float, float]] = [(MAX_RECIRC, self.supply_hi)]
            if has_heat and oat_i > ret_t + 0.5:
                rt_cands.append((0.0, self.supply_hi))
        elif oat_i < ret_t - 0.5:
            # Free economizer available: modulate recirculation analytically, never run chiller when oat < t_sp
            rt_cands = [(MAX_RECIRC, self.supply_hi)]
            for t_want in (285.0, 289.5, 293.0):
                if t_want >= t_mix_max - 0.15:
                    continue
                if oat_i <= t_want:
                    rec_free = float(min(max((t_want - oat_i) / max(ret_t - oat_i, 0.5), 0.0), MAX_RECIRC))
                    cand_rt = (rec_free, self.supply_hi)
                else:
                    t_c = float(min(max(t_want, self.supply_lo), self.supply_hi))
                    cand_rt = (0.0, t_c)
                    cand_rec = (MAX_RECIRC, t_c)
                    if all(abs(cand_rec[0] - r0) >= 0.04 or abs(cand_rec[1] - t0) >= 0.3 for r0, t0 in rt_cands):
                        rt_cands.append(cand_rec)
                if all(abs(cand_rt[0] - r0) >= 0.04 or abs(cand_rt[1] - t0) >= 0.3 for r0, t0 in rt_cands):
                    rt_cands.append(cand_rt)
            if oat_i >= 278.0 and all(r0 > 0.05 or t0 < self.supply_hi - 0.5 for r0, t0 in rt_cands):
                rt_cands.append((0.0, self.supply_hi))
        else:
            rt_cands = [(MAX_RECIRC, self.supply_hi)] + [
                (MAX_RECIRC, float(min(max(t, self.supply_lo), self.supply_hi)))
                for t in (285.0, 288.5, 292.0)
                if t < t_mix_max - 0.2
            ]
            if 278.0 <= oat_i < float(t_sel.max()) - 0.6:
                rt_cands.append((0.0, self.supply_hi))

        c_water_max = WATER_RHO_CP * VAV_KV * math.sqrt(max(dp_avail_est, 0.1)) / 3600.0

        p_reqs = [200.0, 450.0, 1000.0, 2000.0]
        has_hm = bool(np.any(hm))
        has_cm = bool(np.any(cm))
        if has_hm:
            q_nh = np.maximum(
                0.0,
                self._model.req_net_heat(
                    t_sel[hm], t_tgt_h[hm], not is_preheat, idx=sel[hm], q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm_sel[hm]
                ),
            )
            c_min_h = q_nh / np.maximum(MAX_DISCHARGE_T - t_tgt_h[hm], 1.5)
            t_mix_nom = MAX_RECIRC * ret_t + (1.0 - MAX_RECIRC) * oat_i
            if t_water_avail > t_mix_nom + 0.5:
                c_knee_nom = c_water_max * max(0.0, t_water_avail - t_mix_nom) / max(MAX_DISCHARGE_T - t_mix_nom, 1.0)
                c_min_h = np.minimum(c_min_h, max(c_knee_nom, 1.0))
            r_h = c_min_h / np.maximum(AIR_RHO_CP * f_sel[hm], 1e-6)
            p_reqs.append(float(np.clip(P_DESIGN * (float(r_h.max()) ** 2), 200.0, 2000.0)))
        if has_cm:
            q_nc = np.maximum(
                0.0,
                -self._model.req_net_heat(
                    t_sel[cm], t_tgt_c[cm], not is_preheat, idx=sel[cm], q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm_sel[cm]
                ),
            )
            c_nom_c = q_nc / np.maximum(t_tgt_c[cm] - self.supply_lo, 0.5)
            r_c = c_nom_c / np.maximum(AIR_RHO_CP * f_sel[cm], 1e-6)
            p_reqs.append(float(np.clip(P_DESIGN * (float(r_c.max()) ** 2), 200.0, 2000.0)))
        p_cands: list[float] = []
        tts_opt = self.morning - hour
        if is_preheat and has_cool and (not has_heat) and tts_opt > 0.12:
            if float(self.p.get("hot_precool_h", 0.0)) > 0.0 and tts_opt > 0.25:
                p_cap = 300.0
            else:
                p_cap = 450.0
        elif is_preheat and (not p_cap_lift_pre) and tts_opt > 0.18:
            p_cap = 350.0
        else:
            p_cap = 2000.0
        for pv in sorted(float(min(max(p, 200.0), p_cap)) for p in p_reqs):
            if not p_cands or abs(pv - p_cands[-1]) > 40.0:
                p_cands.append(pv)

        q_net_h_req = q_nh if has_hm else np.zeros(0, dtype=np.float64)
        q_net_c_req = q_nc if has_cm else np.zeros(0, dtype=np.float64)

        # Stage 1: Fast 1-step coupled screening
        screened: list[tuple[float, np.ndarray, np.ndarray, tuple[float, float, float, np.ndarray, np.ndarray, float, np.ndarray]]] = []
        best_p200 = None
        for rec, t_sp in rt_cands:
            for p_pa in p_cands:
                cand = self._eval_one_candidate(
                    t_sel, tm_sel, f_sel, lo_rl, hi_rl, t_tgt_h, t_tgt_c, sel,
                    oat_i, t_water_avail, dp_avail_est, c_water_max, is_preheat, eval_m,
                    q_occ_pred, hour_int, is_weekend, rec, t_sp, p_pa, ret_t,
                    hm, cm, q_net_h_req, q_net_c_req, has_heat, comf_w=comf_w_eff, rem_fac=rem_fac,
                    has_hm=has_hm, has_cm=has_cm, occ_w_sel=occ_w_sel,
                )
                screened.append(cand)
                if p_pa <= 205.0 and (best_p200 is None or cand[0] < best_p200[0]):
                    best_p200 = cand

        if not screened:
            return None

        screened.sort(key=lambda x: x[0])
        top_cands = screened[:6]
        if best_p200 is not None and all(c[3][0] > 205.0 for c in top_cands):
            top_cands.append(best_p200)

        # Optional pulse-charge candidate at P=200 Pa for multi-step rollout
        pulse_boost = self.p["pulse_boost"]
        if H_eff >= 2 and (not is_preheat) and pulse_boost > 0.05:
            t_tgt_h_p = np.minimum(t_tgt_h + pulse_boost, hi_eff - 0.30)
            t_tgt_c_p = np.maximum(t_tgt_c - pulse_boost, lo_eff + 0.30)
            hm_p = has_heat & (tf_1 < t_tgt_h_p)
            cm_p = has_cool & (tf_1 > t_tgt_c_p) & (~hm_p)
            if np.any(hm_p) or np.any(cm_p):
                rec_p = 0.0 if (has_cool and oat_i < ret_t - 0.5) else MAX_RECIRC
                t_mix_p = rec_p * ret_t + (1.0 - rec_p) * oat_i
                t_sp_p = float(np.clip(286.5 if np.any(cm_p) and t_mix_p > 286.8 else max(t_mix_p, self.supply_hi), self.supply_lo, self.supply_hi))
                qh_p = (
                    np.maximum(0.0, self._model.req_net_heat(t_sel[hm_p], t_tgt_h_p[hm_p], True, idx=sel[hm_p], q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm_sel[hm_p]))
                    if np.any(hm_p) else np.zeros(0, dtype=np.float64)
                )
                qc_p = (
                    np.maximum(0.0, -self._model.req_net_heat(t_sel[cm_p], t_tgt_c_p[cm_p], True, idx=sel[cm_p], q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm_sel[cm_p]))
                    if np.any(cm_p) else np.zeros(0, dtype=np.float64)
                )
                pulse_cand = self._eval_one_candidate(
                    t_sel, tm_sel, f_sel, lo_eff, hi_eff, t_tgt_h_p, t_tgt_c_p, sel,
                    oat_i, t_water_avail, dp_avail_est, c_water_max, False, eval_m,
                    q_occ_pred, hour_int, is_weekend, rec_p, t_sp_p, MIN_P_PA, ret_t,
                    hm_p, cm_p, qh_p, qc_p, has_heat,
                )
                top_cands.append(pulse_cand)

        if H_eff == 1:
            allow_off = (not is_preheat) and (not force_pulse_charge) and (hour >= self.morning + 0.25)
            if allow_off and c_off_0 <= top_cands[0][0]:
                return None
            res_1 = top_cands[0][3]
            if is_preheat and np.any(exempt_pre):
                p_r, tsp_r, rec_r, d_r, ca_r, ts_r, qrh_r = res_1
                res_1 = (p_r, tsp_r, rec_r, np.where(exempt_pre, MIN_DAMPER, d_r), ca_r, ts_r, np.where(exempt_pre, 0.0, qrh_r))
            return res_1

        # Stage 2: Exact H_eff-step coupled rollout + terminal T_m continuation value
        steps_until_eve = max(0.0, (self.evening - hour) * 12.0)
        use_term = (not is_preheat) and (steps_until_eve > H_eff + 0.5)
        rem_frac = float(np.clip((self.evening - hour - H_eff / 12.0) / 10.0, 0.0, 1.0)) if use_term else 0.0
        cm_sel = self._model.cm_dt[sel]
        if self._is_ashp:
            cop_term = float(np.clip(3.2 + (oat_i - 280.15) * 0.05, 1.0, 5.0))
            e_gas_unit = self._energy_carbon_cost(1000.0 / cop_term, 0.0, hour_int, is_weekend) / 1000.0
        else:
            e_gas_unit = self._energy_carbon_cost(0.0, 1000.0, hour_int, is_weekend) / 1000.0
        peak_h = min(hour_int + 2, 18)
        e_cool_unit = self._energy_carbon_cost(1000.0 / CHILLER_COP, 0.0, peak_h, is_weekend) / 1000.0

        def _term_val(tm_end: np.ndarray) -> float:
            if not use_term or rem_frac <= 0.0:
                return 0.0
            d_tm = tm_end - tm_sel
            if has_heat and not has_cool:
                return -self.p["tm_w_heat"] * rem_frac * float(np.sum(cm_sel * d_tm)) * e_gas_unit
            if has_cool and not has_heat:
                return self.p["tm_w_cool"] * rem_frac * float(np.sum(cm_sel * d_tm)) * e_cool_unit
            return 0.0

        allow_off = (not is_preheat) and (not force_pulse_charge) and (hour >= self.morning + 0.25)
        best_obj = float("inf")
        best_res = None

        if allow_off:
            tail_off, tm_end_off = self._rollout_tail_cost(
                tf_1, tmf_1, f_sel, lo_rl, hi_rl, t_tgt_h, t_tgt_c, sel,
                oat_i, t_water_avail, dp_avail_est, c_water_max, top_cands[0][3][5], eval_m,
                q_occ_pred, hour_int, is_weekend, H_eff - 1, comf_w=comf_w_eff, rem_fac=rem_fac, occ_w_sel=occ_w_sel,
            )
            best_obj = c_off_0 + tail_off + _term_val(tm_end_off)
            best_res = None

        for j0, ta_1, tm_1, act_tuple in top_cands:
            tail, tm_end = self._rollout_tail_cost(
                ta_1, tm_1, f_sel, lo_rl, hi_rl, t_tgt_h, t_tgt_c, sel,
                oat_i, t_water_avail, dp_avail_est, c_water_max, act_tuple[5], eval_m,
                q_occ_pred, hour_int, is_weekend, H_eff - 1, comf_w=comf_w_eff, rem_fac=rem_fac, occ_w_sel=occ_w_sel,
            )
            tot_obj = j0 + tail + _term_val(tm_end)
            if tot_obj < best_obj:
                best_obj = tot_obj
                best_res = act_tuple

        if best_res is not None and is_preheat and np.any(exempt_pre):
            p_r, tsp_r, rec_r, d_r, ca_r, ts_r, qrh_r = best_res
            best_res = (p_r, tsp_r, rec_r, np.where(exempt_pre, MIN_DAMPER, d_r), ca_r, ts_r, np.where(exempt_pre, 0.0, qrh_r))
        return best_res

    def get_hl_features(self, obs, ch: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Extract normalized per-AHU (K, 24) and plant (14,) features for Phase-B RL."""
        obs_arr = np.asarray(obs, dtype=np.float64).ravel()
        fs = self.fs
        k = max(self.k, 1)
        if ch is None:
            ch = fs.sample(obs_arr)
        t_obs = ch["zone"]["temp"]
        tm = self._model.t_m if self._model.t_m is not None else t_obs
        oat_bldg = self._outside_air(obs_arr)
        t_water_now = float(ch["plant"]["water"]) if ch["plant"]["water"] > 250.0 else self._prev_water

        aux = fs.aux
        comfort_now = (fs._v(obs_arr, aux["comfort_now"]) > 0.5) if aux["comfort_now"] >= 0 else True
        comfort_soon = (fs._v(obs_arr, aux["comfort_soon"]) > 0.5) if aux.get("comfort_soon", -1) >= 0 else True
        occ_cnt = float(fs._v(obs_arr, aux["occupants"])) if aux["occupants"] >= 0 else 0.0
        occ_frac = float(np.clip(occ_cnt / max(fs.n_zones * 2, 1), 0.0, 2.0))

        hour, day = self._clock(obs_arr)
        is_weekend = 1.0 if day >= 5 else 0.0
        ang_h = TWO_PI * (hour / 24.0)
        sin_h, cos_h = math.sin(ang_h), math.cos(ang_h)
        in_day = 1.0 if ((comfort_now or (not is_weekend and self.morning - 0.10 <= hour)) and hour < self.evening - 0.05) else 0.0
        tts = self.morning - hour
        in_pre_win = 1.0 if ((not in_day) and (not is_weekend) and (0.0 < tts <= self.LEAD_MAX_H)) else 0.0
        tts_norm = float(np.clip(tts / 6.0, -1.0, 2.0))
        tte_norm = float(np.clip((self.evening - hour) / 13.0, -1.0, 2.0))

        h_int = int(hour) % 24
        h2_int = (h_int + 2) % 24
        e_now = 16.0 if is_weekend else float(_WEEKDAY_ELEC_CENTS[h_int])
        e_ahead = 16.0 if is_weekend else float(_WEEKDAY_ELEC_CENTS[h2_int])
        e_price_now_rel = (e_now - 18.0) / 4.0
        e_price_ahead_diff = (e_ahead - e_now) / 4.0
        c_now = float(_ELEC_CARBON_KG_MWH[h_int])
        c_ahead = float(_ELEC_CARBON_KG_MWH[h2_int])
        e_carb_ahead_diff = (c_ahead - c_now) / 10.0

        x_ahu = np.zeros((k, 24), dtype=np.float32)
        for ai in range(self.k):
            sel = self.ahu_zones[ai]
            if sel.size == 0:
                continue
            oat_i = self._outside_air(obs_arr, ai, fallback=oat_bldg)
            t_sel = t_obs[sel]
            tm_sel = tm[sel]
            area_sel = self.area_m2[sel]
            ua_sel = self._model.ua_ext[sel]
            ca_sel = self._model.c_air_dt[sel]
            cm_sel = self._model.cm_dt[sel]
            gm_sel = self._model.g_m[sel]
            row = np.array(
                [
                    sin_h,
                    cos_h,
                    is_weekend,
                    in_day,
                    in_pre_win,
                    1.0 if comfort_soon else 0.0,
                    tts_norm,
                    tte_norm,
                    (oat_i - self.comfort_lo) / 15.0,
                    (oat_i - self.comfort_hi) / 15.0,
                    (float(t_sel.min()) - self.comfort_lo) / 5.0,
                    (float(t_sel.max()) - self.comfort_hi) / 5.0,
                    (float(t_sel.mean()) - 0.5 * (self.comfort_lo + self.comfort_hi)) / 5.0,
                    (float(tm_sel.min()) - self.comfort_lo) / 5.0,
                    (float(tm_sel.max()) - self.comfort_hi) / 5.0,
                    float((tm_sel - t_sel).mean()) / 3.0,
                    math.log1p(float(area_sel.max()) / 100.0),
                    math.log1p(float(area_sel.sum()) / 500.0),
                    float(np.mean(ua_sel / np.maximum(ca_sel, 1.0))),
                    float(np.mean(cm_sel / np.maximum(gm_sel + ua_sel, 1.0))) / 20.0,
                    e_price_now_rel,
                    e_price_ahead_diff,
                    e_carb_ahead_diff,
                    occ_frac,
                ],
                dtype=np.float32,
            )
            x_ahu[ai] = np.clip(np.nan_to_num(row, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

        day_regime = 1.0 if self._was_heating_day else (-1.0 if self._was_cooling_day else 0.0)
        x_plant = np.array(
            [
                sin_h,
                cos_h,
                is_weekend,
                in_day,
                in_pre_win,
                tts_norm,
                tte_norm,
                (oat_bldg - self.comfort_lo) / 15.0,
                (float(t_obs.min()) - self.comfort_lo) / 5.0,
                (float(tm.min()) - self.comfort_lo) / 5.0,
                (t_water_now - 330.0) / 20.0,
                1.0 if self._is_ashp else 0.0,
                occ_frac,
                day_regime,
            ],
            dtype=np.float32,
        )
        x_plant = np.clip(np.nan_to_num(x_plant, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
        return x_ahu, x_plant

    def get_action(
        self,
        obs,
        hl_action: dict[str, Any] | None = None,
        ch: dict[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=np.float64).ravel()
        fs = self.fs
        if fs.n_zones == 0:
            return self._off_action()

        k_safe = max(self.k, 1)
        if hl_action is not None:
            dt_shift_vec = np.clip(np.asarray(hl_action.get("ahu_dt_shift", np.zeros(k_safe)), dtype=np.float64).ravel(), -1.5, 1.5)
            pre_bias_vec = np.clip(np.asarray(hl_action.get("ahu_pre_bias", np.zeros(k_safe)), dtype=np.float64).ravel(), -4.5, 1.5)
            econ_bias_vec = np.clip(np.asarray(hl_action.get("ahu_econ_bias", np.zeros(k_safe)), dtype=np.float64).ravel(), -1.0, 1.0)
            comf_mult_vec = np.clip(np.asarray(hl_action.get("ahu_comf_mult", np.ones(k_safe)), dtype=np.float64).ravel(), 0.25, 3.5)
            water_bias = float(np.clip(hl_action.get("plant_water_bias", 0.0), -1.0, 1.0))
        else:
            dt_shift_vec = np.zeros(k_safe, dtype=np.float64)
            pre_bias_vec = np.zeros(k_safe, dtype=np.float64)
            econ_bias_vec = np.zeros(k_safe, dtype=np.float64)
            comf_mult_vec = np.ones(k_safe, dtype=np.float64)
            water_bias = 0.0

        if ch is None:
            ch = fs.sample(obs)
        z_ch, p_ch = ch["zone"], ch["plant"]
        t_obs = np.nan_to_num(z_ch["temp"], nan=0.5 * (self.comfort_lo + self.comfort_hi), posinf=330.0, neginf=240.0)
        flow_max = np.where(np.isfinite(z_ch["flow"]) & (z_ch["flow"] > 0.05), z_ch["flow"], 2.0)
        oat_bldg = self._outside_air(obs)
        if not math.isfinite(oat_bldg):
            oat_bldg = self._prev_oat
        t_water_now = float(p_ch["water"]) if (math.isfinite(p_ch["water"]) and p_ch["water"] > 250.0) else self._prev_water
        if (
            self._ashp_hint is None
            and (not self._is_ashp)
            and self._step_count >= 1
            and self._last_water_cmd is not None
            and abs(t_water_now - self._last_water_cmd) < 0.5
            and (
                ((not self._prev_hws_on) and (self._prev_water - self._last_water_cmd) > 5.0)
                or ((self._last_water_cmd - self._prev_water) > 15.0)
            )
        ):
            self._is_ashp = True

        a = fs.aux
        comfort_now = (fs._v(obs, a["comfort_now"]) > 0.5) if a["comfort_now"] >= 0 else True
        comfort_soon = (fs._v(obs, a["comfort_soon"]) > 0.5) if a.get("comfort_soon", -1) >= 0 else True
        has_occ_sensor = a["occupants"] >= 0
        raw_occ = float(fs._v(obs, a["occupants"])) if has_occ_sensor else 0.0
        occ_cnt = self._occ_tracker.decode_occ(raw_occ) if has_occ_sensor else 0.0
        occupied = occ_cnt > 0.5
        q_occ_now = 70.0 * max(occ_cnt, 0.0) / max(fs.n_zones, 1)

        hour, day = self._clock(obs)
        is_weekend = day >= 5
        self._cur_tts = self.morning - hour

        if self._cur_day is None or day != self._cur_day or hour < self._last_hour - 12.0:
            if self._cur_day is not None and (self._cool_steps_today + self._heat_steps_today) >= 24:
                self._was_cooling_day = (self._cool_steps_today >= 36) and (self._heat_steps_today < 12)
                self._was_heating_day = self._heat_steps_today >= 24
            self._cool_steps_today = 0
            self._heat_steps_today = 0
            self._cur_day = day
            self._saw_occupant_today = False
            self._weekend_active_today = False
            self._empty_comfort_steps = 0
            self._ahu_mode = ["COAST"] * max(self.k, 1)
            self._pulse_state = ["COAST"] * max(self.k, 1)
            self._pulse_steps = [0] * max(self.k, 1)
            self._pre_latched = [False] * max(self.k, 1)
            self._pre_need_h_cache = [0] * max(self.k, 1)
            self._pre_zone_need_h = [None] * max(self.k, 1)
            self._dp_ema = 0.0
            self._am_cold_sum = [0.0] * max(self.k, 1)
            self._am_oat_sum = [0.0] * max(self.k, 1)
            self._am_cold_cnt = [0] * max(self.k, 1)
            self._am_cold_updated = [False] * max(self.k, 1)
            self._am_gate_fired_today = [False] * max(self.k, 1)
            self._occ_tracker.on_new_day()
        self._last_hour = hour
        if is_weekend and (comfort_soon or comfort_now or occupied):
            self._weekend_active_today = True
            self._ever_weekend_work = True
        is_non_workday = is_weekend and (not self._weekend_active_today) and (not self._ever_weekend_work)
        if occupied and (not is_non_workday) and (self.morning - 0.05 <= hour < self.evening - 0.15):
            self._saw_occupant_today = True
        if comfort_now and (not occupied):
            self._empty_comfort_steps += 1
        else:
            self._empty_comfort_steps = 0

        self._model.init_tm(t_obs)
        assert self._model.t_m is not None
        if self._step_count >= 2 and self._prev_t_obs is not None and self._prev_step_hvac is not None:
            ca2, ts2, qrh2 = self._prev_step_hvac
            ca_dt_d, gm_d, ua_d, cm_d = self._model._params(None)
            g_eff_d = gm_d * (1.0 - gm_d / (cm_d + gm_d + ua_d))
            if has_occ_sensor and self.p.get("use_occ_shedding", 1.0) > 0.5:
                t_pred_0, _ = self._model.step_coupled(
                    self._prev_t_obs,
                    self._model.t_m,
                    self._prev_oat_km2,
                    self._prev_comfort_km2,
                    ca2,
                    ts2,
                    qrh2,
                    q_occ_w=0.0,
                )
                q_res = (t_obs - t_pred_0) * (ca_dt_d + g_eff_d + ca2)
                self._occ_tracker.update(
                    q_res,
                    ca2,
                    qrh2,
                    ts2,
                    self._prev_t_obs,
                    t_obs - self._prev_t_obs,
                    occ_cnt,
                    hour,
                    is_non_workday,
                )
            t_pred_d, _ = self._model.step_coupled(
                self._prev_t_obs,
                self._model.t_m,
                self._prev_oat_km2,
                self._prev_comfort_km2,
                ca2,
                ts2,
                qrh2,
                q_occ_w=self._prev_occ_w_km2,
            )
            err_d = t_obs - t_pred_d
            quiet_d = np.abs(t_obs - self._prev_t_obs) < 1.0
            d_meas = err_d * (ca_dt_d + g_eff_d + ca2)
            lim_d = self.p["dob_max_wm2"] * self.area_m2
            g_dob = self.p["dob_gain"]
            self._d_hat = np.where(
                quiet_d,
                np.clip((1.0 - g_dob) * self._d_hat + g_dob * np.clip(d_meas, -lim_d, lim_d), -lim_d, lim_d),
                self._d_hat,
            )
            self._model.update_pair(
                self._prev_t_obs,
                t_obs,
                self._prev_oat_km2,
                self._prev_comfort_km2,
                ca2,
                ts2,
                qrh2,
                q_occ_w=self._prev_occ_w_km2,
            )
        elif has_occ_sensor and self.p.get("use_occ_shedding", 1.0) > 0.5:
            self._occ_tracker.update(None, None, None, None, None, None, occ_cnt, hour, is_non_workday)

        if self._step_count == 0:
            temp_hat = t_obs.copy()
            tm_hat = self._model.t_m.copy()
            cur_step_hvac = None
        else:
            tw_step_in = t_water_now if self._is_ashp else self._prev_water
            ca1, ts1, qrh1 = self._extract_step_hvac(
                obs, ch, t_obs, tw_step_in, self._prev_oat, flow_max
            )
            temp_hat, tm_hat = self._model.step_coupled(
                t_obs, self._model.t_m, self._prev_oat, self._prev_comfort, ca1, ts1, qrh1, q_occ_w=self._prev_occ_w
            )
            jump = temp_hat - t_obs
            cold_jump = (t_obs < self.comfort_lo - 1.5) & (jump > 2.0)
            if np.any(cold_jump):
                temp_hat = np.where(cold_jump, t_obs + 2.0 + 0.72 * (jump - 2.0), temp_hat)
            cur_step_hvac = (ca1, ts1, qrh1)

        self._prev_oat_km2 = self._prev_oat
        self._prev_comfort_km2 = self._prev_comfort
        self._prev_occ_w_km2 = self._prev_occ_w
        self._prev_t_obs = t_obs.copy()
        self._prev_step_hvac = cur_step_hvac
        self._prev_oat = oat_bldg
        self._prev_comfort = comfort_now
        self._prev_water = t_water_now
        self._prev_occ_w = q_occ_now
        self._step_count += 1

        temp = temp_hat
        self.last_temp_hat = temp_hat.copy()

        in_day = (comfort_now and (hour < self.evening - 0.10 or hour >= self.evening + 0.05)) or (
            (not is_non_workday) and (self.morning - 0.10 <= hour < self.evening - 0.10)
        )
        empty_day_steps = min(max(math.ceil(330.0 / max(fs.n_zones, 1)), 3), 12)
        holiday_release = (
            has_occ_sensor
            and (not is_non_workday)
            and (not self._saw_occupant_today)
            and (not occupied)
            and (self._empty_comfort_steps >= empty_day_steps)
            and (self.morning - 0.10 <= hour < self.evening - 0.10)
        )
        post_dep_off = min(self.POST_DEP_START_OFFSET_H, 0.55 * max(self.evening - self.morning, 2.0))
        post_departure = (
            has_occ_sensor
            and (not is_non_workday)
            and self._saw_occupant_today
            and (not occupied)
            and (hour >= self.morning + post_dep_off)
        )

        am_th = float(self.p.get("am_cold_adapt_th", 0.0))
        if am_th > 0.0 and (not is_non_workday):
            if (self.morning <= hour < self.morning + 1.0) and (occupied or self._saw_occupant_today):
                for ai in range(self.k):
                    sel = self.ahu_zones[ai]
                    if sel.size > 0:
                        self._am_cold_sum[ai] += float(np.mean(np.maximum(0.0, self.comfort_lo - t_obs[sel])))
                        self._am_oat_sum[ai] += self._outside_air(obs, ai, fallback=oat_bldg)
                        self._am_cold_cnt[ai] += 1
            elif (hour >= self.morning + 1.0) and self._saw_occupant_today:
                if any(self._am_gate_fired_today) and not all(self._am_cold_updated):
                    self._am_fired_days += 1
                for ai in range(self.k):
                    if (not self._am_cold_updated[ai]) and self._am_cold_cnt[ai] >= 4:
                        day_short = self._am_cold_sum[ai] / self._am_cold_cnt[ai]
                        oat_am = self._am_oat_sum[ai] / self._am_cold_cnt[ai]
                        norm_short = day_short / max(self.comfort_lo - oat_am, 5.0)
                        if self._am_cooldown[ai] > 0:
                            if (oat_am < self._am_rollback_oat[ai] - 3.0) or (day_short > 2.0 * am_th):
                                self._am_cooldown[ai] = 0
                            else:
                                self._am_cooldown[ai] -= 1
                        rolled_back = False
                        if (
                            self._am_gate_fired_today[ai]
                            and (day_short > am_th)
                            and (self._am_prev_oat[ai] is not None)
                            and (self._am_prev_norm[ai] is not None)
                            and (self._am_prev_short[ai] is not None)
                        ):
                            if oat_am >= self._am_prev_oat[ai] - 3.0:
                                if (norm_short >= 0.92 * self._am_prev_norm[ai]) and (day_short >= 0.92 * self._am_prev_short[ai]):
                                    self._am_cold_gate[ai] = 0.0
                                    self._am_cooldown[ai] = 4
                                    self._am_rollback_oat[ai] = oat_am
                                    self._am_rollback_cnt += 1
                                    rolled_back = True
                        if not rolled_back:
                            if day_short > am_th and self._am_cooldown[ai] == 0:
                                self._am_cold_gate[ai] = min(1.0, self._am_cold_gate[ai] + min(1.0, (day_short - am_th) / 0.15))
                            elif day_short <= am_th:
                                self._am_cold_gate[ai] *= 0.85
                                if self._am_cold_gate[ai] < 0.05:
                                    self._am_cold_gate[ai] = 0.0
                        self._am_prev_short[ai] = day_short
                        self._am_prev_norm[ai] = norm_short
                        self._am_prev_oat[ai] = oat_am
                        self._am_cold_updated[ai] = True

        # Per-AHU latched preheat + quiet boiler tank pre-warm
        pre_ahu = [False] * max(self.k, 1)
        quiet_water_sp: float | None = None
        tts = self.morning - hour
        is_known_holiday = bool(self.meta.get("holidays")) and (not comfort_now) and (not comfort_soon) and (tts <= 0.95)
        if (not in_day) and (not is_non_workday) and (0.0 < tts <= self.LEAD_MAX_H) and (not is_known_holiday):
            tf_c = self._model.predict_free(temp, is_comfort=True, oat=oat_bldg, t_m_override=tm_hat)
            max_need_h = 0.0
            max_cold = 0.0
            max_deep = 0.0
            n_rem = max(1, int(round(tts * 12.0)) - 1)
            use_rollout = self.p["use_rollout_preheat"] > 0.5
            for ai in range(self.k):
                sel = self.ahu_zones[ai]
                if sel.size == 0:
                    continue
                oat_i = self._outside_air(obs, ai, fallback=oat_bldg)
                cg = max(0.0, self.comfort_lo - float(tf_c[sel].min()))
                hg = max(0.0, float(tf_c[sel].max()) - self.comfort_hi)
                area_sc = np.clip(np.sqrt(self.area_m2[sel] / 75.0), 0.90, 2.0)
                deep_z = np.maximum(0.0, (self.comfort_lo - 4.5) - tm_hat[sel])
                eff_deep = float(np.max(deep_z * area_sc)) if cg > 0.15 else 0.0
                hot_z = np.maximum(0.0, tm_hat[sel] - (self.comfort_hi + 3.0))
                eff_hot = float(np.max(hot_z * area_sc)) if hg > 0.15 else 0.0

                if use_rollout:
                    pre_b = float(pre_bias_vec[ai]) if ai < len(pre_bias_vec) else 0.0
                    p_cap_ai = 0.0
                    if am_th > 0.0 and self._am_cold_gate[ai] > 0.05:
                        mean_gap_now = float(np.mean(self.comfort_lo - temp[sel]))
                        if (mean_gap_now > 6.0) or (oat_i < 263.0):
                            p_min = float(self.p.get("am_cold_adapt_p_min", 400.0))
                            p_cap_ai = float(P_DESIGN * ((p_min / P_DESIGN) ** self._am_cold_gate[ai]))
                            self._am_gate_fired_today[ai] = True
                    recheck_now = (tts <= 1.2) or ((self._step_count % 3) == 0)
                    if recheck_now or self._pre_zone_need_h[ai] is None:
                        need_now, n_steps_h, z_need_h = self._needs_rollout_preheat(
                            temp[sel], tm_hat[sel], flow_max[sel], sel, oat_i, t_water_now, n_rem, pre_bias=pre_b, p_cap_override=p_cap_ai
                        )
                        if need_now or (tts <= 0.28 and cg > 2.5):
                            self._pre_latched[ai] = True
                        self._pre_need_h_cache[ai] = n_steps_h
                        self._pre_zone_need_h[ai] = z_need_h
                    else:
                        n_steps_h = self._pre_need_h_cache[ai]
                    need_h = tts if self._pre_latched[ai] else (n_steps_h / 12.0)
                else:
                    need_h = 0.0
                    if cg > 0.15:
                        need_h = max(need_h, float(np.clip(0.17 + 0.06 * eff_deep, 0.17, 2.20)))
                    if hg > 0.15:
                        need_h = max(need_h, float(np.clip(0.17 + 0.09 * eff_hot, 0.17, 1.40)))
                    if need_h > 0.0 and tts <= need_h:
                        self._pre_latched[ai] = True

                hp_h = float(self.p.get("hot_precool_h", 0.0))
                if (
                    hp_h > 0.0
                    and (0.0 < tts <= hp_h)
                    and (oat_i >= self.comfort_hi - 2.0)
                    and (float(temp[sel].max()) > self.comfort_hi + 0.5)
                ):
                    self._pre_latched[ai] = True

                if self._pre_latched[ai]:
                    pre_ahu[ai] = True
                max_need_h = max(max_need_h, need_h)
                max_cold = max(max_cold, cg)
                max_deep = max(max_deep, eff_deep)

            if self.has_water and (not self._is_ashp) and (not any(pre_ahu)) and max_cold > 0.3:
                if max_deep > 4.0:
                    w_need = self.water_hi
                elif oat_bldg > 280.0:
                    w_need = float(np.clip(322.0 + 1.2 * max_cold, 322.0, 330.0))
                else:
                    w_need = float(np.clip(334.0 + 1.5 * max_cold, 334.0, self.water_hi))
                tank_warm_h = max(0.0, w_need - t_water_now) / 30.0
                if tts <= max_need_h + tank_warm_h + 0.08:
                    quiet_water_sp = w_need

        day_active = (in_day and not holiday_release and not post_departure) or (
            occupied and (hour < self.evening - 0.10 or hour >= self.evening + 0.05)
        )
        if not day_active and not any(pre_ahu):
            # Strictly cooling-day-gated Free Night Flush (02:00-05:50, P=200Pa, rec=0.0, chiller=0)
            if (
                (self.p["flush_dt_min"] < 100.0)
                and (not is_non_workday)
                and (0.12 < tts <= 4.0)
                and self._was_cooling_day
                and (not self._was_heating_day)
                and (quiet_water_sp is None)
            ):
                off_act = self._off_action(water_sp=None)
                cont_fl = off_act["continuous_action"]
                disc_fl = off_act["discrete_action"]
                any_fl = False
                dt_min = self.p["flush_dt_min"]
                for ai in range(self.k):
                    sel = self.ahu_zones[ai]
                    if sel.size == 0:
                        continue
                    oat_i = self._outside_air(obs, ai, fallback=oat_bldg)
                    t_sel = temp[sel]
                    tm_sel = tm_hat[sel]
                    econ_b = float(econ_bias_vec[ai]) if ai < len(econ_bias_vec) else 0.0
                    need = (
                        (tm_sel > self.comfort_lo + 0.6)
                        & (t_sel > self.comfort_lo + 0.4)
                        & (t_sel - oat_i > dt_min + econ_b)
                    )
                    if (
                        280.0 < oat_i < self.comfort_hi - 1.5
                        and np.any(need)
                        and float(t_sel.min()) > self.comfort_lo + 0.1
                    ):
                        any_fl = True
                        if ai < len(disc_fl):
                            disc_fl[ai] = 1
                        self._put(cont_fl, self.press_idx, ai, self._scale(MIN_P_PA, self.press_lo, self.press_hi))
                        self._put(cont_fl, self.temp_idx, ai, 1.0)
                        self._put(cont_fl, self.recirc_idx, ai, -1.0)
                        for j, zi in enumerate(sel):
                            d_i, _ = self.zone_slots_dz[zi]
                            d_v = 1.0 if need[j] else MIN_DAMPER
                            if d_i is not None:
                                cont_fl[d_i] = 2.0 * d_v - 1.0
                if any_fl:
                    self._prev_hws_on = False
                    self._off_steps_consec = 0
                    return {
                        "continuous_action": np.clip(cont_fl, -1.0, 1.0).astype(np.float32),
                        "discrete_action": np.clip(disc_fl, 0, 1).astype(np.int32),
                    }
            self._ahu_mode = ["COAST"] * max(self.k, 1)
            self._last_water_cmd = quiet_water_sp if quiet_water_sp is not None else self.water_lo
            self._prev_hws_on = False
            self._off_steps_consec += 1
            return self._off_action(water_sp=quiet_water_sp)

        # Fixes 06:00 lo/hi lag bug: only adopt per-zone bounds well after morning start
        lo = np.full(fs.n_zones, self.comfort_lo, dtype=np.float64)
        hi = np.full(fs.n_zones, self.comfort_hi, dtype=np.float64)
        if comfort_now and hour > self.morning + 0.15:
            zh, zc = z_ch["heat"], z_ch["cool"]
            ok = (
                np.isfinite(zh)
                & np.isfinite(zc)
                & (zh >= self.comfort_lo - 0.5)
                & (zc <= self.comfort_hi + 0.5)
                & (zc - zh > 0.5)
            )
            lo[ok] = zh[ok]
            hi[ok] = zc[ok]

        if self._is_ashp:
            t_water_avail = self.water_hi
            dp_avail_est = self.dp_hi
        else:
            t_water_avail = max(t_water_now, 298.0)
            dp_avail_est = self.dp_hi if t_water_avail > 310.0 else 4.0
        hour_int = int(hour)
        q_occ_pred = q_occ_now if day_active else 0.0

        if hour < self.morning + 0.35:
            eval_m, tgt_buf = self.p["eval_m_am"], self.p["tgt_buf_am"]
        elif self.evening - hour <= 0.50:
            eval_m, tgt_buf = self.p["eval_m_pm"], self.p["tgt_buf_pm"]
        else:
            eval_m, tgt_buf = self.p["eval_m_day"], self.p["tgt_buf_day"]

        cont = np.zeros(self.n_cont, dtype=np.float32)
        disc = np.zeros(self.n_dis, dtype=np.int32)
        damper_all = np.zeros(fs.n_zones, dtype=np.float64)
        c_air_chosen = np.zeros(fs.n_zones, dtype=np.float64)
        t_sup_chosen = np.full(fs.n_zones, 295.0, dtype=np.float64)
        q_rh_req_all = np.zeros(fs.n_zones, dtype=np.float64)

        pm_shed_active = (
            (self.p.get("use_occ_shedding", 1.0) > 0.5)
            and day_active
            and has_occ_sensor
            and self._occ_tracker.in_departure_phase
            and (not self._occ_tracker.non_monotonic_day)
            and (not is_non_workday)
        )
        dep_empty_all = self._occ_tracker.dep_confirmed_empty
        use_occ_w = self.p.get("use_occ_weight", 1.0) > 0.5
        shed_rh = float(self.p.get("shed_relax_h", 4.0))
        shed_rc = float(self.p.get("shed_relax_c", 6.0))
        if self._occ_tracker.k_occ_est >= 3:
            shed_rh = min(shed_rh, 2.5)
            shed_rc = min(shed_rc, 3.5)
        if pm_shed_active:
            n_active_occ = max(int(np.sum(~dep_empty_all)), 1)
            q_occ_pred = np.where(dep_empty_all, 0.0, 70.0 * max(occ_cnt, 0.0) / n_active_occ)
            self._prev_occ_w = q_occ_pred.copy()

        for ai in range(self.k):
            sel = self.ahu_zones[ai]
            if sel.size == 0 or ((not day_active) and (not pre_ahu[ai])):
                self._ahu_mode[ai] = "COAST"
                self._put(cont, self.press_idx, ai, -1.0)
                self._put(cont, self.temp_idx, ai, 1.0)
                self._put(cont, self.recirc_idx, ai, 1.0)
                continue

            t_sel = temp[sel]
            tm_sel = tm_hat[sel]
            f_sel = flow_max[sel]
            lo_sel, hi_sel = lo[sel].copy(), hi[sel].copy()
            oat_i = self._outside_air(obs, ai, fallback=oat_bldg)

            is_preheat = bool(pre_ahu[ai] and not day_active)
            occ_w_sel: np.ndarray | None = None
            if is_preheat and tts > 0.25 and self._pre_zone_need_h[ai] is not None:
                n_rem_z = max(1, int(round(tts * 12.0)) - 1)
                z_nh = self._pre_zone_need_h[ai]
                need_z = (z_nh + 2) >= n_rem_z
                lo_eff = np.where(need_z, lo_sel, np.minimum(lo_sel, t_sel - 0.5))
                hi_eff = hi_sel
            elif is_preheat and (self.p["use_rollout_preheat"] <= 0.5) and tts > self.p["ramp_cut_h"]:
                ramp_relax = min(self.p["ramp_max"], self.p["ramp_slope"] * (tts - self.p["ramp_cut_h"]) * 12.0)
                lo_eff = np.where(t_sel >= lo_sel - 3.5, lo_sel - ramp_relax, lo_sel)
                hi_eff = np.where(t_sel <= hi_sel + 2.5, hi_sel + ramp_relax, hi_sel)
            else:
                lo_eff = lo_sel
                hi_eff = hi_sel

            if is_preheat and tts > 0.18:
                n_rem_h = max(2, int(round(tts * 12.0)) - 1)
                frac = min(1.0, 1.20 / n_rem_h)
                lo_eff = np.minimum(lo_eff, np.maximum(t_sel, lo_eff - (1.0 - frac) * np.maximum(0.0, lo_eff - t_sel)))
                hi_eff = np.maximum(hi_eff, np.minimum(t_sel, hi_eff + (1.0 - frac) * np.maximum(0.0, t_sel - hi_eff)))

            if pm_shed_active and (not is_preheat):
                dep_empty = dep_empty_all[sel]
                if np.any(dep_empty):
                    lo_eff = np.where(dep_empty, lo_eff - shed_rh, lo_eff)
                    hi_eff = np.where(dep_empty, hi_eff + shed_rc, hi_eff)
                if use_occ_w and occ_cnt > 0.5:
                    w_active = float(np.clip(1.0 / n_active_occ, 1.0 / max(fs.n_zones, 1), 0.50))
                    occ_w_sel = np.where(dep_empty, 0.0, w_active)

            # Morning Free-Economizer Slab Pre-Cool (06:00-11:00 on confirmed cooling days)
            if (
                day_active
                and (not is_preheat)
                and self._was_cooling_day
                and (not self._was_heating_day)
                and (self.morning <= hour < min(self.morning + 5.0, self.evening - 4.0))
                and (282.0 < oat_i < self.comfort_hi - 3.5)
                and (float(t_sel.min()) > float(lo_sel.max()) + 0.6)
            ):
                tf_1 = self._model.predict_free(t_sel, True, idx=sel, q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm_sel)
                if float(tf_1.max()) > float(lo_sel.max()) + 0.6:
                    sqrt_p = math.sqrt(MIN_P_PA / P_DESIGN)
                    c_air_max = AIR_RHO_CP * f_sel * sqrt_p
                    t_tgt_ec = lo_sel + self.p["am_econ_tgt"] + (float(econ_bias_vec[ai]) if ai < len(econ_bias_vec) else 0.0)
                    q_ec = np.maximum(
                        0.0,
                        -self._model.req_net_heat(t_sel, t_tgt_ec, True, idx=sel, q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm_sel),
                    )
                    d_ec = np.clip(
                        (q_ec / np.maximum(t_tgt_ec - oat_i, 1.0)) / np.maximum(c_air_max, 1e-6),
                        MIN_DAMPER,
                        1.0,
                    )
                    d_ec = np.where(tf_1 < t_tgt_ec, MIN_DAMPER, d_ec)
                    raw_flow_ec = d_ec * f_sel * sqrt_p
                    tot_raw_ec = float(np.sum(raw_flow_ec))
                    c_air_ec = AIR_RHO_CP * raw_flow_ec * (min(1.0, 20.0 / tot_raw_ec) if tot_raw_ec > 0.0 else 1.0)
                    t_next_ec = self._model.predict_next_implicit(
                        t_sel, True, c_air_ec, oat_i, np.zeros(sel.size), idx=sel, q_occ_w=q_occ_pred, oat=oat_i, t_m_override=tm_sel
                    )
                    if float(np.min(t_next_ec - lo_sel)) >= 0.40 and float(np.max(t_next_ec - hi_sel)) <= -0.05:
                        if ai < len(disc):
                            disc[ai] = 1
                        self._ahu_mode[ai] = "ACTIVE"
                        self._put(cont, self.press_idx, ai, self._scale(MIN_P_PA, self.press_lo, self.press_hi))
                        self._put(cont, self.temp_idx, ai, 1.0)
                        self._put(cont, self.recirc_idx, ai, -1.0)
                        damper_all[sel] = d_ec
                        c_air_chosen[sel] = c_air_ec
                        t_sup_chosen[sel] = oat_i
                        continue

            sat_urgent_pre = None
            if is_preheat and oat_i < 255.0 and self._pre_zone_need_h[ai] is not None:
                z_nh_cur = self._pre_zone_need_h[ai]
                if z_nh_cur.size == sel.size:
                    cand_sat = (z_nh_cur >= 30) & ((lo_sel - t_sel) > 5.5)
                    if np.any(cand_sat):
                        sat_urgent_pre = cand_sat

            res = self._optimize_ahu(
                t_sel=t_sel,
                tm_sel=tm_sel,
                f_sel=f_sel,
                lo_eff=lo_eff,
                hi_eff=hi_eff,
                sel=sel,
                oat_i=oat_i,
                t_water_avail=t_water_avail,
                dp_avail_est=dp_avail_est,
                hour=hour,
                hour_int=hour_int,
                is_weekend=is_weekend,
                is_preheat=is_preheat,
                eval_m=eval_m,
                tgt_buf=tgt_buf,
                q_occ_pred=q_occ_pred,
                dt_shift_ahu=(float(dt_shift_vec[ai]) if (day_active and not is_preheat and ai < len(dt_shift_vec)) else 0.0),
                comf_mult_ahu=(float(comf_mult_vec[ai]) if (day_active and not is_preheat and ai < len(comf_mult_vec)) else 1.0),
                sat_urgent_pre=sat_urgent_pre,
                ahu_idx=ai,
                occ_w_sel=occ_w_sel,
            )
            if res is None:
                self._ahu_mode[ai] = "COAST"
                self._put(cont, self.press_idx, ai, -1.0)
                self._put(cont, self.temp_idx, ai, 1.0)
                self._put(cont, self.recirc_idx, ai, 1.0)
                continue

            self._ahu_mode[ai] = "ACTIVE"
            p_pa, t_sp, rec, d, c_air, t_sup, q_rh_req = res
            if ai < len(disc):
                disc[ai] = 1
            self._put(cont, self.press_idx, ai, self._scale(p_pa, self.press_lo, self.press_hi))
            self._put(cont, self.temp_idx, ai, self._scale(t_sp, self.supply_lo, self.supply_hi))
            self._put(cont, self.recirc_idx, ai, 2.0 * rec - 1.0)
            damper_all[sel] = d
            c_air_chosen[sel] = c_air
            t_sup_chosen[sel] = t_sup
            q_rh_req_all[sel] = q_rh_req

        # Building-wide exact Hot Water Loop solver + evening boiler tank heat harvest
        reheat_all = np.zeros(fs.n_zones, dtype=np.float64)
        if self.has_water:
            cont[self.water_idx[0]] = -1.0
            self._last_water_cmd = self.water_lo
        if self.has_pump_press:
            cont[self.press_idx[self.k]] = -1.0

        if float(q_rh_req_all.max()) > 50.0:
            if self.has_pump_discrete:
                disc[self.k] = 1
            gap_w = np.maximum(t_water_avail - t_sup_chosen, 1.0)
            q_cap_z = c_air_chosen * np.maximum(0.0, min(t_water_avail, MAX_DISCHARGE_T) - t_sup_chosen)
            q_deliv_z = np.minimum(q_rh_req_all, q_cap_z)
            w_flow_req = (q_deliv_z / gap_w) / WATER_RHO_CP
            w_max_needed = float(w_flow_req.max())
            dp_needed = (w_max_needed * 3600.0 / (0.97 * VAV_KV)) ** 2
            dp_cmd = float(np.clip(max(0.05, dp_needed), 0.05, self.dp_hi))
            reheat_all = np.clip(w_flow_req * 3600.0 / (VAV_KV * math.sqrt(dp_cmd)), 0.0, 1.0)
            self._dp_ema = 0.85 * self._dp_ema + 0.15 * dp_cmd

            if self.has_pump_press:
                cont[self.press_idx[self.k]] = self._scale(dp_cmd, self.dp_lo, self.dp_hi)

            if self.has_water:
                q_max_vav = float(q_rh_req_all.max())
                w_min_need = float(np.clip(292.0 + q_max_vav / 450.0, self.water_lo, self.water_hi))
                hrs_left = max(0.0, self.evening - 0.10 - hour)
                tank_hrs = (6.28e6 * max(0.0, t_water_avail - 314.0)) / max(float(q_rh_req_all.sum()) * 3600.0, 1.0)
                if pm_shed_active:
                    active_mask = ~dep_empty_all
                    max_cold_bldg = float(np.max(np.maximum(0.0, lo[active_mask] - temp[active_mask]))) if np.any(active_mask) else 0.0
                else:
                    max_cold_bldg = float(np.max(np.maximum(0.0, lo - temp)))

                if self._is_ashp:
                    w_sp = self.water_hi
                elif hrs_left <= min(1.5 + 0.75 * water_bias, tank_hrs) and t_water_avail > max(315.0, w_min_need) and (max_cold_bldg < 0.5 or (hrs_left <= 0.75 and t_water_avail > max(324.0, w_min_need + 4.0))):
                    w_sp = self.water_lo
                else:
                    w_base = self.p["water_cold_sp"] if oat_bldg < 280.0 else self.p["water_mild_sp"]
                    w_sp = max(w_min_need + 4.0, w_base + 8.0 * water_bias)
                    if max_cold_bldg > 0.5 or t_water_avail < w_min_need + 2.0:
                        w_sp = self.water_hi
                    if float(self.p.get("cold_tw_hold", 0.0)) > 310.0:
                        tw_hold = float(self.p["cold_tw_hold"])
                        if (dp_cmd >= 4.0) or (self._dp_ema >= 3.5) or (oat_bldg < 268.0 and hour < self.morning + 6.0 and dp_cmd >= 1.5):
                            w_sp = max(w_sp, min(self.water_hi, tw_hold + (2.0 if dp_cmd >= 6.0 else 0.0)))
                w_sp = float(np.clip(w_sp, self.water_lo, self.water_hi))
                self._last_water_cmd = w_sp
                cont[self.water_idx[0]] = self._scale(w_sp, self.water_lo, self.water_hi)
            if day_active and (self.morning + 1.0) <= hour < (self.evening - 1.0):
                self._heat_steps_today += 1
        else:
            self._dp_ema *= 0.85
            if day_active and (self.morning + 1.0) <= hour < (self.evening - 1.0) and int(disc[:self.k].sum()) > 0:
                self._cool_steps_today += 1

        for zi, (d_i, r_i) in enumerate(self.zone_slots_dz):
            if d_i is not None:
                cont[d_i] = 2.0 * damper_all[zi] - 1.0
            if r_i is not None:
                cont[r_i] = 2.0 * reheat_all[zi] - 1.0

        cont = np.nan_to_num(cont, nan=0.0, posinf=1.0, neginf=-1.0)
        self._prev_hws_on = bool(self.has_pump_discrete and disc[self.k] > 0)
        if int(disc[:self.k].sum()) == 0:
            self._off_steps_consec += 1
        else:
            self._off_steps_consec = 0
        return {
            "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(disc, 0, 1).astype(np.int32),
        }
