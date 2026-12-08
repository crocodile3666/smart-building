"""SmartMPCPolicy v11.0: SeventyWattsOccupancyTracker + Afternoon Empty-Zone Shedding."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from tools.smart_mpc import (
        AIR_RHO_CP,
        CHILLER_COP,
        FAN_EFF,
        MAX_DISCHARGE_T,
        MAX_RECIRC,
        MIN_DAMPER,
        MIN_P_PA,
        P_DESIGN,
        VAV_KV,
        WATER_RHO_CP,
        SmartMPCPolicy,
    )
    from tools.global_rls_model import GlobalRLSTwoNodeModel, extract_zone_network
except ImportError:
    from smart_mpc import (
        AIR_RHO_CP,
        CHILLER_COP,
        FAN_EFF,
        MAX_DISCHARGE_T,
        MAX_RECIRC,
        MIN_DAMPER,
        MIN_P_PA,
        P_DESIGN,
        VAV_KV,
        WATER_RHO_CP,
        SmartMPCPolicy,
    )
    from global_rls_model import GlobalRLSTwoNodeModel, extract_zone_network


class SeventyWattsOccupancyTracker:
    """100% legal causal per-zone occupancy tracker from 70 W 1-step ΔQ_res spikes."""

    def __init__(self, n_zones: int, ahu_zones: list[np.ndarray]) -> None:
        self.n_zones = max(int(n_zones), 1)
        self.ahu_zones = ahu_zones
        self.reset()

    def reset(self) -> None:
        n = self.n_zones
        self.occ_min_obs = 0.0
        self.n_hat = np.zeros(n, dtype=np.int32)
        self.dep_confirmed_empty = np.zeros(n, dtype=bool)
        self.dep_count_today = np.zeros(n, dtype=np.int32)
        self.never_arr_empty = np.zeros(n, dtype=bool)
        self.prev_q_res: np.ndarray | None = None
        self.prev_ca2: np.ndarray | None = None
        self.prev_qrh2: np.ndarray | None = None
        self.prev_q_hvac: np.ndarray | None = None
        self.occ_hist: list[float] = []
        self.max_occ_day = 0.0
        self.max_occ_ep = 0.0
        self.k_occ_est = 1
        self.k_occ_locked = False
        self.midday_snapped = False
        self.clean_am_ratio = 0.0
        self.clean_arr = 0
        self.noisy_arr = 0
        self.clean_dep = 0
        self.noisy_dep = 0

    def on_new_day(self) -> None:
        self.n_hat[:] = 0
        self.dep_confirmed_empty[:] = False
        self.dep_count_today[:] = 0
        self.never_arr_empty[:] = False
        self.max_occ_day = 0.0
        self.midday_snapped = False
        self.clean_am_ratio = 0.0
        self.clean_arr = 0
        self.noisy_arr = 0
        self.clean_dep = 0
        self.noisy_dep = 0

    def decode_occ(self, raw_occ: float) -> float:
        """Auto-unnormalize building headcount regardless of normalization constant (0 or 125)."""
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
            if (not is_non_workday) and hour >= 12.80 and self.max_occ_day > 0.4 * self.n_zones:
                k_est = max(k_min, int(round(self.max_occ_ep / max(0.906 * self.n_zones, 1.0))))
                self.k_occ_est = k_est
                self.k_occ_locked = True
            else:
                self.k_occ_est = max(self.k_occ_est, k_min)

        if (
            q_res is not None
            and dT_obs is not None
            and self.prev_q_res is not None
            and len(self.occ_hist) >= 2
        ):
            dN = int(round(self.occ_hist[-1] - self.occ_hist[-2]))
            dq = q_res - self.prev_q_res

            dq_c = dq.copy()
            global_med = float(np.median(dq))
            for sel in self.ahu_zones:
                if sel.size >= 4:
                    dq_c[sel] -= float(np.median(dq[sel]))
                elif sel.size > 0:
                    dq_c[sel] -= global_med

            d_qrh = np.abs(qrh2 - self.prev_qrh2) if (qrh2 is not None and self.prev_qrh2 is not None) else np.zeros(self.n_zones)
            d_ca = np.abs(ca2 - self.prev_ca2) if (ca2 is not None and self.prev_ca2 is not None) else np.zeros(self.n_zones)
            d_qhvac = np.abs(q_hvac - self.prev_q_hvac) if (q_hvac is not None and self.prev_q_hvac is not None) else np.zeros(self.n_zones)
            sigma_z = 10.0 + 0.08 * d_qhvac + 0.06 * d_qrh + 0.4 * d_ca + 30.0 * np.abs(dT_obs)
            w_z = 1.0 / (sigma_z * sigma_z)
            is_quiet = (np.abs(dT_obs) < 0.30) & (d_qrh < 120.0) & (d_ca < 40.0) & (d_qhvac < 200.0)
            is_quiet_am = (np.abs(dT_obs) < 0.7) & (d_qrh < 800.0)

            # Case A: Morning Arrivals (5.5 <= hour < 13.15)
            if dN > 0 and (5.5 <= hour < 13.15) and (not is_non_workday):
                cap = self.k_occ_est if self.k_occ_locked else max(2, int(math.ceil(self.max_occ_ep / self.n_zones)) + 1)
                a_z = np.zeros(self.n_zones, dtype=np.int32)
                for _ in range(dN):
                    elig = (self.n_hat + a_z) < cap
                    if not np.any(elig):
                        break
                    delta = 70.0 * w_z * (70.0 * (2.0 * a_z + 1.0) - 2.0 * dq_c)
                    if not self.k_occ_locked:
                        delta = np.where((self.n_hat + a_z) >= 1, delta + w_z * 2100.0, delta)
                    delta = np.where(elig, delta, float("inf"))
                    best = int(np.argmin(delta))
                    a_z[best] += 1
                self.n_hat += a_z
                for z in np.flatnonzero(a_z > 0):
                    az = int(a_z[z])
                    if dq_c[z] >= 25.0 * az and bool(is_quiet_am[z]):
                        self.clean_arr += az
                    else:
                        self.noisy_arr += az

            # Midday Transition Snapshot
            if (not self.midday_snapped) and hour >= 13.0 and (not is_non_workday):
                self.midday_snapped = True
                if self.k_occ_est == 1:
                    self.n_hat = np.clip(self.n_hat, 0, 1)
                self.clean_am_ratio = self.clean_arr / max(self.clean_arr + self.noisy_arr, 1)
                if self.clean_am_ratio >= 0.75 and self.max_occ_day >= 0.5 * self.n_zones:
                    self.never_arr_empty = self.n_hat == 0

            # Case B: Afternoon Departures (hour >= 13.0) - decoupled from morning noise via rem_cap
            if dN < 0 and hour >= 13.0 and (not is_non_workday):
                m = -dN
                d_z = np.zeros(self.n_zones, dtype=np.int32)
                rem_cap = np.maximum(0, self.k_occ_est - self.dep_count_today)
                for _ in range(m):
                    elig = ((rem_cap - d_z) > 0) & (~self.dep_confirmed_empty)
                    if not np.any(elig):
                        break
                    delta = 70.0 * w_z * (2.0 * dq_c + 70.0 * (2.0 * d_z + 1.0))
                    delta = np.where(elig, delta, float("inf"))
                    best = int(np.argmin(delta))
                    d_z[best] += 1

                unchosen_quiet = (d_z == 0) & (~self.dep_confirmed_empty) & is_quiet
                bg_min = float(np.min(dq_c[unchosen_quiet])) if np.any(unchosen_quiet) else 0.0
                if self.k_occ_est >= 2:
                    lo_w, hi_w = -85.0, -46.0
                    bg_thresh, bg_margin = -28.0, 12.0
                else:
                    lo_w, hi_w = -95.0, -38.0
                    bg_thresh, bg_margin = -30.0, 10.0

                for z in np.flatnonzero(d_z > 0):
                    dz = int(d_z[z])
                    self.n_hat[z] = max(0, int(self.n_hat[z]) - dz)
                    dq_per = dq_c[z] / dz
                    bg_ok = True if (bg_min >= bg_thresh) else (dq_per <= bg_min - bg_margin)
                    clean = bool(is_quiet[z]) and (lo_w <= dq_per <= hi_w) and bg_ok
                    if clean:
                        self.clean_dep += dz
                        self.dep_count_today[z] += dz
                        if self.dep_count_today[z] >= self.k_occ_est:
                            self.dep_confirmed_empty[z] = True
                            self.n_hat[z] = 0
                    else:
                        self.noisy_dep += dz

            if hour >= 13.0 and occ_cnt <= 0.5 and self.max_occ_day > 0.5:
                self.n_hat[:] = 0
                self.dep_confirmed_empty[:] = True

        if q_res is not None:
            self.prev_q_res = q_res.copy()
        if ca2 is not None:
            self.prev_ca2 = ca2.copy()
        if qrh2 is not None:
            self.prev_qrh2 = qrh2.copy()
        if q_hvac is not None:
            self.prev_q_hvac = q_hvac.copy()
        self.occ_hist.append(occ_cnt)
        if len(self.occ_hist) > 4:
            self.occ_hist.pop(0)


class SmartMPCv11(SmartMPCPolicy):
    """MPC v11.0: v10.1 physics + 70W causal afternoon empty-zone shedding."""

    POST_DEP_START_OFFSET_H = 7.05

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec=None,
        params: dict[str, float] | None = None,
        relax_h: float = 50.0,
        relax_c: float = 50.0,
        shed_never_arrived: bool = False,
        na_relax_h: float = 3.5,
        na_relax_c: float = 6.0,
        use_occ_weight: bool = False,
        rls_mode: str = "none",
    ) -> None:
        self.relax_h = float(relax_h)
        self.relax_c = float(relax_c)
        self.shed_never_arrived = bool(shed_never_arrived)
        self.na_relax_h = float(na_relax_h)
        self.na_relax_c = float(na_relax_c)
        self.use_occ_weight = bool(use_occ_weight)
        self.rls_mode = str(rls_mode)
        self._net_geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        super().__init__(building_meta_data, action_spec=action_spec, params=params)

    def reset(self) -> None:
        super().reset()
        if self.rls_mode != "none":
            if self._net_geom is None:
                self._net_geom = extract_zone_network(self.meta, self.fs.zone_ids)
            a_m2, ep_m, ip_m, w_int = self._net_geom
            self.area_m2 = a_m2
            self.ext_perim_m = ep_m
            self._model = GlobalRLSTwoNodeModel(
                self.fs.n_zones,
                area_m2=a_m2,
                ext_perim_m=ep_m,
                int_perim_m=ip_m,
                w_int=w_int,
                use_nbr=(self.rls_mode == "grls4"),
                use_zone_hyb=(self.rls_mode == "grls3_hyb"),
            )
        self._occ_tracker = SeventyWattsOccupancyTracker(self.fs.n_zones, self.ahu_zones)

    @property
    def name(self) -> str:
        return "smart_mpc_v11"

    def _comfort_regret_sel_w(
        self,
        t_next: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        sel: np.ndarray,
        rem_fac: float = 1.0,
        occ_w_sel: np.ndarray | None = None,
    ) -> float:
        if occ_w_sel is None:
            return self._comfort_regret_sel(t_next, lo, hi, sel, rem_fac=rem_fac)
        dev = np.maximum(0.0, np.maximum(lo - t_next, t_next - hi))
        sf = np.where(dev <= 5.0, dev * 0.2, 1.0 + ((dev - 5.0) * 0.2) ** 2)
        area_fac = np.minimum(np.maximum(self.area_m2[sel] * (1.0 / 60.0), 1.0), 8.0)
        ramp = np.minimum(np.maximum((dev - 0.02) * 4.0, 0.0), 1.0)
        deep = np.minimum(np.maximum((dev - 0.25) * (1.0 / 0.75), 0.0), 1.0)
        persist = 1.0 + rem_fac * area_fac * (1.2 * ramp + 2.5 * deep)
        over_guard = np.maximum(0.0, dev - 4.2)
        guard_pen = 3.0 * over_guard * over_guard
        return 0.6 * float(((sf * persist + guard_pen) * occ_w_sel).sum())

    def _eval_one_candidate_v11(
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
                    t_a = lo_eff[anti] + eval_m + 0.03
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

        c_comf = self._comfort_regret_sel_w(ta_1, lo_eff + eval_m, hi_eff - eval_m, sel, rem_fac=rem_fac, occ_w_sel=occ_w_sel)
        if self._is_ashp:
            cop_ashp = float(np.clip(3.2 + (oat_i - 280.15) * 0.05, 1.0, 5.0))
            c_ec = self._energy_carbon_cost(fan_w + chiller_w + gas_w / cop_ashp, 0.0, hour_int, is_weekend)
        else:
            c_ec = self._energy_carbon_cost(fan_w + chiller_w, gas_w, hour_int, is_weekend)
        cw = self.p["comf_w"] if comf_w is None else comf_w
        j0 = cw * c_comf + c_ec
        return j0, ta_1, tm_1, (p_pa, t_sp, rec, d, c_air, t_sup, q_rh_req)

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
        old_qd = self._model.q_int_day[sel].copy()
        old_qn = self._model.q_int_night[sel].copy()
        self._model.q_int_day[sel] = np.maximum(0.0, old_qd + self._d_hat[sel])
        self._model.q_int_night[sel] = np.maximum(0.0, old_qn + self._d_hat[sel])
        try:
            return self._optimize_ahu_core_v11(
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

    def _optimize_ahu_core_v11(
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
        exempt_pre = np.zeros(sel.size, dtype=bool)
        p_cap_lift_pre = False
        if is_preheat and sat_urgent_pre is not None and np.any(sat_urgent_pre):
            exempt_pre = (lo_eff < t_sel - 0.35) & (~sat_urgent_pre)
            lo_true_pre = np.full(sel.size, self.comfort_lo, dtype=np.float64)
            tts_pre = max(0.0, self.morning - hour)
            lo_tgt_u = lo_true_pre - min(2.2, 0.75 * tts_pre)
            lo_eff = np.where(sat_urgent_pre, lo_tgt_u, np.where(exempt_pre, 250.0, lo_eff))
            p_cap_lift_pre = True

        tf_1, _ = self._model.step_free_coupled(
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

        if self.morning - 0.18 <= hour < self.morning + 0.05:
            cold_slab = tm_sel < lo_rl - 1.2
            if np.any(cold_slab):
                lo_rl = np.where(cold_slab, np.minimum(lo_rl + 0.25, hi_rl - 0.40), lo_rl)

        in_am_crit = (self.morning - 0.25 <= hour <= self.morning + 0.20)
        comf_w_eff = (max(self.p["comf_w"], 2.2) if in_am_crit else self.p["comf_w"]) * comf_mult_ahu
        rem_fac = 1.0 if is_preheat else float(np.clip((self.evening - 0.10 - hour) / 2.5, 0.0, 1.0))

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
                ret_t_e = float(t_sel.mean())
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

        c_off_0 = comf_w_eff * self._comfort_regret_sel_w(
            tf_1, lo_rl + eval_m, hi_rl - eval_m, sel, rem_fac=rem_fac, occ_w_sel=occ_w_sel
        )

        thresh_m = max(eval_m, 0.04)
        has_heat = bool(np.any(tf_1 < lo_rl + thresh_m))
        has_cool = bool(np.any(tf_1 > hi_rl - thresh_m))
        if not has_heat and not has_cool:
            return None

        # PITFALL FIX 1: use self.comfort_lo / self.comfort_hi (never lo_rl.mean() / hi_rl.mean())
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
            ret_t_nom = float(t_sel.mean())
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

        ret_t = float(t_sel.mean())
        t_mix_max = MAX_RECIRC * ret_t + (1.0 - MAX_RECIRC) * oat_i
        if not has_cool:
            rt_cands: list[tuple[float, float]] = [(MAX_RECIRC, self.supply_hi)]
            if has_heat and oat_i > ret_t + 0.5:
                rt_cands.append((0.0, self.supply_hi))
        elif oat_i < ret_t - 0.5:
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

        screened: list[tuple[float, np.ndarray, np.ndarray, tuple[float, float, float, np.ndarray, np.ndarray, float, np.ndarray]]] = []
        for rec, t_sp in rt_cands:
            for p_pa in p_cands:
                cand = self._eval_one_candidate_v11(
                    t_sel, tm_sel, f_sel, lo_rl, hi_rl, t_tgt_h, t_tgt_c, sel,
                    oat_i, t_water_avail, dp_avail_est, c_water_max, is_preheat, eval_m,
                    q_occ_pred, hour_int, is_weekend, rec, t_sp, p_pa, ret_t,
                    hm, cm, q_net_h_req, q_net_c_req, has_heat, comf_w=comf_w_eff, rem_fac=rem_fac,
                    has_hm=has_hm, has_cm=has_cm, occ_w_sel=occ_w_sel,
                )
                screened.append(cand)

        if not screened:
            return None

        screened.sort(key=lambda x: x[0])
        allow_off = (not is_preheat) and (hour >= self.morning + 0.25)
        if allow_off and c_off_0 <= screened[0][0]:
            return None

        res_1 = screened[0][3]
        if is_preheat and np.any(exempt_pre):
            p_r, tsp_r, rec_r, d_r, ca_r, ts_r, qrh_r = res_1
            res_1 = (p_r, tsp_r, rec_r, np.where(exempt_pre, MIN_DAMPER, d_r), ca_r, ts_r, np.where(exempt_pre, 0.0, qrh_r))
        return res_1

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
        t_obs = z_ch["temp"]
        flow_max = np.where(z_ch["flow"] > 0.05, z_ch["flow"], 2.0)
        oat_bldg = self._outside_air(obs)
        t_water_now = float(p_ch["water"]) if p_ch["water"] > 250.0 else self._prev_water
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
        raw_occ = float(fs._v(obs, a["occupants"])) if a["occupants"] >= 0 else 0.0
        occ_cnt = self._occ_tracker.decode_occ(raw_occ)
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
            self._ahu_mode = ["COAST"] * max(self.k, 1)
            self._pulse_state = ["COAST"] * max(self.k, 1)
            self._pulse_steps = [0] * max(self.k, 1)
            self._pre_latched = [False] * max(self.k, 1)
            self._pre_need_h_cache = [0] * max(self.k, 1)
            self._pre_zone_need_h = [None] * max(self.k, 1)
            self._occ_tracker.on_new_day()
        self._last_hour = hour
        if is_weekend and (comfort_soon or comfort_now or occupied):
            self._weekend_active_today = True
            self._ever_weekend_work = True
        is_non_workday = is_weekend and (not self._weekend_active_today) and (not self._ever_weekend_work)
        if occupied and (not is_non_workday) and (self.morning - 0.05 <= hour < self.evening - 0.15):
            self._saw_occupant_today = True

        self._model.init_tm(t_obs)
        assert self._model.t_m is not None
        if self._step_count >= 2 and self._prev_t_obs is not None and self._prev_step_hvac is not None:
            ca2, ts2, qrh2 = self._prev_step_hvac
            # 1) 70W ΔQ_res occupancy update BEFORE _model.update_pair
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
            ca_dt_d, gm_d, ua_d, cm_d = self._model._params(None)
            g_eff_d = gm_d * (1.0 - gm_d / (cm_d + gm_d + ua_d))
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

            # 2) Exact v10.1 physics DOB + parameter update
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
        else:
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
        hol_wait = float(np.clip(10.0 / max(fs.n_zones, 1), 0.22, 0.55))
        holiday_release = (
            (not is_non_workday)
            and (not self._saw_occupant_today)
            and (not occupied)
            and (hour >= self.morning + hol_wait)
        )
        post_dep_off = min(self.POST_DEP_START_OFFSET_H, 0.65 * max(self.evening - self.morning, 2.0))
        post_departure = (
            (not is_non_workday)
            and self._saw_occupant_today
            and (not occupied)
            and (hour >= self.morning + post_dep_off)
        )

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
                deep_z = np.maximum(0.0, 289.5 - tm_hat[sel])
                eff_deep = float(np.max(deep_z * area_sc)) if cg > 0.15 else 0.0
                hot_z = np.maximum(0.0, tm_hat[sel] - 300.0)
                eff_hot = float(np.max(hot_z * area_sc)) if hg > 0.15 else 0.0

                if use_rollout:
                    pre_b = float(pre_bias_vec[ai]) if ai < len(pre_bias_vec) else 0.0
                    recheck_now = (tts <= 1.2) or ((self._step_count % 3) == 0)
                    if recheck_now or self._pre_zone_need_h[ai] is None:
                        need_now, n_steps_h, z_need_h = self._needs_rollout_preheat(
                            temp[sel], tm_hat[sel], flow_max[sel], sel, oat_i, t_water_now, n_rem, pre_bias=pre_b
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
            self._ahu_mode = ["COAST"] * max(self.k, 1)
            self._last_water_cmd = quiet_water_sp if quiet_water_sp is not None else self.water_lo
            self._prev_hws_on = False
            self._off_steps_consec += 1
            return self._off_action(water_sp=quiet_water_sp)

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

        pm_shed_active = day_active and (hour >= 13.0) and (not is_non_workday)
        dep_empty_all = self._occ_tracker.dep_confirmed_empty
        na_empty_all = self._occ_tracker.never_arr_empty if self.shed_never_arrived else np.zeros(fs.n_zones, dtype=bool)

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
                na_empty = na_empty_all[sel] & (~dep_empty)
                if np.any(dep_empty):
                    lo_eff = np.where(dep_empty, lo_eff - self.relax_h, lo_eff)
                    hi_eff = np.where(dep_empty, hi_eff + self.relax_c, hi_eff)
                if np.any(na_empty):
                    lo_eff = np.where(na_empty, lo_eff - self.na_relax_h, lo_eff)
                    hi_eff = np.where(na_empty, hi_eff + self.na_relax_c, hi_eff)
                if self.use_occ_weight and occ_cnt > 0.5:
                    w_active = float(np.clip(1.0 / max(occ_cnt, 1.0), 1.0 / max(fs.n_zones, 1), 0.50))
                    occ_w_sel = np.where(dep_empty | na_empty, 0.0, w_active)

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

            if self.has_pump_press:
                cont[self.press_idx[self.k]] = self._scale(dp_cmd, self.dp_lo, self.dp_hi)

            if self.has_water:
                q_max_vav = float(q_rh_req_all.max())
                w_min_need = float(np.clip(292.0 + q_max_vav / 450.0, self.water_lo, self.water_hi))
                hrs_left = max(0.0, self.evening - 0.10 - hour)
                tank_hrs = (6.28e6 * max(0.0, t_water_avail - 314.0)) / max(float(q_rh_req_all.sum()) * 3600.0, 1.0)
                # PITFALL FIX 2: compute max_cold_bldg ONLY over non-empty zones in the afternoon
                if pm_shed_active:
                    active_mask = ~(dep_empty_all | na_empty_all)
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
                w_sp = float(np.clip(w_sp, self.water_lo, self.water_hi))
                self._last_water_cmd = w_sp
                cont[self.water_idx[0]] = self._scale(w_sp, self.water_lo, self.water_hi)
            if day_active and (self.morning + 1.0) <= hour < (self.evening - 1.0):
                self._heat_steps_today += 1
        elif day_active and (self.morning + 1.0) <= hour < (self.evening - 1.0) and int(disc[:self.k].sum()) > 0:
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
