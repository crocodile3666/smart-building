"""Building-Wide Shared-Material Global RLS 2-Node Twin (with optional inter-zone coupling & hybrid trim)."""
from __future__ import annotations

import re
from typing import Any

import numpy as np


def extract_zone_network(
    building_meta_data: dict[str, Any], zone_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-zone area [m^2], exterior/interior perimeters [m], and shared wall lengths W_int [m]."""
    n = len(zone_ids)
    area_m2 = np.full(n, 60.0, dtype=np.float64)
    ext_perim_m = np.full(n, 8.0, dtype=np.float64)
    int_perim_m = np.full(n, 24.0, dtype=np.float64)
    w_int = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return area_m2, ext_perim_m, int_perim_m, w_int

    zm = building_meta_data.get("zone_map")
    if zm is None:
        zm = building_meta_data.get("floor_plan")
    if zm is None:
        return area_m2, ext_perim_m, int_perim_m, w_int

    zm = np.asarray(zm)
    try:
        from scipy import ndimage as ndi

        labels, n_comp = ndi.label(zm == 0, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        ext_mask = ndi.binary_dilation(zm == 2, iterations=3)
    except Exception:
        return area_m2, ext_perim_m, int_perim_m, w_int

    if n_comp <= 0:
        return area_m2, ext_perim_m, int_perim_m, w_int

    cid_to_idx: dict[int, int] = {}
    for i, zid in enumerate(zone_ids):
        m = re.search(r"(\d+)$", zid)
        if m:
            cid_to_idx[int(m.group(1))] = i

    h_img, w_img = labels.shape
    slices = ndi.find_objects(labels)
    struct_3 = np.ones((7, 7), dtype=bool)
    for cid, sl in enumerate(slices, start=1):
        if sl is None or cid not in cid_to_idx:
            continue
        zi = cid_to_idx[cid]
        sub = labels[sl] == cid
        area_px = float(sub.sum())
        if area_px <= 0.0:
            continue
        boundary = sub & ~ndi.binary_erosion(sub)
        ext_b = boundary & ext_mask[sl]
        ext_px = float(ext_b.sum())
        int_px = float((boundary & ~ext_b).sum())
        area_m2[zi] = float(np.clip(area_px * 0.04, 15.0, 2000.0))
        ext_perim_m[zi] = float(ext_px * 0.20)
        int_perim_m[zi] = float(int_px * 0.20)

        r0 = max(0, sl[0].start - 3)
        r1 = min(h_img, sl[0].stop + 3)
        c0 = max(0, sl[1].start - 3)
        c1 = min(w_img, sl[1].stop + 3)
        lbl_pad = labels[r0:r1, c0:c1]
        sub_pad = lbl_pad == cid
        dil = ndi.binary_dilation(sub_pad, structure=struct_3) & (~sub_pad)
        nbrs = lbl_pad[dil]
        nbrs = nbrs[(nbrs > 0) & (nbrs != cid)]
        if nbrs.size > 0:
            uniq, cnts = np.unique(nbrs, return_counts=True)
            for nb_cid, cnt in zip(uniq, cnts):
                nb_idx = cid_to_idx.get(int(nb_cid))
                if nb_idx is not None and nb_idx != zi:
                    w_int[zi, nb_idx] += float(cnt) * (0.20 / 3.0)

    w_int = 0.5 * (w_int + w_int.T)
    np.fill_diagonal(w_int, 0.0)
    return area_m2, ext_perim_m, int_perim_m, w_int


class GlobalRLSTwoNodeModel:
    """Drop-in 2-node twin identifying building-wide shared material scalars via Global RLS."""

    def __init__(
        self,
        n_zones: int,
        area_m2: np.ndarray | None = None,
        ext_perim_m: np.ndarray | None = None,
        int_perim_m: np.ndarray | None = None,
        w_int: np.ndarray | None = None,
        use_nbr: bool = False,
        use_zone_hyb: bool = False,
    ) -> None:
        self.use_nbr = bool(use_nbr)
        self.use_zone_hyb = bool(use_zone_hyb)
        self.n_zones = max(int(n_zones), 1)
        self.reset(
            self.n_zones,
            area_m2=area_m2,
            ext_perim_m=ext_perim_m,
            int_perim_m=int_perim_m,
            w_int=w_int,
        )

    def reset(
        self,
        n_zones: int | None = None,
        area_m2: np.ndarray | None = None,
        ext_perim_m: np.ndarray | None = None,
        int_perim_m: np.ndarray | None = None,
        w_int: np.ndarray | None = None,
    ) -> None:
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

        if int_perim_m is not None and len(int_perim_m) == n:
            self.int_perim_m = np.maximum(np.asarray(int_perim_m, dtype=np.float64), 0.0)
        else:
            perim_est = np.maximum(self.ext_perim_m, 4.0 * np.sqrt(self.area_m2))
            self.int_perim_m = np.maximum(0.0, perim_est - self.ext_perim_m)

        if w_int is not None and w_int.shape == (n, n):
            self.w_int = np.maximum(np.asarray(w_int, dtype=np.float64), 0.0)
        else:
            self.w_int = np.zeros((n, n), dtype=np.float64)
        self.w_row_sum = self.w_int.sum(axis=1)

        self.c_air_dt = 12.06 * self.area_m2
        self.g_m_init = 5.0 * self.area_m2 + 12.0 * self.int_perim_m + 9.0 * self.ext_perim_m
        self.ua_init = 4.5 * self.ext_perim_m
        self.cm_init = 600.0 * self.area_m2
        self.q_int_day = 10.0 * self.area_m2
        self.q_int_night = 2.0 * self.area_m2

        self.theta_gm = 1.0
        self.theta_ua = 1.0
        self.theta_cm = 1.0
        self.theta_nbr = 2.5 if self.use_nbr else 0.0

        self.rho_gm = np.ones(n, dtype=np.float64)
        self.rho_ua = np.ones(n, dtype=np.float64)
        self.rho_cm = np.ones(n, dtype=np.float64)

        self._info_a0 = np.diag([10.0, 10.0])
        self._theta_a0 = np.array([1.0, 2.5], dtype=np.float64)
        self._info_a = self._info_a0.copy()
        self._rhs_a = self._info_a0 @ self._theta_a0

        self._info_m0 = np.diag([12.0, 12.0])
        self._theta_m0 = np.array([1.0, 1.0], dtype=np.float64)
        self._info_m = self._info_m0.copy()
        self._rhs_m = self._info_m0 @ self._theta_m0

        self.t_m: np.ndarray | None = None
        self.t_a_ref: np.ndarray | None = None
        self.err_ewma = np.zeros(n, dtype=np.float64)
        self.n_updates = 0
        self._sync_params()

    def _sync_params(self) -> None:
        self.g_m = self.theta_gm * self.g_m_init * self.rho_gm
        self.ua_ext = self.theta_ua * self.ua_init * self.rho_ua
        self.cm_dt = self.theta_cm * self.cm_init * self.rho_cm

    def init_tm(self, t_obs: np.ndarray) -> None:
        t_arr = np.asarray(t_obs, dtype=np.float64)
        if self.t_m is None:
            self.t_m = t_arr.copy()
        if self.t_a_ref is None:
            self.t_a_ref = t_arr.copy()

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

    def _q_internal(self, is_comfort: bool, idx: np.ndarray | None, q_occ_w: float) -> np.ndarray:
        q_int = self.q_int_day if is_comfort else self.q_int_night
        if idx is not None:
            q_int = q_int[idx]
        return q_int + q_occ_w

    def _q_nbr(self, t_start: np.ndarray, idx: np.ndarray | None) -> np.ndarray | float:
        if (not self.use_nbr) or self.theta_nbr <= 1e-6:
            return 0.0
        if idx is None:
            return self.theta_nbr * (self.w_int @ t_start - self.w_row_sum * t_start)
        if self.t_a_ref is None:
            t_full = np.full(self.n_zones, float(np.mean(t_start)), dtype=np.float64)
        else:
            t_full = self.t_a_ref.copy()
        t_full[idx] = t_start
        return self.theta_nbr * (self.w_int[idx] @ t_full - self.w_row_sum[idx] * t_start)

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
        ca_dt, gm, ua, cm = self._params(idx)
        q_int = self._q_internal(is_comfort, idx, q_occ_w)
        q_nbr = self._q_nbr(t_start, idx)
        a22 = cm + gm + ua
        alpha = gm / a22
        g_eff = gm * (1.0 - alpha)
        q_m = alpha * (cm * t_m_start + ua * oat)
        t_a_next = (ca_dt * t_start + q_m + q_int + q_nbr + c_air * t_sup + q_rh_w) / (ca_dt + g_eff + c_air)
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
        ca_dt, gm, ua, cm = self._params(idx)
        q_int = self._q_internal(is_comfort, idx, q_occ_w)
        q_nbr = self._q_nbr(t_start, idx)
        a22 = cm + gm + ua
        alpha = gm / a22
        g_eff = gm * (1.0 - alpha)
        q_m = alpha * (cm * t_m_start + ua * oat)
        t_a_next = (ca_dt * t_start + q_m + q_int + q_nbr) / (ca_dt + g_eff)
        t_m_next = (cm * t_m_start + ua * oat + gm * t_a_next) / a22
        return t_a_next, t_m_next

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
        ca_dt, gm, ua, cm = self._params(idx)
        tm = self._tm_val(t_start, idx, t_m_override)
        q_int = self._q_internal(is_comfort, idx, q_occ_w)
        q_nbr = self._q_nbr(t_start, idx)
        a22 = cm + gm + ua
        alpha = gm / a22
        g_eff = gm * (1.0 - alpha)
        q_m = alpha * (cm * tm + ua * oat)
        return ca_dt * (t_target - t_start) + g_eff * t_target - q_m - q_int - q_nbr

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
        self.init_tm(t_start)
        assert self.t_m is not None
        dT_actual = t_end - t_start
        valid = np.abs(dT_actual) < 6.0
        if not np.any(valid):
            self.t_a_ref = t_end.copy()
            return

        t_pred_1, _ = self.step_coupled(
            t_start, self.t_m, oat_start, is_comfort_start, c_air, t_sup, q_rh_w, q_occ_w=q_occ_w
        )
        quiet = valid & (np.abs(dT_actual) < 0.5)
        if np.any(quiet):
            err_clip = np.clip(t_end[quiet] - t_pred_1[quiet], -0.35, 0.35)
            self.err_ewma[quiet] = np.clip(0.95 * self.err_ewma[quiet] + 0.05 * err_clip, -0.35, 0.35)

        q_int = self._q_internal(is_comfort_start, None, q_occ_w)
        q_nbr_cur = self._q_nbr(t_start, None)
        tm_pred = (self.cm_dt * self.t_m + self.g_m * t_end + self.ua_ext * oat_start) / (
            self.cm_dt + self.g_m + self.ua_ext
        )

        scale = np.maximum(self.area_m2, 20.0)

        # 1) Air-node Global RLS for (theta_gm, [theta_nbr])
        y_wall = self.c_air_dt * dT_actual - (q_int + c_air * (t_sup - t_end) + q_rh_w)
        phi_gm = self.g_m_init * self.rho_gm * (tm_pred - t_end) / scale
        if self.use_nbr:
            phi_nbr = (self.w_int @ t_start - self.w_row_sum * t_start) / scale
        else:
            phi_nbr = np.zeros_like(phi_gm)
        y_a = np.clip(y_wall / scale, -60.0, 60.0)
        act_a = valid & (np.abs(dT_actual) < 3.0) & (
            (np.abs(t_end - tm_pred) > 0.30) | (self.use_nbr & (np.abs(phi_nbr) > 0.2))
        )
        if np.any(act_a):
            lam_a = 0.992
            if self.use_nbr:
                Phi = np.column_stack([phi_gm[act_a], phi_nbr[act_a]])
                self._info_a = lam_a * self._info_a + (1.0 - lam_a) * self._info_a0 + (Phi.T @ Phi) / 25.0
                self._rhs_a = lam_a * self._rhs_a + (1.0 - lam_a) * (self._info_a0 @ self._theta_a0) + (Phi.T @ y_a[act_a]) / 25.0
                sol_a = np.linalg.solve(self._info_a, self._rhs_a)
                self.theta_gm = float(np.clip(0.85 * self.theta_gm + 0.15 * sol_a[0], 0.35, 3.2))
                self.theta_nbr = float(np.clip(0.85 * self.theta_nbr + 0.15 * sol_a[1], 0.0, 12.0))
            else:
                pg = phi_gm[act_a]
                info00 = lam_a * self._info_a[0, 0] + (1.0 - lam_a) * self._info_a0[0, 0] + float(np.dot(pg, pg)) / 25.0
                rhs0 = lam_a * self._rhs_a[0] + (1.0 - lam_a) * (self._info_a0[0, 0] * self._theta_a0[0]) + float(np.dot(pg, y_a[act_a])) / 25.0
                self._info_a[0, 0] = info00
                self._rhs_a[0] = rhs0
                sol_gm = rhs0 / max(info00, 1e-9)
                self.theta_gm = float(np.clip(0.85 * self.theta_gm + 0.15 * sol_gm, 0.35, 3.2))

        # 2) Mass-node Global RLS for (theta_cm, theta_ua)
        q_to_m_obs = (q_int + c_air * (t_sup - t_end) + q_rh_w + q_nbr_cur) - self.c_air_dt * dT_actual
        q_to_m_pred = self.g_m * (t_end - tm_pred)
        r_m = np.clip((q_to_m_obs - q_to_m_pred) / scale, -25.0, 25.0)
        psi_cm = self.cm_init * self.rho_cm * (tm_pred - self.t_m) / scale
        psi_ua = self.ua_init * self.rho_ua * (tm_pred - oat_start) / scale
        y_m = r_m + self.theta_cm * psi_cm + self.theta_ua * psi_ua
        act_m = valid & (np.abs(dT_actual) < 1.5) & (
            (np.abs(tm_pred - self.t_m) > 0.015)
            | ((self.ext_perim_m > 0.5) & (np.abs(tm_pred - oat_start) > 3.0))
        )
        if np.any(act_m):
            lam_m = 0.995
            Psi = np.column_stack([psi_cm[act_m], psi_ua[act_m]])
            self._info_m = lam_m * self._info_m + (1.0 - lam_m) * self._info_m0 + (Psi.T @ Psi) / 25.0
            self._rhs_m = lam_m * self._rhs_m + (1.0 - lam_m) * (self._info_m0 @ self._theta_m0) + (Psi.T @ y_m[act_m]) / 25.0
            sol_m = np.linalg.solve(self._info_m, self._rhs_m)
            self.theta_cm = float(np.clip(0.85 * self.theta_cm + 0.15 * sol_m[0], 0.25, 4.0))
            self.theta_ua = float(np.clip(0.85 * self.theta_ua + 0.15 * sol_m[1], 0.20, 4.5))

        # 3) Optional bounded per-zone hybrid residual trim
        if self.use_zone_hyb and self.n_updates >= 36:
            dt_am = t_end - tm_pred
            good_g = valid & (np.abs(dt_am) > 1.0) & (q_to_m_obs * dt_am > 600.0)
            if np.any(good_g):
                safe_dt = np.where(good_g, dt_am, 1.0)
                g_obs = np.where(good_g, q_to_m_obs / safe_dt, self.g_m)
                ratio_g = g_obs[good_g] / np.maximum(self.theta_gm * self.g_m_init[good_g], 100.0)
                self.rho_gm[good_g] = np.clip(0.97 * self.rho_gm[good_g] + 0.03 * np.clip(ratio_g, 0.75, 1.35), 0.75, 1.35)
                self.rho_gm /= max(float(np.mean(self.rho_gm)), 1e-6)
                self.rho_gm = np.clip(self.rho_gm, 0.75, 1.35)

            t_m_obs_pre = np.clip(
                t_end - q_to_m_obs / np.maximum(self.g_m, 100.0),
                min(float(oat_start), 240.0) - 5.0,
                325.0,
            )
            innov_m = np.clip(t_m_obs_pre - tm_pred, -0.5, 0.5)
            quiet_u = valid & (self.ext_perim_m > 0.5) & (np.abs(oat_start - self.t_m) > 4.0) & (np.abs(dT_actual) < 0.6)
            if np.any(quiet_u):
                step_ua = 0.0075 * innov_m * self.cm_dt / np.where(quiet_u, oat_start - self.t_m, 1.0)
                denom_ua = np.maximum(self.theta_ua * self.ua_init[quiet_u], 1e-6)
                self.rho_ua[quiet_u] = np.clip(self.rho_ua[quiet_u] + np.clip(step_ua[quiet_u] / denom_ua, -0.05, 0.05), 0.75, 1.35)

            ramp_c = valid & (np.abs(t_end - self.t_m) > 1.5) & (np.abs(dT_actual) < 5.0)
            if np.any(ramp_c):
                rel_adj = np.clip(-0.02 * innov_m * np.sign(t_end - self.t_m), -0.025, 0.025)
                self.rho_cm[ramp_c] = np.clip(self.rho_cm[ramp_c] * (1.0 + rel_adj[ramp_c]), 0.75, 1.35)

        self._sync_params()
        t_m_obs = np.clip(
            t_end - q_to_m_obs / np.maximum(self.g_m, 100.0),
            min(float(oat_start), 240.0) - 5.0,
            325.0,
        )
        gb = np.where(np.abs(dT_actual) < 0.8, 0.30, 0.18)
        self.t_m[valid] = tm_pred[valid] + gb[valid] * (t_m_obs[valid] - tm_pred[valid])
        self.t_a_ref = t_end.copy()
        self.n_updates += 1
