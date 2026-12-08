"""Standalone 3-Node Schur-Complement Building Physics & Disturbance Observer.

Extracts an exact reduced-order 3-node thermal network (zone air T_a,
interior slab/partition mass T_s, exterior wall node T_e, and inter-zone
conductance Laplacian U_lap) directly from ``building_meta_data``
(``floor_plan`` / ``zone_map``) without any simulator imports.

Online adaptation learns global archetype multipliers (alpha_u, alpha_cs)
plus a bounded per-zone Watt disturbance observer d_hat[z] to absorb
unmodeled internal gains, inter-zone coupling, and envelope mismatch.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class ThreeNodeSchurModel:
    """First-principles 3-node Schur-complement thermal model + disturbance observer."""

    def __init__(
        self,
        n_zones: int,
        area_m2: np.ndarray | None = None,
        ext_perim_m: np.ndarray | None = None,
        building_meta_data: dict[str, Any] | None = None,
        zone_ids: list[str] | None = None,
        dt_sec: float = 300.0,
    ) -> None:
        self.n_zones = max(int(n_zones), 1)
        self.dt_sec = float(dt_sec)
        n = self.n_zones

        if area_m2 is not None and len(area_m2) == n:
            self.area_m2 = np.clip(np.asarray(area_m2, dtype=np.float64), 15.0, 2000.0)
        else:
            self.area_m2 = np.full(n, 60.0, dtype=np.float64)

        if ext_perim_m is not None and len(ext_perim_m) == n:
            self.ext_perim_m = np.maximum(np.asarray(ext_perim_m, dtype=np.float64), 0.0)
        else:
            self.ext_perim_m = np.full(n, 8.0, dtype=np.float64)

        # Geometric priors (fallback if floor_plan unavailable)
        self.c_air_dt = 12.06 * self.area_m2
        self.g_s = 5.0 * self.area_m2
        self.cs_base = 230.0 * self.area_m2 + 12.0 * np.maximum(0.0, 4.0 * np.sqrt(self.area_m2) - self.ext_perim_m) * 10.0
        self.u_ext_base = 2.6 * self.ext_perim_m
        self.c_ew_base = np.where(self.ext_perim_m > 0.1, 320.0 * self.ext_perim_m, 0.0)
        self.U_lap_base = np.zeros((n, n), dtype=np.float64)
        self.schur_ok = False

        if building_meta_data is not None and zone_ids is not None and len(zone_ids) == n:
            self._build_from_floorplan(building_meta_data, zone_ids)

        # Online archetype multipliers & state vectors
        self.alpha_u = 1.0
        self.alpha_cs = 1.0
        self.ua_init = self.u_ext_base.copy()
        self.g_m_init = self.g_s.copy()
        self.cm_init = self.cs_base.copy()

        self.q_int_day = 10.0 * self.area_m2
        self.q_int_night = 2.0 * self.area_m2

        self.t_s: np.ndarray | None = None
        self.t_e: np.ndarray | None = None
        self.t_last: np.ndarray | None = None
        self.d_hat = np.zeros(n, dtype=np.float64)
        self.err_ewma = np.zeros(n, dtype=np.float64)
        self.n_updates = 0

    def _build_from_floorplan(self, meta: dict[str, Any], zone_ids: list[str]) -> None:
        """Assemble 2D CV conductance graph from zone_map/floor_plan and compute Schur K_ss."""
        zm = meta.get("zone_map")
        if zm is None:
            zm = meta.get("floor_plan")
        if zm is None:
            return
        zm = np.asarray(zm)
        if zm.ndim != 2 or zm.size == 0:
            return

        try:
            from scipy import ndimage as ndi
        except Exception:
            return

        labels, n_comp = ndi.label(zm == 0, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        if n_comp <= 0:
            return

        cid_to_zi: dict[int, int] = {}
        for zi, zid in enumerate(zone_ids):
            m = re.search(r"(\d+)$", zid)
            if m:
                cid = int(m.group(1))
                if 1 <= cid <= n_comp:
                    cid_to_zi[cid] = zi
        if len(cid_to_zi) != self.n_zones:
            return

        dx = 0.20
        H = 3.0
        dt = self.dt_sec
        h_conv = 100.0

        # Baseline archetype properties (scenario_generator.py standard office defaults)
        k_air = 50.0
        k_ext = 0.21
        k_iw = 0.50
        rc_air = 1.2 * 1005.0
        rc_ext = 2200.0 * 910.0
        rc_iw = 160.0 * 900.0

        air_m = zm == 0
        wall_m = zm == 1
        ext_space_m = zm == 2
        ext_wall_m = wall_m & ndi.binary_dilation(ext_space_m, iterations=2)
        int_wall_m = wall_m & (~ext_wall_m)

        k_grid = np.where(air_m, k_air, np.where(ext_wall_m, k_ext, np.where(int_wall_m, k_iw, 0.0)))
        rc_grid = np.where(air_m, rc_air, np.where(ext_wall_m, rc_ext, np.where(int_wall_m, rc_iw, 0.0)))

        solved_flat = np.flatnonzero((zm != 2).ravel())
        n_sol = len(solved_flat)
        if n_sol == 0:
            return
        nr, nc = zm.shape
        full_to_sol = np.full(nr * nc, -1, dtype=np.int32)
        full_to_sol[solved_flat] = np.arange(n_sol, dtype=np.int32)

        # Interior face conductances (harmonic mean * H, since dx == dy)
        # Right neighbor (i, j) <-> (i, j+1)
        m_r = (zm[:, :-1] != 2) & (zm[:, 1:] != 2)
        rr_i, rr_c = np.nonzero(m_r)
        u_r = full_to_sol[rr_i * nc + rr_c]
        v_r = full_to_sol[rr_i * nc + (rr_c + 1)]
        k1r = k_grid[rr_i, rr_c]
        k2r = k_grid[rr_i, rr_c + 1]
        g_r = 2.0 * k1r * k2r / np.maximum(k1r + k2r, 1e-12) * H

        # Down neighbor (i, j) <-> (i+1, j)
        m_d = (zm[:-1, :] != 2) & (zm[1:, :] != 2)
        dd_i, dd_c = np.nonzero(m_d)
        u_d = full_to_sol[dd_i * nc + dd_c]
        v_d = full_to_sol[(dd_i + 1) * nc + dd_c]
        k1d = k_grid[dd_i, dd_c]
        k2d = k_grid[dd_i + 1, dd_c]
        g_d = 2.0 * k1d * k2d / np.maximum(k1d + k2d, 1e-12) * H

        u_all = np.concatenate([u_r, v_r, u_d, v_d])
        v_all = np.concatenate([v_r, u_r, v_d, u_d])
        g_all = np.concatenate([g_r, g_r, g_d, g_d])

        # Ambient boundary conductance for any solved CV touching zm == 2 (or grid border)
        k_flat = k_grid.ravel()[solved_flat]
        g_amb_face = H / (0.5 / np.maximum(k_flat, 1e-12) + 1.0 / (h_conv * dx))
        n_amb_faces = np.zeros((nr, nc), dtype=np.float64)
        n_amb_faces[:, :-1] += (zm[:, 1:] == 2)
        n_amb_faces[:, 1:] += (zm[:, :-1] == 2)
        n_amb_faces[:-1, :] += (zm[1:, :] == 2)
        n_amb_faces[1:, :] += (zm[:-1, :] == 2)
        # Grid perimeter faces also treated as ambient if non-exterior
        n_amb_faces[0, :] += 1.0
        n_amb_faces[-1, :] += 1.0
        n_amb_faces[:, 0] += 1.0
        n_amb_faces[:, -1] += 1.0
        g_amb = n_amb_faces.ravel()[solved_flat] * g_amb_face

        # Diagonal of K = sum of neighbor conductances + ambient conductance
        diag_K = np.bincount(u_all, weights=g_all, minlength=n_sol) + g_amb
        K = (
            sp.diags(diag_K, format="csc")
            - sp.coo_matrix((g_all, (u_all, v_all)), shape=(n_sol, n_sol)).tocsc()
        )

        # Zone CV indices
        labels_sol = labels.ravel()[solved_flat]
        z_cvs: list[np.ndarray] = [np.zeros(0, dtype=np.int32) for _ in range(self.n_zones)]
        for cid, zi in cid_to_zi.items():
            z_cvs[zi] = np.flatnonzero(labels_sol == cid)
        if any(len(s) == 0 for s in z_cvs):
            return

        rows_u = np.concatenate(z_cvs)
        cols_u = np.concatenate([np.full(len(s), zi, dtype=np.int32) for zi, s in enumerate(z_cvs)])
        vals_u = np.concatenate([np.full(len(s), 1.0 / len(s)) for s in z_cvs])
        P_unif = sp.csc_matrix((vals_u, (rows_u, cols_u)), shape=(n_sol, self.n_zones))
        Q_unif = P_unif.T.tocsr()

        try:
            lu_K = spla.splu(K, permc_spec="MMD_AT_PLUS_A")
            X_ss = lu_K.solve(P_unif.toarray())
            R_ss = Q_unif @ X_ss
            K_ss = np.linalg.inv(R_ss)
        except Exception:
            return

        u_ext = np.maximum(K_ss.sum(axis=1), 0.0)
        U_off = np.minimum(K_ss - np.diag(np.diag(K_ss)), 0.0)
        U_lap = U_off - np.diag(U_off.sum(axis=1))

        cv_vol = dx * dx * H
        c_rate_sol = rc_grid.ravel()[solved_flat] * cv_vol / dt
        ca_z = np.array([float(c_rate_sol[s].sum()) for s in z_cvs], dtype=np.float64)

        # Slab properties on room air CVs
        area_z = np.array([len(s) * (dx * dx) for s in z_cvs], dtype=np.float64)
        self.area_m2 = np.clip(area_z, 15.0, 2000.0)
        gs_z = 5.0 * area_z
        cs_z = 230.0 * area_z

        # Split wall CVs into exterior wall vs interior partition wall
        cv_zone = np.full(n_sol, -1, dtype=np.int32)
        for zi, s in enumerate(z_cvs):
            cv_zone[s] = zi
        wall_idx = np.flatnonzero(cv_zone < 0)
        Phi_w = X_ss[wall_idx] @ K_ss
        Phi_amb_w = 1.0 - Phi_w.sum(axis=1)
        ext_m = Phi_amb_w > 0.05
        int_m = ~ext_m
        c_w = c_rate_sol[wall_idx]
        c_ew_raw = (c_w[ext_m, None] * np.maximum(Phi_w[ext_m], 0.0)).sum(axis=0)
        c_iw_raw = (c_w[int_m, None] * np.maximum(Phi_w[int_m], 0.0)).sum(axis=0)

        self.c_air_dt = ca_z
        self.g_s = gs_z
        self.u_ext_base = u_ext
        self.U_lap_base = U_lap
        self.c_ew_base = np.where(u_ext > 1e-6, c_ew_raw, 0.0)
        self.cs_base = cs_z + c_iw_raw + np.where(u_ext <= 1e-6, c_ew_raw, 0.0)
        self.schur_ok = True

    # Compatibility properties with TwoNodePhysicsModel
    @property
    def t_m(self) -> np.ndarray | None:
        return self.t_s

    @t_m.setter
    def t_m(self, val: np.ndarray | None) -> None:
        self.t_s = val

    @property
    def g_m(self) -> np.ndarray:
        return self.g_s

    @property
    def ua_ext(self) -> np.ndarray:
        return self.alpha_u * self.u_ext_base

    @property
    def cm_dt(self) -> np.ndarray:
        return self.alpha_cs * self.cs_base

    def reset(
        self,
        n_zones: int | None = None,
        area_m2: np.ndarray | None = None,
        ext_perim_m: np.ndarray | None = None,
    ) -> None:
        self.alpha_u = 1.0
        self.alpha_cs = 1.0
        self.t_s = None
        self.t_e = None
        self.t_last = None
        self.d_hat = np.zeros(self.n_zones, dtype=np.float64)
        self.err_ewma = np.zeros(self.n_zones, dtype=np.float64)
        self.n_updates = 0

    def init_tm(self, t_obs: np.ndarray) -> None:
        if self.t_s is None:
            t_arr = np.asarray(t_obs, dtype=np.float64).copy()
            self.t_s = t_arr.copy()
            self.t_e = t_arr.copy()
            self.t_last = t_arr.copy()

    def _params(self, idx: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ua = self.alpha_u * self.u_ext_base
        cs = self.alpha_cs * self.cs_base
        if idx is not None:
            return self.c_air_dt[idx], self.g_s[idx], ua[idx], cs[idx]
        return self.c_air_dt, self.g_s, ua, cs

    def _q_internal(self, is_comfort: bool, idx: np.ndarray | None, q_occ_w: float) -> np.ndarray:
        q_int = self.q_int_day if is_comfort else self.q_int_night
        if idx is not None:
            return q_int[idx] + q_occ_w + self.d_hat[idx]
        return q_int + q_occ_w + self.d_hat

    def _state_sel(
        self,
        t_start: np.ndarray,
        idx: np.ndarray | None,
        t_s_override: np.ndarray | None = None,
        t_e_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ts = t_s_override if t_s_override is not None else (
            self.t_s[idx] if (self.t_s is not None and idx is not None) else (self.t_s if self.t_s is not None else t_start)
        )
        if t_e_override is not None:
            te = t_e_override
        elif self.t_e is not None:
            te = self.t_e[idx] if idx is not None else self.t_e
        else:
            te = t_start
        cew = self.c_ew_base[idx] if idx is not None else self.c_ew_base
        # Inter-zone heat flux evaluated at current zone temperatures (O(V))
        if self.t_last is not None:
            if idx is not None:
                # U_lap_base[idx] @ t_last, adjusted for t_start - t_last[idx]
                u_diag = np.diag(self.U_lap_base)[idx]
                q_lap = -(self.U_lap_base[idx] @ self.t_last) - u_diag * (t_start - self.t_last[idx])
            else:
                q_lap = -(self.U_lap_base @ t_start)
        else:
            q_lap = np.zeros_like(t_start)
        return ts, te, cew, q_lap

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
        t_e_start: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact 3-node analytical backward-Euler step returning (t_a_next, t_s_next)."""
        ca, gs, ua, cs = self._params(idx)
        ts, te, cew, q_lap = self._state_sel(t_start, idx, t_s_override=t_m_start, t_e_override=t_e_start)
        q_int = self._q_internal(is_comfort, idx, q_occ_w) + q_lap

        # Slab elimination
        s_den = cs + gs
        ms = cs * gs / s_den
        q_s = gs * (cs / s_den) * ts

        # Ext-wall elimination
        g_in = 2.0 * ua
        g_out = 2.0 * ua
        e_den = cew + g_in + g_out
        inv_e = np.where(e_den > 1e-9, 1.0 / np.maximum(e_den, 1e-9), 0.0)
        me = g_in * (cew + g_out) * inv_e
        q_e = g_in * inv_e * (cew * te + g_out * oat)

        t_a_next = (ca * t_start + q_s + q_e + q_int + c_air * t_sup + q_rh_w) / (ca + ms + me + c_air)
        t_s_next = (cs * ts + gs * t_a_next) / s_den
        return t_a_next, t_s_next

    def step_free_coupled(
        self,
        t_start: np.ndarray,
        t_m_start: np.ndarray,
        oat: float,
        is_comfort: bool,
        idx: np.ndarray | None = None,
        q_occ_w: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.step_coupled(t_start, t_m_start, oat, is_comfort, 0.0, 0.0, 0.0, idx=idx, q_occ_w=q_occ_w)

    def step_3node_coupled(
        self,
        t_start: np.ndarray,
        t_s_start: np.ndarray,
        t_e_start: np.ndarray,
        oat: float,
        is_comfort: bool,
        c_air: np.ndarray | float,
        t_sup: np.ndarray | float,
        q_rh_w: np.ndarray | float,
        idx: np.ndarray | None = None,
        q_occ_w: float = 0.0,
        dt_mult: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance all 3 nodes (T_a, T_s, T_e) by dt_mult * 5min in one vectorized step."""
        ca, gs, ua, cs = self._params(idx)
        cew = self.c_ew_base[idx] if idx is not None else self.c_ew_base
        _, _, _, q_lap = self._state_sel(t_start, idx, t_s_override=t_s_start, t_e_override=t_e_start)
        q_int = self._q_internal(is_comfort, idx, q_occ_w) + q_lap

        # Scale capacitances by 1 / dt_mult for non-uniform macro step
        inv_m = 1.0 / max(float(dt_mult), 1.0)
        ca_m = ca * inv_m
        cs_m = cs * inv_m
        cew_m = cew * inv_m

        s_den = cs_m + gs
        ms = cs_m * gs / s_den
        q_s = gs * (cs_m / s_den) * t_s_start

        g_in = 2.0 * ua
        g_out = 2.0 * ua
        e_den = cew_m + g_in + g_out
        inv_e = np.where(e_den > 1e-9, 1.0 / np.maximum(e_den, 1e-9), 0.0)
        me = g_in * (cew_m + g_out) * inv_e
        q_e = g_in * inv_e * (cew_m * t_e_start + g_out * oat)

        t_a_next = (ca_m * t_start + q_s + q_e + q_int + c_air * t_sup + q_rh_w) / (ca_m + ms + me + c_air)
        t_s_next = (cs_m * t_s_start + gs * t_a_next) / s_den
        t_e_next = np.where(e_den > 1e-9, inv_e * (cew_m * t_e_start + g_out * oat + g_in * t_a_next), t_a_next)
        return t_a_next, t_s_next, t_e_next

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
        tm = t_m_override if t_m_override is not None else (
            self.t_s[idx] if (self.t_s is not None and idx is not None) else (self.t_s if self.t_s is not None else t_start)
        )
        ta_next, _ = self.step_coupled(t_start, tm, oat, is_comfort, c_air, t_sup, q_rh_w, idx=idx, q_occ_w=q_occ_w)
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
        tm = t_m_override if t_m_override is not None else (
            self.t_s[idx] if (self.t_s is not None and idx is not None) else (self.t_s if self.t_s is not None else t_start)
        )
        ta_next, _ = self.step_free_coupled(t_start, tm, oat, is_comfort, idx=idx, q_occ_w=q_occ_w)
        return ta_next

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
        """Exact HVAC Watts required to land at t_target on the next 5-min step."""
        ca, gs, ua, cs = self._params(idx)
        ts, te, cew, q_lap = self._state_sel(t_start, idx, t_s_override=t_m_override)
        q_int = self._q_internal(is_comfort, idx, q_occ_w) + q_lap

        s_den = cs + gs
        ms = cs * gs / s_den
        q_s = gs * (cs / s_den) * ts

        g_in = 2.0 * ua
        g_out = 2.0 * ua
        e_den = cew + g_in + g_out
        inv_e = np.where(e_den > 1e-9, 1.0 / np.maximum(e_den, 1e-9), 0.0)
        me = g_in * (cew + g_out) * inv_e
        q_e = g_in * inv_e * (cew * te + g_out * oat)

        return ca * (t_target - t_start) + (ms + me) * t_target - q_s - q_e - q_int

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
        """Advance 3-node latent states (t_s, t_e) and update DOB d_hat + archetype scalars."""
        self.init_tm(t_start)
        assert self.t_s is not None and self.t_e is not None
        self.t_last = np.asarray(t_end, dtype=np.float64).copy()

        dT_actual = t_end - t_start
        valid = np.abs(dT_actual) < 6.0
        if not np.any(valid):
            return

        # 1) Predict 1-step air temp with current model (including d_hat)
        t_pred_1, _ = self.step_coupled(
            t_start, self.t_s, oat_start, is_comfort_start, c_air, t_sup, q_rh_w, q_occ_w=q_occ_w
        )
        innov_a = np.clip(t_end - t_pred_1, -1.0, 1.0)

        # Quiet-step air error EWMA (for backward-compatible bias_trim)
        quiet = valid & (np.abs(dT_actual) < 0.5)
        if np.any(quiet):
            err_clip = np.clip(t_end[quiet] - t_pred_1[quiet], -0.35, 0.35)
            self.err_ewma[quiet] = np.clip(0.95 * self.err_ewma[quiet] + 0.05 * err_clip, -0.35, 0.35)

        # 2) Exact energy-balance slab observer (matching 2-node t_m_obs pull) + bounded d_hat
        ca, gs, ua, cs = self._params(None)
        s_den = cs + gs
        ms = cs * gs / s_den
        g_in = 2.0 * ua
        g_out = 2.0 * ua
        e_den = self.c_ew_base + g_in + g_out
        inv_e = np.where(e_den > 1e-9, 1.0 / np.maximum(e_den, 1e-9), 0.0)
        me = g_in * (self.c_ew_base + g_out) * inv_e

        # Advance t_e via exact 1-step equation
        t_e_next = np.where(
            e_den > 1e-9,
            inv_e * (self.c_ew_base * self.t_e + g_out * oat_start + g_in * t_end),
            t_end,
        )
        # Observed heat into slab node from exact energy balance on t_end
        q_int_s = self._q_internal(is_comfort_start, None, q_occ_w)
        q_lap_s = -(self.U_lap_base @ t_end)
        q_ext_s = np.where(e_den > 1e-9, g_in * (t_e_next - t_end), 0.0)
        q_net_air = q_int_s + q_lap_s + q_ext_s + c_air * (t_sup - t_end) + q_rh_w
        q_to_s = q_net_air - ca * dT_actual
        t_s_pred = (cs * self.t_s + gs * t_end) / s_den
        t_s_obs = np.clip(t_end - q_to_s / np.maximum(gs, 100.0), min(float(oat_start), 240.0) - 5.0, 325.0)
        gb = np.where(np.abs(dT_actual) < 0.8, 0.25, 0.12)
        self.t_s[valid] = t_s_pred[valid] + gb[valid] * (t_s_obs[valid] - t_s_pred[valid])
        self.t_e[valid] = t_e_next[valid]

        # Quiet-step disturbance observer d_hat[z] [W]
        quiet_dob = valid & (np.abs(dT_actual) < 0.5)
        if np.any(quiet_dob):
            q_res = (ca + ms + me + c_air) * innov_a
            d_max = 25.0 * self.area_m2
            self.d_hat[quiet_dob] = np.clip(
                0.95 * self.d_hat[quiet_dob] + 0.05 * q_res[quiet_dob],
                -d_max[quiet_dob],
                d_max[quiet_dob],
            )
        self.n_updates += 1
