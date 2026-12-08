#!/usr/bin/env python3
"""First-Principles Simulator-Physics Hourly Lower-Bound & Decomposition Solver.

Runs SmartMPCPolicy v8.5 on the 6 shipped_scale scenarios for 5 days (1440 steps),
extracts the exact Schur-complement 3-node PDE thermal model directly from the
simulator's FiniteDifferenceSolver, and solves:
  1. LB_phys_thermo : Building-wide exact-PDE ideal thermodynamic floor (zero OA/fan/idle)
  2. LB_phys_hvac   : Per-AHU exact-PDE + full simulator HVAC constraints LP
  3. LB_model_2node : Online TwoNodePhysicsModel + same HVAC constraints LP (Model Bias check)
  4. Deep-Night MILP: Exact binary u_ahu in {0,1} (00:00-05:55) on Day 2 + hot-summer Day 16
                      comparing Free-Night vs Force-OFF 00-05 vs Force-OFF 00-05:30.
Also decomposes v8.5 and LB_phys_hvac hour-by-hour into Envelope / Active OA / Idle / Fan / Tank.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

ROOT = Path(r"D:\smart-building")
KIT = ROOT / "kit"
DEFAULT_MANIFEST = ROOT / "eval_kaggle_aligned" / "manifest.json"
DEFAULT_OUT = ROOT / "eval_kaggle_aligned" / "results" / "v8_5_physics_oracle_5d.json"

TARGET_SCENARIOS = [
    "bldg_shp_3010/fairbanks_8",
    "bldg_shp_3010/phoenix_6",
    "bldg_shp_3000/minneapolis_8",
    "bldg_shp_3001/atlanta_1",
    "bldg_shp_3001/minneapolis_5",
    "bldg_shp_3000/denver_5",
]

K0 = 273.15


def extract_exact_3node_physics(sim: Any, vids: list[str]) -> dict[str, Any]:
    """Extract exact 3-node (air, slab+int_wall, ext_wall) model from FiniteDifferenceSolver."""
    slv = sim._solver
    bldg = sim.building
    h_conv = float(sim._weather_controller.get_air_convection_coefficient(sim.current_timestamp))

    M_h = slv.matrix(h_conv).tocsc()
    K = (M_h - sp.diags(slv._capacitance_rate + slv._mass_coupling)).tocsc()
    n_sol = len(slv._solved)
    full_to_sol = np.full(bldg.temp.size, -1, dtype=np.int32)
    full_to_sol[slv._solved] = np.arange(n_sol, dtype=np.int32)
    n_cols = bldg.temp.shape[1]

    V = len(vids)
    z_cvs: list[np.ndarray] = []
    v_rooms: list[list[str]] = []
    for vid in vids:
        rooms = [r for r in sim._hvac.get_zones_for_vav(vid) if r in bldg.room_dict]
        if not rooms and vid in bldg.room_dict:
            rooms = [vid]
        v_rooms.append(rooms)
        all_s = []
        for r in rooms:
            rows, cols = np.transpose(bldg.room_dict[r])
            sidx = full_to_sol[rows * n_cols + cols]
            all_s.append(sidx[sidx >= 0])
        z_cvs.append(np.unique(np.concatenate(all_s)))

    lu_K = spla.splu(K, permc_spec="MMD_AT_PLUS_A")
    rows_u = np.concatenate(z_cvs)
    cols_u = np.concatenate([np.full(len(s), vi, dtype=np.int32) for vi, s in enumerate(z_cvs)])
    vals_u = np.concatenate([np.full(len(s), 1.0 / max(len(s), 1)) for s in z_cvs])
    P_unif = sp.csc_matrix((vals_u, (rows_u, cols_u)), shape=(n_sol, V))
    Q_unif = P_unif.T.tocsr()

    X_ss = lu_K.solve(P_unif.toarray())
    R_ss = Q_unif @ X_ss
    K_ss = np.linalg.inv(R_ss)
    u_ext = np.maximum(K_ss.sum(axis=1), 0.0)
    U_off = np.minimum(K_ss - np.diag(np.diag(K_ss)), 0.0)
    U_lap = U_off - np.diag(U_off.sum(axis=1))  # symmetric Laplacian, row_sum = 0, diag >= 0, offdiag <= 0

    ca_z = np.array([float(slv._capacitance_rate[s].sum()) for s in z_cvs], dtype=np.float64)
    mc = slv._mass_coupling
    ret = slv._mass_retained
    gain = slv._mass_gained
    raw_cr = np.divide(mc, gain, out=np.zeros_like(mc), where=gain > 1e-12)
    raw_gm = np.divide(mc, ret, out=np.zeros_like(mc), where=ret > 1e-12)
    cs_z = np.array([float(raw_cr[s].sum()) for s in z_cvs], dtype=np.float64)
    gs_z = np.array([float(raw_gm[s].sum()) for s in z_cvs], dtype=np.float64)

    cv_zone = np.full(n_sol, -1, dtype=np.int32)
    for vi, s in enumerate(z_cvs):
        cv_zone[s] = vi
    wall_idx = np.flatnonzero(cv_zone < 0)
    Phi_w = X_ss[wall_idx] @ K_ss
    Phi_amb_w = 1.0 - Phi_w.sum(axis=1)
    ext_m = (Phi_amb_w > 0.05)
    int_m = ~ext_m
    c_w = slv._capacitance_rate[wall_idx]
    c_ew_raw = (c_w[ext_m, None] * np.maximum(Phi_w[ext_m], 0.0)).sum(axis=0)
    c_iw_raw = (c_w[int_m, None] * np.maximum(Phi_w[int_m], 0.0)).sum(axis=0)
    # Any wall capacity on zero-u_ext interior zones goes into slab mass
    c_ew = np.where(u_ext > 1e-6, c_ew_raw, 0.0)
    c_iw = c_iw_raw + np.where(u_ext <= 1e-6, c_ew_raw, 0.0)
    cs_tot = cs_z + c_iw

    return {
        "v_rooms": v_rooms,
        "ca_z": ca_z,
        "cs_z": cs_tot,
        "gs_z": gs_z,
        "c_ew_z": c_ew,
        "u_ext": u_ext,
        "U_lap": U_lap,
    }


def replay_3node_physics(
    phys: dict[str, Any],
    t_init: np.ndarray,
    oat: np.ndarray,
    q_int: np.ndarray,
    q_hvac: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open-loop replay on extracted 3-node exact-PDE model."""
    T_steps, V = q_hvac.shape
    ca = phys["ca_z"]
    cs = phys["cs_z"]
    gs = phys["gs_z"]
    cew = phys["c_ew_z"]
    u_ext = phys["u_ext"]
    U_lap = phys["U_lap"]

    mc = cs * gs / np.maximum(cs + gs, 1e-9)
    ret_s = cs / np.maximum(cs + gs, 1e-9)
    gain_s = gs / np.maximum(cs + gs, 1e-9)

    g_in = 2.0 * u_ext
    g_out = 2.0 * u_ext
    denom_e = cew + g_in + g_out
    inv_e = np.where(denom_e > 1e-9, 1.0 / np.maximum(denom_e, 1e-9), 0.0)
    me = g_in * (cew + g_out) * inv_e

    A_inv = np.linalg.inv(np.diag(ca + mc + me) + U_lap)

    ta = t_init.copy()
    ts = t_init.copy()
    te = t_init.copy()
    Ta_hist = np.zeros((T_steps, V), dtype=np.float64)
    Ts_hist = np.zeros((T_steps, V), dtype=np.float64)
    Te_hist = np.zeros((T_steps, V), dtype=np.float64)
    for t in range(T_steps):
        rhs = ca * ta + mc * ts + g_in * inv_e * (cew * te + g_out * oat[t]) + q_int[t] + q_hvac[t]
        ta = A_inv @ rhs
        ts = ret_s * ts + gain_s * ta
        te = inv_e * (cew * te + g_out * oat[t] + g_in * ta)
        Ta_hist[t] = ta
        Ts_hist[t] = ts
        Te_hist[t] = te
    return Ta_hist, Ts_hist, Te_hist


def replay_2node_model(
    model: Any,
    t_init: np.ndarray,
    oat: np.ndarray,
    q_int: np.ndarray,
    q_hvac: np.ndarray,
) -> np.ndarray:
    """Open-loop replay on online TwoNodePhysicsModel."""
    T_steps, V = q_hvac.shape
    ca, gm, ua, cm = model._params(None)
    a22 = cm + gm + ua
    al = gm / a22
    ge = gm * (1.0 - al)
    ta = t_init.copy()
    tm = t_init.copy()
    Ta_hist = np.zeros((T_steps, V), dtype=np.float64)
    for t in range(T_steps):
        ta = (ca * ta + al * (cm * tm + ua * oat[t]) + q_int[t] + q_hvac[t]) / (ca + ge)
        tm = (cm * tm + ua * oat[t] + gm * ta) / a22
        Ta_hist[t] = ta
    return Ta_hist


def solve_thermo_lp_chunk(
    phys: dict[str, Any],
    t0: np.ndarray,
    ts0: np.ndarray,
    te0: np.ndarray,
    oat: np.ndarray,
    q_int: np.ndarray,
    w_comf: np.ndarray,
    e_elec: np.ndarray,
    e_gas: np.ndarray,
    is_ashp: bool,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Building-wide ideal thermodynamic floor (3-node exact PDE, zero OA/fan/idle)."""
    from tools.smart_mpc import CHILLER_COP

    V = len(t0)
    T = len(oat)
    stride = 7 * V  # ta, ts, te, qh, qc, sh, sc
    n_vars = stride * T

    OFF_TA, OFF_TS, OFF_TE, OFF_QH, OFF_QC, OFF_SH, OFF_SC = (
        0, V, 2 * V, 3 * V, 4 * V, 5 * V, 6 * V
    )

    ca_kw = phys["ca_z"] * 1e-3
    cs_kw = phys["cs_z"] * 1e-3
    gs_kw = phys["gs_z"] * 1e-3
    cew_kw = phys["c_ew_z"] * 1e-3
    u_ext_kw = phys["u_ext"] * 1e-3
    U_lap_kw = phys["U_lap"] * 1e-3
    g_in_kw = 2.0 * u_ext_kw
    g_out_kw = 2.0 * u_ext_kw

    t0_c = t0 - K0
    ts0_c = ts0 - K0
    te0_c = te0 - K0
    oat_c = oat - K0
    q_int_kw = q_int * 1e-3

    c = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)

    for t in range(T):
        base = t * stride
        lb[base : base + 3 * V] = -40.0
        ub[base : base + 3 * V] = 60.0
        ee = float(e_elec[t]) * 1e3
        eg = float(e_gas[t]) * 1e3
        if is_ashp:
            cop_a = float(np.clip(3.2 + (oat[t] - 280.15) * 0.05, 1.0, 5.0))
            c[base + OFF_QH : base + OFF_QH + V] = ee / cop_a
        else:
            c[base + OFF_QH : base + OFF_QH + V] = eg
        # Free economizer cooling when OAT < 294 K, else chiller COP
        c[base + OFF_QC : base + OFF_QC + V] = 0.0 if oat[t] < 294.0 else (ee / CHILLER_COP)
        wc = w_comf[:, t]
        c[base + OFF_SH : base + OFF_SH + V] = wc / 5.0
        c[base + OFF_SC : base + OFF_SC + V] = wc / 5.0

    eq_rows, eq_cols, eq_vals, b_eq = [], [], [], []
    ub_rows, ub_cols, ub_vals, b_ub = [], [], [], []
    r_eq = 0
    r_ub = 0

    for t in range(T):
        base = t * stride
        prev = (t - 1) * stride
        oat_ct = float(oat_c[t])

        for i in range(V):
            # 1) Air node: (ca + gs + g_in + diag(U_lap)) ta_i - sum_{j!=i} (-U_ij) ta_j - gs ts_i - g_in te_i - qh_i + qc_i = ca ta_prev + q_int
            # Note U_lap[i, j] <= 0 for j != i, U_lap[i, i] >= 0
            diag_a = float(ca_kw[i] + gs_kw[i] + g_in_kw[i] + U_lap_kw[i, i])
            eq_rows.extend([r_eq, r_eq, r_eq, r_eq, r_eq])
            eq_cols.extend([base + OFF_TA + i, base + OFF_TS + i, base + OFF_TE + i, base + OFF_QH + i, base + OFF_QC + i])
            eq_vals.extend([diag_a, -float(gs_kw[i]), -float(g_in_kw[i]), -1.0, 1.0])
            for j in range(V):
                if j != i and abs(U_lap_kw[i, j]) > 1e-9:
                    eq_rows.append(r_eq)
                    eq_cols.append(base + OFF_TA + j)
                    eq_vals.append(float(U_lap_kw[i, j]))
            rhs_a = float(q_int_kw[t, i])
            if t == 0:
                rhs_a += float(ca_kw[i] * t0_c[i])
            else:
                eq_rows.append(r_eq)
                eq_cols.append(prev + OFF_TA + i)
                eq_vals.append(-float(ca_kw[i]))
            b_eq.append(rhs_a)
            r_eq += 1

            # 2) Slab node: (cs + gs) ts - gs ta = cs ts_prev
            eq_rows.extend([r_eq, r_eq])
            eq_cols.extend([base + OFF_TS + i, base + OFF_TA + i])
            eq_vals.extend([float(cs_kw[i] + gs_kw[i]), -float(gs_kw[i])])
            rhs_s = 0.0
            if t == 0:
                rhs_s += float(cs_kw[i] * ts0_c[i])
            else:
                eq_rows.append(r_eq)
                eq_cols.append(prev + OFF_TS + i)
                eq_vals.append(-float(cs_kw[i]))
            b_eq.append(rhs_s)
            r_eq += 1

            # 3) Ext-wall node: if g_in + g_out + cew > 1e-9 -> (cew + g_in + g_out) te - g_in ta = cew te_prev + g_out OAT, else te = ta
            if cew_kw[i] + g_in_kw[i] + g_out_kw[i] > 1e-9:
                eq_rows.extend([r_eq, r_eq])
                eq_cols.extend([base + OFF_TE + i, base + OFF_TA + i])
                eq_vals.extend([float(cew_kw[i] + g_in_kw[i] + g_out_kw[i]), -float(g_in_kw[i])])
                rhs_e = float(g_out_kw[i] * oat_ct)
                if t == 0:
                    rhs_e += float(cew_kw[i] * te0_c[i])
                else:
                    eq_rows.append(r_eq)
                    eq_cols.append(prev + OFF_TE + i)
                    eq_vals.append(-float(cew_kw[i]))
                b_eq.append(rhs_e)
            else:
                eq_rows.extend([r_eq, r_eq])
                eq_cols.extend([base + OFF_TE + i, base + OFF_TA + i])
                eq_vals.extend([1.0, -1.0])
                b_eq.append(0.0)
            r_eq += 1

            # 4) Comfort slacks
            ub_rows.extend([r_ub, r_ub])
            ub_cols.extend([base + OFF_TA + i, base + OFF_SH + i])
            ub_vals.extend([-1.0, -1.0])
            b_ub.append(-(294.0 - K0))
            r_ub += 1

            ub_rows.extend([r_ub, r_ub])
            ub_cols.extend([base + OFF_TA + i, base + OFF_SC + i])
            ub_vals.extend([1.0, -1.0])
            b_ub.append(297.0 - K0)
            r_ub += 1

    A_eq = sp.coo_matrix((eq_vals, (eq_rows, eq_cols)), shape=(r_eq, n_vars)).tocsc()
    A_ub = sp.coo_matrix((ub_vals, (ub_rows, ub_cols)), shape=(r_ub, n_vars)).tocsc()
    res = linprog(
        c, A_ub=A_ub, b_ub=np.asarray(b_ub), A_eq=A_eq, b_eq=np.asarray(b_eq),
        bounds=list(zip(lb, ub)), method="highs", options={"time_limit": 90.0},
    )
    if not res.success:
        return False, np.zeros(T), np.zeros(T), t0.copy(), ts0.copy(), te0.copy()

    x = res.x.reshape(T, stride)
    sh = x[:, OFF_SH : OFF_SH + V]
    sc = x[:, OFF_SC : OFF_SC + V]
    step_comf = ((sh + sc) * (w_comf.T / 5.0)).sum(axis=1)
    step_tot = (x * c.reshape(T, stride)).sum(axis=1)
    step_ec = step_tot - step_comf
    return True, step_comf, step_ec, x[-1, OFF_TA : OFF_TA + V] + K0, x[-1, OFF_TS : OFF_TS + V] + K0, x[-1, OFF_TE : OFF_TE + V] + K0


def solve_ahu_phys_lp_chunk(
    sel: np.ndarray,
    phys: dict[str, Any],
    t0: np.ndarray,
    ts0: np.ndarray,
    te0: np.ndarray,
    t_neighbors: np.ndarray,  # (T, V) true temperatures for cross-AHU coupling
    flow_max: np.ndarray,
    oat: np.ndarray,
    q_int_sel: np.ndarray,    # (m, T) in W
    w_comf: np.ndarray,       # (m, T)
    e_elec: np.ndarray,       # (T,)
    e_gas: np.ndarray,        # (T,)
    is_ashp: bool,
    force_off_steps: int = 0,
    milp_night_steps: int = 0,
    ideal_thermo: bool = False,
) -> dict[str, Any]:
    """Solve per-AHU exact 3-node PDE + full simulator HVAC LP (or MILP for night steps)."""
    from tools.smart_mpc import AIR_RHO_CP, CHILLER_COP, FAN_EFF, MAX_DISCHARGE_T, MAX_RECIRC, MIN_DAMPER, MIN_P_PA, P_DESIGN

    m = int(sel.size)
    T = int(len(oat))
    # Vars per step: ta(m), ts(m), te(m), u(1), f(m), f_oa_ex(1), qh(m), qc(m), qgas(1), qch(1), sh(m), sc(m) -> 8*m + 4
    stride = 8 * m + 4
    n_vars = stride * T

    OFF_TA = 0
    OFF_TS = m
    OFF_TE = 2 * m
    OFF_U = 3 * m
    OFF_F = 3 * m + 1
    OFF_FOA = 4 * m + 1
    OFF_QH = 4 * m + 2
    OFF_QC = 5 * m + 2
    OFF_QGAS = 6 * m + 2
    OFF_QCH = 6 * m + 3
    OFF_SH = 6 * m + 4
    OFF_SC = 7 * m + 4

    ca_kw = phys["ca_z"][sel] * 1e-3
    cs_kw = phys["cs_z"][sel] * 1e-3
    gs_kw = phys["gs_z"][sel] * 1e-3
    cew_kw = phys["c_ew_z"][sel] * 1e-3
    u_ext_kw = phys["u_ext"][sel] * 1e-3
    U_lap_kw = phys["U_lap"] * 1e-3
    U_sub = U_lap_kw[np.ix_(sel, sel)]
    # Cross-AHU coupling: U_lap[sel, other] * (T_true_other - T_a_sel)
    V_all = U_lap_kw.shape[0]
    other_mask = np.ones(V_all, dtype=bool)
    other_mask[sel] = False
    other_idx = np.flatnonzero(other_mask)
    U_cross = -U_lap_kw[np.ix_(sel, other_idx)]  # >= 0 W/K -> kW/K
    q_cross_c = (t_neighbors[:, other_idx] - K0) @ U_cross.T  # (T, m) kW

    g_in_kw = 2.0 * u_ext_kw
    g_out_kw = 2.0 * u_ext_kw

    t0_c = t0 - K0
    ts0_c = ts0 - K0
    te0_c = te0 - K0
    oat_c = oat - K0
    q_int_kw = q_int_sel * 1e-3

    c = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int8)

    p_fan_per_flow_kw = 0.0 if ideal_thermo else (MIN_P_PA / FAN_EFF) * 1e-3
    q_min_200 = np.zeros(m) if ideal_thermo else (MIN_DAMPER * flow_max * math.sqrt(MIN_P_PA / P_DESIGN))

    for t in range(T):
        base = t * stride
        lb[base : base + 3 * m] = -40.0
        ub[base : base + 3 * m] = 60.0
        ub[base + OFF_U] = 0.0 if t < force_off_steps else 1.0
        if t < milp_night_steps and t >= force_off_steps:
            if t < 60:
                if (t % 3) == 0:
                    integrality[base + OFF_U] = 1
            else:
                integrality[base + OFF_U] = 1
        ub[base + OFF_F : base + OFF_F + m] = 1e6 if ideal_thermo else flow_max

        ee = float(e_elec[t]) * 1e3
        eg = float(e_gas[t]) * 1e3
        c[base + OFF_F : base + OFF_F + m] = ee * p_fan_per_flow_kw * (2.0 - MAX_RECIRC)
        c[base + OFF_FOA] = ee * p_fan_per_flow_kw
        c[base + OFF_QCH] = (0.0 if oat[t] < 294.0 else (ee / CHILLER_COP)) if ideal_thermo else (ee / CHILLER_COP)
        if is_ashp:
            cop_a = float(np.clip(3.2 + (oat[t] - 280.15) * 0.05, 1.0, 5.0))
            c[base + OFF_QGAS] = ee / cop_a
        else:
            c[base + OFF_QGAS] = eg
        wc = w_comf[:, t]
        c[base + OFF_SH : base + OFF_SH + m] = wc / 5.0
        c[base + OFF_SC : base + OFF_SC + m] = wc / 5.0

    eq_rows, eq_cols, eq_vals, b_eq = [], [], [], []
    ub_rows, ub_cols, ub_vals, b_ub = [], [], [], []
    r_eq = 0
    r_ub = 0

    for t in range(T):
        base = t * stride
        prev = (t - 1) * stride
        oat_t = float(oat[t])
        oat_ct = float(oat_c[t])

        for i in range(m):
            # 1) Air node
            diag_a = float(ca_kw[i] + gs_kw[i] + g_in_kw[i] + U_sub[i, i])
            eq_rows.extend([r_eq, r_eq, r_eq, r_eq, r_eq])
            eq_cols.extend([base + OFF_TA + i, base + OFF_TS + i, base + OFF_TE + i, base + OFF_QH + i, base + OFF_QC + i])
            eq_vals.extend([diag_a, -float(gs_kw[i]), -float(g_in_kw[i]), -1.0, 1.0])
            for j in range(m):
                if j != i and abs(U_sub[i, j]) > 1e-9:
                    eq_rows.append(r_eq)
                    eq_cols.append(base + OFF_TA + j)
                    eq_vals.append(float(U_sub[i, j]))
            rhs_a = float(q_int_kw[i, t] + q_cross_c[t, i])
            if t == 0:
                rhs_a += float(ca_kw[i] * t0_c[i])
            else:
                eq_rows.append(r_eq)
                eq_cols.append(prev + OFF_TA + i)
                eq_vals.append(-float(ca_kw[i]))
            b_eq.append(rhs_a)
            r_eq += 1

            # 2) Slab node
            eq_rows.extend([r_eq, r_eq])
            eq_cols.extend([base + OFF_TS + i, base + OFF_TA + i])
            eq_vals.extend([float(cs_kw[i] + gs_kw[i]), -float(gs_kw[i])])
            rhs_s = 0.0
            if t == 0:
                rhs_s += float(cs_kw[i] * ts0_c[i])
            else:
                eq_rows.append(r_eq)
                eq_cols.append(prev + OFF_TS + i)
                eq_vals.append(-float(cs_kw[i]))
            b_eq.append(rhs_s)
            r_eq += 1

            # 3) Ext-wall node
            if cew_kw[i] + g_in_kw[i] + g_out_kw[i] > 1e-9:
                eq_rows.extend([r_eq, r_eq])
                eq_cols.extend([base + OFF_TE + i, base + OFF_TA + i])
                eq_vals.extend([float(cew_kw[i] + g_in_kw[i] + g_out_kw[i]), -float(g_in_kw[i])])
                rhs_e = float(g_out_kw[i] * oat_ct)
                if t == 0:
                    rhs_e += float(cew_kw[i] * te0_c[i])
                else:
                    eq_rows.append(r_eq)
                    eq_cols.append(prev + OFF_TE + i)
                    eq_vals.append(-float(cew_kw[i]))
                b_eq.append(rhs_e)
            else:
                eq_rows.extend([r_eq, r_eq])
                eq_cols.extend([base + OFF_TE + i, base + OFF_TA + i])
                eq_vals.extend([1.0, -1.0])
                b_eq.append(0.0)
            r_eq += 1

            # 4) Comfort slacks
            ub_rows.extend([r_ub, r_ub])
            ub_cols.extend([base + OFF_TA + i, base + OFF_SH + i])
            ub_vals.extend([-1.0, -1.0])
            b_ub.append(-(294.0 - K0))
            r_ub += 1

            ub_rows.extend([r_ub, r_ub])
            ub_cols.extend([base + OFF_TA + i, base + OFF_SC + i])
            ub_vals.extend([1.0, -1.0])
            b_ub.append(297.0 - K0)
            r_ub += 1

            # 5) VAV damper floor & ceiling
            ub_rows.extend([r_ub, r_ub])
            ub_cols.extend([base + OFF_U, base + OFF_F + i])
            ub_vals.extend([float(q_min_200[i]), -1.0])
            b_ub.append(0.0)
            r_ub += 1

            ub_rows.extend([r_ub, r_ub])
            ub_cols.extend([base + OFF_F + i, base + OFF_U])
            ub_vals.extend([1.0, -float(flow_max[i])])
            b_ub.append(0.0)
            r_ub += 1

            # 6) VAV heating & cooling caps
            cap_h = AIR_RHO_CP * (MAX_DISCHARGE_T - 294.0) * 1e-3
            ub_rows.extend([r_ub, r_ub])
            ub_cols.extend([base + OFF_QH + i, base + OFF_F + i])
            ub_vals.extend([1.0, -cap_h])
            b_ub.append(0.0)
            r_ub += 1

            cap_c = AIR_RHO_CP * max(297.0 - min(285.0, oat_t), 0.5) * 1e-3
            ub_rows.extend([r_ub, r_ub])
            ub_cols.extend([base + OFF_QC + i, base + OFF_F + i])
            ub_vals.extend([1.0, -cap_c])
            b_ub.append(0.0)
            r_ub += 1

        # AHU total flow cap: sum(f) - 20*u <= 0
        for i in range(m):
            ub_rows.append(r_ub); ub_cols.append(base + OFF_F + i); ub_vals.append(1.0)
        ub_rows.append(r_ub); ub_cols.append(base + OFF_U); ub_vals.append(-20.0)
        b_ub.append(0.0); r_ub += 1

        # Extra economizer OA cap: f_oa_ex - 0.7*sum(f) <= 0
        for i in range(m):
            ub_rows.append(r_ub); ub_cols.append(base + OFF_F + i); ub_vals.append(-MAX_RECIRC)
        ub_rows.append(r_ub); ub_cols.append(base + OFF_FOA); ub_vals.append(1.0)
        b_ub.append(0.0); r_ub += 1

        # Aggregate AHU gas lower bound (kW)
        oa_h_coeff = 0.0 if ideal_thermo else ((1.0 - MAX_RECIRC) * AIR_RHO_CP * (294.0 - oat_t) * 1e-3)
        for i in range(m):
            ub_rows.extend([r_ub, r_ub, r_ub])
            ub_cols.extend([base + OFF_QH + i, base + OFF_QC + i, base + OFF_F + i])
            ub_vals.extend([1.0, -1.0, oa_h_coeff])
        ub_rows.append(r_ub); ub_cols.append(base + OFF_QGAS); ub_vals.append(-1.0)
        b_ub.append(0.0); r_ub += 1

        # Aggregate AHU chiller lower bound (kW)
        oa_c_coeff = 0.0 if ideal_thermo else (AIR_RHO_CP * (297.0 - oat_t) * 1e-3)
        for i in range(m):
            ub_rows.extend([r_ub, r_ub, r_ub])
            ub_cols.extend([base + OFF_QC + i, base + OFF_QH + i, base + OFF_F + i])
            ub_vals.extend([1.0, -1.0, -(1.0 - MAX_RECIRC) * oa_c_coeff])
        ub_rows.extend([r_ub, r_ub])
        ub_cols.extend([base + OFF_FOA, base + OFF_QCH])
        ub_vals.extend([-oa_c_coeff, -1.0])
        b_ub.append(0.0); r_ub += 1

    if milp_night_steps > 0:
        for t in range(force_off_steps, min(60, milp_night_steps)):
            if (t % 3) != 0:
                t_blk = (t // 3) * 3
                eq_rows.extend([r_eq, r_eq])
                eq_cols.extend([t * stride + OFF_U, t_blk * stride + OFF_U])
                eq_vals.extend([1.0, -1.0])
                b_eq.append(0.0)
                r_eq += 1

    A_eq = sp.coo_matrix((eq_vals, (eq_rows, eq_cols)), shape=(r_eq, n_vars)).tocsc()
    A_ub = sp.coo_matrix((ub_vals, (ub_rows, ub_cols)), shape=(r_ub, n_vars)).tocsc()

    if milp_night_steps > 0:
        A_all = sp.vstack([A_eq, A_ub], format="csc")
        lb_c = np.concatenate([np.asarray(b_eq), np.full(r_ub, -np.inf)])
        ub_c = np.concatenate([np.asarray(b_eq), np.asarray(b_ub)])
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_all, lb_c, ub_c),
            options={"time_limit": 20.0, "mip_rel_gap": 0.002},
        )
    else:
        res = linprog(
            c, A_ub=A_ub, b_ub=np.asarray(b_ub), A_eq=A_eq, b_eq=np.asarray(b_eq),
            bounds=list(zip(lb, ub)), method="highs", options={"time_limit": 60.0},
        )

    if not res.success:
        return {"ok": False, "t_end": t0.copy(), "ts_end": ts0.copy(), "te_end": te0.copy()}

    x = res.x.reshape(T, stride)
    sh = x[:, OFF_SH : OFF_SH + m]
    sc = x[:, OFF_SC : OFF_SC + m]
    step_comf = ((sh + sc) * (w_comf.T / 5.0)).sum(axis=1)
    step_tot = (x * c.reshape(T, stride)).sum(axis=1)
    step_ec = step_tot - step_comf

    u_sol = x[:, OFF_U]
    f_sol = x[:, OFF_F : OFF_F + m]
    f_oa_ex = x[:, OFF_FOA]
    qh_sol = x[:, OFF_QH : OFF_QH + m]
    qc_sol = x[:, OFF_QC : OFF_QC + m]
    qgas_sol = x[:, OFF_QGAS]
    qch_sol = x[:, OFF_QCH]

    # Exact LP decomposition into Fan / Idle / OA_active / Env (in score units & kWh)
    e_elec_kw = e_elec * 1e3
    e_gas_kw = np.array([
        (e_elec[t] * 1e3 / float(np.clip(3.2 + (oat[t] - 280.15) * 0.05, 1.0, 5.0))) if is_ashp else (e_gas[t] * 1e3)
        for t in range(T)
    ])

    is_idle_z = (qh_sol < 1e-3) & (qc_sol < 1e-3)
    f_idle = np.where(is_idle_z, f_sol, 0.0)
    f_act = np.where(~is_idle_z, f_sol, 0.0)

    fan_idle_kw = f_idle.sum(axis=1) * (2.0 - MAX_RECIRC) * p_fan_per_flow_kw
    fan_act_kw = (f_act.sum(axis=1) * (2.0 - MAX_RECIRC) + f_oa_ex) * p_fan_per_flow_kw
    fan_idle_score = e_elec_kw * fan_idle_kw
    fan_act_score = e_elec_kw * fan_act_kw

    # OA thermal load on idle vs active airflow
    oa_coeff_h = (1.0 - MAX_RECIRC) * AIR_RHO_CP * (294.0 - oat) * 1e-3
    oa_coeff_c = (1.0 - MAX_RECIRC) * AIR_RHO_CP * (oat - 297.0) * 1e-3
    has_gas = qgas_sol > 1e-4
    has_ch = qch_sol > 1e-4
    oa_idle_kw = np.where(has_gas, f_idle.sum(axis=1) * oa_coeff_h, np.where(has_ch, f_idle.sum(axis=1) * oa_coeff_c, 0.0))
    oa_act_kw = np.where(has_gas, f_act.sum(axis=1) * oa_coeff_h, np.where(has_ch, f_act.sum(axis=1) * oa_coeff_c, 0.0))

    oa_idle_score = np.where(has_gas, e_gas_kw * oa_idle_kw, np.where(has_ch, (e_elec_kw / CHILLER_COP) * oa_idle_kw, 0.0))
    oa_act_score = np.where(has_gas, e_gas_kw * oa_act_kw, np.where(has_ch, (e_elec_kw / CHILLER_COP) * oa_act_kw, 0.0))
    env_score = step_ec - fan_idle_score - fan_act_score - oa_idle_score - oa_act_score

    return {
        "ok": True,
        "u": u_sol,
        "comf": step_comf,
        "ec": step_ec,
        "fan_idle_score": fan_idle_score,
        "fan_act_score": fan_act_score,
        "oa_idle_score": oa_idle_score,
        "oa_act_score": oa_act_score,
        "env_score": env_score,
        "oa_idle_kw": oa_idle_kw,
        "oa_act_kw": oa_act_kw,
        "fan_idle_kw": fan_idle_kw,
        "fan_act_kw": fan_act_kw,
        "qgas_kw": qgas_sol,
        "qch_kw": qch_sol,
        "t_end": x[-1, OFF_TA : OFF_TA + m] + K0,
        "ts_end": x[-1, OFF_TS : OFF_TS + m] + K0,
        "te_end": x[-1, OFF_TE : OFF_TE + m] + K0,
    }


def run_one_scenario(args: tuple[dict, int]) -> dict[str, Any]:
    entry, steps = args
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
    from tools.diagnose_hourly_oracle import solve_ahu_lp
    from tools.smart_mpc import AIR_RHO_CP, CHILLER_COP, FAN_EFF, MAX_RECIRC, MIN_DAMPER, MIN_P_PA, P_DESIGN, SmartMPCPolicy

    t_start_wall = time.time()
    gin_path = Path(entry["gin"])
    env = load_hybrid_environment(gin_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    pol = SmartMPCPolicy(meta, spec)
    ts = env.reset()
    obs = ts.observation if hasattr(ts, "observation") else ts[0]

    sim = env.building.simulator
    bldg = sim.building
    vids = list(pol.fs.zone_ids)
    V = len(vids)
    dt = float(sim.time_step_sec)

    phys = extract_exact_3node_physics(sim, vids)
    v_rooms = phys["v_rooms"]
    t_init = np.array([sim._hvac.vavs[vid].zone_air_temperature for vid in vids], dtype=np.float64)

    # Telemetry arrays
    T_true = np.zeros((steps, V), dtype=np.float64)
    Q_hvac = np.zeros((steps, V), dtype=np.float64)
    Q_int_true = np.zeros((steps, V), dtype=np.float64)
    OAT = np.zeros(steps, dtype=np.float64)
    hour_arr = np.zeros(steps, dtype=np.float64)
    hour_int_arr = np.zeros(steps, dtype=np.int32)
    is_wknd_arr = np.zeros(steps, dtype=bool)
    e_elec_arr = np.zeros(steps, dtype=np.float64)
    e_gas_arr = np.zeros(steps, dtype=np.float64)
    w_comf_fair = np.zeros((V, steps), dtype=np.float64)

    v85_score = np.zeros(steps, dtype=np.float64)
    v85_comf = np.zeros(steps, dtype=np.float64)
    v85_ec = np.zeros(steps, dtype=np.float64)
    v85_on_frac = np.zeros(steps, dtype=np.float64)

    # Exact v8.5 decomposition arrays
    v85_env_score = np.zeros(steps, dtype=np.float64)
    v85_oa_act_score = np.zeros(steps, dtype=np.float64)
    v85_oa_idle_score = np.zeros(steps, dtype=np.float64)
    v85_fan_act_score = np.zeros(steps, dtype=np.float64)
    v85_fan_idle_score = np.zeros(steps, dtype=np.float64)
    v85_fan_highp_score = np.zeros(steps, dtype=np.float64)
    v85_tank_simul_score = np.zeros(steps, dtype=np.float64)

    v85_oa_act_kw = np.zeros(steps, dtype=np.float64)
    v85_oa_idle_kw = np.zeros(steps, dtype=np.float64)
    v85_fan_idle_kw = np.zeros(steps, dtype=np.float64)
    v85_gas_kw = np.zeros(steps, dtype=np.float64)
    v85_ch_kw = np.zeros(steps, dtype=np.float64)
    v85_fan_kw = np.zeros(steps, dtype=np.float64)

    # Save states at Day 2 start (step 288) for MILP
    t0_d2 = None; ts0_d2 = None; te0_d2 = None

    for s in range(steps):
        cur_ts = sim.current_timestamp
        loc_ts = cur_ts.tz_convert(sim._hvac.schedule.time_zone) if cur_ts.tz is not None else cur_ts
        hr = loc_ts.hour + loc_ts.minute / 60.0
        hr_i = int(loc_ts.hour)
        wknd = loc_ts.dayofweek >= 5
        oat_t = float(sim._weather_controller.get_current_temp(cur_ts))
        OAT[s] = oat_t
        hour_arr[s] = hr
        hour_int_arr[s] = hr_i
        is_wknd_arr[s] = wknd
        e_elec_arr[s] = pol._energy_carbon_cost(1.0, 0.0, hr_i, wknd)
        e_gas_arr[s] = pol._energy_carbon_cost(0.0, 1.0, hr_i, wknd)

        # Exact internal gains used by simulator on this step
        is_c = sim._hvac.is_comfort_mode(cur_ts)
        frac = 1.0 if is_c else float(sim._internal_gain_standby_fraction)
        cv_a = (bldg.cv_size_cm / 100.0) ** 2
        t_end = cur_ts + pd.Timedelta(dt, unit="s")
        for vi, rooms in enumerate(v_rooms):
            q_i = 0.0
            for r in rooms:
                occ_z = sim._occupancy.average_zone_occupancy(r, cur_ts, t_end) if sim._occupancy is not None else 0.0
                q_i += sim._internal_gain_w_per_m2 * cv_a * len(bldg.room_dict[r]) * frac + occ_z * sim._occupant_sensible_heat_w
            Q_int_true[s, vi] = q_i

        obs_arr = np.asarray(obs, dtype=np.float64).ravel()
        ch = pol.fs.sample(obs_arr)
        act = validate_action(pol.get_action(obs, ch=ch), spec)
        res = env.step(act)
        obs = res.observation if hasattr(res, "observation") else res[0]
        r_val = abs(float(res.reward if hasattr(res, "reward") else res[1]))
        ri = env.get_reward_info()
        rr = env.reward_function.compute_reward(ri)

        v85_score[s] = r_val
        v85_comf[s] = abs(0.6 * float(rr.normalized_productivity_regret))
        v85_ec[s] = abs(0.2 * float(rr.normalized_energy_cost)) + abs(0.2 * float(rr.normalized_carbon_emission))

        # Causal comfort weight
        tot_occ = sum(z.average_occupancy for z in ri.zone_reward_infos.values())
        if tot_occ > 0.0:
            w_comf_fair[:, s] = 0.6 / max(V, 1)

        # True zone temps & HVAC heat
        avg_t = bldg.get_zone_average_temps()
        for vi, rooms in enumerate(v_rooms):
            areas = [len(bldg.room_dict[r]) for r in rooms]
            T_true[s, vi] = sum(avg_t[r] * a for r, a in zip(rooms, areas)) / max(sum(areas), 1)
            q_tot = sum(float(bldg.input_q[np.transpose(bldg.room_dict[r])[0], np.transpose(bldg.room_dict[r])[1]].sum()) for r in rooms)
            Q_hvac[s, vi] = q_tot - Q_int_true[s, vi]

        # Exact v8.5 HVAC telemetry & decomposition
        ahs = sim._hvac.air_handler
        ahus = ahs.ahus if hasattr(ahs, "ahus") else [ahs]
        v85_on_frac[s] = sum(1 for a in ahus if a.run_command.value == 1) / max(len(ahus), 1)

        gas_w = sum(b.natural_gas_heating_energy_rate for b in ri.boiler_reward_infos.values())
        ch_w = sum(abs(a.air_conditioning_electrical_energy_rate) for a in ri.air_handler_reward_infos.values())
        fan_w = sum(a.blower_electrical_energy_rate for a in ri.air_handler_reward_infos.values())
        v85_gas_kw[s] = gas_w * 1e-3
        v85_ch_kw[s] = ch_w * 1e-3
        v85_fan_kw[s] = fan_w * 1e-3

        ee_w = e_elec_arr[s]
        eg_w = (ee_w / float(np.clip(3.2 + (oat_t - 280.15) * 0.05, 1.0, 5.0))) if pol._is_ashp else e_gas_arr[s]

        # Per-AHU breakdown of OA (active vs idle) and Fan (active 200Pa vs idle 200Pa vs P>200Pa)
        oa_act_w_step = 0.0
        oa_idle_w_step = 0.0
        oa_act_sc_step = 0.0
        oa_idle_sc_step = 0.0
        fan_act_w_step = 0.0
        fan_idle_w_step = 0.0
        fan_highp_w_step = 0.0
        rh_deliv_w_step = 0.0
        simul_hc_w_step = 0.0

        for ai, a in enumerate(ahus):
            if a.run_command.value != 1:
                continue
            sel = pol.ahu_zones[ai]
            if sel.size == 0:
                continue
            rec = float(np.clip(a.recirculation, 0.0, MAX_RECIRC))
            p_pa = max(float(getattr(a, "supply_air_static_pressure_sensor", getattr(a, "_fan_static_pressure", MIN_P_PA))), MIN_P_PA)
            # Get per-zone airflow from VAVs
            f_z = np.zeros(sel.size, dtype=np.float64)
            rh_z = np.zeros(sel.size, dtype=np.float64)
            dmp_z = np.zeros(sel.size, dtype=np.float64)
            for idx_j, vi in enumerate(sel):
                vav = sim._hvac.vavs[vids[vi]]
                f_z[idx_j] = float(vav.flow_rate_demand)
                dmp_z[idx_j] = float(vav.damper_setting)
                rh_z[idx_j] = float(getattr(vav, "_reheat_power", 0.0))
            t_ret = float(np.sum(f_z * T_true[s, sel]) / max(float(np.sum(f_z)), 1e-9)) if f_z.sum() > 0 else float(T_true[s, sel].mean())

            # Idle zone = sitting near MIN_DAMPER with negligible thermal delivery
            is_idle = (dmp_z <= MIN_DAMPER + 0.025) & (np.abs(Q_hvac[s, sel]) < 150.0)
            f_idle = float(f_z[is_idle].sum())
            f_act = float(f_z[~is_idle].sum())

            fan_tot_ahu = float(f_z.sum()) * p_pa / FAN_EFF * (2.0 - rec)
            f_i_200 = f_idle * MIN_P_PA / FAN_EFF * (2.0 - rec)
            f_a_200 = f_act * MIN_P_PA / FAN_EFF * (2.0 - rec)
            fan_idle_w_step += f_i_200
            fan_act_w_step += f_a_200
            fan_highp_w_step += max(0.0, fan_tot_ahu - f_i_200 - f_a_200)

            # Cooling coil power on this AHU
            ah_ri = ri.air_handler_reward_infos.get(a.device_id(), None)
            ch_ahu_w = abs(ah_ri.air_conditioning_electrical_energy_rate) if ah_ri is not None else 0.0

            # OA enthalpy relative to zone setpoint/return
            oa_i_w = (1.0 - rec) * AIR_RHO_CP * f_idle * (t_ret - oat_t)
            oa_a_w = (1.0 - rec) * AIR_RHO_CP * f_act * (t_ret - oat_t)

            if ch_ahu_w > 50.0:
                # Mechanical cooling mode: hot OA > t_ret adds chiller load, cool OA < t_ret saves chiller
                oa_idle_w_step += (-oa_i_w)
                oa_act_w_step += (-oa_a_w)
                oa_idle_sc_step += (ee_w / CHILLER_COP) * (-oa_i_w)
                oa_act_sc_step += (ee_w / CHILLER_COP) * (-oa_a_w)
            elif gas_w > 50.0 or Q_hvac[s, sel].sum() > 100.0:
                # Heating mode: cold OA < t_ret adds gas load
                oa_idle_w_step += oa_i_w
                oa_act_w_step += oa_a_w
                oa_idle_sc_step += eg_w * oa_i_w
                oa_act_sc_step += eg_w * oa_a_w

        # Recompute actual fan normalization to match reward info fan_w exactly
        fan_sum_raw = fan_idle_w_step + fan_act_w_step + fan_highp_w_step
        if fan_sum_raw > 1e-6 and fan_w > 0.0:
            sc_f = fan_w / fan_sum_raw
            fan_idle_w_step *= sc_f
            fan_act_w_step *= sc_f
            fan_highp_w_step *= sc_f

        v85_fan_idle_kw[s] = fan_idle_w_step * 1e-3
        v85_oa_act_kw[s] = oa_act_w_step * 1e-3
        v85_oa_idle_kw[s] = oa_idle_w_step * 1e-3

        v85_fan_act_score[s] = ee_w * fan_act_w_step
        v85_fan_idle_score[s] = ee_w * fan_idle_w_step
        v85_fan_highp_score[s] = ee_w * fan_highp_w_step

        fan_sc_tot = v85_fan_act_score[s] + v85_fan_idle_score[s] + v85_fan_highp_score[s]
        thermal_sc = v85_ec[s] - fan_sc_tot

        # Tank / Simul H+C: boiler net charge/loss when gas_w > 0 and sum(Q_hvac) vs gas_w
        # Approximate reheat delivered = gas_w_coil_draw; even cleaner: tank loss = max(0, gas_w - max(0, sum(Q_hvac)+oa_heat))
        if gas_w > 10.0 and ch_w > 10.0:
            simul_w = min(gas_w, ch_w * CHILLER_COP)
            simul_sc = min(eg_w * gas_w, ee_w * ch_w)
        else:
            simul_sc = 0.0
        tank_net_sc = max(0.0, eg_w * (gas_w - max(0.0, float(Q_hvac[s].sum()) + max(0.0, oa_act_w_step + oa_idle_w_step)))) if gas_w > 1e4 else 0.0
        v85_tank_simul_score[s] = simul_sc + tank_net_sc
        v85_oa_act_score[s] = oa_act_sc_step
        v85_oa_idle_score[s] = oa_idle_sc_step
        v85_env_score[s] = thermal_sc - oa_act_sc_step - oa_idle_sc_step - v85_tank_simul_score[s]

    # Verify 3-node physics replay accuracy vs 2-node online model!
    Ta_3n, Ts_3n, Te_3n = replay_3node_physics(phys, t_init, OAT, Q_int_true, Q_hvac)
    Ta_2n = replay_2node_model(pol._model, t_init, OAT, Q_int_true, Q_hvac)
    rmse_3n = float(np.sqrt(np.mean((Ta_3n[288:] - T_true[288:]) ** 2)))
    rmse_2n = float(np.sqrt(np.mean((Ta_2n[288:] - T_true[288:]) ** 2)))

    # 1) Solve LB_phys_thermo (Per-AHU Exact-PDE Ideal Thermodynamic Floor, zero OA/fan/idle)
    thermo_comf = np.zeros(steps)
    thermo_ec = np.zeros(steps)
    ok_thermo = True
    flow_max_all = np.where(pol.fs.sample(np.asarray(obs, dtype=np.float64).ravel())["zone"]["flow"] > 0.05,
                            pol.fs.sample(np.asarray(obs, dtype=np.float64).ravel())["zone"]["flow"], 2.0)
    for ai in range(pol.k):
        sel = pol.ahu_zones[ai]
        if sel.size == 0:
            continue
        t_cur, ts_cur, te_cur = t_init[sel].copy(), t_init[sel].copy(), t_init[sel].copy()
        for s0 in range(0, steps, 288):
            s1 = min(steps, s0 + 288)
            r_th = solve_ahu_phys_lp_chunk(
                sel, phys, t_cur, ts_cur, te_cur, T_true[s0:s1], flow_max_all[sel],
                OAT[s0:s1], Q_int_true[s0:s1, sel].T, w_comf_fair[sel, s0:s1],
                e_elec_arr[s0:s1], e_gas_arr[s0:s1], pol._is_ashp, ideal_thermo=True
            )
            ok_thermo = ok_thermo and r_th["ok"]
            if r_th["ok"]:
                thermo_comf[s0:s1] += r_th["comf"]
                thermo_ec[s0:s1] += r_th["ec"]
                t_cur, ts_cur, te_cur = r_th["t_end"], r_th["ts_end"], r_th["te_end"]

    # 2) Solve LB_phys_hvac (Per-AHU Exact-PDE + Full Simulator HVAC Constraints)
    lp_hvac_comf = np.zeros(steps)
    lp_hvac_ec = np.zeros(steps)
    lp_hvac_env = np.zeros(steps)
    lp_hvac_oa_act = np.zeros(steps)
    lp_hvac_oa_idle = np.zeros(steps)
    lp_hvac_fan_act = np.zeros(steps)
    lp_hvac_fan_idle = np.zeros(steps)
    lp_hvac_on = np.zeros(steps)
    ok_phys_hvac = True

    # 3) Solve LB_model_2node (Online 2-Node Model + Same HVAC Constraints)
    lp_mod_comf = np.zeros(steps)
    lp_mod_ec = np.zeros(steps)
    ok_mod = True

    flow_max_all = np.where(pol.fs.sample(np.asarray(obs, dtype=np.float64).ravel())["zone"]["flow"] > 0.05,
                            pol.fs.sample(np.asarray(obs, dtype=np.float64).ravel())["zone"]["flow"], 2.0)
    ca_m, gm_m, ua_m, cm_m = pol._model._params(None)

    for ai in range(pol.k):
        sel = pol.ahu_zones[ai]
        if sel.size == 0:
            continue
        t_cur, ts_cur, te_cur = t_init[sel].copy(), t_init[sel].copy(), t_init[sel].copy()
        for s0 in range(0, steps, 288):
            s1 = min(steps, s0 + 288)
            r_ahu = solve_ahu_phys_lp_chunk(
                sel, phys, t_cur, ts_cur, te_cur, T_true[s0:s1], flow_max_all[sel],
                OAT[s0:s1], Q_int_true[s0:s1, sel].T, w_comf_fair[sel, s0:s1],
                e_elec_arr[s0:s1], e_gas_arr[s0:s1], pol._is_ashp
            )
            ok_phys_hvac = ok_phys_hvac and r_ahu["ok"]
            if r_ahu["ok"]:
                lp_hvac_comf[s0:s1] += r_ahu["comf"]
                lp_hvac_ec[s0:s1] += r_ahu["ec"]
                lp_hvac_env[s0:s1] += r_ahu["env_score"]
                lp_hvac_oa_act[s0:s1] += r_ahu["oa_act_score"]
                lp_hvac_oa_idle[s0:s1] += r_ahu["oa_idle_score"]
                lp_hvac_fan_act[s0:s1] += r_ahu["fan_act_score"]
                lp_hvac_fan_idle[s0:s1] += r_ahu["fan_idle_score"]
                lp_hvac_on[s0:s1] += r_ahu["u"] / max(pol.k, 1)
                t_cur, ts_cur, te_cur = r_ahu["t_end"], r_ahu["ts_end"], r_ahu["te_end"]

        ok_m, mc_m, mec_m, _ = solve_ahu_lp(
            sel, t_init[sel], t_init[sel], ca_m[sel], gm_m[sel], ua_m[sel], cm_m[sel],
            flow_max_all[sel], OAT, Q_int_true[:, sel].T, w_comf_fair[sel],
            e_elec_arr, e_gas_arr, pol._is_ashp, chunk_steps=288
        )
        ok_mod = ok_mod and ok_m
        lp_mod_comf += mc_m
        lp_mod_ec += mec_m

    # 4) Deep-Night Exact MILP on Day 2 (steps 288..576)
    milp_res = {}
    d2 = slice(288, 576)
    for m_name, f_off in [("free_night", 0), ("off_00_05", 60), ("off_00_0530", 66)]:
        tot_m = 0.0
        on_by_hr = np.zeros(6, dtype=np.float64)
        ok_m_all = True
        for ai in range(pol.k):
            sel = pol.ahu_zones[ai]
            if sel.size == 0:
                continue
            rm = solve_ahu_phys_lp_chunk(
                sel, phys, T_true[287, sel], Ts_3n[287, sel], Te_3n[287, sel], T_true[d2],
                flow_max_all[sel], OAT[d2], Q_int_true[d2, sel].T, w_comf_fair[sel, d2],
                e_elec_arr[d2], e_gas_arr[d2], pol._is_ashp,
                force_off_steps=f_off, milp_night_steps=72,
            )
            ok_m_all = ok_m_all and rm["ok"]
            if rm["ok"]:
                tot_m += float((rm["comf"] + rm["ec"]).mean())
                for h in range(6):
                    on_by_hr[h] += float(rm["u"][h * 12 : (h + 1) * 12].mean()) / max(pol.k, 1)
        milp_res[m_name] = {
            "ok": ok_m_all,
            "day2_score": tot_m,
            "night_on_hr0_5": [round(float(x), 3) for x in on_by_hr],
        }

    # If transition scenario (denver_5 or minneapolis_5), also check hot-summer Day 16 MILP!
    summer_milp = None
    if entry["scenario"].endswith("denver_5") or entry["scenario"].endswith("minneapolis_5"):
        # Fast-step v8.5 to Day 16 (step 4320..4608)
        s_d16_start = 15 * 288
        s_d16_end = 16 * 288
        OAT16 = np.zeros(288)
        Qint16 = np.zeros((288, V))
        T16 = np.zeros((288, V))
        ee16 = np.zeros(288); eg16 = np.zeros(288)
        wc16 = np.zeros((V, 288))
        # Continue stepping env from step 1440 -> 4608
        for s in range(steps, s_d16_end):
            cur_ts = sim.current_timestamp
            loc_ts = cur_ts.tz_convert(sim._hvac.schedule.time_zone) if cur_ts.tz is not None else cur_ts
            hr_i = int(loc_ts.hour)
            wknd = loc_ts.dayofweek >= 5
            oat_t = float(sim._weather_controller.get_current_temp(cur_ts))
            if s >= s_d16_start:
                idx16 = s - s_d16_start
                OAT16[idx16] = oat_t
                ee16[idx16] = pol._energy_carbon_cost(1.0, 0.0, hr_i, wknd)
                eg16[idx16] = pol._energy_carbon_cost(0.0, 1.0, hr_i, wknd)
                is_c = sim._hvac.is_comfort_mode(cur_ts)
                frac = 1.0 if is_c else float(sim._internal_gain_standby_fraction)
                t_end = cur_ts + pd.Timedelta(dt, unit="s")
                for vi, rooms in enumerate(v_rooms):
                    q_i = 0.0
                    for r in rooms:
                        occ_z = sim._occupancy.average_zone_occupancy(r, cur_ts, t_end) if sim._occupancy is not None else 0.0
                        q_i += sim._internal_gain_w_per_m2 * cv_a * len(bldg.room_dict[r]) * frac + occ_z * sim._occupant_sensible_heat_w
                    Qint16[idx16, vi] = q_i
            act = validate_action(pol.get_action(obs), spec)
            res = env.step(act)
            obs = res.observation if hasattr(res, "observation") else res[0]
            if s >= s_d16_start:
                idx16 = s - s_d16_start
                ri = env.get_reward_info()
                tot_occ = sum(z.average_occupancy for z in ri.zone_reward_infos.values())
                if tot_occ > 0.0:
                    wc16[:, idx16] = 0.6 / max(V, 1)
                avg_t = bldg.get_zone_average_temps()
                for vi, rooms in enumerate(v_rooms):
                    areas = [len(bldg.room_dict[r]) for r in rooms]
                    T16[idx16, vi] = sum(avg_t[r] * a for r, a in zip(rooms, areas)) / max(sum(areas), 1)

        summer_milp = {"oat_min_c": float(OAT16.min() - K0), "oat_max_c": float(OAT16.max() - K0)}
        for m_name, f_off in [("free_night", 0), ("off_00_05", 60)]:
            tot_m = 0.0; on_by_hr = np.zeros(6); ok_m_all = True
            for ai in range(pol.k):
                sel = pol.ahu_zones[ai]
                if sel.size == 0:
                    continue
                rm = solve_ahu_phys_lp_chunk(
                    sel, phys, T16[0, sel], T16[0, sel], 0.5 * (T16[0, sel] + OAT16[0]), T16,
                    flow_max_all[sel], OAT16, Qint16[:, sel].T, wc16[sel], ee16, eg16, pol._is_ashp,
                    force_off_steps=f_off, milp_night_steps=72,
                )
                ok_m_all = ok_m_all and rm["ok"]
                if rm["ok"]:
                    tot_m += float((rm["comf"] + rm["ec"]).mean())
                    for h in range(6):
                        on_by_hr[h] += float(rm["u"][h * 12 : (h + 1) * 12].mean()) / max(pol.k, 1)
            summer_milp[m_name] = {
                "ok": ok_m_all, "day16_score": tot_m,
                "night_on_hr0_5": [round(float(x), 3) for x in on_by_hr],
            }

    env.close()

    # Aggregate hourly (00..23)
    hourly = {}
    for h in range(24):
        m_h = hour_int_arr == h
        hourly[str(h)] = {
            "oat_c": float(OAT[m_h].mean() - K0),
            "v85_tot": float(v85_score[m_h].mean()),
            "v85_comf": float(v85_comf[m_h].mean()),
            "v85_env": float(v85_env_score[m_h].mean()),
            "v85_oa_act": float(v85_oa_act_score[m_h].mean()),
            "v85_oa_idle": float(v85_oa_idle_score[m_h].mean()),
            "v85_fan_act": float(v85_fan_act_score[m_h].mean()),
            "v85_fan_idle": float(v85_fan_idle_score[m_h].mean()),
            "v85_fan_highp": float(v85_fan_highp_score[m_h].mean()),
            "v85_tank_simul": float(v85_tank_simul_score[m_h].mean()),
            "v85_on_frac": float(v85_on_frac[m_h].mean()),
            "lb_model_tot": float((lp_mod_comf[m_h] + lp_mod_ec[m_h]).mean()),
            "lb_phys_hvac_tot": float((lp_hvac_comf[m_h] + lp_hvac_ec[m_h]).mean()),
            "lb_phys_hvac_env": float(lp_hvac_env[m_h].mean()),
            "lb_phys_hvac_oa_act": float(lp_hvac_oa_act[m_h].mean()),
            "lb_phys_hvac_idle": float((lp_hvac_oa_idle[m_h] + lp_hvac_fan_idle[m_h]).mean()),
            "lb_phys_hvac_fan_act": float(lp_hvac_fan_act[m_h].mean()),
            "lb_phys_hvac_on": float(lp_hvac_on[m_h].mean()),
            "lb_phys_thermo_tot": float((thermo_comf[m_h] + thermo_ec[m_h]).mean()),
        }

    return {
        "scenario": entry["scenario"],
        "V": V,
        "K": pol.k,
        "oat_mean_c": float(OAT.mean() - K0),
        "rmse_phys_3node": rmse_3n,
        "rmse_model_2node": rmse_2n,
        "ok_thermo": ok_thermo,
        "ok_phys_hvac": ok_phys_hvac,
        "ok_model": ok_mod,
        "v85_total": float(v85_score.mean()),
        "v85_comf": float(v85_comf.mean()),
        "v85_ec": float(v85_ec.mean()),
        "lb_model_total": float((lp_mod_comf + lp_mod_ec).mean()),
        "lb_phys_hvac_total": float((lp_hvac_comf + lp_hvac_ec).mean()),
        "lb_phys_thermo_total": float((thermo_comf + thermo_ec).mean()),
        "decomp_v85": {
            "env": float(v85_env_score.mean()),
            "oa_act": float(v85_oa_act_score.mean()),
            "oa_idle": float(v85_oa_idle_score.mean()),
            "fan_act": float(v85_fan_act_score.mean()),
            "fan_idle": float(v85_fan_idle_score.mean()),
            "fan_highp": float(v85_fan_highp_score.mean()),
            "tank_simul": float(v85_tank_simul_score.mean()),
            "comf": float(v85_comf.mean()),
            "oa_act_kwh": float(v85_oa_act_kw.sum() * dt / 3.6e6),
            "oa_idle_kwh": float(v85_oa_idle_kw.sum() * dt / 3.6e6),
            "fan_idle_kwh": float(v85_fan_idle_kw.sum() * dt / 3.6e6),
        },
        "decomp_lp_phys_hvac": {
            "env": float(lp_hvac_env.mean()),
            "oa_act": float(lp_hvac_oa_act.mean()),
            "oa_idle": float(lp_hvac_oa_idle.mean()),
            "fan_act": float(lp_hvac_fan_act.mean()),
            "fan_idle": float(lp_hvac_fan_idle.mean()),
            "comf": float(lp_hvac_comf.mean()),
        },
        "milp_day2": milp_res,
        "milp_day16_summer": summer_milp,
        "hourly": hourly,
        "wall_s": time.time() - t_start_wall,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_name = {e["scenario"]: e for e in manifest["scenarios"]}
    entries = [by_name[s] for s in TARGET_SCENARIOS if s in by_name]

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(entries))) as ex:
        futs = {ex.submit(run_one_scenario, (e, args.steps)): e["scenario"] for e in entries}
        for fut in as_completed(futs):
            sname = futs[fut]
            r = fut.result()
            results.append(r)
            print(
                f"  [done] {sname:<30} v85={r['v85_total']:.5f} | LB_mod={r['lb_model_total']:.5f} "
                f"| LB_phys_hvac={r['lb_phys_hvac_total']:.5f} | LB_thermo={r['lb_phys_thermo_total']:.5f} "
                f"| RMSE(3N/2N)={r['rmse_phys_3node']:.2f}/{r['rmse_model_2node']:.2f}K "
                f"| ok=({r['ok_thermo']},{r['ok_phys_hvac']},{r['ok_model']}) {r['wall_s']:.1f}s",
                flush=True,
            )

    order = {s: i for i, s in enumerate(TARGET_SCENARIOS)}
    results.sort(key=lambda x: order[x["scenario"]])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"steps": args.steps, "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out} in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
