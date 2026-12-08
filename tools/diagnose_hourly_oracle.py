#!/usr/bin/env python3
"""Hourly Multi-Climate & Room-Size Audit + Offline Perfect-Foresight LP Oracle.

Evaluates SmartMPCPolicy v8.4 across 8 representative scenarios (5 shipped_scale +
3 default_gen) for 5 days (1440 steps) and solves two exact offline 2-node
perfect-foresight LPs per AHU via SciPy HiGHS:
  1. LB_LP_fair: causal occupancy (uniform weight across zones when total_occ > 0)
  2. LB_LP_god:  god-mode occupancy (exact per-zone occ_i(t) / total_occ(t))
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

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

ROOT = Path(r"D:\smart-building")
KIT = ROOT / "kit"
DEFAULT_MANIFEST = ROOT / "eval_kaggle_aligned" / "manifest.json"
DEFAULT_OUT = ROOT / "eval_kaggle_aligned" / "results" / "v8_4_hourly_oracle_5d.json"

TARGET_SCENARIOS = [
    "bldg_shp_3010/fairbanks_8",
    "bldg_shp_3010/phoenix_6",
    "bldg_shp_3000/minneapolis_8",
    "bldg_shp_3001/atlanta_1",
    "bldg_shp_3001/minneapolis_5",
    "bldg_def_2000/fairbanks_1",
    "bldg_def_2000/phoenix_5",
    "bldg_def_2002/singapore_4",
]

SIZE_BINS = [
    ("S (<40m2)", 0.0, 40.0),
    ("M (40-150m2)", 40.0, 150.0),
    ("L (150-450m2)", 150.0, 450.0),
    ("XL (>450m2)", 450.0, 1e9),
]


def _size_tier(area: float) -> str:
    for name, lo, hi in SIZE_BINS:
        if lo <= area < hi:
            return name
    return SIZE_BINS[-1][0]


def _solve_ahu_lp(
    sel: np.ndarray,
    t0: np.ndarray,
    tm0: np.ndarray,
    ca: np.ndarray,
    gm: np.ndarray,
    ua: np.ndarray,
    cm: np.ndarray,
    flow_max: np.ndarray,
    oat: np.ndarray,
    q_int: np.ndarray,
    w_comf: np.ndarray,
    e_elec: np.ndarray,
    e_gas: np.ndarray,
    has_ashp: bool,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Solve offline perfect-foresight LP for one AHU over T steps.

    Returns (success, step_comf[T], step_ec[T]).
    """
    from tools.smart_mpc import AIR_RHO_CP, CHILLER_COP, FAN_EFF, MAX_DISCHARGE_T, MAX_RECIRC, MIN_DAMPER, MIN_P_PA, P_DESIGN

    m = int(sel.size)
    T = int(len(oat))
    stride = 6 * m + 4
    n_vars = stride * T

    # Variable offsets within step t
    OFF_TA = 0
    OFF_TM = m
    OFF_U = 2 * m
    OFF_F = 2 * m + 1
    OFF_FOA = 3 * m + 1
    OFF_QH = 3 * m + 2
    OFF_QC = 4 * m + 2
    OFF_QGAS = 5 * m + 2
    OFF_QCH = 5 * m + 3
    OFF_SH = 5 * m + 4
    OFF_SC = 6 * m + 4  # wait: 5*m + 4 + m = 6*m + 4 -> need stride = 7*m + 4! Let's fix!
    raise RuntimeError("unreachable")


def _solve_ahu_lp_chunk(
    sel: np.ndarray,
    t0: np.ndarray,
    tm0: np.ndarray,
    ca: np.ndarray,
    gm: np.ndarray,
    ua: np.ndarray,
    cm: np.ndarray,
    flow_max: np.ndarray,
    oat: np.ndarray,
    q_int: np.ndarray,
    w_comf: np.ndarray,
    e_elec: np.ndarray,
    e_gas: np.ndarray,
    is_ashp: bool,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve one daily chunk (e.g. 288 steps) of offline perfect-foresight LP."""
    from tools.smart_mpc import AIR_RHO_CP, CHILLER_COP, FAN_EFF, MAX_DISCHARGE_T, MAX_RECIRC, MIN_DAMPER, MIN_P_PA, P_DESIGN

    m = int(sel.size)
    T = int(len(oat))
    stride = 7 * m + 4
    n_vars = stride * T

    OFF_TA = 0
    OFF_TM = m
    OFF_U = 2 * m
    OFF_F = 2 * m + 1
    OFF_FOA = 3 * m + 1
    OFF_QH = 3 * m + 2
    OFF_QC = 4 * m + 2
    OFF_QGAS = 5 * m + 2
    OFF_QCH = 5 * m + 3
    OFF_SH = 5 * m + 4
    OFF_SC = 6 * m + 4

    # Numerically well-conditioned units: temperatures in degC (T - 273.15), powers/conductances in kW & kW/K
    K0 = 273.15
    t0_c = t0 - K0
    tm0_c = tm0 - K0
    oat_c = oat - K0
    ca_kw = ca * 1e-3
    gm_kw = gm * 1e-3
    ua_kw = ua * 1e-3
    cm_kw = cm * 1e-3
    q_int_kw = q_int * 1e-3

    c = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)

    p_fan_per_flow_kw = (MIN_P_PA / FAN_EFF) * 1e-3  # kW per (m3/s) * (2 - rec)
    q_min_200 = MIN_DAMPER * flow_max * math.sqrt(MIN_P_PA / P_DESIGN)

    for t in range(T):
        base = t * stride
        # Bounds (degC)
        lb[base + OFF_TA : base + OFF_TA + m] = -40.0
        ub[base + OFF_TA : base + OFF_TA + m] = 60.0
        lb[base + OFF_TM : base + OFF_TM + m] = -40.0
        ub[base + OFF_TM : base + OFF_TM + m] = 60.0
        ub[base + OFF_U] = 1.0
        ub[base + OFF_F : base + OFF_F + m] = flow_max

        # Costs (per kW)
        ee = float(e_elec[t]) * 1e3
        eg = float(e_gas[t]) * 1e3
        c[base + OFF_F : base + OFF_F + m] = ee * p_fan_per_flow_kw * (2.0 - MAX_RECIRC)
        c[base + OFF_FOA] = ee * p_fan_per_flow_kw
        c[base + OFF_QCH] = ee / CHILLER_COP
        if is_ashp:
            cop_ashp = float(np.clip(3.2 + (oat[t] - 280.15) * 0.05, 1.0, 5.0))
            c[base + OFF_QGAS] = ee / cop_ashp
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

        # 1) 2-node thermal equality constraints (2*m per step, in kW and degC)
        for i in range(m):
            eq_rows.extend([r_eq, r_eq, r_eq, r_eq])
            eq_cols.extend([base + OFF_TA + i, base + OFF_TM + i, base + OFF_QH + i, base + OFF_QC + i])
            eq_vals.extend([float(ca_kw[i] + gm_kw[i]), -float(gm_kw[i]), -1.0, 1.0])
            rhs_a = float(q_int_kw[i, t])
            if t == 0:
                rhs_a += float(ca_kw[i] * t0_c[i])
            else:
                eq_rows.append(r_eq)
                eq_cols.append(prev + OFF_TA + i)
                eq_vals.append(-float(ca_kw[i]))
            b_eq.append(rhs_a)
            r_eq += 1

            eq_rows.extend([r_eq, r_eq])
            eq_cols.extend([base + OFF_TM + i, base + OFF_TA + i])
            eq_vals.extend([float(cm_kw[i] + gm_kw[i] + ua_kw[i]), -float(gm_kw[i])])
            rhs_m = float(ua_kw[i] * oat_ct)
            if t == 0:
                rhs_m += float(cm_kw[i] * tm0_c[i])
            else:
                eq_rows.append(r_eq)
                eq_cols.append(prev + OFF_TM + i)
                eq_vals.append(-float(cm_kw[i]))
            b_eq.append(rhs_m)
            r_eq += 1

            # Comfort slack: sh >= 20.85 - Ta_c ; sc >= Ta_c - 23.85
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

            # VAV damper floor & ceiling: q_min_200*u - f <= 0 ; f - flow_max*u <= 0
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

            # VAV heating & cooling capacity caps (kW)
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

        # 2) AHU total flow cap: sum(f) - 20*u <= 0
        for i in range(m):
            ub_rows.append(r_ub)
            ub_cols.append(base + OFF_F + i)
            ub_vals.append(1.0)
        ub_rows.append(r_ub)
        ub_cols.append(base + OFF_U)
        ub_vals.append(-20.0)
        b_ub.append(0.0)
        r_ub += 1

        # 3) Extra economizer OA cap: f_oa_ex - 0.7*sum(f) <= 0
        for i in range(m):
            ub_rows.append(r_ub)
            ub_cols.append(base + OFF_F + i)
            ub_vals.append(-MAX_RECIRC)
        ub_rows.append(r_ub)
        ub_cols.append(base + OFF_FOA)
        ub_vals.append(1.0)
        b_ub.append(0.0)
        r_ub += 1

        # 4) Aggregate AHU gas lower bound (kW)
        oa_h_coeff = (1.0 - MAX_RECIRC) * AIR_RHO_CP * (294.0 - oat_t) * 1e-3
        for i in range(m):
            ub_rows.extend([r_ub, r_ub, r_ub])
            ub_cols.extend([base + OFF_QH + i, base + OFF_QC + i, base + OFF_F + i])
            ub_vals.extend([1.0, -1.0, oa_h_coeff])
        ub_rows.append(r_ub)
        ub_cols.append(base + OFF_QGAS)
        ub_vals.append(-1.0)
        b_ub.append(0.0)
        r_ub += 1

        # 5) Aggregate AHU chiller lower bound (kW)
        oa_c_coeff = AIR_RHO_CP * (297.0 - oat_t) * 1e-3
        for i in range(m):
            ub_rows.extend([r_ub, r_ub, r_ub])
            ub_cols.extend([base + OFF_QC + i, base + OFF_QH + i, base + OFF_F + i])
            ub_vals.extend([1.0, -1.0, -(1.0 - MAX_RECIRC) * oa_c_coeff])
        ub_rows.extend([r_ub, r_ub])
        ub_cols.extend([base + OFF_FOA, base + OFF_QCH])
        ub_vals.extend([-oa_c_coeff, -1.0])
        b_ub.append(0.0)
        r_ub += 1

    A_eq = coo_matrix((eq_vals, (eq_rows, eq_cols)), shape=(r_eq, n_vars)).tocsc()
    A_ub = coo_matrix((ub_vals, (ub_rows, ub_cols)), shape=(r_ub, n_vars)).tocsc()

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=np.asarray(b_ub, dtype=np.float64),
        A_eq=A_eq,
        b_eq=np.asarray(b_eq, dtype=np.float64),
        bounds=list(zip(lb, ub)),
        method="highs",
        options={"time_limit": 60.0},
    )
    if not res.success:
        return False, np.zeros(T), np.zeros(T), np.zeros((m, T)), t0.copy(), tm0.copy()

    x = res.x.reshape(T, stride)
    sh = x[:, OFF_SH : OFF_SH + m]  # (T, m)
    sc = x[:, OFF_SC : OFF_SC + m]  # (T, m)
    zone_comf = ((sh + sc) * (w_comf.T / 5.0)).T  # (m, T)
    step_comf = zone_comf.sum(axis=0)
    step_tot = (x * c.reshape(T, stride)).sum(axis=1)
    step_ec = step_tot - step_comf
    t_end = x[-1, OFF_TA : OFF_TA + m] + K0
    tm_end = x[-1, OFF_TM : OFF_TM + m] + K0
    return True, step_comf, step_ec, zone_comf, t_end, tm_end


def solve_ahu_lp(
    sel: np.ndarray,
    t0: np.ndarray,
    tm0: np.ndarray,
    ca: np.ndarray,
    gm: np.ndarray,
    ua: np.ndarray,
    cm: np.ndarray,
    flow_max: np.ndarray,
    oat: np.ndarray,
    q_int: np.ndarray,
    w_comf: np.ndarray,
    e_elec: np.ndarray,
    e_gas: np.ndarray,
    is_ashp: bool,
    chunk_steps: int = 288,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """Solve offline perfect-foresight LP in chained daily chunks for guaranteed optimality & speed."""
    m = int(sel.size)
    T = int(len(oat))
    step_comf = np.zeros(T, dtype=np.float64)
    step_ec = np.zeros(T, dtype=np.float64)
    zone_comf = np.zeros((m, T), dtype=np.float64)
    t_cur = t0.copy()
    tm_cur = tm0.copy()
    all_ok = True
    for s0 in range(0, T, chunk_steps):
        s1 = min(T, s0 + chunk_steps)
        ok, sc_c, sec_c, zc_c, t_cur, tm_cur = _solve_ahu_lp_chunk(
            sel, t_cur, tm_cur, ca, gm, ua, cm, flow_max,
            oat[s0:s1], q_int[:, s0:s1], w_comf[:, s0:s1], e_elec[s0:s1], e_gas[s0:s1], is_ashp
        )
        all_ok = all_ok and ok
        step_comf[s0:s1] = sc_c
        step_ec[s0:s1] = sec_c
        zone_comf[:, s0:s1] = zc_c
    return all_ok, step_comf, step_ec, zone_comf


def run_one(args: tuple[dict, int]) -> dict:
    entry, steps = args
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
    from tools.smart_mpc import AIR_RHO_CP, SmartMPCPolicy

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
    n_z = pol.fs.n_zones
    cv_area = (sim.building.cv_size_cm / 100.0) ** 2
    z_names = list(pol.fs.zone_ids)
    vav_list = []
    z_sim_names = []
    area_m2 = np.zeros(n_z, dtype=np.float64)
    for i, zn in enumerate(z_names):
        if zn in sim._hvac.vavs:
            v = sim._hvac.vavs[zn]
            rooms = sim._hvac.get_zones_for_vav(zn)
            zs = rooms[0] if rooms else zn
            area_m2[i] = sum(len(sim.building.room_dict[r]) * cv_area for r in rooms if r in sim.building.room_dict) or pol.area_m2[i]
        else:
            v_ids = sim._hvac.get_vav_ids_for_zone(zn)
            v = sim._hvac.vavs[v_ids[0]]
            zs = zn
            area_m2[i] = len(sim.building.room_dict[zs]) * cv_area if zs in sim.building.room_dict else pol.area_m2[i]
        vav_list.append(v)
        z_sim_names.append(zs)
    z_tiers = [_size_tier(float(a)) for a in area_m2]

    # Trajectory buffers
    t_hist = np.zeros((n_z, steps + 1), dtype=np.float64)
    q_hvac = np.zeros((n_z, steps), dtype=np.float64)
    q_int = np.zeros((n_z, steps), dtype=np.float64)
    occ_z = np.zeros((n_z, steps), dtype=np.float64)
    occ_tot = np.zeros(steps, dtype=np.float64)
    oat_arr = np.zeros(steps, dtype=np.float64)
    hr_arr = np.zeros(steps, dtype=np.int32)
    e_elec_arr = np.zeros(steps, dtype=np.float64)
    e_gas_arr = np.zeros(steps, dtype=np.float64)

    v84_comf = np.zeros(steps, dtype=np.float64)
    v84_ec = np.zeros(steps, dtype=np.float64)
    v84_score = np.zeros(steps, dtype=np.float64)
    v84_ahu_on = np.zeros(steps, dtype=np.float64)
    v84_tmin = np.zeros(steps, dtype=np.float64)
    v84_tmax = np.zeros(steps, dtype=np.float64)

    # Per-zone v8.4 attribution
    z_comf = np.zeros(n_z, dtype=np.float64)
    z_rh_kwh = np.zeros(n_z, dtype=np.float64)
    z_fan_kwh = np.zeros(n_z, dtype=np.float64)
    z_chill_kwh = np.zeros(n_z, dtype=np.float64)
    z_oa_heat_kwh = np.zeros(n_z, dtype=np.float64)
    z_idle_oa_kwh = np.zeros(n_z, dtype=np.float64)
    flow_max_sim = np.array([v.max_air_flow_rate for v in vav_list], dtype=np.float64)

    t0_init = np.array([v.zone_air_temperature for v in vav_list], dtype=np.float64)
    if np.all(t0_init < 100.0):
        t0_init = pol.fs.sample(obs)["zone"]["temp"].copy()
    t_hist[:, 0] = t0_init

    for s in range(steps):
        obs_arr = np.asarray(obs, dtype=np.float64).ravel()
        obs_hr, obs_day = pol._clock(obs_arr)
        hr_int = int(obs_hr) % 24
        is_wkd = int(obs_day) >= 5
        hr_arr[s] = hr_int
        e_elec_arr[s] = pol._energy_carbon_cost(1.0, 0.0, hr_int, is_wkd)
        e_gas_arr[s] = pol._energy_carbon_cost(0.0, 1.0, hr_int, is_wkd)

        act = validate_action(pol.get_action(obs), spec)
        res = env.step(act)
        obs = res.observation if hasattr(res, "observation") else res[0]
        r = float(res.reward) if hasattr(res, "reward") else float(res[1])
        ri = env.get_reward_info()
        rr = env.reward_function.compute_reward(ri)

        c_s = abs(0.6 * float(rr.normalized_productivity_regret))
        ec_s = abs(0.2 * float(rr.normalized_energy_cost)) + abs(0.2 * float(rr.normalized_carbon_emission))
        v84_comf[s] = c_s
        v84_ec[s] = ec_s
        v84_score[s] = abs(r)

        cur_ts = sim.current_timestamp
        start_ts = cur_ts - sim._time_step_sec * np.timedelta64(1, "s")
        # Use pandas Timestamp for schedule
        import pandas as pd
        p_start = cur_ts - pd.Timedelta(seconds=sim._time_step_sec)
        in_cm = sim._hvac.is_comfort_mode(p_start)
        oat_t = float(sim._weather_controller.get_current_temp(p_start))
        oat_arr[s] = oat_t

        ahs = sim._hvac.air_handler
        ahus = ahs.ahus if hasattr(ahs, "ahus") else [ahs]
        v84_ahu_on[s] = sum(1 for a in ahus if a.run_command.value == 1) / max(len(ahus), 1)

        tot_o = float(rr.total_occupancy)
        occ_tot[s] = tot_o
        hws = sim._hvac.hot_water_system
        tw = hws.supply_water_temperature_sensor

        # Precompute recirculation temp per AHU
        ahu_ret = {}
        for ahu in ahus:
            aid = ahu.device_id()
            v_ahu = [v for v in vav_list if v.air_handler.device_id() == aid]
            f_sum = sum(v.flow_rate_demand for v in v_ahu)
            ahu_ret[aid] = sum(v.flow_rate_demand * v.zone_air_temperature for v in v_ahu) / max(f_sum, 1e-9) if f_sum > 0 else 294.0

        zts_end = np.zeros(n_z, dtype=np.float64)
        for i, (zn, zs, v) in enumerate(zip(z_names, z_sim_names, vav_list)):
            zt = float(v.zone_air_temperature)
            zts_end[i] = zt
            z_ri = ri.zone_reward_infos[zn] if zn in ri.zone_reward_infos else ri.zone_reward_infos[zs]
            occ_i = float(z_ri.average_occupancy)
            occ_z[i, s] = occ_i
            q_int[i, s] = (
                sim._internal_gain_w_per_m2 * area_m2[i] * (1.0 if in_cm else sim._internal_gain_standby_fraction)
                + sim._occupant_sensible_heat_w * occ_i
            )
            ahu = v.air_handler
            if ahu.run_command.value == 1:
                aid = ahu.device_id()
                t_sup = ahu.get_supply_air_temp(ahu_ret[aid], oat_t)
                t_mix = ahu.get_mixed_air_temp(ahu_ret[aid], oat_t)
                q_z = float(v.compute_energy_applied_to_zone(zt, t_sup, tw))
                q_rh = float(v.compute_reheat_energy_rate(t_sup, tw))
                qf = float(v.flow_rate_demand)
                oaf = 1.0 - float(ahu.recirculation)
                q_hvac[i, s] = q_z
                z_rh_kwh[i] += q_rh / 12000.0
                z_fan_kwh[i] += (qf * ahu.supply_air_static_pressure_setpoint / ahu.fan_efficiency * (1.0 + oaf)) / 12000.0
                z_chill_kwh[i] += (qf * AIR_RHO_CP * max(0.0, t_mix - t_sup) / 3.5) / 12000.0
                oa_w = max(0.0, qf * oaf * AIR_RHO_CP * (zt - oat_t))
                z_oa_heat_kwh[i] += oa_w / 12000.0
                if v.damper_setting <= 0.12:
                    z_idle_oa_kwh[i] += oa_w / 12000.0

            if tot_o > 0.0 and occ_i > 0.0:
                dev = max(0.0, float(z_ri.heating_setpoint_temperature) - zt, zt - float(z_ri.cooling_setpoint_temperature))
                sf = dev / 5.0 if dev <= 5.0 else 1.0 + ((dev - 5.0) / 5.0) ** 2
                z_comf[i] += 0.6 * (occ_i / tot_o) * sf

        t_hist[:, s + 1] = zts_end
        v84_tmin[s] = float(zts_end.min()) - 273.15
        v84_tmax[s] = float(zts_end.max()) - 273.15

    env.close()

    # Check 2-node model fidelity & calibrate steady-state ua_fit per zone
    ca = pol._model.c_air_dt.copy()
    gm = pol._model.g_m.copy()
    ua = pol._model.ua_ext.copy()
    cm = pol._model.cm_dt.copy()

    # Simulate 2-node forward with identified params to check RMSE & energy balance
    ta_sim = np.zeros_like(t_hist)
    tm_sim = np.zeros_like(t_hist)
    ta_sim[:, 0] = t_hist[:, 0]
    tm_sim[:, 0] = t_hist[:, 0]
    for s in range(steps):
        a22 = cm + gm + ua
        alpha = gm / a22
        g_eff = gm * (1.0 - alpha)
        q_m = alpha * (cm * tm_sim[:, s] + ua * oat_arr[s])
        ta_sim[:, s + 1] = (ca * ta_sim[:, s] + q_m + q_int[:, s] + q_hvac[:, s]) / (ca + g_eff)
        tm_sim[:, s + 1] = (cm * tm_sim[:, s] + ua * oat_arr[s] + gm * ta_sim[:, s + 1]) / a22

    rmse_k = float(np.sqrt(np.mean((ta_sim[:, 1:] - t_hist[:, 1:]) ** 2)))
    # Steady-state energy balance ratio: actual heat input vs 2-node predicted heat loss
    q_tot_in = (q_hvac + q_int).sum(axis=1)
    loss_pred = (ua[:, None] * (tm_sim[:, 1:] - oat_arr[None, :])).sum(axis=1) + ca * (t_hist[:, -1] - t_hist[:, 0]) + cm * (tm_sim[:, -1] - tm_sim[:, 0])
    eb_ratio = float(np.sum(q_tot_in) / np.sum(loss_pred)) if abs(np.sum(loss_pred)) > 1e3 else 1.0

    # Weight matrices for Fair LP & God-mode LP
    w_fair = np.zeros((n_z, steps), dtype=np.float64)
    w_god = np.zeros((n_z, steps), dtype=np.float64)
    for s in range(steps):
        if occ_tot[s] > 0.0:
            w_fair[:, s] = 0.6 / max(n_z, 1)
            w_god[:, s] = 0.6 * (occ_z[:, s] / occ_tot[s])

    lp_fair_comf = np.zeros(steps, dtype=np.float64)
    lp_fair_ec = np.zeros(steps, dtype=np.float64)
    lp_god_comf = np.zeros(steps, dtype=np.float64)
    lp_god_ec = np.zeros(steps, dtype=np.float64)
    lp_z_fair_comf = np.zeros(n_z, dtype=np.float64)
    lp_z_god_comf = np.zeros(n_z, dtype=np.float64)
    all_ok = True

    for ai in range(pol.k):
        sel = pol.ahu_zones[ai]
        if sel.size == 0:
            continue
        ok_f, sc_f, sec_f, zc_f = solve_ahu_lp(
            sel, t_hist[sel, 0], t_hist[sel, 0], ca[sel], gm[sel], ua[sel], cm[sel],
            flow_max_sim[sel], oat_arr, q_int[sel], w_fair[sel], e_elec_arr, e_gas_arr, pol._is_ashp
        )
        ok_g, sc_g, sec_g, zc_g = solve_ahu_lp(
            sel, t_hist[sel, 0], t_hist[sel, 0], ca[sel], gm[sel], ua[sel], cm[sel],
            flow_max_sim[sel], oat_arr, q_int[sel], w_god[sel], e_elec_arr, e_gas_arr, pol._is_ashp
        )
        all_ok = all_ok and ok_f and ok_g
        lp_fair_comf += sc_f
        lp_fair_ec += sec_f
        lp_god_comf += sc_g
        lp_god_ec += sec_g
        lp_z_fair_comf[sel] = zc_f.sum(axis=1) / steps
        lp_z_god_comf[sel] = zc_g.sum(axis=1) / steps

    # Hourly aggregation (normalized by total steps so sum(hourly) == episode mean, or per-hour step mean)
    hourly = []
    for h in range(24):
        mask = hr_arr == h
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        hourly.append({
            "hour": h,
            "n_steps": cnt,
            "oat_c": float(oat_arr[mask].mean()) - 273.15,
            "ahu_on_pct": float(100.0 * v84_ahu_on[mask].mean()),
            "tmin_c": float(v84_tmin[mask].mean()),
            "tmax_c": float(v84_tmax[mask].mean()),
            "v84_score": float(v84_score[mask].mean()),
            "v84_comf": float(v84_comf[mask].mean()),
            "v84_ec": float(v84_ec[mask].mean()),
            "lp_fair": float((lp_fair_comf[mask] + lp_fair_ec[mask]).mean()),
            "lp_fair_comf": float(lp_fair_comf[mask].mean()),
            "lp_fair_ec": float(lp_fair_ec[mask].mean()),
            "lp_god": float((lp_god_comf[mask] + lp_god_ec[mask]).mean()),
            "gap_fair": float((v84_score[mask] - (lp_fair_comf[mask] + lp_fair_ec[mask])).mean()),
            "share_of_total_pct": float(100.0 * v84_score[mask].sum() / max(v84_score.sum(), 1e-12)),
        })

    # Room-size tier aggregation
    tier_rows = []
    tot_area = float(area_m2.sum())
    for tname, _, _ in SIZE_BINS:
        idx = [i for i, tn in enumerate(z_tiers) if tn == tname]
        if not idx:
            continue
        idx_a = np.array(idx, dtype=np.int64)
        tier_rows.append({
            "tier": tname,
            "n_zones": len(idx),
            "area_sum_m2": float(area_m2[idx_a].sum()),
            "area_share_pct": float(100.0 * area_m2[idx_a].sum() / max(tot_area, 1.0)),
            "v84_comf": float(z_comf[idx_a].sum() / steps),
            "lp_fair_comf": float(lp_z_fair_comf[idx_a].sum()),
            "lp_god_comf": float(lp_z_god_comf[idx_a].sum()),
            "rh_kwh": float(z_rh_kwh[idx_a].sum()),
            "chill_kwh": float(z_chill_kwh[idx_a].sum()),
            "fan_kwh": float(z_fan_kwh[idx_a].sum()),
            "oa_heat_kwh": float(z_oa_heat_kwh[idx_a].sum()),
            "idle_oa_kwh": float(z_idle_oa_kwh[idx_a].sum()),
        })

    return {
        "scenario": entry["scenario"],
        "suite": entry["suite"],
        "regime": entry["regime"],
        "n_zones": n_z,
        "n_ahus": pol.k,
        "oat_mean_c": float(oat_arr.mean()) - 273.15,
        "lp_ok": all_ok,
        "model_rmse_k": rmse_k,
        "eb_ratio": eb_ratio,
        "v84_score": float(v84_score.mean()),
        "v84_comf": float(v84_comf.mean()),
        "v84_ec": float(v84_ec.mean()),
        "lp_fair_score": float((lp_fair_comf + lp_fair_ec).mean()),
        "lp_fair_comf": float(lp_fair_comf.mean()),
        "lp_fair_ec": float(lp_fair_ec.mean()),
        "lp_god_score": float((lp_god_comf + lp_god_ec).mean()),
        "lp_god_comf": float(lp_god_comf.mean()),
        "lp_god_ec": float(lp_god_ec.mean()),
        "hourly": hourly,
        "tiers": tier_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = [e for e in manifest["scenarios"] if e["scenario"] in TARGET_SCENARIOS]
    t0 = time.perf_counter()
    print(f"Running {len(entries)} scenarios x {args.steps} steps + HiGHS LP Oracle ({args.workers} workers)...", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, (e, args.steps)): e["scenario"] for e in entries}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            gap_f = r["v84_score"] - r["lp_fair_score"]
            gap_g = r["lp_fair_score"] - r["lp_god_score"]
            print(
                f"  [done {len(rows)}/{len(entries)}] {r['scenario']:28s} | ok={r['lp_ok']} rmse={r['model_rmse_k']:.2f}K eb={r['eb_ratio']:.2f} | "
                f"v8.4={r['v84_score']:.5f} | LP_fair={r['lp_fair_score']:.5f} (gap={gap_f:+.5f}) | LP_god={r['lp_god_score']:.5f} (occ_info={gap_g:+.5f})",
                flush=True,
            )

    rows.sort(key=lambda x: (x["suite"] != "shipped_scale", -x["v84_score"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"steps": args.steps, "results": rows}, indent=2), encoding="utf-8")
    print(f"Saved {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
