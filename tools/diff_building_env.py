"""Batched GPU/CPU Differentiable 3-Node Schur-Complement Building Environment for SHAC.

Strictly trains on training buildings (building_train_{1,2,4,5,7} + hl_train_proc)
and NEVER touches hold-out scenarios (building_train_8 or eval_kaggle_aligned/*).

GPU / Dual-T4 Optimizations:
- Static shape padding (fixed_nz_max=96, fixed_na_max=10) for CUDA Graphs.
- Zero per-step CPU-GPU syncs (all clock/tariff/comfort trajectories precomputed on device).
- Strict FP32 physics lock (torch.amp.autocast("cuda", enabled=False)) inside _physics_step_kernel.
- Optional @torch.compile(mode="reduce-overhead") kernel fusion on CUDA.
"""
from __future__ import annotations

import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit"
DEFAULT_LIB_PATH = ROOT / "train_data" / "diff_physics_lib.pt"

try:
    from tools.smart_mpc import (
        AIR_RHO_CP,
        CHILLER_COP,
        FAN_EFF,
        MAX_DISCHARGE_T,
        MAX_RECIRC,
        MIN_DAMPER,
        P_DESIGN,
        TWO_PI,
        VAV_KV,
        WATER_RHO_CP,
        _ELEC_CARBON_KG_MWH,
        _GAS_CARBON_KG_PER_KWH,
        _GAS_USD_PER_KWH,
        _WEEKDAY_ELEC_CENTS,
        _extract_zone_area_ext,
    )
except ImportError:
    from smart_mpc import (
        AIR_RHO_CP,
        CHILLER_COP,
        FAN_EFF,
        MAX_DISCHARGE_T,
        MAX_RECIRC,
        MIN_DAMPER,
        P_DESIGN,
        TWO_PI,
        VAV_KV,
        WATER_RHO_CP,
        _ELEC_CARBON_KG_MWH,
        _GAS_CARBON_KG_PER_KWH,
        _GAS_USD_PER_KWH,
        _WEEKDAY_ELEC_CENTS,
        _extract_zone_area_ext,
    )


EMA_6H_ALPHA = 1.0 / 72.0


def _extract_one_scenario(gin_str: str, use_ashp: bool = False) -> dict[str, Any]:
    """Worker to extract exact 3-node Schur physics + weather + occupancy + tariffs from a config.gin."""
    kit_p = KIT
    if not (kit_p / "smart_buildings").is_dir():
        for par in Path(gin_str).resolve().parents:
            if (par / "smart_buildings").is_dir():
                kit_p = par
                break
        else:
            env_kit = os.environ.get("SMARTB_KIT")
            if env_kit and (Path(env_kit) / "smart_buildings").is_dir():
                kit_p = Path(env_kit)
            else:
                import glob
                for pat in ("/kaggle/input/*/smart_buildings", "/kaggle/input/*/*/smart_buildings", "/kaggle/input/*/*/*/smart_buildings"):
                    hits = sorted(glob.glob(pat))
                    if hits:
                        kit_p = Path(hits[0]).parent
                        break
    os.chdir(kit_p)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(kit_p) not in sys.path:
        sys.path.insert(0, str(kit_p))

    import re
    import gin
    import pandas as pd
    from smart_buildings.evaluate import create_building_meta_data
    from smart_buildings.smart_control.environment import hybrid_action_environment
    from smart_buildings.smart_control.proto import smart_control_building_pb2
    from smart_buildings.smart_control.simulator import air_source_heat_pump  # noqa: F401
    from tools.physics_oracle_solver import extract_exact_3node_physics
    from tools.smart_mpc import FeatureSpec

    gp = Path(gin_str)
    txt = gp.read_text(encoding="utf-8")
    if use_ashp:
        txt = re.sub(
            r"hvac/Boiler:[\s\S]*?hvac/HotWaterSystem:\s*pump = @hvac/WaterPump\(\)\s*heat_source = @hvac/Boiler\(\)",
            "hvac/AirSourceHeatPump:\n  supply_water_temperature_setpoint = %supply_water_temperature_setpoint\n  max_heating_capacity_w = 180000.0\n  nominal_cop = 3.2\n\nhvac/HotWaterSystem:\n  pump = @hvac/WaterPump()\n  heat_source = @hvac/AirSourceHeatPump()",
            txt,
        )
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config(txt)
    env = hybrid_action_environment.HybridActionEnvironment()
    env.metrics_path = None
    meta = create_building_meta_data(env, gp.parent)
    fs = FeatureSpec(meta)
    sim = env.building.simulator
    hvac = sim._hvac
    hws = hvac.hot_water_system
    vids = list(fs.zone_ids)

    phys = extract_exact_3node_physics(sim, vids)
    area_m2, ext_perim_m = _extract_zone_area_ext(meta, vids)

    n_z = len(vids)
    n_a = max(fs.n_ahus, 1)
    flow_max = np.array([max(float(hvac.vavs[v].max_air_flow_rate), 0.05) for v in vids], dtype=np.float32)
    M = np.zeros((n_a, n_z), dtype=np.float32)
    for zi, ai in enumerate(fs.zone_ahu):
        if 0 <= ai < n_a:
            M[ai, zi] = 1.0

    raw_ah = getattr(hvac.air_handler, "_ahus", getattr(hvac.air_handler, "ahus", [hvac.air_handler]))
    ahus = list(raw_ah.values()) if isinstance(raw_ah, dict) else list(raw_ah)
    ahu_max_flow = np.array([float(ahus[i].max_air_flow_rate) if i < len(ahus) else 20.0 for i in range(n_a)], dtype=np.float32)
    fan_eff = float(ahus[0].fan_efficiency) if ahus else 0.9
    chiller_cop = float(getattr(ahus[0], "_cooling_cop", 3.5)) if ahus else 3.5
    vav0 = hvac.vavs[vids[0]]
    vav_kv = float(getattr(vav0, "_reheat_max_water_flow_factor", 0.108))
    pump_eff = float(getattr(hws._pump, "_water_pump_efficiency", 0.98))
    header_res = float(getattr(hws, "_header_resistance", 0.0))
    occ_sensible_w = float(getattr(sim, "_occupant_sensible_heat_w", 70.0))
    is_ashp_native = 1.0 if (use_ashp or hws.heat_source_device_type == smart_control_building_pb2.DeviceInfo.DeviceType.ASHP) else 0.0
    ashp_cap_w = float(getattr(hws._heat_source, "_max_capacity_w", 180_000.0 * n_a)) if is_ashp_native > 0.5 else float(180_000.0 * n_a)

    avg_temps = sim.building.get_zone_average_temps()
    init_zone_temp = float(np.mean(list(avg_temps.values()))) if avg_temps else 293.0
    init_water_temp = float(getattr(hws._heat_source, "_current_temperature", hws.supply_water_temperature_sensor))

    t0 = sim._start_timestamp
    wc = sim._weather_controller
    rf = env.reward_function
    elec_cost_fn = rf._electricity_energy_cost
    gas_cost_fn = rf._natural_gas_energy_cost
    occ_fn = getattr(sim, "_occupancy", None)

    vav_rooms: list[list[str]] = []
    if hasattr(hvac, "get_zones_for_vav"):
        for vid in vids:
            zs = [z for z in hvac.get_zones_for_vav(vid) if z in avg_temps]
            vav_rooms.append(zs if zs else ([vid] if vid in avg_temps else []))
    else:
        vav_rooms = [[vid] if vid in avg_temps else [] for vid in vids]

    oat_arr = np.empty(8640, dtype=np.float32)
    comfort_arr = np.empty(8640, dtype=np.bool_)
    occ_arr = np.zeros((8640, n_z), dtype=np.float16)
    e_price_arr = np.empty(8640, dtype=np.float32)
    e_carb_arr = np.empty(8640, dtype=np.float32)
    g_price_arr = np.empty(8640, dtype=np.float32)
    g_carb_arr = np.empty(8640, dtype=np.float32)

    dt_300 = pd.Timedelta(seconds=300)
    kwh_per_step = 300.0 / 3600.0  # 1000 W * 300 s = 1/12 kWh
    for k in range(8640):
        ts_k = t0 + pd.Timedelta(seconds=300 * k)
        ts_k1 = ts_k + dt_300
        oat_arr[k] = float(wc.get_current_temp(ts_k))
        comfort_arr[k] = bool(hvac.is_comfort_mode(ts_k))
        e_price_arr[k] = float(elec_cost_fn.cost(ts_k, ts_k1, 1000.0)) / kwh_per_step
        e_carb_arr[k] = float(elec_cost_fn.carbon(ts_k, ts_k1, 1000.0)) / kwh_per_step
        g_price_arr[k] = float(gas_cost_fn.cost(ts_k, ts_k1, 1000.0)) / kwh_per_step
        g_carb_arr[k] = float(gas_cost_fn.carbon(ts_k, ts_k1, 1000.0)) / kwh_per_step
        if occ_fn is not None:
            for zi, r_list in enumerate(vav_rooms):
                occ_arr[k, zi] = sum(float(occ_fn.average_zone_occupancy(rz, ts_k, ts_k1)) for rz in r_list)

    local_t0 = (
        t0.tz_localize(meta["time_zone"], nonexistent="shift_forward", ambiguous=True)
        if t0.tz is None
        else t0.tz_convert(meta["time_zone"])
    )

    return {
        "name": f"{gp.parent.parent.name}/{gp.parent.name}" + ("_ASHP" if use_ashp else ""),
        "n_z": n_z,
        "n_a": n_a,
        "ca_z": phys["ca_z"].astype(np.float32),
        "cs_z": phys["cs_z"].astype(np.float32),
        "gs_z": phys["gs_z"].astype(np.float32),
        "c_ew_z": phys["c_ew_z"].astype(np.float32),
        "u_ext": phys["u_ext"].astype(np.float32),
        "U_lap": phys["U_lap"].astype(np.float32),
        "flow_max": flow_max,
        "ahu_max_flow": ahu_max_flow,
        "area_m2": area_m2.astype(np.float32),
        "ext_perim_m": ext_perim_m.astype(np.float32),
        "M": M,
        "oat_series": oat_arr,
        "comfort_series": comfort_arr,
        "occ_series": occ_arr,
        "elec_price_series": e_price_arr,
        "elec_carb_series": e_carb_arr,
        "gas_price_series": g_price_arr,
        "gas_carb_series": g_carb_arr,
        "start_dow": int(local_t0.dayofweek),
        "start_hour": float(local_t0.hour + local_t0.minute / 60.0),
        "morning": float(meta.get("morning_start_hour", 6)),
        "evening": float(meta.get("evening_start_hour", 19)),
        "lo": float(meta.get("comfort_temp_window", (294.0, 297.0))[0]),
        "hi": float(meta.get("comfort_temp_window", (294.0, 297.0))[1]),
        "max_elec_w": float(getattr(rf, "_max_electricity_rate", 80_000.0 * n_a)),
        "max_gas_w": float(getattr(rf, "_max_natural_gas_rate", 205_000.0 * n_a)),
        "internal_gain_w_per_m2": float(getattr(sim, "_internal_gain_w_per_m2", 10.0)),
        "standby_frac": float(getattr(sim, "_internal_gain_standby_fraction", 0.2)),
        "occ_sensible_w": occ_sensible_w,
        "fan_eff": fan_eff,
        "chiller_cop": chiller_cop,
        "vav_kv": vav_kv,
        "pump_eff": pump_eff,
        "header_res": header_res,
        "init_zone_temp": init_zone_temp,
        "init_water_temp": init_water_temp,
        "is_ashp_native": is_ashp_native,
        "ashp_cap_w": ashp_cap_w,
    }


def discover_training_gins() -> list[Path]:
    """Strictly discover training scenarios, NEVER hold-out sets."""
    gins: list[Path] = []
    ts_root = KIT / "smart_buildings" / "training_scenarios"
    for b_name in ("building_train_1", "building_train_2", "building_train_4", "building_train_5", "building_train_7"):
        b_dir = ts_root / b_name
        if b_dir.is_dir():
            gins.extend(sorted(b_dir.glob("*/config.gin")))
    hl_proc = ROOT / "train_data" / "hl_train_proc"
    if hl_proc.is_dir():
        gins.extend(sorted(hl_proc.rglob("config.gin")))
    return gins


def build_physics_library(out_path: Path = DEFAULT_LIB_PATH, workers: int = 8) -> list[dict[str, Any]]:
    gins = discover_training_gins()
    if not gins:
        raise FileNotFoundError("No training config.gin files found.")
    lib: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for item in ex.map(_extract_one_scenario, [str(g) for g in gins]):
            lib.append(item)
            print(f"  [lib] {item['name']:36s} N_z={item['n_z']:2d} N_a={item['n_a']:2d}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(lib, out_path)
    print(f"Saved {len(lib)} training scenarios to {out_path}")
    return lib


def _climate_of_item(item: dict[str, Any]) -> str:
    cg = item.get("climate_group")
    if cg in ("cold", "hot", "mild"):
        return cg
    oat_c = float(item["oat_series"].mean()) - 273.15
    if oat_c < 8.0:
        return "cold"
    if oat_c > 24.0:
        return "hot"
    return "mild"


def _eval_mpc_baseline_one(job: tuple[str, int]) -> tuple[str, float]:
    gin_str, steps = job
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    import gin
    from smart_buildings.evaluate import create_building_meta_data, validate_action
    from smart_buildings.smart_control.environment import hybrid_action_environment
    from tools.smart_mpc import SmartMPCPolicy

    gp = Path(gin_str)
    name = f"{gp.parent.parent.name}/{gp.parent.name}"
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(str(gp))
    env = hybrid_action_environment.HybridActionEnvironment()
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, gp.parent)
    spec = env.action_spec()
    pol = SmartMPCPolicy(meta, None)
    ts = env.reset()
    obs = ts.observation if hasattr(ts, "observation") else ts[0]
    r_sum = 0.0
    for _ in range(steps):
        act = validate_action(pol.get_action(obs), spec)
        res = env.step(act)
        obs, r = (res.observation, float(res.reward)) if hasattr(res, "observation") else (res[0], float(res[1]))
        r_sum += r
    return name, abs(r_sum) / steps


def populate_mpc_baselines(
    lib_path: Path = DEFAULT_LIB_PATH, days: int = 3, workers: int = 8
) -> list[dict[str, Any]]:
    """Populate climate_group and SmartMPC v10.1 baseline cost into diff_physics_lib.pt."""
    lib = torch.load(lib_path, map_location="cpu", weights_only=False)
    gins = discover_training_gins()
    gin_by_name = {f"{g.parent.parent.name}/{g.parent.name}": str(g) for g in gins}
    jobs = [(gin_by_name[item["name"]], days * 288) for item in lib if item["name"] in gin_by_name]

    scores: dict[str, float] = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for name, sc in ex.map(_eval_mpc_baseline_one, jobs):
            scores[name] = sc
            print(f"  [mpc_base] {name:38s} base_cost={sc:.5f}", flush=True)

    for item in lib:
        item["climate_group"] = _climate_of_item(item)
        if item["name"] in scores:
            item["mpc_base_cost"] = float(scores[item["name"]])
        elif "mpc_base_cost" not in item:
            item["mpc_base_cost"] = 0.01
    torch.save(lib, lib_path)
    print(f"Updated {len(lib)} scenarios with climate_group & mpc_base_cost in {lib_path}", flush=True)
    return lib


def _physics_step_kernel(
    u_a: torch.Tensor,
    p_pa: torch.Tensor,
    rec: torch.Tensor,
    t_sp: torch.Tensor,
    damper: torch.Tensor,
    reheat: torch.Tensor,
    w_sp: torch.Tensor,
    dp_cmd: torch.Tensor,
    ta: torch.Tensor,
    ts: torch.Tensor,
    te: torch.Tensor,
    t_water: torch.Tensor,
    oat_now: torch.Tensor,
    comfort_now: torch.Tensor,
    occ_z: torch.Tensor,
    e_price: torch.Tensor,
    e_carb: torch.Tensor,
    g_price: torch.Tensor,
    g_carb: torch.Tensor,
    noise_q: torch.Tensor,
    M: torch.Tensor,
    zone_mask: torch.Tensor,
    ahu_mask: torch.Tensor,
    ca: torch.Tensor,
    mc: torch.Tensor,
    me: torch.Tensor,
    ret_s: torch.Tensor,
    gain_s: torch.Tensor,
    g_in: torch.Tensor,
    g_out: torch.Tensor,
    cew: torch.Tensor,
    inv_e: torch.Tensor,
    U_lap: torch.Tensor,
    flow_max: torch.Tensor,
    ahu_max_flow: torch.Tensor,
    area_m2: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    max_elec_w: torch.Tensor,
    max_gas_w: torch.Tensor,
    int_gain_wm2: torch.Tensor,
    standby_frac: torch.Tensor,
    occ_sensible_w: torch.Tensor,
    pump_eff: torch.Tensor,
    header_res: torch.Tensor,
    is_ashp: torch.Tensor,
    ashp_cap_w: torch.Tensor,
    q_bias_z: torch.Tensor,
    oa_eff_scale: torch.Tensor,
    coil_eff_scale: torch.Tensor,
    comf_margin_k: float = 0.0,
    comf_weight_scale: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    """Pure-tensor FP32 differentiable physics step with hard physical constraints."""
    with torch.amp.autocast("cuda", enabled=False):
        u_a = u_a.float()
        u_a = torch.where((u_a < 0.0) | (u_a > 1.0), u_a.clamp(0.0, 1.0), u_a)
        p_pa_on = p_pa.float().clamp(min=200.0, max=2000.0) * ahu_mask
        rec = rec.float().clamp(min=0.0, max=0.7)
        t_sp = t_sp.float().clamp(min=280.0, max=315.0)
        damper = damper.float().clamp(min=0.1, max=1.0)
        reheat = reheat.float().clamp(min=0.0, max=1.0)
        w_sp = w_sp.float().clamp(min=305.0, max=360.0)
        dp_cmd = dp_cmd.float().clamp(min=0.0, max=20.0)

        m_t = M.transpose(1, 2)
        u_z = torch.bmm(m_t, u_a.unsqueeze(-1)).squeeze(-1) * zone_mask
        p_z_on = torch.bmm(m_t, p_pa_on.unsqueeze(-1)).squeeze(-1)
        rec_z = torch.bmm(m_t, rec.unsqueeze(-1)).squeeze(-1)
        tsp_z = torch.bmm(m_t, t_sp.unsqueeze(-1)).squeeze(-1)

        raw_flow_on = damper * flow_max * torch.sqrt((p_z_on / P_DESIGN).clamp(min=1e-12)) * zone_mask
        ahu_flow_on = torch.bmm(M, raw_flow_on.unsqueeze(-1)).squeeze(-1)
        flow_ratio_a_on = torch.clamp(ahu_max_flow / ahu_flow_on.clamp(min=1e-6), max=1.0)
        flow_ratio_z_on = torch.bmm(m_t, flow_ratio_a_on.unsqueeze(-1)).squeeze(-1)
        flow_on = raw_flow_on * flow_ratio_z_on

        ahu_flow_z_on = torch.bmm(m_t, ahu_flow_on.unsqueeze(-1)).squeeze(-1)
        ret_w_on = (flow_on / ahu_flow_z_on.clamp(min=1e-6)).detach()
        ret_a_on = torch.bmm(M, (ret_w_on * ta).unsqueeze(-1)).squeeze(-1)
        ret_z_on = torch.bmm(m_t, ret_a_on.unsqueeze(-1)).squeeze(-1)

        oat_b = oat_now.unsqueeze(1)
        oa_frac_a = ((1.0 - rec) * oa_eff_scale).clamp(0.05, 1.0)
        oa_frac_z = ((1.0 - rec_z) * oa_eff_scale).clamp(0.05, 1.0)
        t_mix_a_on = (1.0 - oa_frac_a) * ret_a_on + oa_frac_a * oat_b
        t_mix_z_on = (1.0 - oa_frac_z) * ret_z_on + oa_frac_z * oat_b

        t_sup_a_on = torch.minimum(t_mix_a_on, t_sp)
        t_sup_z_on = torch.minimum(t_mix_z_on, tsp_z)

        tw_eff = torch.where(is_ashp > 0.5, w_sp, t_water).unsqueeze(1)
        c_air_on = AIR_RHO_CP * flow_on
        c_air = u_z * c_air_on
        flow_factor_sum = (reheat * VAV_KV * zone_mask).sum(dim=1)
        sqrt_dp = torch.where(
            dp_cmd > 0.0,
            torch.sqrt(dp_cmd.clamp(min=1e-12) / (1.0 + (flow_factor_sum ** 2) * header_res)),
            torch.zeros_like(dp_cmd),
        )
        water_flow_m3s = flow_factor_sum * sqrt_dp / 3600.0
        w_share = (reheat * VAV_KV * zone_mask) / flow_factor_sum.unsqueeze(1).clamp(min=1e-9)
        c_water = (WATER_RHO_CP * water_flow_m3s.unsqueeze(1) * w_share) * coil_eff_scale
        gap_w = F.relu(tw_eff - t_sup_z_on)
        eff_ratio = c_water / c_air_on.clamp(min=1.0)
        eff_cap = F.relu(MAX_DISCHARGE_T - t_sup_z_on) / gap_w.clamp(min=1e-4)
        eff = torch.minimum(torch.minimum(eff_ratio, torch.ones_like(eff_ratio)), eff_cap).clamp(0.0, 1.0)
        q_rh_on = eff * c_air_on * gap_w
        q_rh_raw = u_z * q_rh_on
        q_rh_sum = q_rh_raw.sum(dim=1)
        cap_scale = torch.where(
            is_ashp > 0.5,
            (ashp_cap_w / (q_rh_sum + 1e-6)).clamp(max=1.0),
            torch.ones_like(q_rh_sum),
        )
        q_rh = q_rh_raw * cap_scale.unsqueeze(1)
        q_rh_tot = q_rh.sum(dim=1)

        frac_int = torch.where(comfort_now > 0.5, torch.ones_like(comfort_now), standby_frac)
        q_int = (int_gain_wm2.unsqueeze(1) * area_m2 * frac_int.unsqueeze(1) + occ_sensible_w.unsqueeze(1) * occ_z + q_bias_z + noise_q) * zone_mask

        diag_u = torch.diagonal(U_lap, dim1=-2, dim2=-1)
        off_u = U_lap - torch.diag_embed(diag_u)
        inv_d = 1.0 / (ca + mc + me + c_air + diag_u + (1.0 - zone_mask))
        rhs = (
            ca * ta
            + mc * ts
            + g_in * inv_e * (cew * te + g_out * oat_b)
            + q_int
            + c_air * t_sup_z_on
            + q_rh
        ) * zone_mask

        ta_next = ta * zone_mask
        for _ in range(5):
            ax_off = torch.bmm(off_u, ta_next.unsqueeze(-1)).squeeze(-1)
            ta_next = (rhs - ax_off) * inv_d * zone_mask
        ts_next = (ret_s * ts + gain_s * ta_next) * zone_mask
        te_next = (inv_e * (cew * te + g_out * oat_b + g_in * ta_next)) * zone_mask

        fan_w_on_a = torch.clamp(ahu_flow_on * flow_ratio_a_on * p_pa_on / FAN_EFF * (2.0 - rec), min=0.0)
        fan_w = (u_a * fan_w_on_a * ahu_mask).sum(dim=1)
        chill_w_on_a = torch.clamp(ahu_flow_on * flow_ratio_a_on * AIR_RHO_CP * F.relu(t_mix_a_on - t_sup_a_on) / CHILLER_COP, min=0.0)
        chill_w = (u_a * chill_w_on_a * ahu_mask).sum(dim=1)
        t_sup_a = t_sup_a_on
        pump_w = torch.clamp(water_flow_m3s * dp_cmd * 100_000.0 / pump_eff.clamp(min=0.1), min=0.0)

        cap_tank = 6.28e6
        q_loss_tank = 6.25 * F.relu(t_water - oat_now)
        needed_burner = cap_tank * (w_sp - t_water) / 300.0 + q_rh_tot + q_loss_tank
        max_burner = q_rh_tot + q_loss_tank + cap_tank * (0.5 / 60.0)
        burner_w = torch.minimum(torch.clamp(needed_burner, min=0.0), max_burner)
        t_water_boiler_next = t_water + (burner_w - q_rh_tot - q_loss_tank) * 300.0 / cap_tank

        cop_ashp = torch.clamp(3.2 + (oat_now - 280.15) * 0.05, 1.0, 5.0)
        ashp_elec_w = q_rh_tot / cop_ashp

        elec_w = fan_w + chill_w + pump_w + torch.where(is_ashp > 0.5, ashp_elec_w, torch.zeros_like(ashp_elec_w))
        gas_w = torch.where(is_ashp > 0.5, torch.zeros_like(burner_w), burner_w)
        t_water_next = torch.where(is_ashp > 0.5, w_sp, t_water_boiler_next)

        half_span = torch.clamp(0.5 * (hi - lo) - 0.1, min=0.0)
        m_eff = torch.clamp(torch.full_like(lo, float(comf_margin_k)), min=0.0).minimum(half_span)
        lo_b = (lo + m_eff).unsqueeze(1)
        hi_b = (hi - m_eff).unsqueeze(1)
        dev = F.relu(lo_b - ta_next) + F.relu(ta_next - hi_b)
        over5 = F.relu(dev - 5.0)
        dev_in = dev - over5
        sf = (dev_in * 0.2 + (over5 * 0.2) ** 2) * zone_mask
        occ_tot = (occ_z * zone_mask).sum(dim=1)
        has_occ = (occ_tot > 0.0).float()
        comf_cost = (0.6 * float(comf_weight_scale)) * has_occ * ((sf * occ_z).sum(dim=1) / occ_tot.clamp(min=1e-6))

        ne = (elec_w * e_price + gas_w * g_price) / (max_elec_w * e_price + max_gas_w * g_price).clamp(min=1e-6)
        nc = (elec_w * e_carb + gas_w * g_carb) / (max_elec_w * e_carb + max_gas_w * g_carb).clamp(min=1e-6)
        total_cost = comf_cost + 0.2 * ne + 0.2 * nc

        return ta_next, ts_next, te_next, t_water_next, t_sup_a, total_cost, comf_cost, elec_w, gas_w, pump_w, fan_w, chill_w, q_rh_tot


class BatchedDiffBuildingEnv:
    """Batched GPU/CPU differentiable 3-node Schur-complement physics simulator."""

    def __init__(
        self,
        lib: list[dict[str, Any]],
        batch_size: int = 32,
        device: str | torch.device = "cpu",
        ashp_prob: float = 0.20,
        param_jitter: float = 0.12,
        bias_k_std: float = 0.75,
        step_noise_k: float = 0.05,
        obs_temp_noise_k: float = 0.10,
        seed: int = 42,
        compile_step: bool = False,
        fixed_nz_max: int | None = None,
        fixed_na_max: int | None = None,
        balanced_climates: bool = True,
        comf_margin_k: float = 0.0,
        comf_weight_scale: float = 1.0,
        asym_dr_lo: float | None = None,
        asym_dr_hi: float | None = None,
    ) -> None:
        self.lib = lib
        self.B = batch_size
        self.device = torch.device(device)
        self.ashp_prob = ashp_prob
        self.param_jitter = param_jitter
        self.bias_k_std = bias_k_std
        self.step_noise_k = step_noise_k
        self.obs_temp_noise_k = obs_temp_noise_k
        self.rng = np.random.default_rng(seed)
        self.fixed_nz_max = fixed_nz_max
        self.fixed_na_max = fixed_na_max
        self.balanced_climates = balanced_climates
        self.comf_margin_k = float(comf_margin_k)
        self.comf_weight_scale = float(comf_weight_scale)
        self.asym_dr_lo = asym_dr_lo
        self.asym_dr_hi = asym_dr_hi

        self._cold_idx = [i for i, it in enumerate(lib) if _climate_of_item(it) == "cold"]
        self._hot_idx = [i for i, it in enumerate(lib) if _climate_of_item(it) == "hot"]
        self._mild_idx = [i for i, it in enumerate(lib) if _climate_of_item(it) == "mild"]
        if not (self._cold_idx and self._hot_idx and self._mild_idx):
            self.balanced_climates = False

        self._step_fn = _physics_step_kernel
        if compile_step and self.device.type == "cuda":
            try:
                self._step_fn = torch.compile(_physics_step_kernel, mode="default")
            except Exception as e:
                print(f"[warn] torch.compile disabled (fallback to eager): {e}", flush=True)

    def _init_from_picks(
        self,
        picks: list[dict[str, Any]],
        ep_len: int,
        deterministic: bool = False,
        start_on_monday: bool = False,
    ) -> dict[str, torch.Tensor]:
        B = len(picks)
        self.B = B
        N_z = self.fixed_nz_max if self.fixed_nz_max is not None else max(p["n_z"] for p in picks)
        N_a = self.fixed_na_max if self.fixed_na_max is not None else max(p["n_a"] for p in picks)
        assert max(p["n_z"] for p in picks) <= N_z, f"Scenario n_z exceeds fixed_nz_max={N_z}"
        assert max(p["n_a"] for p in picks) <= N_a, f"Scenario n_a exceeds fixed_na_max={N_a}"
        self.N_z = N_z
        self.N_a = N_a

        def _z(dtype=torch.float32):
            return torch.zeros(B, N_z, device=self.device, dtype=dtype)

        self.zone_mask = _z()
        self.ahu_mask = torch.zeros(B, N_a, device=self.device, dtype=torch.float32)
        self.M = torch.zeros(B, N_a, N_z, device=self.device, dtype=torch.float32)

        self.ca = _z()
        self.cs = _z()
        self.gs = _z()
        self.cew = _z()
        self.u_ext = _z()
        self.U_lap = torch.zeros(B, N_z, N_z, device=self.device, dtype=torch.float32)
        self.flow_max = torch.ones(B, N_z, device=self.device, dtype=torch.float32)
        self.ahu_max_flow = torch.full((B, N_a), 20.0, device=self.device, dtype=torch.float32)
        self.area_m2 = torch.full((B, N_z), 60.0, device=self.device, dtype=torch.float32)
        self.ext_perim_m = torch.full((B, N_z), 8.0, device=self.device, dtype=torch.float32)

        self.morning = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.evening = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.lo = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.hi = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.max_elec_w = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.max_gas_w = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.int_gain_wm2 = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.standby_frac = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.occ_sensible_w = torch.full((B,), 70.0, device=self.device, dtype=torch.float32)
        self.pump_eff = torch.full((B,), 0.98, device=self.device, dtype=torch.float32)
        self.header_res = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.is_ashp = torch.zeros(B, device=self.device, dtype=torch.float32)
        self.ashp_cap_w = torch.full((B,), 180_000.0, device=self.device, dtype=torch.float32)
        self.mpc_base_cost = torch.full((B,), 0.01, device=self.device, dtype=torch.float32)
        self.climate_id = torch.zeros(B, device=self.device, dtype=torch.long)
        self.oa_eff_scale = torch.ones((B, 1), device=self.device, dtype=torch.float32)
        self.coil_eff_scale = torch.ones((B, 1), device=self.device, dtype=torch.float32)
        self.q_bias_z = _z()

        total_len = ep_len + 292
        self.oat_traj = torch.zeros(B, total_len, device=self.device, dtype=torch.float32)
        self.occ_traj = torch.zeros(B, ep_len + 4, N_z, device=self.device, dtype=torch.float32)

        sin_h_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        cos_h_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        sin_d_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        cos_d_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        cnow_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        csoon_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        ep_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        ec_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        gp_np = np.full((B, ep_len + 4), _GAS_USD_PER_KWH, dtype=np.float32)
        gc_np = np.full((B, ep_len + 4), _GAS_CARBON_KG_PER_KWH, dtype=np.float32)
        tts_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        tte_np = np.zeros((B, ep_len + 4), dtype=np.float32)
        t_init_z_np = np.zeros(B, dtype=np.float32)
        t_init_w_np = np.full(B, 340.0, dtype=np.float32)
        has_init_z_np = np.zeros(B, dtype=np.bool_)

        t_idx = np.arange(ep_len + 4, dtype=np.float64)
        for b, p in enumerate(picks):
            nz, na = p["n_z"], p["n_a"]
            self.zone_mask[b, :nz] = 1.0
            self.ahu_mask[b, :na] = 1.0
            self.M[b, :na, :nz] = torch.from_numpy(p["M"]).to(self.device)

            def _jit(arr):
                if deterministic or self.param_jitter <= 0.0:
                    return torch.from_numpy(arr).to(self.device)
                sc = 1.0 + self.rng.uniform(-self.param_jitter, self.param_jitter, size=arr.shape).astype(np.float32)
                return torch.from_numpy(arr * sc).to(self.device)

            self.ca[b, :nz] = _jit(p["ca_z"])
            self.cs[b, :nz] = _jit(p["cs_z"])
            self.gs[b, :nz] = _jit(p["gs_z"])
            if not deterministic and self.asym_dr_lo is not None and self.asym_dr_hi is not None:
                cmass_sc = float(self.rng.uniform(self.asym_dr_lo, self.asym_dr_hi))
                ua_sc = float(self.rng.uniform(self.asym_dr_lo, self.asym_dr_hi))
                self.cs[b, :nz] = torch.from_numpy(p["cs_z"] * cmass_sc).to(self.device)
                self.cew[b, :nz] = torch.from_numpy(p["c_ew_z"] * cmass_sc).to(self.device)
                self.u_ext[b, :nz] = torch.from_numpy(p["u_ext"] * ua_sc).to(self.device)
            else:
                self.cew[b, :nz] = _jit(p["c_ew_z"])
                self.u_ext[b, :nz] = _jit(p["u_ext"])
            u_lap = torch.from_numpy(p["U_lap"]).to(self.device)
            lap_sc = 1.0 if (deterministic or self.param_jitter <= 0.0) else float(1.0 + self.rng.uniform(-self.param_jitter, self.param_jitter))
            self.U_lap[b, :nz, :nz] = u_lap * lap_sc
            self.flow_max[b, :nz] = torch.from_numpy(p["flow_max"]).to(self.device)
            if "ahu_max_flow" in p:
                self.ahu_max_flow[b, :na] = torch.from_numpy(p["ahu_max_flow"]).to(self.device)
            self.area_m2[b, :nz] = torch.from_numpy(p["area_m2"]).to(self.device)
            self.ext_perim_m[b, :nz] = torch.from_numpy(p["ext_perim_m"]).to(self.device)

            self.morning[b] = p["morning"]
            self.evening[b] = p["evening"]
            self.lo[b] = p["lo"]
            self.hi[b] = p["hi"]
            self.max_elec_w[b] = p["max_elec_w"]
            self.max_gas_w[b] = p["max_gas_w"]
            self.int_gain_wm2[b] = p["internal_gain_w_per_m2"]
            self.standby_frac[b] = p["standby_frac"]
            self.occ_sensible_w[b] = float(p.get("occ_sensible_w", 70.0))
            self.pump_eff[b] = float(p.get("pump_eff", 0.98))
            self.header_res[b] = float(p.get("header_res", 0.0))
            self.ashp_cap_w[b] = float(p.get("ashp_cap_w", 180_000.0 * na))
            self.mpc_base_cost[b] = float(p.get("mpc_base_cost", 0.01))
            cg = _climate_of_item(p)
            self.climate_id[b] = 0 if cg == "cold" else (1 if cg == "hot" else 2)
            if deterministic:
                if p.get("force_native_ashp", False):
                    self.is_ashp[b] = float(p.get("is_ashp_native", 0.0))
                else:
                    self.is_ashp[b] = 1.0 if (b % 5 == 0) else 0.0
                if "init_zone_temp" in p:
                    t_init_z_np[b] = float(p["init_zone_temp"])
                    has_init_z_np[b] = True
                if "init_water_temp" in p:
                    t_init_w_np[b] = float(p["init_water_temp"])
            else:
                self.is_ashp[b] = 1.0 if self.rng.random() < self.ashp_prob else 0.0
                self.oa_eff_scale[b, 0] = float(self.rng.uniform(1.0 - self.param_jitter, 1.0 + self.param_jitter))
                self.coil_eff_scale[b, 0] = float(self.rng.uniform(1.0 - self.param_jitter, 1.0 + self.param_jitter))

            if not deterministic and self.bias_k_std > 0.0:
                bias_k = np.clip(self.rng.normal(0.0, self.bias_k_std, size=nz), -1.5, 1.5).astype(np.float32)
                self.q_bias_z[b, :nz] = torch.from_numpy(bias_k).to(self.device) * (self.u_ext[b, :nz] + 0.1 * self.gs[b, :nz])

            oat_src = p["oat_series"]
            if deterministic:
                st = ((7 - int(p["start_dow"])) % 7) * 288 if start_on_monday else 0
                if st + ep_len + 4 > len(oat_src):
                    st = 0
            else:
                max_st = max(len(oat_src) - ep_len - 16, 289)
                st = int(self.rng.integers(288, max_st)) if max_st > 288 else 0
            lo_oat = st - 288
            hi_oat = st + ep_len + 4
            if lo_oat < 0:
                pad_n = -lo_oat
                sl = oat_src[0 : min(hi_oat, len(oat_src))]
                oat_vec = np.concatenate([np.full(pad_n, oat_src[0], dtype=np.float32), sl])
            else:
                oat_vec = oat_src[lo_oat : min(hi_oat, len(oat_src))]
            if len(oat_vec) < total_len:
                oat_vec = np.concatenate([oat_vec, np.full(total_len - len(oat_vec), oat_vec[-1], dtype=np.float32)])
            self.oat_traj[b] = torch.from_numpy(oat_vec[:total_len]).to(self.device)
            s_dow = (p["start_dow"] + st // 288) % 7
            s_hr = (p["start_hour"] + (st % 288) / 12.0) % 24.0

            # Vectorized precomputation of clock, tariffs, comfort flags
            tot_h = s_hr + t_idx / 12.0
            hr = tot_h % 24.0
            day = (s_dow + (tot_h // 24.0).astype(np.int64)) % 7
            is_wknd = day >= 5

            tot_h_n = s_hr + (t_idx + 12.0) / 12.0
            hr_n = tot_h_n % 24.0
            day_n = (s_dow + (tot_h_n // 24.0).astype(np.int64)) % 7
            is_wknd_n = day_n >= 5

            sin_h_np[b] = np.sin(TWO_PI * hr / 24.0)
            cos_h_np[b] = np.cos(TWO_PI * hr / 24.0)
            sin_d_np[b] = np.sin(TWO_PI * day / 7.0)
            cos_d_np[b] = np.cos(TWO_PI * day / 7.0)
            if "comfort_series" in p:
                c_sl = p["comfort_series"][st : st + ep_len + 4].astype(np.float32)
                cnow_np[b, :len(c_sl)] = c_sl
                c_sn = p["comfort_series"][min(st + 12, len(p["comfort_series"]) - 1) : min(st + 12 + ep_len + 4, len(p["comfort_series"]))]
                csoon_np[b, :len(c_sn)] = c_sn.astype(np.float32)
            else:
                cnow_np[b] = ((~is_wknd) & (hr >= p["morning"]) & (hr < p["evening"])).astype(np.float32)
                csoon_np[b] = ((~is_wknd_n) & (hr_n >= p["morning"]) & (hr_n < p["evening"])).astype(np.float32)

            h_int = hr.astype(np.int64) % 24
            if "elec_price_series" in p:
                ep_sl = p["elec_price_series"][st : st + ep_len + 4]
                ec_sl = p["elec_carb_series"][st : st + ep_len + 4]
                gp_sl = p["gas_price_series"][st : st + ep_len + 4]
                gc_sl = p["gas_carb_series"][st : st + ep_len + 4]
                ep_np[b, :len(ep_sl)] = ep_sl
                ec_np[b, :len(ec_sl)] = ec_sl
                gp_np[b, :len(gp_sl)] = gp_sl
                gc_np[b, :len(gc_sl)] = gc_sl
            else:
                ep_np[b] = np.where(is_wknd, 0.16, _WEEKDAY_ELEC_CENTS[h_int] * 0.01)
                ec_np[b] = _ELEC_CARBON_KG_MWH[h_int] * 1e-3
            tts_np[b] = np.clip((p["morning"] - hr) / 6.0, -2.0, 2.0)
            tte_np[b] = np.clip((p["evening"] - hr) / 12.0, -1.0, 2.0)

            # Real per-zone occupancy (preferred) or synthetic fallback
            if "occ_series" in p:
                occ_sl = p["occ_series"][st : st + ep_len + 4, :nz].astype(np.float32)
                self.occ_traj[b, :len(occ_sl), :nz] = torch.from_numpy(occ_sl).to(self.device)
            else:
                val_rng = np.random.default_rng(1000 + b) if deterministic else self.rng
                arr_h = val_rng.uniform(p["morning"], min(p["morning"] + 6.0, p["evening"] - 2.0), size=(nz, 2))
                dep_h = val_rng.uniform(max(p["morning"] + 6.0, p["evening"] - 6.0), p["evening"], size=(nz, 2))
                occ_b = ((~is_wknd[:, None]) & (arr_h[None, :, 0] <= hr[:, None]) & (hr[:, None] < dep_h[None, :, 0])).astype(np.float32)
                occ_b += ((~is_wknd[:, None]) & (arr_h[None, :, 1] <= hr[:, None]) & (hr[:, None] < dep_h[None, :, 1])).astype(np.float32)
                self.occ_traj[b, :, :nz] = torch.from_numpy(occ_b).to(self.device)

        self.sin_h_traj = torch.from_numpy(sin_h_np).to(self.device)
        self.cos_h_traj = torch.from_numpy(cos_h_np).to(self.device)
        self.sin_d_traj = torch.from_numpy(sin_d_np).to(self.device)
        self.cos_d_traj = torch.from_numpy(cos_d_np).to(self.device)
        self.cnow_traj = torch.from_numpy(cnow_np).to(self.device)
        self.csoon_traj = torch.from_numpy(csoon_np).to(self.device)
        self.ep_traj = torch.from_numpy(ep_np).to(self.device)
        self.ec_traj = torch.from_numpy(ec_np).to(self.device)
        self.gp_traj = torch.from_numpy(gp_np).to(self.device)
        self.gc_traj = torch.from_numpy(gc_np).to(self.device)
        self.tts_traj = torch.from_numpy(tts_np).to(self.device)
        self.tte_traj = torch.from_numpy(tte_np).to(self.device)

        # Schur constants
        self.mc = self.cs * self.gs / (self.cs + self.gs).clamp(min=1e-9)
        self.ret_s = self.cs / (self.cs + self.gs).clamp(min=1e-9)
        self.gain_s = self.gs / (self.cs + self.gs).clamp(min=1e-9)
        self.g_in = 2.0 * self.u_ext
        self.g_out = 2.0 * self.u_ext
        denom_e = self.cew + self.g_in + self.g_out
        self.inv_e = torch.where(denom_e > 1e-9, 1.0 / denom_e.clamp(min=1e-9), torch.zeros_like(denom_e))
        self.me = self.g_in * (self.cew + self.g_out) * self.inv_e

        self.t_step = 0
        oat_0 = self.oat_traj[:, 288]
        t_init = torch.where(
            oat_0.unsqueeze(1) < self.lo.unsqueeze(1),
            self.lo.unsqueeze(1) - 0.5,
            self.hi.unsqueeze(1) + 0.5,
        ).expand(B, N_z).clone()
        if np.any(has_init_z_np):
            t_z_t = torch.from_numpy(t_init_z_np).to(self.device).unsqueeze(1).expand(B, N_z)
            h_z_m = torch.from_numpy(has_init_z_np).to(self.device).unsqueeze(1).expand(B, N_z)
            t_init = torch.where(h_z_m, t_z_t, t_init)
        self.ta = t_init.clone()
        self.ts = t_init.clone()
        self.te = t_init.clone()
        self.t_water = torch.from_numpy(t_init_w_np).to(self.device)
        if not deterministic:
            b_shift = torch.from_numpy(self.rng.uniform(-4.0, 4.0, size=(B, 1)).astype(np.float32)).to(self.device)
            z_shift = torch.from_numpy(self.rng.uniform(-0.5, 0.5, size=(B, N_z)).astype(np.float32)).to(self.device)
            self.ta = (self.ta + b_shift + z_shift).clamp(280.0, 310.0) * self.zone_mask
            self.ts = (self.ts + b_shift * 0.8 + z_shift * 0.5).clamp(280.0, 310.0) * self.zone_mask
            self.te = (self.te + b_shift * 0.8 + z_shift * 0.5).clamp(280.0, 310.0) * self.zone_mask
            w_shift = torch.from_numpy(self.rng.uniform(-5.0, 5.0, size=(B,)).astype(np.float32)).to(self.device)
            self.t_water = (self.t_water + w_shift).clamp(305.0, 360.0)

        self.prev_ta = self.ta.clone()
        self.prev_ta_sensor = self.ta.clone()
        self.ema_6h = self.ta.clone()
        self.prev_u_a = torch.zeros(B, N_a, device=self.device, dtype=torch.float32)
        self.prev_p_a = torch.zeros(B, N_a, device=self.device, dtype=torch.float32)
        self.prev_tsup_a = self.lo.unsqueeze(1).expand(B, N_a).clone()
        self.last_tsup_a_actual = self.prev_tsup_a.clone()
        self.prev_rec_a = torch.full((B, N_a), MAX_RECIRC, device=self.device, dtype=torch.float32)
        self.prev_damper = torch.full((B, N_z), MIN_DAMPER, device=self.device, dtype=torch.float32)
        self.prev_reheat = torch.zeros(B, N_z, device=self.device, dtype=torch.float32)

        area_mean = (self.area_m2 * self.zone_mask).sum(dim=1, keepdim=True) / self.zone_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        perim_mean = (self.ext_perim_m * self.zone_mask).sum(dim=1, keepdim=True) / self.zone_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        self.area_norm = (self.area_m2 / area_mean.clamp(min=1.0)).clamp(0.0, 5.0)
        self.perim_norm = (self.ext_perim_m / perim_mean.clamp(min=1.0)).clamp(0.0, 5.0)
        self.nz_frac_a = self.M.sum(dim=2) / self.zone_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        c_2node = 12.06 * self.area_m2.clamp(15.0, 2000.0)
        u_2node = 4.5 * self.ext_perim_m.clamp(min=0.0)
        self.log_c_norm = (torch.log(c_2node.clamp(min=1.0)) - 9.0) / 2.0
        self.log_u_norm = (torch.log(u_2node + 1.0) - 4.0) / 2.0

        off_u = -self.U_lap
        diag_idx = torch.arange(N_z, device=self.device)
        off_u[:, diag_idx, diag_idx] = 0.0
        eye_z = torch.eye(N_z, device=self.device, dtype=torch.bool).unsqueeze(0)
        zm_2d = self.zone_mask.unsqueeze(2) * self.zone_mask.unsqueeze(1)
        self.A_adj = ((off_u > 3.0) | eye_z).float() * zm_2d

        return self.get_obs_nodes(add_obs_noise=not deterministic)

    def reset_batch(self, ep_len: int = 288) -> dict[str, torch.Tensor]:
        if self.balanced_climates:
            n_c = self.B // 3
            n_h = self.B // 3
            n_m = self.B - n_c - n_h
            idx_c = [self._cold_idx[int(i)] for i in self.rng.integers(0, len(self._cold_idx), size=n_c)]
            idx_h = [self._hot_idx[int(i)] for i in self.rng.integers(0, len(self._hot_idx), size=n_h)]
            idx_m = [self._mild_idx[int(i)] for i in self.rng.integers(0, len(self._mild_idx), size=n_m)]
            all_idx = idx_c + idx_h + idx_m
            self.rng.shuffle(all_idx)
            picks = [self.lib[i] for i in all_idx]
        else:
            picks = [self.lib[int(self.rng.integers(0, len(self.lib)))] for _ in range(self.B)]
        return self._init_from_picks(picks, ep_len=ep_len, deterministic=False)

    def reset_fixed_val(self, ep_len: int = 288, start_on_monday: bool = False) -> dict[str, torch.Tensor]:
        """Deterministic validation batch covering all scenarios in lib without jitter."""
        return self._init_from_picks(list(self.lib), ep_len=ep_len, deterministic=True, start_on_monday=start_on_monday)

    def get_obs_nodes(self, add_obs_noise: bool = True, obs_noise: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        t = self.t_step
        idx = 288 + t
        oat_now = self.oat_traj[:, idx]
        comfort_now = self.cnow_traj[:, t]
        comfort_soon = self.csoon_traj[:, t]
        occ_z = self.occ_traj[:, t]
        occ_cnt = (occ_z * self.zone_mask).sum(dim=1)
        e_price = self.ep_traj[:, t]
        e_carb = self.ec_traj[:, t]

        lo_b = self.lo.unsqueeze(1)
        hi_b = self.hi.unsqueeze(1)
        oat_b = oat_now.unsqueeze(1)
        if obs_noise is not None:
            ta_obs = self.prev_ta + obs_noise
        elif add_obs_noise and self.obs_temp_noise_k > 0.0:
            ta_obs = self.prev_ta + torch.randn_like(self.prev_ta) * self.obs_temp_noise_k
        else:
            ta_obs = self.prev_ta
        dt_obs = (ta_obs - self.prev_ta_sensor).clamp(-3.0, 3.0)

        x_z = torch.stack(
            [
                (ta_obs - lo_b) / 5.0,
                (hi_b - ta_obs) / 5.0,
                dt_obs,
                (ta_obs - oat_b) / 30.0,
                (self.ema_6h - ta_obs) / 5.0,
                self.log_c_norm,
                self.log_u_norm,
                self.prev_damper,
                self.prev_reheat,
                self.area_norm,
                self.perim_norm,
            ],
            dim=-1,
        ) * self.zone_mask.unsqueeze(-1)

        x_a = torch.stack(
            [
                self.prev_u_a,
                ((self.prev_p_a - 200.0) / 800.0) * self.prev_u_a,
                (self.prev_tsup_a - lo_b) / 20.0,
                self.prev_rec_a / 0.7,
                self.nz_frac_a,
                (oat_b - lo_b).expand(self.B, self.N_a) / 30.0,
            ],
            dim=-1,
        ) * self.ahu_mask.unsqueeze(-1)

        x_g_static = torch.stack(
            [
                self.sin_h_traj[:, t],
                self.cos_h_traj[:, t],
                self.sin_d_traj[:, t],
                self.cos_d_traj[:, t],
                comfort_now,
                comfort_soon,
                (occ_cnt > 0.5).float(),
                torch.log1p(occ_cnt.clamp(min=0.0)) / 5.0,
                (oat_now - self.lo) / 30.0,
                e_price / 0.20,
                self.gp_traj[:, t] / 0.03,
                e_carb / 0.11,
                self.gc_traj[:, t] / 0.19,
                (self.t_water - 330.0) / 20.0,
                self.is_ashp,
                self.tts_traj[:, t],
                self.tte_traj[:, t],
            ],
            dim=-1,
        )

        hist_idx = torch.arange(idx - 276, idx + 1, 12, device=self.device)
        oat_hist = (self.oat_traj[:, hist_idx] - lo_b) / 30.0

        return {
            "x_z": x_z,
            "x_a": x_a,
            "x_g_static": x_g_static,
            "oat_hist": oat_hist,
            "M": self.M,
            "A_adj": self.A_adj,
            "zone_mask": self.zone_mask,
            "ahu_mask": self.ahu_mask,
            "phys_ctx": {
                "t_obs": ta_obs,
                "t_ema": self.ema_6h,
                "lo_z": lo_b.expand(self.B, self.N_z),
                "hi_z": hi_b.expand(self.B, self.N_z),
                "oat_a": oat_b.expand(self.B, self.N_a),
                "oat_z": oat_b.expand(self.B, self.N_z),
                "area_z": self.area_m2,
                "ext_perim_z": self.ext_perim_m,
                "flow_max": self.flow_max,
                "t_water": self.t_water,
                "is_ashp": self.is_ashp,
            },
        }

    def step(
        self,
        action: dict[str, torch.Tensor],
        add_noise: bool = True,
        noise_q: torch.Tensor | None = None,
        obs_noise: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Advance 1 differentiable 300s step in strict FP32; returns (next_obs_nodes, cost [B])."""
        t = self.t_step
        idx = 288 + t
        oat_now = self.oat_traj[:, idx]
        comfort_now = self.cnow_traj[:, t]
        occ_z = self.occ_traj[:, t]
        e_price = self.ep_traj[:, t]
        e_carb = self.ec_traj[:, t]
        g_price = self.gp_traj[:, t]
        g_carb = self.gc_traj[:, t]

        if noise_q is None:
            if add_noise and self.step_noise_k > 0.0:
                noise_q = torch.randn_like(self.ca) * (self.step_noise_k * self.ca)
            else:
                noise_q = torch.zeros_like(self.ca)

        (
            ta_next, ts_next, te_next, t_water_next, t_sup_a, total_cost,
            comf_cost, elec_w, gas_w, pump_w, fan_w, chill_w, q_rh_tot,
        ) = self._step_fn(
            action["u_a"], action["p_pa"], action["recirc"], action["t_sup"],
            action["damper"], action["reheat"], action["w_sp"], action["dp_cmd"],
            self.ta, self.ts, self.te, self.t_water,
            oat_now, comfort_now, occ_z, e_price, e_carb, g_price, g_carb, noise_q,
            self.M, self.zone_mask, self.ahu_mask,
            self.ca, self.mc, self.me, self.ret_s, self.gain_s,
            self.g_in, self.g_out, self.cew, self.inv_e, self.U_lap,
            self.flow_max, self.ahu_max_flow, self.area_m2, self.lo, self.hi,
            self.max_elec_w, self.max_gas_w, self.int_gain_wm2,
            self.standby_frac, self.occ_sensible_w, self.pump_eff, self.header_res,
            self.is_ashp, self.ashp_cap_w, self.q_bias_z,
            self.oa_eff_scale, self.coil_eff_scale,
            self.comf_margin_k, self.comf_weight_scale,
        )

        self.prev_ta_sensor = self.prev_ta
        self.prev_ta = self.ta
        self.ta = ta_next
        self.ema_6h = ((1.0 - EMA_6H_ALPHA) * self.ema_6h + EMA_6H_ALPHA * self.prev_ta.detach()) * self.zone_mask
        self.ts = ts_next
        self.te = te_next
        self.t_water = t_water_next
        u_a_det = action["u_a"].detach().float().clamp(0.0, 1.0)
        self.prev_u_a = u_a_det
        self.prev_p_a = action["p_pa"].detach().float().clamp(200.0, 2000.0) * u_a_det
        self.prev_tsup_a = action["t_sup"].detach().float().clamp(280.0, 315.0)
        self.last_tsup_a_actual = t_sup_a.detach()
        self.prev_rec_a = action["recirc"].detach().float().clamp(0.0, 0.7)
        self.prev_damper = action["damper"].detach().float().clamp(0.1, 1.0)
        self.prev_reheat = action["reheat"].detach().float().clamp(0.0, 1.0)
        self.t_step += 1

        self.last_raw_cost = total_cost
        self.last_comf_cost = comf_cost
        self.last_ec_cost = total_cost - comf_cost
        self.last_elec_w = elec_w
        self.last_gas_w = gas_w
        self.last_pump_w = pump_w
        self.last_fan_w = fan_w
        self.last_chill_w = chill_w
        self.last_heat_w = q_rh_tot
        norm_cost = total_cost / (self.mpc_base_cost + 0.002)
        return self.get_obs_nodes(add_obs_noise=add_noise, obs_noise=obs_noise), norm_cost

    def get_state_tuple(self) -> tuple[torch.Tensor, ...]:
        return (
            self.ta,
            self.ts,
            self.te,
            self.t_water,
            self.prev_ta,
            self.prev_ta_sensor,
            self.ema_6h,
            self.prev_u_a,
            self.prev_p_a,
            self.prev_tsup_a,
            self.prev_rec_a,
            self.prev_damper,
            self.prev_reheat,
        )

    def set_state_tuple(self, state: tuple[torch.Tensor, ...], t_step: int) -> None:
        (
            self.ta,
            self.ts,
            self.te,
            self.t_water,
            self.prev_ta,
            self.prev_ta_sensor,
            self.ema_6h,
            self.prev_u_a,
            self.prev_p_a,
            self.prev_tsup_a,
            self.prev_rec_a,
            self.prev_damper,
            self.prev_reheat,
        ) = state
        self.t_step = int(t_step)

    def detach_state(self) -> None:
        self.prev_ta_sensor = self.prev_ta_sensor.detach()
        self.prev_ta = self.prev_ta.detach()
        self.ta = self.ta.detach()
        self.ema_6h = self.ema_6h.detach()
        self.ts = self.ts.detach()
        self.te = self.te.detach()
        self.t_water = self.t_water.detach()
        self.prev_u_a = self.prev_u_a.detach()
        self.prev_p_a = self.prev_p_a.detach()
        self.prev_tsup_a = self.prev_tsup_a.detach()
        self.prev_rec_a = self.prev_rec_a.detach()
        self.prev_damper = self.prev_damper.detach()
        self.prev_reheat = self.prev_reheat.detach()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-lib", action="store_true")
    ap.add_argument("--populate-baselines", action="store_true")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=DEFAULT_LIB_PATH)
    args = ap.parse_args()
    if args.build_lib:
        build_physics_library(args.out, workers=args.workers)
    if args.populate_baselines:
        populate_mpc_baselines(args.out, days=args.days, workers=args.workers)
