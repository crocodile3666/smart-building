"""Collect expert BC dataset from SmartMPCPolicy v10.1 on training scenarios + ASHP."""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(r"D:\smart-building")
KIT = ROOT / "kit"
DEFAULT_OUT = ROOT / "train_data" / "hetero_bc_data.pt"

try:
    from tools.diff_building_env import discover_training_gins
except ImportError:
    from diff_building_env import discover_training_gins


def _unscale(norm_val: float, lo: float, hi: float) -> float:
    return float(lo + 0.5 * (norm_val + 1.0) * (hi - lo))


def _collect_one(job: tuple[str, int, bool, bool]) -> dict[str, Any]:
    gin_str, steps, use_ashp, use_fp16 = job
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))

    import gin
    from smart_buildings.evaluate import create_building_meta_data, validate_action
    from smart_buildings.smart_control.environment import hybrid_action_environment
    from smart_buildings.smart_control.simulator import air_source_heat_pump  # noqa: F401
    from tools.hetero_policy import HeteroAttentionPolicyWrapper
    from tools.smart_mpc import SmartMPCPolicy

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
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, gp.parent)
    spec = env.action_spec()

    expert = SmartMPCPolicy(meta, None)
    feat_tracker = HeteroAttentionPolicyWrapper(meta, None, device="cpu")

    ts = env.reset()
    obs = ts.observation if hasattr(ts, "observation") else ts[0]

    n_z = feat_tracker.fs.n_zones
    n_a = feat_tracker.fs.n_ahus
    x_z_l = np.empty((steps, n_z, 11), dtype=np.float32)
    x_a_l = np.empty((steps, n_a, 6), dtype=np.float32)
    x_g_l = np.empty((steps, 17), dtype=np.float32)
    oat_l = np.empty((steps, 24), dtype=np.float32)

    u_a_l = np.empty((steps, n_a), dtype=np.float32)
    p_pa_l = np.empty((steps, n_a), dtype=np.float32)
    rec_l = np.empty((steps, n_a), dtype=np.float32)
    tsup_l = np.empty((steps, n_a), dtype=np.float32)
    damper_l = np.empty((steps, n_z), dtype=np.float32)
    reheat_l = np.empty((steps, n_z), dtype=np.float32)
    w_sp_l = np.empty((steps,), dtype=np.float32)
    dp_l = np.empty((steps,), dtype=np.float32)
    hws_on_l = np.empty((steps,), dtype=np.float32)
    weight_l = np.empty((steps,), dtype=np.float32)

    for t in range(steps):
        obs_a = np.asarray(obs, dtype=np.float64).ravel()
        nd = feat_tracker.extract_obs_nodes(obs_a)
        act = validate_action(expert.get_action(obs_a), spec)

        cont = act["continuous_action"]
        disc = act["discrete_action"]

        u_a = np.array([float(disc[i] > 0) for i in range(n_a)], dtype=np.float32)
        p_pa = np.array(
            [_unscale(float(cont[feat_tracker.press_idx[i]]), feat_tracker.press_lo, feat_tracker.press_hi) for i in range(n_a)],
            dtype=np.float32,
        )
        rec = np.array(
            [0.5 * (float(cont[feat_tracker.recirc_idx[i]]) + 1.0) for i in range(n_a)],
            dtype=np.float32,
        )
        tsup = np.array(
            [_unscale(float(cont[feat_tracker.temp_idx[i]]), feat_tracker.supply_lo, feat_tracker.supply_hi) for i in range(n_a)],
            dtype=np.float32,
        )
        damper = np.array(
            [0.5 * (float(cont[d_i]) + 1.0) if d_i is not None else 0.1 for d_i, _ in feat_tracker.zone_slots_dz],
            dtype=np.float32,
        )
        reheat = np.array(
            [0.5 * (float(cont[r_i]) + 1.0) if r_i is not None else 0.0 for _, r_i in feat_tracker.zone_slots_dz],
            dtype=np.float32,
        )
        w_sp = _unscale(float(cont[feat_tracker.water_idx[0]]), feat_tracker.water_lo, feat_tracker.water_hi) if feat_tracker.has_water else 330.0
        dp_cmd = _unscale(float(cont[feat_tracker.press_idx[n_a]]), feat_tracker.dp_lo, feat_tracker.dp_hi) if feat_tracker.has_pump_press else 10.0
        hws_on = float(disc[n_a] > 0) if feat_tracker.has_pump_discrete else float(np.any(reheat > 0.02))

        # Keep wrapper prev-action buffers synced with expert actions
        feat_tracker._prev_u_a = u_a.copy()
        feat_tracker._prev_p_a = np.where(u_a > 0.5, p_pa, 0.0)
        feat_tracker._prev_tsup_a = tsup.copy()
        feat_tracker._prev_rec_a = rec.copy()
        feat_tracker._prev_damper = damper.copy()
        feat_tracker._prev_reheat = reheat.copy()
        feat_tracker._prev_hws_on = hws_on > 0.5
        feat_tracker._last_water_cmd = w_sp

        # 3x sample weight for 05:00-07:00 preheat & near-cliff (<1K) steps
        hr = nd["hour"]
        near_cliff = float(np.min(np.minimum(nd["t_obs"] - nd["lo_z"], nd["hi_z"] - nd["t_obs"]))) < 1.0
        in_pre_win = (feat_tracker.morning - 1.0) <= hr < (feat_tracker.morning + 1.0)
        w = 3.0 if (near_cliff or in_pre_win) else 1.0

        x_z_l[t] = nd["x_z"]
        x_a_l[t] = nd["x_a"]
        x_g_l[t] = nd["x_g_static"]
        oat_l[t] = nd["oat_hist"]
        u_a_l[t] = u_a
        p_pa_l[t] = p_pa
        rec_l[t] = rec
        tsup_l[t] = tsup
        damper_l[t] = damper
        reheat_l[t] = reheat
        w_sp_l[t] = w_sp
        dp_l[t] = dp_cmd
        hws_on_l[t] = hws_on
        weight_l[t] = w

        res = env.step(act)
        obs = res.observation if hasattr(res, "observation") else res[0]

    dt = torch.float16 if use_fp16 else torch.float32
    return {
        "name": f"{gp.parent.parent.name}/{gp.parent.name}" + ("_ashp" if use_ashp else ""),
        "obs_schema": "ema6h_static_u",
        "M": torch.from_numpy(feat_tracker.M_np).to(dt),
        "bounds": (
            feat_tracker.supply_lo, feat_tracker.supply_hi,
            feat_tracker.water_lo, feat_tracker.water_hi,
            max(feat_tracker.dp_lo, 0.05), feat_tracker.dp_hi,
        ),
        "x_z": torch.from_numpy(x_z_l).to(dt),
        "x_a": torch.from_numpy(x_a_l).to(dt),
        "x_g_static": torch.from_numpy(x_g_l).to(dt),
        "oat_hist": torch.from_numpy(oat_l).to(dt),
        "u_a": torch.from_numpy(u_a_l).to(dt),
        "p_pa": torch.from_numpy(p_pa_l).to(dt),
        "recirc": torch.from_numpy(rec_l).to(dt),
        "t_sup": torch.from_numpy(tsup_l).to(dt),
        "damper": torch.from_numpy(damper_l).to(dt),
        "reheat": torch.from_numpy(reheat_l).to(dt),
        "w_sp": torch.from_numpy(w_sp_l).to(dt),
        "dp_cmd": torch.from_numpy(dp_l).to(dt),
        "hws_on": torch.from_numpy(hws_on_l).to(dt),
        "weight": torch.from_numpy(weight_l).to(dt),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=6, help="Days per scenario (288 steps/day)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-scens", type=int, default=31, help="Max Boiler scenarios + ASHP extras")
    ap.add_argument("--fp16", action="store_true", help="Store tensors in float16 (~50% smaller)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    gins = discover_training_gins()[: args.max_scens]
    jobs: list[tuple[str, int, bool, bool]] = [(str(g), args.days * 288, False, args.fp16) for g in gins]
    # Add 6 synthetic ASHP scenarios on cold training buildings
    cold_gins = [g for g in gins if any(k in str(g) for k in ("fairbanks", "minneapolis", "denver"))][:6]
    jobs.extend((str(g), args.days * 288, True, args.fp16) for g in cold_gins)

    t0 = time.perf_counter()
    print(f"Collecting BC dataset: {len(jobs)} trajectories x {args.days*288} steps ({args.workers} workers)...", flush=True)
    episodes = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for ep in ex.map(_collect_one, jobs):
            episodes.append(ep)
            print(f"  [bc] {ep['name']:36s} steps={ep['x_z'].shape[0]} N_z={ep['x_z'].shape[1]} N_a={ep['x_a'].shape[1]}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(episodes, args.out)
    tot_steps = sum(ep["x_z"].shape[0] for ep in episodes)
    print(f"Saved {len(episodes)} trajectories ({tot_steps} total steps) to {args.out} in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
