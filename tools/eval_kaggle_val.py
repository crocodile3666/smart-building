#!/usr/bin/env python3
"""Evaluate SmartMPCPolicy v7.0 on the 12-scenario x 30-day Kaggle-aligned suite."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\smart-building")
KIT = ROOT / "kit"
DEFAULT_MANIFEST = ROOT / "eval_kaggle_aligned" / "manifest.json"
DEFAULT_OUT = ROOT / "eval_kaggle_aligned" / "results" / "v7_0_30d_diag.json"


def run_one(job: tuple[dict, int, str | None]) -> dict:
    entry, steps, hl_weights = job
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))

    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )
    from tools.smart_mpc import SmartMPCPolicy
    from tools.hl_rl_policy import HierarchicalMPCPolicy

    gin_path = Path(entry["gin"])
    scen_dir = gin_path.parent

    t_wall0 = time.perf_counter()
    env = load_hybrid_environment(gin_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, scen_dir)
    spec = env.action_spec()
    if hl_weights:
        pol_wrap = HierarchicalMPCPolicy(meta, None, weights_path=hl_weights, macro_steps=6)
        mpc_ref = pol_wrap.mpc
    else:
        pol_wrap = SmartMPCPolicy(meta, None)
        mpc_ref = pol_wrap

    ts = env.reset()
    obs = ts.observation if hasattr(ts, "observation") else ts[0]

    r_sum = 0.0
    comf_am = 0.0
    comf_day = 0.0
    ene_sum = 0.0
    carb_sum = 0.0
    occ_ec = 0.0
    off_ec = 0.0
    fan_kwh = 0.0
    chill_kwh = 0.0
    gas_kwh = 0.0
    pump_kwh = 0.0
    max_c = 0.0
    max_h = 0.0
    oat_s = 0.0
    oat_min = 999.0
    oat_max = -999.0
    ahu_on_occ_sum = 0.0
    ahu_on_off_sum = 0.0
    n_occ_steps = 0
    n_off_steps = 0
    pol_time = 0.0

    n_z = mpc_ref.fs.n_zones
    z_ids = list(mpc_ref.fs.zone_ids)
    z_comf = {zid: 0.0 for zid in z_ids}
    dt_kwh = 300.0 / 3_600_000.0

    for _ in range(steps):
        tp0 = time.perf_counter()
        raw_act = pol_wrap.get_action(obs)
        pol_time += time.perf_counter() - tp0
        act = validate_action(raw_act, spec)
        res = env.step(act)
        if hasattr(res, "observation"):
            obs, r = res.observation, float(res.reward)
        else:
            obs, r = res[0], float(res[1])

        r_sum += r
        ri = env.get_reward_info()
        rr = env.reward_function.compute_reward(ri)
        cur_ts = env.building.current_timestamp
        oat = float(env.building.simulator._weather_controller.get_current_temp(cur_ts)) - 273.15
        oat_s += oat
        if oat < oat_min:
            oat_min = oat
        if oat > oat_max:
            oat_max = oat

        cp = abs(0.6 * float(rr.normalized_productivity_regret))
        ep = abs(0.2 * float(rr.normalized_energy_cost))
        cbp = abs(0.2 * float(rr.normalized_carbon_emission))
        ecp = ep + cbp

        ene_sum += ep
        carb_sum += cbp
        hr = cur_ts.hour + cur_ts.minute / 60.0
        if hr < 7.0:
            comf_am += cp
        else:
            comf_day += cp

        occ_tot = sum(float(z.average_occupancy) for z in ri.zone_reward_infos.values())
        ahu_on_frac = float(np.mean(act["discrete_action"][: mpc_ref.k])) if mpc_ref.k > 0 else 0.0
        if occ_tot > 0.0:
            occ_ec += ecp
            ahu_on_occ_sum += ahu_on_frac
            n_occ_steps += 1
            for zid, zi in ri.zone_reward_infos.items():
                if zi.average_occupancy > 0.0:
                    c_def = float(zi.heating_setpoint_temperature - zi.zone_air_temperature)
                    h_def = float(zi.zone_air_temperature - zi.cooling_setpoint_temperature)
                    if c_def > max_c:
                        max_c = c_def
                    if h_def > max_h:
                        max_h = h_def
                    dev = max(0.0, c_def, h_def)
                    if dev > 0.0:
                        sf = dev / 5.0 if dev <= 5.0 else 1.0 + ((dev - 5.0) / 5.0) ** 2
                        z_comf[zid] = z_comf.get(zid, 0.0) + sf * float(zi.average_occupancy)
        else:
            off_ec += ecp
            ahu_on_off_sum += ahu_on_frac
            n_off_steps += 1

        for ai in ri.air_handler_reward_infos.values():
            fan_kwh += float(ai.blower_electrical_energy_rate) * dt_kwh
            chill_kwh += float(ai.air_conditioning_electrical_energy_rate) * dt_kwh
        for bi in ri.boiler_reward_infos.values():
            gas_kwh += float(bi.natural_gas_heating_energy_rate) * dt_kwh
            pump_kwh += float(bi.pump_electrical_energy_rate) * dt_kwh

    tot_z_sf = sum(z_comf.values())
    if tot_z_sf > 0.0:
        worst_zid, worst_sf = max(z_comf.items(), key=lambda kv: kv[1])
        worst_idx = z_ids.index(worst_zid) if worst_zid in z_ids else -1
        worst_area = float(mpc_ref.area_m2[worst_idx]) if worst_idx >= 0 else 0.0
        worst_share = 100.0 * worst_sf / tot_z_sf
    else:
        worst_zid, worst_area, worst_share = "-", 0.0, 0.0

    score = abs(r_sum / steps)
    comf = (comf_am + comf_day) / steps
    ene = ene_sum / steps
    carb = carb_sum / steps
    wall_s = time.perf_counter() - t_wall0

    return {
        "scenario": entry["scenario"],
        "suite": entry["suite"],
        "regime": entry["regime"],
        "weather": entry["weather"],
        "steps": steps,
        "n_zones": n_z,
        "n_ahus": mpc_ref.k,
        "max_area_m2": entry["max_area_m2"],
        "facade_u": entry["facade_u"],
        "envelope_c_mj": entry["envelope_c_mj"],
        "oat_mean_c": round(oat_s / steps, 2),
        "oat_min_c": round(oat_min, 2),
        "oat_max_c": round(oat_max, 2),
        "score": score,
        "comf": comf,
        "comf_am": comf_am / steps,
        "comf_day": comf_day / steps,
        "ene": ene,
        "carb": carb,
        "occ_ec": occ_ec / steps,
        "off_ec": off_ec / steps,
        "fan_kwh": fan_kwh,
        "chill_kwh": chill_kwh,
        "gas_kwh": gas_kwh,
        "pump_kwh": pump_kwh,
        "max_c": max_c,
        "max_h": max_h,
        "worst_zone": worst_zid,
        "worst_area_m2": worst_area,
        "worst_share_pct": worst_share,
        "ahu_on_occ_pct": 100.0 * ahu_on_occ_sum / max(n_occ_steps, 1),
        "ahu_on_off_pct": 100.0 * ahu_on_off_sum / max(n_off_steps, 1),
        "pol_ms_step": 1000.0 * pol_time / steps,
        "wall_s": wall_s,
    }


def _print_group(title: str, rows: list[dict]) -> None:
    if not rows:
        return
    print(
        f"  {title:28s} (n={len(rows):2d}): "
        f"SCORE={np.mean([r['score'] for r in rows]):.5f} | "
        f"COMF={np.mean([r['comf'] for r in rows]):.5f} "
        f"(AM={np.mean([r['comf_am'] for r in rows]):.5f} Day={np.mean([r['comf_day'] for r in rows]):.5f}) | "
        f"ENE={np.mean([r['ene'] for r in rows]):.5f} | CARB={np.mean([r['carb'] for r in rows]):.5f} | "
        f"occEC={np.mean([r['occ_ec'] for r in rows]):.5f} offEC={np.mean([r['off_ec'] for r in rows]):.5f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--hl-weights", type=str, default=None)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest["scenarios"]
    t0 = time.perf_counter()
    print(f"Running {len(entries)} scenarios x {args.steps} steps with {args.workers} workers (hl_weights={args.hl_weights})...", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, (e, args.steps, args.hl_weights)): e["scenario"] for e in entries}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(
                f"  [done {len(results):2d}/{len(entries)}] {r['scenario']:28s} "
                f"SCORE={r['score']:.5f} (COMF={r['comf']:.5f} ENE={r['ene']:.5f} CARB={r['carb']:.5f}) "
                f"{r['wall_s']:.1f}s",
                flush=True,
            )

    results.sort(key=lambda d: -d["score"])
    print("\n" + "=" * 140, flush=True)
    print(
        f"{'Scenario':28s} | {'Suite':7s} | V  K maxA | {'OAT':>5s} | {'SCORE':>7s} | "
        f"{'COMF (AM/Day)':>19s} | {'ENE':>7s} {'CARB':>7s} | {'occEC/offEC':>15s} | "
        f"{'Gas/Chill/Fan kWh':>19s} | {'maxC/H':>9s} | {'WorstZ':>14s} | {'ms/st':>5s}",
        flush=True,
    )
    print("-" * 140, flush=True)
    for r in results:
        st = "def" if r["suite"] == "default_gen" else "shp"
        print(
            f"{r['scenario']:28s} | {st:7s} |{r['n_zones']:2d} {r['n_ahus']:2d} {r['max_area_m2']:4.0f} | "
            f"{r['oat_mean_c']:+5.1f} | {r['score']:.5f} | "
            f"{r['comf']:.5f}({r['comf_am']:.4f}/{r['comf_day']:.4f}) | "
            f"{r['ene']:.5f} {r['carb']:.5f} | "
            f"{r['occ_ec']:.5f}/{r['off_ec']:.5f} | "
            f"{r['gas_kwh']:6.0f}/{r['chill_kwh']:5.0f}/{r['fan_kwh']:5.0f} | "
            f"{r['max_c']:4.1f}/{r['max_h']:4.1f} | "
            f"{r['worst_zone'][:8]}({r['worst_share_pct']:2.0f}%) | {r['pol_ms_step']:5.2f}",
            flush=True,
        )

    print("\n=== AGGREGATES ===", flush=True)
    _print_group("OVERALL 12-SCENARIO", results)
    _print_group("Sub-suite A (default_gen)", [r for r in results if r["suite"] == "default_gen"])
    _print_group("Sub-suite B (shipped_scale)", [r for r in results if r["suite"] == "shipped_scale"])
    _print_group("Cold / Heating regime", [r for r in results if r["regime"] == "cold"])
    _print_group("Hot / Cooling regime", [r for r in results if r["regime"] == "hot"])
    _print_group("Unseen station minneapolis", [r for r in results if "minneapolis" in r["weather"]])

    # Sanity check identity
    max_diff = max(abs((r["comf"] + r["ene"] + r["carb"]) - r["score"]) for r in results)
    print(f"\nIdentity check max |(COMF+ENE+CARB) - SCORE| = {max_diff:.2e}", flush=True)
    print(f"Total wall time: {time.perf_counter() - t0:.1f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "steps": args.steps,
        "overall_mean_score": float(np.mean([r["score"] for r in results])),
        "overall_mean_comf": float(np.mean([r["comf"] for r in results])),
        "overall_mean_ene": float(np.mean([r["ene"] for r in results])),
        "overall_mean_carb": float(np.mean([r["carb"] for r in results])),
        "default_gen_mean_score": float(np.mean([r["score"] for r in results if r["suite"] == "default_gen"])),
        "shipped_scale_mean_score": float(np.mean([r["score"] for r in results if r["suite"] == "shipped_scale"])),
        "results": results,
    }
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON to {args.out}", flush=True)


if __name__ == "__main__":
    main()
