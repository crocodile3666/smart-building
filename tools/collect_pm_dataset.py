"""Generate diverse procedural 5-day scenarios & collect real 2D-FDM PM departure dataset."""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(r"D:\smart-building")
KIT = ROOT / "kit"
TRAIN_DATA = ROOT / "train_data"
PROC_OUT = TRAIN_DATA / "pm_net_proc"
DATASET_OUT = TRAIN_DATA / "pm_dep_dataset.pt"


def _patch_gin(gin_path: Path, days: int, k_occ: int, sched: tuple[int, int, int, int, int, int]) -> None:
    m_h, e_h, arr0, arr1, dep0, dep1 = sched
    txt = gin_path.read_text(encoding="utf-8")
    repls = [
        (r"^num_days_in_episode\s*=.*$", f"num_days_in_episode = {days}"),
        (r"^work_occupancy\s*=.*$", f"work_occupancy = {k_occ}"),
        (r"^morning_start_hour\s*=.*$", f"morning_start_hour = {m_h}"),
        (r"^evening_start_hour\s*=.*$", f"evening_start_hour = {e_h}"),
        (r"^earliest_expected_arrival_hour\s*=.*$", f"earliest_expected_arrival_hour = {arr0}"),
        (r"^latest_expected_arrival_hour\s*=.*$", f"latest_expected_arrival_hour = {arr1}"),
        (r"^earliest_expected_departure_hour\s*=.*$", f"earliest_expected_departure_hour = {dep0}"),
        (r"^latest_expected_departure_hour\s*=.*$", f"latest_expected_departure_hour = {dep1}"),
    ]
    for pat, sub in repls:
        if re.search(pat, txt, flags=re.MULTILINE):
            txt = re.sub(pat, sub, txt, flags=re.MULTILINE)
        else:
            txt += f"\n{sub}\n"
    gin_path.write_text(txt, encoding="utf-8")


def _generate_proc_scenarios() -> list[dict[str, Any]]:
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))

    from smart_buildings.smart_control.utils.config_generator import generate_config
    from smart_buildings.smart_control.utils.materials import draw_materials
    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas,
        generate_scenario_from_config,
        load_scenario_from_parts,
        scenario_config_from_dict,
    )
    from tools.make_scenarios import normalize_paths_in_gin

    bldg_dir = PROC_OUT / "buildings"
    scen_dir = PROC_OUT / "scenarios"
    bldg_dir.mkdir(parents=True, exist_ok=True)
    scen_dir.mkdir(parents=True, exist_ok=True)

    # (name_prefix, seed_start, k_occ, sched=(m, e, a0, a1, d0, d1), size_range, weather, split, group)
    specs = [
        ("bldg_pm_tr_4000", 4000, 1, (6, 19, 6, 12, 13, 19), (270, 340, 180, 240, 2, 3), "atlanta_1", "train", "proc_k1"),
        ("bldg_pm_tr_4001", 4010, 1, (5, 17, 5, 11, 12, 17), (360, 450, 210, 290, 2, 4), "fairbanks_3", "train", "proc_k1"),
        ("bldg_pm_tr_4002", 4020, 1, (8, 21, 8, 14, 15, 21), (450, 560, 260, 340, 3, 4), "phoenix_4", "train", "proc_k1"),
        ("bldg_pm_tr_4003", 4030, 2, (6, 19, 6, 12, 13, 19), (280, 360, 190, 260, 2, 3), "denver_2", "train", "proc_k2"),
        ("bldg_pm_tr_4004", 4040, 2, (5, 17, 5, 11, 12, 17), (370, 460, 220, 300, 2, 4), "singapore_5", "train", "proc_k2"),
        ("bldg_pm_tr_4005", 4050, 2, (8, 21, 8, 14, 15, 21), (440, 540, 250, 320, 3, 4), "atlanta_3", "train", "proc_k2"),
        ("bldg_pm_tr_4006", 4060, 3, (6, 19, 6, 12, 13, 19), (280, 360, 190, 260, 2, 3), "fairbanks_2", "train", "proc_k3"),
        ("bldg_pm_tr_4007", 4070, 3, (6, 19, 6, 12, 13, 19), (380, 460, 220, 300, 2, 4), "phoenix_2", "train", "proc_k3"),
        ("bldg_pm_tr_4008", 4080, 3, (5, 17, 5, 11, 12, 17), (440, 540, 250, 320, 3, 4), "denver_4", "train", "proc_k3"),
        ("bldg_pm_tr_4009", 4090, 4, (6, 19, 6, 12, 13, 19), (290, 370, 190, 260, 2, 3), "singapore_2", "train", "proc_k4"),
        ("bldg_pm_tr_4010", 4100, 4, (6, 19, 6, 12, 13, 19), (380, 460, 220, 300, 2, 4), "atlanta_4", "train", "proc_k4"),
        ("bldg_pm_tr_4011", 4110, 4, (8, 21, 8, 14, 15, 21), (420, 520, 240, 310, 2, 4), "fairbanks_4", "train", "proc_k4"),
        ("bldg_pm_val_4100", 4500, 3, (5, 17, 5, 11, 12, 17), (350, 440, 210, 290, 2, 4), "fairbanks_6", "val_holdout", "dense_sched"),
        ("bldg_pm_val_4101", 4550, 4, (8, 21, 8, 14, 15, 21), (360, 450, 220, 300, 2, 4), "phoenix_7", "val_holdout", "dense_sched"),
    ]

    mats = draw_materials(random.Random(202612), len(specs))
    entries: list[dict[str, Any]] = []
    for (bname, s0, k_occ, sched, (w0, w1, h0, h1, f0, f1), weather, split, group), mat in zip(specs, mats):
        gin_target = scen_dir / bname / weather / "config.gin"
        if gin_target.exists():
            entries.append({
                "scenario": f"{bname}/{weather}",
                "gin": str(gin_target),
                "split": split,
                "group": group,
                "k_true": k_occ,
                "seed": s0,
            })
            continue

        picked_cfg = None
        for seed in range(s0, s0 + 40):
            cfg = generate_config(
                name=bname,
                seed=seed,
                building_shape="composite",
                width=(w0, w1),
                height=(h0, h1),
                num_floors=(f0, f1),
                min_room_size=(25, 36),
                room_size_span=(11, 16),
                shape_ratio=(0.28, 0.40),
                composite_coverage=(0.65, 0.85),
                composite_style="architectural",
                num_ahus=(3, 7),
                occupants_per_zone=(k_occ, k_occ),
            )
            try:
                check_zone_floor_areas(scenario_config_from_dict(cfg))
                picked_cfg = cfg
                break
            except ValueError:
                continue
        if picked_cfg is None:
            raise RuntimeError(f"Failed to generate valid floor plan for {bname}")

        picked_cfg["materials"] = mat
        yaml_path = bldg_dir / f"{bname}.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(picked_cfg, f, default_flow_style=False, sort_keys=False)

        w_yaml = KIT / "smart_buildings" / "weather" / f"{weather}.yaml"
        sc_cfg = load_scenario_from_parts(str(yaml_path), str(w_yaml), output_base_dir=str(scen_dir))
        res = generate_scenario_from_config(sc_cfg)
        gin_path = Path(res["output_dir"]) / "config.gin"
        normalize_paths_in_gin(gin_path)
        _patch_gin(gin_path, days=5, k_occ=k_occ, sched=sched)
        entries.append({
            "scenario": f"{bname}/{weather}",
            "gin": str(gin_path),
            "split": split,
            "group": group,
            "k_true": k_occ,
            "seed": s0,
        })
        print(f"[GEN] {bname}/{weather} k={k_occ} sched={sched[:2]} -> {gin_path}", flush=True)
    return entries


def _gather_all_entries() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    # 1. Existing train_data/train: 5 buildings x 3 stations each = 15
    tr_picks = [
        ("building_train_1", ["atlanta__doy025", "denver__doy138", "fairbanks__doy234"]),
        ("building_train_2", ["phoenix__doy025", "singapore__doy138", "atlanta__doy234"]),
        ("building_train_4", ["denver__doy025", "fairbanks__doy138", "phoenix__doy234"]),
        ("building_train_5", ["singapore__doy025", "atlanta__doy138", "denver__doy234"]),
        ("building_train_7", ["fairbanks__doy025", "phoenix__doy138", "singapore__doy234"]),
    ]
    idx = 100
    for b, st_list in tr_picks:
        for st in st_list:
            g = TRAIN_DATA / "train" / f"{b}__{st}" / "config.gin"
            if g.exists():
                entries.append({
                    "scenario": f"{b}__{st}",
                    "gin": str(g),
                    "split": "train",
                    "group": "train_std",
                    "k_true": 2,
                    "seed": idx,
                })
                idx += 1

    # 2. Existing train_data/procedural: 8 slices (non-minneapolis)
    proc_dirs = sorted((TRAIN_DATA / "procedural").glob("building_proc_*"))[:8]
    for pdir in proc_dirs:
        g = pdir / "config.gin"
        if g.exists():
            entries.append({
                "scenario": pdir.name,
                "gin": str(g),
                "split": "train",
                "group": "proc_std",
                "k_true": 2,
                "seed": idx,
            })
            idx += 1

    # 3. Holdout building: building_train_8 (1 slice per climate = 5)
    hb_root = TRAIN_DATA / "holdout_building"
    for st in ["atlanta", "denver", "fairbanks", "phoenix", "singapore"]:
        matches = sorted(hb_root.glob(f"building_train_8__{st}__*"))
        if matches:
            g = matches[0] / "config.gin"
            entries.append({
                "scenario": matches[0].name,
                "gin": str(g),
                "split": "val_holdout",
                "group": "building_train_8",
                "k_true": 2,
                "seed": idx,
            })
            idx += 1

    # 4. Holdout climate: minneapolis (1 slice per train building = 5)
    hc_root = TRAIN_DATA / "holdout_climate"
    for b in ["building_train_1", "building_train_2", "building_train_4", "building_train_5", "building_train_7"]:
        matches = sorted(hc_root.glob(f"{b}__minneapolis__*"))
        if matches:
            g = matches[0] / "config.gin"
            entries.append({
                "scenario": matches[0].name,
                "gin": str(g),
                "split": "val_holdout",
                "group": "minneapolis",
                "k_true": 2,
                "seed": idx,
            })
            idx += 1

    # 5. New procedural scenarios (12 train + 2 val_holdout)
    entries.extend(_generate_proc_scenarios())
    return entries


def _collect_one(entry: dict[str, Any]) -> dict[str, Any]:
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))

    random.seed(int(entry["seed"]))
    np.random.seed(int(entry["seed"]))

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
    from tools.pm_departure_net import PMDepartureFeatureBuilder
    from tools.smart_mpc import SmartMPCPolicy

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
    tz = sim._hvac.schedule.time_zone
    v_rooms = [
        [r for r in sim._hvac.get_zones_for_vav(vid) if r in bldg.room_dict]
        or ([vid] if vid in bldg.room_dict else [])
        for vid in vids
    ]

    fb = PMDepartureFeatureBuilder(V, pol.area_m2, pol.ext_perim_m, pol.morning, pol.evening)
    steps = int(getattr(sim, "num_days_in_episode", 5) * 288)
    if steps <= 0 or steps > 1440:
        steps = 1440

    x_all = np.zeros((steps, V, 18), dtype=np.float16)
    n_true_all = np.zeros((steps, V), dtype=np.float16)
    occ_cnt_all = np.zeros(steps, dtype=np.float32)
    pm_mask_all = np.zeros(steps, dtype=bool)
    v11_empty_all = np.zeros((steps, V), dtype=bool)
    hr_all = np.zeros(steps, dtype=np.float32)
    day_id_all = np.zeros(steps, dtype=np.int64)

    cur_step = {"s": 0}
    orig_new_day = pol._occ_tracker.on_new_day
    orig_update = pol._occ_tracker.update

    def _hook_new_day() -> None:
        orig_new_day()
        fb.on_new_day()

    def _hook_update(q_res, ca2, qrh2, ts2, t_start, dT_obs, occ_cnt, hour, is_non_workday) -> None:
        orig_update(q_res, ca2, qrh2, ts2, t_start, dT_obs, occ_cnt, hour, is_non_workday)
        s = cur_step["s"]
        tr = pol._occ_tracker
        q_hvac = (
            ca2 * (ts2 - t_start) + qrh2
            if (ca2 is not None and ts2 is not None and t_start is not None and qrh2 is not None)
            else None
        )
        dN = float(tr.occ_hist[-1] - tr.occ_hist[-2]) if len(tr.occ_hist) >= 2 else 0.0
        is_pm_dep = bool(tr.in_departure_phase and (not tr.non_monotonic_day) and (not is_non_workday))
        v11_p = np.where(
            tr.dep_confirmed_empty,
            1.0,
            np.clip(tr.dep_count_today / max(float(tr.k_occ_est), 1.0), 0.0, 1.0),
        )
        x_step = fb.build_step(
            q_res=q_res,
            q_hvac=q_hvac,
            dT_obs=dT_obs,
            occ_cnt=occ_cnt,
            dN_aligned=dN,
            max_occ_day=tr.max_occ_day,
            max_occ_ep=tr.max_occ_ep,
            hour=hour,
            is_non_workday=is_non_workday,
            is_pm_departing=is_pm_dep,
            v11_prob=v11_p,
        )
        x_all[s] = x_step.astype(np.float16)
        occ_cnt_all[s] = float(occ_cnt)
        pm_mask_all[s] = is_pm_dep
        v11_empty_all[s] = tr.dep_confirmed_empty

    pol._occ_tracker.on_new_day = _hook_new_day
    pol._occ_tracker.update = _hook_update

    for s in range(steps):
        cur_step["s"] = s
        cur_ts = sim.current_timestamp
        t_end = cur_ts + pd.Timedelta(dt, unit="s")
        lts = cur_ts.tz_convert(tz) if cur_ts.tz is not None else cur_ts
        hr_all[s] = lts.hour + lts.minute / 60.0
        day_id_all[s] = lts.year * 10000 + lts.month * 100 + lts.day
        if sim._occupancy is not None:
            for vi, rooms in enumerate(v_rooms):
                n_true_all[s, vi] = sum(sim._occupancy.average_zone_occupancy(r, cur_ts, t_end) for r in rooms)

        obs_arr = np.asarray(obs, dtype=np.float64).ravel()
        ch = pol.fs.sample(obs_arr)
        act = validate_action(pol.get_action(obs, ch=ch), spec)
        res = env.step(act)
        obs = res.observation if hasattr(res, "observation") else res[0]

    # Slice into workday sequences [morning - 0.5, evening + 0.5]
    seqs: list[dict[str, Any]] = []
    for d in np.unique(day_id_all):
        dm = day_id_all == d
        if float(n_true_all[dm].sum(axis=1).max()) < 0.5:
            continue
        wm = dm & (hr_all >= pol.morning - 0.5) & (hr_all <= pol.evening + 0.5)
        idx_w = np.flatnonzero(wm)
        if idx_w.size < 24:
            continue
        s0, s1 = int(idx_w[0]), int(idx_w[-1]) + 1
        if not np.any(pm_mask_all[s0:s1]):
            continue
        seqs.append({
            "scenario": entry["scenario"],
            "split": entry["split"],
            "group": entry["group"],
            "k_true": int(entry["k_true"]),
            "day_id": int(d),
            "x": torch.from_numpy(x_all[s0:s1].copy()),
            "n_true": torch.from_numpy(n_true_all[s0:s1].copy()),
            "occ_cnt": torch.from_numpy(occ_cnt_all[s0:s1].copy()),
            "pm_mask": torch.from_numpy(pm_mask_all[s0:s1].copy()),
            "v11_empty": torch.from_numpy(v11_empty_all[s0:s1].copy()),
        })
    return {"scenario": entry["scenario"], "split": entry["split"], "group": entry["group"], "seqs": seqs}


def _eval_v11_baseline(seqs: list[dict[str, Any]], label: str) -> None:
    tp = fp = fn = tn = 0
    for sq in seqs:
        pm = sq["pm_mask"].numpy() & (sq["occ_cnt"].numpy() > 0.5)
        if not np.any(pm):
            continue
        y_empty = sq["n_true"].numpy()[pm] < 0.01
        pred = sq["v11_empty"].numpy()[pm]
        tp += int(np.sum(pred & y_empty))
        fp += int(np.sum(pred & (~y_empty)))
        fn += int(np.sum((~pred) & y_empty))
        tn += int(np.sum((~pred) & (~y_empty)))
    prec = 100.0 * tp / max(tp + fp, 1)
    rec = 100.0 * tp / max(tp + fn, 1)
    print(f"  v11.0 [{label:16s}]: seqs={len(seqs):3d} Prec={prec:6.2f}% Recall={rec:6.2f}% (TP={tp}, FP={fp}, FN={fn})", flush=True)


def main() -> None:
    t0 = time.time()
    entries = _gather_all_entries()
    print(f"Total episodes to collect: {len(entries)} (train={sum(e['split']=='train' for e in entries)}, val={sum(e['split']=='val_holdout' for e in entries)})", flush=True)

    all_seqs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_collect_one, e): e for e in entries}
        for fut in as_completed(futs):
            r = fut.result()
            all_seqs.extend(r["seqs"])
            print(f"[COLLECT] {r['split']:11s} | {r['group']:16s} | {r['scenario']} -> {len(r['seqs'])} workday seqs", flush=True)

    train_seqs = [s for s in all_seqs if s["split"] == "train"]
    val_seqs = [s for s in all_seqs if s["split"] == "val_holdout"]
    print(f"\nSaved {len(all_seqs)} workday sequences (train={len(train_seqs)}, val_holdout={len(val_seqs)}) in {time.time() - t0:.1f}s -> {DATASET_OUT}", flush=True)
    torch.save({"train": train_seqs, "val_holdout": val_seqs}, DATASET_OUT)

    print("\n=== v11.0 Baseline PM Precision / Recall ===", flush=True)
    _eval_v11_baseline(train_seqs, "train_all")
    _eval_v11_baseline(val_seqs, "val_all")
    for grp in ("building_train_8", "minneapolis", "dense_sched"):
        sub = [s for s in val_seqs if s["group"] == grp]
        if sub:
            _eval_v11_baseline(sub, f"val:{grp}")


if __name__ == "__main__":
    main()
