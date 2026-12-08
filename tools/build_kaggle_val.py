#!/usr/bin/env python3
"""Build a 12-scenario x 30-day Kaggle-aligned local validation suite.

Generates 6 unseen buildings (3 from DEFAULT_RANGES + 3 at shipped-scale)
and pairs each with 2 weather strips (cold/heating + hot/cooling, including
3 strips of unseen station `minneapolis`) under `d:/smart-building/eval_kaggle_aligned/`.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(r"D:\smart-building")
KIT = ROOT / "kit"
OUT_ROOT = ROOT / "eval_kaggle_aligned"
BLDG_OUT = OUT_ROOT / "buildings"
SCEN_OUT = OUT_ROOT / "scenarios"
MANIFEST_PATH = OUT_ROOT / "manifest.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KIT))
os.chdir(KIT)

from smart_buildings.run_floor_generator import build_config  # noqa: E402
from smart_buildings.smart_control.utils.config_generator import generate_config  # noqa: E402
from smart_buildings.smart_control.utils.floor_generator import required_ahus  # noqa: E402
from smart_buildings.smart_control.utils.materials import (  # noqa: E402
    draw_materials,
    envelope_capacity,
    facade_u,
)
from smart_buildings.smart_control.utils.scenario_generator import (  # noqa: E402
    _create_floor_plan_generator,
    check_zone_floor_areas,
    generate_scenario_from_config,
    load_scenario_from_parts,
    scenario_config_from_dict,
)
from tools.make_scenarios import normalize_paths_in_gin  # noqa: E402

SHIPPED_RANGES = dict(
    width=(320, 440),
    height=(190, 310),
    num_floors=(2, 4),
    min_room_size=(25, 36),
    room_size_span=(11, 16),
    shape_ratio=(0.28, 0.40),
    composite_coverage=(0.65, 0.85),
    composite_style="architectural",
    num_ahus=(3, 7),
    occupants_per_zone=(1, 2),
)


def inspect_building(cfg: dict) -> dict:
    sc = scenario_config_from_dict(cfg)
    random.seed(sc.seed)
    np.random.seed(sc.seed)
    gen = _create_floor_plan_generator(sc.floor_plan)
    gen.generate()
    labels, _ = gen.get_room_labels()
    counts = np.bincount(np.asarray(labels).ravel())
    areas = [float(counts[i] * 0.04) for i in range(1, len(counts)) if counts[i] > 0]
    n_z = len(areas)
    n_ahu = max(int(cfg["ahu"]["num_ahus"]), int(required_ahus(n_z, 10)))
    m = cfg["materials"]
    return {
        "n_zones": n_z,
        "n_ahus": n_ahu,
        "min_area_m2": round(min(areas), 2),
        "max_area_m2": round(max(areas), 2),
        "occ_per_zone": int(cfg["simulation"]["occupants_per_zone"]),
        "facade_u": round(float(facade_u(m)), 3),
        "envelope_c_mj": round(float(envelope_capacity(m) / 1e6), 3),
    }


def select_shipped_scale_buildings() -> list[tuple[dict, dict]]:
    """Scan seeds >= 3000 for 3 valid buildings spanning small (V<=50) and large (55<=V<=95)."""
    small_picked = None
    large_picked = []
    for seed in range(3000, 3200):
        cfg = generate_config(
            name=f"bldg_shp_{seed}",
            seed=seed,
            building_shape="composite",
            **SHIPPED_RANGES,
        )
        try:
            check_zone_floor_areas(scenario_config_from_dict(cfg))
        except ValueError:
            continue
        # Temporary dummy materials to inspect geometry/V/K
        sc = scenario_config_from_dict(cfg)
        random.seed(sc.seed)
        np.random.seed(sc.seed)
        gen = _create_floor_plan_generator(sc.floor_plan)
        gen.generate()
        labels, _ = gen.get_room_labels()
        counts = np.bincount(np.asarray(labels).ravel())
        n_z = sum(1 for i in range(1, len(counts)) if counts[i] > 0)
        n_ahu = max(int(cfg["ahu"]["num_ahus"]), int(required_ahus(n_z, 10)))
        if small_picked is None and n_z <= 50:
            small_picked = (seed, cfg)
        elif 55 <= n_z <= 95 and n_ahu >= 6 and len(large_picked) < 2:
            large_picked.append((seed, cfg))
        if small_picked is not None and len(large_picked) == 2:
            break

    if small_picked is None or len(large_picked) < 2:
        raise RuntimeError("Failed to find 3 shipped-scale buildings in seed range 3000..3199")

    chosen = [small_picked, large_picked[0], large_picked[1]]
    mats = draw_materials(random.Random(20262), 3)
    out = []
    for (_, cfg), m in zip(chosen, mats):
        cfg["materials"] = m
        out.append((cfg, inspect_building(cfg)))
    return out


def main() -> None:
    BLDG_OUT.mkdir(parents=True, exist_ok=True)
    SCEN_OUT.mkdir(parents=True, exist_ok=True)

    # Sub-suite A: default_gen (3 buildings, seeds 2000, 2002, 2005)
    def_seeds = [2000, 2002, 2005]
    def_mats = draw_materials(random.Random(20261), 3)
    def_buildings = []
    for seed, m in zip(def_seeds, def_mats):
        cfg = build_config(seed, f"bldg_def_{seed}", "composite", m)
        check_zone_floor_areas(scenario_config_from_dict(cfg))
        def_buildings.append((cfg, inspect_building(cfg)))

    # Sub-suite B: shipped_scale (3 buildings)
    shp_buildings = select_shipped_scale_buildings()

    all_buildings = [
        ("default_gen", cfg, stats) for cfg, stats in def_buildings
    ] + [
        ("shipped_scale", cfg, stats) for cfg, stats in shp_buildings
    ]

    weather_pairs = [
        # default_gen
        [("fairbanks_1", "cold"), ("phoenix_5", "hot")],
        [("minneapolis_1", "cold"), ("singapore_4", "hot")],
        [("denver_1", "cold"), ("atlanta_5", "hot")],
        # shipped_scale
        [("fairbanks_8", "cold"), ("phoenix_6", "hot")],
        [("minneapolis_8", "cold"), ("denver_5", "hot")],
        [("atlanta_1", "cold"), ("minneapolis_5", "hot")],
    ]

    manifest_entries = []
    for (suite, cfg, stats), wpair in zip(all_buildings, weather_pairs):
        bname = cfg["name"]
        yaml_path = BLDG_OUT / f"{bname}.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

        fp = cfg["floor_plan"]
        print(
            f"[{suite:13s}] {bname:14s}: {fp['width']}x{fp['height']} F={fp['num_floors']} "
            f"V={stats['n_zones']:2d} K={stats['n_ahus']:2d} "
            f"area=[{stats['min_area_m2']:.0f},{stats['max_area_m2']:.0f}]m2 "
            f"occ={stats['occ_per_zone']} U={stats['facade_u']:.2f} C={stats['envelope_c_mj']:.2f}",
            flush=True,
        )

        for weather, regime in wpair:
            w_yaml = KIT / "smart_buildings" / "weather" / f"{weather}.yaml"
            sc_cfg = load_scenario_from_parts(
                str(yaml_path), str(w_yaml), output_base_dir=str(SCEN_OUT)
            )
            res = generate_scenario_from_config(sc_cfg)
            gin_path = Path(res["output_dir"]) / "config.gin"
            normalize_paths_in_gin(gin_path)
            manifest_entries.append(
                {
                    "scenario": f"{bname}/{weather}",
                    "building": bname,
                    "weather": weather,
                    "suite": suite,
                    "regime": regime,
                    "gin": str(gin_path),
                    **stats,
                    "width": int(fp["width"]),
                    "height": int(fp["height"]),
                    "num_floors": int(fp["num_floors"]),
                }
            )
            print(f"  -> {bname}/{weather} ({regime}) : {gin_path}", flush=True)

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump({"scenarios": manifest_entries}, f, indent=2)
    print(f"\nWrote {len(manifest_entries)} scenarios to {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    main()
