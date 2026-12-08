"""Generate 5-day training slices and held-out splits for PPO.

Why slices
----------
A 30-day episode costs 4.6-24.5 min of CPU depending on building size, and most
of that time the building is unoccupied, where the comfort term is identically
zero and the gradient carries almost no information. Training on 5-day windows
cuts the environment cost ~6x and, more importantly, lets you cover many more
seasons per unit of compute.

Why this is not a shortcut on the metric
----------------------------------------
Evaluation is untouched. The leaderboard metric is still the mean over the
official 30 scenarios at 8640 steps (`tools/run_parallel.py --steps 8640`,
scored by `score_leaderboard.py`). Slices only change what you *train* on.

Held-out splits
---------------
    train             buildings 1,2,4,5,7  x atlanta/denver/fairbanks/phoenix/singapore
    holdout_building  building_train_8     x the same 5 stations      (unseen building)
    holdout_climate   buildings 1,2,4,5,7  x minneapolis             (unseen climate)
    eval              the official 30 scenarios, 30 days, unchanged

`minneapolis` ships as 8 complete strips but appears in none of the 30 shipped
scenarios, which makes it the natural unseen-climate probe; the organisers
evaluated on 5 stations that do not appear in training at all, so this split
mimics the real test condition.

Usage
-----
    python tools/make_scenarios.py --split train --days 5 --windows 4
    python tools/make_scenarios.py --split holdout_building --days 5 --windows 4
    python tools/make_scenarios.py --split holdout_climate --days 5 --windows 2
    python tools/make_scenarios.py --split all --dry-run

Writes to ``$SMARTB_TRAIN_DATA/<split>/<building>__<station>__doy<NNN>/`` and a
manifest.json per split listing every slice.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

_ROOT = Path(os.environ.get("SMARTB_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(_ROOT))

from tools.paths import KIT, TRAIN_DATA  # noqa: E402

OUT_ROOT = TRAIN_DATA

# One representative preset per station; only the CSV + convection coefficient
# are taken from it, the start timestamp is replaced.
STATIONS = {
    "atlanta": "atlanta_1",
    "denver": "denver_1",
    "fairbanks": "fairbanks_1",
    "phoenix": "phoenix_1",
    "singapore": "singapore_1",
    "minneapolis": "minneapolis_1",
}

TRAIN_BUILDINGS = ["building_train_1", "building_train_2", "building_train_4",
                   "building_train_5", "building_train_7"]
HOLDOUT_BUILDING = ["building_train_8"]
TRAIN_STATIONS = ["atlanta", "denver", "fairbanks", "phoenix", "singapore"]
HOLDOUT_STATION = "minneapolis"

YEAR_DAYS = 365


def split_spec(split: str) -> tuple[list[str], list[str]]:
    """(buildings, stations) for a split name."""
    if split == "train":
        return TRAIN_BUILDINGS, TRAIN_STATIONS
    if split == "holdout_building":
        return HOLDOUT_BUILDING, TRAIN_STATIONS
    if split == "holdout_climate":
        return TRAIN_BUILDINGS, [HOLDOUT_STATION]
    raise ValueError(f"unknown split: {split}")


def window_starts(days: int, windows: int, seed: int) -> list[int]:
    """Stratified day-of-year starts, so every slice set covers all seasons.

    Evenly spaced across the usable year with a deterministic jitter, so the
    slices are not all aligned to the same calendar day across stations.
    """
    import random

    rng = random.Random(seed)
    latest = YEAR_DAYS - days - 1  # keep the whole window inside 2023
    span = max(latest - 1, 1)
    starts = []
    step = span / windows
    for i in range(windows):
        base = 1 + int(i * step)
        jitter = int(rng.uniform(-0.3, 0.3) * step)
        doy = min(max(1, base + jitter), latest)
        starts.append(doy)
    return sorted(set(starts))


def normalize_paths_in_gin(gin_path: Path) -> int:
    """Rewrite Windows backslashes in the generated config paths to '/'.

    The generator interpolates absolute paths into quoted gin strings, and gin
    parses those as escaped strings: 'D:\\...\\building_train_4\\...' turns the
    '\\b' and '\\f' into a backspace and a form feed, so the scenario fails to
    load with a path like 'D:\\...\\train\\x08uilding_train_4\\x0cloor_plan.npy'.
    Forward slashes avoid every escape while remaining valid on Windows.
    Returns the number of lines rewritten.
    """
    import re

    keys = ("floor_plan_filepath", "zone_map_filepath", "metrics_path",
            "weather_csv_path")
    pattern = re.compile(
        r"^(?P<indent>\s*)(?P<key>" + "|".join(keys) + r")(?P<eq>\s*=\s*)"
        r"(?P<q>[\"'])(?P<val>.*?)(?P=q)\s*$"
    )
    text = gin_path.read_text(encoding="utf-8")
    changed = 0

    def repl(m):
        nonlocal changed
        val = m.group("val")
        if "\\" in val:
            changed += 1
            val = val.replace("\\", "/")
        q = m.group("q")
        return f"{m.group('indent')}{m.group('key')}{m.group('eq')}{q}{val}{q}"

    new_text = "\n".join(
        pattern.sub(repl, line) if pattern.match(line) else line
        for line in text.split("\n")
    )
    if changed:
        gin_path.write_text(new_text, encoding="utf-8")
    return changed


def make_one(building: str, station: str, doy: int, days: int, out_base: Path,
             kwh_label: str, building_yaml: Path | None = None) -> dict:
    """Generate one scenario through the official generator."""
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config,
        load_scenario_from_parts,
    )

    if building_yaml is None:
        building_yaml = KIT / "smart_buildings" / "buildings" / f"{building}.yaml"
    station_preset = STATIONS[station]

    cfg = load_scenario_from_parts(
        str(building_yaml), station_preset, output_base_dir=str(out_base)
    )
    # Keep the station's CSV and convection coefficient; move the window.
    start = dt.datetime(2023, 1, 1, 6, 0) + dt.timedelta(days=doy - 1)
    cfg.weather.start_timestamp = start.strftime("%Y-%m-%d %H:%M")
    cfg.simulation.num_days_in_episode = days
    cfg.name = kwh_label
    result = generate_scenario_from_config(cfg)

    gin_path = Path(result["output_dir"]) / "config.gin"
    normalize_paths_in_gin(gin_path)
    return {
        "slice": kwh_label,
        "building": building,
        "station": station,
        "start": cfg.weather.start_timestamp,
        "days": days,
        "gin": str(gin_path),
        "dir": str(result["output_dir"]),
    }


def generate_procedural_buildings(count: int, start_seed: int, out_dir: Path) -> list[tuple[str, Path]]:
    """Generate ``count`` valid procedural buildings, skipping <20 m^2 sliver seeds."""
    import random
    from smart_buildings.run_floor_generator import build_config, save_config
    from smart_buildings.smart_control.utils.materials import draw_materials
    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas,
        scenario_config_from_dict,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(start_seed) + 99991)
    mats_pool = draw_materials(rng, max(count * 3, 12))
    results: list[tuple[str, Path]] = []
    seed = int(start_seed)
    idx = 0
    while len(results) < count and idx < count * 5:
        mats = mats_pool[idx % len(mats_pool)]
        bname = f"building_proc_{seed:04d}"
        cfg = build_config(seed, bname, "composite", mats)
        try:
            check_zone_floor_areas(scenario_config_from_dict(cfg))
        except ValueError as err:
            print(f"    skipped procedural seed {seed}: {err}")
            seed += 1
            idx += 1
            continue
        save_config(cfg, out_dir, save_pdf=False, show=False)
        yaml_path = out_dir / f"{bname}.yaml"
        results.append((bname, yaml_path))
        seed += 1
        idx += 1
    return results


def _try_gen_proc_building(args_tuple):
    """Worker: validate and save one size-aligned procedural building YAML."""
    seed, is_large, mats, yaml_dir_str = args_tuple
    prev_cwd = os.getcwd()
    os.chdir(KIT)
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    try:
        from smart_buildings.run_floor_generator import save_config
        from smart_buildings.smart_control.utils.config_generator import generate_config
        from smart_buildings.smart_control.utils.scenario_generator import (
            check_zone_floor_areas,
            scenario_config_from_dict,
        )

        bname = f"building_proc_{seed:04d}"
        ranges = (
            dict(
                width=(430, 540), height=(280, 360), num_floors=(2, 3),
                min_room_size=(30, 50), room_size_span=(11, 16),
                shape_ratio=(0.28, 0.40), composite_coverage=(0.65, 0.85),
                composite_style="architectural", num_ahus=(3, 7), occupants_per_zone=(1, 2),
            )
            if is_large
            else dict(
                width=(310, 450), height=(190, 310), num_floors=(2, 3),
                min_room_size=(27, 45), room_size_span=(11, 16),
                shape_ratio=(0.28, 0.40), composite_coverage=(0.65, 0.85),
                composite_style="architectural", num_ahus=(3, 7), occupants_per_zone=(1, 2),
            )
        )
        cfg = generate_config(name=bname, seed=seed, building_shape="composite", **ranges)
        cfg["materials"] = mats
        fp = cfg["floor_plan"]
        if fp["width"] * fp["height"] * fp["num_floors"] > 480_000:
            return None
        try:
            check_zone_floor_areas(scenario_config_from_dict(cfg))
        except ValueError:
            return None
        yaml_dir = Path(yaml_dir_str)
        save_config(cfg, yaml_dir, save_pdf=False, show=False)
        return (seed, bname, str(yaml_dir / f"{bname}.yaml"))
    finally:
        os.chdir(prev_cwd)


def _make_slices_for_building(args_tuple):
    """Worker: generate scenario slices for one validated procedural building."""
    bname, yaml_path_str, pairs, days, out_dir_str = args_tuple
    prev_cwd = os.getcwd()
    os.chdir(KIT)
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    try:
        out_dir = Path(out_dir_str)
        ypath = Path(yaml_path_str)
        gins: list[str] = []
        for station, doy in pairs:
            label = f"{bname}__{station}__doy{doy:03d}"
            rec = make_one(bname, station, doy, days, out_dir, label, building_yaml=ypath)
            gins.append(str(rec["gin"]))
        return gins
    finally:
        os.chdir(prev_cwd)


def generate_rolling_batch(
    n_slices: int,
    start_seed: int,
    out_dir: Path,
    days: int = 5,
    stations: list[str] | None = None,
    rng_seed: int = 0,
    slices_per_building: int = 2,
    max_workers: int = 8,
) -> tuple[list[Path], int]:
    """Generate ``n_slices`` fresh size-aligned procedural slices in parallel."""
    import random
    import shutil
    from concurrent.futures import ProcessPoolExecutor

    prev_cwd = os.getcwd()
    os.chdir(KIT)
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    try:
        from smart_buildings.smart_control.utils.materials import draw_materials

        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        yaml_dir = out_dir / "_yamls"
        yaml_dir.mkdir(parents=True, exist_ok=True)

        spb = max(1, int(slices_per_building))
        n_buildings = max(1, (n_slices + spb - 1) // spb)

        st_pool = list(stations) if stations is not None else list(TRAIN_STATIONS)
        rng = random.Random(int(rng_seed))
        total_slots = n_buildings * spb
        st_list = [st_pool[i % len(st_pool)] for i in range(total_slots)]
        rng.shuffle(st_list)
        # Ensure distinct climates within each building's slice pair when possible
        for b in range(n_buildings):
            if spb == 2 and len(st_pool) > 1 and st_list[2 * b] == st_list[2 * b + 1]:
                alt = [s for s in st_pool if s != st_list[2 * b]]
                st_list[2 * b + 1] = rng.choice(alt)

        doys = window_starts(days, max(total_slots, 1), rng_seed)
        while len(doys) < total_slots:
            doys.append(rng.randint(1, YEAR_DAYS - days - 1))
        doy_list = doys[:total_slots]
        rng.shuffle(doy_list)

        mats_rng = random.Random(int(start_seed) + 77773)
        mats_pool = draw_materials(mats_rng, max(n_buildings * 4, 16))

        pool_workers = max(1, min(int(max_workers), max(n_buildings * 2, 4)))
        winners: list[tuple[int, str, str]] = []
        seed = int(start_seed)
        idx = 0
        with ProcessPoolExecutor(max_workers=pool_workers) as ex:
            while len(winners) < n_buildings and idx < n_buildings * 8:
                need = n_buildings - len(winners)
                wave_n = max(need * 2, pool_workers)
                tasks = []
                for _ in range(wave_n):
                    is_large = (idx % 5) == 4  # 80% standard, 20% medium-large
                    mats = mats_pool[idx % len(mats_pool)]
                    tasks.append((seed, is_large, mats, str(yaml_dir)))
                    seed += 1
                    idx += 1
                results = list(ex.map(_try_gen_proc_building, tasks))
                for r in results:
                    if r is not None:
                        winners.append(r)
                        if len(winners) >= n_buildings:
                            break

            slice_tasks = []
            for bi, (_, bname, ypath_str) in enumerate(winners[:n_buildings]):
                pairs = [
                    (st_list[bi * spb + k], doy_list[bi * spb + k])
                    for k in range(spb)
                ]
                slice_tasks.append((bname, ypath_str, pairs, days, str(out_dir)))

            gin_paths: list[Path] = []
            for gins in ex.map(_make_slices_for_building, slice_tasks):
                gin_paths.extend(Path(g) for g in gins)

        return gin_paths[:n_slices], seed
    finally:
        os.chdir(prev_cwd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True,
                    choices=["train", "holdout_building", "holdout_climate",
                             "procedural", "train_proc", "all"])
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--windows", type=int, default=4,
                    help="How many season windows per (building, station) pair.")
    ap.add_argument("--procedural", type=int, default=8,
                    help="Number of procedural buildings for procedural/train_proc.")
    ap.add_argument("--proc-start-seed", type=int, default=1000,
                    help="Starting seed for procedural floor generation.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    os.chdir(KIT)
    sys.path.insert(0, str(KIT))

    if a.split == "all":
        splits = ["train", "holdout_building", "holdout_climate"]
    elif a.split == "train_proc":
        splits = ["train", "procedural"]
    else:
        splits = [a.split]

    total = 0
    proc_manifest: list[dict] = []
    for split in splits:
        if split == "procedural":
            _, stations = split_spec("train")
            out_base = OUT_ROOT / "procedural"
            starts = window_starts(a.days, a.windows, a.seed)
            manifest = []
            if a.dry_run:
                bnames = [f"building_proc_{a.proc_start_seed + i:04d}" for i in range(a.procedural)]
                print(f"\n=== procedural (dry): {len(bnames)} buildings x {len(stations)} stations x {len(starts)} windows ===")
                total += len(bnames) * len(stations) * len(starts)
                continue
            proc_yamls = generate_procedural_buildings(
                a.procedural, a.proc_start_seed, OUT_ROOT / "procedural_buildings"
            )
            print(f"\n=== procedural: {len(proc_yamls)} buildings x {len(stations)} stations "
                  f"x {len(starts)} windows ({a.days} days each) ===")
            for bname, ypath in proc_yamls:
                for station in stations:
                    for doy in starts:
                        label = f"{bname}__{station}__doy{doy:03d}"
                        rec = make_one(bname, station, doy, a.days, out_base, label, building_yaml=ypath)
                        manifest.append(rec)
                        print(f"    {label}")
                        total += 1
            out_base.mkdir(parents=True, exist_ok=True)
            (out_base / "manifest.json").write_text(
                json.dumps({"split": "procedural", "days": a.days, "seed": a.seed,
                            "buildings": [b for b, _ in proc_yamls], "stations": stations,
                            "window_starts_doy": starts, "slices": manifest}, indent=2)
            )
            proc_manifest = manifest
            print(f"    manifest -> {out_base / 'manifest.json'}")
            continue

        buildings, stations = split_spec(split)
        out_base = OUT_ROOT / split
        starts = window_starts(a.days, a.windows, a.seed)
        manifest = []
        print(f"\n=== {split}: {len(buildings)} buildings x {len(stations)} stations "
              f"x {len(starts)} windows = {len(buildings)*len(stations)*len(starts)} slices "
              f"({a.days} days each) ===")
        print(f"    window starts (day-of-year): {starts}")
        for building in buildings:
            for station in stations:
                for doy in starts:
                    label = f"{building}__{station}__doy{doy:03d}"
                    if a.dry_run:
                        print(f"    (dry) {label}")
                    else:
                        rec = make_one(building, station, doy, a.days, out_base, label)
                        manifest.append(rec)
                        print(f"    {label}")
                    total += 1
        if not a.dry_run:
            out_base.mkdir(parents=True, exist_ok=True)
            (out_base / "manifest.json").write_text(
                json.dumps({"split": split, "days": a.days, "seed": a.seed,
                            "buildings": buildings, "stations": stations,
                            "window_starts_doy": starts, "slices": manifest}, indent=2)
            )
            print(f"    manifest -> {out_base / 'manifest.json'}")

    if a.split == "train_proc" and not a.dry_run:
        train_man = json.loads((OUT_ROOT / "train" / "manifest.json").read_text())
        comb = OUT_ROOT / "train_proc"
        comb.mkdir(parents=True, exist_ok=True)
        merged_slices = list(train_man["slices"]) + list(proc_manifest)
        (comb / "manifest.json").write_text(
            json.dumps({"split": "train_proc", "days": a.days, "seed": a.seed,
                        "slices": merged_slices}, indent=2)
        )
        print(f"    combined manifest -> {comb / 'manifest.json'} ({len(merged_slices)} slices)")

    print(f"\n{'would generate' if a.dry_run else 'generated'} {total} scenario(s) "
          f"under {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
