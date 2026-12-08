"""Record a controller's full state trajectory into JSON for the zone viewer.

Not just temperature: every channel the controller actually sees -- zone damper
and reheat positions, supply flow setpoints, AHU supply temperature / static
pressure / flow / recirculation / run state, supply water temperature, pump
differential pressure -- plus occupancy, outdoor air and the three reward terms.

    python tools/record_trajectory.py --slice building_train_1__minneapolis__doy037 \
        --policy pid_water --steps 1440 --out logs/traj.json

Sampling happens AFTER each transition, so index t of every channel describes the
same instant.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(os.environ.get("SMARTB_ROOT")
             or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(_ROOT))

from tools.paths import KIT  # noqa: E402

ZONE_KEYS = ("temp", "heat", "cool", "damper", "reheat", "flow")
AHU_KEYS = ("temp", "temp_sp", "sp", "sp_sp", "flow", "recirc", "req", "run", "oat")
PLANT_KEYS = ("water", "water_sp", "dp", "dp_sp", "run", "heat_req")


def _run_one(gin: Path, policy: str, steps: int) -> dict:
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))
    import numpy as np

    from smart_buildings.baselines.all_off import AllOffPolicy
    from smart_buildings.baselines.fixed_setpoint import FixedSetpointPolicy
    from smart_buildings.baselines.pid import PIDPolicy
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from smart_buildings.evaluate import (create_building_meta_data,
                                          load_hybrid_environment, validate_action)
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    from tools.features import FeatureSpec

    gin = Path(gin).resolve()
    env = load_hybrid_environment(gin)
    env.metrics_path = None
    meta = create_building_meta_data(env, gin.parent)
    spec = env.action_spec()
    pol = {"pid_water": PIDWaterResetPolicy, "pid": PIDPolicy,
           "fixed_setpoint": FixedSetpointPolicy, "all_off": AllOffPolicy}[policy](meta, None)

    fs = FeatureSpec(meta)
    band_ref = 2.0
    try:
        band_ref = float(env.reward_function._productivity_deviation_ref)  # noqa: SLF001
    except Exception:  # noqa: BLE001
        pass

    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    tracker.reset()
    obs = tracker.last_obs

    zone = {k: [] for k in ZONE_KEYS}
    ahu = {k: [] for k in AHU_KEYS}
    plant = {k: [] for k in PLANT_KEYS}
    occ, outside, rewards, comps, stamps = [], [], [], [], []

    for _ in range(steps):
        act = validate_action(pol.get_action(obs), spec)
        obs, r, term, trunc, _ = tracker.step(act)

        ch = fs.sample(obs)
        for k in ZONE_KEYS:
            zone[k].append(np.round(ch["zone"][k], 3).tolist())
        for k in AHU_KEYS:
            ahu[k].append(np.round(ch["ahu"][k], 3).tolist())
        for k in PLANT_KEYS:
            plant[k].append(round(float(ch["plant"][k]), 3))

        oc = tracker.reward_components[-1] if tracker.reward_components else {}
        occ.append(round(float(oc.get("total_occupancy", 0.0)), 2))
        outside.append(round(float((tracker.ahu_log or [{}])[-1].get("outside_air", 0.0)), 2))
        rewards.append(round(float(r), 6))
        comps.append({
            "c": round(float(oc.get("normalized_productivity_regret", 0.0)), 6),
            "e": round(float(oc.get("normalized_energy_cost", 0.0)), 6),
            "k": round(float(oc.get("normalized_carbon_emission", 0.0)), 6),
        })
        stamps.append(str(tracker.timestamps[-1]))
        if term or trunc:
            break

    return {
        "policy": policy, "band_ref": band_ref, "steps": len(stamps),
        "n_zones": fs.n_zones, "n_ahus": fs.n_ahus,
        "zone_ids": list(fs.zone_ids), "ahu_ids": list(fs.ahu_ids),
        "timestamps": stamps,
        "zone": zone, "ahu": ahu, "plant": plant,
        "occ": occ, "outside": outside, "reward": rewards, "comp": comps,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", required=True, help="slice directory name or gin path")
    ap.add_argument("--policy", nargs="+", default=["pid_water"],
                    choices=["pid_water", "pid", "fixed_setpoint", "all_off"])
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--out", default=str(_ROOT / "logs" / "trajectory.json"))
    a = ap.parse_args(argv)

    gin = Path(a.slice)
    if not gin.is_file():
        hits = (sorted(_ROOT.glob(f"train_data/*/{a.slice}/config.gin"))
                or sorted(KIT.glob(f"smart_buildings/training_scenarios/*/{a.slice}/config.gin")))
        if not hits:
            sys.exit(f"slice not found: {a.slice}")
        gin = hits[0]
    print(f"slice   : {gin}")
    print(f"policies: {a.policy}")

    series, meta_extra = {}, None
    for p in a.policy:
        d = _run_one(gin, p, a.steps)
        series[p] = {k: d[k] for k in
                     ("zone", "ahu", "plant", "occ", "outside", "reward", "comp")}
        if meta_extra is None:
            meta_extra = d
        tot = {k: sum(x[k] for x in d["comp"]) for k in ("c", "e", "k")}
        print(f"  {p:<15} V={d['n_zones']:<3} K={d['n_ahus']:<2} steps={d['steps']:<5} "
              f"score={abs(sum(d['reward']))/max(d['steps'],1):.5f}  "
              f"comfort={0.6*tot['c']:.1f} energy={-0.2*tot['e']:.1f} "
              f"carbon={-0.2*tot['k']:.1f}")

    payload = {
        "meta": {
            "slice": gin.parent.name,
            "steps": meta_extra["steps"],
            "n_zones": meta_extra["n_zones"],
            "n_ahus": meta_extra["n_ahus"],
            "zone_ids": meta_extra["zone_ids"],
            "ahu_ids": meta_extra["ahu_ids"],
            "timestamps": meta_extra["timestamps"],
            "band_ref": meta_extra["band_ref"],
        },
        "series": series,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"\nwrote {out}  ({out.stat().st_size/1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
