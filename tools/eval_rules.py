"""Test whether a small hand-written rule beats the rule base.

The visualisation showed the base policy running with reheat valves at 100% while
zones sat ~2-4 K BELOW their heating setpoint. Saturated reheat cannot be fixed by
asking for more reheat, so the lever has to be upstream: the supply water
temperature setpoint, which `PIDWaterResetPolicy` deliberately resets downward.

Variants:

============  ==========================================================
pid_water     the base, unmodified
water_max     pin the supply water temperature setpoint action to +1
water_boost   pin it to +1 only while some zone is >0.5 K below its
              heating setpoint, otherwise leave the base alone
boost_temp    water_boost plus the AHU supply air temperature setpoint
              pinned to +1 under the same trigger
============  ==========================================================

    python tools/eval_rules.py --slices 4 --jobs 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(os.environ.get("SMARTB_ROOT")
             or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(_ROOT))

from tools.paths import KIT  # noqa: E402

VARIANTS = ["pid_water", "water_max", "water_boost", "boost_temp", "boost_cold",
            "smart_rule_base", "smart_rule", "smart_mpc"]


def _build(policy: str, meta, fs):
    if policy == "smart_mpc":
        from tools.smart_mpc import SmartMPCPolicy

        return SmartMPCPolicy(meta, None)
    if policy in ("smart_rule", "smart_rule_base"):
        from tools.rules import SmartRulePolicy

        return SmartRulePolicy(meta, None, use_mpc=(policy == "smart_rule"))

    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

    base = PIDWaterResetPolicy(meta, None)
    water_idx = list(meta["water_indices"])
    temp_idx = list(meta["temp_indices"])

    class Rule:
        """Base policy with the supply water setpoint overridden."""

        def __init__(self) -> None:
            self.kind = policy

        def get_action(self, obs):
            a = base.get_action(obs)
            if self.kind == "pid_water":
                return a
            cont = a["continuous_action"].copy()
            if self.kind == "water_max":
                for i in water_idx:
                    cont[i] = 1.0
            else:
                band = fs.zone_band(obs)
                # worst shortfall below a zone's own heating setpoint
                short = float((band["heat"] - band["temp"]).max())
                trigger = short > 0.5
                if self.kind == "boost_cold":
                    # the boost only makes sense when it is actually cold outside;
                    # in a cooling-dominated climate it just wastes hot water
                    oat = float(fs.sample(obs)["ahu"]["oat"][0])
                    trigger = trigger and oat < 283.0
                if trigger:
                    for i in water_idx:
                        cont[i] = 1.0
                    if self.kind in ("boost_temp", "boost_cold"):
                        for i in temp_idx:
                            cont[i] = 1.0
            return {"continuous_action": cont.astype("float32"),
                    "discrete_action": a["discrete_action"]}

    return Rule()


def _task(task: dict) -> dict:
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))
    import numpy as np

    from smart_buildings.evaluate import (create_building_meta_data,
                                          load_hybrid_environment, validate_action)
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    from tools.features import FeatureSpec

    gin = Path(task["gin"])
    env = load_hybrid_environment(gin)
    env.metrics_path = None
    meta = create_building_meta_data(env, gin.parent)
    fs = FeatureSpec(meta)
    spec = env.action_spec()
    pol = _build(task["variant"], meta, fs)

    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    tracker.reset()
    obs = tracker.last_obs
    for _ in range(int(task["steps"])):
        obs, _r, term, trunc, _ = tracker.step(validate_action(pol.get_action(obs), spec))
        if term or trunc:
            break

    rc = tracker.reward_components or []
    n = max(len(tracker.rewards), 1)
    return {
        "slice": task["slice"], "variant": task["variant"], "steps": n,
        "score": abs(float(np.sum(tracker.rewards))) / n,
        "comfort": 0.6 * float(np.sum([r.get("normalized_productivity_regret", 0) for r in rc])),
        "energy": -0.2 * float(np.sum([r.get("normalized_energy_cost", 0) for r in rc])),
        "carbon": -0.2 * float(np.sum([r.get("normalized_carbon_emission", 0) for r in rc])),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slices", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--split", default="both",
                    choices=["both", "holdout_building", "holdout_climate"])
    a = ap.parse_args(argv)

    from tools.subproc_env import load_slices, select_stratified_slices

    pool = []
    splits = (("holdout_building", "holdout_climate") if a.split == "both"
              else (a.split,))
    per = max(a.slices // len(splits), 1)
    for split in splits:
        pool += select_stratified_slices(load_slices(split), per)
    print(f"{len(pool)} slices x {len(VARIANTS)} rules x {a.steps} steps\n")

    tasks = [{"gin": str(g), "slice": g.parent.name, "variant": v, "steps": a.steps}
             for g in pool for v in VARIANTS]
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(_task, t): t for t in tasks}
        for f in as_completed(futs):
            t = futs[f]
            try:
                rows.append(f.result())
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED {t['slice']} {t['variant']}: {type(exc).__name__}: {exc}")

    import numpy as np

    print(f"{'variant':<14}{'n':>3}{'score':>9}{'vs base':>10}"
          f"{'comfort':>10}{'energy':>9}{'carbon':>9}")
    base = None
    for v in VARIANTS:
        sel = [r for r in rows if r["variant"] == v]
        if not sel:
            continue
        g = {k: float(np.mean([r[k] for r in sel]))
             for k in ("score", "comfort", "energy", "carbon")}
        if v == "pid_water":
            base = g["score"]
        d = "" if base is None else f"{100*(g['score']-base)/base:+.1f}%"
        print(f"{v:<14}{len(sel):>3}{g['score']:>9.5f}{d:>10}"
              f"{g['comfort']:>10.2f}{g['energy']:>9.2f}{g['carbon']:>9.2f}")

    print("\nper slice:")
    for sl in sorted({r["slice"] for r in rows}):
        line = f"  {sl:<40}"
        for v in VARIANTS:
            hit = [r for r in rows if r["slice"] == sl and r["variant"] == v]
            line += f"{hit[0]['score']:>9.5f}" if hit else f"{'--':>9}"
        print(line + "   (" + "  ".join(v[:10] for v in VARIANTS) + ")")

    out = _ROOT / "logs" / "eval_rules.json"
    out.write_text(json.dumps({"rows": rows}, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
