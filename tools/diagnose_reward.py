"""Where is the reward actually coming from, and is exploration self-defeating?

Two questions, both answered by measurement rather than by rewriting the reward:

**A. Which term can a controller still win?**
The per-step reward is ``0.6*Np - 0.2*Ne - 0.2*Nc`` where ``Np <= 0`` is the
occupancy-weighted comfort shortfall and ``Ne``/``Nc`` are normalised energy cost
and carbon. Running the rule base and reading the three terms apart says exactly
how much of its score is comfort loss (fixable by controlling better) versus
energy (fixable by using less). If comfort is already near zero, no amount of
better control wins anything, and the reward is not the problem.

**B. Does perturbing the base action help or hurt?**
The residual policy perturbs *every* continuous command every step. If return
degrades steeply with action noise, then exploration is harmful everywhere and
PPO will correctly learn to shrink the residual to zero -- which is exactly the
flat curve the 600k-step run produced. That would make the reward fine and the
exploration scheme wrong.

    python tools/diagnose_reward.py --slices 4
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(os.environ.get("SMARTB_ROOT")
             or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(_ROOT))

from tools.paths import KIT  # noqa: E402

VARIANTS = ["pid_water", "pid", "fixed_setpoint", "all_off",
            "noise_0.05", "noise_0.15", "noise_0.30", "noise_0.60"]


def _task(task: dict) -> dict:
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))
    import numpy as np

    from smart_buildings.baselines.all_off import AllOffPolicy
    from smart_buildings.baselines.fixed_setpoint import FixedSetpointPolicy
    from smart_buildings.baselines.pid import PIDPolicy
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

    class NoisyBase:
        """The rule base plus Gaussian noise on every continuous command."""

        def __init__(self, base, sigma, seed):
            self.base, self.sigma = base, sigma
            self.rng = np.random.default_rng(seed)

        def get_action(self, obs):
            a = self.base.get_action(obs)
            c = np.asarray(a["continuous_action"], dtype=np.float64)
            c = np.clip(c + self.sigma * self.rng.standard_normal(c.shape), -1.0, 1.0)
            return {"continuous_action": c.astype(np.float32),
                    "discrete_action": np.asarray(a["discrete_action"], dtype=np.int32)}

    gin = Path(task["gin"])
    env = load_hybrid_environment(gin)
    env.metrics_path = None
    meta = create_building_meta_data(env, gin.parent)
    spec = env.action_spec()

    v = task["variant"]
    if v.startswith("noise_"):
        base = PIDWaterResetPolicy(meta, None)
        pol = NoisyBase(base, float(v.split("_")[1]), hash((task["gin"], v)) & 0xFFFF)
    elif v == "pid_water":
        pol = PIDWaterResetPolicy(meta, None)
    elif v == "pid":
        pol = PIDPolicy(meta, None)
    elif v == "fixed_setpoint":
        pol = FixedSetpointPolicy(meta, None)
    elif v == "all_off":
        pol = AllOffPolicy(meta, None)
    else:
        raise ValueError(v)

    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    tracker.reset()
    obs = tracker.last_obs
    for _ in range(int(task["steps"])):
        act = validate_action(pol.get_action(obs), spec)
        obs, _r, term, trunc, _ = tracker.step(act)
        if term or trunc:
            break

    rc = tracker.reward_components or []
    occ = tracker.occupancy or [0.0]
    return {
        "slice": task["slice"],
        "variant": v,
        "steps": len(tracker.rewards),
        "total_reward": float(np.sum(tracker.rewards)),
        "score": abs(float(np.sum(tracker.rewards))) / max(len(tracker.rewards), 1),
        "comfort_term": 0.6 * float(np.sum([r.get("normalized_productivity_regret", 0) for r in rc])),
        "energy_term": -0.2 * float(np.sum([r.get("normalized_energy_cost", 0) for r in rc])),
        "carbon_term": -0.2 * float(np.sum([r.get("normalized_carbon_emission", 0) for r in rc])),
        "avg_occupancy": float(np.mean(occ)),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slices", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args(argv)

    from tools.subproc_env import load_slices, select_stratified_slices

    pool = []
    for split in ("holdout_building", "holdout_climate"):
        pool += select_stratified_slices(load_slices(split), max(a.slices // 2, 1))
    print(f"diagnosing on {len(pool)} slices:")
    for p in pool:
        print(f"  {p.parent.name}")

    tasks = [{"gin": str(g), "slice": g.parent.name, "variant": v, "steps": a.steps}
             for g in pool for v in VARIANTS]
    print(f"\n{len(tasks)} rollouts x {a.steps} steps, {a.jobs} workers\n", flush=True)

    rows, done = [], 0
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(_task, t): t for t in tasks}
        for f in as_completed(futs):
            done += 1
            t = futs[f]
            try:
                rows.append(f.result())
                print(f"[{done:>2}/{len(tasks)}] {t['slice']:<34} {t['variant']:<15} ok",
                      flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[{done:>2}/{len(tasks)}] {t['slice']:<34} {t['variant']:<15} "
                      f"FAILED {type(exc).__name__}: {exc}", flush=True)

    import numpy as np

    print("\n=== per-variant averages across slices (30-day scales differ; 5-day here) ===")
    print(f"{'variant':<15}{'n':>3}{'score':>9}{'comfort':>11}{'energy':>11}"
          f"{'carbon':>10}{'occ':>7}")
    agg = {}
    for v in VARIANTS:
        sel = [r for r in rows if r["variant"] == v]
        if not sel:
            continue
        agg[v] = {k: float(np.mean([r[k] for r in sel])) for k in
                  ("score", "comfort_term", "energy_term", "carbon_term", "avg_occupancy")}
        g = agg[v]
        print(f"{v:<15}{len(sel):>3}{g['score']:>9.5f}{g['comfort_term']:>11.2f}"
              f"{g['energy_term']:>11.2f}{g['carbon_term']:>10.2f}{g['avg_occupancy']:>7.2f}")

    b = agg.get("pid_water")
    if b:
        print("\n=== how the rule base's return splits ===")
        tot = b["comfort_term"] + b["energy_term"] + b["carbon_term"]
        for k, label in (("comfort_term", "comfort loss"), ("energy_term", "energy cost"),
                         ("carbon_term", "carbon")):
            share = 100 * b[k] / tot if tot else 0.0
            print(f"  {label:<14}{b[k]:>10.2f}  ({share:5.1f}% of the return)")

        print("\n  ceiling if comfort were perfect and energy/carbon unchanged:")
        ceil_score = abs(b["energy_term"] + b["carbon_term"]) / abs(b["score"]) * b["score"]
        print(f"    score {b['score']:.5f} -> {abs(b['energy_term'] + b['carbon_term'])/(a.steps):.5f}"
              f"  ({b['score']/max(abs(b['energy_term']+b['carbon_term'])/(a.steps),1e-9):.2f}x better)")
        print("    (that is the absolute floor for THIS controller's energy use;"
              " a better controller also cuts energy)")

    print("\n=== does action noise help or hurt? (base = pid_water) ===")
    if "pid_water" in agg:
        base_score = agg["pid_water"]["score"]
        for v in ("noise_0.05", "noise_0.15", "noise_0.30", "noise_0.60"):
            if v in agg:
                d = agg[v]["score"] - base_score
                print(f"  {v:<13} score {agg[v]['score']:.5f}  "
                      f"delta {d:+.5f}  ({100*d/base_score:+.1f}%)"
                      f"  {'WORSE' if d > 0 else 'better'}")
        print("  If every noise level is worse, exploration in this action space is"
              " self-defeating:\n  PPO will shrink the residual to zero and the curve"
              " goes flat, exactly as observed.")

    out = _ROOT / "logs" / "diagnose_reward.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    import json

    out.write_text(json.dumps({"rows": rows, "aggregate": agg}, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
