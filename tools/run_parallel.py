"""Run scenario x policy rollouts in parallel processes, writing evaluate.py-compatible
results so `score_leaderboard.py` works unchanged.

Why this exists
---------------
A single 30-day episode costs ~0.048 s/step -> ~7 min. 4 baselines x 30 scenarios is
120 tasks = ~13.8 h sequentially on one core. This box has 8 physical cores.

Two independent changes, both validated to leave the numbers bit-identical:

1. Lean step loop: skip SimulationTracker (it re-queries the simulator through
   protobuf every step for charts we do not need when scoring). Validated by
   analysis/check_lean_equiv.py -- all six shipped policies reproduce a total
   reward with |diff| == 0.0.
2. Process-level fan-out: each (building, weather, policy) is fully independent,
   so it is embarrassingly parallel. Every child pins BLAS/OpenMP to one thread to
   avoid oversubscription.

The physics is untouched: no simulator source is modified, so scores stay
comparable with the official harness.

Usage
-----
    python tools/run_parallel.py --jobs 8                    # 4 baselines x 30 scenarios
    python tools/run_parallel.py --policies pid pid_water     # subset
    python tools/run_parallel.py --steps 8640 --score         # also print the metric
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(os.environ.get("SMARTB_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(_ROOT))

from tools.paths import KIT  # noqa: E402

BASELINES = ("bang_bang", "fixed_setpoint", "pid", "pid_water")


# --------------------------------------------------------------------------- #
# policy resolution
# --------------------------------------------------------------------------- #
#: rule bases that live in tools/rules.py rather than in the starter kit
CUSTOM_RULES = ("boost_cold", "smart_rule", "smart_mpc")
#: name under which a trained residual checkpoint is run and reported
RESIDUAL = "residual"


class _ResidualAdapter:
    """Gives a ResidualPolicy the ``get_action`` interface the runners expect."""

    def __init__(self, policy) -> None:
        self.policy = policy

    def get_action(self, obs):
        return self.policy.act(obs)[0]


def make_policy(name: str, meta, spec, policy_map, ckpt: str | None = None):
    """Build any runnable policy: starter-kit baseline, custom rule, or checkpoint."""
    if name in policy_map:
        return policy_map[name](meta, spec)
    from tools.rules import make_base

    if name in CUSTOM_RULES:
        return make_base(name, meta)
    if name == RESIDUAL:
        if not ckpt:
            raise ValueError("policy 'residual' needs --ckpt <checkpoint.pt>")
        import torch

        from tools.features import RunningNorm
        from tools.residual_policy import ResidualNets, ResidualPolicy

        torch.set_num_threads(1)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg") or {}
        probe = ResidualPolicy(meta, None, None)  # type: ignore[arg-type]
        fs = probe.fs
        nets = ResidualNets(
            fs.zone_dim, fs.ahu_dim, fs.plant_dim, fs.summary_dim,
            hidden=int(cfg.get("hidden", 128)),
            predict_summary=float(cfg.get("pred_coef", 0.0)) > 0.0,
            predict_zone_dynamics=float(cfg.get("zone_dyn_coef", 0.0)) > 0.0,
        )
        nets.load_state_dict(ck["nets"])
        nets.eval()
        obs_norm = None
        if ck.get("obs_norm") is not None:
            obs_norm = RunningNorm(ck["obs_norm"]["dims"])
            obs_norm.load_state_dict(ck["obs_norm"])
        return _ResidualAdapter(ResidualPolicy(
            meta, nets, make_base(cfg.get("base_policy", "pid_water"), meta),
            deterministic=True,
            mask_rule_channels=bool(cfg.get("mask_rule_channels", False)),
            zone_mode=str(cfg.get("zone_mode", "free")),
            obs_norm=obs_norm,
            freeze_discrete=bool(cfg.get("freeze_discrete", False))))
    raise ValueError(f"unknown policy {name!r}; choose from "
                     f"{sorted([*policy_map, *CUSTOM_RULES, RESIDUAL])}")


# --------------------------------------------------------------------------- #
# worker
# --------------------------------------------------------------------------- #
def _run_task(task: dict) -> dict:
    """Own process: load one scenario, run the lean loop, write summary.json."""
    # The scenario gin files reference data with paths relative to the kit root
    # (e.g. `weather_csv = 'csv/fairbanks.csv'`), so every child must resolve
    # them from there regardless of the driver's cwd.
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))
    import numpy as np  # noqa: F401  (import inside child, after env vars are set)

    from smart_buildings.evaluate import (
        POLICY_MAP,
        create_building_meta_data,
        get_policy_action,
        load_hybrid_environment,
        validate_action,
    )

    try:
        return _run_task_inner(task, POLICY_MAP, create_building_meta_data,
                               get_policy_action, load_hybrid_environment,
                               validate_action)
    except Exception as exc:  # noqa: BLE001 - always report, never lose the task
        import traceback

        return {
            "key": f"{task['building']}/{task['weather']}",
            "policy": task["policy"],
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
            "seconds": 0.0,
        }


def _run_task_inner(task, POLICY_MAP, create_building_meta_data, get_policy_action,
                    load_hybrid_environment, validate_action) -> dict:
    t_start = time.perf_counter()
    gin_path = Path(task["gin"])
    env = load_hybrid_environment(gin_path)
    env.metrics_path = None
    # Mirrors evaluate.py and the Kaggle gateway so every runner sees the same env.
    env._occupancy_normalization_constant = 125.0

    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = make_policy(task["policy"], meta, spec, POLICY_MAP, task.get("ckpt"))

    steps = int(task["steps"])
    obs, _info = env.reset()
    total_reward = 0.0
    n = 0
    for _ in range(steps):
        action = validate_action(get_policy_action(policy, obs), spec)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        n += 1
        if terminated or truncated:
            break

    elapsed = time.perf_counter() - t_start
    summary = {
        "policy": task["policy"],
        "total_reward": total_reward,
        "total_steps": n,
        "avg_reward": total_reward / n if n else 0.0,
        "seconds_per_step": elapsed / n if n else 0.0,
        "runner": "run_parallel.lean",
    }
    out_dir = Path(task["out"]) / task["building"] / task["weather"] / task["policy"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return {
        "key": f"{task['building']}/{task['weather']}",
        "policy": task["policy"],
        "total_reward": total_reward,
        "steps": n,
        "seconds": elapsed,
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def discover_scenarios(kit: Path) -> list[tuple[str, str]]:
    """The shipped 30 pairs, straight from training_set.yaml order."""
    scen_root = kit / "smart_buildings" / "training_scenarios"
    pairs = []
    for gin in sorted(scen_root.glob("building_*/*/config.gin")):
        pairs.append((gin.parent.parent.name, gin.parent.name))
    return pairs


def zone_count(kit: Path, building: str, weather: str) -> int:
    """Cheap proxy for cost: bigger buildings take longer. Used only for ordering."""
    import gin as _gin  # noqa: F401

    gin_path = kit / "smart_buildings" / "training_scenarios" / building / weather / "config.gin"
    text = gin_path.read_text(encoding="utf-8")
    total = 0
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("ahu_") and "_rooms" in line and "[" in line:
            total += line.count("room_")
    return total or 30


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(8, (os.cpu_count() or 4)))
    ap.add_argument("--policies", nargs="+", default=list(BASELINES))
    ap.add_argument("--buildings", nargs="+", default=None)
    ap.add_argument("--weathers", nargs="+", default=None)
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--out", default=str(KIT / "smart_buildings" / "results"))
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip tasks whose summary.json already has the requested step count "
                         "(makes a long sweep resumable after an interruption).")
    ap.add_argument("--score", action="store_true", help="print the leaderboard metric")
    ap.add_argument("--baselines-json", default=str(KIT / "baseline_returns.json"))
    ap.add_argument("--ckpt", default=None,
                    help="residual checkpoint, used by the policy named 'residual'")
    a = ap.parse_args(argv)

    if RESIDUAL in a.policies and not a.ckpt:
        ap.error("policy 'residual' needs --ckpt <checkpoint.pt>")

    scenarios = discover_scenarios(KIT)
    if a.buildings:
        scenarios = [s for s in scenarios if s[0] in set(a.buildings)]
    if a.weathers:
        scenarios = [s for s in scenarios if s[1] in set(a.weathers)]
    if not scenarios:
        print("no scenarios matched")
        return 1

    tasks = []
    skipped = 0
    out_root = str(Path(a.out).resolve())
    for building, weather in scenarios:
        gin = KIT / "smart_buildings" / "training_scenarios" / building / weather / "config.gin"
        for policy in a.policies:
            if a.skip_existing:
                done = Path(out_root) / building / weather / policy / "summary.json"
                if done.exists():
                    try:
                        if int(json.load(open(done))["total_steps"]) == a.steps:
                            skipped += 1
                            continue
                    except (OSError, KeyError, ValueError):
                        pass
            tasks.append({
                "building": building, "weather": weather, "policy": policy,
                "gin": str(gin), "steps": a.steps, "out": out_root, "ckpt": a.ckpt,
            })

    if not tasks:
        print(f"nothing to do: all {skipped} task(s) already complete")
        return 0
    if skipped:
        print(f"resuming: {skipped} task(s) already complete, {len(tasks)} to run")

    # Biggest buildings first: better load balance than finishing with a straggler.
    tasks.sort(key=lambda t: -zone_count(KIT, t["building"], t["weather"]))

    # Cost model fitted on measured data: a 30-day episode costs ~415 s of CPU on a
    # 39-zone building and ~1470 s on the 85-zone one, so the per-step cost is not
    # uniform across the shipped set. Estimate from zone count, not a flat 0.048.
    def est_seconds(building: str, weather: str) -> float:
        z = zone_count(KIT, building, weather)
        return a.steps * (0.012 + 0.00185 * z)

    total_cpu = sum(est_seconds(t["building"], t["weather"]) for t in tasks)
    print(f"tasks            : {len(tasks)}  ({len(scenarios)} scenarios x {len(a.policies)} policies)")
    print(f"steps per task   : {a.steps}")
    print(f"workers          : {a.jobs}")
    print(f"estimated cost   : {total_cpu/3600:.2f} CPU-hours  ->  "
          f"~{total_cpu/3600/max(a.jobs*0.7, 1):.1f} h wall at {a.jobs} workers", flush=True)

    t0 = time.perf_counter()
    results = []
    done = 0
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures = {pool.submit(_run_task, t): t for t in tasks}
        for fut in as_completed(futures):
            t = futures[fut]
            done += 1
            try:
                r = fut.result()
                if "error" in r:
                    print(f"[{done:>3}/{len(tasks)}] FAILED {r['key']} {r['policy']}: "
                          f"{r['error']}", flush=True)
                    continue
                results.append(r)
                eta = (time.perf_counter() - t0) / done * (len(tasks) - done)
                print(f"[{done:>3}/{len(tasks)}] {r['key']:<32} {r['policy']:<16} "
                      f"reward={r['total_reward']:>12.2f}  {r['seconds']:6.1f}s  "
                      f"eta {eta/60:5.1f} min", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[{done:>3}/{len(tasks)}] FAILED {t['building']}/{t['weather']} "
                      f"{t['policy']}: {type(exc).__name__}: {exc}", flush=True)

    wall = time.perf_counter() - t0
    print(f"\nfinished {len(results)}/{len(tasks)} tasks in {wall/60:.1f} min "
          f"({wall/max(len(results),1):.1f} s/task)")

    if a.score and results and a.steps == 8640:
        base = json.load(open(a.baselines_json))
        keys = sorted({r["key"] for r in results})
        print(f"\n=== leaderboard metric (mean |per-step reward|, lower better) ===")
        print(f"{'policy':<18}{'scenarios':>10}{'score':>10}")
        for p in a.policies:
            vals = [abs(r["total_reward"]) / 8640 for r in results if r["policy"] == p]
            if vals:
                print(f"{p:<18}{len(vals):>10}{sum(vals)/len(vals):>10.5f}")
        print("\n-- shipped baseline_returns.json on the same scenarios (STALE, pre-fix) --")
        for p in a.policies:
            vals = [abs(base[k][p]) / 8640 for k in keys if k in base and p in base[k]]
            if vals:
                print(f"{p:<18}{len(vals):>10}{sum(vals)/len(vals):>10.5f}")
    elif a.score:
        print("\n(scoring needs --steps 8640)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
