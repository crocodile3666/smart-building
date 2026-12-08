"""Profile where a step's wall time actually goes."""
from __future__ import annotations

import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import numpy as np

KIT = Path(r"D:\smart-building\kit")
sys.path.insert(0, str(KIT))

from smart_buildings.evaluate import (  # noqa: E402
    POLICY_MAP,
    create_building_meta_data,
    get_policy_action,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.smart_control.utils.scenario_generator import (  # noqa: E402
    SimulationTracker,
)

BUILDING = sys.argv[1] if len(sys.argv) > 1 else "building_train_1"
WEATHER = sys.argv[2] if len(sys.argv) > 2 else "fairbanks_1"
POLICY = sys.argv[3] if len(sys.argv) > 3 else "pid"
WARM = 15
PROF = 120

gin_path = KIT / "smart_buildings" / "training_scenarios" / BUILDING / WEATHER / "config.gin"
env = load_hybrid_environment(gin_path)
tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
env.metrics_path = None
meta = create_building_meta_data(env, gin_path.parent)
spec = env.action_spec()
policy = POLICY_MAP[POLICY](meta, spec)

tracker.reset()
obs = tracker.last_obs


def run(n: int) -> dict:
    global obs
    t_action = t_validate = t_step = 0.0
    for _ in range(n):
        t0 = time.perf_counter()
        raw = get_policy_action(policy, obs)
        t1 = time.perf_counter()
        act = validate_action(raw, spec)
        t2 = time.perf_counter()
        obs, _, term, trunc, _ = tracker.step(act)
        t3 = time.perf_counter()
        t_action += t1 - t0
        t_validate += t2 - t1
        t_step += t3 - t2
        if term or trunc:
            break
    return {"action": t_action, "validate": t_validate, "step": t_step}


# --- warm up (numba JIT, imports, caches) ---
warm = run(WARM)
print(f"warmup {WARM} steps: {sum(warm.values())/WARM*1000:.2f} ms/step")

# --- timed run, split by phase ---
t0 = time.perf_counter()
res = run(PROF)
wall = time.perf_counter() - t0
n = PROF
print(f"\n=== {BUILDING}/{WEATHER} policy={POLICY}  ({n} steps) ===")
print(f"wall                : {wall:7.2f} s   ({wall/n*1000:6.2f} ms/step)")
for k, v in res.items():
    print(f"  {k:<10}        : {v:7.2f} s   ({v/n*1000:6.2f} ms/step)  {100*v/wall:5.1f}%")
print(f"  8640-step episode : {wall/n*8640/60:7.2f} min")

# --- env.step vs tracker.step, to isolate tracker overhead ---
tracker.reset()
obs = tracker.last_obs
act = validate_action(get_policy_action(policy, obs), spec)
for _ in range(5):
    env.step(act)
t0 = time.perf_counter()
for _ in range(60):
    env.step(act)
env_only = (time.perf_counter() - t0) / 60
tracker.reset()
obs = tracker.last_obs
for _ in range(5):
    tracker.step(act)
t0 = time.perf_counter()
for _ in range(60):
    obs, *_ = tracker.step(act)
trk = (time.perf_counter() - t0) / 60
print(f"\nenv.step()          : {env_only*1000:6.2f} ms/step")
print(f"tracker.step()      : {trk*1000:6.2f} ms/step   (tracker overhead {100*(trk-env_only)/trk:4.1f}%)")

# --- function-level profile of the step path ---
pr = cProfile.Profile()
pr.enable()
for _ in range(40):
    obs, *_ = tracker.step(act)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(22)
print("\n=== top functions by tottime ===")
print(s.getvalue())
