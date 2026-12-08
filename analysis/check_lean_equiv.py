"""Check that a lean env.step() loop reproduces the tracker's total reward exactly.

Also measures the speedup, so we only keep the lean path if it is bit-identical.
"""
from __future__ import annotations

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

BUILDING = "building_train_1"
WEATHER = "fairbanks_1"
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 288

gin_path = KIT / "smart_buildings" / "training_scenarios" / BUILDING / WEATHER / "config.gin"


def make(policy_key: str):
    env = load_hybrid_environment(gin_path)
    env.metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = POLICY_MAP[policy_key](meta, spec)
    return env, spec, policy


print(f"{BUILDING}/{WEATHER}  steps={STEPS}\n")
print(f"{'policy':<16}{'tracker total':>20}{'lean total':>20}{'abs diff':>14}"
      f"{'trk s/step':>12}{'lean s/step':>13}{'speedup':>9}")

for key in ("transfer", "all_off", "bang_bang", "fixed_setpoint", "pid", "pid_water"):
    # --- reference path: exactly what evaluate.py does ---
    env, spec, policy = make(key)
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    tracker.reset()
    obs = tracker.last_obs
    t0 = time.perf_counter()
    for _ in range(STEPS):
        act = validate_action(get_policy_action(policy, obs), spec)
        obs, _r, term, trunc, _ = tracker.step(act)
        if term or trunc:
            break
    trk_total = float(np.sum(tracker.rewards))
    trk_sps = (time.perf_counter() - t0) / STEPS

    # --- lean path: no tracker, no per-step recording ---
    env2, spec2, policy2 = make(key)
    obs2, _ = env2.reset()
    t0 = time.perf_counter()
    lean_total = 0.0
    for _ in range(STEPS):
        act = validate_action(get_policy_action(policy2, obs2), spec2)
        obs2, r, term, trunc, _ = env2.step(act)
        lean_total += float(r)
        if term or trunc:
            break
    lean_sps = (time.perf_counter() - t0) / STEPS

    diff = abs(trk_total - lean_total)
    print(f"{key:<16}{trk_total:>20.12f}{lean_total:>20.12f}{diff:>14.2e}"
          f"{trk_sps:>12.4f}{lean_sps:>13.4f}{trk_sps/lean_sps:>8.2f}x")

print("\nbit-identical if abs diff is 0.0 (or ~1e-15 float accumulation).")
