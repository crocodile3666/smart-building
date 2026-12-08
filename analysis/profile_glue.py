"""Attribute env.step() time to physics vs Python glue.

The ceiling for any "rewrite the glue" effort is the glue share measured here.
Physics is the finite-difference solve plus the numba convection kernel; glue is
protobuf message building, pandas timestamp work, observation assembly and the
dict/deque plumbing in between.
"""
from __future__ import annotations

import cProfile
import io
import os
import pstats
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KIT = Path(r"D:\smart-building\kit")
os.chdir(KIT)
sys.path.insert(0, str(KIT))

from smart_buildings.evaluate import (  # noqa: E402
    POLICY_MAP,
    create_building_meta_data,
    get_policy_action,
    load_hybrid_environment,
    validate_action,
)

BUILDING = sys.argv[1] if len(sys.argv) > 1 else "building_train_1"
WEATHER = sys.argv[2]
N = 60

gin = KIT / "smart_buildings" / "training_scenarios" / BUILDING / WEATHER / "config.gin"
env = load_hybrid_environment(gin)
env.metrics_path = None
meta = create_building_meta_data(env, gin.parent)
spec = env.action_spec()
policy = POLICY_MAP["pid"](meta, spec)

obs, _ = env.reset()
for _ in range(5):  # warm: numba JIT, caches
    action = validate_action(get_policy_action(policy, obs), spec)
    obs, *_ = env.step(action)

pr = cProfile.Profile()
pr.enable()
for _ in range(N):
    action = validate_action(get_policy_action(policy, obs), spec)
    obs, *_ = env.step(action)
pr.disable()

stats = pstats.Stats(pr)
total = stats.total_tt

# --- bucket cumulative time by where the frame lives ---------------------------
buckets = defaultdict(float)
PHYSICS = ("finite_difference_solver", "stochastic_convection_simulator",
           "vav.py", "air_handler.py", "boiler.py", "pump.py", "hot_water_system.py",
           "thermostat.py", "hvac", "simulator_flexible_floor_plan.py",
           "simulator_building.py", "building.py")
GLUE = ("google/_upb", "protobuf", "pandas", "pytz", "datetime",
        "environment.py", "observation_normalizer", "conversion_utils",
        "bidict", "rl_types", "base_normalizer", "bounded_action_normalizer")

for func, (cc, nc, tt, ct, callers) in stats.stats.items():
    fname = f"{func[0]}:{func[2]}"
    if "\\" in fname:
        fname = fname.replace("\\", "/")
    if any(k in fname for k in PHYSICS):
        buckets["physics"] += tt
    elif any(k in fname for k in GLUE):
        buckets["glue (protobuf/pandas/obs/reward plumbing)"] += tt
    else:
        buckets["other"] += tt

print(f"{BUILDING}/{WEATHER}  env.step() only, {N} steps, cProfile total {total:.2f}s")
print(f"  mean wall per step (profiled): {total/N*1000:.2f} ms\n")
print(f"{'bucket':<46}{'s':>9}{'share':>9}")
for k, v in sorted(buckets.items(), key=lambda kv: -kv[1]):
    print(f"{k:<46}{v:>9.3f}{100*v/total:>8.1f}%")

print("\n--- top 15 by cumulative time ---")
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(15)
for line in s.getvalue().splitlines():
    if line.strip() and not line.startswith(" ") is False:
        print(line)
