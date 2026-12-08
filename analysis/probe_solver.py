"""Measure the linear system's size and the real cost of one triangular solve.

This decides whether a Rust/GPU rewrite of the physics can pay off at all:
 - large n + memory-bound  -> rewrites/GPU may help
 - small n + high per-call overhead -> the cost is call overhead, not FLOPs,
   and a port buys little; batching/reuse buys much more.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

KIT = Path(r"D:\smart-building\kit")
os.chdir(KIT)  # scenario gin files use kit-relative data paths
sys.path.insert(0, str(KIT))

from smart_buildings.evaluate import load_hybrid_environment  # noqa: E402

BUILDING = sys.argv[1] if len(sys.argv) > 1 else "building_train_1"
WEATHER = sys.argv[2] if len(sys.argv) > 2 else None
if WEATHER is None:
    WEATHER = sorted((KIT / "smart_buildings" / "training_scenarios" / BUILDING).iterdir())[0].name

gin = KIT / "smart_buildings" / "training_scenarios" / BUILDING / WEATHER / "config.gin"
env = load_hybrid_environment(gin)
env.metrics_path = None
env.reset()

bld = env.building
sim = bld.simulator if hasattr(bld, "simulator") else None
solver = None
for obj in (bld, sim, getattr(sim, "_hvac", None)):
    if obj is None:
        continue
    for attr in ("_finite_difference_solver", "finite_difference_solver", "_solver", "solver"):
        cand = getattr(obj, attr, None)
        if cand is not None and hasattr(cand, "matrix"):
            solver = cand
            break
    if solver is not None:
        break

if solver is None:
    print("solver not found by attribute probing; dumping candidates:")
    for name in dir(bld):
        if "solve" in name.lower() or "diff" in name.lower():
            print("  bld." + name)
    for name in dir(sim) if sim is not None else []:
        if "solve" in name.lower() or "diff" in name.lower():
            print("  sim." + name)
    raise SystemExit(1)

h = 8.8  # fairbanks convection coefficient; constant for all shipped strips
A = solver.matrix(h)
n = A.shape[0]
print(f"{BUILDING}/{WEATHER}")
print(f"  matrix shape      : {A.shape}   n = {n}")
print(f"  nonzeros          : {A.nnz:,}   ({A.nnz/n:.1f} per row)")
print(f"  solved DOF        : {len(solver._solved)}")
print(f"  cached factorization: {solver._factorization is not None}")

t0 = time.perf_counter()
fac = solver._factorization
if fac is None:
    import scipy.sparse.linalg as spla

    fac = spla.splu(A, permc_spec="MMD_AT_PLUS_A")
    t_fac = time.perf_counter() - t0
    print(f"  factorization time: {t_fac*1000:.1f} ms  <- paid ONCE per episode")
else:
    print("  factorization time: already cached (paid once per episode)")

rhs = np.random.default_rng(0).standard_normal(n)
for _ in range(3):
    fac.solve(rhs)
t0 = time.perf_counter()
REP = 20
for _ in range(REP):
    fac.solve(rhs)
per = (time.perf_counter() - t0) / REP
print(f"  triangular solve  : {per*1000:8.3f} ms  (single RHS)")

# Multi-RHS: how much does batching amortise?
for m in (5, 16):
    rhs_m = np.random.default_rng(1).standard_normal((n, m))
    fac.solve(rhs_m)
    t0 = time.perf_counter()
    for _ in range(REP // 4):
        fac.solve(rhs_m)
    per_m = (time.perf_counter() - t0) / (REP // 4)
    print(f"  batched solve x{m:<2} : {per_m*1000:8.3f} ms  "
          f"({per_m/m*1000:.3f} ms per RHS, {per/per_m*m:.2f}x amortisation)")

flops = 2 * A.nnz  # rough: one triangular pass over the factors
print(f"\n  rough arithmetic per solve : ~{flops/1e6:.2f} MFLOP")
print(f"  achievable GFLOP/s         : {flops/per/1e9:.1f}")
print("  (memory-bound sparse triangular solve reaches a few GFLOP/s at best,"
      " so a GPU port is limited by bandwidth, not peak FLOPs)")
