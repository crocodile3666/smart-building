"""Size the LU factors, not just the matrix.

A sparse triangular solve streams the *factors*, whose fill-in can be orders of
magnitude larger than the matrix. The bytes-per-solve number decides whether the
kernel is bandwidth-bound (GPU can win) or latency-bound (GPU cannot).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

KIT = Path(r"D:\smart-building\kit")
os.chdir(KIT)
sys.path.insert(0, str(KIT))

from smart_buildings.evaluate import load_hybrid_environment  # noqa: E402

BUILDING = sys.argv[1] if len(sys.argv) > 1 else "building_train_1"
WEATHER = sys.argv[2] if len(sys.argv) > 2 else "fairbanks_1"
H = float(sys.argv[3]) if len(sys.argv) > 3 else 8.8

gin = KIT / "smart_buildings" / "training_scenarios" / BUILDING / WEATHER / "config.gin"
env = load_hybrid_environment(gin)
env.metrics_path = None
env.reset()

solver = None
for obj in (env.building, getattr(env.building, "simulator", None)):
    if obj is None:
        continue
    for attr in ("_finite_difference_solver", "_solver", "solver"):
        cand = getattr(obj, attr, None)
        if cand is not None and hasattr(cand, "matrix"):
            solver = cand
            break
    if solver:
        break
if solver is None:
    raise SystemExit("solver not found")

A = solver.matrix(H)
n = A.shape[0]

t0 = time.perf_counter()
fac = spla.splu(A, permc_spec="MMD_AT_PLUS_A")
t_fac = time.perf_counter() - t0

L, U = fac.L, fac.U
nnz_fac = L.nnz + U.nnz
print(f"{BUILDING}/{WEATHER}   h={H}")
print(f"  matrix          : {n:,} x {n:,},  nnz = {A.nnz:,}  "
      f"({A.nnz*12/1e6:.1f} MB as CSR)")
print(f"  L               : nnz = {L.nnz:,}")
print(f"  U               : nnz = {U.nnz:,}")
print(f"  factors total   : nnz = {nnz_fac:,}  "
      f"({nnz_fac*12/1e6:.1f} MB as CSR, "
      f"x{nnz_fac/A.nnz:.1f} fill vs matrix)")
print(f"  supernodes      : {len(getattr(fac, 'perm_r', []))} perm entries")
print(f"  factorization   : {t_fac*1000:.1f} ms")

rhs = np.random.default_rng(0).standard_normal(n)
for _ in range(2):
    fac.solve(rhs)
REP = 15
t0 = time.perf_counter()
for _ in range(REP):
    fac.solve(rhs)
per = (time.perf_counter() - t0) / REP
print(f"\n  one solve       : {per*1000:.3f} ms")

bytes_streamed = nnz_fac * 12  # value(float64) + index(int32) if CSC
bw = bytes_streamed / per / 1e9
print(f"  bytes streamed  : {bytes_streamed/1e6:.1f} MB "
      f"(lower bound: every factor nnz touched once)")
print(f"  implied BW      : {bw:.1f} GB/s")

# What does the hardware offer?
print(f"\n  DDR5 dual-channel ~ 60-90 GB/s on this platform")
print(f"  RX 9070 XT         ~ 640-960 GB/s theoretical")

if bw > 40:
    print("\n  -> BANDWIDTH-BOUND. A GPU port is worth evaluating.")
else:
    print("\n  -> NOT bandwidth-bound. The kernel is latency-bound (pointer "
          "chasing); a GPU port cannot fix that for a single RHS.")
