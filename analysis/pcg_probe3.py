"""Close the argument: would a strong preconditioner rescue the iterative route?

Jacobi-PCG needs ~650 iterations because a 2D diffusion operator on this grid has
condition number O(h^-2). Test ILU(0)/IC(0), which is the strongest practical
preconditioner that does not itself cost an LU, and see how far iterations fall.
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

BUILDING = "building_train_1"
WEATHER = "fairbanks_1"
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

h = 8.8
A = solver.matrix(h).tocsr()
n = A.shape[0]
print(f"{BUILDING}/{WEATHER}  n={n:,}  nnz={A.nnz:,}")

fac = spla.splu(A, permc_spec="MMD_AT_PLUS_A")
b = np.random.default_rng(0).standard_normal(n)
for _ in range(2):
    fac.solve(b)
t0 = time.perf_counter()
for _ in range(5):
    fac.solve(b)
t_lu = (time.perf_counter() - t0) / 5
print(f"  exact SuperLU solve      : {t_lu*1000:8.3f} ms")

# --- ILU(0) as an SPD preconditioner ----------------------------------------
for drop in (0.0, 1e-3):
    t0 = time.perf_counter()
    ilu = spla.spilu(A.tocsc(), drop_tol=drop, fill_factor=1.0, permc_spec="MMD_AT_PLUS_A")
    t_ilu = time.perf_counter() - t0
    nnz_ilu = ilu.L.nnz + ilu.U.nnz
    Mx = spla.LinearOperator((n, n), matvec=ilu.solve, dtype=np.float64)

    # cost of one preconditioner apply
    v = np.random.default_rng(1).standard_normal(n)
    ilu.solve(v)
    t0 = time.perf_counter()
    for _ in range(5):
        ilu.solve(v)
    t_apply = (time.perf_counter() - t0) / 5

    it = [0]
    x, info = spla.cg(A, b, rtol=1e-8, atol=0.0, maxiter=5000, M=Mx,
                      callback=lambda _xk: it.__setitem__(0, it[0] + 1))
    per_iter = t_apply + 0.5e-3  # preconditioner apply + one spmv (measured ~0.5 ms)
    print(f"\n  ILU(0) drop={drop:g}")
    print(f"    factor nnz = {nnz_ilu:,} ({nnz_ilu/A.nnz:.2f}x matrix)")
    print(f"    build time = {t_ilu*1000:7.1f} ms   apply = {t_apply*1000:.3f} ms")
    print(f"    CG iterations = {it[0]}   (info={info})")
    print(f"    projected per solve ~= {it[0]*per_iter*1000:7.1f} ms   "
          f"vs exact {t_lu*1000:.1f} ms   -> {t_lu/(it[0]*per_iter):.2f}x")

print("\n  summary: even if the preconditioner cut iterations 10x, the apply cost")
print("  plus spmv is already near the exact solve, and 60+ iterations remain.")
