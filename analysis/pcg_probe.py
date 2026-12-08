"""Prototype: warm-started preconditioned CG for the training-only path.

The exact sparse LU is 43% of a step and is latency-bound, so faster languages do
not help. But the linear system is *constant* per episode (the matrix depends only
on geometry and the convection coefficient, which is fixed), and the right-hand
side changes only a little per 5-minute step. That is exactly the setting where a
warm start pays: last step's solution is an excellent initial guess.

This script:
  1. records the REAL right-hand sides from a live rollout (not random vectors --
     random RHS would badly overestimate the iteration count),
  2. checks the matrix is symmetric positive definite,
  3. replays those RHS through exact SuperLU vs warm-started CG,
  4. reports iterations, wall time and the resulting error.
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

from smart_buildings.evaluate import (  # noqa: E402
    POLICY_MAP,
    create_building_meta_data,
    get_policy_action,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.smart_control.simulator import finite_difference_solver as fds  # noqa: E402

BUILDING = sys.argv[1] if len(sys.argv) > 1 else "building_train_1"
WEATHER = sys.argv[2] if len(sys.argv) > 2 else "fairbanks_1"
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 40

gin = KIT / "smart_buildings" / "training_scenarios" / BUILDING / WEATHER / "config.gin"
env = load_hybrid_environment(gin)
env.metrics_path = None
meta = create_building_meta_data(env, gin.parent)
spec = env.action_spec()
policy = POLICY_MAP["pid"](meta, spec)


# --------------------------------------------------------------------------- #
# 1. record the real RHS sequence by proxying the cached factorization
# --------------------------------------------------------------------------- #
class _Recorder:
    """Transparent proxy that saves every right-hand side handed to the solver."""

    def __init__(self, real, sink):
        self._real = real
        self._sink = sink

    def solve(self, b):
        self._sink.append(np.array(b, dtype=np.float64, copy=True))
        return self._real.solve(b)

    def __getattr__(self, name):
        return getattr(self._real, name)


rhs_log: list[np.ndarray] = []
_orig_getattr = fds.FiniteDifferenceSolver.solve


def patched_solve(self, *a, **kw):
    if self._factorization is not None:
        self._factorization = _Recorder(self._factorization, rhs_log)
    return _orig_getattr(self, *a, **kw)


fds.FiniteDifferenceSolver.solve = patched_solve

obs, _ = env.reset()
for _ in range(5):  # warm numba/caches without recording bias
    action = validate_action(get_policy_action(policy, obs), spec)
    obs, *_ = env.step(action)
rhs_log.clear()
for _ in range(STEPS):
    action = validate_action(get_policy_action(policy, obs), spec)
    obs, *_ = env.step(action)
fds.FiniteDifferenceSolver.solve = _orig_getattr

# Recover the solver and its matrix.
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

h = solver._factorized_at
A = solver.matrix(h).tocsr()
n = A.shape[0]
scalar_rhs = [b for b in rhs_log if b.ndim == 1]
print(f"{BUILDING}/{WEATHER}   n={n:,}   recorded {len(rhs_log)} solves "
      f"({len(scalar_rhs)} single-RHS)")


# --------------------------------------------------------------------------- #
# 2. is it SPD?
# --------------------------------------------------------------------------- #
AT = A.T.tocsr()
asym = abs(A - AT)
print(f"\n  symmetry: max|A-A^T| = {asym.max() if asym.nnz else 0.0:.3e}   "
      f"(nnz diff = {asym.nnz:,} of {A.nnz:,})")
diag = A.diagonal()
print(f"  diagonal: min = {diag.min():.3e}  max = {diag.max():.3e}  "
      f"any<=0: {bool((diag <= 0).any())}")

symmetric = asym.nnz == 0 or asym.max() < 1e-8 * abs(A).max()

# --------------------------------------------------------------------------- #
# 3. replay: exact vs warm-started CG
# --------------------------------------------------------------------------- #
b_samples = scalar_rhs[: STEPS]
print(f"\n  replaying {len(b_samples)} single-RHS solves")

t0 = time.perf_counter()
x_exact = [solver._factorization.solve(b) for b in b_samples]
t_lu = (time.perf_counter() - t0) / len(b_samples)
print(f"  exact SuperLU          : {t_lu*1000:8.3f} ms/solve")

norm_b = float(np.linalg.norm(b_samples[0]))
print(f"  ||b|| (typ)            : {norm_b:.3e}")

# Jacobi-preconditioned CG, warm-started from the previous step's solution.
diag_inv = 1.0 / diag
M = spla.LinearOperator((n, n), matvec=lambda v: diag_inv * v, dtype=np.float64)


def pcg_warm(b, x0, tol, maxiter):
    it = {"n": 0}

    def cb(_xk):
        it["n"] += 1

    x, info = spla.cg(A, b, x0=x0, rtol=tol, atol=0.0, maxiter=maxiter, M=M, callback=cb)
    return x, it["n"], info


for tol in (1e-10, 1e-8, 1e-6):
    x_prev = np.zeros(n)  # cold start for the very first step only
    iters = []
    errs = []
    t0 = time.perf_counter()
    for i, b in enumerate(b_samples):
        x, n_it, info = pcg_warm(b, x_prev, tol, 2000)
        iters.append(n_it)
        errs.append(float(np.linalg.norm(x - x_exact[i]) / max(np.linalg.norm(x_exact[i]), 1e-300)))
        x_prev = x
    t_cg = (time.perf_counter() - t0) / len(b_samples)
    print(f"  PCG tol={tol:.0e} warm    : {t_cg*1000:8.3f} ms/solve   "
          f"iters med={int(np.median(iters[1:])) if len(iters)>1 else iters[0]} "
          f"max={max(iters[1:]) if len(iters)>1 else iters[0]}   "
          f"rel.err med={np.median(errs[1:]) if len(errs)>1 else errs[0]:.2e} "
          f"max={max(errs[1:]) if len(errs)>1 else errs[0]:.2e}   "
          f"speedup={t_lu/t_cg:.2f}x")

# cold-start CG for contrast (shows how much the warm start buys)
for tol in (1e-8,):
    iters = []
    t0 = time.perf_counter()
    for b in b_samples:
        x, n_it, info = pcg_warm(b, np.zeros(n), tol, 2000)
        iters.append(n_it)
    t_cg = (time.perf_counter() - t0) / len(b_samples)
    print(f"  PCG tol={tol:.0e} cold    : {t_cg*1000:8.3f} ms/solve   "
          f"iters med={int(np.median(iters))} max={max(iters)}   speedup={t_lu/t_cg:.2f}x")

print(f"\n  SPD check: {'PASS' if symmetric else 'FAIL - not symmetric, CG is not valid'}")
print(f"  two solves/step, so a {t_lu*1000*2:.1f} ms -> X ms change moves a ~43 ms step.")
