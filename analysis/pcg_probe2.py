"""Prototype v2: warm-started PCG, measured honestly.

Fixes from v1: the proxy was re-wrapped on every call (nested recorders logged each
RHS k times and inflated the "exact" timing with RHS copies). Now the factorization
is wrapped exactly once, and the baseline timing uses the unwrapped object.

The scientific question: on CONSECUTIVE, DISTINCT right-hand sides from a real
rollout, how many CG iterations does a warm start need, and what does the tail
look like? A good median with a fat tail is useless for training.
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
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30

gin = KIT / "smart_buildings" / "training_scenarios" / BUILDING / WEATHER / "config.gin"
env = load_hybrid_environment(gin)
env.metrics_path = None
meta = create_building_meta_data(env, gin.parent)
spec = env.action_spec()
policy = POLICY_MAP["pid"](meta, spec)


class _Recorder:
    """Logs each RHS once, then delegates. Wrapped exactly once."""

    def __init__(self, real, sink):
        self._real = real
        self._sink = sink

    def solve(self, b):
        arr = np.array(b, dtype=np.float64, copy=True)
        # Separate the two call sites: the per-step field solve is 1-D, the
        # cached air-side response block is 2-D.
        self._sink.append(arr)
        return self._real.solve(b)

    def __getattr__(self, name):
        return getattr(self._real, name)


rhs_log: list[np.ndarray] = []
_orig = fds.FiniteDifferenceSolver.solve


def patched(self, *a, **kw):
    f = self._factorization
    if f is not None and not isinstance(f, _Recorder):
        self._factorization = _Recorder(f, rhs_log)  # wrap once, never again
    return _orig(self, *a, **kw)


fds.FiniteDifferenceSolver.solve = patched
obs, _ = env.reset()
for _ in range(5):
    action = validate_action(get_policy_action(policy, obs), spec)
    obs, *_ = env.step(action)
rhs_log.clear()
for _ in range(STEPS):
    action = validate_action(get_policy_action(policy, obs), spec)
    obs, *_ = env.step(action)
fds.FiniteDifferenceSolver.solve = _orig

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

real_fac = solver._factorization
while isinstance(real_fac, _Recorder):
    real_fac = real_fac._real
h = solver._factorized_at
A = solver.matrix(h).tocsr()
n = A.shape[0]

single = [b for b in rhs_log if b.ndim == 1]
print(f"{BUILDING}/{WEATHER}  n={n:,}")
print(f"  recorded: {len(rhs_log)} solve calls over {STEPS} steps "
      f"({len(single)} are 1-D field solves -> {len(single)/STEPS:.1f}/step)")

# De-duplicate consecutive identical RHS (the simulator sometimes re-solves).
distinct = [single[0]] if single else []
for b in single[1:]:
    if not np.array_equal(b, distinct[-1]):
        distinct.append(b)
print(f"  distinct consecutive RHS: {len(distinct)}")

rel_change = [float(np.linalg.norm(distinct[i] - distinct[i - 1]) /
                    max(np.linalg.norm(distinct[i - 1]), 1e-300))
              for i in range(1, len(distinct))]
if rel_change:
    print(f"  step-to-step ||db||/||b||: median {np.median(rel_change):.3e}  "
          f"max {max(rel_change):.3e}")

# --- exact baseline (unwrapped object) --------------------------------------
for _ in range(2):
    real_fac.solve(distinct[0])
t0 = time.perf_counter()
R = 5
for _ in range(R):
    x_exact = [real_fac.solve(b) for b in distinct]
t_lu = (time.perf_counter() - t0) / (R * len(distinct))
print(f"\n  exact SuperLU        : {t_lu*1000:8.3f} ms/solve")

diag = A.diagonal()
diag_inv = 1.0 / diag
M = spla.LinearOperator((n, n), matvec=lambda v: diag_inv * v, dtype=np.float64)

print(f"\n  {'tol':>7}{'warm ms':>10}{'iters med':>11}{'iters p90':>11}"
      f"{'iters max':>11}{'rel.err med':>13}{'speedup':>9}")
for tol in (1e-8, 1e-6, 1e-4):
    x_prev = np.zeros(n)
    iters, errs = [], []
    t0 = time.perf_counter()
    for i, b in enumerate(distinct):
        it = [0]
        x, info = spla.cg(A, b, x0=x_prev, rtol=tol, atol=0.0, maxiter=3000, M=M,
                          callback=lambda _xk, _it=it: _it.__setitem__(0, _it[0] + 1))
        iters.append(it[0])
        errs.append(float(np.linalg.norm(x - x_exact[i]) /
                          max(np.linalg.norm(x_exact[i]), 1e-300)))
        x_prev = x
    t_cg = (time.perf_counter() - t0) / len(distinct)
    s = iters[1:] or iters
    e = errs[1:] or errs
    print(f"  {tol:>7.0e}{t_cg*1000:>10.3f}{int(np.median(s)):>11}"
          f"{int(np.quantile(s, 0.9)):>11}{max(s):>11}"
          f"{np.median(e):>13.2e}{t_lu/t_cg:>8.2f}x")

print(f"\n  exact = 2 solves/step, so {2*t_lu*1000:.1f} ms of a ~43 ms step.")
print("  a solve at X ms makes a step 43/(43 - 2*t_lu*1000 + 2*X) times faster.")
