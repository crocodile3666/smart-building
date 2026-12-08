"""Is SuperLU the wrong tool for a single right-hand side?

SuperLU factors into *supernodes* and solves with dense BLAS-3 panels, which pays
off when there are many right-hand sides. This workload has exactly one per
solve, so the supernodal form may be pure overhead. Compare it against a plain
CSR triangular solve over the same factors.

If a plain CSR solve is faster, the 43% physics share is not a hardware limit but
a data-layout mismatch -- and that is fixable in numba (already installed) or Rust,
with the *same* factors and therefore the same numerics up to float ordering.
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

A = solver.matrix(H)
n = A.shape[0]
fac = spla.splu(A, permc_spec="MMD_AT_PLUS_A")

L = sp.csc_matrix(fac.L).tocsr()
U = sp.csc_matrix(fac.U).tocsr()
perm_r = fac.perm_r
perm_c = fac.perm_c

rng = np.random.default_rng(0)
b = rng.standard_normal(n)

# reference
x_ref = fac.solve(b)


def timeit(fn, rep=8):
    fn()  # warm
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    return (time.perf_counter() - t0) / rep


t_su = timeit(lambda: fac.solve(b))
print(f"{BUILDING}/{WEATHER}   n={n:,}")
print(f"  SuperLU (supernodal)  : {t_su*1000:8.3f} ms")


# --- plain CSR triangular solves via scipy -----------------------------------
def scipy_plain():
    # scipy's own LU-free triangular solve, row-oriented over the CSR factors.
    y = spla.spsolve_triangular(
        sp.csc_matrix(fac.L), b[perm_r] if False else b, lower=True, unit_diagonal=False
    )
    return y


try:
    # SuperLU's factors are permuted; reproduce its solve as P_r A P_c = L U.
    # Solve L y = P_r b, then U x = y, then x = P_c x.
    def plain():
        y = spla.spsolve_triangular(L.tocsc(), b[perm_r], lower=True, unit_diagonal=True)
        z = spla.spsolve_triangular(U.tocsc(), y, lower=False, unit_diagonal=False)
        out = np.empty_like(z)
        out[perm_c] = z
        return out

    x_plain = plain()
    err = np.max(np.abs(x_plain - x_ref)) / max(np.max(np.abs(x_ref)), 1e-300)
    t_plain = timeit(plain)
    print(f"  plain CSR tri-solve   : {t_plain*1000:8.3f} ms   "
          f"({t_su/t_plain:.2f}x)   rel.err vs SuperLU = {err:.2e}")
except Exception as exc:  # noqa: BLE001
    print(f"  plain CSR tri-solve   : failed: {type(exc).__name__}: {exc}")

# --- how much does the second solve per step cost in total? ------------------
print(f"\n  two solves/step       : {2*t_su*1000:8.3f} ms of a ~43 ms step")
print(f"  if halved, step becomes ~{43 - t_su*1000:.1f} ms  "
      f"-> {43/(43 - t_su*1000):.2f}x faster")
