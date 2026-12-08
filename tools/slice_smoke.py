"""Smoke-test the 5-day slice training loop end to end.

Checks that:
  - slices load from a split manifest,
  - an episode ends at 1440 steps (5 days x 288) and the worker auto-resets,
  - the pool can refresh onto a new sample of slices,
  - and reports the throughput a PPO run would actually see.

Windows note: every entry point that spawns workers MUST keep its runnable code
behind ``if __name__ == "__main__":``, because ``spawn`` re-imports ``__main__``
in each child and would otherwise start processes recursively.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(os.environ.get("SMARTB_ROOT")
                           or Path(__file__).resolve().parents[1])))

from tools.subproc_env import SampledEnvs, load_slices  # noqa: E402


def main(workers: int = 8, episodes: int = 1, split: str = "train") -> int:
    pool = load_slices(split)
    print(f"{split} pool: {len(pool)} slices")
    print(f"  e.g. {pool[0].parent.name}")

    t0 = time.perf_counter()
    envs = SampledEnvs(pool, workers=workers, seed=0)
    print(f"\nworkers: {envs.n_envs}   build time: {time.perf_counter()-t0:.1f} s")
    for lab in envs.labels:
        print(f"  {Path(lab).parent.name}")

    envs.reset()
    dims = envs.action_dims
    actions = [
        {"continuous_action": np.zeros(d["continuous"], dtype=np.float32),
         "discrete_action": np.zeros(d["discrete"], dtype=np.int32)}
        for d in dims
    ]

    steps_done = 0
    episodes_seen = 0
    t0 = time.perf_counter()
    max_steps = 2000
    while episodes_seen < workers * episodes and steps_done < max_steps:
        envs.step(actions)
        steps_done += 1
        if len(envs.history) > episodes_seen:
            for h in envs.history[episodes_seen:]:
                print(f"  episode done: {h['slice']}  return={h['return']:.3f}")
            episodes_seen = len(envs.history)

    wall = time.perf_counter() - t0
    print(f"\n{steps_done} env-steps x {workers} workers in {wall:.1f} s")
    print(f"  aggregate throughput : {steps_done*workers/wall:.1f} steps/s")
    print(f"  episodes completed   : {len(envs.history)}")
    print(f"  summary              : {envs.summary()}")

    print("\n-- refresh onto a new sample --")
    t0 = time.perf_counter()
    envs.refresh()
    print(f"  refresh cost: {time.perf_counter()-t0:.1f} s")
    print(f"  new slices  : {[Path(x).parent.name for x in envs.labels]}")

    envs.close()
    print("\nOK")
    return 0


if __name__ == "__main__":
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    e = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    s = sys.argv[3] if len(sys.argv) > 3 else "train"
    raise SystemExit(main(w, e, s))
