"""One-screen progress report for a running (or finished) training job.

Reads the checkpoint rather than the log: the checkpoint is written atomically
every ``--save-every`` rounds and carries the authoritative round count, env-step
count, reward-normalisation state and the whole training/eval history, so this
works even if stdout was lost or the job was killed.

    python tools/monitor.py                       # default checkpoint
    python tools/monitor.py --ckpt path/to.pt --target-steps 1000000 --watch 30
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

_ROOT = Path(os.environ.get("SMARTB_ROOT")
             or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(_ROOT))

from tools.paths import CHECKPOINTS, ROOT  # noqa: E402


def bar(frac: float, width: int = 34) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(frac * width)
    return "[" + "#" * filled + "." * (width - filled) + f"] {frac*100:5.1f}%"


def pid_alive(pid: int | None) -> bool:
    """Probe a PID without touching the process.

    ``os.kill`` must NOT be used here: on Windows ``os.kill(pid, sig)`` is
    implemented as ``TerminateProcess(handle, sig)``, so ``os.kill(pid, 0)`` would
    *kill* the process it is supposed to be testing. ``tasklist`` is read-only.
    """
    if pid is None:
        return False
    import subprocess

    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                             capture_output=True, text=True, timeout=20).stdout
        return str(pid) in out
    except Exception:  # noqa: BLE001
        return False


def trainer_pids() -> list[int]:
    """Any process whose command line runs train_ppo (the launcher may be a shim)."""
    import subprocess

    try:
        ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*train_ppo*' } | "
             "ForEach-Object { $_.ProcessId }"],
            capture_output=True, text=True, timeout=30).stdout
        return [int(x) for x in ps.split() if x.strip().isdigit()]
    except Exception:  # noqa: BLE001
        return []


def report(ckpt: Path, target: int) -> int:
    import torch

    if not ckpt.is_file():
        print(f"no checkpoint yet at {ckpt}")
        print("the job is probably still building its worker pool (~60-90 s)")
        return 1

    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    log = c.get("log") or []
    eval_log = c.get("eval_log") or []
    rounds = int(c.get("rounds", 0))
    steps = int(c.get("env_steps", 0))
    mtime = time.strftime("%H:%M:%S", time.localtime(ckpt.stat().st_mtime))

    running = trainer_pids()
    # Freshness is the most reliable liveness signal: a checkpoint touched within
    # two save intervals means the loop is still turning.
    age = time.time() - ckpt.stat().st_mtime
    if running:
        state = f"RUNNING (trainer pid {running[0]})"
    elif age < 900:
        state = f"probably running (checkpoint {age/60:.1f} min old)"
    else:
        state = "stopped"

    print(f"job        : {state}")
    print(f"checkpoint : {ckpt}  ({ckpt.stat().st_size/1024:.0f} KiB, saved {mtime})")
    print(f"progress   : {bar(steps / max(target, 1))}  "
          f"{steps:,} / {target:,} env steps, round {rounds}")
    print()

    if len(log) >= 2:
        a, b = log[0], log[-1]
        d_steps = b["env_steps"] - a["env_steps"]
        d_wall = b["wall_s"] - a["wall_s"]
        rate = d_steps / d_wall if d_wall > 0 else 0.0
        eta = (target - steps) / rate if rate > 0 else float("inf")
        # refreshes and probes cost real time; report them so the ETA is honest
        per_round = d_wall / max(b["round"] - a["round"], 1)
        print(f"throughput : {rate:6.1f} env steps/s   {per_round:5.1f} s/round   "
              f"elapsed {b['wall_s']/60:5.1f} min")
        print(f"eta        : {eta/60:5.1f} min  (~{time.strftime('%H:%M', time.localtime(time.time()+eta))})")
        print()

    print(f"{'round':>6}{'env steps':>12}{'round reward':>14}{'reward/ep':>11}"
          f"{'pg':>8}{'vf':>7}{'ent':>7}{'eps':>6}")
    for r in log[-6:]:
        print(f"{r['round']:>6}{r['env_steps']:>12,}{r.get('round_sum_reward', 0):>14.2f}"
              f"{r.get('mean_return', float('nan')):>11.1f}"
              f"{r.get('pg_loss', 0):>8.4f}{r.get('v_loss', 0):>7.3f}"
              f"{r.get('entropy', 0):>7.2f}{r.get('episodes', 0):>6}")

    if eval_log:
        print(f"\nholdout probes ({eval_log[-1].get('split')}, policy vs rule base):")
        print(f"{'round':>6}{'env steps':>12}{'policy':>10}{'base':>10}{'delta':>9}")
        for e in eval_log:
            b = e.get("mean_base")
            d = e.get("mean_delta")
            print(f"{e['round']:>6}{e['env_steps']:>12,}{e['mean_policy']:>10.2f}"
                  f"{b if b is None else round(b, 2):>10}"
                  f"{d if d is None else round(d, 2):>9}")
        ds = [e["mean_delta"] for e in eval_log if e.get("mean_delta") is not None]
        if len(ds) >= 2:
            print(f"\ndelta trend: first {ds[0]:+.2f}  last {ds[-1]:+.2f}  "
                  f"best {max(ds):+.2f}")
            if abs(ds[-1]) < 2.0:
                print("  NOTE: |delta| < 2 is inside the slice-to-slice spread -- "
                      "treat as noise, not as an improvement.")
    else:
        print("\nno holdout probe yet (first one lands at the --eval-every round)")

    ema = c.get("scaler_ema") or {}
    if ema:
        vals = list(ema.values())
        print(f"\nreward scaler: {len(ema)} slices tracked, "
              f"|r| EMA range {min(vals):.4f} .. {max(vals):.4f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(CHECKPOINTS / "ppo_local.pt"))
    ap.add_argument("--target-steps", type=int, default=1_000_000)
    ap.add_argument("--watch", type=int, default=0,
                    help="refresh every N seconds (0 = print once)")
    a = ap.parse_args(argv)

    if not a.watch:
        return report(Path(a.ckpt), a.target_steps)

    while True:
        os.system("cls" if os.name == "nt" else "clear")
        report(Path(a.ckpt), a.target_steps)
        print(f"\n(refreshing every {a.watch}s -- Ctrl+C to stop)")
        time.sleep(a.watch)


if __name__ == "__main__":
    raise SystemExit(main())
