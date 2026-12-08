"""Compare whatever has been measured on the fixed simulator against the shipped
baseline_returns.json (which was produced on the pre-fix simulator)."""
from __future__ import annotations

import json
from pathlib import Path

KIT = Path(r"D:\smart-building\kit")
OUT = Path(r"D:\smart-building\results\fixed_baselines")
T = 8640
POLICIES = ("bang_bang", "fixed_setpoint", "pid", "pid_water")

shipped = json.load(open(KIT / "baseline_returns.json"))

rows = []
for f in sorted(OUT.glob("building_*/*/*/summary.json")):
    policy = f.parent.name
    key = f"{f.parts[-4]}/{f.parts[-3]}"
    j = json.load(open(f))
    if int(j.get("total_steps", 0)) != T or key not in shipped:
        continue
    rows.append((key, policy, shipped[key][policy], float(j["total_reward"])))

print(f"measured (30-day) scenario/policy pairs: {len(rows)} / 120\n")
if not rows:
    raise SystemExit(0)

print(f"{'scenario':<34}{'policy':<16}{'shipped':>11}{'fixed sim':>11}{'delta %':>9}")
for key, policy, s, r in rows:
    print(f"{key:<34}{policy:<16}{s:>11.1f}{r:>11.1f}{100*(r-s)/abs(s):>8.2f}%")

print("\n--- by policy ---")
print(f"{'policy':<16}{'n':>4}{'mean delta %':>14}{'worst delta %':>15}{'shipped score':>15}{'fixed score':>13}")
for p in POLICIES:
    sel = [(k, s, r) for k, pp, s, r in rows if pp == p]
    if not sel:
        continue
    deltas = [100 * (r - s) / abs(s) for _k, s, r in sel]
    sc_s = sum(abs(s) / T for _k, s, _r in sel) / len(sel)
    sc_r = sum(abs(r) / T for _k, _s, r in sel) / len(sel)
    print(f"{p:<16}{len(sel):>4}{sum(deltas)/len(deltas):>13.2f}%{min(deltas):>14.2f}%"
          f"{sc_s:>15.5f}{sc_r:>13.5f}")

print("\n--- by scenario (4-policy mean) ---")
scen = {}
for key, _p, s, r in rows:
    scen.setdefault(key, []).append((s, r))
for key, v in sorted(scen.items()):
    d = [100 * (r - s) / abs(s) for s, r in v]
    print(f"{key:<34} n={len(v)}  mean delta {sum(d)/len(d):>7.2f}%")
