import json
from pathlib import Path

KIT = Path(r"D:\smart-building\kit")
SCEN = "building_train_1/fairbanks_1"
T = 8640

shipped = json.load(open(KIT / "baseline_returns.json"))[SCEN]
res = KIT / "smart_buildings" / "results" / "building_train_1" / "fairbanks_1"

print(f"scenario: {SCEN}   (30-day episode, {T} steps)\n")
print(f"{'policy':<16}{'shipped':>12}{'reproduced':>13}{'delta':>11}{'delta %':>10}"
      f"{'shipped score':>15}{'new score':>12}")
rows = []
for p in ("bang_bang", "fixed_setpoint", "pid", "pid_water"):
    s = shipped[p]
    r = json.load(open(res / p / "summary.json"))["total_reward"]
    d = r - s
    pct = 100.0 * d / abs(s)
    rows.append((p, s, r, d, pct))
    print(f"{p:<16}{s:>12.2f}{r:>13.2f}{d:>11.2f}{pct:>9.2f}%{abs(s)/T:>15.5f}{abs(r)/T:>12.5f}")

print("\n-- ranking on this scenario (lower score = better) --")
print("  shipped baselines :", " < ".join(p for p, *_ in sorted(rows, key=lambda x: abs(x[1]))))
print("  reproduced        :", " < ".join(p for p, *_ in sorted(rows, key=lambda x: abs(x[2]))))

print("\n-- implied per-step loss shift --")
for p, s, r, d, pct in rows:
    print(f"  {p:<16} {abs(s)/T:.5f} -> {abs(r)/T:.5f}  ({pct:+.2f}%)")
