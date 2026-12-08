import csv, glob, os, statistics, json

out = []
for f in sorted(glob.glob(r'D:\smart-building\kit\smart_buildings\weather\csv\*.csv')):
    with open(f, newline='', encoding='utf-8-sig') as fh:
        r = csv.DictReader(fh)
        rows = list(r)
        cols = r.fieldnames
    tcol = next((c for c in cols if 'emp' in c.lower()), None)
    vals = []
    for x in rows:
        try:
            vals.append(float(x[tcol]))
        except (TypeError, ValueError):
            pass
    out.append(dict(file=os.path.basename(f), rows=len(rows), cols=cols, tcol=tcol,
                    tmin=min(vals) if vals else None,
                    tmax=max(vals) if vals else None,
                    tmean=round(statistics.mean(vals), 1) if vals else None))

for o in out:
    print(f"{o['file']:<14} rows={o['rows']:<7} tcol={o['tcol']:<10} "
          f"min={o['tmin']} max={o['tmax']} mean={o['tmean']}")
    print("    cols:", o['cols'])

# weather strip start timestamps
print("\n--- weather strips ---")
strips = {}
for f in sorted(glob.glob(r'D:\smart-building\kit\smart_buildings\weather\*.yaml')):
    txt = open(f, encoding='utf-8').read()
    name = [l.split(':', 1)[1].strip() for l in txt.splitlines() if l.startswith('name:')][0]
    start = [l.split(':', 1)[1].strip() for l in txt.splitlines() if l.startswith('start_timestamp:')][0]
    conv = [l.split(':', 1)[1].strip() for l in txt.splitlines() if l.startswith('convection_coefficient:')][0]
    station = name.rsplit('_', 1)[0]
    strips.setdefault(station, []).append((name, start, conv))

for st, v in strips.items():
    print(f"{st:<12} n={len(v)}  starts={sorted(set(s for _, s, _ in v))}")
