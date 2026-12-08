"""Generate (and optionally push) the three experiment notebooks to Kaggle.

One shared template, three parameter sets, so all three kernels run identical code
and only differ in the trainer flags.

The notebook is written to be *diagnosable first*: every stage prints a
``[STAGE n]`` line, each risky stage is wrapped so a failure names itself, and a
short smoke run happens before the multi-hour one. The previous push failed and
nobody could tell which stage died, which is exactly what this avoids.

    python tools/make_kaggle_experiments.py            # write the .ipynb files
    python tools/make_kaggle_experiments.py --push     # ...and push all three
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "notebooks"

EXPERIMENTS = {
    "A_mask": {
        "title": "Smart Buildings PPO A Mask",
        "slug": "smart-buildings-ppo-a-mask",
        "extra": ["--mask-rule-channels"],
        "note": "冻结供水温度 / AHU 送风温度的残差（规则已饱和的通道）",
    },
    "B_band": {
        "title": "Smart Buildings PPO B Band",
        "slug": "smart-buildings-ppo-b-band",
        "extra": ["--zone-mode", "band"],
        "note": "温区动作换成带宽反馈的乘性增益（每温区 1 维）",
    },
    "C_pred": {
        "title": "Smart Buildings PPO C Pred",
        "slug": "smart-buildings-ppo-c-pred",
        "extra": ["--pred-coef", "0.25"],
        "note": "加下一个 summary 的辅助预测头",
    },
    "D_zdyn": {
        "title": "Smart Buildings PPO D ZDyn",
        "slug": "smart-buildings-ppo-d-zdyn",
        "extra": ["--pred-coef", "0.25", "--zone-dyn-coef", "0.25", "--curriculum"],
        "note": "加 action-conditioned zone dT 动力学头 + 2 阶段课程学习",
    },
}


def tools_blob() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "tools").glob("*.py")):
            z.write(p, arcname=f"tools/{p.name}")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def md(t: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": t.strip("\n").splitlines(keepends=True)}


def code(t: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


PROBE = '''
# [STAGE 0] environment probe -- answers "why did it fail" before anything runs
import importlib.util as iu, os, shutil, sys, platform

print("[STAGE 0] probe")
print("  python  :", sys.version.split()[0], platform.platform())
print("  cores   :", os.cpu_count())
try:
    mt = [l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0]
    print("  memory  :", mt.strip())
except Exception as e:
    print("  memory  :", e)
print("  cwd     :", os.getcwd())
print("  /kaggle :", os.path.isdir("/kaggle"),
      "| /kaggle/input exists:", os.path.isdir("/kaggle/input"))

inputs = []
if os.path.isdir("/kaggle/input"):
    for d in sorted(os.listdir("/kaggle/input")):
        p = os.path.join("/kaggle/input", d)
        inputs.append(d)
        sub = os.listdir(p) if os.path.isdir(p) else []
        print(f"  input: {d} -> {sub[:6]}")
print("  input names:", inputs)

NEED = ["gin", "holidays", "numpy", "pandas", "scipy", "torch", "numba", "cv2"]
for m in NEED:
    print(f"  module {m:<10}", "OK" if iu.find_spec(m) else "MISSING")

found = None
for d in inputs:
    for cand in (f"/kaggle/input/{d}",):
        if os.path.isdir(os.path.join(cand, "smart_buildings")):
            found = cand
for d in inputs:
    if found: break
print("  kit mount candidate:", found)
'''

DEPS = '''
# [STAGE 1] dependencies
import importlib, subprocess, sys

def ensure(pkg, module):
    try:
        importlib.import_module(module)
        print(f"  {pkg:<14} present")
        return True
    except ImportError:
        print(f"  {pkg:<14} missing -> pip install")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("  PIP FAILED (internet may be off):", r.stderr[-600:])
            return False
        try:
            importlib.import_module(module)
            return True
        except ImportError as e:
            print("  still missing:", e)
            return False

print("[STAGE 1] deps")
ok = all([ensure("gin-config", "gin"), ensure("holidays", "holidays")])
print("  deps ready:", ok)
if not ok:
    print("  WARNING: continuing anyway; the run will fail at the import stage")
'''

UNPACK = '''
# [STAGE 2] unpack the trainer carried inside this notebook
import base64, io, os, sys, zipfile
from pathlib import Path

print("[STAGE 2] unpack")
SB_ROOT = Path("/kaggle/working/sb")
SB_ROOT.mkdir(parents=True, exist_ok=True)
TOOLS_B64 = """__BLOB__"""
with zipfile.ZipFile(io.BytesIO(base64.b64decode(TOOLS_B64))) as z:
    z.extractall(SB_ROOT)
mods = sorted(p.name for p in (SB_ROOT / "tools").glob("*.py"))
print("  extracted:", len(mods), mods)
os.environ["SMARTB_ROOT"] = str(SB_ROOT)
# SMARTB_KIT is deliberately NOT pre-set: tools/paths.py probes every known
# competition mount (incl. /kaggle/input/competitions/<slug>) and globs the rest.
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = "/kaggle/working/mpl"
sys.path.insert(0, str(SB_ROOT))
'''

PATHS = '''
# [STAGE 3] resolve paths -- prints exactly which kit was found
from tools.paths import KIT, TRAIN_DATA, CHECKPOINTS, describe
print("[STAGE 3] paths")
print(describe())
if not KIT.is_dir():
    raise SystemExit("FATAL: smart_buildings kit not found. Attach the competition "
                     "dataset 'neurips-2026-smart-buildings' in the Data panel.")
if not (KIT / "smart_buildings" / "evaluate.py").is_file():
    raise SystemExit(f"FATAL: {KIT} does not contain smart_buildings/evaluate.py")
'''

PARAMS = '''
# [STAGE 4] knobs
EXPERIMENT    = "__TAG__"
EXTRA_ARGS    = __EXTRA__
TOTAL_STEPS   = 400_000
WORKERS       = 4
TRAIN_WINDOWS = 3
HOLDOUT_WINDOWS = 2
EVAL_EVERY    = 30
SAVE_EVERY    = 5
SMOKE_STEPS   = 2_000
CKPT = f"{SB_ROOT}/checkpoints/ppo_{EXPERIMENT}.pt"
print(f"[STAGE 4] {EXPERIMENT}: __NOTE__")
print("  extra args:", EXTRA_ARGS)
print("  checkpoint:", CKPT)
'''

GEN = '''
# [STAGE 5] generate 5-day slices
import subprocess, sys
print("[STAGE 5] slices")
for split, windows in [("train", TRAIN_WINDOWS),
                       ("holdout_building", HOLDOUT_WINDOWS),
                       ("holdout_climate", HOLDOUT_WINDOWS)]:
    print(f"  --- {split} ({windows} window) ---", flush=True)
    r = subprocess.run([sys.executable, f"{SB_ROOT}/tools/make_scenarios.py",
                        "--split", split, "--days", "5", "--windows", str(windows)],
                       check=False)
    if r.returncode != 0:
        raise SystemExit(f"FATAL: slice generation failed for {split} "
                         f"(exit {r.returncode}) -- see the traceback above")
print("  slices ready")
'''

SMOKE = '''
# [STAGE 6] smoke -- proves the training loop runs before spending hours on it
import subprocess, sys
print("[STAGE 6] smoke run", SMOKE_STEPS, "steps")
cmd = [sys.executable, f"{SB_ROOT}/tools/train_ppo.py",
       "--base", "smart_rule", "--obs-norm", "--steps", str(SMOKE_STEPS),
       "--workers", str(WORKERS), "--rollout", "100", "--epochs", "1",
       "--refresh-every", "99", "--save-every", "0",
       "--save", f"{SB_ROOT}/checkpoints/smoke_{EXPERIMENT}.pt"] + EXTRA_ARGS
print("  $", " ".join(cmd), flush=True)
r = subprocess.run(cmd, check=False)
print("  smoke exit:", r.returncode)
if r.returncode != 0:
    raise SystemExit("FATAL: the smoke run failed -- do NOT expect the full run to "
                     "work. The traceback above is the real error.")
print("  smoke OK")
'''

TRAIN = '''
# [STAGE 7] full training
import subprocess, sys
cmd = [sys.executable, f"{SB_ROOT}/tools/train_ppo.py",
       "--base", "smart_rule", "--obs-norm",
       "--steps", str(TOTAL_STEPS), "--workers", str(WORKERS),
       "--rollout", "256", "--epochs", "4", "--lr", "3e-4",
       "--refresh-every", "20",
       "--eval-every", str(EVAL_EVERY), "--eval-slices", "3",
       "--eval-split", "holdout_building",
       "--save-every", str(SAVE_EVERY), "--save", CKPT] + EXTRA_ARGS
if __import__("pathlib").Path(CKPT).exists():
    print("  found a checkpoint -> resuming")
    cmd += ["--resume", CKPT]
print("[STAGE 7] train")
print("  $", " ".join(cmd), flush=True)
r = subprocess.run(cmd, check=False)
print("  trainer exit:", r.returncode, flush=True)
'''

VERDICT = '''
# [STAGE 8] verdict -- one line to read, plus the probe table
import json, os
from pathlib import Path

print("[STAGE 8] verdict")
ck = Path(CKPT)
if not ck.exists():
    print("RESULT: FAILED stage=7 the checkpoint was never written")
else:
    import torch
    c = torch.load(ck, map_location="cpu", weights_only=False)
    log = c.get("log") or []
    ev = c.get("eval_log") or []
    print(f"rounds={c.get('rounds')} env_steps={c.get('env_steps'):,}")
    if log:
        print(f"reward/ep {log[0].get('mean_return')} -> {log[-1].get('mean_return')}")
    if ev:
        print(f"{'round':>6}{'policy':>10}{'base':>10}{'delta':>10}")
        for e in ev:
            print(f"{e['round']:>6}{e['mean_policy']:>10.2f}"
                  f"{e['mean_base']:>10}{e['mean_delta']:>10}")
    print(f"RESULT: OK experiment={EXPERIMENT} rounds={c.get('rounds')} "
          f"deltas={[round(e['mean_delta'], 2) for e in ev]}")
print("checkpoint:", ck)
'''

INTRO = """
# Residual PPO on 5-day slices — experiment **__TAG__**

__NOTE__

Shares the same code and settings as the baseline run, only the trainer flags
differ, so the three results are directly comparable.

**Notebook settings**

| setting | value | why |
|---|---|---|
| Accelerator | **None (CPU)** | the simulator is single-threaded; a GPU does nothing |
| Internet | **On** | only needed if `gin-config` / `holidays` are absent |
| Input | competition `neurips-2026-smart-buildings` | provides `smart_buildings/` |

Every stage prints a `[STAGE n]` marker. If something fails, the last marker
printed names the stage, and the stage raises with a `FATAL:` message.
Stage 6 is a 2,000-step smoke run: if it fails, the 400k-step run was never going
to work, and you find out in a minute instead of four hours.

Budget: 400k steps at ~55 steps/s on 4 vCPUs is roughly 2 hours.
"""


def build(tag: str) -> dict:
    spec = EXPERIMENTS[tag]
    cells = [
        md(INTRO.replace("__TAG__", tag).replace("__NOTE__", spec["note"])),
        code(PROBE), code(DEPS),
        code(UNPACK.replace("__BLOB__", tools_blob())),
        code(PATHS),
        code(PARAMS.replace("__TAG__", tag)
                  .replace("__EXTRA__", json.dumps(spec["extra"]))
                  .replace("__NOTE__", spec["note"])),
        code(GEN), code(SMOKE), code(TRAIN), code(VERDICT),
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3",
                                        "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.11"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--only", nargs="*", default=list(EXPERIMENTS))
    a = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    for tag in a.only:
        nb = build(tag)
        path = OUTDIR / f"exp_{tag}.ipynb"
        path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print(f"wrote {path}  ({path.stat().st_size/1024:.0f} KiB, "
              f"{len(nb['cells'])} cells)")

    if not a.push:
        return 0

    import sys
    sys.path.insert(0, str(ROOT))
    from tools.kaggle_push import credentials, push

    user, _ = credentials()
    for tag in a.only:
        spec = EXPERIMENTS[tag]
        nb = build(tag)
        for c in nb["cells"]:
            c["source"] = "".join(c["source"])
        text = json.dumps(nb)
        out = push(f"{user}/{spec['slug']}", spec["title"], text)
        print(f"  -> {tag}: version {out.get('versionNumber')} "
              f"errors={out.get('error')!r} "
              f"invalidSources={out.get('invalidCompetitionSources')!r}")
        print(f"     {out.get('url')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
