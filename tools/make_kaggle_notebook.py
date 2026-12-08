"""Generate a self-contained Kaggle notebook that trains the residual PPO.

Why a generator instead of a hand-written .ipynb: the notebook embeds a zip of
``tools/*.py`` so it needs no extra dataset upload and can never drift from the
code it is supposed to run. Regenerate it after changing anything under tools/.

    python tools/make_kaggle_notebook.py

Writes ``kaggle/ppo_train.ipynb``.

Two host realities are baked in:

* **Kaggle CPU notebooks get 4 vCPUs.** This machine does ~100 env steps/s with 8
  workers; 4 workers is ~55-60 steps/s, so 1M steps is roughly 4.5-6 hours.
  Checkpoints therefore go out every few rounds -- a session that dies is
  resumable rather than a total loss.
* **The trainer must run as a subprocess.** ``multiprocessing``'s spawn start
  method re-imports ``__main__`` in every worker; inside a notebook that is the
  notebook itself, which either recurses or fails outright. A real script file
  avoids the problem entirely.
"""
from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "ppo_train.ipynb"


def tools_blob() -> str:
    """Base64 zip of tools/*.py, with ``tools/`` as the archive prefix."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "tools").glob("*.py")):
            z.write(p, arcname=f"tools/{p.name}")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


INTRO = """
# Residual PPO on 5-day slices (CPU)

Trains the residual policy that sits on top of the `PIDWaterResetPolicy` rule base.
At initialisation the residual is exactly zero, so the policy *is* the rule base;
training can only move it away from a working controller.

**Before you run this, set the notebook to:**

| Setting | Value | Why |
|---|---|---|
| Accelerator | **None (CPU)** | the simulator is single-threaded; a GPU does nothing here |
| Internet | **On** | needed to `pip install` two packages (only if the image lacks them) |
| Input | the competition `neurips-2026-smart-buildings` dataset | provides `smart_buildings/` (the simulator) |

The competition data is mounted read-only at
`/kaggle/input/neurips-2026-smart-buildings`, which is exactly where
`tools/paths.py` looks for it.

**Budget.** Kaggle CPU notebooks get 4 vCPUs. This machine does ~100 env steps/s
with 8 workers, so 4 workers is ~55-60 steps/s and **1M steps is roughly 4.5-6
hours**. Checkpoints are written every few rounds to `/kaggle/working/sb/checkpoints`,
so if the session dies you re-run the training cell and it resumes.

Kaggle CPU quota is about 30 h/week, so this consumes a real chunk of it.
"""

INSTALL = """
import importlib, subprocess, sys

def ensure(pkg, module):
    try:
        importlib.import_module(module)
        print(f"{pkg:14s} already present")
    except ImportError:
        print(f"{pkg:14s} installing ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        print(f"{pkg:14s} installed")

# The Kaggle image ships torch/numpy/pandas/scipy/numba/opencv/matplotlib already;
# these two are the ones that vary between images.
for pkg, module in [("gin-config", "gin"), ("holidays", "holidays")]:
    ensure(pkg, module)

import torch, numpy
print("\\ntorch", torch.__version__, "| numpy", numpy.__version__,
      "| cores", __import__("os").cpu_count())
"""

UNPACK = """
import base64, io, os, sys, zipfile
from pathlib import Path

SB_ROOT = Path("/kaggle/working/sb")
(SB_ROOT).mkdir(parents=True, exist_ok=True)

TOOLS_B64 = \"\"\"__BLOB__\"\"\"

with zipfile.ZipFile(io.BytesIO(base64.b64decode(TOOLS_B64))) as z:
    z.extractall(SB_ROOT)
print("extracted:", sorted(p.name for p in (SB_ROOT / "tools").glob("*.py")))

# Resolve everything relative to the working dir. The kit is found by
# tools/paths.py, which probes every known competition mount (including
# /kaggle/input/competitions/<slug>) and globs for the rest. Do NOT pre-set
# SMARTB_KIT here: a hard-coded mount name that does not exist would defeat that.
os.environ["SMARTB_ROOT"] = str(SB_ROOT)
sys.path.insert(0, str(SB_ROOT))

from tools.paths import describe
print()
print(describe())
"""

PARAMS = """
# ---- knobs (edit here, the cells below read them) -------------------------
TOTAL_STEPS     = 1_000_000   # counts steps x workers
WORKERS         = 4           # Kaggle CPU4 has 4 vCPUs; do not oversubscribe
BASE_POLICY     = "smart_rule"  # rule base the residual sits on
TRAIN_WINDOWS   = 3           # season windows per (building, station): 5x5x3 = 75
HOLDOUT_WINDOWS = 2
EVAL_EVERY      = 25          # holdout probe every N rounds; 0 disables
SAVE_EVERY      = 5           # checkpoint interval in rounds
"""

GENERATE = """
# 5-day slices, written under /kaggle/working/sb/train_data.
# Takes a few minutes: floor plans are generated per building.
import subprocess, sys
from pathlib import Path

SB_ROOT = Path("/kaggle/working/sb")
PY = sys.executable
SPLITS = [("train", TRAIN_WINDOWS),
          ("holdout_building", HOLDOUT_WINDOWS),
          ("holdout_climate", HOLDOUT_WINDOWS)]

for split, windows in SPLITS:
    print(f"\\n===== {split} ({windows} window(s)) =====", flush=True)
    r = subprocess.run([PY, str(SB_ROOT / "tools" / "make_scenarios.py"),
                        "--split", split, "--days", "5", "--windows", str(windows)],
                       check=False)
    if r.returncode != 0:
        raise SystemExit(f"slice generation failed for {split}")
"""

TRAIN = """
# Training runs as a SUBPROCESS on purpose: multiprocessing spawn re-imports
# __main__ in every worker, and inside a notebook __main__ is the notebook itself.
import subprocess, sys
from pathlib import Path

SB_ROOT = Path("/kaggle/working/sb")
CKPT = SB_ROOT / "checkpoints" / "ppo.pt"

cmd = [sys.executable, str(SB_ROOT / "tools" / "train_ppo.py"),
       "--base", BASE_POLICY,
       "--obs-norm",
       "--pred-coef", "0.25",
       "--zone-dyn-coef", "0.25",
       "--curriculum",
       "--steps", str(TOTAL_STEPS),
       "--workers", str(WORKERS),
       "--rollout", "256",
       "--epochs", "4",
       "--lr", "3e-4",
       "--refresh-every", "10",
       "--eval-every", str(EVAL_EVERY),
       "--eval-slices", "2",
       "--save-every", str(SAVE_EVERY),
       "--save", str(CKPT)]
if CKPT.exists():
    print("found a checkpoint -- resuming", flush=True)
    cmd += ["--resume", str(CKPT)]

print("$", " ".join(cmd), flush=True)
r = subprocess.run(cmd, check=False)
print("\\ntrainer exit code:", r.returncode, flush=True)
if r.returncode != 0:
    raise SystemExit("training failed -- scroll up for the traceback")
"""

REPORT = """
# What did we get?
import json
from pathlib import Path

SB_ROOT = Path("/kaggle/working/sb")
ck = SB_ROOT / "checkpoints"

train_log = json.loads((ck / "train_log.json").read_text())
eval_log = ck / "eval_log.json"
print(f"rounds: {len(train_log)}  env_steps: {train_log[-1]['env_steps']:,}")
print(f"mean episode return: {train_log[0].get('mean_return')} -> "
      f"{train_log[-1].get('mean_return')}")
if eval_log.exists():
    probes = json.loads(eval_log.read_text())
    print("\\nholdout probes (policy vs rule base, same slices):")
    for p in probes:
        print(f"  round {p['round']:>4}  policy {p['mean_policy']:>9.2f}  "
              f"base {p['mean_base']}  delta {p['mean_delta']}")
else:
    print("\\nno holdout probe ran (eval_every was 0, or training was too short)")

print("\\nThe checkpoint is at:", ck / "ppo.pt")
print("Download it from the Output panel, or 'Save Version' to keep it with the run.")
"""

NEXT = """
## Reading the result

Three things to look at, in this order:

1. **`on/off head weights` at the end of training** must be non-zero. They start at
   exactly 0, so any non-zero value proves the on/off part of the policy is
   actually learning rather than being silently frozen.
2. **`max |residual|`** grows from 0 as the continuous commands move off the rule
   base. A value that stays at 0 after a million steps means the gradient is not
   reaching the policy head.
3. **`delta` in the holdout probes** -- policy return minus rule-base return on the
   same slices. This is the only number that says whether it is better. Treat a
   delta smaller than the slice-to-slice spread as noise: with 2 probe slices, use
   `holdout_climate` as a second opinion before believing any improvement.

## If the session dies

Re-run the training cell. It sees the checkpoint and passes `--resume`, continuing
from the saved round. Nothing is lost except the rounds since the last
`--save-every`.

## What is deliberately not here

* No GPU. The bottleneck is a sparse triangular solve that is latency-bound; a GPU
  cannot help it (see `docs/rust-gpu-assessment.md`).
* No 30-day evaluation. The leaderboard number needs the official 30 scenarios at
  8640 steps; run `tools/run_parallel.py --steps 8640` for that, not this notebook.
"""


def build() -> dict:
    cells = [
        md(INTRO),
        md("## 1. Dependencies"),
        code(INSTALL),
        md("## 2. Unpack the trainer\n\nThe notebook carries `tools/` inside itself, "
           "so there is nothing to upload."),
        code(UNPACK.replace("__BLOB__", tools_blob())),
        md("## 3. Knobs"), code(PARAMS),
        md("## 4. Generate the 5-day slices"), code(GENERATE),
        md("## 5. Train\n\nRoughly 4.5-6 hours for 1M steps on CPU4. Checkpoints are "
           "written every `SAVE_EVERY` rounds; if the session is killed, re-run this "
           "cell and it resumes."),
        code(TRAIN),
        md("## 6. Report"), code(REPORT),
        md(NEXT),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    size = OUT.stat().st_size
    print(f"wrote {OUT}  ({size/1024:.0f} KiB, {len(nb['cells'])} cells)")
    print(f"embedded tools: {sorted(p.name for p in (ROOT / 'tools').glob('*.py'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
