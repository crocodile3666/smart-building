"""Generate Kaggle Dual-T4 GPU Training Notebook (Phase 1 30d BC + Phase 2 torchrun DDP SHAC)."""
from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle_shac_2xt4.ipynb"
MODULES = (
    "paths.py",
    "features.py",
    "smart_mpc.py",
    "hetero_policy.py",
    "diff_building_env.py",
    "diff_mpc_layer.py",
    "collect_bc_dataset.py",
    "train_hetero_bc.py",
    "train_hetero_shac.py",
    "train_hetero_hl_shac.py",
    "eval_hetero_real.py",
    "physics_oracle_solver.py",
)


def _blob() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in MODULES:
            z.write(ROOT / "tools" / name, arcname=f"tools/{name}")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


CELL_INTRO = """
# Smart Buildings — High-Level Residual SHAC over Differentiable `MPC_v10.1`

- **Accelerator**: Select **GPU T4 x2** (15 GB VRAM × 2).
- **Dataset**: Attached `smart-buildings-hetero-30d` (`diff_physics_lib.pt`).
- **Training Pipeline**:
  1. Zero-initialized `HeteroHLResidualPolicy` (`iter=0` is bit-for-bit identical to `SmartMPCPolicy v10.1`).
  2. `torchrun` Dual-T4 DDP HL-SHAC (`B = 512 / GPU = 1024` parallel buildings, `macro_steps=6` = 30-min HL control, `H=36` × `chunks=4` = 144 steps, `diff_mpc_step` + 1-step-lagged `BatchedDiffBuildingEnv`, `critic_warmup=50`, zero-anchor L2 `beta: 0.02 -> 0.002`, strict non-degradation FDM gate `tol=0.01`).
"""

CELL_SETUP = '''
import argparse
import base64, importlib, io, os, shutil, subprocess, sys, zipfile
from pathlib import Path

def _ensure(pkg, mod):
    try:
        importlib.import_module(mod)
        print(f"{pkg:14s} already present")
    except ImportError:
        print(f"{pkg:14s} installing ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        print(f"{pkg:14s} installed")

for _pkg, _mod in [("gin-config", "gin"), ("holidays", "holidays")]:
    _ensure(_pkg, _mod)

WORK = Path("/kaggle/working")
SB_DIR = WORK / "sb_shac"
SB_DIR.mkdir(parents=True, exist_ok=True)

TOOLS_B64 = """__BLOB__"""
with zipfile.ZipFile(io.BytesIO(base64.b64decode(TOOLS_B64))) as z:
    z.extractall(SB_DIR)
os.environ["SMARTB_ROOT"] = str(SB_DIR)
os.environ["PYTHONPATH"] = str(SB_DIR)
if str(SB_DIR) not in sys.path:
    sys.path.insert(0, str(SB_DIR))
print("Extracted:", sorted(p.name for p in (SB_DIR / "tools").glob("*.py")))

# Discover attached Kaggle dataset
DATA_DIR = None
for cand in [
    Path("/kaggle/input/smart-buildings-hetero-30d"),
    *sorted(Path("/kaggle/input").glob("*hetero*")),
    *[p.parent for p in sorted(Path("/kaggle/input").rglob("diff_physics_lib.pt"))],
]:
    if (cand / "diff_physics_lib.pt").is_file():
        DATA_DIR = cand
        break
assert DATA_DIR is not None, f"Dataset not found under /kaggle/input: {list(Path('/kaggle/input').iterdir())}"
os.environ["SB_DATA_DIR"] = str(DATA_DIR)
print("DATA_DIR =", DATA_DIR, [p.name for p in DATA_DIR.iterdir()])

import torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
subprocess.run(["nvidia-smi"], check=False)
'''

CELL_BC = '''
print("Skipping Phase 1 BC/DAgger: HeteroHLResidualPolicy is zero-initialized (iter=0 == exact MPC_v10.1).")
'''

CELL_SHAC = '''
import os, subprocess, sys, time
from pathlib import Path
import torch

DATA_DIR = Path(os.environ["SB_DATA_DIR"])
N_GPU = max(torch.cuda.device_count(), 1)
LATEST_CKPT = Path("/kaggle/working/ckpt_latest.pt")

env = os.environ.copy()
env["NCCL_P2P_DISABLE"] = "1"
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
env["PYTHONPATH"] = "/kaggle/working/sb_shac"
env["SMARTB_ROOT"] = "/kaggle/working/sb_shac"

cmd = [
    "torchrun", "--standalone", f"--nproc_per_node={N_GPU}",
    "/kaggle/working/sb_shac/tools/train_hetero_hl_shac.py",
    "--lib", str(DATA_DIR / "diff_physics_lib.pt"),
    "--out", "/kaggle/working/best_hl_e2e.pt",
    "--latest-ckpt", str(LATEST_CKPT),
    "--log", "/kaggle/working/hetero_hl_shac_log.json",
    "--batch-size", "512",
    "--horizon", "36",
    "--rollout-chunks", "4",
    "--macro-steps", "6",
    "--iters", "2000",
    "--actor-lr", "3e-4",
    "--actor-lr-min", "2e-5",
    "--critic-lr", "1e-3",
    "--critic-warmup", "50",
    "--beta-start", "0.02",
    "--beta-end", "0.002",
    "--tau-start", "1.0",
    "--tau-end", "0.3",
    "--tau-anneal-iters", "400",
    "--comf-margin-k", "0.10",
    "--comf-weight-scale", "1.0",
    "--asym-dr-lo", "0.95",
    "--asym-dr-hi", "1.15",
    "--eval-every", "25",
    "--val-steps", "576",
    "--fdm-eval-every", "200",
    "--fdm-steps", "1440",
    "--fdm-workers", "4",
    "--fdm-tol", "0.01",
    "--amp-fp16",
    "--compile",
    "--fixed-nz-max", "96",
    "--fixed-na-max", "10",
    "--save-interval-min", "30",
]
if LATEST_CKPT.is_file():
    cmd.extend(["--resume", str(LATEST_CKPT)])

print(f"Launching Dual-T4 DDP HL-Residual SHAC ({N_GPU} GPUs x B=512 = {N_GPU*512} parallel buildings)...")
mon = subprocess.Popen(
    ["bash", "-c", "while true; do nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used --format=csv,noheader; sleep 60; done"],
    stdout=sys.stdout, stderr=sys.stderr,
)
try:
    subprocess.run(cmd, env=env, check=True)
finally:
    mon.terminate()
'''

CELL_ABLATION = '''
# Optional: Independent Dual-T4 Sweep (zero DDP communication, 2.0x throughput)
RUN_ABLATION = False
if RUN_ABLATION:
    import os, subprocess
    from pathlib import Path
    DATA_DIR = Path(os.environ["SB_DATA_DIR"])
    base = [
        "python3", "/kaggle/working/sb_shac/tools/train_hetero_shac.py",
        "--lib", str(DATA_DIR / "diff_physics_lib.pt"),
        "--bc-ckpt", "/kaggle/working/hetero_bc_30d.pt",
        "--batch-size", "1024", "--rollout-chunks", "4", "--iters", "250",
        "--amp-fp16", "--compile", "--fixed-nz-max", "96", "--fixed-na-max", "10",
    ]
    e0, e1 = os.environ.copy(), os.environ.copy()
    e0["CUDA_VISIBLE_DEVICES"] = "0"
    e1["CUDA_VISIBLE_DEVICES"] = "1"
    p0 = subprocess.Popen(base + ["--horizon", "36", "--beta-start", "0.10", "--out", "/kaggle/working/abl_h36_b10.pt"], env=e0)
    p1 = subprocess.Popen(base + ["--horizon", "48", "--beta-start", "0.05", "--out", "/kaggle/working/abl_h48_b05.pt"], env=e1)
    p0.wait(); p1.wait()
'''

CELL_VERIFY = '''
import json
from pathlib import Path
import torch

log_p = Path("/kaggle/working/hetero_hl_shac_log.json")
for name in ("best_hl_e2e.pt", "best_hl_e2e_diff.pt", "best_hl_e2e_last.pt"):
    p = Path("/kaggle/working") / name
    if p.is_file():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        print(f"{name}: iter={ck.get('iter')} fdm={ck.get('fdm')} diff={ck.get('diff')} val={ck.get('val')}")
    else:
        print(f"{name}: not found")
if log_p.is_file():
    logs = json.loads(log_p.read_text())
    fdm_rows = [r for r in logs if r.get("fdm") is not None]
    print("Total logged eval rows:", len(logs), "| start val:", logs[0].get("val"), "| final val:", logs[-1].get("val"))
    if fdm_rows:
        print("Latest FDM row:", fdm_rows[-1]["iter"], fdm_rows[-1]["fdm"])
'''


CELL_INTRO_E2E = """
# Smart Buildings — Physics-Decoded Zone-GRU + Zone-GAT Dual-T4 DDP SHAC (H=48, Multi-Day)

- **Accelerator**: Select **GPU T4 x2** (15 GB VRAM × 2).
- **Dataset**: Attached `smart-buildings-hetero-30d` (`diff_physics_lib.pt`).
- **Training Pipeline**:
  1. GPU on-policy distillation warm-start against differentiable `MPC_v10.1` (`250` iters) for `HeteroBuildingPolicy` (16-dim Per-Zone GRU + Sparse Zone↔Zone GAT + 5-step Differentiable Physics Decoder with slow slab coupling $g_m(T_{\\text{tgt}} - T_{\\text{ema}})$).
  2. `torchrun` Dual-T4 DDP SHAC (`B = 256 / GPU = 512` parallel buildings, `H = 48` = 4h BPTT with detached policy obs & gradient checkpointing every `12` steps, `rollout_chunks = 3` = 12h cross-chunk TD($\\lambda$) Critic, `ep_chunks = 18` = 72h continuous multi-day state, `iters = 600`, `actor_lr = 1e-4`, `max_grad_skip = 500.0`, `tau: 1.0 -> 0.3` in `200` iters, `beta: 0.05 -> 0.0` at 50% iters, FDM eval every `100` iters).
"""

CELL_BC_E2E = '''
print("Using fast GPU on-policy MPC distillation warm-start inside train_hetero_shac.py (--mpc-distill-iters 250).")
'''

CELL_SHAC_E2E = '''
import os, subprocess, sys
from pathlib import Path
import torch

DATA_DIR = Path(os.environ["SB_DATA_DIR"])
N_GPU = max(torch.cuda.device_count(), 1)
LATEST_CKPT = Path("/kaggle/working/ckpt_e2e_latest.pt")

env = os.environ.copy()
env["NCCL_P2P_DISABLE"] = "1"
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
env["PYTHONPATH"] = "/kaggle/working/sb_shac"
env["SMARTB_ROOT"] = "/kaggle/working/sb_shac"

cmd = [
    "torchrun", "--standalone", f"--nproc_per_node={N_GPU}",
    "/kaggle/working/sb_shac/tools/train_hetero_shac.py",
    "--lib", str(DATA_DIR / "diff_physics_lib.pt"),
    "--mpc-distill-iters", "250",
    "--out", "/kaggle/working/best_e2e.pt",
    "--latest-ckpt", str(LATEST_CKPT),
    "--log", "/kaggle/working/hetero_shac_log.json",
    "--batch-size", "256",
    "--horizon", "48",
    "--rollout-chunks", "3",
    "--ep-chunks", "18",
    "--ckpt-seg", "12",
    "--iters", "600",
    "--actor-lr", "1e-4",
    "--actor-lr-min", "1e-5",
    "--max-grad-skip", "500.0",
    "--critic-lr", "1e-3",
    "--critic-warmup", "50",
    "--beta-start", "0.05",
    "--beta-end", "0.0",
    "--beta-zero-frac", "0.5",
    "--tau-start", "1.0",
    "--tau-end", "0.3",
    "--tau-anneal-iters", "200",
    "--comf-margin-k", "0.0",
    "--comf-weight-scale", "1.0",
    "--asym-dr-lo", "0.95",
    "--asym-dr-hi", "1.10",
    "--eval-every", "25",
    "--val-steps", "576",
    "--fdm-eval-every", "100",
    "--fdm-steps", "1440",
    "--fdm-workers", "4",
    "--fdm-tol", "0.02",
    "--fdm-mild-cap", "0.0",
    "--amp-fp16",
    "--compile",
    "--fixed-nz-max", "96",
    "--fixed-na-max", "10",
    "--save-interval-min", "30",
]
if LATEST_CKPT.is_file():
    cmd.extend(["--resume", str(LATEST_CKPT)])

print(f"Launching Dual-T4 DDP E2E Phys-Decoded SHAC ({N_GPU} GPUs x B=256 = {N_GPU*256} parallel buildings, H=72)...")
mon = subprocess.Popen(
    ["bash", "-c", "while true; do nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used --format=csv,noheader; sleep 60; done"],
    stdout=sys.stdout, stderr=sys.stderr,
)
try:
    subprocess.run(cmd, env=env, check=True)
finally:
    mon.terminate()
'''

CELL_VERIFY_E2E = '''
import json
from pathlib import Path
import torch

log_p = Path("/kaggle/working/hetero_shac_log.json")
for name in ("best_e2e.pt", "best_e2e_diff.pt", "best_e2e_last.pt"):
    p = Path("/kaggle/working") / name
    if p.is_file():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        print(f"{name}: iter={ck.get('iter')} fdm={ck.get('fdm')} val={ck.get('val')} best_diff={ck.get('best_diff_val')} best_fdm={ck.get('best_fdm_val')}")
    else:
        print(f"{name}: not found")
if log_p.is_file():
    logs = json.loads(log_p.read_text())
    fdm_rows = [r for r in logs if r.get("fdm_val") is not None]
    print("Total logged iters:", len(logs), "| final best_diff:", logs[-1].get("best_diff_val"), "| final best_fdm:", logs[-1].get("best_fdm_val"))
    if fdm_rows:
        print("Latest FDM row:", fdm_rows[-1]["iter"], fdm_rows[-1]["fdm_val"])
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["e2e", "hl"], default="e2e")
    args = ap.parse_args()

    if args.mode == "hl":
        out_path = OUT
        cells = [
            _md(CELL_INTRO),
            _md("## 1. Setup & Hardware Check"), _code(CELL_SETUP.replace("__BLOB__", _blob())),
            _md("## 2. Phase 1: Full 30-Day BC + 3-Round Masked DAgger (FP16 Tensor Core)"), _code(CELL_BC),
            _md("## 3. Phase 2: Dual-T4 DDP SHAC (`torchrun`, B=512/GPU, FP16+FP32 Jacobi Lock, `torch.compile` default)"), _code(CELL_SHAC),
            _md("## 4. Optional Independent Dual-T4 Sweep"), _code(CELL_ABLATION),
            _md("## 5. Verify Best Checkpoint & Learning Curve"), _code(CELL_VERIFY),
        ]
    else:
        out_path = ROOT / "notebooks" / "kaggle_e2e_phys_shac_2xt4.ipynb"
        cells = [
            _md(CELL_INTRO_E2E),
            _md("## 1. Setup & Hardware Check"), _code(CELL_SETUP.replace("__BLOB__", _blob())),
            _md("## 2. Phase 1: GPU On-Policy MPC Distillation Warm-Start"), _code(CELL_BC_E2E),
            _md("## 3. Phase 2: Dual-T4 DDP E2E Phys-Decoded SHAC (`H=72`, Multi-Day, Zone-GRU + Zone-GAT)"), _code(CELL_SHAC_E2E),
            _md("## 4. Verify Best Checkpoint & Learning Curve"), _code(CELL_VERIFY_E2E),
        ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size/1024:.1f} KiB, {len(nb['cells'])} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
