"""Sim-to-Sim Hold-Out Evaluator in the Real 2D Finite-Difference Simulator.

Compares SmartMPCPolicy v10.1 vs Hetero-BC vs Hetero-SHAC on strictly held-out
scenarios (shipped_scale, building_train_8, and synthetic ASHP), with explicit
per-climate (COLD / HOT / MILD) subgroup reporting and MILD spotlight.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT_DEFAULT = ROOT / "kit"


def _resolve_kit_dir(kit_dir: Path | None = None) -> Path:
    import glob
    for cand in [
        kit_dir,
        Path(os.environ["SMARTB_KIT"]) if os.environ.get("SMARTB_KIT") else None,
        KIT_DEFAULT,
        Path("/kaggle/input/neurips-2026-smart-buildings"),
        Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
    ]:
        if cand is not None and (cand / "smart_buildings").is_dir():
            return cand
    for pat in ("/kaggle/input/*/smart_buildings", "/kaggle/input/*/*/smart_buildings", "/kaggle/input/*/*/*/smart_buildings"):
        for hit in sorted(glob.glob(pat)):
            cand = Path(hit).parent
            if (cand / "smart_buildings").is_dir():
                return cand
    return Path(kit_dir) if kit_dir is not None else KIT_DEFAULT


def _infer_climate(scenario_name: str) -> str:
    s = scenario_name.lower()
    if any(k in s for k in ("fairbanks", "minneapolis_8")):
        return "cold"
    if any(k in s for k in ("phoenix_6", "phoenix_4", "singapore")):
        return "hot"
    return "mild"


def discover_holdout_scenarios(
    suite: str = "auto",
    kit_dir: Path | None = None,
) -> list[tuple[str, str, bool, str]]:
    """Return [(scenario_name, gin_path, use_ashp, climate_group), ...]."""
    kit_p = Path(kit_dir) if kit_dir is not None else KIT_DEFAULT
    scens: list[tuple[str, str, bool, str]] = []
    manifest_p = ROOT / "eval_kaggle_aligned" / "manifest.json"

    if suite in ("shipped", "all", "auto") and manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        for e in manifest["scenarios"]:
            if e["scenario"].startswith("bldg_shp_"):
                scens.append((e["scenario"], e["gin"], False, _infer_climate(e["scenario"])))
        for e in manifest["scenarios"]:
            if e["scenario"] in ("bldg_shp_3010/fairbanks_8", "bldg_shp_3001/atlanta_1"):
                scens.append((e["scenario"], e["gin"], True, _infer_climate(e["scenario"])))

    if suite in ("train8", "all", "auto"):
        t8 = kit_p / "smart_buildings" / "training_scenarios" / "building_train_8"
        if t8.is_dir():
            for d in sorted(t8.iterdir()):
                if (d / "config.gin").exists():
                    sn = f"building_train_8/{d.name}"
                    scens.append((sn, str(d / "config.gin"), False, _infer_climate(sn)))
    return scens


def _eval_one(job: tuple[str, str, str, str | None, int, bool, str, str]) -> dict[str, Any]:
    scen_name, gin_str, label, ckpt_str, steps, use_ashp, climate, kit_str = job
    kit_p = Path(kit_str)
    os.chdir(kit_p)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(kit_p) not in sys.path:
        sys.path.insert(0, str(kit_p))

    import gin
    import torch
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    from smart_buildings.evaluate import create_building_meta_data, validate_action
    from smart_buildings.smart_control.environment import hybrid_action_environment
    from smart_buildings.smart_control.simulator import air_source_heat_pump  # noqa: F401
    from tools.hetero_policy import HeteroAttentionPolicyWrapper, HeteroHLMPCWrapper
    from tools.smart_mpc import SmartMPCPolicy

    gp = Path(gin_str)
    txt = gp.read_text(encoding="utf-8")
    if use_ashp:
        txt = re.sub(
            r"hvac/Boiler:[\s\S]*?hvac/HotWaterSystem:\s*pump = @hvac/WaterPump\(\)\s*heat_source = @hvac/Boiler\(\)",
            "hvac/AirSourceHeatPump:\n  supply_water_temperature_setpoint = %supply_water_temperature_setpoint\n  max_heating_capacity_w = 180000.0\n  nominal_cop = 3.2\n\nhvac/HotWaterSystem:\n  pump = @hvac/WaterPump()\n  heat_source = @hvac/AirSourceHeatPump()",
            txt,
        )
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config(txt)

    env = hybrid_action_environment.HybridActionEnvironment()
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, gp.parent)
    spec = env.action_spec()

    if ckpt_str is None:
        pol = SmartMPCPolicy(meta, None)
    elif label.startswith("hl"):
        pol = HeteroHLMPCWrapper(meta, None, ckpt_path=ckpt_str, macro_steps=6, device="cpu")
    else:
        pol = HeteroAttentionPolicyWrapper(meta, None, ckpt_path=ckpt_str, device="cpu")

    ts = env.reset()
    obs = ts.observation if hasattr(ts, "observation") else ts[0]
    r_sum = comf_s = ec_s = 0.0
    t_pol = 0.0
    for _ in range(steps):
        tp0 = time.perf_counter()
        raw = pol.get_action(obs)
        t_pol += time.perf_counter() - tp0
        act = validate_action(raw, spec)
        res = env.step(act)
        obs, r = (res.observation, float(res.reward)) if hasattr(res, "observation") else (res[0], float(res[1]))
        r_sum += r
        ri = env.get_reward_info()
        rr = env.reward_function.compute_reward(ri)
        comf_s += abs(0.6 * float(rr.normalized_productivity_regret))
        ec_s += abs(0.2 * float(rr.normalized_energy_cost)) + abs(0.2 * float(rr.normalized_carbon_emission))

    guard = getattr(pol, "guardrail_triggers", 0)
    return {
        "scenario": scen_name + ("_ASHP" if use_ashp else ""),
        "label": label,
        "climate": climate,
        "score": abs(r_sum) / steps,
        "comf": comf_s / steps,
        "ec": ec_s / steps,
        "ms_step": 1000.0 * t_pol / steps,
        "guard": guard,
    }


def eval_ckpt_fdm_by_climate(
    ckpt_path: str | Path,
    steps: int = 1440,
    workers: int = 4,
    suite: str = "auto",
    kit_dir: Path | None = None,
    label: str = "eval",
) -> dict[str, Any]:
    """Evaluate a checkpoint in the real 2D FDM simulator and return per-climate summary."""
    kit_p = _resolve_kit_dir(kit_dir)

    scens = discover_holdout_scenarios(suite=suite, kit_dir=kit_p)
    if not scens:
        raise FileNotFoundError(f"No hold-out scenarios found under kit_dir={kit_p} (suite={suite})")

    jobs = [(sn, gp, label, str(ckpt_path), steps, ua, cl, str(kit_p)) for sn, gp, ua, cl in scens]
    cwd_saved = os.getcwd()
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            results = list(ex.map(_eval_one, jobs))
    finally:
        os.chdir(cwd_saved)

    by_cl: dict[str, list[float]] = {"cold": [], "hot": [], "mild": []}
    per_s: dict[str, dict[str, float]] = {}
    mild_detail: dict[str, dict[str, float]] = {}
    for r in results:
        by_cl[r["climate"]].append(r["score"])
        per_s[r["scenario"]] = {"score": r["score"], "comf": r["comf"], "ec": r["ec"], "climate": r["climate"]}
        if any(k in r["scenario"] for k in ("atlanta_1", "denver_5", "minneapolis_5", "denver_6")):
            mild_detail[r["scenario"]] = {"score": r["score"], "comf": r["comf"]}

    return {
        "overall": float(np.mean([r["score"] for r in results])),
        "cold": float(np.mean(by_cl["cold"])) if by_cl["cold"] else 0.0,
        "hot": float(np.mean(by_cl["hot"])) if by_cl["hot"] else 0.0,
        "mild": float(np.mean(by_cl["mild"])) if by_cl["mild"] else 0.0,
        "mild_detail": mild_detail,
        "per_scenario": per_s,
    }


def eval_hl_ckpt_fdm_by_climate(
    ckpt_path: str | Path,
    steps: int = 1440,
    workers: int = 4,
    suite: str = "auto",
    kit_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a HeteroHLResidualPolicy checkpoint + SmartMPCPolicy in real 2D FDM."""
    return eval_ckpt_fdm_by_climate(
        ckpt_path=ckpt_path, steps=steps, workers=workers, suite=suite, kit_dir=kit_dir, label="hl_eval"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1440, help="Steps per scenario (1440=5d, 8640=30d)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bc-ckpt", type=str, default=str(ROOT / "checkpoints" / "hetero_bc.pt"))
    ap.add_argument("--shac-ckpt", type=str, default=str(ROOT / "checkpoints" / "hetero_shac.pt"))
    ap.add_argument("--suite", choices=["shipped", "train8", "all", "auto"], default="shipped")
    ap.add_argument("--kit-dir", type=Path, default=None)
    args = ap.parse_args()

    kit_p = _resolve_kit_dir(args.kit_dir)

    scens = discover_holdout_scenarios(suite=args.suite, kit_dir=kit_p)
    models: list[tuple[str, str | None]] = [("MPC_v10.1", None)]
    if Path(args.bc_ckpt).exists():
        models.append(("Hetero_BC", args.bc_ckpt))
    if Path(args.shac_ckpt).exists():
        models.append(("Hetero_SHAC", args.shac_ckpt))

    jobs = [(sn, gp, lbl, ck, args.steps, ua, cl, str(kit_p)) for sn, gp, ua, cl in scens for lbl, ck in models]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        results = list(ex.map(_eval_one, jobs))

    by_sl = {(r["scenario"], r["label"]): r for r in results}
    s_names = [(sn + ("_ASHP" if ua else ""), cl) for sn, _, ua, cl in scens]
    hdr = f"{'Scenario':32s} | {'Clim':4s} | " + " | ".join(f"{lbl:>18s}" for lbl, _ in models)
    print("\n" + hdr)
    print("-" * len(hdr))
    for sn, cl in s_names:
        cols = [f"{by_sl[(sn, lbl)]['score']:.5f}({by_sl[(sn, lbl)]['comf']:.4f})" for lbl, _ in models]
        print(f"{sn:32s} | {cl:4s} | " + " | ".join(f"{c:>18s}" for c in cols))
    print("-" * len(hdr))
    for cl_lbl in ("cold", "hot", "mild"):
        sub = [sn for sn, cl in s_names if cl == cl_lbl]
        if not sub:
            continue
        cols = [f"{np.mean([by_sl[(sn, lbl)]['score'] for sn in sub]):.5f}({np.mean([by_sl[(sn, lbl)]['comf'] for sn in sub]):.4f})" for lbl, _ in models]
        print(f"{'SUBGROUP_' + cl_lbl.upper():32s} | {cl_lbl:4s} | " + " | ".join(f"{c:>18s}" for c in cols))
    means = []
    for lbl, _ in models:
        m_s = np.mean([by_sl[(sn, lbl)]["score"] for sn, _ in s_names])
        m_ms = np.mean([by_sl[(sn, lbl)]["ms_step"] for sn, _ in s_names])
        means.append(f"{m_s:.5f} ({m_ms:.2f}ms)")
    print(f"{'MEAN-ALL':32s} | {'all':4s} | " + " | ".join(f"{m:>18s}" for m in means))

    # Mild spotlight
    mild_spot = [sn for sn, _ in s_names if any(k in sn for k in ("atlanta_1", "denver_5", "minneapolis_5", "denver_6"))]
    if mild_spot:
        print("\n=== MILD CLIMATE SPOTLIGHT (atlanta_1 / denver_5 / minneapolis_5) ===")
        for sn in mild_spot:
            cols = [f"{by_sl[(sn, lbl)]['score']:.5f}(COMF={by_sl[(sn, lbl)]['comf']:.4f})" for lbl, _ in models]
            print(f"  {sn:30s} | " + " | ".join(f"{c:>24s}" for c in cols))
    print(f"Total eval wall time: {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
