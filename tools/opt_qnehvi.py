#!/usr/bin/env python3
"""Zero-leakage 3-Climate qNEHVI Multi-Objective Bayesian Optimizer for SmartMPCPolicy v8.4.

Optimizes 14 continuous physical/context parameters (including online MRS Pareto
relaxation & per-zone linear context trim weights) across 3 climate objectives:
  - Cold: building_train_1/fairbanks_1, building_train_4/fairbanks_4,
          building_train_7/fairbanks_7, building_train_8/fairbanks_8
  - Hot:  building_train_1/phoenix_5, building_train_2/phoenix_6,
          building_train_8/phoenix_4, building_train_7/singapore_6
  - Mild: building_train_8/atlanta_1, building_train_1/atlanta_2,
          building_train_7/denver_5, building_train_8/denver_6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

ROOT = Path(r"D:\smart-building")
KIT = ROOT / "kit"
OUT_LOG = ROOT / "eval_kaggle_aligned" / "results" / "qnehvi_v84_log.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

SLICES: list[tuple[str, str]] = [
    # Cold (4)
    ("cold", str(KIT / "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin")),
    ("cold", str(KIT / "smart_buildings/training_scenarios/building_train_4/fairbanks_4/config.gin")),
    ("cold", str(KIT / "smart_buildings/training_scenarios/building_train_7/fairbanks_7/config.gin")),
    ("cold", str(KIT / "smart_buildings/training_scenarios/building_train_8/fairbanks_8/config.gin")),
    # Hot (4)
    ("hot", str(KIT / "smart_buildings/training_scenarios/building_train_1/phoenix_5/config.gin")),
    ("hot", str(KIT / "smart_buildings/training_scenarios/building_train_2/phoenix_6/config.gin")),
    ("hot", str(KIT / "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin")),
    ("hot", str(KIT / "smart_buildings/training_scenarios/building_train_7/singapore_6/config.gin")),
    # Mild (4)
    ("mild", str(KIT / "smart_buildings/training_scenarios/building_train_8/atlanta_1/config.gin")),
    ("mild", str(KIT / "smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin")),
    ("mild", str(KIT / "smart_buildings/training_scenarios/building_train_7/denver_5/config.gin")),
    ("mild", str(KIT / "smart_buildings/training_scenarios/building_train_8/denver_6/config.gin")),
]

PARAM_SPEC: list[tuple[str, float, float]] = [
    ("mrs_gain", 0.0, 1.5),
    ("mrs_max_k", 0.0, 0.50),
    ("comf_w", 0.75, 1.40),
    ("tgt_buf_day", 0.01, 0.08),
    ("ext_tight_cold", 0.0, 0.90),
    ("ext_tight_hot", 0.0, 0.90),
    ("pre_margin_h", 0.00, 0.35),
    ("pre_margin_c", 0.00, 0.30),
    ("bias_gain", 0.35, 0.95),
    ("water_cold_sp", 330.0, 348.0),
    ("water_mild_sp", 314.0, 330.0),
    ("wh_ext", -0.15, 0.15),
    ("wh_cold", -0.15, 0.15),
    ("wc_hot", -0.15, 0.15),
]


def eval_one_slice(args: tuple[str, str, dict[str, float], int]) -> tuple[str, float]:
    regime, gin_str, params, steps = args
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
    from tools.smart_mpc import SmartMPCPolicy

    gin_path = Path(gin_str)
    env = load_hybrid_environment(gin_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    pol = SmartMPCPolicy(meta, spec, params=params)
    ts = env.reset()
    obs = ts.observation if hasattr(ts, "observation") else ts[0]
    r_sum = 0.0
    for _ in range(steps):
        act = validate_action(pol.get_action(obs), spec)
        res = env.step(act)
        obs = res.observation if hasattr(res, "observation") else res[0]
        r_sum += float(res.reward) if hasattr(res, "reward") else float(res[1])
    env.close()
    return regime, abs(r_sum / steps)


def eval_params_batch(ex: ProcessPoolExecutor, params: dict[str, float], steps: int) -> tuple[float, float, float]:
    jobs = [(reg, gp, params, steps) for reg, gp in SLICES]
    by_reg: dict[str, list[float]] = {"cold": [], "hot": [], "mild": []}
    for reg, sc in ex.map(eval_one_slice, jobs):
        by_reg[reg].append(sc)
    return float(np.mean(by_reg["cold"])), float(np.mean(by_reg["hot"])), float(np.mean(by_reg["mild"]))


def decode_unit(u: np.ndarray) -> dict[str, float]:
    return {name: float(lo + np.clip(val, 0.0, 1.0) * (hi - lo)) for val, (name, lo, hi) in zip(u, PARAM_SPEC)}


def encode_params(p: dict[str, float]) -> np.ndarray:
    return np.array([np.clip((p[name] - lo) / (hi - lo), 0.0, 1.0) for name, lo, hi in PARAM_SPEC], dtype=np.float64)


def pareto_mask(Y: np.ndarray) -> np.ndarray:
    n = Y.shape[0]
    is_nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_nd[i]:
            continue
        dom = np.all(Y <= Y[i], axis=1) & np.any(Y < Y[i], axis=1)
        if np.any(dom):
            is_nd[i] = False
    return is_nd


def area_2d(pts_2d: np.ndarray, rx: float, ry: float) -> float:
    if len(pts_2d) == 0:
        return 0.0
    pts = pts_2d[np.argsort(pts_2d[:, 0], kind="mergesort")]
    front = []
    best_y = ry
    for x, y in pts:
        if x < rx and y < best_y:
            front.append((x, y))
            best_y = y
    if not front:
        return 0.0
    area = 0.0
    for idx, (x, y) in enumerate(front):
        nx = front[idx + 1][0] if idx + 1 < len(front) else rx
        area += (nx - x) * (ry - y)
    return float(area)


def hv_3d(pts: np.ndarray, ref: np.ndarray) -> float:
    if len(pts) == 0:
        return 0.0
    valid = pts[np.all(pts < ref, axis=1)]
    if len(valid) == 0:
        return 0.0
    order = np.argsort(valid[:, 2], kind="mergesort")
    valid = valid[order]
    hv = 0.0
    rx, ry, rz = float(ref[0]), float(ref[1]), float(ref[2])
    n = len(valid)
    for i in range(n):
        z_cur = float(valid[i, 2])
        z_nxt = float(valid[i + 1, 2]) if i + 1 < n else rz
        if z_nxt > z_cur:
            hv += (z_nxt - z_cur) * area_2d(valid[: i + 1, :2], rx, ry)
    return float(hv)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--init-sobol", type=int, default=15)
    ap.add_argument("--bo-iters", type=int, default=40)
    ap.add_argument("--mc-samples", type=int, default=16)
    ap.add_argument("--n-cands", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT_LOG)
    args = ap.parse_args()

    from tools.smart_mpc import DEFAULT_PARAMS

    rng = np.random.default_rng(args.seed)
    d = len(PARAM_SPEC)
    sobol = qmc.Sobol(d=d, scramble=True, seed=args.seed)
    X_init = sobol.random(args.init_sobol)

    X_hist: list[np.ndarray] = []
    Y_raw_hist: list[tuple[float, float, float]] = []
    Y_norm_hist: list[np.ndarray] = []
    logs: list[dict] = []
    ref = np.array([1.05, 1.05, 1.05], dtype=np.float64)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        # Iter 0: exact v8.3 anchor
        t0 = time.perf_counter()
        u0 = encode_params(DEFAULT_PARAMS)
        p0 = decode_unit(u0)
        b_cold, b_hot, b_mild = eval_params_batch(ex, p0, args.steps)
        base_raw = np.array([b_cold, b_hot, b_mild], dtype=np.float64)
        X_hist.append(u0)
        Y_raw_hist.append((b_cold, b_hot, b_mild))
        Y_norm_hist.append(np.ones(3, dtype=np.float64))
        hv0 = hv_3d(np.ones((1, 3)), ref)
        w0 = time.perf_counter() - t0
        print(
            f"[iter  0] v8.3 anchor | cold={b_cold:.5f} hot={b_hot:.5f} mild={b_mild:.5f} | "
            f"y=[1.0000, 1.0000, 1.0000] | hv={hv0:.6f} | {w0:.1f}s",
            flush=True,
        )
        logs.append({
            "iter": 0, "phase": "anchor", "params": p0,
            "raw": [b_cold, b_hot, b_mild], "norm": [1.0, 1.0, 1.0],
            "hv": hv0, "time_s": w0,
        })

        total_iters = args.init_sobol + args.bo_iters
        for it in range(1, total_iters + 1):
            t_it = time.perf_counter()
            if it <= args.init_sobol:
                phase = "sobol"
                u_next = X_init[it - 1]
            else:
                phase = "qnehvi"
                X_arr = np.vstack(X_hist)
                Y_arr = np.vstack(Y_norm_hist)
                gps = []
                for obj_i in range(3):
                    kern = ConstantKernel(1.0, (1e-3, 10.0)) * Matern(
                        length_scale=np.ones(d), length_scale_bounds=(0.05, 5.0), nu=2.5
                    ) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-7, 1e-2))
                    gp = GaussianProcessRegressor(
                        kernel=kern, normalize_y=True, n_restarts_optimizer=2, random_state=args.seed + it * 7 + obj_i
                    )
                    gp.fit(X_arr, Y_arr[:, obj_i])
                    gps.append(gp)

                pm = pareto_mask(Y_arr)
                X_par = X_arr[pm]
                Y_par = Y_arr[pm]

                # Candidate pool: global Sobol + local perturbations around Pareto front
                n_glob = args.n_cands // 2
                n_loc = args.n_cands - n_glob
                c_sobol = qmc.Sobol(d=d, scramble=True, seed=args.seed + it * 13)
                C_glob = c_sobol.random(n_glob)
                idx_par = rng.integers(0, len(X_par), size=n_loc)
                sigmas = np.where((np.arange(n_loc) % 2) == 0, 0.08, 0.20)[:, None]
                C_loc = np.clip(X_par[idx_par] + rng.normal(0.0, 1.0, size=(n_loc, d)) * sigmas, 0.0, 1.0)
                Cands = np.vstack([C_glob, C_loc])

                means = np.zeros((len(Cands), 3), dtype=np.float64)
                stds = np.zeros((len(Cands), 3), dtype=np.float64)
                for obj_i in range(3):
                    m, s = gps[obj_i].predict(Cands, return_std=True)
                    means[:, obj_i] = m
                    stds[:, obj_i] = np.maximum(s, 1e-6)

                # Posterior samples of Pareto front (qNEHVI noisy baseline) + candidates
                Z_par = rng.normal(0.0, 1.0, size=(args.mc_samples, len(Y_par), 3))
                Z_cand = rng.normal(0.0, 1.0, size=(args.mc_samples, len(Cands), 3))
                par_std = np.zeros_like(Y_par)
                for obj_i in range(3):
                    _, ps = gps[obj_i].predict(X_par, return_std=True)
                    par_std[:, obj_i] = np.maximum(ps, 1e-6)

                # Fast pre-filter: keep top 256 candidates by optimistic scalarized LCB
                lcb = means.mean(axis=1) - 1.5 * stds.mean(axis=1)
                top_idx = np.argsort(lcb)[:256]

                ehvi = np.zeros(len(top_idx), dtype=np.float64)
                for s_i in range(args.mc_samples):
                    yp_s = Y_par + Z_par[s_i] * par_std
                    yp_s = yp_s[pareto_mask(yp_s)]
                    base_hv_s = hv_3d(yp_s, ref)
                    for ci_pos, ci in enumerate(top_idx):
                        yc = means[ci] + Z_cand[s_i, ci] * stds[ci]
                        if np.all(yc < ref):
                            hv_c = hv_3d(np.vstack([yp_s, yc]), ref)
                            if hv_c > base_hv_s:
                                ehvi[ci_pos] += (hv_c - base_hv_s)
                ehvi /= args.mc_samples
                best_ci = top_idx[int(np.argmax(ehvi))]
                u_next = Cands[best_ci]

            p_next = decode_unit(u_next)
            rc, rh, rm = eval_params_batch(ex, p_next, args.steps)
            yn = np.array([rc, rh, rm], dtype=np.float64) / base_raw
            X_hist.append(u_next)
            Y_raw_hist.append((rc, rh, rm))
            Y_norm_hist.append(yn)

            Y_all = np.vstack(Y_norm_hist)
            pm = pareto_mask(Y_all)
            hv_now = hv_3d(Y_all[pm], ref)
            w_it = time.perf_counter() - t_it
            star = " *PARETO*" if pm[-1] else ""
            print(
                f"[iter {it:2d}/{total_iters}] {phase:6s} | cold={rc:.5f} hot={rh:.5f} mild={rm:.5f} | "
                f"y=[{yn[0]:.4f},{yn[1]:.4f},{yn[2]:.4f}] | hv={hv_now:.6f}{star} | {w_it:.1f}s",
                flush=True,
            )
            logs.append({
                "iter": it, "phase": phase, "params": p_next,
                "raw": [rc, rh, rm], "norm": yn.tolist(),
                "hv": hv_now, "is_pareto": bool(pm[-1]), "time_s": w_it,
            })

            # Persist checkpoint after every iteration
            pareto_rows = [logs[i] for i in range(len(logs)) if pm[i]]
            args.out.write_text(
                json.dumps({"base_raw": base_raw.tolist(), "pareto": pareto_rows, "logs": logs}, indent=2),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
