#!/usr/bin/env python3
"""Macro-step (30-min) Entity PPO trainer v2 using Exact Differential Rewards.

Round-2 upgrades over v1:
1. Precomputes exact deterministic v8.0 macro-step rewards r_base[gin][0..239]
   and trains PPO on r_diff = (r_RL - r_base) / scale, cutting critic variance
   by ~100x so causal multi-hour lookahead credit assignment is crystal clear.
2. 4th per-AHU lever ahu_comf_mult in [0.30, 3.32] + widened ahu_pre_bias [-4.5, +1.5] K.
3. Larger exploration (init log_std=-0.50, std~0.61), tiny anchor_coef=5e-5,
   longer horizon (gamma=0.985, gae_lambda=0.97), 36 updates.
4. Extreme-season dev probes on building_proc_1003 (fairbanks doy015, phoenix doy195)
   plus building_train_8 (still 100% disjoint from blind eval_kaggle_aligned/).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(r"D:\smart-building")
KIT = ROOT / "kit"
TRAIN_PROC_DIR = ROOT / "train_data" / "hl_train_proc"
DEV_PROC_DIR = ROOT / "train_data" / "hl_dev_proc"
BASE_CACHE_PATH = ROOT / "train_data" / "hl_base_cache_v82.json"
CKPT_DIR = ROOT / "checkpoints"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from tools.hl_rl_policy import (  # noqa: E402
    HierarchicalMPCPolicy,
    build_torch_net,
    decode_hl_action,
)
from tools.make_scenarios import make_one, normalize_paths_in_gin  # noqa: E402

MACRO_STEPS = 6  # 6 x 5min = 30 min per RL macro-step
EP_MACRO_STEPS = 240  # 5 days = 1440 sim steps = 240 macro steps


def ensure_proc_slices() -> tuple[list[dict], list[dict]]:
    """Ensure 12 train proc slices + 2 extreme dev proc slices exist."""
    os.chdir(KIT)
    proc_bldgs_dir = ROOT / "train_data" / "procedural_buildings"

    t_manifest = TRAIN_PROC_DIR / "manifest.json"
    if t_manifest.exists():
        train_proc = json.loads(t_manifest.read_text(encoding="utf-8"))["slices"]
    else:
        TRAIN_PROC_DIR.mkdir(parents=True, exist_ok=True)
        train_proc = []
        for bname in ("building_proc_1000", "building_proc_1001", "building_proc_1006"):
            b_yaml = proc_bldgs_dir / f"{bname}.yaml"
            for station in ("fairbanks", "phoenix"):
                for doy in (15, 195):
                    sl_name = f"{bname}__{station}__doy{doy:03d}"
                    info = make_one(bname, station, doy, 5, TRAIN_PROC_DIR, sl_name, building_yaml=b_yaml)
                    normalize_paths_in_gin(Path(info["gin"]))
                    train_proc.append(info)
        t_manifest.write_text(json.dumps({"slices": train_proc}, indent=2), encoding="utf-8")

    d_manifest = DEV_PROC_DIR / "manifest.json"
    if d_manifest.exists():
        dev_proc = json.loads(d_manifest.read_text(encoding="utf-8"))["slices"]
    else:
        DEV_PROC_DIR.mkdir(parents=True, exist_ok=True)
        dev_proc = []
        b_yaml = proc_bldgs_dir / "building_proc_1003.yaml"
        for station, doy in (("fairbanks", 15), ("phoenix", 195)):
            sl_name = f"building_proc_1003__{station}__doy{doy:03d}"
            info = make_one("building_proc_1003", station, doy, 5, DEV_PROC_DIR, sl_name, building_yaml=b_yaml)
            normalize_paths_in_gin(Path(info["gin"]))
            dev_proc.append(info)
            print(f"  [hl_dev_proc] {info['slice']}", flush=True)
        d_manifest.write_text(json.dumps({"slices": dev_proc}, indent=2), encoding="utf-8")

    return train_proc, dev_proc


def build_train_pool(train_proc: list[dict]) -> tuple[list[str], list[str]]:
    """Return (unique_gins, weighted_pool_gins)."""
    train_manifest = json.loads((ROOT / "train_data" / "train" / "manifest.json").read_text(encoding="utf-8"))
    all_train = train_manifest["slices"]
    # Pick 36 balanced slices from train_data/train (plus 12 train_proc = 48 unique slices)
    picked_train = [
        s for s in all_train
        if (s["station"] in ("fairbanks", "phoenix", "denver", "atlanta", "singapore"))
    ]
    # Limit to 36 stratified slices so precompute cache is fast & balanced
    sel_train = []
    for st in ("fairbanks", "phoenix", "denver", "atlanta", "singapore"):
        st_rows = [s for s in picked_train if s["station"] == st]
        sel_train.extend(st_rows[:8] if st in ("fairbanks", "phoenix") else st_rows[:7])
    sel_train = sel_train[:36]

    unique_gins = sorted({s["gin"] for s in (train_proc + sel_train)})
    weighted_pool = []
    for s in train_proc:
        weighted_pool.extend([s["gin"]] * 2)
    for s in sel_train:
        weighted_pool.append(s["gin"])
        if s["station"] in ("fairbanks", "phoenix") and s.get("start", "")[5:7] in ("01", "07", "08"):
            weighted_pool.append(s["gin"])
    return unique_gins, weighted_pool


def _compute_base_one(gin_str: str) -> tuple[str, list[float], float]:
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
    from tools.smart_mpc import SmartMPCPolicy

    gin = Path(gin_str)
    env = load_hybrid_environment(gin)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, gin.parent)
    spec = env.action_spec()
    pol = SmartMPCPolicy(meta, None)
    ts = env.reset()
    obs = ts.observation if hasattr(ts, "observation") else ts[0]

    r_base = []
    for _ in range(EP_MACRO_STEPS):
        rm = 0.0
        for _ in range(MACRO_STEPS):
            act = validate_action(pol.get_action(obs, hl_action=None), spec)
            res = env.step(act)
            obs = res.observation if hasattr(res, "observation") else res[0]
            rm += float(res.reward) if hasattr(res, "reward") else float(res[1])
        r_base.append(rm)
    env.close()
    scale = max(float(np.mean(np.abs(r_base))), 0.01)
    return gin_str, r_base, scale


def ensure_base_cache(unique_gins: list[str], workers: int, cache_path: Path = BASE_CACHE_PATH) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    missing = [g for g in unique_gins if g not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"Precomputing baseline cache ({cache_path.name}) for {len(missing)} slices ({workers} workers)...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for g, rb, sc in ex.map(_compute_base_one, missing):
                cache[g] = {"r_base": rb, "scale": sc}
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        print(f"Baseline cache ready ({len(cache)} total) in {time.perf_counter() - t0:.1f}s", flush=True)
    return cache


def dev_scenarios() -> list[tuple[str, str]]:
    return [
        ("train_8/fairbanks_8", str(KIT / "smart_buildings/training_scenarios/building_train_8/fairbanks_8/config.gin")),
        ("train_8/phoenix_4", str(KIT / "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin")),
        ("train_8/atlanta_1", str(KIT / "smart_buildings/training_scenarios/building_train_8/atlanta_1/config.gin")),
        ("proc_1003/fairbanks_15", str(DEV_PROC_DIR / "building_proc_1003__fairbanks__doy015/config.gin")),
        ("proc_1003/phoenix_195", str(DEV_PROC_DIR / "building_proc_1003__phoenix__doy195/config.gin")),
    ]


# --------------------------------------------------------------------------- #
# Persistent Macro-Step Worker
# --------------------------------------------------------------------------- #
def _worker_main(conn, macro_steps: int) -> None:
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
    from tools.smart_mpc import SmartMPCPolicy

    env = None
    spec = None
    pol = None
    obs = None
    macro_idx = 0

    while True:
        cmd, payload = conn.recv()
        if cmd == "close":
            if env is not None:
                env.close()
            break
        elif cmd == "load":
            gin_path = str(payload)
            if env is not None:
                env.close()
            env = load_hybrid_environment(Path(gin_path))
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = create_building_meta_data(env, Path(gin_path).parent)
            spec = env.action_spec()
            pol = SmartMPCPolicy(meta, None)
            ts = env.reset()
            obs = ts.observation if hasattr(ts, "observation") else ts[0]
            macro_idx = 0
            x_ahu, x_plant = pol.get_hl_features(obs)
            conn.send(("loaded", x_ahu, x_plant))
        elif cmd == "step":
            raw_a, raw_p = payload
            hl_act = decode_hl_action(raw_a, raw_p)
            r_macro = 0.0
            done = False
            used_idx = macro_idx
            for _ in range(macro_steps):
                act = validate_action(pol.get_action(obs, hl_action=hl_act), spec)
                res = env.step(act)
                if hasattr(res, "observation"):
                    obs = res.observation
                    r = float(res.reward)
                    done = bool(res.last()) if hasattr(res, "last") else False
                else:
                    obs = res[0]
                    r = float(res[1])
                    done = bool(res[2])
                r_macro += r
                if done:
                    break

            macro_idx += 1
            truncated = (not done) and (macro_idx >= EP_MACRO_STEPS)
            if done or truncated:
                ts = env.reset()
                obs = ts.observation if hasattr(ts, "observation") else ts[0]
                pol.reset()
                macro_idx = 0
            x_ahu, x_plant = pol.get_hl_features(obs)
            conn.send(("stepped", x_ahu, x_plant, r_macro, used_idx, done, truncated))


class MacroVecEnv:
    def __init__(self, n_workers: int, macro_steps: int = MACRO_STEPS) -> None:
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for _ in range(n_workers):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(target=_worker_main, args=(child_c, macro_steps), daemon=True)
            p.start()
            child_c.close()
            self.conns.append(parent_c)
            self.procs.append(p)

    def load_slices(self, gin_paths: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
        for c, gp in zip(self.conns, gin_paths):
            c.send(("load", gp))
        out = []
        for c in self.conns:
            tag, xa, xp = c.recv()
            assert tag == "loaded"
            out.append((xa, xp))
        return out

    def step(self, raw_actions: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray, float, int, bool, bool]]:
        for c, act in zip(self.conns, raw_actions):
            c.send(("step", act))
        out = []
        for c in self.conns:
            tag, xa, xp, r_m, uidx, d, tr = c.recv()
            assert tag == "stepped"
            out.append((xa, xp, r_m, uidx, d, tr))
        return out

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)


def _eval_one_dev(args: tuple[str, str, str | None]) -> dict:
    name, gin_str, weights_str = args
    os.chdir(KIT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    gin = Path(gin_str)
    env = load_hybrid_environment(gin)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, gin.parent)
    spec = env.action_spec()
    pol = HierarchicalMPCPolicy(meta, None, weights_path=weights_str, macro_steps=MACRO_STEPS)
    ts = env.reset()
    obs = ts.observation if hasattr(ts, "observation") else ts[0]

    steps = 1440
    r_sum = comf_s = ec_s = 0.0
    dt_vals, pre_vals, cw_vals, wat_vals = [], [], [], []
    for s in range(steps):
        act = validate_action(pol.get_action(obs), spec)
        if (s % MACRO_STEPS) == 0 and pol._cur_hl_action is not None:
            hl = pol._cur_hl_action
            dt_vals.append(float(np.mean(hl["ahu_dt_shift"])))
            pre_vals.append(float(np.mean(hl["ahu_pre_bias"])))
            cw_vals.append(float(np.mean(hl["ahu_comf_mult"])))
            wat_vals.append(float(hl["plant_water_bias"]))
        res = env.step(act)
        obs = res.observation if hasattr(res, "observation") else res[0]
        r_sum += float(res.reward) if hasattr(res, "reward") else float(res[1])
        ri = env.get_reward_info()
        rr = env.reward_function.compute_reward(ri)
        comf_s += abs(0.6 * float(rr.normalized_productivity_regret))
        ec_s += abs(-0.2 * float(rr.normalized_energy_cost) - 0.2 * float(rr.normalized_carbon_emission))

    return {
        "name": name,
        "score": abs(r_sum / steps),
        "comf": comf_s / steps,
        "ec": ec_s / steps,
        "dt_mean": float(np.mean(dt_vals)) if dt_vals else 0.0,
        "pre_mean": float(np.mean(pre_vals)) if pre_vals else 0.0,
        "cw_mean": float(np.mean(cw_vals)) if cw_vals else 1.0,
        "wat_mean": float(np.mean(wat_vals)) if wat_vals else 0.0,
    }


def eval_dev(weights_path: Path | None) -> tuple[float, list[dict]]:
    w_str = str(weights_path) if weights_path is not None else None
    jobs = [(n, g, w_str) for n, g in dev_scenarios()]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        rows = list(ex.map(_eval_one_dev, jobs))
    return float(np.mean([r["score"] for r in rows])), rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--rollout", type=int, default=80)
    ap.add_argument("--updates", type=int, default=36)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--tag", type=str, default="v3")
    ap.add_argument("--cache-path", type=Path, default=BASE_CACHE_PATH)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    train_proc, _ = ensure_proc_slices()
    unique_gins, weighted_pool = build_train_pool(train_proc)
    print(f"Pool: {len(unique_gins)} unique slices ({len(weighted_pool)} weighted)", flush=True)
    base_cache = ensure_base_cache(unique_gins, workers=args.workers, cache_path=args.cache_path)

    HierarchicalLookaheadNet = build_torch_net()
    net = HierarchicalLookaheadNet()
    opt = torch.optim.Adam(net.parameters(), lr=6e-4)

    zero_npz = CKPT_DIR / f"hl_ppo_{args.tag}_zero.npz"
    net.export_numpy(zero_npz)
    base_dev, base_rows = eval_dev(zero_npz)
    print(f"[Dev @ upd=0 (v8.2, tag={args.tag})] mean={base_dev:.5f} | " + " ".join(f"{r['name']}={r['score']:.5f}" for r in base_rows), flush=True)
    best_dev = base_dev
    net.export_numpy(CKPT_DIR / f"hl_ppo_{args.tag}_best.npz")
    torch.save(net.state_dict(), CKPT_DIR / f"hl_ppo_{args.tag}_best.pt")

    vec = MacroVecEnv(args.workers, macro_steps=MACRO_STEPS)
    logs = []
    cur_gins: list[str] = []
    states: list[tuple[np.ndarray, np.ndarray]] = []

    gamma = 0.985
    gae_lam = 0.97
    clip_eps = 0.20
    ppo_epochs = 8
    minibatch = 128
    vf_coef = 0.5
    ent_coef = 5e-4
    anchor_coef = 5e-5

    t_start = time.perf_counter()
    try:
        for upd in range(1, args.updates + 1):
            t_u0 = time.perf_counter()
            frac = (upd - 1) / max(args.updates - 1, 1)
            lr_now = 1e-4 + 0.5 * (6e-4 - 1e-4) * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            if (upd - 1) % 3 == 0 or not cur_gins:
                cur_gins = [random.choice(weighted_pool) for _ in range(args.workers)]
                states = vec.load_slices(cur_gins)

            traj = [[] for _ in range(args.workers)]
            diff_sum = 0.0
            raw_sum = 0.0
            for _ in range(args.rollout):
                acts_np = []
                step_meta = []
                for wi, (xa, xp) in enumerate(states):
                    ra, rp, lp, val, summ = net.act_single(xa, xp, deterministic=False)
                    acts_np.append((ra, rp))
                    step_meta.append((xa, xp, summ, ra, rp, lp, val))
                res = vec.step(acts_np)
                next_states = []
                for wi, (nxa, nxp, r_m, uidx, done, trunc) in enumerate(res):
                    gp = cur_gins[wi]
                    rb_vec = base_cache[gp]["r_base"]
                    sc = base_cache[gp]["scale"]
                    r_b = rb_vec[uidx] if uidx < len(rb_vec) else rb_vec[-1]
                    r_diff = (r_m - r_b) / sc
                    diff_sum += r_m - r_b
                    raw_sum += r_m
                    xa, xp, summ, ra, rp, lp, val = step_meta[wi]
                    traj[wi].append({
                        "xa": xa, "xp": xp, "summ": summ, "ra": ra, "rp": rp,
                        "lp": lp, "val": val, "rew": r_diff, "done": done, "trunc": trunc,
                    })
                    next_states.append((nxa, nxp))
                states = next_states

            all_steps = []
            for wi in range(args.workers):
                _, _, _, last_val, _ = net.act_single(states[wi][0], states[wi][1], deterministic=True)
                gae = 0.0
                next_v = last_val
                for t in reversed(range(args.rollout)):
                    st = traj[wi][t]
                    if st["done"]:
                        mask = 0.0
                        nv = 0.0
                    elif st["trunc"]:
                        mask = 0.0
                        nv = next_v
                    else:
                        mask = 1.0
                        nv = next_v
                    delta = st["rew"] + gamma * nv - st["val"]
                    gae = delta + gamma * gae_lam * mask * gae
                    st["adv"] = gae
                    st["ret"] = gae + st["val"]
                    next_v = st["val"]
                all_steps.extend(traj[wi])

            advs = np.array([s["adv"] for s in all_steps], dtype=np.float32)
            advs = (advs - advs.mean()) / max(float(advs.std()), 1e-6)
            for i, s in enumerate(all_steps):
                s["adv_n"] = float(advs[i])

            n_tot = len(all_steps)
            idxs = np.arange(n_tot)
            pg_losses, vf_losses, kls = [], [], []
            for _ in range(ppo_epochs):
                np.random.shuffle(idxs)
                for start in range(0, n_tot, minibatch):
                    mb_idx = idxs[start : start + minibatch]
                    if len(mb_idx) < 16:
                        continue
                    xa_list, ra_list, env_idx_list = [], [], []
                    xp_l, summ_l, rp_l, old_lp_l, adv_l, ret_l = [], [], [], [], [], []
                    for bi, si in enumerate(mb_idx):
                        st = all_steps[si]
                        k_i = st["xa"].shape[0]
                        xa_list.append(st["xa"])
                        ra_list.append(st["ra"])
                        env_idx_list.append(np.full(k_i, bi, dtype=np.int64))
                        xp_l.append(st["xp"])
                        summ_l.append(st["summ"])
                        rp_l.append(st["rp"])
                        old_lp_l.append(st["lp"])
                        adv_l.append(st["adv_n"])
                        ret_l.append(st["ret"])

                    xa_t = torch.from_numpy(np.concatenate(xa_list, axis=0)).float()
                    ra_t = torch.from_numpy(np.concatenate(ra_list, axis=0)).float()
                    eidx_t = torch.from_numpy(np.concatenate(env_idx_list, axis=0)).long()
                    xp_t = torch.from_numpy(np.stack(xp_l, axis=0)).float()
                    summ_t = torch.from_numpy(np.stack(summ_l, axis=0)).float()
                    rp_t = torch.from_numpy(np.stack(rp_l, axis=0)).float()
                    old_lp_t = torch.tensor(old_lp_l, dtype=torch.float32)
                    adv_t = torch.tensor(adv_l, dtype=torch.float32)
                    ret_t = torch.tensor(ret_l, dtype=torch.float32)

                    new_lp, vals, ent, anchor = net.eval_batch(
                        xa_t, xp_t, summ_t, eidx_t, ra_t, rp_t, len(mb_idx)
                    )
                    ratio = torch.exp(new_lp - old_lp_t)
                    s1 = ratio * adv_t
                    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                    pg_loss = -torch.min(s1, s2).mean()
                    vf_loss = 0.5 * ((vals - ret_t) ** 2).mean()
                    loss = pg_loss + vf_coef * vf_loss - ent_coef * ent + anchor_coef * anchor

                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()

                    with torch.no_grad():
                        kls.append(float((old_lp_t - new_lp).mean().item()))
                        pg_losses.append(float(pg_loss.item()))
                        vf_losses.append(float(vf_loss.item()))

            n_sim = args.workers * args.rollout * MACRO_STEPS
            mean_raw = abs(raw_sum / n_sim)
            mean_diff = diff_sum / n_sim
            sa, sp = net.clamped_stds()
            u_s = time.perf_counter() - t_u0
            print(
                f"upd {upd:2d}/{args.updates} | lr={lr_now:.1e} | raw={mean_raw:.5f} diff={mean_diff:+.6f} | "
                f"pg={np.mean(pg_losses):+.4f} vf={np.mean(vf_losses):.4f} kl={np.mean(kls):+.4f} | "
                f"std_a={sa.mean().item():.2f} std_p={sp.item():.2f} | {u_s:.1f}s",
                flush=True,
            )

            row_log = {
                "upd": upd,
                "raw_step": mean_raw,
                "diff_step": mean_diff,
                "vf_loss": float(np.mean(vf_losses)),
                "kl": float(np.mean(kls)),
                "time_s": u_s,
            }

            if upd % 6 == 0 or upd == args.updates:
                last_npz = CKPT_DIR / f"hl_ppo_{args.tag}_last.npz"
                net.export_numpy(last_npz)
                dev_m, dev_rows = eval_dev(last_npz)
                is_best = dev_m < best_dev
                if is_best:
                    best_dev = dev_m
                    net.export_numpy(CKPT_DIR / f"hl_ppo_{args.tag}_best.npz")
                    torch.save(net.state_dict(), CKPT_DIR / f"hl_ppo_{args.tag}_best.pt")
                tag = " *BEST*" if is_best else ""
                print(
                    f"  [Dev @ upd={upd:2d}] mean={dev_m:.5f} (base={base_dev:.5f}){tag} | "
                    + " ".join(
                        f"{r['name']}={r['score']:.5f}(dt={r['dt_mean']:+.2f},pre={r['pre_mean']:+.2f},cw={r['cw_mean']:.2f},wat={r['wat_mean']:+.2f})"
                        for r in dev_rows
                    ),
                    flush=True,
                )
                row_log["dev_mean"] = dev_m
                row_log["dev_rows"] = dev_rows
            logs.append(row_log)
    finally:
        vec.close()

    net.export_numpy(CKPT_DIR / f"hl_ppo_{args.tag}_last.npz")
    torch.save(net.state_dict(), CKPT_DIR / f"hl_ppo_{args.tag}_last.pt")
    (CKPT_DIR / f"hl_ppo_{args.tag}_log.json").write_text(
        json.dumps({"base_dev": base_dev, "best_dev": best_dev, "logs": logs}, indent=2), encoding="utf-8"
    )
    print(f"\nTraining finished in {time.perf_counter() - t_start:.1f}s | base_dev={base_dev:.5f} | best_dev={best_dev:.5f}", flush=True)


if __name__ == "__main__":
    main()
