"""Phase 2 (HL-Residual): Dual-T4 DDP SHAC for HeteroHLResidualPolicy over Differentiable MPC_v10.1.

- Zero-initialized HeteroHLResidualPolicy: iter=0 is bit-for-bit identical to SmartMPCPolicy v10.1.
- 30-min macro-step (macro_steps=6) high-level residual knobs fed to diff_mpc_step + 1-step-lagged
  BatchedDiffBuildingEnv (3-node Schur physics).
- Strict non-degradation FDM gate: saves best_hl_e2e.pt only when beating iter=0 (MPC_v10.1) overall
  without >1% regression in any climate subgroup (cold / hot / mild).
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    import torch._functorch.config as _ft_cfg
    _ft_cfg.donated_buffer = False
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIB = ROOT / "train_data" / "diff_physics_lib.pt"
DEFAULT_OUT = ROOT / "checkpoints" / "best_hl_e2e.pt"
DEFAULT_LOG = ROOT / "eval_kaggle_aligned" / "results" / "hetero_hl_shac_log.json"

try:
    from tools.diff_building_env import BatchedDiffBuildingEnv
    from tools.diff_mpc_layer import diff_mpc_step
    from tools.eval_hetero_real import eval_hl_ckpt_fdm_by_climate
    from tools.hetero_policy import HeteroBuildingCritic, HeteroHLResidualPolicy
except ImportError:
    from diff_building_env import BatchedDiffBuildingEnv
    from diff_mpc_layer import diff_mpc_step
    from eval_hetero_real import eval_hl_ckpt_fdm_by_climate
    from hetero_policy import HeteroBuildingCritic, HeteroHLResidualPolicy


def _td_lambda_targets(rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    T, _ = rewards.shape
    targets = torch.zeros_like(rewards)
    next_val = values[-1]
    gae_ret = values[-1]
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * next_val - values[t]
        gae_ret = delta + gamma * lam * (gae_ret - next_val) + values[t]
        targets[t] = gae_ret
        next_val = values[t]
    return targets


def _smooth_norm_cost(norm_cost: torch.Tensor) -> torch.Tensor:
    return torch.where(norm_cost > 12.0, 12.0 + 3.0 * torch.tanh((norm_cost - 12.0) / 3.0), norm_cost)


def _cosine_val(start: float, end: float, frac: float) -> float:
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * min(max(frac, 0.0), 1.0)))


def _allreduce_grads(module: torch.nn.Module, is_ddp: bool, world_size: int) -> None:
    if not is_ddp:
        return
    for p in module.parameters():
        if p.requires_grad and p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)


def _broadcast_module(module: torch.nn.Module, is_ddp: bool) -> None:
    if not is_ddp:
        return
    for p in module.parameters():
        dist.broadcast(p.data, src=0)
    for b in module.buffers():
        dist.broadcast(b.data, src=0)


@torch.no_grad()
def _eval_fixed_val(
    policy: HeteroHLResidualPolicy,
    val_env: BatchedDiffBuildingEnv,
    val_steps: int,
    macro_steps: int,
    use_fp16: bool,
) -> dict[str, float]:
    was_training = policy.training
    policy.eval()
    obs = val_env.reset_fixed_val(ep_len=val_steps, start_on_monday=True)
    raw_sums = torch.zeros(val_env.B, device=val_env.device, dtype=torch.float32)
    norm_sums = torch.zeros(val_env.B, device=val_env.device, dtype=torch.float32)
    hl_cur = None
    for t in range(val_steps):
        if (t % macro_steps) == 0:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                hl_cur = policy(
                    obs["x_z"], obs["x_a"], obs["x_g_static"], obs["oat_hist"], obs["M"],
                    zone_mask=obs["zone_mask"], ahu_mask=obs["ahu_mask"],
                )
        act = diff_mpc_step(val_env, hl_cur, tau=0.3, sample_discrete=False)
        obs, norm_cost = val_env.step(act, add_noise=False)
        raw_sums += val_env.last_raw_cost
        norm_sums += norm_cost
    if was_training:
        policy.train()

    raw_m = raw_sums / float(val_steps)
    norm_m = norm_sums / float(val_steps)
    cid = val_env.climate_id
    out = {"overall": float(raw_m.mean().item()), "norm_overall": float(norm_m.mean().item())}
    for k, name in ((0, "cold"), (1, "hot"), (2, "mild")):
        m = cid == k
        out[name] = float(raw_m[m].mean().item()) if bool(m.any()) else 0.0
        out[f"norm_{name}"] = float(norm_m[m].mean().item()) if bool(m.any()) else 0.0
    return out


def _fdm_gate_check(
    fdm_res: dict,
    best_overall: float,
    ref_floors: dict[str, float],
    tol: float,
) -> tuple[bool, str]:
    reasons = []
    for cl in ("cold", "hot", "mild"):
        if cl in ref_floors and fdm_res[cl] > ref_floors[cl] * (1.0 + tol):
            reasons.append(f"{cl}_reg")
    if fdm_res["overall"] >= best_overall:
        reasons.append("not_overall_best")
    return (len(reasons) == 0), ("PASS" if not reasons else f"BLOCK:{','.join(reasons)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--latest-ckpt", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=512, help="Per-GPU/process batch size")
    ap.add_argument("--horizon", type=int, default=36, help="Short-horizon BPTT steps (36 = 3h)")
    ap.add_argument("--rollout-chunks", type=int, default=4, help="Chunks per episode (4*36 = 144 steps)")
    ap.add_argument("--macro-steps", type=int, default=6, help="Steps per HL policy query (6 = 30 min)")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--actor-lr", type=float, default=3.0e-4)
    ap.add_argument("--actor-lr-min", type=float, default=2.0e-5)
    ap.add_argument("--critic-lr", type=float, default=1.0e-3)
    ap.add_argument("--critic-warmup", type=int, default=50)
    ap.add_argument("--beta-start", type=float, default=0.02)
    ap.add_argument("--beta-end", type=float, default=0.002)
    ap.add_argument("--tau-start", type=float, default=1.0)
    ap.add_argument("--tau-end", type=float, default=0.3)
    ap.add_argument("--tau-anneal-iters", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--val-steps", type=int, default=576)
    ap.add_argument("--fdm-eval-every", type=int, default=200)
    ap.add_argument("--fdm-steps", type=int, default=1440)
    ap.add_argument("--fdm-workers", type=int, default=4)
    ap.add_argument("--fdm-suite", type=str, default="auto")
    ap.add_argument("--fdm-tol", type=float, default=0.01)
    ap.add_argument("--save-interval-min", type=float, default=30.0)
    ap.add_argument("--amp-fp16", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fixed-nz-max", type=int, default=None)
    ap.add_argument("--fixed-na-max", type=int, default=None)
    ap.add_argument("--comf-margin-k", type=float, default=0.10)
    ap.add_argument("--comf-weight-scale", type=float, default=1.0)
    ap.add_argument("--asym-dr-lo", type=float, default=0.95)
    ap.add_argument("--asym-dr-hi", type=float, default=1.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1

    if args.device == "auto":
        if torch.cuda.is_available():
            dev = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(dev)
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(args.device)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)

    if is_ddp:
        backend = "nccl" if dev.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))

    use_fp16 = bool(args.amp_fp16 and dev.type == "cuda")
    if rank == 0:
        print(
            f"HL-SHAC training: world_size={world_size}, dev={dev}, B/rank={args.batch_size}, "
            f"H={args.horizon}, chunks={args.rollout_chunks}, macro={args.macro_steps}, iters={args.iters}, "
            f"fp16={use_fp16}, compile={args.compile}, fdm_every={args.fdm_eval_every}, "
            f"margin={args.comf_margin_k:.2f}K, comf_scale={args.comf_weight_scale:.1f}x, "
            f"asym_dr=[{args.asym_dr_lo:.2f},{args.asym_dr_hi:.2f}]",
            flush=True,
        )

    lib = torch.load(args.lib, map_location="cpu", weights_only=False)
    env = BatchedDiffBuildingEnv(
        lib, batch_size=args.batch_size, device=dev, seed=args.seed + 1000 * rank,
        compile_step=args.compile, fixed_nz_max=args.fixed_nz_max, fixed_na_max=args.fixed_na_max,
        balanced_climates=True,
        comf_margin_k=args.comf_margin_k, comf_weight_scale=args.comf_weight_scale,
        asym_dr_lo=args.asym_dr_lo, asym_dr_hi=args.asym_dr_hi,
    )
    val_env = (
        BatchedDiffBuildingEnv(
            lib, batch_size=len(lib), device=dev, param_jitter=0.0, bias_k_std=0.0, step_noise_k=0.0,
            compile_step=False, fixed_nz_max=args.fixed_nz_max, fixed_na_max=args.fixed_na_max,
            balanced_climates=False,
        )
        if rank == 0 else None
    )

    raw_policy = HeteroHLResidualPolicy().to(dev)
    raw_critic = HeteroBuildingCritic().to(dev)
    target_critic = copy.deepcopy(raw_critic).to(dev)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    opt_a = torch.optim.AdamW(raw_policy.parameters(), lr=args.actor_lr, weight_decay=1e-5)
    opt_c = torch.optim.AdamW(raw_critic.parameters(), lr=args.critic_lr, weight_decay=1e-5)
    scaler_a = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=use_fp16)
    scaler_c = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=use_fp16)

    warmup_iters = max(1, int(round(0.05 * args.iters)))

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_iters:
            return float(ep_idx + 1) / float(warmup_iters)
        prog = (ep_idx - warmup_iters) / max(args.iters - warmup_iters, 1)
        min_ratio = args.actor_lr_min / max(args.actor_lr, 1e-8)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, lr_lambda=_lr_lambda)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=max(args.iters, 1), eta_min=args.critic_lr * 0.1)

    start_iter = 1
    best_diff_val = float("inf")
    best_fdm_val = float("inf")
    fdm_ref_floors: dict[str, float] = {}
    logs: list[dict] = []

    if args.resume is not None and args.resume.exists():
        res_ck = torch.load(args.resume, map_location=dev, weights_only=False)
        raw_policy.load_state_dict(res_ck["policy"])
        raw_critic.load_state_dict(res_ck["critic"])
        target_critic.load_state_dict(res_ck["target_critic"])
        opt_a.load_state_dict(res_ck["opt_a"])
        opt_c.load_state_dict(res_ck["opt_c"])
        sched_a.load_state_dict(res_ck["sched_a"])
        sched_c.load_state_dict(res_ck["sched_c"])
        if "scaler_a" in res_ck:
            scaler_a.load_state_dict(res_ck["scaler_a"])
            scaler_c.load_state_dict(res_ck["scaler_c"])
        start_iter = int(res_ck["iter"]) + 1
        best_diff_val = float(res_ck.get("best_diff_val", float("inf")))
        best_fdm_val = float(res_ck.get("best_fdm_val", float("inf")))
        fdm_ref_floors = dict(res_ck.get("fdm_ref_floors", {}))
        logs = list(res_ck.get("logs", []))
        if rank == 0:
            print(f"Resumed from {args.resume} at iter={start_iter}, best_diff={best_diff_val:.5f}, best_fdm={best_fdm_val:.5f}", flush=True)

    _broadcast_module(raw_policy, is_ddp)
    _broadcast_module(raw_critic, is_ddp)
    _broadcast_module(target_critic, is_ddp)

    ep_len = args.horizon * args.rollout_chunks

    # Phase 2A: Critic warm-up (Actor strictly frozen at zero-init MPC_v10.1)
    if start_iter == 1 and args.critic_warmup > 0:
        if rank == 0:
            print(f"Critic warm-up ({args.critic_warmup} rollouts, Actor frozen at zero-residual MPC)...", flush=True)
        for p in raw_policy.parameters():
            p.requires_grad_(False)
        for wi in range(1, args.critic_warmup + 1):
            obs = env.reset_batch(ep_len=ep_len)
            obs_hist = [obs]
            cost_hist = []
            with torch.no_grad():
                hl_cur = None
                for st_i in range(ep_len):
                    if (st_i % args.macro_steps) == 0:
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                            hl_cur = raw_policy(
                                obs["x_z"], obs["x_a"], obs["x_g_static"], obs["oat_hist"], obs["M"],
                                zone_mask=obs["zone_mask"], ahu_mask=obs["ahu_mask"],
                            )
                    act = diff_mpc_step(env, hl_cur, tau=args.tau_end, sample_discrete=False)
                    obs, norm_cost = env.step(act)
                    obs_hist.append(obs)
                    cost_hist.append(_smooth_norm_cost(norm_cost))
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    v_all = torch.stack([
                        target_critic(o["x_z"], o["x_a"], o["x_g_static"], o["oat_hist"], o["M"], zone_mask=o["zone_mask"], ahu_mask=o["ahu_mask"])
                        for o in obs_hist
                    ], dim=0).float()
            rewards_t = torch.stack(cost_hist, dim=0).float()
            targets = _td_lambda_targets(rewards_t, v_all, args.gamma, args.lam).detach()

            opt_c.zero_grad()
            T_c = len(obs_hist) - 1
            c_loss_val = 0.0
            chunk_c = 16
            for t0_c in range(0, T_c, chunk_c):
                t1_c = min(t0_c + chunk_c, T_c)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    v_pred_c = torch.stack([
                        raw_critic(o["x_z"], o["x_a"], o["x_g_static"], o["oat_hist"], o["M"], zone_mask=o["zone_mask"], ahu_mask=o["ahu_mask"])
                        for o in obs_hist[t0_c:t1_c]
                    ], dim=0).float()
                    c_loss_c = F.smooth_l1_loss(v_pred_c, targets[t0_c:t1_c], beta=5.0) * ((t1_c - t0_c) / float(T_c))
                scaler_c.scale(c_loss_c).backward()
                c_loss_val += float(c_loss_c.item())
            _allreduce_grads(raw_critic, is_ddp, world_size)
            scaler_c.unscale_(opt_c)
            torch.nn.utils.clip_grad_norm_(raw_critic.parameters(), 1.0)
            scaler_c.step(opt_c)
            scaler_c.update()
            with torch.no_grad():
                for tp, cp in zip(target_critic.parameters(), raw_critic.parameters()):
                    tp.data.mul_(0.95).add_(cp.data, alpha=0.05)
            if rank == 0 and (wi == 1 or wi % 10 == 0 or wi == args.critic_warmup):
                print(f"  [warmup {wi:3d}/{args.critic_warmup}] critic_mse={c_loss_val:.4f} norm_cost={rewards_t.mean().item():.4f}", flush=True)
        for p in raw_policy.parameters():
            p.requires_grad_(True)

    best_diff_path = args.out.with_name(args.out.stem + "_diff.pt")

    if rank == 0 and start_iter == 1 and val_env is not None:
        v0 = _eval_fixed_val(raw_policy, val_env, args.val_steps, args.macro_steps, use_fp16)
        best_diff_val = v0["norm_overall"]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "val": v0, "iter": 0}, best_diff_path)
        torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "val": v0, "iter": 0}, args.out)
        print(
            f"  [diff val iter=0] norm={v0['norm_overall']:.4f} raw={v0['overall']:.5f} "
            f"(cold={v0['cold']:.5f} hot={v0['hot']:.5f} mild={v0['mild']:.5f})",
            flush=True,
        )
        if args.fdm_eval_every > 0:
            fdm0 = eval_hl_ckpt_fdm_by_climate(args.out, steps=args.fdm_steps, workers=args.fdm_workers, suite=args.fdm_suite)
            best_fdm_val = fdm0["overall"]
            fdm_ref_floors = {"cold": fdm0["cold"], "hot": fdm0["hot"], "mild": fdm0["mild"]}
            print(
                f"  [FDM  val iter=0 (MPC_v10.1)] overall={fdm0['overall']:.5f} "
                f"(cold={fdm0['cold']:.5f} hot={fdm0['hot']:.5f} mild={fdm0['mild']:.5f}) "
                f"mild_spot={ {k: round(v['score'], 5) for k, v in fdm0['mild_detail'].items()} }",
                flush=True,
            )
    if is_ddp and args.fdm_eval_every > 0:
        dist.barrier()

    t0 = time.perf_counter()
    last_save_t = t0
    for it in range(start_iter, args.iters + 1):
        frac = (it - 1) / max(args.iters - 1, 1)
        tau_frac = min(1.0, (it - 1) / max(args.tau_anneal_iters - 1, 1))
        tau = _cosine_val(args.tau_start, args.tau_end, tau_frac)
        beta = _cosine_val(args.beta_start, args.beta_end, frac)

        obs = env.reset_batch(ep_len=ep_len)
        obs_hist = [{k: v.detach() for k, v in obs.items()}]
        cost_hist = []
        a_loss_acc = 0.0
        anc_acc = 0.0
        clim_grads: dict[str, float] | None = None

        for ch_i in range(args.rollout_chunks):
            env.detach_state()
            obs = {k: v.detach() for k, v in obs.items()}
            disc_cost = torch.zeros(args.batch_size, device=dev, dtype=torch.float32)
            anc_sum = torch.zeros((), device=dev, dtype=torch.float32)
            g_pow = 1.0
            hl_cur = None
            n_q = 0
            for st_in_ch in range(args.horizon):
                if (st_in_ch % args.macro_steps) == 0:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                        hl_cur = raw_policy(
                            obs["x_z"].detach(), obs["x_a"].detach(), obs["x_g_static"].detach(),
                            obs["oat_hist"].detach(), obs["M"].detach(),
                            zone_mask=obs["zone_mask"].detach(), ahu_mask=obs["ahu_mask"].detach(),
                        )
                    am = obs["ahu_mask"].float()
                    anc_step = (hl_cur["raw_ahu"].float() ** 2 * am.unsqueeze(-1)).sum() / am.sum().clamp(min=1.0) / 4.0 + (hl_cur["raw_plant"].float() ** 2).mean()
                    anc_sum = anc_sum + anc_step
                    n_q += 1
                act = diff_mpc_step(env, hl_cur, tau=tau, sample_discrete=True)
                obs, norm_cost = env.step(act)
                norm_cost_s = _smooth_norm_cost(norm_cost)
                disc_cost = disc_cost + g_pow * norm_cost_s
                g_pow *= args.gamma
                cost_hist.append(norm_cost_s.detach())
                obs_hist.append({k: v.detach() for k, v in obs.items()})

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                v_end = target_critic(
                    obs["x_z"], obs["x_a"], obs["x_g_static"], obs["oat_hist"], obs["M"],
                    zone_mask=obs["zone_mask"], ahu_mask=obs["ahu_mask"],
                ).float()
            traj_obj = (disc_cost + g_pow * v_end) / float(args.horizon)
            shac_obj = traj_obj.mean()
            anc_mean = anc_sum / float(max(n_q, 1))
            actor_loss = shac_obj + beta * anc_mean

            if rank == 0 and ch_i == (args.rollout_chunks - 1) and (it == 1 or it % args.eval_every == 0):
                cid = env.climate_id
                p_list = [p for p in raw_policy.parameters() if p.requires_grad]
                cg = {}
                for k_id, cname in ((0, "cold"), (1, "hot"), (2, "mild")):
                    m = cid == k_id
                    if bool(m.any()):
                        gs = torch.autograd.grad(traj_obj[m].mean(), p_list, retain_graph=True, allow_unused=True)
                        cg[cname] = float(math.sqrt(sum(float((g.float() ** 2).sum().item()) for g in gs if g is not None)))
                    else:
                        cg[cname] = 0.0
                vals_nz = [v for v in cg.values() if v > 0.0]
                cg["ratio"] = (max(vals_nz) / min(vals_nz)) if len(vals_nz) >= 2 else 1.0
                clim_grads = cg

            opt_a.zero_grad()
            scaler_a.scale(actor_loss).backward()
            _allreduce_grads(raw_policy, is_ddp, world_size)
            scaler_a.unscale_(opt_a)
            torch.nn.utils.clip_grad_norm_(raw_policy.parameters(), 1.0)
            scaler_a.step(opt_a)
            scaler_a.update()
            a_loss_acc += float(shac_obj.item())
            anc_acc += float(anc_mean.item())

        sched_a.step()

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                v_all = torch.stack([
                    target_critic(o["x_z"], o["x_a"], o["x_g_static"], o["oat_hist"], o["M"], zone_mask=o["zone_mask"], ahu_mask=o["ahu_mask"])
                    for o in obs_hist
                ], dim=0).float()
            rewards_t = torch.stack(cost_hist, dim=0).float()
            targets = _td_lambda_targets(rewards_t, v_all, args.gamma, args.lam)

        opt_c.zero_grad()
        T_c = len(obs_hist) - 1
        c_loss_val = 0.0
        chunk_c = 16
        for t0_c in range(0, T_c, chunk_c):
            t1_c = min(t0_c + chunk_c, T_c)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                v_pred_c = torch.stack([
                    raw_critic(o["x_z"], o["x_a"], o["x_g_static"], o["oat_hist"], o["M"], zone_mask=o["zone_mask"], ahu_mask=o["ahu_mask"])
                    for o in obs_hist[t0_c:t1_c]
                ], dim=0).float()
                c_loss_c = F.smooth_l1_loss(v_pred_c, targets[t0_c:t1_c], beta=5.0) * ((t1_c - t0_c) / float(T_c))
            scaler_c.scale(c_loss_c).backward()
            c_loss_val += float(c_loss_c.item())
        _allreduce_grads(raw_critic, is_ddp, world_size)
        scaler_c.unscale_(opt_c)
        torch.nn.utils.clip_grad_norm_(raw_critic.parameters(), 1.0)
        scaler_c.step(opt_c)
        scaler_c.update()
        sched_c.step()

        with torch.no_grad():
            for tp, cp in zip(target_critic.parameters(), raw_critic.parameters()):
                tp.data.mul_(0.95).add_(cp.data, alpha=0.05)

        if rank == 0 and (it == 1 or it % args.eval_every == 0 or it == args.iters):
            val_str = ""
            v_metrics = None
            if val_env is not None:
                v_metrics = _eval_fixed_val(raw_policy, val_env, args.val_steps, args.macro_steps, use_fp16)
                val_str = f"diff={v_metrics['norm_overall']:.4f}(raw={v_metrics['overall']:.5f},m={v_metrics['mild']:.5f}) "
                if v_metrics["norm_overall"] < best_diff_val:
                    best_diff_val = v_metrics["norm_overall"]
                    torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "val": v_metrics, "iter": it}, best_diff_path)

            fdm_metrics = None
            if args.fdm_eval_every > 0 and (it % args.fdm_eval_every == 0 or it == args.iters):
                tmp_eval_p = args.out.with_name(args.out.stem + "_tmp_eval.pt")
                torch.save({"policy": raw_policy.state_dict()}, tmp_eval_p)
                fdm_metrics = eval_hl_ckpt_fdm_by_climate(tmp_eval_p, steps=args.fdm_steps, workers=args.fdm_workers, suite=args.fdm_suite)
                ok_gate, gate_msg = _fdm_gate_check(fdm_metrics, best_fdm_val, fdm_ref_floors, args.fdm_tol)
                if ok_gate:
                    best_fdm_val = fdm_metrics["overall"]
                    torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "fdm": fdm_metrics, "diff": v_metrics, "iter": it}, args.out)
                    gate_msg += " [SAVED best_hl_e2e.pt]"
                print(
                    f"  [FDM  val iter={it:4d}] overall={fdm_metrics['overall']:.5f} (best={best_fdm_val:.5f}) "
                    f"cold={fdm_metrics['cold']:.5f} hot={fdm_metrics['hot']:.5f} mild={fdm_metrics['mild']:.5f} "
                    f"gate={gate_msg} mild_spot={ {k: round(v['score'], 5) for k, v in fdm_metrics['mild_detail'].items()} }",
                    flush=True,
                )

            cg_str = f"grads(c={clim_grads['cold']:.2e},h={clim_grads['hot']:.2e},m={clim_grads['mild']:.2e},r={clim_grads['ratio']:.2f}) " if clim_grads else ""
            row = {
                "iter": it, "norm_cost": a_loss_acc / args.rollout_chunks, "anchor": anc_acc / args.rollout_chunks,
                "critic_mse": c_loss_val, "val": v_metrics, "fdm": fdm_metrics, "clim_grads": clim_grads,
                "tau": tau, "beta": beta, "elapsed_s": time.perf_counter() - t0,
            }
            logs.append(row)
            print(
                f"  [HL-SHAC {it:4d}/{args.iters}] norm={row['norm_cost']:.4f} anc={row['anchor']:.4f} "
                f"{val_str}{cg_str}c_mse={row['critic_mse']:.4f} tau={tau:.2f} beta={beta:.4f} ({row['elapsed_s']:.1f}s)",
                flush=True,
            )

        if is_ddp and args.fdm_eval_every > 0 and (it % args.fdm_eval_every == 0 or it == args.iters):
            dist.barrier()

        if rank == 0 and args.latest_ckpt is not None:
            now_t = time.perf_counter()
            if (now_t - last_save_t) >= args.save_interval_min * 60.0 or it == args.iters:
                args.latest_ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "iter": it, "policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(),
                    "target_critic": target_critic.state_dict(), "opt_a": opt_a.state_dict(), "opt_c": opt_c.state_dict(),
                    "sched_a": sched_a.state_dict(), "sched_c": sched_c.state_dict(),
                    "scaler_a": scaler_a.state_dict(), "scaler_c": scaler_c.state_dict(),
                    "best_diff_val": best_diff_val, "best_fdm_val": best_fdm_val,
                    "fdm_ref_floors": fdm_ref_floors, "logs": logs,
                }, args.latest_ckpt)
                last_save_t = now_t

    if rank == 0:
        last_path = args.out.with_name(args.out.stem + "_last.pt")
        torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "iter": args.iters}, last_path)
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps(logs, indent=2), encoding="utf-8")
        print(f"Saved HL-SHAC best={args.out}, best_diff={best_diff_path}, last={last_path}, log={args.log}", flush=True)

    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
