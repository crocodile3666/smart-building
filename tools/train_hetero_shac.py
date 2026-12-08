"""Phase 2: Physics-Decoded Zone-GRU + Zone-GAT Dual-T4 DDP SHAC (H=72, Multi-Day).

Upgrades:
- Scale-invariant 5-step Differentiable Physics Decoder + 16-dim Per-Zone GRU + Sparse Zone<->Zone GAT.
- H = 72 (6h) Actor BPTT with gradient checkpointing every 12 steps.
- Continuous 72h multi-day rollout (ep_chunks=12 x H=72 = 864 steps) without resetting thermal/GRU state.
- Cross-chunk TD(lambda) Critic over 4 consecutive chunks (288 steps = 24h).
- Fast GPU on-policy distillation warm-start when --bc-ckpt is omitted, and beta -> 0.0 anneal.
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
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

try:
    import torch._functorch.config as _ft_cfg
    _ft_cfg.donated_buffer = False
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIB = ROOT / "train_data" / "diff_physics_lib.pt"
DEFAULT_OUT = ROOT / "checkpoints" / "hetero_shac.pt"
DEFAULT_LOG = ROOT / "eval_kaggle_aligned" / "results" / "hetero_shac_log.json"

try:
    from tools.diff_building_env import BatchedDiffBuildingEnv, _extract_one_scenario
    from tools.diff_mpc_layer import diff_mpc_step
    from tools.eval_hetero_real import _resolve_kit_dir, eval_ckpt_fdm_by_climate
    from tools.hetero_policy import GRU_DIM, HeteroBuildingCritic, HeteroBuildingPolicy
except ImportError:
    from diff_building_env import BatchedDiffBuildingEnv, _extract_one_scenario
    from diff_mpc_layer import diff_mpc_step
    from eval_hetero_real import _resolve_kit_dir, eval_ckpt_fdm_by_climate
    from hetero_policy import GRU_DIM, HeteroBuildingCritic, HeteroBuildingPolicy


def _td_lambda_targets(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    T, _ = rewards.shape
    targets = torch.zeros_like(rewards)
    ret = values[T]
    for t in range(T - 1, -1, -1):
        ret = rewards[t] + gamma * ((1.0 - lam) * values[t + 1] + lam * ret)
        targets[t] = ret
    return targets


def _action_anchor_loss(
    act: dict[str, torch.Tensor],
    act_ref: dict[str, torch.Tensor],
    M: torch.Tensor,
    zone_mask: torch.Tensor,
    ahu_mask: torch.Tensor,
) -> torch.Tensor:
    """Physically normalized masked L2 distance in action space: ||a_theta - a_ref||^2."""
    p_u = torch.sigmoid(act["logit_u"].float())
    if "logit_u" in act_ref:
        p_u_ref = torch.sigmoid(act_ref["logit_u"].float())
        u_ref_hard = (act_ref["logit_u"].float() > 0.0).float() * ahu_mask
    else:
        p_u_ref = act_ref["u_a"].float().clamp(0.0, 1.0)
        u_ref_hard = (p_u_ref > 0.5).float() * ahu_mask

    d_u = (((p_u - p_u_ref) ** 2) * ahu_mask).sum(dim=1) / ahu_mask.sum(dim=1).clamp(min=1.0)
    d_ahu = (
        (
            ((act["p_pa"].float() - act_ref["p_pa"].float()) / 1800.0) ** 2
            + ((act["recirc"].float() - act_ref["recirc"].float()) / 0.7) ** 2
            + ((act["t_sup"].float() - act_ref["t_sup"].float()) / 20.0) ** 2
        )
        * u_ref_hard
    ).sum(dim=1) / u_ref_hard.sum(dim=1).clamp(min=1.0)

    u_z_ref = torch.bmm(M.transpose(1, 2).float(), u_ref_hard.unsqueeze(-1)).squeeze(-1) * zone_mask
    d_z = (
        (
            ((act["damper"].float() - act_ref["damper"].float()) / 0.9) ** 2
            + (act["reheat"].float() - act_ref["reheat"].float()) ** 2
        )
        * u_z_ref
    ).sum(dim=1) / u_z_ref.sum(dim=1).clamp(min=1.0)

    d_pl = ((act["w_sp"].float() - act_ref["w_sp"].float()) / 40.0) ** 2 + (
        (act["dp_cmd"].float() - act_ref["dp_cmd"].float()) / 20.0
    ) ** 2
    return (d_u + d_ahu + d_z + 0.5 * d_pl).mean()


def _cosine_val(start: float, end: float, frac: float) -> float:
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * min(max(frac, 0.0), 1.0)))


def _pack_light_obs(obs: dict[str, torch.Tensor], h_gru: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "x_z": obs["x_z"].detach().half(),
        "x_a": obs["x_a"].detach().half(),
        "x_g_static": obs["x_g_static"].detach().half(),
        "oat_hist": obs["oat_hist"].detach().half(),
        "h_gru": h_gru.detach().half(),
    }


def _eval_fixed_val(
    policy: HeteroBuildingPolicy,
    val_env: BatchedDiffBuildingEnv,
    val_steps: int,
    use_fp16: bool,
) -> dict[str, float]:
    was_training = policy.training
    policy.eval()
    obs = val_env.reset_fixed_val(ep_len=val_steps, start_on_monday=True)
    h_gru = torch.zeros(val_env.B, val_env.N_z, GRU_DIM, device=val_env.device, dtype=torch.float32)
    norm_acc = torch.zeros(val_env.B, device=val_env.device, dtype=torch.float32)
    raw_acc = torch.zeros(val_env.B, device=val_env.device, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(val_steps):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                act = policy(
                    obs["x_z"], obs["x_a"], obs["x_g_static"], obs["oat_hist"], obs["M"],
                    zone_mask=obs["zone_mask"], ahu_mask=obs["ahu_mask"],
                    A_adj=obs["A_adj"], h_gru=h_gru, phys_ctx=obs["phys_ctx"],
                    sample_discrete=False,
                )
            h_gru = act["h_gru"]
            obs, norm_cost = val_env.step(act, add_noise=False)
            norm_acc += norm_cost
            raw_acc += val_env.last_raw_cost
    if was_training:
        policy.train()

    norm_ep = norm_acc / val_steps
    raw_ep = raw_acc / val_steps
    cid = val_env.climate_id
    out = {
        "norm_overall": float(norm_ep.mean().item()),
        "overall": float(raw_ep.mean().item()),
    }
    for k_id, name in ((0, "cold"), (1, "hot"), (2, "mild")):
        m = cid == k_id
        out[name] = float(raw_ep[m].mean().item()) if bool(m.any()) else 0.0
        out[f"norm_{name}"] = float(norm_ep[m].mean().item()) if bool(m.any()) else 0.0
    return out


def _passes_climate_gate(
    cur: dict[str, float], ref_floors: dict[str, float], tol: float
) -> bool:
    for cl in ("cold", "hot", "mild"):
        if ref_floors[cl] > 0.0 and cur[cl] > ref_floors[cl] * (1.0 + tol):
            return False
    return True


def _smooth_norm_cost(nc: torch.Tensor, cap: float = 20.0) -> torch.Tensor:
    ex = F.relu(nc - cap)
    return nc - ex + cap * torch.log1p(ex / cap)


def _broadcast_module(mod: torch.nn.Module, is_ddp: bool) -> None:
    if not is_ddp:
        return
    for p in mod.parameters():
        dist.broadcast(p.data, src=0)


def _allreduce_grads(mod: torch.nn.Module, is_ddp: bool, world_size: int) -> None:
    if not is_ddp:
        return
    for p in mod.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)


def _distill_from_mpc(
    policy: HeteroBuildingPolicy,
    env: BatchedDiffBuildingEnv,
    iters: int,
    horizon: int,
    use_fp16: bool,
    is_ddp: bool,
    world_size: int,
    rank: int,
) -> None:
    """Fast GPU on-policy distillation against differentiable MPC_v10.1."""
    if iters <= 0:
        return
    opt_d = torch.optim.AdamW(policy.parameters(), lr=1.0e-3, weight_decay=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(iters, 1), eta_min=2.0e-4)
    scaler_d = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=use_fp16)
    policy.train()
    for di in range(1, iters + 1):
        obs = env.reset_batch(ep_len=horizon)
        zero_hl = {
            "ahu_dt_shift": torch.zeros(env.B, env.N_a, device=env.device),
            "ahu_pre_bias": torch.zeros(env.B, env.N_a, device=env.device),
            "ahu_econ_bias": torch.zeros(env.B, env.N_a, device=env.device),
            "ahu_comf_mult": torch.ones(env.B, env.N_a, device=env.device),
            "plant_water_bias": torch.zeros(env.B, device=env.device),
        }
        h_gru = torch.zeros(env.B, env.N_z, GRU_DIM, device=env.device, dtype=torch.float32)
        loss_acc = torch.zeros((), device=env.device, dtype=torch.float32)
        acc_u_sum = 0.0
        for _ in range(horizon):
            with torch.no_grad():
                act_mpc = diff_mpc_step(env, zero_hl, tau=0.3, sample_discrete=False)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                act = policy(
                    obs["x_z"], obs["x_a"], obs["x_g_static"], obs["oat_hist"], obs["M"],
                    zone_mask=obs["zone_mask"], ahu_mask=obs["ahu_mask"],
                    A_adj=obs["A_adj"], h_gru=h_gru, phys_ctx=obs["phys_ctx"],
                    sample_discrete=True, tau=1.0,
                )
            h_gru = act["h_gru"]
            am_f = obs["ahu_mask"].float()
            bce = F.binary_cross_entropy_with_logits(
                act["logit_u"].float(), act_mpc["u_a"].float(), reduction="none"
            ) * am_f
            loss_u = (bce.sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)).mean()
            loss_act = _action_anchor_loss(act, act_mpc, obs["M"], obs["zone_mask"], obs["ahu_mask"])
            loss_acc = loss_acc + (2.0 * loss_u + 2.0 * loss_act) / float(horizon)
            with torch.no_grad():
                u_pred_h = (act["logit_u"].float() > 0.0).float()
                u_tgt_h = (act_mpc["u_a"].float() > 0.5).float()
                acc_u_sum += float((((u_pred_h == u_tgt_h).float() * am_f).sum() / am_f.sum().clamp(min=1.0)).item())
                obs, _ = env.step(act_mpc)
            env.detach_state()
        opt_d.zero_grad()
        scaler_d.scale(loss_acc).backward()
        _allreduce_grads(policy, is_ddp, world_size)
        scaler_d.unscale_(opt_d)
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        scaler_d.step(opt_d)
        scaler_d.update()
        sched_d.step()
        if rank == 0 and (di == 1 or di % 25 == 0 or di == iters):
            print(f"  [MPC distill {di:3d}/{iters}] loss={float(loss_acc.item()):.4f} acc_u={acc_u_sum/float(horizon):.3f}", flush=True)


def run_segment_with_optional_ckpt(
    policy: HeteroBuildingPolicy,
    bc_policy: HeteroBuildingPolicy,
    env: BatchedDiffBuildingEnv,
    h_gru: torch.Tensor,
    h_gru_bc: torch.Tensor,
    t0_step: int,
    seg_len: int,
    g_pow_start: float,
    gamma: float,
    tau: float,
    beta: float,
    use_fp16: bool,
    use_ckpt: bool,
    noise_q_seg: torch.Tensor,
    obs_noise_seg: torch.Tensor,
    obs_noise_0: torch.Tensor,
    gumbel_u_seg: torch.Tensor,
    rec_buf: list[tuple[dict[str, torch.Tensor], torch.Tensor]],
    bc_end_buf: list[torch.Tensor],
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run seg_len steps with deterministic pre-sampled noise and optional gradient checkpointing."""
    state_in = env.get_state_tuple()
    M_ep = env.M
    A_adj_ep = env.A_adj
    zm_ep = env.zone_mask
    am_ep = env.ahu_mask

    def _seg_fn(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        st_tup = args[:13]
        hg = args[13]
        env.set_state_tuple(st_tup, t0_step)
        obs_cur = env.get_obs_nodes(add_obs_noise=True, obs_noise=obs_noise_0)
        disc_seg = torch.zeros(env.B, device=env.device, dtype=torch.float32)
        anc_seg = torch.zeros((), device=env.device, dtype=torch.float32)
        g_p = g_pow_start
        hg_bc = h_gru_bc
        first_pass = len(rec_buf) == 0

        for k in range(seg_len):
            obs_det = {
                "x_z": obs_cur["x_z"].detach(),
                "x_a": obs_cur["x_a"].detach(),
                "x_g_static": obs_cur["x_g_static"].detach(),
                "oat_hist": obs_cur["oat_hist"].detach(),
                "phys_ctx": {pk: pv.detach() for pk, pv in obs_cur["phys_ctx"].items()},
            }
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                act = policy(
                    obs_det["x_z"], obs_det["x_a"], obs_det["x_g_static"], obs_det["oat_hist"], M_ep,
                    zone_mask=zm_ep, ahu_mask=am_ep, A_adj=A_adj_ep, h_gru=hg,
                    phys_ctx=obs_det["phys_ctx"], sample_discrete=True, tau=tau,
                    gumbel_u=gumbel_u_seg[k],
                )
            hg = act["h_gru"]
            if beta > 0.0:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                        act_bc = bc_policy(
                            obs_cur["x_z"], obs_cur["x_a"], obs_cur["x_g_static"], obs_cur["oat_hist"], M_ep,
                            zone_mask=zm_ep, ahu_mask=am_ep, A_adj=A_adj_ep, h_gru=hg_bc,
                            phys_ctx=obs_cur["phys_ctx"], sample_discrete=False,
                        )
                    hg_bc = act_bc["h_gru"]
                anc_seg = anc_seg + _action_anchor_loss(act, act_bc, M_ep, zm_ep, am_ep)

            obs_cur, norm_cost = env.step(
                act, add_noise=True, noise_q=noise_q_seg[k], obs_noise=obs_noise_seg[k]
            )
            norm_cost_s = _smooth_norm_cost(norm_cost)
            disc_seg = disc_seg + g_p * norm_cost_s
            g_p *= gamma
            if first_pass:
                rec_buf.append((_pack_light_obs(obs_cur, hg), norm_cost_s.detach()))
        if first_pass:
            bc_end_buf.append(hg_bc.detach())
        return (*env.get_state_tuple(), hg, disc_seg, anc_seg)

    if use_ckpt:
        out_tup = _torch_checkpoint(_seg_fn, *state_in, h_gru, use_reentrant=False)
    else:
        out_tup = _seg_fn(*state_in, h_gru)

    state_out = out_tup[:13]
    env.set_state_tuple(state_out, t0_step + seg_len)
    return state_out, out_tup[13], out_tup[14], out_tup[15]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    ap.add_argument("--bc-ckpt", type=Path, default=None, help="Optional pretrained BC checkpoint; if omitted, runs GPU MPC distillation")
    ap.add_argument("--mpc-distill-iters", type=int, default=250)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--latest-ckpt", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=256, help="Per-GPU/process batch size")
    ap.add_argument("--horizon", type=int, default=48, help="Short-horizon BPTT steps (48 = 4h)")
    ap.add_argument("--rollout-chunks", type=int, default=3, help="Consecutive chunks per iter for Critic TD(lambda) (3*48 = 144 = 12h)")
    ap.add_argument("--ep-chunks", type=int, default=18, help="Continuous multi-day chunks without env reset (18*48 = 864 = 72h)")
    ap.add_argument("--ckpt-seg", type=int, default=12, help="Gradient checkpoint segment length (0 = disabled)")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--actor-lr", type=float, default=1.0e-4)
    ap.add_argument("--actor-lr-min", type=float, default=1.0e-5)
    ap.add_argument("--max-grad-skip", type=float, default=500.0, help="Skip actor optimizer step if pre-clip grad norm exceeds this (0 disables)")
    ap.add_argument("--critic-lr", type=float, default=1.0e-3)
    ap.add_argument("--critic-warmup", type=int, default=50)
    ap.add_argument("--beta-start", type=float, default=0.05)
    ap.add_argument("--beta-end", type=float, default=0.0)
    ap.add_argument("--beta-zero-frac", type=float, default=0.5)
    ap.add_argument("--tau-start", type=float, default=1.0)
    ap.add_argument("--tau-end", type=float, default=0.3)
    ap.add_argument("--tau-anneal-iters", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--val-steps", type=int, default=576)
    ap.add_argument("--fdm-eval-every", type=int, default=100, help="Run real 2D FDM hold-out eval every N iters (0=off)")
    ap.add_argument("--fdm-steps", type=int, default=1440, help="Steps for periodic real 2D FDM eval")
    ap.add_argument("--fdm-workers", type=int, default=4)
    ap.add_argument("--fdm-suite", type=str, default="auto")
    ap.add_argument("--fdm-tol", type=float, default=0.02, help="Max relative degradation allowed on diff val (0.02 = 2%%)")
    ap.add_argument("--fdm-mild-cap", type=float, default=0.0, help="Optional hard cap on mild_mean for best_e2e.pt (<=0 disables)")
    ap.add_argument("--save-interval-min", type=float, default=30.0)
    ap.add_argument("--amp-fp16", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fixed-nz-max", type=int, default=None)
    ap.add_argument("--fixed-na-max", type=int, default=None)
    ap.add_argument("--comf-margin-k", type=float, default=0.0)
    ap.add_argument("--comf-weight-scale", type=float, default=1.0)
    ap.add_argument("--asym-dr-lo", type=float, default=0.95)
    ap.add_argument("--asym-dr-hi", type=float, default=1.10)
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
            f"SHAC E2E-Phys training: world_size={world_size}, dev={dev}, B/rank={args.batch_size}, "
            f"H={args.horizon}, chunks={args.rollout_chunks}, ep_chunks={args.ep_chunks}, ckpt_seg={args.ckpt_seg}, "
            f"iters={args.iters}, fp16={use_fp16}, compile={args.compile}, fdm_every={args.fdm_eval_every}, "
            f"beta=[{args.beta_start:.3f}->{args.beta_end:.3f}@{args.beta_zero_frac:.2f}], "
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

    raw_policy = HeteroBuildingPolicy().to(dev)
    if args.bc_ckpt is not None and args.bc_ckpt.exists():
        ck = torch.load(args.bc_ckpt, map_location=dev, weights_only=False)
        sd = ck["policy"] if isinstance(ck, dict) and "policy" in ck else ck
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        raw_policy.load_state_dict(sd)
        if rank == 0:
            print(f"Loaded BC checkpoint from {args.bc_ckpt}", flush=True)
    else:
        _broadcast_module(raw_policy, is_ddp)
        _distill_from_mpc(
            raw_policy, env, iters=args.mpc_distill_iters, horizon=min(36, args.horizon),
            use_fp16=use_fp16, is_ddp=is_ddp, world_size=world_size, rank=rank,
        )

    bc_policy = copy.deepcopy(raw_policy).to(dev).eval()
    for p in bc_policy.parameters():
        p.requires_grad_(False)

    raw_critic = HeteroBuildingCritic().to(dev)
    target_critic = copy.deepcopy(raw_critic).to(dev)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    policy = raw_policy
    critic = raw_critic

    opt_a = torch.optim.AdamW(policy.parameters(), lr=args.actor_lr, weight_decay=1e-5)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=1e-5)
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
    diff_ref_floors: dict[str, float] = {}
    best_fdm_val = float("inf")
    fdm_ref_floors: dict[str, float] = {}
    logs: list[dict[str, Any]] = []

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
        diff_ref_floors = dict(res_ck.get("diff_ref_floors", {}))
        best_fdm_val = float(res_ck.get("best_fdm_val", float("inf")))
        fdm_ref_floors = dict(res_ck.get("fdm_ref_floors", {}))
        logs = list(res_ck.get("logs", []))
        if rank == 0:
            print(f"Resumed from {args.resume} at iter={start_iter}, best_diff={best_diff_val:.5f}, best_fdm={best_fdm_val:.5f}", flush=True)

    _broadcast_module(raw_policy, is_ddp)
    _broadcast_module(bc_policy, is_ddp)
    _broadcast_module(raw_critic, is_ddp)
    _broadcast_module(target_critic, is_ddp)

    iter_steps = args.horizon * args.rollout_chunks
    ep_max_len = max(args.ep_chunks, args.rollout_chunks) * args.horizon

    # Phase 2A: Critic warm-up (Actor strictly frozen)
    if start_iter == 1 and args.critic_warmup > 0:
        if rank == 0:
            print(f"Critic warm-up ({args.critic_warmup} rollouts x {iter_steps} steps, Actor frozen)...", flush=True)
        for p in raw_policy.parameters():
            p.requires_grad_(False)
        for wi in range(1, args.critic_warmup + 1):
            obs = env.reset_batch(ep_len=iter_steps)
            h_gru_w = torch.zeros(args.batch_size, env.N_z, GRU_DIM, device=dev, dtype=torch.float32)
            ep_M, ep_A, ep_zm, ep_am = env.M, env.A_adj, env.zone_mask, env.ahu_mask
            obs_hist = [_pack_light_obs(obs, h_gru_w)]
            cost_hist = []
            with torch.no_grad():
                for _ in range(iter_steps):
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                        act = policy(
                            obs["x_z"], obs["x_a"], obs["x_g_static"], obs["oat_hist"], ep_M,
                            zone_mask=ep_zm, ahu_mask=ep_am, A_adj=ep_A, h_gru=h_gru_w,
                            phys_ctx=obs["phys_ctx"], sample_discrete=False,
                        )
                    h_gru_w = act["h_gru"]
                    obs, norm_cost = env.step(act)
                    obs_hist.append(_pack_light_obs(obs, h_gru_w))
                    cost_hist.append(_smooth_norm_cost(norm_cost))
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    v_all = torch.stack([
                        target_critic(
                            o["x_z"].float(), o["x_a"].float(), o["x_g_static"].float(), o["oat_hist"].float(), ep_M,
                            zone_mask=ep_zm, ahu_mask=ep_am, A_adj=ep_A, h_gru=o["h_gru"].float(),
                        )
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
                        critic(
                            o["x_z"].float(), o["x_a"].float(), o["x_g_static"].float(), o["oat_hist"].float(), ep_M,
                            zone_mask=ep_zm, ahu_mask=ep_am, A_adj=ep_A, h_gru=o["h_gru"].float(),
                        )
                        for o in obs_hist[t0_c:t1_c]
                    ], dim=0).float()
                    c_loss_c = F.smooth_l1_loss(v_pred_c, targets[t0_c:t1_c], beta=5.0) * ((t1_c - t0_c) / float(T_c))
                scaler_c.scale(c_loss_c).backward()
                c_loss_val += float(c_loss_c.item())
            _allreduce_grads(raw_critic, is_ddp, world_size)
            scaler_c.unscale_(opt_c)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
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
        v0 = _eval_fixed_val(raw_policy, val_env, args.val_steps, use_fp16)
        best_diff_val = v0["norm_overall"]
        diff_ref_floors = {"cold": v0["cold"], "hot": v0["hot"], "mild": v0["mild"]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "val": v0, "iter": 0}, best_diff_path)
        torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "val": v0, "iter": 0}, args.out)
        print(
            f"  [diff val iter=0] norm={v0['norm_overall']:.4f} raw={v0['overall']:.5f} "
            f"(cold={v0['cold']:.5f} hot={v0['hot']:.5f} mild={v0['mild']:.5f})",
            flush=True,
        )
        if args.fdm_eval_every > 0:
            fdm0 = eval_ckpt_fdm_by_climate(args.out, steps=args.fdm_steps, workers=args.fdm_workers, suite=args.fdm_suite)
            best_fdm_val = fdm0["overall"]
            fdm_ref_floors = {"cold": fdm0["cold"], "hot": fdm0["hot"], "mild": fdm0["mild"]}
            ps0 = fdm0.get("per_scenario", {}).values()
            comf0 = sum(v["comf"] for v in ps0) / max(len(ps0), 1)
            ec0 = sum(v["ec"] for v in ps0) / max(len(ps0), 1)
            print(
                f"  [FDM  val iter=0] overall={fdm0['overall']:.5f} (COMF={comf0:.5f} EC={ec0:.5f}) "
                f"(cold={fdm0['cold']:.5f} hot={fdm0['hot']:.5f} mild={fdm0['mild']:.5f}) "
                f"mild_spot={ {k: round(v['score'], 5) for k, v in fdm0['mild_detail'].items()} }",
                flush=True,
            )
            try:
                fb_fdm = fdm0.get("per_scenario", {}).get("building_train_8/fairbanks_8")
                fb_gin = _resolve_kit_dir() / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8" / "config.gin"
                if fb_fdm is not None and fb_gin.is_file():
                    fb_item = _extract_one_scenario(str(fb_gin), use_ashp=False)
                    fb_env = BatchedDiffBuildingEnv(
                        [fb_item], batch_size=1, device=dev, param_jitter=0.0,
                        bias_k_std=0.0, step_noise_k=0.0, obs_temp_noise_k=0.0, balanced_climates=False,
                    )
                    fb_obs = fb_env.reset_fixed_val(ep_len=args.fdm_steps, start_on_monday=False)
                    fb_h_gru = torch.zeros(1, fb_env.N_z, GRU_DIM, device=dev, dtype=torch.float32)
                    d_tot_acc = d_comf_acc = d_ec_acc = d_u_acc = 0.0
                    raw_policy.eval()
                    with torch.no_grad():
                        for _ in range(args.fdm_steps):
                            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                                fb_act = raw_policy(
                                    fb_obs["x_z"], fb_obs["x_a"], fb_obs["x_g_static"], fb_obs["oat_hist"], fb_obs["M"],
                                    zone_mask=fb_obs["zone_mask"], ahu_mask=fb_obs["ahu_mask"],
                                    A_adj=fb_obs["A_adj"], h_gru=fb_h_gru, phys_ctx=fb_obs["phys_ctx"],
                                    sample_discrete=False,
                                )
                            fb_h_gru = fb_act["h_gru"]
                            fb_obs, _ = fb_env.step(fb_act, add_noise=False)
                            d_tot_acc += float(fb_env.last_raw_cost[0].item())
                            d_comf_acc += float(fb_env.last_comf_cost[0].item())
                            d_ec_acc += float(fb_env.last_ec_cost[0].item())
                            d_u_acc += float(fb_act["u_a"][0, : fb_item["n_a"]].mean().item())
                    raw_policy.train()
                    n_s = float(args.fdm_steps)
                    d_tot, d_comf, d_ec, d_u = d_tot_acc / n_s, d_comf_acc / n_s, d_ec_acc / n_s, d_u_acc / n_s
                    f_tot, f_comf, f_ec = float(fb_fdm["score"]), float(fb_fdm["comf"]), float(fb_fdm["ec"])
                    gap = 100.0 * (d_tot - f_tot) / max(f_tot, 1e-6)
                    print(
                        f"  [iter=0 SIM2SIM CHECK building_train_8/fairbanks_8] "
                        f"DIFF_CL={d_tot:.5f} (COMF={d_comf:.5f} EC={d_ec:.5f} u_on={d_u:.3f}) vs "
                        f"FDM_CL={f_tot:.5f} (COMF={f_comf:.5f} EC={f_ec:.5f}) | gap={gap:+.1f}%",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  [iter=0 SIM2SIM CHECK skipped: {exc}]", flush=True)
    if is_ddp and args.fdm_eval_every > 0:
        dist.barrier()

    t0 = time.perf_counter()
    last_save_t = t0
    ep_active = False
    skipped_steps = 0
    h_gru = torch.zeros(args.batch_size, env.N_z, GRU_DIM, device=dev, dtype=torch.float32) if ep_active else None
    h_gru_bc = None

    for it in range(start_iter, args.iters + 1):
        tau_frac = min(1.0, (it - 1) / max(args.tau_anneal_iters - 1, 1))
        tau = _cosine_val(args.tau_start, args.tau_end, tau_frac)
        beta_denom = max(int(round(args.iters * args.beta_zero_frac)) - 1, 1)
        beta_frac = min(1.0, (it - 1) / beta_denom) if args.beta_zero_frac > 0.0 else 1.0
        beta = _cosine_val(args.beta_start, args.beta_end, beta_frac)

        # Continuous multi-day rollout: only reset when episode reaches ep_max_len (e.g. 72h)
        if (not ep_active) or (env.t_step + iter_steps > ep_max_len):
            obs = env.reset_batch(ep_len=ep_max_len)
            h_gru = torch.zeros(args.batch_size, env.N_z, GRU_DIM, device=dev, dtype=torch.float32)
            h_gru_bc = torch.zeros_like(h_gru)
            ep_active = True
        else:
            env.detach_state()
            h_gru = h_gru.detach()
            h_gru_bc = h_gru_bc.detach()
            obs = env.get_obs_nodes(add_obs_noise=True)

        ep_M, ep_A, ep_zm, ep_am = env.M, env.A_adj, env.zone_mask, env.ahu_mask
        obs_hist = [_pack_light_obs(obs, h_gru)]
        cost_hist: list[torch.Tensor] = []
        a_loss_acc = 0.0
        anc_acc = 0.0
        clim_grads: dict[str, float] | None = None
        seg_step = args.ckpt_seg if args.ckpt_seg > 0 else args.horizon

        for ch_i in range(args.rollout_chunks):
            env.detach_state()
            h_gru = h_gru.detach()
            h_gru_bc = h_gru_bc.detach()
            disc_cost = torch.zeros(args.batch_size, device=dev, dtype=torch.float32)
            anc_sum = torch.zeros((), device=dev, dtype=torch.float32)
            g_pow = 1.0
            cur_obs_noise_0 = (
                torch.randn_like(env.prev_ta) * env.obs_temp_noise_k
                if env.obs_temp_noise_k > 0.0
                else torch.zeros_like(env.prev_ta)
            )

            for s0 in range(0, args.horizon, seg_step):
                s_len = min(seg_step, args.horizon - s0)
                noise_q_seg = (
                    torch.randn(s_len, env.B, env.N_z, device=dev, dtype=torch.float32) * (env.step_noise_k * env.ca.unsqueeze(0))
                    if env.step_noise_k > 0.0
                    else torch.zeros(s_len, env.B, env.N_z, device=dev, dtype=torch.float32)
                )
                obs_noise_seg = (
                    torch.randn(s_len, env.B, env.N_z, device=dev, dtype=torch.float32) * env.obs_temp_noise_k
                    if env.obs_temp_noise_k > 0.0
                    else torch.zeros(s_len, env.B, env.N_z, device=dev, dtype=torch.float32)
                )
                gumbel_u_seg = torch.rand(s_len, env.B, env.N_a, device=dev, dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5)

                rec_buf: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
                bc_end_buf: list[torch.Tensor] = []
                _, h_gru, seg_disc, seg_anc = run_segment_with_optional_ckpt(
                    policy=policy, bc_policy=bc_policy, env=env,
                    h_gru=h_gru, h_gru_bc=h_gru_bc,
                    t0_step=env.t_step, seg_len=s_len, g_pow_start=g_pow, gamma=args.gamma,
                    tau=tau, beta=beta, use_fp16=use_fp16, use_ckpt=(args.ckpt_seg > 0),
                    noise_q_seg=noise_q_seg, obs_noise_seg=obs_noise_seg,
                    obs_noise_0=cur_obs_noise_0, gumbel_u_seg=gumbel_u_seg,
                    rec_buf=rec_buf, bc_end_buf=bc_end_buf,
                )
                disc_cost = disc_cost + seg_disc
                anc_sum = anc_sum + seg_anc
                g_pow *= (args.gamma ** s_len)
                if bc_end_buf:
                    h_gru_bc = bc_end_buf[0]
                for o_l, nc_s in rec_buf:
                    obs_hist.append(o_l)
                    cost_hist.append(nc_s)
                cur_obs_noise_0 = obs_noise_seg[-1]

            end_obs = env.get_obs_nodes(add_obs_noise=False)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                v_end = target_critic(
                    end_obs["x_z"], end_obs["x_a"], end_obs["x_g_static"],
                    end_obs["oat_hist"], ep_M, zone_mask=ep_zm, ahu_mask=ep_am,
                    A_adj=ep_A, h_gru=h_gru,
                ).float()
            traj_obj = (disc_cost + g_pow * v_end) / float(args.horizon)
            shac_obj = traj_obj.mean()
            anc_mean = anc_sum / float(args.horizon)
            actor_loss = shac_obj + beta * anc_mean

            post_chunk_state = tuple(t.detach() for t in env.get_state_tuple())
            post_chunk_t = env.t_step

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
            env.set_state_tuple(post_chunk_state, post_chunk_t)
            _allreduce_grads(raw_policy, is_ddp, world_size)
            scaler_a.unscale_(opt_a)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
            skip_local = (not math.isfinite(grad_norm)) or (args.max_grad_skip > 0.0 and grad_norm > args.max_grad_skip)
            if is_ddp:
                skip_t = torch.tensor([1 if skip_local else 0], device=dev, dtype=torch.int32)
                dist.all_reduce(skip_t, op=dist.ReduceOp.MAX)
                skip_step = bool(skip_t.item() > 0)
            else:
                skip_step = skip_local
            if skip_step:
                opt_a.zero_grad()
                scaler_a.update()
                skipped_steps += 1
                if rank == 0:
                    print(f"  [SKIP iter={it} ch={ch_i}] grad_norm={grad_norm:.2f} > {args.max_grad_skip:.1f}", flush=True)
            else:
                scaler_a.step(opt_a)
                scaler_a.update()
            a_loss_acc += float(shac_obj.item())
            anc_acc += float(anc_mean.item())

        rewards_t = torch.stack(cost_hist, dim=0).float()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                v_all = torch.stack([
                    target_critic(
                        o["x_z"].float(), o["x_a"].float(), o["x_g_static"].float(), o["oat_hist"].float(), ep_M,
                        zone_mask=ep_zm, ahu_mask=ep_am, A_adj=ep_A, h_gru=o["h_gru"].float(),
                    )
                    for o in obs_hist
                ], dim=0).float()
            targets = _td_lambda_targets(rewards_t, v_all, args.gamma, args.lam)

        c_loss_val = 0.0
        T_c = len(obs_hist) - 1
        chunk_c = 16
        for _ in range(2):
            opt_c.zero_grad()
            c_loss_val = 0.0
            for t0_c in range(0, T_c, chunk_c):
                t1_c = min(t0_c + chunk_c, T_c)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    v_pred_c = torch.stack([
                        critic(
                            o["x_z"].float(), o["x_a"].float(), o["x_g_static"].float(), o["oat_hist"].float(), ep_M,
                            zone_mask=ep_zm, ahu_mask=ep_am, A_adj=ep_A, h_gru=o["h_gru"].float(),
                        )
                        for o in obs_hist[t0_c:t1_c]
                    ], dim=0).float()
                    c_loss_c = F.smooth_l1_loss(v_pred_c, targets[t0_c:t1_c], beta=5.0) * ((t1_c - t0_c) / float(T_c))
                scaler_c.scale(c_loss_c).backward()
                c_loss_val += float(c_loss_c.item())
            _allreduce_grads(raw_critic, is_ddp, world_size)
            scaler_c.unscale_(opt_c)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            scaler_c.step(opt_c)
            scaler_c.update()

        with torch.no_grad():
            for tp, cp in zip(target_critic.parameters(), raw_critic.parameters()):
                tp.data.mul_(0.95).add_(cp.data, alpha=0.05)

        sched_a.step()
        sched_c.step()

        diff_val = None
        if rank == 0 and val_env is not None and (it % args.eval_every == 0 or it == args.iters):
            diff_val = _eval_fixed_val(raw_policy, val_env, args.val_steps, use_fp16)
            gate_ok = _passes_climate_gate(diff_val, diff_ref_floors, args.fdm_tol)
            if gate_ok and diff_val["norm_overall"] < best_diff_val:
                best_diff_val = diff_val["norm_overall"]
                for cl in ("cold", "hot", "mild"):
                    diff_ref_floors[cl] = min(diff_ref_floors[cl], diff_val[cl])
                torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "val": diff_val, "iter": it}, best_diff_path)
                if args.fdm_eval_every <= 0:
                    torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "val": diff_val, "iter": it}, args.out)

        fdm_val = None
        run_fdm = args.fdm_eval_every > 0 and (it % args.fdm_eval_every == 0 or it == args.iters)
        if run_fdm:
            if rank == 0:
                tmp_eval_p = args.out.with_name(args.out.stem + "_tmp_eval.pt")
                torch.save({"policy": raw_policy.state_dict()}, tmp_eval_p)
                fdm_val = eval_ckpt_fdm_by_climate(tmp_eval_p, steps=args.fdm_steps, workers=args.fdm_workers, suite=args.fdm_suite)
                mild_ok = (fdm_val["mild"] <= fdm_ref_floors.get("mild", 1e9) * (1.0 + args.fdm_tol)) and (
                    args.fdm_mild_cap <= 0.0 or fdm_val["mild"] <= args.fdm_mild_cap
                )
                cold_ok = fdm_val["cold"] <= fdm_ref_floors.get("cold", 1e9) * (1.0 + args.fdm_tol)
                hot_ok = fdm_val["hot"] <= fdm_ref_floors.get("hot", 1e9) * (1.0 + args.fdm_tol)
                overall_ok = fdm_val["overall"] < best_fdm_val
                gate_ok = mild_ok and cold_ok and hot_ok
                saved_tag = ""
                if gate_ok and overall_ok:
                    best_fdm_val = fdm_val["overall"]
                    for cl in ("cold", "hot", "mild"):
                        fdm_ref_floors[cl] = min(fdm_ref_floors[cl], fdm_val[cl])
                    torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "fdm": fdm_val, "iter": it}, args.out)
                    saved_tag = " [SAVED best_e2e.pt]"
                reasons = []
                if not mild_ok:
                    reasons.append(f"mild>{args.fdm_mild_cap:.4f}" if (args.fdm_mild_cap > 0.0 and fdm_val["mild"] > args.fdm_mild_cap) else "mild_reg")
                if not cold_ok: reasons.append("cold_reg")
                if not hot_ok: reasons.append("hot_reg")
                if not overall_ok: reasons.append("not_overall_best")
                ps_it = fdm_val.get("per_scenario", {}).values()
                comf_it = sum(v["comf"] for v in ps_it) / max(len(ps_it), 1)
                ec_it = sum(v["ec"] for v in ps_it) / max(len(ps_it), 1)
                print(
                    f"  [FDM  val iter={it:4d}] overall={fdm_val['overall']:.5f} (best={best_fdm_val:.5f}, COMF={comf_it:.5f}, EC={ec_it:.5f}) "
                    f"cold={fdm_val['cold']:.5f} hot={fdm_val['hot']:.5f} mild={fdm_val['mild']:.5f} "
                    f"gate={'PASS' if gate_ok else 'BLOCK:' + ','.join(reasons)}{saved_tag} "
                    f"mild_spot={ {k: round(v['score'], 5) for k, v in fdm_val['mild_detail'].items()} }",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()

        if rank == 0:
            mean_norm = float(rewards_t.mean().item())
            logs.append({
                "iter": it, "t_step": env.t_step, "tau": tau, "beta": beta, "lr_a": opt_a.param_groups[0]["lr"],
                "norm_cost": mean_norm, "skipped_steps": skipped_steps, "anchor": anc_acc / args.rollout_chunks,
                "clim_grads": clim_grads,
                "diff_val": diff_val, "fdm_val": fdm_val,
                "best_diff_val": best_diff_val, "best_fdm_val": best_fdm_val,
                "actor_obj": a_loss_acc / args.rollout_chunks, "critic_mse": c_loss_val,
            })
            if it == 1 or it % args.eval_every == 0 or it == args.iters:
                d_str = f"diff={diff_val['norm_overall']:.4f}(m={diff_val['mild']:.5f})" if diff_val is not None else ""
                g_str = f"grads(c={clim_grads['cold']:.2e},h={clim_grads['hot']:.2e},m={clim_grads['mild']:.2e},r={clim_grads['ratio']:.2f})" if clim_grads else ""
                print(
                    f"  [SHAC {it:4d}/{args.iters} t={env.t_step:3d}] norm={mean_norm:.4f} anc={anc_acc/args.rollout_chunks:.4f} "
                    f"{d_str} {g_str} c_mse={c_loss_val:.4f} tau={tau:.2f} beta={beta:.4f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

            now_t = time.perf_counter()
            if args.latest_ckpt is not None and ((now_t - last_save_t) >= args.save_interval_min * 60.0 or it == args.iters):
                args.latest_ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "iter": it,
                    "best_diff_val": best_diff_val,
                    "diff_ref_floors": diff_ref_floors,
                    "best_fdm_val": best_fdm_val,
                    "fdm_ref_floors": fdm_ref_floors,
                    "policy": raw_policy.state_dict(),
                    "critic": raw_critic.state_dict(),
                    "target_critic": target_critic.state_dict(),
                    "opt_a": opt_a.state_dict(),
                    "opt_c": opt_c.state_dict(),
                    "sched_a": sched_a.state_dict(),
                    "sched_c": sched_c.state_dict(),
                    "scaler_a": scaler_a.state_dict(),
                    "scaler_c": scaler_c.state_dict(),
                    "logs": logs,
                }, args.latest_ckpt)
                last_save_t = now_t

    if rank == 0:
        final_path = args.out.with_name(args.out.stem + "_last.pt")
        torch.save({"policy": raw_policy.state_dict(), "critic": raw_critic.state_dict(), "best_diff_val": best_diff_val, "best_fdm_val": best_fdm_val}, final_path)
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps(logs, indent=2), encoding="utf-8")
        print(f"Saved SHAC best={args.out}, best_diff={best_diff_path}, last={final_path}, log={args.log}", flush=True)

    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
