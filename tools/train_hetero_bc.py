"""Phase 1: Physical-Masked Behavior Cloning + DAgger Fine-Tuning for HeteroBuildingPolicy."""
from __future__ import annotations

import argparse
import gc
import multiprocessing
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit"
DEFAULT_DATA = ROOT / "train_data" / "hetero_bc_data.pt"
DEFAULT_CKPT = ROOT / "checkpoints" / "hetero_bc.pt"

try:
    from tools.collect_bc_dataset import _unscale
    from tools.diff_building_env import discover_training_gins
    from tools.hetero_policy import HeteroBuildingPolicy
except ImportError:
    from collect_bc_dataset import _unscale
    from diff_building_env import discover_training_gins
    from hetero_policy import HeteroBuildingPolicy


def _collate_bc_batch(episodes: list[dict[str, Any]], picks: list[tuple[int, int]], device: torch.device) -> dict[str, torch.Tensor]:
    B = len(picks)
    N_z = max(episodes[ei]["x_z"].shape[1] for ei, _ in picks)
    N_a = max(episodes[ei]["x_a"].shape[1] for ei, _ in picks)

    x_z = torch.zeros(B, N_z, 11, dtype=torch.float32)
    x_a = torch.zeros(B, N_a, 6, dtype=torch.float32)
    x_g = torch.zeros(B, 17, dtype=torch.float32)
    oat_h = torch.zeros(B, 24, dtype=torch.float32)
    M = torch.zeros(B, N_a, N_z, dtype=torch.float32)
    zone_mask = torch.zeros(B, N_z, dtype=torch.float32)
    ahu_mask = torch.zeros(B, N_a, dtype=torch.float32)

    u_a = torch.zeros(B, N_a, dtype=torch.float32)
    p_pa = torch.zeros(B, N_a, dtype=torch.float32)
    recirc = torch.zeros(B, N_a, dtype=torch.float32)
    t_sup = torch.zeros(B, N_a, dtype=torch.float32)
    damper = torch.zeros(B, N_z, dtype=torch.float32)
    reheat = torch.zeros(B, N_z, dtype=torch.float32)
    w_sp = torch.zeros(B, dtype=torch.float32)
    dp_cmd = torch.zeros(B, dtype=torch.float32)
    hws_on = torch.zeros(B, dtype=torch.float32)
    weight = torch.zeros(B, dtype=torch.float32)

    for b, (ei, ti) in enumerate(picks):
        ep = episodes[ei]
        nz = ep["x_z"].shape[1]
        na = ep["x_a"].shape[1]
        x_z[b, :nz] = ep["x_z"][ti].float()
        x_a[b, :na] = ep["x_a"][ti].float()
        x_g[b] = ep["x_g_static"][ti].float()
        oat_h[b] = ep["oat_hist"][ti].float()
        M[b, :na, :nz] = ep["M"].float()
        zone_mask[b, :nz] = 1.0
        ahu_mask[b, :na] = 1.0

        u_a[b, :na] = ep["u_a"][ti].float()
        p_pa[b, :na] = ep["p_pa"][ti].float()
        recirc[b, :na] = ep["recirc"][ti].float()
        t_sup[b, :na] = ep["t_sup"][ti].float()
        damper[b, :nz] = ep["damper"][ti].float()
        reheat[b, :nz] = ep["reheat"][ti].float()
        w_sp[b] = ep["w_sp"][ti].float()
        dp_cmd[b] = ep["dp_cmd"][ti].float()
        hws_on[b] = ep["hws_on"][ti].float()
        weight[b] = ep["weight"][ti].float()

    return {
        "x_z": x_z.to(device), "x_a": x_a.to(device), "x_g": x_g.to(device),
        "oat_h": oat_h.to(device), "M": M.to(device),
        "zone_mask": zone_mask.to(device), "ahu_mask": ahu_mask.to(device),
        "u_a": u_a.to(device), "p_pa": p_pa.to(device), "recirc": recirc.to(device),
        "t_sup": t_sup.to(device), "damper": damper.to(device), "reheat": reheat.to(device),
        "w_sp": w_sp.to(device), "dp_cmd": dp_cmd.to(device), "hws_on": hws_on.to(device),
        "weight": weight.to(device),
    }


def _bc_loss(policy: HeteroBuildingPolicy, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    out = policy(
        batch["x_z"], batch["x_a"], batch["x_g"], batch["oat_h"], batch["M"],
        zone_mask=batch["zone_mask"], ahu_mask=batch["ahu_mask"],
        sample_discrete=False,
    )
    w = batch["weight"].float()  # [B]
    am = batch["ahu_mask"].float()
    zm = batch["zone_mask"].float()

    # 1) Discrete AHU BCE loss
    bce = F.binary_cross_entropy_with_logits(out["logit_u"].float(), batch["u_a"].float(), reduction="none") * am
    loss_u = ((bce.sum(dim=1) / am.sum(dim=1).clamp(min=1.0)) * w).mean()

    # 2) AHU continuous loss (STRICTLY masked by expert u_a* == 1!)
    u_on_a = batch["u_a"].float() * am
    h_z, h_a, h_g = policy.encoder(
        batch["x_z"], batch["x_a"], batch["x_g"], batch["oat_h"], batch["M"],
        zone_mask=batch["zone_mask"], ahu_mask=batch["ahu_mask"],
    )
    m_norm = batch["M"] / batch["M"].sum(dim=1, keepdim=True).clamp(min=1.0)
    h_a_p = torch.bmm(m_norm.transpose(1, 2).to(h_a.dtype), h_a)
    h_z_out = h_z + policy.zone_out_mlp(torch.cat([h_z, h_a_p, h_g.unsqueeze(1).expand(-1, h_z.shape[1], -1)], dim=-1))

    ahu_raw = policy.ahu_cont_head(h_a).float()
    p_pred_norm = torch.sigmoid(ahu_raw[..., 0])               # [0, 1] -> (P - 200)/1800
    rec_pred_norm = torch.sigmoid(ahu_raw[..., 1])             # [0, 1] -> recirc / 0.7
    tsup_pred_norm = torch.sigmoid(ahu_raw[..., 2])            # [0, 1] -> (T_sup - 285)/20

    p_tgt_norm = ((batch["p_pa"].float() - 200.0) / 1800.0).clamp(0.0, 1.0)
    rec_tgt_norm = (batch["recirc"].float() / 0.7).clamp(0.0, 1.0)
    tsup_tgt_norm = ((batch["t_sup"].float() - 285.0) / 20.0).clamp(0.0, 1.0)

    ahu_sq = (p_pred_norm - p_tgt_norm) ** 2 + (rec_pred_norm - rec_tgt_norm) ** 2 + (tsup_pred_norm - tsup_tgt_norm) ** 2
    loss_ahu = (((ahu_sq * u_on_a).sum(dim=1) / u_on_a.sum(dim=1).clamp(min=1.0)) * w).mean()

    # 3) Zone continuous loss (STRICTLY masked by expert u_{a(z)}* == 1!)
    u_on_z = torch.bmm(batch["M"].transpose(1, 2).float(), batch["u_a"].float().unsqueeze(-1)).squeeze(-1) * zm
    z_raw = policy.zone_cont_head(h_z_out).float()
    d_pred_norm = torch.sigmoid(z_raw[..., 0])
    rh_pred = torch.sigmoid(z_raw[..., 1])
    d_tgt_norm = ((batch["damper"].float() - 0.1) / 0.9).clamp(0.0, 1.0)
    z_sq = (d_pred_norm - d_tgt_norm) ** 2 + 1.5 * (rh_pred - batch["reheat"].float()) ** 2
    loss_z = (((z_sq * u_on_z).sum(dim=1) / u_on_z.sum(dim=1).clamp(min=1.0)) * w).mean()

    # 4) Plant continuous loss (masked by hws_on*)
    pl_raw = policy.plant_cont_head(h_g).float()
    w_pred_norm = torch.sigmoid(pl_raw[:, 0])
    dp_pred_norm = torch.sigmoid(pl_raw[:, 1])
    w_tgt_norm = ((batch["w_sp"].float() - 310.0) / 40.0).clamp(0.0, 1.0)
    dp_tgt_norm = ((batch["dp_cmd"].float() - 0.05) / 19.95).clamp(0.0, 1.0)
    loss_pl = (batch["hws_on"].float() * ((w_pred_norm - w_tgt_norm) ** 2 + (dp_pred_norm - dp_tgt_norm) ** 2) * w).mean()

    loss = loss_u + 2.0 * loss_ahu + 2.0 * loss_z + 1.0 * loss_pl
    acc_u = float((((out["logit_u"] > 0.0).float() == batch["u_a"]).float() * am).sum().item() / max(am.sum().item(), 1.0))
    return loss, {"loss": float(loss.item()), "u": float(loss_u.item()), "ahu": float(loss_ahu.item()), "z": float(loss_z.item()), "acc_u": acc_u}


def _recompute_step_weights(episodes: list[dict[str, Any]]) -> None:
    """Apply exact Masked DAgger step weights:
    - comfort_now == 1 or comfort_soon == 1 -> 3.0
    - +/- 3 steps around any AHU u_a on/off transition -> 4.0
    - unoccupied night -> 0.5
    """
    for ep in episodes:
        xg = ep["x_g_static"].float().numpy()
        u_a = ep["u_a"].float().numpy()
        T = xg.shape[0]
        c_active = (xg[:, 4] > 0.5) | (xg[:, 5] > 0.5)
        w = np.where(c_active, 3.0, 0.5).astype(np.float32)
        if T > 1:
            sw = np.zeros(T, dtype=bool)
            chg = np.any(np.abs(u_a[1:] - u_a[:-1]) > 0.5, axis=-1)
            sw[1:] = chg
            sw[:-1] |= chg
            # Dilate by +/- 3 steps
            dil = sw.copy()
            for off in range(1, 4):
                dil[off:] |= sw[:-off]
                dil[:-off] |= sw[off:]
            w = np.where(dil, 4.0, w).astype(np.float32)
        ep["weight"] = torch.from_numpy(w)


def _dagger_rollout_one(job: tuple[str, str, int, bool, str, float, int]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    gin_str, ckpt_str, steps, use_ashp, kit_str, beta_mix, seed = job
    rng = np.random.default_rng(seed)
    kit_p = Path(kit_str)
    os.chdir(kit_p)
    root_str = str(Path(__file__).resolve().parents[1])
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    if str(kit_p) not in sys.path:
        sys.path.insert(0, str(kit_p))

    import gin
    from smart_buildings.evaluate import create_building_meta_data, validate_action
    from smart_buildings.smart_control.environment import hybrid_action_environment
    from smart_buildings.smart_control.simulator import air_source_heat_pump  # noqa: F401
    from tools.hetero_policy import HeteroAttentionPolicyWrapper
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

    student = HeteroAttentionPolicyWrapper(meta, None, ckpt_path=ckpt_str, device="cpu")
    expert = SmartMPCPolicy(meta, None)

    ts = env.reset()
    obs = ts.observation if hasattr(ts, "observation") else ts[0]
    n_z = student.fs.n_zones
    n_a = student.fs.n_ahus

    x_z_l = np.empty((steps, n_z, 11), dtype=np.float32)
    x_a_l = np.empty((steps, n_a, 6), dtype=np.float32)
    x_g_l = np.empty((steps, 17), dtype=np.float32)
    oat_l = np.empty((steps, 24), dtype=np.float32)
    u_a_l = np.empty((steps, n_a), dtype=np.float32)
    p_pa_l = np.empty((steps, n_a), dtype=np.float32)
    rec_l = np.empty((steps, n_a), dtype=np.float32)
    tsup_l = np.empty((steps, n_a), dtype=np.float32)
    damper_l = np.empty((steps, n_z), dtype=np.float32)
    reheat_l = np.empty((steps, n_z), dtype=np.float32)
    w_sp_l = np.empty((steps,), dtype=np.float32)
    dp_l = np.empty((steps,), dtype=np.float32)
    hws_on_l = np.empty((steps,), dtype=np.float32)
    weight_l = np.empty((steps,), dtype=np.float32)

    for t in range(steps):
        obs_a = np.asarray(obs, dtype=np.float64).ravel()
        # Capture student's exact input features BEFORE student updates _prev_*
        nd = student.extract_obs_nodes(obs_a)
        # Step student's network forward without double-calling extract_obs_nodes
        with torch.no_grad():
            out = student.net(
                torch.from_numpy(nd["x_z"]).unsqueeze(0),
                torch.from_numpy(nd["x_a"]).unsqueeze(0),
                torch.from_numpy(nd["x_g_static"]).unsqueeze(0),
                torch.from_numpy(nd["oat_hist"]).unsqueeze(0),
                student.M_t,
                sample_discrete=False,
                supply_lo=student.supply_lo, supply_hi=student.supply_hi,
                water_lo=student.water_lo, water_hi=student.water_hi,
                dp_lo=max(student.dp_lo, 0.05), dp_hi=student.dp_hi,
            )
        # Build student action & update student prev buffers
        u_s = out["u_a"][0].cpu().numpy()
        p_s = out["p_pa"][0].cpu().numpy()
        r_s = out["recirc"][0].cpu().numpy()
        ts_s = out["t_sup"][0].cpu().numpy()
        d_s = out["damper"][0].cpu().numpy()
        rh_s = out["reheat"][0].cpu().numpy()
        w_s = float(out["w_sp"][0].item())
        dp_s = float(out["dp_cmd"][0].item())

        cont_s = np.zeros(student.n_cont, dtype=np.float32)
        disc_s = np.zeros(student.n_dis, dtype=np.int32)
        for ai in range(n_a):
            on = u_s[ai] > 0.5
            if ai < len(disc_s): disc_s[ai] = 1 if on else 0
            if ai < len(student.press_idx): cont_s[student.press_idx[ai]] = student._scale(float(p_s[ai]), student.press_lo, student.press_hi) if on else -1.0
            if ai < len(student.temp_idx): cont_s[student.temp_idx[ai]] = student._scale(float(ts_s[ai]), student.supply_lo, student.supply_hi) if on else 1.0
            if ai < len(student.recirc_idx): cont_s[student.recirc_idx[ai]] = (2.0 * float(np.clip(r_s[ai], 0.0, 0.7)) - 1.0) if on else 1.0
        any_rh_s = False
        for zi, (d_i, r_i) in enumerate(student.zone_slots_dz):
            on_z = u_s[student.fs.zone_ahu[zi]] > 0.5
            dv = float(np.clip(d_s[zi], 0.1, 1.0)) if on_z else 0.1
            rv = float(np.clip(rh_s[zi], 0.0, 1.0)) if on_z else 0.0
            if rv > 0.02: any_rh_s = True
            if d_i is not None: cont_s[d_i] = 2.0 * dv - 1.0
            if r_i is not None: cont_s[r_i] = 2.0 * rv - 1.0
        if student.has_pump_discrete: disc_s[n_a] = 1 if any_rh_s else 0
        if student.has_pump_press: cont_s[student.press_idx[n_a]] = student._scale(dp_s, student.dp_lo, student.dp_hi) if any_rh_s else -1.0
        if student.has_water:
            wc_s = float(np.clip(w_s, student.water_lo, student.water_hi)) if any_rh_s else student.water_lo
            cont_s[student.water_idx[0]] = student._scale(wc_s, student.water_lo, student.water_hi)
            student._last_water_cmd = wc_s
        student._prev_u_a = u_s.astype(np.float32)
        student._prev_p_a = np.where(u_s > 0.5, p_s, 0.0).astype(np.float32)
        student._prev_tsup_a = ts_s.astype(np.float32)
        student._prev_rec_a = r_s.astype(np.float32)
        student._prev_damper = d_s.astype(np.float32)
        student._prev_reheat = rh_s.astype(np.float32)
        student._prev_hws_on = any_rh_s
        act_stu = validate_action({"continuous_action": np.clip(cont_s, -1.0, 1.0), "discrete_action": np.clip(disc_s, 0, 1)}, spec)

        # Query expert MPC label on the exact same observation
        act_exp = validate_action(expert.get_action(obs_a), spec)
        cont = act_exp["continuous_action"]
        disc = act_exp["discrete_action"]
        u_a = np.array([float(disc[i] > 0) for i in range(n_a)], dtype=np.float32)
        p_pa = np.array([_unscale(float(cont[student.press_idx[i]]), student.press_lo, student.press_hi) for i in range(n_a)], dtype=np.float32)
        rec = np.array([0.5 * (float(cont[student.recirc_idx[i]]) + 1.0) for i in range(n_a)], dtype=np.float32)
        tsup = np.array([_unscale(float(cont[student.temp_idx[i]]), student.supply_lo, student.supply_hi) for i in range(n_a)], dtype=np.float32)
        damper = np.array([0.5 * (float(cont[d_i]) + 1.0) if d_i is not None else 0.1 for d_i, _ in student.zone_slots_dz], dtype=np.float32)
        reheat = np.array([0.5 * (float(cont[r_i]) + 1.0) if r_i is not None else 0.0 for _, r_i in student.zone_slots_dz], dtype=np.float32)
        w_sp = _unscale(float(cont[student.water_idx[0]]), student.water_lo, student.water_hi) if student.has_water else 330.0
        dp_cmd = _unscale(float(cont[student.press_idx[n_a]]), student.dp_lo, student.dp_hi) if student.has_pump_press else 10.0
        hws_on = float(disc[n_a] > 0) if student.has_pump_discrete else float(np.any(reheat > 0.02))

        use_exp_step = rng.random() < beta_mix
        if use_exp_step:
            student._prev_u_a = u_a.astype(np.float32)
            student._prev_p_a = np.where(u_a > 0.5, p_pa, 0.0).astype(np.float32)
            student._prev_tsup_a = tsup.astype(np.float32)
            student._prev_rec_a = rec.astype(np.float32)
            student._prev_damper = damper.astype(np.float32)
            student._prev_reheat = reheat.astype(np.float32)
            student._prev_hws_on = hws_on > 0.5
            student._last_water_cmd = w_sp
            act_exec = act_exp
        else:
            act_exec = act_stu

        x_z_l[t] = nd["x_z"]
        x_a_l[t] = nd["x_a"]
        x_g_l[t] = nd["x_g_static"]
        oat_l[t] = nd["oat_hist"]
        u_a_l[t] = u_a
        p_pa_l[t] = p_pa
        rec_l[t] = rec
        tsup_l[t] = tsup
        damper_l[t] = damper
        reheat_l[t] = reheat
        w_sp_l[t] = w_sp
        dp_l[t] = dp_cmd
        hws_on_l[t] = hws_on
        weight_l[t] = 1.0

        res = env.step(act_exec)
        obs = res.observation if hasattr(res, "observation") else res[0]

    return {
        "name": f"{gp.parent.parent.name}/{gp.parent.name}_dagger" + ("_ashp" if use_ashp else ""),
        "M": torch.from_numpy(student.M_np),
        "x_z": torch.from_numpy(x_z_l),
        "x_a": torch.from_numpy(x_a_l),
        "x_g_static": torch.from_numpy(x_g_l),
        "oat_hist": torch.from_numpy(oat_l),
        "u_a": torch.from_numpy(u_a_l),
        "p_pa": torch.from_numpy(p_pa_l),
        "recirc": torch.from_numpy(rec_l),
        "t_sup": torch.from_numpy(tsup_l),
        "damper": torch.from_numpy(damper_l),
        "reheat": torch.from_numpy(reheat_l),
        "w_sp": torch.from_numpy(w_sp_l),
        "dp_cmd": torch.from_numpy(dp_l),
        "hws_on": torch.from_numpy(hws_on_l),
        "weight": torch.from_numpy(weight_l),
        "obs_schema": "ema6h_static_u",
    }


def _pack_episodes(episodes: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pack variable-sized episodes once into contiguous FP16 CPU buffers for fast vectorized slicing."""
    E = len(episodes)
    N_tot = sum(int(ep["x_z"].shape[0]) for ep in episodes)
    N_z_max = max(int(ep["x_z"].shape[1]) for ep in episodes)
    N_a_max = max(int(ep["x_a"].shape[1]) for ep in episodes)

    x_z = torch.zeros(N_tot, N_z_max, 11, dtype=torch.float16)
    x_a = torch.zeros(N_tot, N_a_max, 6, dtype=torch.float16)
    x_g = torch.zeros(N_tot, 17, dtype=torch.float16)
    oat_h = torch.zeros(N_tot, 24, dtype=torch.float16)
    u_a = torch.zeros(N_tot, N_a_max, dtype=torch.float16)
    p_pa = torch.zeros(N_tot, N_a_max, dtype=torch.float16)
    recirc = torch.zeros(N_tot, N_a_max, dtype=torch.float16)
    t_sup = torch.zeros(N_tot, N_a_max, dtype=torch.float16)
    damper = torch.zeros(N_tot, N_z_max, dtype=torch.float16)
    reheat = torch.zeros(N_tot, N_z_max, dtype=torch.float16)
    w_sp = torch.zeros(N_tot, dtype=torch.float16)
    dp_cmd = torch.zeros(N_tot, dtype=torch.float16)
    hws_on = torch.zeros(N_tot, dtype=torch.float16)
    weight = torch.zeros(N_tot, dtype=torch.float16)
    ep_id = torch.zeros(N_tot, dtype=torch.long)

    M_ep = torch.zeros(E, N_a_max, N_z_max, dtype=torch.float16)
    zone_mask_ep = torch.zeros(E, N_z_max, dtype=torch.float16)
    ahu_mask_ep = torch.zeros(E, N_a_max, dtype=torch.float16)

    cur = 0
    for ei, ep in enumerate(episodes):
        T = int(ep["x_z"].shape[0])
        nz = int(ep["x_z"].shape[1])
        na = int(ep["x_a"].shape[1])
        sl = slice(cur, cur + T)

        x_z[sl, :nz] = ep["x_z"].half()
        x_a[sl, :na] = ep["x_a"].half()
        x_g[sl] = ep["x_g_static"].half()
        oat_h[sl] = ep["oat_hist"].half()
        u_a[sl, :na] = ep["u_a"].half()
        p_pa[sl, :na] = ep["p_pa"].half()
        recirc[sl, :na] = ep["recirc"].half()
        t_sup[sl, :na] = ep["t_sup"].half()
        damper[sl, :nz] = ep["damper"].half()
        reheat[sl, :nz] = ep["reheat"].half()
        w_sp[sl] = ep["w_sp"].half()
        dp_cmd[sl] = ep["dp_cmd"].half()
        hws_on[sl] = ep["hws_on"].half()
        weight[sl] = ep["weight"].half()
        ep_id[sl] = ei

        M_ep[ei, :na, :nz] = ep["M"].half()
        zone_mask_ep[ei, :nz] = 1.0
        ahu_mask_ep[ei, :na] = 1.0
        cur += T

    return {
        "x_z": x_z, "x_a": x_a, "x_g": x_g, "oat_h": oat_h,
        "u_a": u_a, "p_pa": p_pa, "recirc": recirc, "t_sup": t_sup,
        "damper": damper, "reheat": reheat,
        "w_sp": w_sp, "dp_cmd": dp_cmd, "hws_on": hws_on, "weight": weight,
        "M_ep": M_ep, "zone_mask_ep": zone_mask_ep, "ahu_mask_ep": ahu_mask_ep,
        "ep_id": ep_id, "n_tot": N_tot,
    }


def _ensure_ema6h_static_u_dataset(episodes: list[dict[str, Any]]) -> int:
    """Migrate legacy TwoNodePhysicsModel BC episodes in-place to ema6h_static_u."""
    alpha = 1.0 / 72.0
    migrated = 0
    for ep in episodes:
        if ep.get("obs_schema") == "ema6h_static_u":
            continue
        xz = ep["x_z"]
        x0 = xz[:, :, 0].float()
        ema = torch.empty_like(x0)
        cur = x0[0].clone()
        ema[0] = cur
        for t in range(1, x0.shape[0]):
            cur = (1.0 - alpha) * cur + alpha * x0[t]
            ema[t] = cur
        xz[:, :, 4] = (ema - x0).to(xz.dtype)
        xz[:, :, 6] = xz[0:1, :, 6].expand_as(xz[:, :, 6])
        ep["obs_schema"] = "ema6h_static_u"
        migrated += 1
    return migrated


def _train_epochs(
    policy: HeteroBuildingPolicy,
    episodes: list[dict[str, Any]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
    use_fp16: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    pack = _pack_episodes(episodes)
    n_tot = int(pack["n_tot"])
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    policy.train()
    for ep_i in range(1, epochs + 1):
        t_ep = time.perf_counter()
        perm = torch.from_numpy(rng.permutation(n_tot)).long()
        stats = {"loss": 0.0, "u": 0.0, "ahu": 0.0, "z": 0.0, "acc_u": 0.0}
        n_b = 0
        for st in range(0, n_tot, batch_size):
            sel = perm[st : st + batch_size]
            if sel.numel() < 8:
                continue
            eid = pack["ep_id"][sel]
            batch = {
                "x_z": pack["x_z"][sel].to(device, non_blocking=True).float(),
                "x_a": pack["x_a"][sel].to(device, non_blocking=True).float(),
                "x_g": pack["x_g"][sel].to(device, non_blocking=True).float(),
                "oat_h": pack["oat_h"][sel].to(device, non_blocking=True).float(),
                "M": pack["M_ep"][eid].to(device, non_blocking=True).float(),
                "zone_mask": pack["zone_mask_ep"][eid].to(device, non_blocking=True).float(),
                "ahu_mask": pack["ahu_mask_ep"][eid].to(device, non_blocking=True).float(),
                "u_a": pack["u_a"][sel].to(device, non_blocking=True).float(),
                "p_pa": pack["p_pa"][sel].to(device, non_blocking=True).float(),
                "recirc": pack["recirc"][sel].to(device, non_blocking=True).float(),
                "t_sup": pack["t_sup"][sel].to(device, non_blocking=True).float(),
                "damper": pack["damper"][sel].to(device, non_blocking=True).float(),
                "reheat": pack["reheat"][sel].to(device, non_blocking=True).float(),
                "w_sp": pack["w_sp"][sel].to(device, non_blocking=True).float(),
                "dp_cmd": pack["dp_cmd"][sel].to(device, non_blocking=True).float(),
                "hws_on": pack["hws_on"][sel].to(device, non_blocking=True).float(),
                "weight": pack["weight"][sel].to(device, non_blocking=True).float(),
            }
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                loss, info = _bc_loss(policy, batch)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            for k in stats:
                stats[k] += info[k]
            n_b += 1
        sched.step()
        if ep_i == 1 or ep_i % 3 == 0 or ep_i == epochs:
            nb = max(n_b, 1)
            print(
                f"  [BC ep {ep_i:2d}/{epochs}] loss={stats['loss']/nb:.4f} "
                f"(u={stats['u']/nb:.4f} ahu={stats['ahu']/nb:.4f} z={stats['z']/nb:.4f}) "
                f"acc_u={100*stats['acc_u']/nb:.2f}% ({time.perf_counter()-t_ep:.1f}s)",
                flush=True,
            )
    del pack
    gc.collect()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dagger-rounds", type=int, default=3)
    ap.add_argument("--dagger-betas", type=str, default="0.5,0.2,0.0")
    ap.add_argument("--dagger-days", type=int, default=3)
    ap.add_argument("--dagger-scens", type=int, default=8)
    ap.add_argument("--eval-after-dagger", action="store_true")
    ap.add_argument("--gate-overall", type=float, default=0.0074)
    ap.add_argument("--gate-mild-max", type=float, default=0.0030)
    ap.add_argument("--enforce-gate", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--kit-dir", type=Path, default=None)
    ap.add_argument("--amp-fp16", action="store_true", help="Enable FP16 autocast on CUDA")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    use_fp16 = bool(args.amp_fp16 and dev.type == "cuda")
    print(f"Training HeteroBuildingPolicy BC on device={dev} (fp16={use_fp16})", flush=True)

    episodes = torch.load(args.data, map_location="cpu", weights_only=False)
    n_mig = _ensure_ema6h_static_u_dataset(episodes)
    if n_mig > 0:
        print(f"Migrated {n_mig}/{len(episodes)} BC episodes -> ema6h_static_u schema", flush=True)
    _recompute_step_weights(episodes)
    policy = HeteroBuildingPolicy().to(dev)

    t0 = time.perf_counter()
    _train_epochs(policy, episodes, args.epochs, args.batch_size, args.lr, dev, use_fp16=use_fp16)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": policy.state_dict(), "obs_schema": "ema6h_static_u"}, args.out)
    print(f"Saved BC checkpoint to {args.out} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if args.dagger_rounds > 0:
        import glob
        kit_p = args.kit_dir if args.kit_dir is not None else KIT
        if not (kit_p / "smart_buildings").is_dir():
            for cand in (
                Path("/kaggle/input/neurips-2026-smart-buildings"),
                Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                *sorted(Path("/kaggle/input").glob("*smart*")),
            ):
                if (cand / "smart_buildings").is_dir():
                    kit_p = cand
                    break
        if not (kit_p / "smart_buildings").is_dir():
            for pat in ("/kaggle/input/*/smart_buildings", "/kaggle/input/*/*/smart_buildings", "/kaggle/input/*/*/*/smart_buildings"):
                hits = sorted(glob.glob(pat))
                if hits:
                    kit_p = Path(hits[0]).parent
                    break
        ts_root = kit_p / "smart_buildings" / "training_scenarios"
        gins: list[Path] = []
        for b_name in ("building_train_1", "building_train_2", "building_train_4", "building_train_5", "building_train_7"):
            b_dir = ts_root / b_name
            if b_dir.is_dir():
                gins.extend(sorted(b_dir.glob("*/config.gin")))
        if not gins:
            gins = discover_training_gins()
        pick_gins = []
        for key in ("fairbanks", "phoenix", "minneapolis", "atlanta", "denver", "singapore"):
            for g in gins:
                if key in str(g) and g not in pick_gins:
                    pick_gins.append(g)
                    break
        for g in gins:
            if len(pick_gins) >= args.dagger_scens:
                break
            if g not in pick_gins:
                pick_gins.append(g)

        betas = [float(x.strip()) for x in args.dagger_betas.split(",") if x.strip()]
        mp_ctx = multiprocessing.get_context("spawn")
        for dr in range(1, args.dagger_rounds + 1):
            beta_mix = betas[dr - 1] if (dr - 1) < len(betas) else 0.0
            print(f"\n--- DAgger Round {dr}/{args.dagger_rounds} (beta_exp={beta_mix:.2f}, {len(pick_gins)} scenarios x {args.dagger_days}d) ---", flush=True)
            jobs = [(str(g), str(args.out), args.dagger_days * 288, (i % 4 == 0), str(kit_p), beta_mix, 100 * dr + i) for i, g in enumerate(pick_gins)]
            new_eps = []
            t_r = time.perf_counter()
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
                futs = [ex.submit(_dagger_rollout_one, j) for j in jobs]
                for done_i, fut in enumerate(as_completed(futs), 1):
                    ep = fut.result()
                    new_eps.append(ep)
                    print(f"  [DAgger R{dr} {done_i}/{len(jobs)}] {ep['name']:42s} steps={ep['x_z'].shape[0]} ({time.perf_counter()-t_r:.1f}s)", flush=True)
            _recompute_step_weights(new_eps)
            episodes.extend(new_eps)
            _train_epochs(policy, episodes, max(5, args.epochs // 2), args.batch_size, args.lr * 0.4, dev, seed=42 + dr, use_fp16=use_fp16)
            torch.save({"policy": policy.state_dict(), "obs_schema": "ema6h_static_u"}, args.out)
            print(f"Updated DAgger checkpoint at {args.out}", flush=True)

    if args.eval_after_dagger:
        try:
            from tools.eval_hetero_real import eval_ckpt_fdm_by_climate
        except ImportError:
            from eval_hetero_real import eval_ckpt_fdm_by_climate
        res = eval_ckpt_fdm_by_climate(args.out, steps=1440, workers=max(1, min(args.workers, 4)), suite="auto", kit_dir=args.kit_dir)
        mild_scores = [v["score"] for v in res["mild_detail"].values()]
        mild_max = max(mild_scores) if mild_scores else res["mild"]
        passed = (res["overall"] < args.gate_overall) and (mild_max < args.gate_mild_max)
        print(
            f"\n[DAgger Promotion Gate] overall={res['overall']:.5f} (limit < {args.gate_overall:.5f}) | "
            f"cold={res['cold']:.5f} hot={res['hot']:.5f} mild={res['mild']:.5f} mild_max={mild_max:.5f} (limit < {args.gate_mild_max:.5f}) "
            f"-> {'PASS' if passed else 'FAIL'}",
            flush=True,
        )
        if args.enforce_gate and not passed:
            sys.exit(2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

