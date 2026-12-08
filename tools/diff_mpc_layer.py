"""Differentiable Low-Level MPC Layer for High-Level Residual SHAC.

Maps 5 bounded high-level residual knobs:
  - ahu_dt_shift     [B, N_a] in [-1.5, +1.5] K
  - ahu_pre_bias     [B, N_a] in [-4.5, +1.5] K
  - ahu_econ_bias    [B, N_a] in [-1.0, +1.0] K
  - ahu_comf_mult    [B, N_a] in [0.25, 3.5]
  - plant_water_bias [B]      in [-1.0, +1.0]
to full low-level HVAC commands {u_a, p_pa, recirc, t_sup, damper, reheat, w_sp, dp_cmd}
in strict FP32 while preserving clean autograd gradients through BatchedDiffBuildingEnv.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from tools.diff_building_env import AIR_RHO_CP, BatchedDiffBuildingEnv
    from tools.smart_mpc import MAX_DISCHARGE_T, P_DESIGN, VAV_KV, WATER_RHO_CP
except ImportError:
    from diff_building_env import AIR_RHO_CP, BatchedDiffBuildingEnv
    from smart_mpc import MAX_DISCHARGE_T, P_DESIGN, VAV_KV, WATER_RHO_CP


def diff_mpc_step(
    env: BatchedDiffBuildingEnv,
    hl_action: dict[str, torch.Tensor],
    tau: float = 0.3,
    sample_discrete: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute differentiable low-level MPC actions from high-level residual knobs."""
    with torch.amp.autocast("cuda", enabled=False):
        t = env.t_step
        idx = 288 + t
        oat_now = env.oat_traj[:, idx].float()
        oat_b = oat_now.unsqueeze(1)
        comfort_now = env.cnow_traj[:, t].float()
        occ_z = env.occ_traj[:, t].float()
        zone_mask = env.zone_mask.float()
        ahu_mask = env.ahu_mask.float()
        M = env.M.float()
        m_t = M.transpose(1, 2)

        ta_s = env.prev_ta.float()
        ts_s = env.ts.float()
        te_s = env.te.float()
        lo_b = env.lo.float().unsqueeze(1)
        hi_b = env.hi.float().unsqueeze(1)

        dt_shift = hl_action["ahu_dt_shift"].float().clamp(-1.5, 1.5) * ahu_mask
        pre_bias = hl_action["ahu_pre_bias"].float().clamp(-4.5, 1.5) * ahu_mask
        econ_bias = hl_action["ahu_econ_bias"].float().clamp(-1.0, 1.0) * ahu_mask
        comf_mult = hl_action["ahu_comf_mult"].float().clamp(0.25, 3.5)
        water_bias = hl_action["plant_water_bias"].float().clamp(-1.0, 1.0)

        dt_shift_z = torch.bmm(m_t, dt_shift.unsqueeze(-1)).squeeze(-1)
        pre_bias_z = torch.bmm(m_t, pre_bias.unsqueeze(-1)).squeeze(-1)
        comf_mult_z = torch.bmm(m_t, comf_mult.unsqueeze(-1)).squeeze(-1).clamp(0.25, 3.5)

        occ_tot = (occ_z * zone_mask).sum(dim=1)
        day_active = ((comfort_now > 0.5) | (occ_tot > 0.5)).unsqueeze(1)
        tts_h = env.tts_traj[:, t].float().unsqueeze(1) * 6.0
        in_pre_win = (~day_active) & (tts_h > 0.0) & (tts_h <= 2.2)
        active_win = day_active | in_pre_win

        # 1-step free-float prediction using Schur-complement thermal network
        frac_int = torch.where(day_active, torch.ones_like(comfort_now.unsqueeze(1)), env.standby_frac.unsqueeze(1))
        q_int = (
            env.int_gain_wm2.unsqueeze(1) * env.area_m2 * frac_int
            + env.occ_sensible_w.unsqueeze(1) * occ_z * day_active.float()
        ) * zone_mask
        diag_u = torch.diagonal(env.U_lap, dim1=-2, dim2=-1)
        off_u = env.U_lap - torch.diag_embed(diag_u)
        ax_off = torch.bmm(off_u, ta_s.unsqueeze(-1)).squeeze(-1)
        rhs_free = (
            env.ca * ta_s
            + env.mc * ts_s
            + env.g_in * env.inv_e * (env.cew * te_s + env.g_out * oat_b)
            + q_int
            - ax_off
        )
        inv_d_free = 1.0 / (env.ca + env.mc + env.me + diag_u + (1.0 - zone_mask))
        tf_1 = (rhs_free * inv_d_free) * zone_mask

        # Shifted comfort bounds & comf_mult target buffer (exact 0 shift at dt_shift==0 with non-zero 0.5 grad)
        lo_day = torch.minimum(lo_b + F.silu(dt_shift_z * 4.0) / 4.0, hi_b - 0.40)
        hi_day = torch.maximum(hi_b - F.silu(-dt_shift_z * 4.0) / 4.0, lo_b + 0.40)
        tgt_buf = 0.06088 * torch.clamp(comf_mult_z.clamp(min=0.25).sqrt(), 0.4, 2.0)

        lo_pre = lo_b + pre_bias_z - 2.5 * F.relu(tts_h - 0.35)
        hi_pre = hi_b - 0.03326 - pre_bias_z + 2.0 * F.relu(tts_h - 0.35)

        cold_day = F.relu((lo_day + tgt_buf) - tf_1)
        hot_day = F.relu(tf_1 - (hi_day - tgt_buf))
        cold_pre = F.relu(lo_pre - tf_1)
        hot_pre = F.relu(tf_1 - hi_pre)

        cold_need = torch.where(day_active, cold_day, torch.where(in_pre_win, cold_pre, torch.zeros_like(tf_1))) * zone_mask
        hot_need = torch.where(day_active, hot_day, torch.where(in_pre_win, hot_pre, torch.zeros_like(tf_1))) * zone_mask
        need_z = cold_need + hot_need

        # Differentiable AHU ON/OFF gate
        ahu_need = torch.bmm(M, need_z.unsqueeze(-1)).squeeze(-1)
        demand_logit = torch.where(
            active_win,
            (ahu_need - 0.03) * 10.0,
            torch.full_like(ahu_need, -6.0),
        )
        if sample_discrete:
            u_rnd = torch.rand_like(demand_logit).clamp(1e-4, 1.0 - 1e-4)
            g_noise = torch.log(u_rnd) - torch.log1p(-u_rnd)
            y_soft = torch.sigmoid((demand_logit + g_noise) / max(float(tau), 0.1))
        else:
            y_soft = torch.sigmoid(demand_logit / max(float(tau), 0.1))
        y_hard = (demand_logit > 0.0).float() if not sample_discrete else (y_soft > 0.5).float()
        u_a = (y_hard - y_soft.detach() + y_soft) * ahu_mask

        # Supply air temperature & economizer recirculation
        heat_a = torch.bmm(M, cold_need.unsqueeze(-1)).squeeze(-1)
        cool_a = torch.bmm(M, hot_need.unsqueeze(-1)).squeeze(-1)
        is_heat_a = torch.sigmoid((heat_a - cool_a) * 6.0)

        nz_a = M.sum(dim=2).clamp(min=1.0)
        ret_a = torch.bmm(M, ta_s.unsqueeze(-1)).squeeze(-1) / nz_a
        econ_open = torch.sigmoid((ret_a - oat_b - (1.0 + econ_bias)) * 2.0)
        recirc_cool = 0.7 * (1.0 - econ_open)
        recirc = (is_heat_a * 0.7 + (1.0 - is_heat_a) * recirc_cool).clamp(0.0, 0.7) * ahu_mask
        free_econ_ok = econ_open * torch.sigmoid((293.0 - oat_b) * 1.0)
        t_sup_cool = 285.0 + 20.0 * free_econ_ok
        t_sup = (is_heat_a * 305.0 + (1.0 - is_heat_a) * t_sup_cool).clamp(285.0, 305.0) * ahu_mask + 295.0 * (1.0 - ahu_mask)

        # Analytical thermal demand -> damper, static pressure, reheat & water loop
        t_mix_a_est = recirc * ret_a + (1.0 - recirc) * oat_b
        t_sup_est_a = torch.minimum(t_mix_a_est, t_sup)
        t_sup_est_z = torch.bmm(m_t, t_sup_est_a.unsqueeze(-1)).squeeze(-1)

        w_zone = env.ca + env.mc + env.me + diag_u
        q_heat_z = w_zone * cold_need
        q_cool_z = w_zone * hot_need
        flow_heat_z = q_heat_z / (AIR_RHO_CP * (MAX_DISCHARGE_T - ta_s).clamp(min=4.0))
        flow_cool_z = q_cool_z / (AIR_RHO_CP * (ta_s - t_sup_est_z).clamp(min=1.5))
        flow_req_z = torch.maximum(flow_heat_z, flow_cool_z) * zone_mask

        r_z = flow_req_z / env.flow_max.clamp(min=0.1)
        r_ahu_max = (M * r_z.unsqueeze(1)).max(dim=2).values
        p_pa = (200.0 + 1000.0 * F.softplus((r_ahu_max ** 2 - 0.20) * 8.0) / 8.0).clamp(200.0, 2000.0) * ahu_mask

        p_z = torch.bmm(m_t, p_pa.clamp(min=200.0).unsqueeze(-1)).squeeze(-1)
        sqrt_p_z = torch.sqrt((p_z / P_DESIGN).clamp(min=0.05))
        damper = (flow_req_z / (env.flow_max * sqrt_p_z).clamp(min=0.05)).clamp(0.1, 1.0) * zone_mask
        c_air_est_z = AIR_RHO_CP * damper * env.flow_max * sqrt_p_z

        heat_active_z = torch.sigmoid(((lo_day + 0.5) - tf_1) * 4.0)
        u_z = torch.bmm(m_t, u_a.unsqueeze(-1)).squeeze(-1)
        q_rh_req_z = F.relu(q_heat_z + c_air_est_z * F.relu((lo_day + tgt_buf) - t_sup_est_z) * heat_active_z) * zone_mask * u_z

        tw_avail = torch.where(
            env.is_ashp.float() > 0.5,
            torch.full_like(env.t_water.float(), 350.0),
            env.t_water.float().clamp(min=298.0),
        ).unsqueeze(1)
        gap_w = (tw_avail - t_sup_est_z).clamp(min=1.0)
        w_flow_req = (q_rh_req_z / gap_w) / WATER_RHO_CP
        w_max = w_flow_req.max(dim=1).values
        dp_needed = (w_max * 3600.0 / (0.97 * max(float(VAV_KV), 0.05))) ** 2
        any_rh_gate = torch.sigmoid((q_rh_req_z.max(dim=1).values - 50.0) * 0.1)
        dp_cmd = (any_rh_gate * dp_needed.clamp(min=0.05, max=20.0)).clamp(0.0, 20.0)
        reheat = (w_flow_req * 3600.0 / (max(float(VAV_KV), 0.05) * torch.sqrt(dp_cmd.clamp(min=0.05)).unsqueeze(1))).clamp(0.0, 1.0) * zone_mask

        # Plant water setpoint (idle-gated for boiler)
        w_base = torch.where(oat_now < 280.0, torch.full_like(oat_now, 330.0), torch.full_like(oat_now, 314.0))
        hrs_left = (env.tte_traj[:, t].float() * 12.0).clamp(min=0.0)
        coast_gate = (
            torch.sigmoid((1.5 + 0.75 * water_bias - hrs_left) * 4.0)
            * (env.t_water.float() > 316.0).float()
            * day_active.squeeze(1).float()
        )
        w_sp_active = (w_base + 8.0 * water_bias) * (1.0 - coast_gate) + 310.0 * coast_gate
        w_sp_boiler = 310.0 + any_rh_gate * (w_sp_active - 310.0)
        w_sp = torch.where(env.is_ashp.float() > 0.5, torch.full_like(oat_now, 350.0), w_sp_boiler).clamp(310.0, 350.0)

        return {
            "u_a": u_a,
            "p_pa": p_pa,
            "recirc": recirc,
            "t_sup": t_sup,
            "damper": damper,
            "reheat": reheat,
            "w_sp": w_sp,
            "dp_cmd": dp_cmd,
        }
