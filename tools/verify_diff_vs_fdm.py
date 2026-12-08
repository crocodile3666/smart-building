"""Anti-hacking unit checks + 4-scenario closed-loop MPC_v10.1 sim-to-sim consistency check."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from tools.diff_building_env import BatchedDiffBuildingEnv, _extract_one_scenario, _physics_step_kernel
from tools.smart_mpc import MIN_DAMPER, SmartMPCPolicy


def run_part_a_unit_checks() -> None:
    print("=== Part A: Anti-Hacking & NaN-Safe Physics Unit Checks ===")
    B, N_z, N_a = 1, 2, 1
    M = torch.ones(B, N_a, N_z)
    zm = torch.ones(B, N_z)
    am = torch.ones(B, N_a)

    # 1. Hard physical clamps + Straight-Through u_a gradient
    u_raw = torch.tensor([[0.6]], requires_grad=True)
    y_hard = (u_raw > 0.5).float()
    u_a = y_hard - u_raw.detach() + u_raw  # ST binary 1.0 with grad=1.0

    res = _physics_step_kernel(
        u_a=u_a,
        p_pa=torch.tensor([[10.0]]),
        rec=torch.tensor([[0.95]]),
        t_sp=torch.tensor([[290.0]]),
        damper=torch.tensor([[0.01, 0.01]]),
        reheat=torch.tensor([[1.0, 1.0]]),
        w_sp=torch.tensor([350.0]),
        dp_cmd=torch.tensor([20.0]),
        ta=torch.tensor([[290.0, 290.0]]),
        ts=torch.tensor([[290.0, 290.0]]),
        te=torch.tensor([[290.0, 290.0]]),
        t_water=torch.tensor([350.0]),
        oat_now=torch.tensor([270.0]),
        comfort_now=torch.tensor([1.0]),
        occ_z=torch.tensor([[2.0, 1.0]]),
        e_price=torch.tensor([0.18]),
        e_carb=torch.tensor([0.09]),
        g_price=torch.tensor([0.03]),
        g_carb=torch.tensor([0.19]),
        noise_q=torch.zeros(B, N_z),
        M=M, zone_mask=zm, ahu_mask=am,
        ca=torch.full((B, N_z), 5e5), mc=torch.full((B, N_z), 1e4), me=torch.full((B, N_z), 5e3),
        ret_s=torch.full((B, N_z), 0.99), gain_s=torch.full((B, N_z), 0.01),
        g_in=torch.full((B, N_z), 1e3), g_out=torch.full((B, N_z), 1e3),
        cew=torch.full((B, N_z), 1e5), inv_e=torch.full((B, N_z), 1.0 / 102_000.0),
        U_lap=torch.zeros(B, N_z, N_z), flow_max=torch.full((B, N_z), 2.0),
        ahu_max_flow=torch.full((B, N_a), 20.0), area_m2=torch.full((B, N_z), 60.0),
        lo=torch.tensor([294.0]), hi=torch.tensor([297.0]),
        max_elec_w=torch.tensor([80_000.0]), max_gas_w=torch.tensor([205_000.0]),
        int_gain_wm2=torch.tensor([10.0]), standby_frac=torch.tensor([0.2]),
        occ_sensible_w=torch.tensor([70.0]), pump_eff=torch.tensor([0.98]), header_res=torch.tensor([0.0]),
        is_ashp=torch.tensor([1.0]), ashp_cap_w=torch.tensor([180_000.0]),
        q_bias_z=torch.zeros(B, N_z), oa_eff_scale=torch.ones(B, 1), coil_eff_scale=torch.ones(B, 1),
    )
    _, _, _, _, _, total_cost, _, _, _, pump_w, fan_w, _, _ = res
    total_cost.backward()
    assert u_raw.grad is not None and abs(float(u_raw.grad.item())) > 1e-6, "ST u_a gradient killed!"
    assert float(fan_w.item()) > 0.0 and float(pump_w.item()) > 0.0
    assert abs(float(fan_w.item()) - 36.5419) < 0.2, f"Hard clamp fan_w mismatch: {fan_w.item()}"
    print(f"  [OK] Hard clamps + ST grad={u_raw.grad.item():.4f}, fan_w={fan_w.item():.2f} W, pump_w={pump_w.item():.2f} W")

    # 2. ASHP 180 kW cap on BOTH delivered coil heat AND billed electricity
    N_z8 = 8
    res2 = _physics_step_kernel(
        u_a=torch.tensor([[1.0]]),
        p_pa=torch.tensor([[2000.0]]),
        rec=torch.tensor([[0.7]]),
        t_sp=torch.tensor([[288.0]]),
        damper=torch.ones(1, N_z8),
        reheat=torch.ones(1, N_z8),
        w_sp=torch.tensor([350.0]),
        dp_cmd=torch.tensor([20.0]),
        ta=torch.full((1, N_z8), 285.0),
        ts=torch.full((1, N_z8), 285.0),
        te=torch.full((1, N_z8), 285.0),
        t_water=torch.tensor([350.0]),
        oat_now=torch.tensor([265.0]),
        comfort_now=torch.tensor([1.0]),
        occ_z=torch.ones(1, N_z8),
        e_price=torch.tensor([0.18]),
        e_carb=torch.tensor([0.09]),
        g_price=torch.tensor([0.03]),
        g_carb=torch.tensor([0.19]),
        noise_q=torch.zeros(B, N_z8),
        M=torch.ones(B, N_a, N_z8), zone_mask=torch.ones(B, N_z8), ahu_mask=am,
        ca=torch.full((B, N_z8), 5e5), mc=torch.full((B, N_z8), 1e4), me=torch.full((B, N_z8), 5e3),
        ret_s=torch.full((B, N_z8), 0.99), gain_s=torch.full((B, N_z8), 0.01),
        g_in=torch.full((B, N_z8), 1e3), g_out=torch.full((B, N_z8), 1e3),
        cew=torch.full((B, N_z8), 1e5), inv_e=torch.full((B, N_z8), 1e-5),
        U_lap=torch.zeros(B, N_z8, N_z8), flow_max=torch.full((B, N_z8), 2.5),
        ahu_max_flow=torch.full((B, N_a), 20.0), area_m2=torch.full((B, N_z8), 60.0),
        lo=torch.tensor([294.0]), hi=torch.tensor([297.0]),
        max_elec_w=torch.tensor([80_000.0]), max_gas_w=torch.tensor([205_000.0]),
        int_gain_wm2=torch.tensor([10.0]), standby_frac=torch.tensor([0.2]),
        occ_sensible_w=torch.tensor([70.0]), pump_eff=torch.tensor([0.98]), header_res=torch.tensor([0.0]),
        is_ashp=torch.tensor([1.0]), ashp_cap_w=torch.tensor([180_000.0]),
        q_bias_z=torch.zeros(B, N_z8), oa_eff_scale=torch.ones(B, 1), coil_eff_scale=torch.ones(B, 1),
    )
    _, _, _, _, _, _, _, elec2, _, pump2, fan2, chill2, q_rh2 = res2
    cop_exp = max(1.0, min(3.2 + (265.0 - 280.15) * 0.05, 5.0))
    assert abs(float(q_rh2.item()) - 180_000.0) < 1.0, f"Expected 180 kW capped heat, got {q_rh2.item()}"
    assert abs(float((elec2 - fan2 - chill2 - pump2).item()) - 180_000.0 / cop_exp) < 1.0
    print(f"  [OK] ASHP 180 kW cap synchronized: q_rh_tot={q_rh2.item():.1f} W, ashp_elec={(elec2-fan2-chill2-pump2).item():.1f} W (cop={cop_exp:.3f})")

    # 3. COMF formula exactness vs base_setpoint_energy_carbon_reward.py
    for dev_val in (0.0, 2.0, 5.0, 8.0, 12.0):
        ta_t = torch.tensor([[294.0 - dev_val, 294.0]])
        occ_t = torch.tensor([[3.0, 1.0]])
        sf_ref = (dev_val / 5.0) if dev_val <= 5.0 else (1.0 + ((dev_val - 5.0) / 5.0) ** 2)
        comf_ref = 0.6 * (sf_ref * 3.0 / 4.0)
        dev_d = torch.relu(294.0 - ta_t) + torch.relu(ta_t - 297.0)
        over5_d = torch.relu(dev_d - 5.0)
        dev_in_d = dev_d - over5_d
        sf_d = dev_in_d * 0.2 + (over5_d * 0.2) ** 2
        comf_d = 0.6 * ((sf_d * occ_t).sum() / occ_t.sum()).item()
        assert abs(comf_d - comf_ref) < 1e-5, f"COMF mismatch at dev={dev_val}: {comf_d} vs {comf_ref}"
    print("  [OK] COMF curve & fractional occupancy weighting match base_setpoint_energy_carbon_reward.py")

    # 4. Zero-NaN autograd check at dp_cmd=0.0 and u_a=0.0
    u0 = torch.tensor([[0.0]], requires_grad=True)
    p0 = torch.tensor([[200.0]], requires_grad=True)
    dp0 = torch.tensor([0.0], requires_grad=True)
    rh0 = torch.tensor([[0.0, 0.0]], requires_grad=True)
    dm0 = torch.tensor([[0.1, 0.1]], requires_grad=True)
    res0 = _physics_step_kernel(
        u_a=u0, p_pa=p0, rec=torch.tensor([[0.7]]), t_sp=torch.tensor([[294.0]]),
        damper=dm0, reheat=rh0, w_sp=torch.tensor([330.0]), dp_cmd=dp0,
        ta=torch.tensor([[290.0, 290.0]]), ts=torch.tensor([[290.0, 290.0]]), te=torch.tensor([[290.0, 290.0]]),
        t_water=torch.tensor([330.0]), oat_now=torch.tensor([270.0]), comfort_now=torch.tensor([1.0]),
        occ_z=torch.tensor([[1.0, 1.0]]), e_price=torch.tensor([0.18]), e_carb=torch.tensor([0.09]),
        g_price=torch.tensor([0.03]), g_carb=torch.tensor([0.19]), noise_q=torch.zeros(B, N_z),
        M=M, zone_mask=zm, ahu_mask=am,
        ca=torch.full((B, N_z), 5e5), mc=torch.full((B, N_z), 1e4), me=torch.full((B, N_z), 5e3),
        ret_s=torch.full((B, N_z), 0.99), gain_s=torch.full((B, N_z), 0.01),
        g_in=torch.full((B, N_z), 1e3), g_out=torch.full((B, N_z), 1e3),
        cew=torch.full((B, N_z), 1e5), inv_e=torch.full((B, N_z), 1.0 / 102_000.0),
        U_lap=torch.zeros(B, N_z, N_z), flow_max=torch.full((B, N_z), 2.0),
        ahu_max_flow=torch.full((B, N_a), 20.0), area_m2=torch.full((B, N_z), 60.0),
        lo=torch.tensor([294.0]), hi=torch.tensor([297.0]),
        max_elec_w=torch.tensor([80_000.0]), max_gas_w=torch.tensor([205_000.0]),
        int_gain_wm2=torch.tensor([10.0]), standby_frac=torch.tensor([0.2]),
        occ_sensible_w=torch.tensor([70.0]), pump_eff=torch.tensor([0.98]), header_res=torch.tensor([0.0]),
        is_ashp=torch.tensor([0.0]), ashp_cap_w=torch.tensor([180_000.0]),
        q_bias_z=torch.zeros(B, N_z), oa_eff_scale=torch.ones(B, 1), coil_eff_scale=torch.ones(B, 1),
    )
    res0[5].backward()
    for name_t, t_g in (("u_a", u0), ("p_pa", p0), ("dp_cmd", dp0), ("reheat", rh0), ("damper", dm0)):
        assert t_g.grad is not None and torch.isfinite(t_g.grad).all(), f"Non-finite grad for {name_t}: {t_g.grad}"
    print("  [OK] Zero-NaN autograd verified at dp_cmd=0.0, u_a=0.0")

    # 5. Anti-Off-Ratchet: u_a=0 on freezing room must have positive d(ta)/du and negative d(total)/du, and 1x fan grad at u_a=1
    u_off = torch.tensor([[0.0]], requires_grad=True)
    res_off = _physics_step_kernel(
        u_a=u_off, p_pa=torch.tensor([[1500.0]]), rec=torch.tensor([[0.7]]), t_sp=torch.tensor([[310.0]]),
        damper=torch.tensor([[1.0, 1.0]]), reheat=torch.tensor([[1.0, 1.0]]), w_sp=torch.tensor([350.0]), dp_cmd=torch.tensor([20.0]),
        ta=torch.tensor([[288.0, 288.0]]), ts=torch.tensor([[288.0, 288.0]]), te=torch.tensor([[288.0, 288.0]]),
        t_water=torch.tensor([350.0]), oat_now=torch.tensor([255.0]), comfort_now=torch.tensor([1.0]),
        occ_z=torch.tensor([[1.0, 1.0]]), e_price=torch.tensor([0.18]), e_carb=torch.tensor([0.09]),
        g_price=torch.tensor([0.03]), g_carb=torch.tensor([0.19]), noise_q=torch.zeros(B, N_z),
        M=M, zone_mask=zm, ahu_mask=am,
        ca=torch.full((B, N_z), 5e5), mc=torch.full((B, N_z), 1e4), me=torch.full((B, N_z), 5e3),
        ret_s=torch.full((B, N_z), 0.99), gain_s=torch.full((B, N_z), 0.01),
        g_in=torch.full((B, N_z), 1e3), g_out=torch.full((B, N_z), 1e3),
        cew=torch.full((B, N_z), 1e5), inv_e=torch.full((B, N_z), 1.0 / 102_000.0),
        U_lap=torch.zeros(B, N_z, N_z), flow_max=torch.full((B, N_z), 2.0),
        ahu_max_flow=torch.full((B, N_a), 20.0), area_m2=torch.full((B, N_z), 60.0),
        lo=torch.tensor([294.0]), hi=torch.tensor([297.0]),
        max_elec_w=torch.tensor([80_000.0]), max_gas_w=torch.tensor([205_000.0]),
        int_gain_wm2=torch.tensor([10.0]), standby_frac=torch.tensor([0.2]),
        occ_sensible_w=torch.tensor([70.0]), pump_eff=torch.tensor([0.98]), header_res=torch.tensor([0.0]),
        is_ashp=torch.tensor([0.0]), ashp_cap_w=torch.tensor([180_000.0]),
        q_bias_z=torch.zeros(B, N_z), oa_eff_scale=torch.ones(B, 1), coil_eff_scale=torch.ones(B, 1),
    )
    dta_du = float(torch.autograd.grad(res_off[0].mean(), u_off, retain_graph=True)[0].item())
    dcomf_du = float(torch.autograd.grad(res_off[6], u_off)[0].item())
    assert dta_du > 0.03, f"u_a=0 ratchet! d(ta_next)/d(u_a)={dta_du}"
    assert dcomf_du < -0.005, f"u_a=0 ratchet! d(comf_cost)/d(u_a)={dcomf_du}"

    u_on = torch.tensor([[1.0]], requires_grad=True)
    res_on = _physics_step_kernel(
        u_a=u_on, p_pa=torch.tensor([[1500.0]]), rec=torch.tensor([[0.7]]), t_sp=torch.tensor([[310.0]]),
        damper=torch.tensor([[1.0, 1.0]]), reheat=torch.tensor([[1.0, 1.0]]), w_sp=torch.tensor([350.0]), dp_cmd=torch.tensor([20.0]),
        ta=torch.tensor([[288.0, 288.0]]), ts=torch.tensor([[288.0, 288.0]]), te=torch.tensor([[288.0, 288.0]]),
        t_water=torch.tensor([350.0]), oat_now=torch.tensor([255.0]), comfort_now=torch.tensor([1.0]),
        occ_z=torch.tensor([[1.0, 1.0]]), e_price=torch.tensor([0.18]), e_carb=torch.tensor([0.09]),
        g_price=torch.tensor([0.03]), g_carb=torch.tensor([0.19]), noise_q=torch.zeros(B, N_z),
        M=M, zone_mask=zm, ahu_mask=am,
        ca=torch.full((B, N_z), 5e5), mc=torch.full((B, N_z), 1e4), me=torch.full((B, N_z), 5e3),
        ret_s=torch.full((B, N_z), 0.99), gain_s=torch.full((B, N_z), 0.01),
        g_in=torch.full((B, N_z), 1e3), g_out=torch.full((B, N_z), 1e3),
        cew=torch.full((B, N_z), 1e5), inv_e=torch.full((B, N_z), 1.0 / 102_000.0),
        U_lap=torch.zeros(B, N_z, N_z), flow_max=torch.full((B, N_z), 2.0),
        ahu_max_flow=torch.full((B, N_a), 20.0), area_m2=torch.full((B, N_z), 60.0),
        lo=torch.tensor([294.0]), hi=torch.tensor([297.0]),
        max_elec_w=torch.tensor([80_000.0]), max_gas_w=torch.tensor([205_000.0]),
        int_gain_wm2=torch.tensor([10.0]), standby_frac=torch.tensor([0.2]),
        occ_sensible_w=torch.tensor([70.0]), pump_eff=torch.tensor([0.98]), header_res=torch.tensor([0.0]),
        is_ashp=torch.tensor([0.0]), ashp_cap_w=torch.tensor([180_000.0]),
        q_bias_z=torch.zeros(B, N_z), oa_eff_scale=torch.ones(B, 1), coil_eff_scale=torch.ones(B, 1),
    )
    dfan_du = float(torch.autograd.grad(res_on[10], u_on)[0].item())
    fan_val = float(res_on[10].item())
    assert abs(dfan_du - fan_val) < 1e-3, f"Expected 1x linear fan grad ({fan_val}), got {dfan_du}"
    print(f"  [OK] Anti-Off-Ratchet: u_a=0 d(ta)/du={dta_du:+.4f} K, d(comf)/du={dcomf_du:+.4f}; u_a=1 fan_grad/fan={dfan_du/fan_val:.4f}x")

    # 6. Training comfort margin + 2.0x COMF weight + asymmetric thermal inertia DR
    kw_m = dict(
        u_a=torch.tensor([[0.0]]), p_pa=torch.tensor([[200.0]]), rec=torch.tensor([[0.7]]), t_sp=torch.tensor([[294.3]]),
        damper=torch.tensor([[0.1, 0.1]]), reheat=torch.tensor([[0.0, 0.0]]), w_sp=torch.tensor([330.0]), dp_cmd=torch.tensor([0.0]),
        ta=torch.tensor([[294.3, 294.3]]), ts=torch.tensor([[294.3, 294.3]]), te=torch.tensor([[294.3, 294.3]]),
        t_water=torch.tensor([330.0]), oat_now=torch.tensor([294.3]), comfort_now=torch.tensor([1.0]),
        occ_z=torch.tensor([[1.0, 1.0]]), e_price=torch.tensor([0.18]), e_carb=torch.tensor([0.09]),
        g_price=torch.tensor([0.03]), g_carb=torch.tensor([0.19]), noise_q=torch.zeros(B, N_z),
        M=M, zone_mask=zm, ahu_mask=am,
        ca=torch.full((B, N_z), 5e5), mc=torch.zeros(B, N_z), me=torch.zeros(B, N_z),
        ret_s=torch.full((B, N_z), 0.99), gain_s=torch.full((B, N_z), 0.01),
        g_in=torch.zeros(B, N_z), g_out=torch.zeros(B, N_z),
        cew=torch.full((B, N_z), 1e5), inv_e=torch.full((B, N_z), 1.0 / 102_000.0),
        U_lap=torch.zeros(B, N_z, N_z), flow_max=torch.full((B, N_z), 2.0),
        ahu_max_flow=torch.full((B, N_a), 20.0), area_m2=torch.full((B, N_z), 60.0),
        lo=torch.tensor([294.0]), hi=torch.tensor([297.0]),
        max_elec_w=torch.tensor([80_000.0]), max_gas_w=torch.tensor([205_000.0]),
        int_gain_wm2=torch.tensor([0.0]), standby_frac=torch.tensor([0.0]),
        occ_sensible_w=torch.tensor([0.0]), pump_eff=torch.tensor([0.98]), header_res=torch.tensor([0.0]),
        is_ashp=torch.tensor([0.0]), ashp_cap_w=torch.tensor([180_000.0]),
        q_bias_z=torch.zeros(B, N_z), oa_eff_scale=torch.ones(B, 1), coil_eff_scale=torch.ones(B, 1),
    )
    c_val = float(_physics_step_kernel(**kw_m, comf_margin_k=0.0, comf_weight_scale=1.0)[6].item())
    c_trn = float(_physics_step_kernel(**kw_m, comf_margin_k=0.6, comf_weight_scale=2.0)[6].item())
    assert abs(c_val - 0.0) < 1e-6, f"Expected val comf=0.0, got {c_val}"
    assert abs(c_trn - 0.072) < 1e-4, f"Expected train comf=0.072, got {c_trn}"

    lib_1 = torch.load(ROOT / "train_data" / "diff_physics_lib.pt", map_location="cpu", weights_only=False)[:1]
    base_u = float(lib_1[0]["u_ext"][0])
    base_cs = float(lib_1[0]["cs_z"][0])
    base_cew = float(lib_1[0]["c_ew_z"][0])
    dr_env = BatchedDiffBuildingEnv(
        lib_1, batch_size=32, device="cpu", seed=7, balanced_climates=False,
        obs_temp_noise_k=0.0, comf_margin_k=0.6, comf_weight_scale=2.0, asym_dr_lo=0.90, asym_dr_hi=1.25,
    )
    obs_dr = dr_env.reset_batch(ep_len=36)
    expected_x0 = (dr_env.ta[0, 0] - dr_env.lo[0]) / 5.0
    assert abs(float(obs_dr["x_z"][0, 0, 0]) - float(expected_x0)) < 1e-5, "obs x_z[0] shifted by comf_margin!"
    u_ratios = (dr_env.u_ext[:, 0] / base_u).numpy()
    cs_ratios = (dr_env.cs[:, 0] / base_cs).numpy()
    cew_ratios = (dr_env.cew[:, 0] / base_cew).numpy()
    for r_arr in (u_ratios, cs_ratios, cew_ratios):
        assert r_arr.min() >= 0.90 - 1e-5 and r_arr.max() <= 1.25 + 1e-5
        assert 1.03 <= r_arr.mean() <= 1.12, f"Unexpected asym_dr mean: {r_arr.mean()}"
    dr_env.reset_fixed_val(ep_len=36)
    assert abs(float(dr_env.u_ext[0, 0]) / base_u - 1.0) < 1e-5
    print(f"  [OK] Margin/2x/AsymDR: val_comf={c_val:.4f}, train_comf={c_trn:.4f}, u_ext_ratio_mean={u_ratios.mean():.3f}, cs_ratio_mean={cs_ratios.mean():.3f}")

    # 7. Exact 1-step VAV temperature sensor lag (matching simulator_flexible_floor_plan.py:306)
    from tools.diff_building_env import EMA_6H_ALPHA
    lag_env = BatchedDiffBuildingEnv(
        lib_1, batch_size=1, device="cpu", seed=1, balanced_climates=False,
        param_jitter=0.0, bias_k_std=0.0, step_noise_k=0.0, obs_temp_noise_k=0.0,
    )
    obs0 = lag_env.reset_fixed_val(ep_len=10)
    nz1, na1 = lib_1[0]["n_z"], lib_1[0]["n_a"]
    T_0 = lag_env.ta[:, :nz1].clone()
    assert torch.allclose(lag_env.prev_ta[:, :nz1], T_0)
    assert float(obs0["x_z"][0, :nz1, 2].abs().max().item()) < 1e-6
    act_on = {
        "u_a": torch.ones(1, na1), "p_pa": torch.full((1, na1), 1200.0),
        "recirc": torch.full((1, na1), 0.7), "t_sup": torch.full((1, na1), 305.0),
        "damper": torch.ones(1, nz1), "reheat": torch.ones(1, nz1),
        "w_sp": torch.tensor([350.0]), "dp_cmd": torch.tensor([15.0]),
    }
    obs1, _ = lag_env.step(act_on, add_noise=False)
    T_1 = lag_env.ta[:, :nz1].clone()
    assert float((T_1 - T_0).abs().max().item()) > 1e-3, "Expected ta to change after step 1"
    ta_obs1 = obs1["x_z"][0, :nz1, 0] * 5.0 + lag_env.lo[0]
    assert torch.allclose(ta_obs1, T_0[0], atol=1e-4), "Expected obs1 ta_obs == T_0 (1-step lagged!)"
    assert float(obs1["x_z"][0, :nz1, 2].abs().max().item()) < 1e-6, "Expected obs1 dt_obs == 0"
    assert torch.allclose(lag_env.ema_6h[:, :nz1], T_0, atol=1e-4)

    obs2, _ = lag_env.step(act_on, add_noise=False)
    ta_obs2 = obs2["x_z"][0, :nz1, 0] * 5.0 + lag_env.lo[0]
    assert torch.allclose(ta_obs2, T_1[0], atol=1e-4), "Expected obs2 ta_obs == T_1"
    assert torch.allclose(obs2["x_z"][0, :nz1, 2], (T_1[0] - T_0[0]).clamp(-3.0, 3.0), atol=1e-4)
    exp_ema2 = (1.0 - EMA_6H_ALPHA) * T_0 + EMA_6H_ALPHA * T_1
    assert torch.allclose(lag_env.ema_6h[:, :nz1], exp_ema2, atol=1e-4)
    print(f"  [OK] 1-step VAV sensor lag verified: obs1==T_0 (dt=0), obs2==T_1 (dt={float((T_1-T_0).mean()):+.3f}K)")


def _unscale(v: float, lo: float, hi: float) -> float:
    return lo + 0.5 * (v + 1.0) * (hi - lo)


def _make_obs_lagged(
    diff_env: BatchedDiffBuildingEnv,
    pol: SmartMPCPolicy,
    n_z: int,
    n_a: int,
    prev_hws_on: float,
    prev_dp_cmd: float,
    prev_w_sp: float,
    prev_t_sp: np.ndarray,
) -> np.ndarray:
    fs = pol.fs
    m = len(fs.names)
    raw = np.zeros(m, dtype=np.float64)
    t = diff_env.t_step
    oat_v = float(diff_env.oat_traj[0, 288 + t].item())
    # Match simulator_flexible_floor_plan.py:306 1-step VAV sensor lag
    ta = diff_env.prev_ta[0, :n_z].numpy()
    dmp = diff_env.prev_damper[0, :n_z].numpy()
    rh = diff_env.prev_reheat[0, :n_z].numpy()
    fmax = diff_env.flow_max[0, :n_z].numpy()
    lo_v, hi_v = float(diff_env.lo[0].item()), float(diff_env.hi[0].item())
    for i, s in enumerate(fs.zone_slots):
        if s["temp"] >= 0:
            raw[s["temp"]] = ta[i]
        if s["heat"] >= 0:
            raw[s["heat"]] = lo_v
        if s["cool"] >= 0:
            raw[s["cool"]] = hi_v
        if s["damper"] >= 0:
            raw[s["damper"]] = dmp[i]
        if s["reheat"] >= 0:
            raw[s["reheat"]] = rh[i]
        if s["flow_sp"] >= 0:
            raw[s["flow_sp"]] = fmax[i]

    u_a = diff_env.prev_u_a[0, :n_a].numpy()
    p_a = diff_env.prev_p_a[0, :n_a].numpy()
    tsup_a = diff_env.last_tsup_a_actual[0, :n_a].numpy()
    rec_a = diff_env.prev_rec_a[0, :n_a].numpy()
    for i, s in enumerate(fs.ahu_slots):
        if s["run"] >= 0:
            raw[s["run"]] = u_a[i]
        if s["sp"] >= 0:
            raw[s["sp"]] = max(p_a[i], 200.0) * u_a[i]
        if s["sp_sp"] >= 0:
            raw[s["sp_sp"]] = max(p_a[i], 200.0) * u_a[i]
        if s["temp"] >= 0:
            raw[s["temp"]] = tsup_a[i]
        if s["temp_sp"] >= 0:
            raw[s["temp_sp"]] = prev_t_sp[i]
        if s["recirc"] >= 0:
            raw[s["recirc"]] = min(max(rec_a[i], 0.0), 0.7)
        if s["oat"] >= 0:
            raw[s["oat"]] = oat_v

    ps = fs.hws
    tw = float(diff_env.t_water[0].item())
    if ps["water"] >= 0:
        raw[ps["water"]] = tw
    if ps["water_sp"] >= 0:
        raw[ps["water_sp"]] = prev_w_sp
    if ps["dp"] >= 0:
        raw[ps["dp"]] = prev_dp_cmd if prev_hws_on > 0.5 else 0.0
    if ps["dp_sp"] >= 0:
        raw[ps["dp_sp"]] = prev_dp_cmd if prev_hws_on > 0.5 else 0.0
    if ps["run"] >= 0:
        raw[ps["run"]] = prev_hws_on

    ax = fs.aux
    if ax["hod_sin"] >= 0:
        raw[ax["hod_sin"]] = float(diff_env.sin_h_traj[0, t].item())
    if ax["hod_cos"] >= 0:
        raw[ax["hod_cos"]] = float(diff_env.cos_h_traj[0, t].item())
    if ax["dow_sin"] >= 0:
        raw[ax["dow_sin"]] = float(diff_env.sin_d_traj[0, t].item())
    if ax["dow_cos"] >= 0:
        raw[ax["dow_cos"]] = float(diff_env.cos_d_traj[0, t].item())
    if ax["occupants"] >= 0:
        raw[ax["occupants"]] = float(diff_env.occ_traj[0, t, :n_z].sum().item())
    if ax["comfort_now"] >= 0:
        raw[ax["comfort_now"]] = float(diff_env.cnow_traj[0, t].item())
    if ax["comfort_soon"] >= 0:
        raw[ax["comfort_soon"]] = float(diff_env.csoon_traj[0, t].item())

    obs = np.zeros(m, dtype=np.float32)
    for i, p_norm in enumerate(fs._denorm_params):
        if p_norm is not None:
            mu, sd = p_norm
            obs[i] = (raw[i] - mu) / max(sd, 1e-9)
        else:
            obs[i] = raw[i]
    return obs


def _act_to_diff(act: dict, pol: SmartMPCPolicy, n_a: int) -> tuple[dict[str, torch.Tensor], float]:
    cont, disc = act["continuous_action"], act["discrete_action"]
    hws_on = float(disc[n_a] > 0) if len(disc) > n_a else 1.0
    u_a = torch.tensor([[float(disc[i] > 0) for i in range(n_a)]], dtype=torch.float32)
    p_pa = torch.tensor([[_unscale(float(cont[pol.press_idx[i]]), pol.press_lo, pol.press_hi) for i in range(n_a)]], dtype=torch.float32)
    rec = torch.tensor([[0.5 * (float(cont[pol.recirc_idx[i]]) + 1.0) for i in range(n_a)]], dtype=torch.float32)
    t_sup = torch.tensor([[_unscale(float(cont[pol.temp_idx[i]]), pol.supply_lo, pol.supply_hi) for i in range(n_a)]], dtype=torch.float32)
    dmp = torch.tensor([[0.5 * (float(cont[d_i]) + 1.0) if d_i is not None else MIN_DAMPER for d_i, _ in pol.zone_slots_dz]], dtype=torch.float32)
    rh = torch.tensor([[0.5 * (float(cont[r_i]) + 1.0) if r_i is not None else 0.0 for _, r_i in pol.zone_slots_dz]], dtype=torch.float32)
    w_sp = torch.tensor([_unscale(float(cont[pol.water_idx[0]]), pol.water_lo, pol.water_hi) if pol.has_water else 330.0], dtype=torch.float32)
    dp_cmd = torch.tensor([hws_on * _unscale(float(cont[pol.press_idx[n_a]]), pol.dp_lo, pol.dp_hi) if pol.has_pump_press else 10.0], dtype=torch.float32)
    return {"u_a": u_a, "p_pa": p_pa, "recirc": rec, "t_sup": t_sup, "damper": dmp, "reheat": rh, "w_sp": w_sp, "dp_cmd": dp_cmd}, hws_on


def run_part_b_4scen_mpc(steps: int = 1440) -> int:
    print(f"\n=== Part B: 4-Scenario Closed-Loop MPC_v10.1 ({steps} steps = {steps/288:.1f}d) 2D FDM vs diff_building_env ===")
    import gin
    os.chdir(KIT)
    from smart_buildings.evaluate import create_building_meta_data, validate_action
    from smart_buildings.smart_control.environment import hybrid_action_environment
    from smart_buildings.smart_control.simulator import air_source_heat_pump  # noqa: F401

    manifest = json.loads((ROOT / "eval_kaggle_aligned" / "manifest.json").read_text(encoding="utf-8"))
    by_name = {e["scenario"]: e["gin"] for e in manifest["scenarios"]}
    targets = [
        ("bldg_shp_3010/fairbanks_8", False),
        ("bldg_shp_3010/fairbanks_8", True),
        ("bldg_shp_3010/phoenix_6", False),
        ("bldg_shp_3000/denver_5", False),
    ]

    all_ok = True
    print(f"{'Scenario':32s} | {'FDM_Score':>10s} {'Diff_Score':>10s} {'Err%':>7s} | {'FDM_COMF':>9s} {'Diff_COMF':>9s} | {'FDM_EC':>8s} {'Diff_EC':>8s}")
    print("-" * 112)

    for sn, use_ashp in targets:
        gp = Path(by_name[sn])
        label = sn + ("_ASHP" if use_ashp else "")
        item = _extract_one_scenario(str(gp), use_ashp=use_ashp)
        n_z, n_a = item["n_z"], item["n_a"]
        if use_ashp:
            # Multi-AHU plant scaling: 180 kW * n_a (900 kW for 5-AHU fairbanks_8)
            item["ashp_cap_w"] = float(180_000.0 * n_a)
        item["force_native_ashp"] = True

        txt = gp.read_text(encoding="utf-8")
        if use_ashp:
            cap_w = 180_000.0 * n_a
            txt = re.sub(
                r"hvac/Boiler:[\s\S]*?hvac/HotWaterSystem:\s*pump = @hvac/WaterPump\(\)\s*heat_source = @hvac/Boiler\(\)",
                f"hvac/AirSourceHeatPump:\n  supply_water_temperature_setpoint = %supply_water_temperature_setpoint\n  max_heating_capacity_w = {cap_w:.1f}\n  nominal_cop = 3.2\n\nhvac/HotWaterSystem:\n  pump = @hvac/WaterPump()\n  heat_source = @hvac/AirSourceHeatPump()",
                txt,
            )
        gin.clear_config()
        with gin.unlock_config():
            gin.parse_config(txt)
        fdm_env = hybrid_action_environment.HybridActionEnvironment()
        fdm_env.metrics_path = None
        fdm_env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(fdm_env, gp.parent)
        meta["heat_source_type"] = "ASHP" if use_ashp else "BOILER"
        spec = fdm_env.action_spec()

        pol_fdm = SmartMPCPolicy(meta, None)
        pol_cl = SmartMPCPolicy(meta, None)

        diff_env = BatchedDiffBuildingEnv(
            [item], batch_size=1, device="cpu",
            param_jitter=0.0, bias_k_std=0.0, step_noise_k=0.0, obs_temp_noise_k=0.0, balanced_climates=False,
        )
        diff_env.reset_fixed_val(ep_len=steps)

        ts = fdm_env.reset()
        obs_fdm = ts.observation if hasattr(ts, "observation") else ts[0]
        fdm_r = fdm_comf = fdm_ec = 0.0
        diff_r = diff_comf = diff_ec = 0.0
        prev_hws_on, prev_dp_cmd, prev_w_sp = 0.0, 0.0, 340.0
        prev_t_sp = np.full(n_a, 294.0)

        for _ in range(steps):
            act_fdm = validate_action(pol_fdm.get_action(obs_fdm), spec)
            res = fdm_env.step(act_fdm)
            obs_fdm, r = (res.observation, float(res.reward)) if hasattr(res, "observation") else (res[0], float(res[1]))
            fdm_r += abs(r)
            ri = fdm_env.get_reward_info()
            rr = fdm_env.reward_function.compute_reward(ri)
            fdm_comf += abs(0.6 * float(rr.normalized_productivity_regret))
            fdm_ec += abs(0.2 * float(rr.normalized_energy_cost)) + abs(0.2 * float(rr.normalized_carbon_emission))

            obs_cl = _make_obs_lagged(diff_env, pol_cl, n_z, n_a, prev_hws_on, prev_dp_cmd, prev_w_sp, prev_t_sp)
            act_cl = validate_action(pol_cl.get_action(obs_cl), spec)
            d_act, hws_on_cl = _act_to_diff(act_cl, pol_cl, n_a)
            diff_env.step(d_act, add_noise=False)
            prev_hws_on = hws_on_cl
            prev_dp_cmd = float(d_act["dp_cmd"][0].item())
            prev_w_sp = float(d_act["w_sp"][0].item())
            prev_t_sp = d_act["t_sup"][0].numpy()
            diff_r += float(diff_env.last_raw_cost[0].item())
            diff_comf += float(diff_env.last_comf_cost[0].item())
            diff_ec += float(diff_env.last_ec_cost[0].item())

        fs, ds = fdm_r / steps, diff_r / steps
        fc, dc = fdm_comf / steps, diff_comf / steps
        fe, de = fdm_ec / steps, diff_ec / steps
        err_pct = 100.0 * (ds - fs) / max(fs, 1e-9)
        if abs(err_pct) > 15.0:
            all_ok = False
        if label == "bldg_shp_3000/denver_5" and not (0.0017 <= ds <= 0.0024):
            all_ok = False
        print(f"{label:32s} | {fs:10.5f} {ds:10.5f} {err_pct:+6.1f}% | {fc:9.5f} {dc:9.5f} | {fe:8.5f} {de:8.5f}", flush=True)

    print("-" * 112)
    print("  [Note] fairbanks_8_ASHP uses scaled 900 kW (180 kW * 5 AHUs) synchronized cap;")
    print("         kit's unscaled 180 kW billing-only cap scores 0.01036 in 2D FDM (would freeze 5-AHU Arctic building if delivery-capped).")
    print(f"RESULT: {'ALL_WITHIN_15PCT' if all_ok else 'GAP_EXCEEDS_15PCT'}")
    return 0 if all_ok else 2


if __name__ == "__main__":
    run_part_a_unit_checks()
    raise SystemExit(run_part_b_4scen_mpc(1440))
