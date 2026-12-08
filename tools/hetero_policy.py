"""Heterogeneous Graph-Attention Policy, Critic, and Runtime Wrapper.

Architecture:
  Stage 1: Zone -> AHU Masked Cross-Attention (respects bipartite topology M)
  Stage 2: AHU + Plant Global Self-Attention (multi-AHU & plant coordination)
  Stage 3: AHU + Plant -> Zone Broadcast + Physical Projection Action Heads

All node features are dimensionless and permutation-equivariant across arbitrary
building sizes (N_z zones, N_a AHUs).
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tools.smart_mpc import (
        AIR_RHO_CP,
        MAX_DISCHARGE_T,
        MAX_RECIRC,
        MIN_DAMPER,
        MIN_P_PA,
        P_DESIGN,
        TWO_PI,
        VAV_KV,
        WATER_RHO_CP,
        _ELEC_CARBON_KG_MWH,
        _GAS_CARBON_KG_PER_KWH,
        _GAS_USD_PER_KWH,
        _WEEKDAY_ELEC_CENTS,
        FeatureSpec,
        SmartMPCPolicy,
        TwoNodePhysicsModel,
        _extract_zone_area_ext,
    )
except ImportError:
    from smart_mpc import (
        AIR_RHO_CP,
        MAX_DISCHARGE_T,
        MAX_RECIRC,
        MIN_DAMPER,
        MIN_P_PA,
        P_DESIGN,
        TWO_PI,
        VAV_KV,
        WATER_RHO_CP,
        _ELEC_CARBON_KG_MWH,
        _GAS_CARBON_KG_PER_KWH,
        _GAS_USD_PER_KWH,
        _WEEKDAY_ELEC_CENTS,
        FeatureSpec,
        SmartMPCPolicy,
        TwoNodePhysicsModel,
        _extract_zone_area_ext,
    )

ZONE_FEAT_DIM = 11
AHU_FEAT_DIM = 6
GLOBAL_STATIC_DIM = 17
OAT_HIST_LEN = 24
OAT_EMB_DIM = 8
GLOBAL_FEAT_DIM = GLOBAL_STATIC_DIM + OAT_EMB_DIM  # 25
EMA_6H_ALPHA = 1.0 / 72.0
GRU_DIM = 16
GRU_IN_DIM = ZONE_FEAT_DIM + 4  # 15: zone feats + parent AHU prev [u_a, p_norm, tsup_norm, rec_norm]
UA_COIL_NOM = WATER_RHO_CP * VAV_KV * math.sqrt(20.0) / 3600.0  # ~561.6 W/K


def _extract_zone_adjacency(building_meta_data: dict[str, Any], zone_ids: list[str]) -> np.ndarray:
    """Build binary symmetric shared-wall Zone<->Zone adjacency matrix with self-loops [N_z, N_z]."""
    n = max(len(zone_ids), 1)
    adj = np.eye(n, dtype=np.float32)
    if len(zone_ids) <= 1:
        return adj
    zm = building_meta_data.get("zone_map")
    if zm is None:
        zm = building_meta_data.get("floor_plan")
    if zm is None:
        return adj
    zm = np.asarray(zm)
    try:
        from scipy import ndimage as ndi
        labels, n_comp = ndi.label(zm == 0, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    except Exception:
        return adj
    if n_comp <= 0:
        return adj
    cid_to_zi: dict[int, int] = {}
    for zi, zid in enumerate(zone_ids):
        m = re.search(r"(\d+)$", zid)
        if m:
            cid_to_zi[int(m.group(1))] = zi
    for cid, zi in cid_to_zi.items():
        mask = labels == cid
        if not np.any(mask):
            continue
        dil = ndi.binary_dilation(mask, iterations=4)
        for nb in np.unique(labels[dil]):
            nb_i = int(nb)
            if nb_i in cid_to_zi and cid_to_zi[nb_i] != zi:
                zj = cid_to_zi[nb_i]
                adj[zi, zj] = 1.0
                adj[zj, zi] = 1.0
    np.fill_diagonal(adj, 1.0)
    return adj


def _masked_lse_max(vals: torch.Tensor, mask: torch.Tensor, tau: float) -> torch.Tensor:
    """Numerically-safe FP32 smooth max along last dim; returns 0.0 on all-zero mask rows."""
    v = vals.float()
    m = mask.float() > 0.5
    has_any = m.any(dim=-1, keepdim=True)
    v_safe = torch.where(m, v, torch.zeros_like(v))
    v_fill = v.masked_fill(~m, -1e9)
    vmax = torch.where(has_any, v_fill.max(dim=-1, keepdim=True).values, torch.zeros_like(v[..., :1])).detach()
    ex = torch.exp(((v_safe - vmax) / max(float(tau), 1e-4)).clamp(-40.0, 0.0)) * m.float()
    s = ex.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    res = vmax + float(tau) * torch.log(s)
    return torch.where(has_any, res, torch.zeros_like(res)).squeeze(-1)


def _masked_lse_min(vals: torch.Tensor, mask: torch.Tensor, tau: float) -> torch.Tensor:
    """Numerically-safe FP32 smooth min along last dim; returns 0.0 on all-zero mask rows."""
    return -_masked_lse_max(-vals, mask, tau)


class OATHistoryEncoder(nn.Module):
    """1D-CNN encoder turning past-24h normalized OAT into an 8-dim trend vector."""

    def __init__(self, out_dim: int = OAT_EMB_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(8, out_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, oat_hist: torch.Tensor) -> torch.Tensor:
        # oat_hist: [B, 24] or [B, 1, 24] -> [B, out_dim]
        if oat_hist.dim() == 2:
            oat_hist = oat_hist.unsqueeze(1)
        return self.net(oat_hist).squeeze(-1)


class MaskedCrossAttentionBlock(nn.Module):
    """Pre-LN Masked Multi-Head Cross-Attention (Q from AHU, K/V from Zone) + FFN."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(
        self, h_q: torch.Tensor, h_kv: torch.Tensor, adj_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        h_q: [B, N_a, D]
        h_kv: [B, N_z, D]
        adj_mask: [B, N_a, N_z] with 1.0 for valid connections, 0.0 otherwise
        """
        B, N_a, D = h_q.shape
        N_z = h_kv.shape[1]
        q_in = self.ln_q(h_q)
        kv_in = self.ln_kv(h_kv)

        q = self.q_proj(q_in).view(B, N_a, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, N_z, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, N_z, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (torch.matmul(q, k.transpose(-2, -1)) * self.scale).float()  # [B, H, N_a, N_z]
        m = adj_mask.unsqueeze(1)  # [B, 1, N_a, N_z]
        scores = scores.masked_fill(m < 0.5, -1e9)
        attn = (F.softmax(scores, dim=-1) * m.float()).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N_a, D)
        h = h_q + self.out_proj(ctx)
        h = h + self.ffn(self.ln_ffn(h))
        return h


class SelfAttentionBlock(nn.Module):
    """Pre-LN Masked Multi-Head Self-Attention + FFN."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        valid_mask: [B, L] with 1.0 for valid tokens, 0.0 for padding
        """
        B, L, D = x.shape
        x_in = self.ln1(x)
        qkv = self.qkv(x_in).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = (torch.matmul(q, k.transpose(-2, -1)) * self.scale).float()  # [B, H, L, L]
        km = valid_mask.view(B, 1, 1, L)
        scores = scores.masked_fill(km < 0.5, -1e9)
        attn = (F.softmax(scores, dim=-1) * km.float()).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        h = x + self.out_proj(ctx)
        h = h + self.ffn(self.ln2(h))
        return h * valid_mask.unsqueeze(-1)


class ZoneGATBlock(nn.Module):
    """Sparse Zone<->Zone Shared-Wall Graph Attention + FFN."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, h_z: torch.Tensor, A_adj: torch.Tensor, zone_mask: torch.Tensor) -> torch.Tensor:
        B, N_z, D = h_z.shape
        x_in = self.ln1(h_z)
        qkv = self.qkv(x_in).view(B, N_z, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = (torch.matmul(q, k.transpose(-2, -1)) * self.scale).float()
        eye_z = torch.eye(N_z, device=h_z.device, dtype=A_adj.dtype).unsqueeze(0)
        adj = torch.maximum(A_adj, eye_z).unsqueeze(1)  # [B, 1, N_z, N_z]
        scores = scores.masked_fill(adj < 0.5, -1e9)
        attn = (F.softmax(scores, dim=-1) * adj.float()).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N_z, D)
        h = h_z + self.out_proj(ctx)
        h = h + self.ffn(self.ln2(h))
        return h * zone_mask.unsqueeze(-1)


class HeteroGraphEncoder(nn.Module):
    """Shared 2-stage encoder: optional Zone<->Zone GAT -> Stage 1 (Zone->AHU) -> Stage 2 (AHU+Plant)."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_global_layers: int = 2,
        use_gru: bool = False,
        use_zone_gat: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_gru = use_gru
        self.use_zone_gat = use_zone_gat
        self.oat_enc = OATHistoryEncoder(OAT_EMB_DIM)

        z_in_dim = ZONE_FEAT_DIM + (GRU_DIM if use_gru else 0)
        self.zone_embed = nn.Sequential(
            nn.Linear(z_in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ahu_embed = nn.Sequential(
            nn.Linear(AHU_FEAT_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.global_embed = nn.Sequential(
            nn.Linear(GLOBAL_FEAT_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.zone_gat = ZoneGATBlock(d_model, n_heads) if use_zone_gat else None
        self.stage1 = MaskedCrossAttentionBlock(d_model, n_heads)
        self.stage2 = nn.ModuleList(
            [SelfAttentionBlock(d_model, n_heads) for _ in range(n_global_layers)]
        )

    def forward(
        self,
        x_z: torch.Tensor,
        x_a: torch.Tensor,
        x_g_static: torch.Tensor,
        oat_hist: torch.Tensor,
        M: torch.Tensor,
        zone_mask: torch.Tensor | None = None,
        ahu_mask: torch.Tensor | None = None,
        A_adj: torch.Tensor | None = None,
        h_gru: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N_z, _ = x_z.shape
        N_a = x_a.shape[1]
        if zone_mask is None:
            zone_mask = torch.ones(B, N_z, device=x_z.device, dtype=x_z.dtype)
        if ahu_mask is None:
            ahu_mask = torch.ones(B, N_a, device=x_a.device, dtype=x_a.dtype)

        oat_emb = self.oat_enc(oat_hist)
        x_g = torch.cat([x_g_static, oat_emb], dim=-1)

        if self.use_gru:
            if h_gru is None:
                h_gru = torch.zeros(B, N_z, GRU_DIM, device=x_z.device, dtype=x_z.dtype)
            z_in = torch.cat([x_z, h_gru.to(x_z.dtype)], dim=-1)
        else:
            z_in = x_z

        h_z = self.zone_embed(z_in) * zone_mask.unsqueeze(-1)
        if self.zone_gat is not None:
            if A_adj is None:
                A_adj = torch.eye(N_z, device=x_z.device, dtype=x_z.dtype).unsqueeze(0).expand(B, -1, -1)
            h_z = self.zone_gat(h_z, A_adj, zone_mask)

        h_a = self.ahu_embed(x_a) * ahu_mask.unsqueeze(-1)
        h_g = self.global_embed(x_g)  # [B, D]

        # Stage 1: Zone -> AHU Masked Cross-Attention
        m_valid = M * ahu_mask.unsqueeze(-1) * zone_mask.unsqueeze(1)
        h_a = self.stage1(h_a, h_z, m_valid) * ahu_mask.unsqueeze(-1)

        # Stage 2: AHU + Plant Global Self-Attention
        tokens = torch.cat([h_a, h_g.unsqueeze(1)], dim=1)  # [B, N_a + 1, D]
        tok_mask = torch.cat(
            [ahu_mask, torch.ones(B, 1, device=ahu_mask.device, dtype=ahu_mask.dtype)],
            dim=1,
        )
        for blk in self.stage2:
            tokens = blk(tokens, tok_mask)
        h_a = tokens[:, :N_a, :] * ahu_mask.unsqueeze(-1)
        h_g = tokens[:, N_a, :]
        return h_z, h_a, h_g


class PhysicsDecoderHead(nn.Module):
    """5-step strict-FP32 Differentiable Physics Decoder from scale-invariant semantic targets."""

    def forward(
        self,
        delta_t_z: torch.Tensor,
        q_dist_wm2: torch.Tensor,
        u_a: torch.Tensor,
        dt_sup_a: torch.Tensor,
        recirc: torch.Tensor,
        dt_w: torch.Tensor,
        M: torch.Tensor,
        zone_mask: torch.Tensor,
        ahu_mask: torch.Tensor,
        phys_ctx: dict[str, torch.Tensor],
        supply_lo: float = 285.0,
        supply_hi: float = 305.0,
        water_lo: float = 310.0,
        water_hi: float = 350.0,
        dp_lo: float = 0.05,
        dp_hi: float = 20.0,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            zm = zone_mask.float()
            am = ahu_mask.float()
            M_f = M.float()
            m_valid = M_f * am.unsqueeze(-1) * zm.unsqueeze(1)
            m_norm_t = (M_f / M_f.sum(dim=1, keepdim=True).clamp(min=1.0)).transpose(1, 2)
            B, N_a, N_z = M_f.shape

            t_obs = phys_ctx["t_obs"].float()
            t_ema = phys_ctx.get("t_ema", t_obs).float()
            lo_z = phys_ctx["lo_z"].float()
            hi_z = phys_ctx["hi_z"].float()
            oat_a = phys_ctx["oat_a"].float()
            oat_z = phys_ctx["oat_z"].float()
            area_z = phys_ctx["area_z"].float().clamp(15.0, 2000.0)
            ext_perim_z = phys_ctx["ext_perim_z"].float().clamp(min=0.0)
            v_max_z = phys_ctx["flow_max"].float().clamp(min=0.05)
            t_water_obs = phys_ctx["t_water"].float()
            is_ashp = phys_ctx["is_ashp"].float()

            # Step 1: Single-step energy conservation + slow slab coupling -> Q_req_z [W]
            c_dt_z = 12.06 * area_z
            g_m_z = 8.5 * area_z + 9.0 * ext_perim_z
            u_ext_z = 4.5 * ext_perim_z
            t_tgt_z = 0.5 * (lo_z + hi_z) + delta_t_z.float()
            q_req_z = (
                c_dt_z * (t_tgt_z - t_obs)
                + g_m_z * (t_tgt_z - t_ema)
                + u_ext_z * (t_tgt_z - oat_z)
                - area_z * q_dist_wm2.float()
            ) * zm

            # Step 2: AHU supply temperature T_sup_a [K]
            t_sup_need_z = t_obs - F.relu(-q_req_z) / (AIR_RHO_CP * v_max_z + 1e-4)
            t_sup_need_a = _masked_lse_min(t_sup_need_z.unsqueeze(1).expand(-1, N_a, -1), m_valid, tau=0.25)
            sup_lo_eff = max(float(supply_lo), 285.15)
            sup_hi_eff = min(float(supply_hi), 308.15)
            if sup_hi_eff <= sup_lo_eff:
                sup_lo_eff, sup_hi_eff = float(supply_lo), float(supply_hi)
            t_sup_a = (t_sup_need_a + dt_sup_a.float()).clamp(sup_lo_eff, sup_hi_eff) * am + 295.0 * (1.0 - am)

            # Step 3: Zone required airflow V_req_z [m^3/s] & reheat load Q_rh_z [W]
            rec_a = recirc.float().clamp(0.0, MAX_RECIRC) * am
            nz_a = m_valid.sum(dim=2).clamp(min=1.0)
            t_ret_a = torch.bmm(m_valid, t_obs.unsqueeze(-1)).squeeze(-1) / nz_a
            t_mix_a = rec_a * t_ret_a + (1.0 - rec_a) * oat_a
            t_sup_act_a = torch.minimum(t_sup_a, t_mix_a)
            t_sup_z = torch.bmm(m_norm_t, t_sup_act_a.unsqueeze(-1)).squeeze(-1)

            v_min_z = MIN_DAMPER * v_max_z * math.sqrt(MIN_P_PA / P_DESIGN)
            v_req_z = (
                F.relu(-q_req_z) / (AIR_RHO_CP * (t_obs - t_sup_z).clamp(min=1.0))
                + F.relu(q_req_z) / (AIR_RHO_CP * (MAX_DISCHARGE_T - t_obs).clamp(min=1.0))
            ).clamp(min=v_min_z, max=v_max_z) * zm
            t_dis_req_z = torch.maximum(t_obs + q_req_z / (AIR_RHO_CP * v_req_z + 1e-4), t_sup_z).clamp(max=MAX_DISCHARGE_T)
            q_rh_z = (AIR_RHO_CP * v_req_z * F.relu(t_dis_req_z - t_sup_z)) * zm

            # Step 4: Closed-form min-fan static pressure P_a [Pa] & damper d_z
            r_z = P_DESIGN / (v_max_z ** 2)
            p_req_z = r_z * (v_req_z ** 2)
            p_pa = _masked_lse_max(p_req_z.unsqueeze(1).expand(-1, N_a, -1), m_valid, tau=25.0).clamp(MIN_P_PA, P_DESIGN) * am
            p_z = torch.bmm(m_norm_t, p_pa.clamp(min=MIN_P_PA).unsqueeze(-1)).squeeze(-1).clamp(min=MIN_P_PA)
            damper = (v_req_z / torch.sqrt((p_z / r_z).clamp(min=1e-6))).clamp(MIN_DAMPER, 1.0) * zm

            # Step 5: Coil water supply T_w [K], header dp_cmd, & reheat valve
            u_a_f = u_a.float() * am
            u_z = torch.bmm(m_norm_t, u_a_f.unsqueeze(-1)).squeeze(-1) * zm
            q_rh_eff_z = q_rh_z * u_z
            t_w_need_z = t_dis_req_z + q_rh_eff_z / (UA_COIL_NOM + 1e-4)
            t_w_base = _masked_lse_max(t_w_need_z, zm, tau=0.5)
            w_sp = (t_w_base + dt_w.float()).clamp(float(water_lo), float(water_hi))

            tw_avail = torch.where(is_ashp > 0.5, w_sp, t_water_obs.clamp(min=298.0)).unsqueeze(1)
            gap_w = (tw_avail - t_sup_z).clamp(min=1.0)
            w_flow_req = (q_rh_eff_z / gap_w) / WATER_RHO_CP
            dp_req_z = (w_flow_req * 3600.0 / (0.97 * VAV_KV)) ** 2
            dp_max = _masked_lse_max(dp_req_z, zm, tau=0.25)
            any_rh_gate = torch.sigmoid((q_rh_eff_z.max(dim=1).values - 50.0) * 0.01)
            dp_cmd = (any_rh_gate * dp_max.clamp(float(dp_lo), float(dp_hi))).clamp(0.0, float(dp_hi))
            reheat = (w_flow_req * 3600.0 / (VAV_KV * torch.sqrt(dp_cmd.clamp(min=0.05)).unsqueeze(1))).clamp(0.0, 1.0) * zm

            return {
                "p_pa": p_pa,
                "recirc": rec_a,
                "t_sup": t_sup_a,
                "damper": damper,
                "reheat": reheat,
                "w_sp": w_sp,
                "dp_cmd": dp_cmd,
            }


class HeteroBuildingPolicy(nn.Module):
    """Zone-GRU + Zone<->Zone GAT + Hetero-Attention + 5-Step Differentiable Physics Decoder."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.zone_gru = nn.GRUCell(GRU_IN_DIM, GRU_DIM)
        self.encoder = HeteroGraphEncoder(
            d_model=d_model, n_heads=n_heads, n_global_layers=2, use_gru=True, use_zone_gat=True
        )

        # Stage 3: AHU + Plant -> Zone broadcast MLP
        self.zone_out_mlp = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )

        # Scale-invariant semantic heads (neutral physics-tracking initialization)
        self.zone_delta_t_head = nn.Linear(d_model, 1)
        self.zone_dist_head = nn.Linear(d_model + GRU_DIM, 1)
        self.ahu_u_head = nn.Linear(d_model, 1)
        self.ahu_phys_head = nn.Linear(d_model, 2)   # [raw_dt_sup, raw_recirc]
        self.plant_tw_head = nn.Linear(d_model, 1)   # [raw_dt_w]

        nn.init.zeros_(self.zone_delta_t_head.weight)
        nn.init.zeros_(self.zone_delta_t_head.bias)
        nn.init.zeros_(self.zone_dist_head.weight)
        nn.init.zeros_(self.zone_dist_head.bias)
        nn.init.constant_(self.ahu_u_head.bias, 0.5)
        nn.init.zeros_(self.ahu_phys_head.weight)
        with torch.no_grad():
            self.ahu_phys_head.bias.copy_(torch.tensor([0.0, 1.0]))
        nn.init.zeros_(self.plant_tw_head.weight)
        nn.init.constant_(self.plant_tw_head.bias, -2.0)

        self.phys_decoder = PhysicsDecoderHead()

    def _fallback_phys_ctx(
        self,
        x_z: torch.Tensor,
        x_g_static: torch.Tensor,
        M: torch.Tensor,
        zone_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, N_z, _ = x_z.shape
        N_a = M.shape[1]
        lo = torch.full((B, N_z), 294.0, device=x_z.device, dtype=torch.float32)
        hi = torch.full((B, N_z), 297.0, device=x_z.device, dtype=torch.float32)
        t_obs = lo + x_z[..., 0].float() * 5.0
        t_ema = t_obs + x_z[..., 4].float() * 5.0
        oat_z = t_obs - x_z[..., 3].float() * 30.0
        oat_a = (294.0 + x_g_static[:, 8].float() * 30.0).unsqueeze(1).expand(B, N_a)
        area_z = torch.full((B, N_z), 60.0, device=x_z.device, dtype=torch.float32) * zone_mask.float()
        ext_perim_z = torch.full((B, N_z), 8.0, device=x_z.device, dtype=torch.float32) * zone_mask.float()
        flow_max = torch.full((B, N_z), 1.0, device=x_z.device, dtype=torch.float32)
        t_water = 330.0 + x_g_static[:, 13].float() * 20.0
        is_ashp = (x_g_static[:, 14].float() > 0.5).float()
        return {
            "t_obs": t_obs, "t_ema": t_ema, "lo_z": lo, "hi_z": hi, "oat_a": oat_a, "oat_z": oat_z,
            "area_z": area_z, "ext_perim_z": ext_perim_z, "flow_max": flow_max,
            "t_water": t_water, "is_ashp": is_ashp,
        }

    def forward(
        self,
        x_z: torch.Tensor,
        x_a: torch.Tensor,
        x_g_static: torch.Tensor,
        oat_hist: torch.Tensor,
        M: torch.Tensor,
        zone_mask: torch.Tensor | None = None,
        ahu_mask: torch.Tensor | None = None,
        A_adj: torch.Tensor | None = None,
        h_gru: torch.Tensor | None = None,
        phys_ctx: dict[str, torch.Tensor] | None = None,
        sample_discrete: bool = False,
        tau: float = 1.0,
        gumbel_u: torch.Tensor | None = None,
        supply_lo: float = 285.0,
        supply_hi: float = 305.0,
        water_lo: float = 310.0,
        water_hi: float = 350.0,
        dp_lo: float = 0.05,
        dp_hi: float = 20.0,
    ) -> dict[str, torch.Tensor]:
        B, N_z, _ = x_z.shape
        N_a = x_a.shape[1]
        if zone_mask is None:
            zone_mask = torch.ones(B, N_z, device=x_z.device, dtype=x_z.dtype)
        if ahu_mask is None:
            ahu_mask = torch.ones(B, N_a, device=x_a.device, dtype=x_a.dtype)
        if h_gru is None:
            h_gru = torch.zeros(B, N_z, GRU_DIM, device=x_z.device, dtype=torch.float32)

        # Per-zone 16-dim GRU update in FP32
        m_norm_t = (M.float() / M.float().sum(dim=1, keepdim=True).clamp(min=1.0)).transpose(1, 2)
        xa_parent = torch.bmm(m_norm_t, x_a[..., :4].float())
        gru_in = torch.cat([x_z.float(), xa_parent], dim=-1)  # [B, N_z, 15]
        with torch.amp.autocast("cuda", enabled=False):
            h_gru_next = self.zone_gru(
                gru_in.reshape(B * N_z, GRU_IN_DIM),
                h_gru.float().reshape(B * N_z, GRU_DIM),
            ).view(B, N_z, GRU_DIM) * zone_mask.float().unsqueeze(-1)

        h_z, h_a, h_g = self.encoder(
            x_z, x_a, x_g_static, oat_hist, M,
            zone_mask=zone_mask, ahu_mask=ahu_mask, A_adj=A_adj, h_gru=h_gru_next.to(x_z.dtype),
        )

        # Stage 3: gather parent AHU + broadcast Plant -> Zone
        h_a_parent = torch.bmm(m_norm_t.to(h_a.dtype), h_a)  # [B, N_z, D]
        h_g_bcast = h_g.unsqueeze(1).expand(-1, N_z, -1)
        h_z_cat = torch.cat([h_z, h_a_parent, h_g_bcast], dim=-1)
        h_z_out = (h_z + self.zone_out_mlp(h_z_cat)) * zone_mask.unsqueeze(-1)

        # AHU discrete head: Straight-Through Gumbel-Sigmoid during training
        logit_u = self.ahu_u_head(h_a).squeeze(-1)  # [B, N_a]
        if sample_discrete:
            if gumbel_u is None:
                u_rand = torch.rand(logit_u.shape, device=logit_u.device, dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5)
            else:
                u_rand = gumbel_u.float().clamp(1e-5, 1.0 - 1e-5)
            gumbel = torch.log(u_rand) - torch.log1p(-u_rand)
            y_soft = torch.sigmoid((logit_u.float() + gumbel) / max(tau, 0.05)).to(logit_u.dtype)
            y_hard = (y_soft > 0.5).to(y_soft.dtype)
            u_a = (y_hard - y_soft.detach() + y_soft) * ahu_mask
        else:
            u_a = (logit_u > 0.0).to(logit_u.dtype) * ahu_mask

        # Scale-invariant semantic outputs
        delta_t_z = 3.0 * torch.tanh(self.zone_delta_t_head(h_z_out).squeeze(-1).float()) * zone_mask.float()
        q_dist_wm2 = 40.0 * torch.tanh(
            self.zone_dist_head(torch.cat([h_z_out.float(), h_gru_next], dim=-1)).squeeze(-1)
        ) * zone_mask.float()
        ahu_p_raw = self.ahu_phys_head(h_a).float()
        dt_sup_a = 8.0 * torch.tanh(ahu_p_raw[..., 0]) * ahu_mask.float()
        recirc = MAX_RECIRC * torch.sigmoid(ahu_p_raw[..., 1]) * ahu_mask.float()
        dt_w = 25.0 * torch.sigmoid(self.plant_tw_head(h_g).squeeze(-1).float())

        if phys_ctx is None:
            phys_ctx = self._fallback_phys_ctx(x_z, x_g_static, M, zone_mask)

        dec = self.phys_decoder(
            delta_t_z=delta_t_z,
            q_dist_wm2=q_dist_wm2,
            u_a=u_a,
            dt_sup_a=dt_sup_a,
            recirc=recirc,
            dt_w=dt_w,
            M=M,
            zone_mask=zone_mask,
            ahu_mask=ahu_mask,
            phys_ctx=phys_ctx,
            supply_lo=supply_lo,
            supply_hi=supply_hi,
            water_lo=water_lo,
            water_hi=water_hi,
            dp_lo=dp_lo,
            dp_hi=dp_hi,
        )

        return {
            "logit_u": logit_u,
            "u_a": u_a,
            "p_pa": dec["p_pa"],
            "recirc": dec["recirc"],
            "t_sup": dec["t_sup"],
            "damper": dec["damper"],
            "reheat": dec["reheat"],
            "w_sp": dec["w_sp"],
            "dp_cmd": dec["dp_cmd"],
            "h_gru": h_gru_next,
            "delta_t_z": delta_t_z,
            "q_dist_wm2": q_dist_wm2,
            "dt_sup_a": dt_sup_a,
            "dt_w": dt_w,
        }


class HeteroBuildingCritic(nn.Module):
    """Value network V_phi(s) sharing the Zone-GRU + Zone-GAT + Hetero encoder structure."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.encoder = HeteroGraphEncoder(
            d_model=d_model, n_heads=n_heads, n_global_layers=2, use_gru=True, use_zone_gat=True
        )
        self.v_head = nn.Sequential(
            nn.Linear(5 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        x_z: torch.Tensor,
        x_a: torch.Tensor,
        x_g_static: torch.Tensor,
        oat_hist: torch.Tensor,
        M: torch.Tensor,
        zone_mask: torch.Tensor | None = None,
        ahu_mask: torch.Tensor | None = None,
        A_adj: torch.Tensor | None = None,
        h_gru: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N_z, _ = x_z.shape
        N_a = x_a.shape[1]
        if zone_mask is None:
            zone_mask = torch.ones(B, N_z, device=x_z.device, dtype=x_z.dtype)
        if ahu_mask is None:
            ahu_mask = torch.ones(B, N_a, device=x_a.device, dtype=x_a.dtype)

        h_z, h_a, h_g = self.encoder(
            x_z, x_a, x_g_static, oat_hist, M,
            zone_mask=zone_mask, ahu_mask=ahu_mask, A_adj=A_adj, h_gru=h_gru,
        )

        zm = zone_mask.unsqueeze(-1)
        am = ahu_mask.unsqueeze(-1)
        z_mean = (h_z * zm).sum(dim=1) / zm.sum(dim=1).clamp(min=1.0)
        z_max = h_z.masked_fill(zm < 0.5, torch.finfo(h_z.dtype).min).max(dim=1).values
        a_mean = (h_a * am).sum(dim=1) / am.sum(dim=1).clamp(min=1.0)
        a_max = h_a.masked_fill(am < 0.5, torch.finfo(h_a.dtype).min).max(dim=1).values

        feat = torch.cat([z_mean, z_max, a_mean, a_max, h_g], dim=-1)
        return self.v_head(feat).squeeze(-1)


class HeteroHLResidualPolicy(nn.Module):
    """Zero-initialized Heterogeneous Graph-Attention High-Level Residual Policy for SmartMPCPolicy."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.encoder = HeteroGraphEncoder(d_model=d_model, n_heads=n_heads, n_global_layers=2)
        self.ahu_hl_head = nn.Linear(d_model, 4)    # [raw_dt, raw_pre, raw_econ, raw_comf]
        self.plant_hl_head = nn.Linear(d_model, 1)  # [raw_water]
        nn.init.zeros_(self.ahu_hl_head.weight)
        nn.init.zeros_(self.ahu_hl_head.bias)
        nn.init.zeros_(self.plant_hl_head.weight)
        nn.init.zeros_(self.plant_hl_head.bias)

    def forward(
        self,
        x_z: torch.Tensor,
        x_a: torch.Tensor,
        x_g_static: torch.Tensor,
        oat_hist: torch.Tensor,
        M: torch.Tensor,
        zone_mask: torch.Tensor | None = None,
        ahu_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, N_z, _ = x_z.shape
        N_a = x_a.shape[1]
        if zone_mask is None:
            zone_mask = torch.ones(B, N_z, device=x_z.device, dtype=x_z.dtype)
        if ahu_mask is None:
            ahu_mask = torch.ones(B, N_a, device=x_a.device, dtype=x_a.dtype)

        _, h_a, h_g = self.encoder(
            x_z, x_a, x_g_static, oat_hist, M, zone_mask=zone_mask, ahu_mask=ahu_mask
        )

        raw_ahu = self.ahu_hl_head(h_a) * ahu_mask.unsqueeze(-1)
        raw_plant = self.plant_hl_head(h_g).squeeze(-1)

        u_dt = torch.tanh(raw_ahu[..., 0])
        u_pre = torch.tanh(raw_ahu[..., 1])
        u_econ = torch.tanh(raw_ahu[..., 2])
        u_cw = torch.tanh(raw_ahu[..., 3])

        ahu_dt_shift = 1.5 * u_dt * ahu_mask
        ahu_pre_bias = torch.where(u_pre < 0.0, 4.5 * u_pre, 1.5 * u_pre) * ahu_mask
        ahu_econ_bias = 1.0 * u_econ * ahu_mask
        ahu_comf_mult = torch.where(ahu_mask > 0.5, torch.exp(1.2 * u_cw), torch.ones_like(u_cw))
        plant_water_bias = torch.tanh(raw_plant)

        return {
            "ahu_dt_shift": ahu_dt_shift,
            "ahu_pre_bias": ahu_pre_bias,
            "ahu_econ_bias": ahu_econ_bias,
            "ahu_comf_mult": ahu_comf_mult,
            "plant_water_bias": plant_water_bias,
            "raw_ahu": raw_ahu,
            "raw_plant": raw_plant,
        }


class HeteroAttentionPolicyWrapper:
    """Online runtime Policy(building_meta_data, action_spec) wrapping HeteroBuildingPolicy.

    Maintains online thermal physics state (T_m, log C_i, log U_i, ASHP detection,
    24h rolling OAT history) identically to SmartMPCPolicy, runs < 2 ms/step on CPU,
    and enforces a lightweight physical safety guardrail near the 5 K cliff.
    """

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec=None,
        ckpt_path: str | None = None,
        policy_net: HeteroBuildingPolicy | None = None,
        device: str = "cpu",
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec
        self.device = torch.device(device)
        self.fs = FeatureSpec(building_meta_data)
        m = building_meta_data

        _hs = m.get("heat_source_type")
        self._ashp_hint: bool | None = None
        if _hs is not None:
            self._ashp_hint = str(_hs).strip().upper().startswith(("ASHP", "HEAT_PUMP", "HEATPUMP"))

        self.n_cont = int(m["n_continuous_action"])
        self.n_dis = int(m["n_discrete_action"])
        self.temp_idx = list(m.get("temp_indices", []))
        self.press_idx = list(m.get("pressure_indices", []))
        self.recirc_idx = list(m.get("recirculation_indices", []))
        self.water_idx = list(m.get("water_indices", []))
        self.zone_idx = dict(m.get("zone_action_indices", {}))

        self.morning = float(m.get("morning_start_hour", 6))
        self.evening = float(m.get("evening_start_hour", 19))
        lo_c, hi_c = m.get("comfort_temp_window", (294.0, 297.0))
        self.comfort_lo, self.comfort_hi = float(lo_c), float(hi_c)

        self.supply_lo, self.supply_hi = self._bounds("supply_air_temperature_setpoint", (285.0, 305.0))
        self.press_lo, self.press_hi = self._bounds("static_pressure_setpoint", (0.0, 2000.0))
        self.water_lo, self.water_hi = self._bounds("supply_water_temperature_setpoint", (310.0, 350.0))
        self.dp_lo, self.dp_hi = self._bounds("differential_pressure_setpoint", (0.0, 20.0))

        self.k = max(self.fs.n_ahus, 1)
        self.n_z = max(self.fs.n_zones, 1)
        self.zone_slots_dz = [
            (
                self.zone_idx.get(v, {}).get("supply_air_damper_percentage_command"),
                self.zone_idx.get(v, {}).get("reheat_valve_percentage_command"),
            )
            for v in self.fs.zone_ids
        ]
        self.ahu_zones = [np.flatnonzero(self.fs.zone_ahu == i) for i in range(self.k)]
        self.area_m2, self.ext_perim_m = _extract_zone_area_ext(m, self.fs.zone_ids)
        self.has_pump_press = len(self.press_idx) > self.fs.n_ahus
        self.has_water = len(self.water_idx) > 0
        self.has_pump_discrete = self.n_dis > self.fs.n_ahus

        M_np = np.zeros((self.k, self.n_z), dtype=np.float32)
        for zi, ai in enumerate(self.fs.zone_ahu):
            if 0 <= ai < self.k:
                M_np[ai, zi] = 1.0
        self.M_np = M_np
        self.M_t = torch.from_numpy(M_np).unsqueeze(0).to(self.device)
        self.A_adj_np = _extract_zone_adjacency(m, self.fs.zone_ids)
        self.A_adj_t = torch.from_numpy(self.A_adj_np).unsqueeze(0).to(self.device)

        if policy_net is not None:
            self.net = policy_net.to(self.device)
        else:
            self.net = HeteroBuildingPolicy().to(self.device)
            if ckpt_path is not None:
                ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                sd = ck["policy"] if isinstance(ck, dict) and "policy" in ck else ck
                sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
                self.net.load_state_dict(sd)
        self.net.eval()

        self.guardrail_triggers = 0
        self.reset()

    @property
    def name(self) -> str:
        return "hetero_attention"

    def _bounds(self, key: str, default: tuple[float, float]) -> tuple[float, float]:
        norm = self.meta.get("action_normalization_metadata", {}) or {}
        for k, v in norm.items():
            if key in str(k):
                try:
                    return float(v["min_native_value"]), float(v["max_native_value"])
                except (KeyError, TypeError, ValueError):
                    break
        return default

    @staticmethod
    def _scale(value: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        return float(np.clip(2.0 * (value - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    def _clock(self, obs: np.ndarray) -> tuple[float, int]:
        a = self.fs.aux
        if min(a["hod_sin"], a["hod_cos"], a["dow_sin"], a["dow_cos"]) < 0:
            return 12.0, 0
        ang_h = math.atan2(obs[a["hod_sin"]], obs[a["hod_cos"]]) % TWO_PI
        ang_d = math.atan2(obs[a["dow_sin"]], obs[a["dow_cos"]]) % TWO_PI
        return 24.0 * ang_h / TWO_PI, int(math.floor(7.0 * ang_d / TWO_PI + 1e-6)) % 7

    def _outside_air(self, obs: np.ndarray, ahu_i: int = 0, fallback: float = 290.0) -> float:
        if 0 <= ahu_i < self.fs.n_ahus and self.fs.ahu_slots[ahu_i]["oat"] >= 0:
            return self.fs._v(obs, self.fs.ahu_slots[ahu_i]["oat"])
        for s in self.fs.ahu_slots:
            if s["oat"] >= 0:
                return self.fs._v(obs, s["oat"])
        return fallback

    def reset(self) -> None:
        self.fs.reset()
        c_static = 12.06 * np.clip(self.area_m2, 15.0, 2000.0)
        u_static = 4.5 * np.maximum(self.ext_perim_m, 0.0)
        self._log_c_norm = ((np.log(np.maximum(c_static, 1.0)) - 9.0) / 2.0).astype(np.float64)
        self._log_u_norm = ((np.log(u_static + 1.0) - 4.0) / 2.0).astype(np.float64)
        self._ema_6h: np.ndarray | None = None
        self._step_count = 0
        self._is_ashp: bool = bool(self._ashp_hint) if self._ashp_hint is not None else False
        self._prev_t_obs: np.ndarray | None = None
        self._prev_step_hvac: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._prev_oat: float = 290.0
        self._prev_comfort: bool = False
        self._prev_oat_km2: float = 290.0
        self._prev_comfort_km2: bool = False
        self._prev_water: float = 340.0
        self._prev_occ_w: float = 0.0
        self._prev_occ_w_km2: float = 0.0
        self._prev_hws_on: bool = False
        self._last_water_cmd: float | None = None

        self._prev_u_a = np.zeros(self.k, dtype=np.float32)
        self._prev_p_a = np.zeros(self.k, dtype=np.float32)
        self._prev_tsup_a = np.full(self.k, self.comfort_lo, dtype=np.float32)
        self._prev_rec_a = np.full(self.k, MAX_RECIRC, dtype=np.float32)
        self._prev_damper = np.full(self.n_z, MIN_DAMPER, dtype=np.float32)
        self._prev_reheat = np.zeros(self.n_z, dtype=np.float32)
        self._oat_ring = np.zeros(288, dtype=np.float32)
        self._oat_ring_filled = False
        self._h_gru = torch.zeros(1, self.n_z, GRU_DIM, device=self.device, dtype=torch.float32)
        self.guardrail_triggers = 0

    def _extract_step_hvac(
        self,
        obs: np.ndarray,
        ch: dict[str, Any],
        t_start: np.ndarray,
        t_water_in: float,
        oat_bldg: float,
        flow_max: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z, a, p = ch["zone"], ch["ahu"], ch["plant"]
        n = self.fs.n_zones
        c_air_all = np.zeros(n, dtype=np.float64)
        t_sup_all = t_start.copy()
        q_rh_all = np.zeros(n, dtype=np.float64)

        dp_bar = max(float(p["dp"]), 0.0)
        hws_on = p["run"] > 0.5 and dp_bar > 0.01
        damper = np.clip(z["damper"], 0.0, 1.0)
        reheat = np.clip(z["reheat"], 0.0, 1.0)

        for ai in range(self.fs.n_ahus):
            sel = self.ahu_zones[ai]
            if sel.size == 0 or a["run"][ai] < 0.5:
                continue
            p_pa = max(float(a["sp"][ai]), MIN_P_PA)
            d_eff = np.maximum(damper[sel], MIN_DAMPER)
            raw_flow = d_eff * flow_max[sel] * math.sqrt(p_pa / P_DESIGN)
            tot_raw = float(np.sum(raw_flow))
            ret_t = float(np.sum(raw_flow * t_start[sel]) / max(tot_raw, 1e-9)) if tot_raw > 0 else float(t_start[sel].mean())
            rec = float(np.clip(a["recirc"][ai], 0.0, MAX_RECIRC))
            oat_i = self._outside_air(obs, ai, fallback=oat_bldg)
            t_mix = rec * ret_t + (1.0 - rec) * oat_i
            t_sp = float(a["temp_sp"][ai]) if a["temp_sp"][ai] > 250.0 else float(a["temp"][ai])
            t_sup_true = min(t_sp, t_mix)

            flow_ratio = min(1.0, 20.0 / tot_raw) if tot_raw > 0.0 else 1.0
            c_air = AIR_RHO_CP * raw_flow * flow_ratio
            c_air_all[sel] = c_air
            t_sup_all[sel] = t_sup_true

            if hws_on and t_water_in > t_sup_true:
                w_flow = reheat[sel] * VAV_KV * math.sqrt(dp_bar) / 3600.0
                c_water = WATER_RHO_CP * w_flow
                eff = np.minimum(1.0, c_water / np.maximum(c_air, 1e-6))
                eff_cap = np.maximum(0.0, (MAX_DISCHARGE_T - t_sup_true) / max(t_water_in - t_sup_true, 1e-6))
                eff = np.minimum(eff, eff_cap)
                q_rh_all[sel] = eff * c_air * (t_water_in - t_sup_true)
        return c_air_all, t_sup_all, q_rh_all

    def extract_obs_nodes(
        self, obs: np.ndarray, ch: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Update online physics state & return dimensionless node tensors for Policy/BC."""
        obs = np.asarray(obs, dtype=np.float64).ravel()
        if ch is None:
            ch = self.fs.sample(obs)
        z_ch, p_ch = ch["zone"], ch["plant"]
        t_obs = z_ch["temp"]
        flow_max = np.where(z_ch["flow"] > 0.05, z_ch["flow"], 2.0)
        oat_bldg = self._outside_air(obs)
        t_water_now = float(p_ch["water"]) if p_ch["water"] > 250.0 else self._prev_water

        if (
            self._ashp_hint is None
            and (not self._is_ashp)
            and self._step_count >= 1
            and self._last_water_cmd is not None
            and abs(t_water_now - self._last_water_cmd) < 0.5
            and (
                ((not self._prev_hws_on) and (self._prev_water - self._last_water_cmd) > 5.0)
                or ((self._last_water_cmd - self._prev_water) > 15.0)
            )
        ):
            self._is_ashp = True

        a = self.fs.aux
        comfort_now = (fs_v := self.fs._v)(obs, a["comfort_now"]) > 0.5 if a["comfort_now"] >= 0 else True
        comfort_soon = fs_v(obs, a["comfort_soon"]) > 0.5 if a.get("comfort_soon", -1) >= 0 else True
        occ_cnt = float(fs_v(obs, a["occupants"])) if a["occupants"] >= 0 else 0.0
        q_occ_now = 70.0 * max(occ_cnt, 0.0) / max(self.fs.n_zones, 1)

        if self._ema_6h is None:
            self._ema_6h = t_obs.copy()
        else:
            self._ema_6h = (1.0 - EMA_6H_ALPHA) * self._ema_6h + EMA_6H_ALPHA * t_obs

        if self._step_count == 0:
            dt_obs = np.zeros_like(t_obs)
        else:
            dt_obs = np.clip(t_obs - self._prev_t_obs, -3.0, 3.0) if self._prev_t_obs is not None else np.zeros_like(t_obs)

        if not self._oat_ring_filled:
            self._oat_ring[:] = float(oat_bldg)
            self._oat_ring_filled = True
        else:
            self._oat_ring[:-1] = self._oat_ring[1:]
            self._oat_ring[-1] = float(oat_bldg)

        self._prev_t_obs = t_obs.copy()
        self._prev_oat = oat_bldg
        self._prev_comfort = comfort_now
        self._prev_water = t_water_now
        self._step_count += 1

        hour, day = self._clock(obs)
        is_weekend = day >= 5
        lo, hi = self.comfort_lo, self.comfort_hi
        if comfort_now and hour > self.morning + 0.15:
            zh, zc = z_ch["heat"], z_ch["cool"]
            ok = np.isfinite(zh) & np.isfinite(zc) & (zh >= lo - 0.5) & (zc <= hi + 0.5) & (zc - zh > 0.5)
            lo_z = np.where(ok, zh, lo)
            hi_z = np.where(ok, zc, hi)
        else:
            lo_z = np.full(self.fs.n_zones, lo, dtype=np.float64)
            hi_z = np.full(self.fs.n_zones, hi, dtype=np.float64)

        # Build Zone node features [N_z, 11]
        area_norm = np.clip(self.area_m2 / max(float(self.area_m2.mean()), 1.0), 0.0, 5.0)
        perim_norm = np.clip(self.ext_perim_m / max(float(self.ext_perim_m.mean()), 1.0), 0.0, 5.0)
        x_z = np.stack(
            [
                (t_obs - lo_z) / 5.0,
                (hi_z - t_obs) / 5.0,
                dt_obs,
                (t_obs - oat_bldg) / 30.0,
                (self._ema_6h - t_obs) / 5.0,
                self._log_c_norm,
                self._log_u_norm,
                self._prev_damper[: self.fs.n_zones],
                self._prev_reheat[: self.fs.n_zones],
                area_norm,
                perim_norm,
            ],
            axis=-1,
        ).astype(np.float32)

        # Build AHU node features [N_a, 6]
        x_a = np.zeros((self.k, AHU_FEAT_DIM), dtype=np.float32)
        for ai in range(self.k):
            oat_i = self._outside_air(obs, ai, fallback=oat_bldg)
            nz_a = float(self.ahu_zones[ai].size) if ai < len(self.ahu_zones) else 0.0
            x_a[ai, 0] = self._prev_u_a[ai]
            x_a[ai, 1] = ((self._prev_p_a[ai] - 200.0) / 800.0) * self._prev_u_a[ai]
            x_a[ai, 2] = (self._prev_tsup_a[ai] - lo) / 20.0
            x_a[ai, 3] = self._prev_rec_a[ai] / 0.7
            x_a[ai, 4] = nz_a / max(float(self.fs.n_zones), 1.0)
            x_a[ai, 5] = (oat_i - lo) / 30.0

        # Build Global / Plant static features [17] + 24h OAT history [24]
        h_int = int(hour) % 24
        e_price = (16.0 if is_weekend else float(_WEEKDAY_ELEC_CENTS[h_int])) * 0.01
        e_carb = float(_ELEC_CARBON_KG_MWH[h_int]) * 1e-3
        sin_h = float(obs[a["hod_sin"]]) if a["hod_sin"] >= 0 else math.sin(TWO_PI * hour / 24.0)
        cos_h = float(obs[a["hod_cos"]]) if a["hod_cos"] >= 0 else math.cos(TWO_PI * hour / 24.0)
        sin_d = float(obs[a["dow_sin"]]) if a["dow_sin"] >= 0 else math.sin(TWO_PI * day / 7.0)
        cos_d = float(obs[a["dow_cos"]]) if a["dow_cos"] >= 0 else math.cos(TWO_PI * day / 7.0)

        x_g_static = np.array(
            [
                sin_h,
                cos_h,
                sin_d,
                cos_d,
                1.0 if comfort_now else 0.0,
                1.0 if comfort_soon else 0.0,
                1.0 if occ_cnt > 0.5 else 0.0,
                math.log1p(max(occ_cnt, 0.0)) / 5.0,
                (oat_bldg - lo) / 30.0,
                e_price / 0.20,
                _GAS_USD_PER_KWH / 0.03,
                e_carb / 0.11,
                _GAS_CARBON_KG_PER_KWH / 0.19,
                (t_water_now - 330.0) / 20.0,
                1.0 if self._is_ashp else 0.0,
                float(np.clip((self.morning - hour) / 6.0, -2.0, 2.0)),
                float(np.clip((self.evening - hour) / 12.0, -1.0, 2.0)),
            ],
            dtype=np.float32,
        )
        oat_hist_24 = ((self._oat_ring[11::12] - lo) / 30.0).astype(np.float32)

        oat_a_np = np.array(
            [self._outside_air(obs, ai, fallback=oat_bldg) for ai in range(self.k)],
            dtype=np.float32,
        )
        oat_z_np = np.array(
            [
                oat_a_np[self.fs.zone_ahu[zi]] if 0 <= self.fs.zone_ahu[zi] < self.k else float(oat_bldg)
                for zi in range(self.fs.n_zones)
            ],
            dtype=np.float32,
        )
        flow_max_phys = flow_max.astype(np.float32)
        phys_ctx = {
            "t_obs": t_obs.astype(np.float32),
            "t_ema": self._ema_6h.astype(np.float32),
            "lo_z": lo_z.astype(np.float32),
            "hi_z": hi_z.astype(np.float32),
            "oat_a": oat_a_np,
            "oat_z": oat_z_np,
            "area_z": self.area_m2.astype(np.float32),
            "ext_perim_z": self.ext_perim_m.astype(np.float32),
            "flow_max": flow_max_phys,
            "t_water": np.array(t_water_now, dtype=np.float32),
            "is_ashp": np.array(1.0 if self._is_ashp else 0.0, dtype=np.float32),
        }

        return {
            "x_z": np.nan_to_num(x_z, nan=0.0, posinf=5.0, neginf=-5.0),
            "x_a": np.nan_to_num(x_a, nan=0.0, posinf=5.0, neginf=-5.0),
            "x_g_static": np.nan_to_num(x_g_static, nan=0.0, posinf=5.0, neginf=-5.0),
            "oat_hist": np.nan_to_num(oat_hist_24, nan=0.0, posinf=5.0, neginf=-5.0),
            "M": self.M_np,
            "A_adj": self.A_adj_np,
            "phys_ctx": phys_ctx,
            "t_obs": t_obs,
            "lo_z": lo_z,
            "hi_z": hi_z,
            "comfort_now": comfort_now,
            "occupied": occ_cnt > 0.5,
            "hour": hour,
        }

    def get_action(self, obs, ch: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        if self.fs.n_zones == 0:
            return {
                "continuous_action": np.zeros(self.n_cont, dtype=np.float32),
                "discrete_action": np.zeros(self.n_dis, dtype=np.int32),
            }
        nd = self.extract_obs_nodes(obs, ch=ch)
        with torch.no_grad():
            x_z_t = torch.from_numpy(nd["x_z"]).unsqueeze(0).to(self.device)
            x_a_t = torch.from_numpy(nd["x_a"]).unsqueeze(0).to(self.device)
            x_g_t = torch.from_numpy(nd["x_g_static"]).unsqueeze(0).to(self.device)
            oat_t = torch.from_numpy(nd["oat_hist"]).unsqueeze(0).to(self.device)
            phys_ctx_t = {
                k: torch.from_numpy(v).unsqueeze(0).to(self.device)
                for k, v in nd["phys_ctx"].items()
            }
            out = self.net(
                x_z_t, x_a_t, x_g_t, oat_t, self.M_t,
                A_adj=self.A_adj_t, h_gru=self._h_gru, phys_ctx=phys_ctx_t,
                sample_discrete=False,
                supply_lo=self.supply_lo, supply_hi=self.supply_hi,
                water_lo=self.water_lo, water_hi=self.water_hi,
                dp_lo=max(self.dp_lo, 0.05), dp_hi=self.dp_hi,
            )
            self._h_gru = out["h_gru"].detach()

        u_a = out["u_a"][0].cpu().numpy()
        p_pa = out["p_pa"][0].cpu().numpy()
        rec = out["recirc"][0].cpu().numpy()
        t_sup = out["t_sup"][0].cpu().numpy()
        damper = out["damper"][0].cpu().numpy()
        reheat = out["reheat"][0].cpu().numpy()
        w_sp = float(out["w_sp"][0].item())
        dp_cmd = float(out["dp_cmd"][0].item())

        # Physical safety guardrail: prevent catastrophic > 5 K cliff under u_a == 0
        t_obs = nd["t_obs"]
        lo_z = nd["lo_z"]
        hi_z = nd["hi_z"]
        if nd["comfort_now"] or nd["occupied"]:
            for ai in range(self.fs.n_ahus):
                sel = self.ahu_zones[ai]
                if sel.size == 0 or u_a[ai] > 0.5:
                    continue
                cold_v = t_obs[sel] < (lo_z[sel] - 4.0)
                hot_v = t_obs[sel] > (hi_z[sel] + 4.0)
                if np.any(cold_v):
                    u_a[ai] = 1.0
                    p_pa[ai] = max(float(p_pa[ai]), 600.0)
                    rec[ai] = MAX_RECIRC
                    t_sup[ai] = self.supply_hi
                    damper[sel[cold_v]] = 1.0
                    reheat[sel[cold_v]] = 1.0
                    w_sp = self.water_hi
                    dp_cmd = self.dp_hi
                    self.guardrail_triggers += 1
                elif np.any(hot_v):
                    u_a[ai] = 1.0
                    p_pa[ai] = max(float(p_pa[ai]), 600.0)
                    t_sup[ai] = self.supply_lo
                    damper[sel[hot_v]] = 1.0
                    self.guardrail_triggers += 1

        cont = np.zeros(self.n_cont, dtype=np.float32)
        disc = np.zeros(self.n_dis, dtype=np.int32)
        for ai in range(self.fs.n_ahus):
            on = u_a[ai] > 0.5
            if ai < len(disc):
                disc[ai] = 1 if on else 0
            if ai < len(self.press_idx):
                cont[self.press_idx[ai]] = self._scale(float(p_pa[ai]), self.press_lo, self.press_hi) if on else -1.0
            if ai < len(self.temp_idx):
                cont[self.temp_idx[ai]] = self._scale(float(t_sup[ai]), self.supply_lo, self.supply_hi) if on else 1.0
            if ai < len(self.recirc_idx):
                cont[self.recirc_idx[ai]] = (2.0 * float(np.clip(rec[ai], 0.0, MAX_RECIRC)) - 1.0) if on else 1.0

        any_rh = False
        for zi, (d_i, r_i) in enumerate(self.zone_slots_dz):
            ai_z = self.fs.zone_ahu[zi]
            on_z = (0 <= ai_z < self.fs.n_ahus) and (u_a[ai_z] > 0.5)
            d_val = float(np.clip(damper[zi], MIN_DAMPER, 1.0)) if on_z else MIN_DAMPER
            r_val = float(np.clip(reheat[zi], 0.0, 1.0)) if on_z else 0.0
            if r_val > 0.02:
                any_rh = True
            if d_i is not None:
                cont[d_i] = 2.0 * d_val - 1.0
            if r_i is not None:
                cont[r_i] = 2.0 * r_val - 1.0

        if self.has_pump_discrete:
            disc[self.fs.n_ahus] = 1 if any_rh else 0
        if self.has_pump_press:
            cont[self.press_idx[self.fs.n_ahus]] = self._scale(dp_cmd, self.dp_lo, self.dp_hi) if any_rh else -1.0
        if self.has_water:
            w_cmd = float(np.clip(w_sp, self.water_lo, self.water_hi)) if any_rh else self.water_lo
            cont[self.water_idx[0]] = self._scale(w_cmd, self.water_lo, self.water_hi)
            self._last_water_cmd = w_cmd

        self._prev_u_a = u_a.astype(np.float32)
        self._prev_p_a = np.where(u_a > 0.5, p_pa, 0.0).astype(np.float32)
        self._prev_tsup_a = t_sup.astype(np.float32)
        self._prev_rec_a = rec.astype(np.float32)
        self._prev_damper = damper.astype(np.float32)
        self._prev_reheat = reheat.astype(np.float32)
        self._prev_hws_on = any_rh

        cont = np.nan_to_num(cont, nan=0.0, posinf=1.0, neginf=-1.0)
        return {
            "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(disc, 0, 1).astype(np.int32),
        }


class HeteroHLMPCWrapper:
    """Online runtime Policy wrapping SmartMPCPolicy + HeteroHLResidualPolicy."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec=None,
        ckpt_path: str | None = None,
        hl_net: HeteroHLResidualPolicy | None = None,
        macro_steps: int = 6,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.macro_steps = max(int(macro_steps), 1)
        self.mpc = SmartMPCPolicy(building_meta_data, action_spec)
        self.feat_tracker = HeteroAttentionPolicyWrapper(
            building_meta_data, action_spec, policy_net=HeteroBuildingPolicy(), device=device
        )
        if hl_net is not None:
            self.hl_net = hl_net.to(self.device).eval()
        else:
            self.hl_net = HeteroHLResidualPolicy().to(self.device).eval()
            if ckpt_path is not None:
                ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                sd = ck["policy"] if isinstance(ck, dict) and "policy" in ck else ck
                sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
                self.hl_net.load_state_dict(sd)
        self._hl_step = 0
        self._cur_hl_action: dict[str, Any] | None = None

    def reset(self) -> None:
        self.mpc.reset()
        self.feat_tracker.reset()
        self._hl_step = 0
        self._cur_hl_action = None

    @staticmethod
    def _unscale(v: float, lo: float, hi: float) -> float:
        return lo + 0.5 * (v + 1.0) * (hi - lo)

    def get_action(self, obs, ch: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        obs_arr = np.asarray(obs, dtype=np.float64).ravel()
        ft = self.feat_tracker
        if ft.fs.n_zones == 0:
            return self.mpc.get_action(obs_arr, hl_action=None, ch=ch)

        if ch is None:
            ch = ft.fs.sample(obs_arr)
        nd = ft.extract_obs_nodes(obs_arr, ch=ch)

        if (self._hl_step % self.macro_steps) == 0:
            with torch.no_grad():
                out = self.hl_net(
                    torch.from_numpy(nd["x_z"]).unsqueeze(0).to(self.device),
                    torch.from_numpy(nd["x_a"]).unsqueeze(0).to(self.device),
                    torch.from_numpy(nd["x_g_static"]).unsqueeze(0).to(self.device),
                    torch.from_numpy(nd["oat_hist"]).unsqueeze(0).to(self.device),
                    ft.M_t,
                )
            self._cur_hl_action = {
                "ahu_dt_shift": out["ahu_dt_shift"][0].cpu().numpy().astype(np.float64),
                "ahu_pre_bias": out["ahu_pre_bias"][0].cpu().numpy().astype(np.float64),
                "ahu_econ_bias": out["ahu_econ_bias"][0].cpu().numpy().astype(np.float64),
                "ahu_comf_mult": out["ahu_comf_mult"][0].cpu().numpy().astype(np.float64),
                "plant_water_bias": float(out["plant_water_bias"][0].item()),
            }
        self._hl_step += 1

        act = self.mpc.get_action(obs_arr, hl_action=self._cur_hl_action, ch=ch)

        # Sync feat_tracker prev-action buffers from actual executed MPC action
        cont = act["continuous_action"]
        disc = act["discrete_action"]
        n_a = ft.fs.n_ahus
        u_a = np.array([float(disc[i] > 0) for i in range(n_a)], dtype=np.float32)
        p_pa = np.array(
            [self._unscale(float(cont[ft.press_idx[i]]), ft.press_lo, ft.press_hi) for i in range(n_a)],
            dtype=np.float32,
        )
        rec = np.array(
            [0.5 * (float(cont[ft.recirc_idx[i]]) + 1.0) for i in range(n_a)],
            dtype=np.float32,
        )
        tsup = np.array(
            [self._unscale(float(cont[ft.temp_idx[i]]), ft.supply_lo, ft.supply_hi) for i in range(n_a)],
            dtype=np.float32,
        )
        damper = np.array(
            [0.5 * (float(cont[d_i]) + 1.0) if d_i is not None else MIN_DAMPER for d_i, _ in ft.zone_slots_dz],
            dtype=np.float32,
        )
        reheat = np.array(
            [0.5 * (float(cont[r_i]) + 1.0) if r_i is not None else 0.0 for _, r_i in ft.zone_slots_dz],
            dtype=np.float32,
        )
        ft._prev_u_a = u_a
        ft._prev_p_a = np.where(u_a > 0.5, p_pa, 0.0).astype(np.float32)
        ft._prev_tsup_a = tsup
        ft._prev_rec_a = rec
        ft._prev_damper = damper
        ft._prev_reheat = reheat
        ft._prev_hws_on = bool(self.mpc._prev_hws_on)
        ft._last_water_cmd = self.mpc._last_water_cmd
        return act
