"""Train, calibrate, verify, and export Recurrent Attention GRU PMDepartureNet."""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"D:\smart-building")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.pm_departure_net import (  # noqa: E402
    D_FFN,
    D_HEAD,
    D_MODEL,
    N_FEATURES,
    N_HEADS,
    PMDepartureNetNumPy,
    compute_clean_pm_mask,
    decode_weights_b64,
    encode_weights_b64,
)

DATASET_PATH = ROOT / "train_data" / "pm_dep_dataset.pt"
WEIGHTS_OUT = ROOT / "tools" / "pm_departure_weights.npz"


def _prepare_sequences(seqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in seqs:
        x_old = s["x"].float().numpy()
        occ = s["occ_cnt"].numpy()
        T, V, _ = x_old.shape
        prog = x_old[:, 0, 16]
        pm_clean = compute_clean_pm_mask(occ, prog)

        x_new = np.zeros((T, V, N_FEATURES), dtype=np.float32)
        x_new[:, :, 0:4] = x_old[:, :, 0:4]

        dq = x_old[:, :, 4]
        dq_c = dq - np.median(dq, axis=1, keepdims=True) if V >= 3 else dq
        x_new[:, :, 4] = np.clip(dq_c, -10.0, 10.0)

        qr = x_old[:, :, 0]
        qr_rel = qr - np.median(qr, axis=1, keepdims=True) if V >= 3 else np.zeros_like(qr)
        x_new[:, :, 5] = np.clip(qr_rel, -10.0, 10.0)

        x_new[:, :, 6:12] = x_old[:, :, 5:11]
        x_new[:, :, 12] = x_old[:, :, 12]

        dN_al = np.zeros(T, dtype=np.float32)
        if T >= 3:
            dN_al[2:] = occ[1:-1] - occ[:-2]
        x_new[:, :, 13] = np.clip(dN_al[:, None] / max(float(V), 1.0), -4.0, 4.0)
        trig = np.where(dN_al < -0.5, 1.0, np.where(dN_al > 0.5, -1.0, 0.0)).astype(np.float32)
        x_new[:, :, 14] = trig[:, None]
        x_new[:, :, 15] = x_old[:, :, 15]
        x_new[:, :, 16] = x_old[:, :, 16]
        x_new[:, :, 17] = pm_clean.astype(np.float32)[:, None]

        out.append({
            **s,
            "x": torch.from_numpy(x_new),
            "pm_mask": torch.from_numpy(pm_clean),
        })
    return out


class PMDepartureNetTorch(nn.Module):
    """Exact PyTorch mirror of Recurrent Spatial-Temporal Attention GRU."""

    def __init__(self, drop_p: float = 0.10) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(N_FEATURES, D_MODEL),
            nn.LayerNorm(D_MODEL),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(2 * D_MODEL, D_MODEL),
            nn.LayerNorm(D_MODEL),
            nn.SiLU(),
        )
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.out_proj = nn.Linear(D_MODEL, D_MODEL)
        self.gru_cell = nn.GRUCell(D_MODEL, D_MODEL)

        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ffn = nn.Sequential(
            nn.Linear(D_MODEL, D_FFN),
            nn.SiLU(),
            nn.Linear(D_FFN, D_MODEL),
        )
        self.drop = nn.Dropout(drop_p)
        self.head_p = nn.Linear(D_MODEL, 1)
        self.head_n = nn.Linear(D_MODEL, 1)

    def _mhsa_step(self, u: torch.Tensor, pad_mask: torch.Tensor, B: int, V: int) -> torch.Tensor:
        u_ln = self.ln1(u)
        qkv = self.qkv(u_ln).reshape(B, V, 3, N_HEADS, D_HEAD)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (B, H, V, Dh)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (D_HEAD ** -0.5)
        scores = scores.masked_fill(pad_mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(B, V, D_MODEL)
        return u + self.drop(self.out_proj(ctx))

    def forward(
        self,
        x: torch.Tensor,
        zone_mask: torch.Tensor,
        occ_cnt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, V, _ = x.shape
        xe = self.enc(x)  # (B, T, V, D)
        pad_mask = (~zone_mask).unsqueeze(1).unsqueeze(1)  # (B, 1, 1, V)

        h = torch.zeros((B, V, D_MODEL), dtype=x.dtype, device=x.device)
        hs = []
        for t in range(T):
            u = self.fuse(torch.cat([xe[:, t], h], dim=-1))
            u_attn = self._mhsa_step(u, pad_mask, B, V)
            h = self.gru_cell(u_attn.reshape(B * V, D_MODEL), h.reshape(B * V, D_MODEL)).reshape(B, V, D_MODEL)
            hs.append(h)

        h_seq = torch.stack(hs, dim=1)  # (B, T, V, D)
        h_out = h_seq + self.drop(self.ffn(self.ln2(h_seq)))

        logits_p = self.head_p(h_out).squeeze(-1)
        logits_n = self.head_n(h_out).squeeze(-1).masked_fill(~zone_mask.unsqueeze(1), -1e9)
        n_hat = F.softmax(logits_n, dim=-1) * occ_cnt.clamp(min=0.0).unsqueeze(-1)
        return logits_p, n_hat


def _collate_batch(seqs: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    B = len(seqs)
    T_max = max(s["x"].shape[0] for s in seqs)
    V_max = max(s["x"].shape[1] for s in seqs)
    x = torch.zeros((B, T_max, V_max, N_FEATURES), dtype=torch.float32)
    n_true = torch.zeros((B, T_max, V_max), dtype=torch.float32)
    occ_cnt = torch.zeros((B, T_max), dtype=torch.float32)
    pm_mask = torch.zeros((B, T_max), dtype=torch.bool)
    valid_t = torch.zeros((B, T_max), dtype=torch.bool)
    zone_mask = torch.zeros((B, V_max), dtype=torch.bool)
    v11_empty = torch.zeros((B, T_max, V_max), dtype=torch.bool)

    for i, s in enumerate(seqs):
        t, v, _ = s["x"].shape
        x[i, :t, :v] = s["x"].float()
        n_true[i, :t, :v] = s["n_true"].float()
        occ_cnt[i, :t] = s["occ_cnt"].float()
        pm_mask[i, :t] = s["pm_mask"]
        valid_t[i, :t] = True
        zone_mask[i, :v] = True
        v11_empty[i, :t, :v] = s["v11_empty"]

    return {
        "x": x,
        "n_true": n_true,
        "occ_cnt": occ_cnt,
        "pm_mask": pm_mask,
        "valid_t": valid_t,
        "zone_mask": zone_mask,
        "v11_empty": v11_empty,
    }


def _compute_loss(
    logits_p: torch.Tensor,
    n_hat: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    day_mask = (batch["occ_cnt"] > 0.5).unsqueeze(-1) & batch["valid_t"].unsqueeze(-1) & batch["zone_mask"].unsqueeze(1)
    pm_mask = batch["pm_mask"].unsqueeze(-1) & day_mask
    n_true = batch["n_true"]

    loss = logits_p.sum() * 0.0
    if torch.any(pm_mask):
        y_empty = (n_true < 0.01).float()
        occ_cnt = batch["occ_cnt"]
        occ_peak = occ_cnt.max(dim=1, keepdim=True).values.clamp(min=1.0)
        scale_occ = (occ_peak / occ_cnt.clamp(min=1.0)).clamp(1.0, 3.0).unsqueeze(-1)
        w_bce = torch.where(y_empty < 0.5, 3.0 * scale_occ, torch.ones_like(y_empty))
        bce = F.binary_cross_entropy_with_logits(logits_p, y_empty, reduction="none") * w_bce
        loss = loss + bce[pm_mask].sum() / w_bce[pm_mask].sum().clamp(min=1.0)

    if torch.any(day_mask):
        k_safe = batch["x"][..., 15].clamp(min=1.0)
        loss = loss + 0.5 * F.smooth_l1_loss(n_hat / k_safe, n_true / k_safe, reduction="none")[day_mask].mean()
    return loss


@torch.no_grad()
def _predict_all(model: PMDepartureNetTorch, seqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    model.eval()
    preds: list[dict[str, Any]] = []
    for i in range(0, len(seqs), 8):
        chunk = seqs[i : i + 8]
        b = _collate_batch(chunk)
        lp, nh = model(b["x"], b["zone_mask"], b["occ_cnt"])
        probs = torch.sigmoid(lp)
        for j, s in enumerate(chunk):
            t, v, _ = s["x"].shape
            pm = s["pm_mask"].numpy() & (s["occ_cnt"].numpy() > 0.5)
            nt_np = s["n_true"].float().numpy()
            nh_np = nh[j, :t, :v].numpy()
            preds.append({
                "group": s["group"],
                "p_empty": probs[j, :t, :v].numpy()[pm],
                "y_empty": (nt_np[pm] < 0.01),
                "v11_empty": s["v11_empty"].numpy()[pm],
                "n_mae": float(np.mean(np.abs(nh_np[pm] - nt_np[pm]))) if np.any(pm) else 0.0,
                "loss": float(_compute_loss(lp[j : j + 1, :t, :v], nh[j : j + 1, :t, :v], _collate_batch([s])).item()),
            })
    return preds


def _eval_tau(preds: list[dict[str, Any]], tau: float, union_v11: bool = False, group: str | None = None) -> tuple[float, float, int, int, int]:
    tp = fp = fn = 0
    for pr in preds:
        if group is not None and pr["group"] != group:
            continue
        if pr["p_empty"].size == 0:
            continue
        pred = pr["p_empty"] >= tau
        if union_v11:
            pred = pred | pr["v11_empty"]
        y = pr["y_empty"]
        tp += int(np.sum(pred & y))
        fp += int(np.sum(pred & (~y)))
        fn += int(np.sum((~pred) & y))
    prec = 100.0 * tp / max(tp + fp, 1)
    rec = 100.0 * tp / max(tp + fn, 1)
    return prec, rec, tp, fp, fn


def _calibrate_tau(preds: list[dict[str, Any]], target_prec: float = 99.6) -> tuple[float, float, float]:
    taus = np.concatenate([
        np.linspace(0.05, 0.78, 30),
        np.linspace(0.80, 0.999, 90),
    ])
    best_tau = 0.999
    best_rec = -1.0
    best_prec = 0.0
    for tau in taus:
        prec, rec, _, _, _ = _eval_tau(preds, float(tau), union_v11=False)
        if prec >= target_prec and (rec > best_rec or (abs(rec - best_rec) < 1e-6 and prec > best_prec)):
            best_rec = rec
            best_prec = prec
            best_tau = float(tau)
    if best_rec < 0.0:
        for tau in taus[::-1]:
            prec, rec, _, _, _ = _eval_tau(preds, float(tau), union_v11=False)
            if prec > best_prec:
                best_prec, best_rec, best_tau = prec, rec, float(tau)
    return best_tau, best_prec, best_rec


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    data = torch.load(DATASET_PATH, map_location="cpu", weights_only=False)
    train_seqs = _prepare_sequences(data["train"])
    val_seqs = _prepare_sequences(data["val_holdout"])
    print(f"Prepared dataset: train={len(train_seqs)} seqs, val_holdout={len(val_seqs)} seqs", flush=True)

    # Upsample k != 2 (k in {1, 3, 4}) 2x in training
    train_pool: list[dict[str, Any]] = []
    for s in train_seqs:
        train_pool.append(s)
        if int(s.get("k_true", 2)) != 2:
            train_pool.append(s)
    print(f"Training epoch pool (with 2x k!=2 upsampling): {len(train_pool)} seqs", flush=True)

    model = PMDepartureNetTorch(drop_p=0.10)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PMDepartureNetTorch params: {n_params} (<30,000 OK={n_params < 30000})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-4)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = (-1.0, -1.0, -999.0)
    best_state: dict[str, torch.Tensor] | None = None
    best_tau = 0.90

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(train_pool)
        tr_loss = 0.0
        n_batches = 0
        for i in range(0, len(train_pool), 8):
            batch = _collate_batch(train_pool[i : i + 8])
            opt.zero_grad()
            lp, nh = model(batch["x"], batch["zone_mask"], batch["occ_cnt"])
            loss = _compute_loss(lp, nh, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            n_batches += 1
        sched.step()

        val_preds = _predict_all(model, val_seqs)
        val_loss = float(np.mean([p["loss"] for p in val_preds]))
        tau, prec, rec = _calibrate_tau(val_preds, target_prec=99.6)
        cand_key = (1.0 if prec >= 99.6 else 0.0, rec if prec >= 99.6 else prec, -val_loss)
        if cand_key > best_score:
            best_score = cand_key
            best_tau = tau
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or (ep % 5 == 0) or ep == epochs:
            mae = float(np.mean([p["n_mae"] for p in val_preds]))
            print(
                f"Ep {ep:02d}/{epochs} | tr={tr_loss/max(n_batches,1):.4f} val={val_loss:.4f} mae={mae:.3f} | "
                f"val@tau={tau:.3f}: Prec={prec:.2f}% Recall={rec:.2f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    val_preds = _predict_all(model, val_seqs)
    best_tau, _, _ = _calibrate_tau(val_preds, target_prec=99.6)
    tau_strict = max(best_tau, 0.97)

    print("\n=== Strict Holdout Evaluation (val_holdout) ===", flush=True)
    for mode_name, union_flag in [("nn_only", False), ("v11|nn", True)]:
        p_all, r_all, tp, fp, fn = _eval_tau(val_preds, best_tau, union_v11=union_flag)
        print(f"  {mode_name:8s} [ALL          ] tau={best_tau:.3f}: Prec={p_all:6.2f}% Recall={r_all:6.2f}% (TP={tp}, FP={fp}, FN={fn})", flush=True)
        for grp in ("building_train_8", "minneapolis", "dense_sched"):
            pg, rg, tpg, fpg, fng = _eval_tau(val_preds, best_tau, union_v11=union_flag, group=grp)
            print(f"    - {grp:16s}: Prec={pg:6.2f}% Recall={rg:6.2f}% (TP={tpg}, FP={fpg}, FN={fng})", flush=True)

    # Breakdown by z_max
    by_zmax: dict[int, tuple[int, int, int]] = {}
    for s, pr in zip(val_seqs, val_preds):
        pm = s["pm_mask"].numpy() & (s["occ_cnt"].numpy() > 0.5)
        if not np.any(pm):
            continue
        nt = s["n_true"].float().numpy()
        zmax = np.round(nt.max(axis=0)).astype(int)
        zmax_pm = np.broadcast_to(zmax[None, :], nt.shape)[pm]
        p_em = pr["p_empty"] >= best_tau
        y_em = pr["y_empty"]
        for zm in np.unique(zmax_pm):
            mk = zmax_pm == zm
            a, b, c = by_zmax.get(int(zm), (0, 0, 0))
            by_zmax[int(zm)] = (a + int(np.sum(p_em[mk] & y_em[mk])), b + int(np.sum(p_em[mk] & (~y_em[mk]))), c + int(np.sum((~p_em[mk]) & y_em[mk])))
    print("\n=== Breakdown by z_max (nn_only) ===", flush=True)
    for zm, (tp, fp, fn) in sorted(by_zmax.items()):
        print(f"  z_max={zm}: Prec={100*tp/max(tp+fp,1):6.2f}% Recall={100*tp/max(tp+fn,1):6.2f}% (TP={tp}, FP={fp}, FN={fn})", flush=True)

    print("\n=== Val Holdout PR Sweep (nn_only) ===", flush=True)
    for t_sw in [0.10, 0.30, 0.50, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.985, 0.995]:
        ps, rs, _, fps, fns = _eval_tau(val_preds, t_sw, union_v11=False)
        print(f"  tau={t_sw:5.3f} -> Prec={ps:6.2f}% Recall={rs:6.2f}% (FP={fps}, FN={fns})", flush=True)

    w_dict: dict[str, Any] = {k: v.cpu().numpy() for k, v in best_state.items()}
    w_dict["tau"] = np.array(best_tau, dtype=np.float32)
    w_dict["tau_strict"] = np.array(tau_strict, dtype=np.float32)
    np.savez(WEIGHTS_OUT, **w_dict)
    print(f"\nSaved weights -> {WEIGHTS_OUT} (tau={best_tau:.4f}, tau_strict={tau_strict:.4f})", flush=True)

    sample_seq = val_seqs[0]
    x_s = sample_seq["x"].float()
    occ_s = sample_seq["occ_cnt"].float()
    V = x_s.shape[1]
    with torch.no_grad():
        lp_t, nh_t = model(x_s.unsqueeze(0), torch.ones((1, V), dtype=torch.bool), occ_s.unsqueeze(0))
        p_t = torch.sigmoid(lp_t)[0].numpy()
        n_t = nh_t[0].numpy()

    net_f32 = PMDepartureNetNumPy(w_dict, V)
    p_np32 = np.zeros_like(p_t)
    n_np32 = np.zeros_like(n_t)
    for t in range(x_s.shape[0]):
        p_np32[t], n_np32[t] = net_f32.step(x_s[t].numpy(), float(occ_s[t].item()))
    diff_f32 = float(max(np.max(np.abs(p_t - p_np32)), np.max(np.abs(n_t - n_np32))))

    b64_blob = encode_weights_b64(w_dict)
    w_rt = decode_weights_b64(b64_blob)
    net_rt = PMDepartureNetNumPy(w_rt, V)
    p_rt = np.zeros_like(p_t)
    for t in range(x_s.shape[0]):
        p_rt[t], _ = net_rt.step(x_s[t].numpy(), float(occ_s[t].item()))
    diff_rt = float(np.max(np.abs(p_t - p_rt)))
    print(f"Equivalence check: max_diff_f32={diff_f32:.2e}, max_diff_b64_f16={diff_rt:.2e}, b64_len={len(b64_blob)} chars", flush=True)

    for V_bench in (71, 250):
        net_b = PMDepartureNetNumPy(w_rt, V_bench)
        xb = np.random.randn(V_bench, N_FEATURES).astype(np.float32)
        for _ in range(20):
            net_b.step(xb, 40.0)
        tb0 = time.perf_counter()
        n_it = 1000
        for _ in range(n_it):
            net_b.step(xb, 40.0)
        ms = 1000.0 * (time.perf_counter() - tb0) / n_it
        print(f"Latency V={V_bench:3d}: {ms:.4f} ms/step", flush=True)


if __name__ == "__main__":
    main()
