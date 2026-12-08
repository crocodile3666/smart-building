"""Pure-NumPy feature extractor & Recurrent Spatial-Temporal Attention GRU for PMDepartureNet."""
from __future__ import annotations

import base64
import io
import math
import zlib
from typing import Any

import numpy as np

ALPHA_15M = 1.0 - math.exp(-5.0 / 15.0)
ALPHA_45M = 1.0 - math.exp(-5.0 / 45.0)
N_FEATURES = 18
D_MODEL = 32
N_HEADS = 4
D_HEAD = D_MODEL // N_HEADS
D_FFN = 48


def compute_clean_pm_mask(occ_cnt: np.ndarray, prog: np.ndarray) -> np.ndarray:
    """Fixed monotonic PM departure state machine (handles late midday arrivals)."""
    T = int(len(occ_cnt))
    is_pm_dep = np.zeros(T, dtype=bool)
    max_occ = 0.0
    in_dep = False
    non_mono = False
    for t in range(T):
        oc = float(occ_cnt[t])
        pr = float(prog[t])
        dN_al = int(round(float(occ_cnt[t - 1]) - float(occ_cnt[t - 2]))) if t >= 2 else 0
        if oc > max_occ:
            max_occ = oc
        if (not non_mono) and (not in_dep) and (pr >= 0.45) and (dN_al < 0) and (max_occ > 0.5):
            in_dep = True
        elif in_dep and (dN_al > 0):
            if oc >= 0.94 * max_occ and pr < 0.62:
                in_dep = False
            else:
                non_mono = True
                in_dep = False
        is_pm_dep[t] = in_dep and (not non_mono)
    return is_pm_dep


class PMDepartureFeatureBuilder:
    """Strictly causal 18-dim scale-invariant & schedule-invariant per-zone features."""

    def __init__(
        self,
        n_zones: int,
        area_m2: np.ndarray,
        ext_perim_m: np.ndarray,
        morning: float,
        evening: float,
    ) -> None:
        self.n_zones = int(n_zones)
        self.morning = float(morning)
        self.evening = float(evening)
        area = np.maximum(np.asarray(area_m2, dtype=np.float64), 5.0)
        perim = np.maximum(np.asarray(ext_perim_m, dtype=np.float64), 0.0)
        self.f_area = np.clip(np.log(area / 50.0), -10.0, 10.0)
        self.f_perim = np.clip(perim / np.sqrt(area), -10.0, 10.0)
        self.reset()

    def reset(self) -> None:
        self.on_new_day()

    def on_new_day(self) -> None:
        n = self.n_zones
        self.ema15: np.ndarray | None = None
        self.ema45: np.ndarray | None = None
        self.mid_n_z = np.zeros(n, dtype=np.int32)
        self.mid_mean = np.zeros(n, dtype=np.float64)
        self.mid_m2 = np.zeros(n, dtype=np.float64)
        self.day_n = 0
        self.day_mean = np.zeros(n, dtype=np.float64)
        self.prev_q_res: np.ndarray | None = None
        self.prev_q_hvac: np.ndarray | None = None

    def build_step(
        self,
        q_res: np.ndarray | None,
        q_hvac: np.ndarray | None,
        dT_obs: np.ndarray | None,
        occ_cnt: float,
        dN_aligned: float,
        max_occ_day: float,
        max_occ_ep: float,
        hour: float,
        is_non_workday: bool,
        is_pm_departing: bool,
        v11_prob: np.ndarray | None = None,
    ) -> np.ndarray:
        del v11_prob
        n = self.n_zones
        x = np.zeros((n, N_FEATURES), dtype=np.float32)

        span_h = max(self.evening - self.morning, 1.0)
        prog = (float(hour) - self.morning) / span_h
        n_peak = max(float(max_occ_day), 1.0)

        if q_res is not None:
            qr = np.asarray(q_res, dtype=np.float64)
            qh = np.asarray(q_hvac, dtype=np.float64) if q_hvac is not None else np.zeros(n, dtype=np.float64)
            dt = np.asarray(dT_obs, dtype=np.float64) if dT_obs is not None else np.zeros(n, dtype=np.float64)

            if self.ema15 is None:
                self.ema15 = qr.copy()
                self.ema45 = qr.copy()
            else:
                self.ema15 = (1.0 - ALPHA_15M) * self.ema15 + ALPHA_15M * qr
                self.ema45 = (1.0 - ALPHA_45M) * self.ema45 + ALPHA_45M * qr

            self.day_n += 1
            self.day_mean += (qr - self.day_mean) / self.day_n

            d_qh = np.abs(qh - self.prev_q_hvac) if self.prev_q_hvac is not None else np.zeros(n, dtype=np.float64)
            dq_step = (qr - self.prev_q_res) if self.prev_q_res is not None else np.zeros(n, dtype=np.float64)
            dq_c = dq_step - float(np.median(dq_step)) if n >= 3 else dq_step
            q_res_rel = qr - float(np.median(qr)) if n >= 3 else np.zeros(n, dtype=np.float64)

            if (not is_non_workday) and (not is_pm_departing) and (0.25 <= prog <= 0.55) and (occ_cnt >= 0.70 * n_peak):
                q_ok = (np.abs(dt) < 0.35) & (d_qh < 300.0)
                if np.any(q_ok):
                    self.mid_n_z[q_ok] += 1
                    cnt = self.mid_n_z[q_ok].astype(np.float64)
                    delta = qr[q_ok] - self.mid_mean[q_ok]
                    self.mid_mean[q_ok] += delta / cnt
                    delta2 = qr[q_ok] - self.mid_mean[q_ok]
                    self.mid_m2[q_ok] += delta * delta2

            has_mid = self.mid_n_z >= 3
            base_mean = np.where(has_mid, self.mid_mean, self.day_mean)
            raw_var = np.where(has_mid, self.mid_m2 / np.maximum(self.mid_n_z - 1, 1), 625.0)
            base_std = np.maximum(np.sqrt(np.maximum(raw_var, 0.0)), 10.0)

            x[:, 0] = np.clip(qr / 70.0, -10.0, 10.0)
            x[:, 1] = np.clip((qr - base_mean) / 70.0, -10.0, 10.0)
            x[:, 2] = np.clip((self.ema15 - base_mean) / 70.0, -10.0, 10.0)
            x[:, 3] = np.clip((self.ema45 - base_mean) / 70.0, -10.0, 10.0)
            x[:, 4] = np.clip(dq_c / 70.0, -10.0, 10.0)
            x[:, 5] = np.clip(q_res_rel / 70.0, -10.0, 10.0)
            x[:, 6] = np.clip(base_std / 70.0, -10.0, 10.0)
            x[:, 7] = np.clip(qh / 1000.0, -10.0, 10.0)
            x[:, 8] = np.clip(d_qh / 1000.0, -10.0, 10.0)
            x[:, 9] = np.clip(dt / 0.5, -10.0, 10.0)

            self.prev_q_res = qr.copy()
            self.prev_q_hvac = qh.copy()

        x[:, 10] = self.f_area
        x[:, 11] = self.f_perim

        x[:, 12] = np.clip(float(occ_cnt) / n_peak, 0.0, 2.0)
        x[:, 13] = np.clip(float(dN_aligned) / max(float(n), 1.0), -4.0, 4.0)
        x[:, 14] = 1.0 if dN_aligned < -0.5 else (-1.0 if dN_aligned > 0.5 else 0.0)
        x[:, 15] = np.clip(float(max_occ_ep) / max(float(n), 1.0), 0.0, 10.0)
        x[:, 16] = np.clip(prog, -0.5, 1.5)
        x[:, 17] = 1.0 if is_pm_departing else 0.0
        return x


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_m = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x_m, -40.0, 0.0))
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


class PMDepartureNetNumPy:
    """Exact pure-NumPy Recurrent Spatial-Temporal Attention GRU (~16.7K params)."""

    def __init__(self, weights: dict[str, Any], n_zones: int) -> None:
        self.n_zones = int(n_zones)
        self.tau = float(weights.get("tau", 0.90))
        self.tau_strict = float(weights.get("tau_strict", max(self.tau, 0.97)))

        self.enc_w = np.asarray(weights["enc.0.weight"], dtype=np.float32)
        self.enc_b = np.asarray(weights["enc.0.bias"], dtype=np.float32)
        self.enc_ln_w = np.asarray(weights["enc.1.weight"], dtype=np.float32)
        self.enc_ln_b = np.asarray(weights["enc.1.bias"], dtype=np.float32)

        self.fuse_w = np.asarray(weights["fuse.0.weight"], dtype=np.float32)
        self.fuse_b = np.asarray(weights["fuse.0.bias"], dtype=np.float32)
        self.fuse_ln_w = np.asarray(weights["fuse.1.weight"], dtype=np.float32)
        self.fuse_ln_b = np.asarray(weights["fuse.1.bias"], dtype=np.float32)

        self.ln1_w = np.asarray(weights["ln1.weight"], dtype=np.float32)
        self.ln1_b = np.asarray(weights["ln1.bias"], dtype=np.float32)
        self.qkv_w = np.asarray(weights["qkv.weight"], dtype=np.float32)
        self.qkv_b = np.asarray(weights["qkv.bias"], dtype=np.float32)
        self.out_w = np.asarray(weights["out_proj.weight"], dtype=np.float32)
        self.out_b = np.asarray(weights["out_proj.bias"], dtype=np.float32)

        self.gru_w_ih = np.asarray(weights["gru_cell.weight_ih"], dtype=np.float32)
        self.gru_w_hh = np.asarray(weights["gru_cell.weight_hh"], dtype=np.float32)
        self.gru_b_ih = np.asarray(weights["gru_cell.bias_ih"], dtype=np.float32)
        self.gru_b_hh = np.asarray(weights["gru_cell.bias_hh"], dtype=np.float32)

        self.ln2_w = np.asarray(weights["ln2.weight"], dtype=np.float32)
        self.ln2_b = np.asarray(weights["ln2.bias"], dtype=np.float32)
        self.f1_w = np.asarray(weights["ffn.0.weight"], dtype=np.float32)
        self.f1_b = np.asarray(weights["ffn.0.bias"], dtype=np.float32)
        self.f2_w = np.asarray(weights["ffn.2.weight"], dtype=np.float32)
        self.f2_b = np.asarray(weights["ffn.2.bias"], dtype=np.float32)

        self.hp_w = np.asarray(weights["head_p.weight"], dtype=np.float32)
        self.hp_b = np.asarray(weights["head_p.bias"], dtype=np.float32)
        self.hn_w = np.asarray(weights["head_n.weight"], dtype=np.float32)
        self.hn_b = np.asarray(weights["head_n.bias"], dtype=np.float32)

        self.h = np.zeros((self.n_zones, D_MODEL), dtype=np.float32)

    def on_new_day(self) -> None:
        self.h.fill(0.0)

    def step(self, x: np.ndarray, occ_cnt: float) -> tuple[np.ndarray, np.ndarray]:
        V = self.n_zones
        x_f = np.asarray(x, dtype=np.float32)
        xe = _silu(_layer_norm(x_f @ self.enc_w.T + self.enc_b, self.enc_ln_w, self.enc_ln_b))
        cat = np.concatenate([xe, self.h], axis=-1)
        u = _silu(_layer_norm(cat @ self.fuse_w.T + self.fuse_b, self.fuse_ln_w, self.fuse_ln_b))

        u_ln = _layer_norm(u, self.ln1_w, self.ln1_b)
        qkv = (u_ln @ self.qkv_w.T + self.qkv_b).reshape(V, 3, N_HEADS, D_HEAD)
        q = qkv[:, 0].transpose(1, 0, 2)
        k = qkv[:, 1].transpose(1, 0, 2)
        v = qkv[:, 2].transpose(1, 0, 2)
        scores = np.matmul(q, k.transpose(0, 2, 1)) * (D_HEAD ** -0.5)
        attn = _softmax(scores, axis=-1)
        ctx = np.matmul(attn, v).transpose(1, 0, 2).reshape(V, D_MODEL)
        u_attn = u + (ctx @ self.out_w.T + self.out_b)

        gi = u_attn @ self.gru_w_ih.T + self.gru_b_ih
        gh = self.h @ self.gru_w_hh.T + self.gru_b_hh
        r = _sigmoid(gi[:, :D_MODEL] + gh[:, :D_MODEL])
        z = _sigmoid(gi[:, D_MODEL : 2 * D_MODEL] + gh[:, D_MODEL : 2 * D_MODEL])
        n = np.tanh(gi[:, 2 * D_MODEL :] + r * gh[:, 2 * D_MODEL :])
        self.h = (1.0 - z) * n + z * self.h

        u2 = _layer_norm(self.h, self.ln2_w, self.ln2_b)
        h_out = self.h + (_silu(u2 @ self.f1_w.T + self.f1_b) @ self.f2_w.T + self.f2_b)

        p_empty = _sigmoid((h_out @ self.hp_w.T + self.hp_b).ravel())
        n_hat = _softmax((h_out @ self.hn_w.T + self.hn_b).ravel(), axis=0) * max(float(occ_cnt), 0.0)
        return p_empty, n_hat


def encode_weights_b64(weights: dict[str, Any]) -> str:
    packed: dict[str, Any] = {}
    for k, v in weights.items():
        arr = np.asarray(v)
        packed[k] = arr.astype(np.float16) if arr.ndim >= 2 else arr.astype(np.float32)
    bio = io.BytesIO()
    np.savez(bio, **packed)
    comp = zlib.compress(bio.getvalue(), level=9)
    return base64.b64encode(comp).decode("ascii")


def decode_weights_b64(b64_str: str) -> dict[str, Any]:
    raw = zlib.decompress(base64.b64decode(b64_str.encode("ascii")))
    bio = io.BytesIO(raw)
    out: dict[str, Any] = {}
    with np.load(bio, allow_pickle=False) as zf:
        for k in zf.files:
            arr = zf[k]
            out[k] = arr.astype(np.float32) if arr.dtype == np.float16 else arr
    return out
