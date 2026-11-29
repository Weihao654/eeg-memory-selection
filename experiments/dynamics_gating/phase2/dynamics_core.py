"""Shared causal 3-tier feature engineering, dynamics-aware Balanced-32 memory,
and CausalDynamicsForecaster module (<130K params) for Phase 2.

Every feature, memory retrieval key/value, and window boundary is strictly causal (s <= t):
- Locked front-end: V1_StaticAlign_Guard50 (beta=0.20, rho=0.50, t >= 20, 40 B train refs).
- Tier 1 (17-d per epoch): local calibrated logits/probs/entropy + raw-EEG SWA/HF + 1-step causal diffs.
- Tier 2 (14-d per step): causal ultradian clock & within-night SWA slope scalars (56 B runtime state).
- Tier 3 (23-d retrieved dynamics): causal s <= t - 20 Balanced-32 (or FIFO-32) storing ONLY
  self-observed future outcomes from s+1..s+4 <= t - 16 < t (ZERO ground-truth labels).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from common_m2_eval import evict_most_redundant, recording_spans, softmax_np


def _cent(v: np.ndarray) -> np.ndarray:
    return v - v.mean(axis=-1, keepdims=True)


def apply_v1_static_align_guard50(
    Z2B: np.ndarray,
    REC: np.ndarray,
    mu_train: np.ndarray,
    pi_train: np.ndarray,
    beta: float = 0.20,
    rho: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Locked Gate 1A-3 causal front-end calibration (t >= 20, 40 B train refs)."""
    Z_cal = Z2B.astype(np.float64).copy()
    P_2b = softmax_np(Z2B.astype(np.float64))
    mu_c = _cent(mu_train.astype(np.float64)[None, :])[0]
    thresh = rho * np.maximum(pi_train.astype(np.float64), 1e-6)[None, :]

    for a, b in recording_spans(REC):
        L = b - a
        if L <= 20:
            continue
        Zr = Z2B[a:b].astype(np.float64)
        Pr = P_2b[a:b]
        counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
        z_bar = np.cumsum(Zr, axis=0) / counts
        p_bar = np.cumsum(Pr, axis=0) / counts

        delta = _cent(z_bar[20:]) - mu_c[None, :]
        pb_tail = p_bar[20:]
        ratio = np.clip(pb_tail / thresh, 0.0, 1.0)
        damp = np.where((delta < 0.0) & (pb_tail < thresh), ratio, 1.0)
        Z_cal[a + 20 : b] = Zr[20:] - beta * (delta * damp)

    Z_f32 = Z_cal.astype(np.float32)
    P_f32 = softmax_np(Z_cal).astype(np.float32)
    return Z_f32, P_f32


def compute_multihorizon_targets(
    Y: np.ndarray,
    SWA_REL: np.ndarray,
    REC: np.ndarray,
    ORIG_IDX: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build strictly contiguous multi-horizon targets (h in {1, 2, 4}) with no cross-gap bleed."""
    N = len(Y)
    horizons = (1, 2, 4)
    y_fut = {h: np.full(N, -100, dtype=np.int64) for h in horizons}
    swa_fut = {h: np.zeros(N, dtype=np.float32) for h in horizons}
    valid_h = {h: np.zeros(N, dtype=bool) for h in horizons}

    r_aro_H2 = np.zeros(N, dtype=np.float32)
    r_aro_H4 = np.zeros(N, dtype=np.float32)
    r_lve_H2 = np.zeros(N, dtype=np.float32)
    r_lve_H4 = np.zeros(N, dtype=np.float32)
    safe_n3_H4 = np.zeros(N, dtype=np.float32)
    sust_n3_H4 = np.zeros(N, dtype=np.float32)

    for a, b in recording_spans(REC):
        L = b - a
        orig = ORIG_IDX[a:b]
        yr = Y[a:b]
        swar = SWA_REL[a:b]
        for h in horizons:
            ok = np.zeros(L, dtype=bool)
            if L > h:
                ok[: L - h] = orig[h:] == orig[: L - h] + h
            valid_h[h][a:b] = ok
            idx_ok = np.flatnonzero(ok)
            y_fut[h][a + idx_ok] = yr[idx_ok + h]
            swa_fut[h][a + idx_ok] = swar[idx_ok + h]

        for H, aro_arr, lve_arr in ((2, r_aro_H2, r_lve_H2), (4, r_aro_H4, r_lve_H4)):
            idx_ok = np.flatnonzero(valid_h[H][a:b])
            for t in idx_ok:
                fut = yr[t + 1 : t + H + 1]
                aro = float(np.any((fut == 0) | (fut == 1)))
                lve = float(np.any(fut != 3))
                aro_arr[a + t] = aro
                lve_arr[a + t] = lve
                if H == 4:
                    safe_n3_H4[a + t] = float((yr[t] == 3) and (aro == 0.0))
                    sust_n3_H4[a + t] = float((yr[t] == 3) and (lve == 0.0))

    return dict(
        valid_h1=valid_h[1],
        valid_h2=valid_h[2],
        valid_h4=valid_h[4],
        y_fut=np.stack([y_fut[1], y_fut[2], y_fut[4]], axis=-1),       # [N, 3]
        swa_fut=np.stack([swa_fut[1], swa_fut[2], swa_fut[4]], axis=-1),  # [N, 3]
        risk_y=np.stack([r_aro_H2, r_aro_H4, r_lve_H2, r_lve_H4], axis=-1),  # [N, 4]
        joint_y=np.stack([safe_n3_H4, sust_n3_H4], axis=-1),            # [N, 2]
    )


def build_tier1_tier2_features(
    Z_cal: np.ndarray,
    P_cal: np.ndarray,
    SWA_REL: np.ndarray,
    SWA_ABS: np.ndarray,
    HF_REL: np.ndarray,
    REC: np.ndarray,
    ORIG_IDX: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct Tier 1 [N, 17] epoch-local features and Tier 2 [N, 14] ultradian scalars."""
    N = len(Z_cal)
    P64 = P_cal.astype(np.float64, copy=False)
    ent = -(P64 * np.log(np.clip(P64, 1e-12, 1.0))).sum(axis=-1)

    d_swa_rel = np.zeros(N, dtype=np.float32)
    d_swa_abs = np.zeros(N, dtype=np.float32)
    d_hf_rel = np.zeros(N, dtype=np.float32)

    X_t2 = np.zeros((N, 14), dtype=np.float32)
    yp = P64.argmax(axis=-1)

    for a, b in recording_spans(REC):
        L = b - a
        orig = ORIG_IDX[a:b]
        sr = SWA_REL[a:b].astype(np.float64)
        sa = SWA_ABS[a:b].astype(np.float64)
        hr = HF_REL[a:b].astype(np.float64)

        if L > 1:
            cont1 = orig[1:] == orig[:-1] + 1
            d_swa_rel[a + 1 : b] = np.where(cont1, sr[1:] - sr[:-1], 0.0).astype(np.float32)
            d_swa_abs[a + 1 : b] = np.where(cont1, sa[1:] - sa[:-1], 0.0).astype(np.float32)
            d_hf_rel[a + 1 : b] = np.where(cont1, hr[1:] - hr[:-1], 0.0).astype(np.float32)

        cur_stage = -1
        cur_dur = 0
        n3_dur = 0
        ema_n3 = 0.0
        p_sum = np.zeros(5, dtype=np.float64)
        since_rem = 240
        since_n3 = 240
        swa_sum = 0.0
        swa_sq = 0.0

        for t in range(L):
            c = int(yp[a + t])
            contiguous = t > 0 and orig[t] == orig[t - 1] + 1
            if not contiguous:
                cur_stage = c
                cur_dur = 1
                n3_dur = 1 if c == 3 else 0
                ema_n3 = float(P64[a + t, 3])
            else:
                cur_dur = (cur_dur + 1) if c == cur_stage else 1
                cur_stage = c
                n3_dur = (n3_dur + 1) if c == 3 else 0
                ema_n3 = 0.8 * ema_n3 + 0.2 * float(P64[a + t, 3])

            p_sum += P64[a + t]
            p_cum = p_sum / float(t + 1)
            since_rem = 0 if c == 4 else min(since_rem + 1, 240)
            since_n3 = 0 if c == 3 else min(since_n3 + 1, 240)

            swa_sum += sr[t]
            swa_sq += sr[t] * sr[t]
            if t >= 5:
                mu_s = swa_sum / float(t + 1)
                var_s = max(swa_sq / float(t + 1) - mu_s * mu_s, 1e-6)
                swa_nz = float(np.clip((sr[t] - mu_s) / np.sqrt(var_s), -4.0, 4.0))
            else:
                swa_nz = 0.0

            # Causal 5-min (10 epochs) SWA slope and 2-min (4 epochs) HF slope over prior contiguous epochs
            w10 = [k for k in range(max(0, t - 10), t) if orig[t] - orig[k] == t - k]
            w4 = [k for k in range(max(0, t - 4), t) if orig[t] - orig[k] == t - k]
            swa_slp = float(sr[t] - sr[w10].mean()) if w10 else 0.0
            hf_slp = float(hr[t] - hr[w4].mean()) if w4 else 0.0

            X_t2[a + t, 0] = np.log1p(min(cur_dur, 240))
            X_t2[a + t, 1] = np.log1p(min(n3_dur, 120))
            X_t2[a + t, 2] = ema_n3
            X_t2[a + t, 3:8] = p_cum
            X_t2[a + t, 8] = since_rem / 240.0
            X_t2[a + t, 9] = since_n3 / 240.0
            X_t2[a + t, 10] = float(t) / 1000.0
            X_t2[a + t, 11] = swa_nz
            X_t2[a + t, 12] = swa_slp
            X_t2[a + t, 13] = hf_slp

    X_t1 = np.column_stack(
        [
            Z_cal.astype(np.float32),
            P_cal.astype(np.float32),
            ent.astype(np.float32),
            SWA_REL.astype(np.float32),
            SWA_ABS.astype(np.float32),
            HF_REL.astype(np.float32),
            d_swa_rel,
            d_swa_abs,
            d_hf_rel,
        ]
    ).astype(np.float32)
    return X_t1, X_t2


def build_tier3_dynamics_memory(
    H: np.ndarray,
    P_cal: np.ndarray,
    SWA_REL: np.ndarray,
    REC: np.ndarray,
    ORIG_IDX: np.ndarray,
    *,
    policy: str = "balanced",
    M: int = 32,
    K: int = 16,
    tau: float = 0.10,
) -> np.ndarray:
    """Strictly causal dynamics-aware prototype retrieval (s <= t - 20, outcome <= t - 16 < t).

    Stores ONLY self-observed predicted probabilities & SWA changes (ZERO ground-truth labels).
    Returns [N, 23]: 22-d attention-weighted retrieved outcomes + 1-d max cosine similarity.
    """
    N = len(H)
    out = np.zeros((N, 23), dtype=np.float32)
    per_cls_q = M // 5
    ent_q = M - 5 * per_cls_q
    P64 = P_cal.astype(np.float64, copy=False)
    ent_all = -(P64 * np.log(np.clip(P64, 1e-12, 1.0))).sum(axis=-1)

    for a, b in recording_spans(REC):
        L = b - a
        if L <= 20:
            continue
        H_seg = H[a:b].astype(np.float64)
        counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
        mu_h = np.cumsum(H_seg, axis=0) / counts
        Hc = H_seg - 0.5 * mu_h
        Hc /= np.maximum(np.linalg.norm(Hc, axis=-1, keepdims=True), 1e-12)
        sim = Hc @ Hc.T

        Pr = P64[a:b]
        sr = SWA_REL[a:b].astype(np.float64)
        er = ent_all[a:b]
        orig = ORIG_IDX[a:b]

        # Precompute slot outcome vectors V[s] (only valid when orig[s + 4] == orig[s] + 4)
        slot_valid = np.zeros(L, dtype=bool)
        if L > 4:
            slot_valid[: L - 4] = orig[4:] == orig[: L - 4] + 4
        V = np.zeros((L, 22), dtype=np.float64)
        idx_v = np.flatnonzero(slot_valid)
        if len(idx_v) > 0:
            V[idx_v, 0:5] = Pr[idx_v + 1]
            V[idx_v, 5:10] = Pr[idx_v + 2]
            V[idx_v, 10:15] = Pr[idx_v + 4]
            wn1_p = 1.0 - np.clip(Pr[:, 0] + Pr[:, 1], 0.0, 1.0)
            p_n3 = np.clip(Pr[:, 3], 0.0, 1.0)
            V[idx_v, 15] = 1.0 - wn1_p[idx_v + 1] * wn1_p[idx_v + 2]
            V[idx_v, 16] = 1.0 - wn1_p[idx_v + 1] * wn1_p[idx_v + 2] * wn1_p[idx_v + 3] * wn1_p[idx_v + 4]
            V[idx_v, 17] = 1.0 - p_n3[idx_v + 1] * p_n3[idx_v + 2]
            V[idx_v, 18] = 1.0 - p_n3[idx_v + 1] * p_n3[idx_v + 2] * p_n3[idx_v + 3] * p_n3[idx_v + 4]
            V[idx_v, 19] = sr[idx_v + 1] - sr[idx_v]
            V[idx_v, 20] = sr[idx_v + 2] - sr[idx_v]
            V[idx_v, 21] = sr[idx_v + 4] - sr[idx_v]

        bank: list[int] = []
        cls_banks: list[list[int]] = [[] for _ in range(5)]
        ent_bank: list[int] = []

        for t in range(20, L):
            s = t - 20
            if slot_valid[s]:
                if policy == "fifo":
                    bank.append(s)
                    if len(bank) > M:
                        bank.pop(0)
                elif policy == "balanced":
                    c = int(Pr[s].argmax())
                    cls_banks[c].append(s)
                    if len(cls_banks[c]) > per_cls_q:
                        evict_most_redundant(cls_banks[c], sim)
                    if ent_q > 0:
                        ent_bank.append(s)
                        if len(ent_bank) > ent_q:
                            worst = int(np.argmin([er[idx] for idx in ent_bank]))
                            ent_bank.pop(worst)
                    bank = [idx for cb in cls_banks for idx in cb] + ent_bank
                else:
                    raise ValueError(policy)

            if not bank:
                continue
            b_arr = np.array(bank, dtype=np.int64)
            s_vec = sim[t, b_arr]
            if len(b_arr) > K:
                top_l = np.argpartition(-s_vec, K - 1)[:K]
                sel_idx = b_arr[top_l]
                sel_sim = s_vec[top_l]
            else:
                sel_idx = b_arr
                sel_sim = s_vec

            w = softmax_np(sel_sim / tau)
            out[a + t, :22] = (w @ V[sel_idx]).astype(np.float32)
            out[a + t, 22] = float(sel_sim.max())

    return out


def build_sliding_window_indices(REC: np.ndarray, ORIG_IDX: np.ndarray, L: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-based causal window indices [N, L] and valid mask [N, L] respecting gaps & recording edges."""
    N = len(REC)
    win_idx = np.zeros((N, L), dtype=np.int64)
    win_valid = np.zeros((N, L), dtype=np.float32)

    for a, b in recording_spans(REC):
        orig = ORIG_IDX[a:b]
        seg_start = 0
        for t in range(b - a):
            if t > 0 and orig[t] != orig[t - 1] + 1:
                seg_start = t
            start = max(seg_start, t - L + 1)
            k_len = t - start + 1
            pos0 = L - k_len
            win_idx[a + t, pos0:] = (a + np.arange(start, t + 1) + 1)  # 1-based; 0 is dummy zero row
            win_valid[a + t, pos0:] = 1.0

    return win_idx, win_valid


class CausalDynamicsForecaster(nn.Module):
    """Lightweight causal multi-horizon sleep-dynamics predictor (<130K params)."""

    def __init__(self, use_t2: bool = True, use_t3: bool = True, emb_dim: int = 256, d_t1: int = 17, d_t2: int = 14, d_t3: int = 23) -> None:
        super().__init__()
        self.use_t2 = use_t2
        self.use_t3 = use_t3

        self.h_proj = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(emb_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        in_seq = 32 + d_t1 + 1  # h_proj(32) + X_t1(17) + win_valid(1) = 50
        self.gru = nn.GRU(in_seq, 64, num_layers=2, batch_first=True, dropout=0.25)
        self.res_proj = nn.Linear(in_seq, 64)
        self.ctx_norm = nn.LayerNorm(64)

        fuse_dim = 64
        if use_t2:
            self.t2_net = nn.Sequential(
                nn.Linear(d_t2, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(0.20),
            )
            fuse_dim += 32
        if use_t3:
            self.t3_net = nn.Sequential(
                nn.Linear(d_t3, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(0.20),
            )
            fuse_dim += 32

        self.fuse = nn.Sequential(
            nn.Linear(fuse_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.stage_head = nn.Linear(64, 3 * 5)
        self.risk_head = nn.Linear(64, 4)
        self.joint_head = nn.Linear(64, 2)
        self.swa_head = nn.Linear(64, 3)

    def forward(
        self,
        h_seq: torch.Tensor,
        x_seq: torch.Tensor,
        u_t2: torch.Tensor | None = None,
        m_t3: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hp = self.h_proj(h_seq.float())
        seq_in = torch.cat([hp, x_seq], dim=-1)
        out, _ = self.gru(seq_in)
        c_t = self.ctx_norm(out[:, -1, :] + self.res_proj(seq_in[:, -1, :]))

        parts = [c_t]
        if self.use_t2 and u_t2 is not None:
            parts.append(self.t2_net(u_t2))
        if self.use_t3 and m_t3 is not None:
            parts.append(self.t3_net(m_t3))

        f = self.fuse(torch.cat(parts, dim=-1))
        return dict(
            stage_logits=self.stage_head(f).view(-1, 3, 5),
            risk_logits=self.risk_head(f),
            joint_logits=self.joint_head(f),
            swa_pred=self.swa_head(f),
        )
