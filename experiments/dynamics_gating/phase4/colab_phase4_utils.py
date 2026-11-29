"""Self-contained portable utilities for Colab & Local Phase 4 + C1 + C2 execution.
Bit-for-bit faithful to Paper 1 (`common_m2_eval.py`) and Phase 3 locked (`dynamics_core.py`, `dynamics_core_v2.py`).
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F


CLASSES = ("W", "N1", "N2", "N3", "REM")
DUR_EDGES = np.array([0, 1, 2, 4, 8, 16, 10**9], dtype=np.int64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int = 20261118) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1)
    return float((tp / ranks)[y_sorted == 1].sum() / n_pos)


def eval_probs(probs: np.ndarray, y: np.ndarray) -> dict:
    yp = probs.argmax(axis=-1)
    cm = np.bincount(y * 5 + yp, minlength=25).reshape(5, 5)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)
    total = float(cm.sum())
    acc = float(tp.sum() / total)
    pe = float((cm.sum(axis=0) * cm.sum(axis=1)).sum() / (total * total))
    kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else 0.0
    ce = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    n1_ap = average_precision((y == 1).astype(np.int64), probs[:, 1])
    return dict(
        macro_f1=float(f1s.mean()),
        kappa=float(kappa),
        accuracy=acc,
        ce=ce,
        n1_ap=n1_ap,
        per_class={CLASSES[c]: float(f1s[c]) for c in range(5)},
    )


def recording_spans(REC: np.ndarray) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for i in range(1, len(REC)):
        if REC[i] != REC[start]:
            spans.append((start, i))
            start = i
    spans.append((start, len(REC)))
    return spans


def causal_logit_center_logits(Z2B: np.ndarray, REC: np.ndarray, beta: float = 0.20) -> np.ndarray:
    Z_cal = Z2B.astype(np.float64).copy()
    for a, b in recording_spans(REC):
        if b - a <= 20:
            continue
        counts = np.arange(1, b - a + 1, dtype=np.float64)[:, None]
        rm = np.cumsum(Z_cal[a:b], axis=0) / counts
        Z_cal[a + 20 : b] = Z_cal[a + 20 : b] - beta * (rm[20:] - rm[20:].mean(axis=1, keepdims=True))
    return Z_cal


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

    return Z_cal.astype(np.float32), softmax_np(Z_cal).astype(np.float32)


def evict_most_redundant(bank_idx: list[int], sim_matrix: np.ndarray) -> None:
    idx = np.array(bank_idx, dtype=np.int64)
    sub_sim = sim_matrix[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub_sim, -2.0)
    bank_idx.pop(int(np.argmax(sub_sim.max(axis=1))))


def compute_multihorizon_targets(Y: np.ndarray, SWA_REL: np.ndarray, REC: np.ndarray, ORIG_IDX: np.ndarray) -> dict[str, np.ndarray]:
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
        y_fut=np.stack([y_fut[1], y_fut[2], y_fut[4]], axis=-1),
        swa_fut=np.stack([swa_fut[1], swa_fut[2], swa_fut[4]], axis=-1),
        risk_y=np.stack([r_aro_H2, r_aro_H4, r_lve_H2, r_lve_H4], axis=-1),
        joint_y=np.stack([safe_n3_H4, sust_n3_H4], axis=-1),
    )


def build_tier1_tier2_features(
    Z_cal: np.ndarray, P_cal: np.ndarray, SWA_REL: np.ndarray, SWA_ABS: np.ndarray, HF_REL: np.ndarray, REC: np.ndarray, ORIG_IDX: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (X_t1 [N, 17], X_t2 [N, 14], pred_n3_bout_dur [N])."""
    N = len(Z_cal)
    P64 = P_cal.astype(np.float64, copy=False)
    ent = -(P64 * np.log(np.clip(P64, 1e-12, 1.0))).sum(axis=-1)

    d_swa_rel = np.zeros(N, dtype=np.float32)
    d_swa_abs = np.zeros(N, dtype=np.float32)
    d_hf_rel = np.zeros(N, dtype=np.float32)
    X_t2 = np.zeros((N, 14), dtype=np.float32)
    bout_n3_all = np.zeros(N, dtype=np.int64)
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

        cur_stage, cur_dur, n3_dur, ema_n3 = -1, 0, 0, 0.0
        p_sum = np.zeros(5, dtype=np.float64)
        since_rem, since_n3 = 240, 240
        swa_sum, swa_sq = 0.0, 0.0

        for t in range(L):
            c = int(yp[a + t])
            contiguous = t > 0 and orig[t] == orig[t - 1] + 1
            if not contiguous:
                cur_stage, cur_dur = c, 1
                n3_dur = 1 if c == 3 else 0
                ema_n3 = float(P64[a + t, 3])
            else:
                cur_dur = (cur_dur + 1) if c == cur_stage else 1
                cur_stage = c
                n3_dur = (n3_dur + 1) if c == 3 else 0
                ema_n3 = 0.8 * ema_n3 + 0.2 * float(P64[a + t, 3])

            bout_n3_all[a + t] = n3_dur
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
    return X_t1, X_t2, bout_n3_all


def build_tier3_dynamics_memory(
    H: np.ndarray, P_cal: np.ndarray, SWA_REL: np.ndarray, REC: np.ndarray, ORIG_IDX: np.ndarray, *, policy: str = "balanced", M: int = 32, K: int = 16, tau: float = 0.10
) -> np.ndarray:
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
                sel_idx, sel_sim = b_arr[top_l], s_vec[top_l]
            else:
                sel_idx, sel_sim = b_arr, s_vec
            w = softmax_np(sel_sim / tau)
            out[a + t, :22] = (w @ V[sel_idx]).astype(np.float32)
            out[a + t, 22] = float(sel_sim.max())
    return out


def build_sliding_window_indices(REC: np.ndarray, ORIG_IDX: np.ndarray, L: int = 20) -> tuple[np.ndarray, np.ndarray]:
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
            win_idx[a + t, pos0:] = a + np.arange(start, t + 1) + 1
            win_valid[a + t, pos0:] = 1.0
    return win_idx, win_valid


def extract_bank_ready_flag(m3_raw: np.ndarray) -> np.ndarray:
    return (m3_raw[:, 22:23] != 0.0).astype(np.float32)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    yt = np.asarray(y_true)
    pr = np.asarray(probs, dtype=np.float64)
    if len(yt) == 0:
        return float("nan")
    if pr.ndim == 2:
        conf = pr.max(axis=-1)
        acc = (pr.argmax(axis=-1) == yt).astype(np.float64)
    else:
        conf = pr
        acc = yt.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, float(len(conf))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def matched_recall_metrics(
    score: np.ndarray, target_pos: np.ndarray, Y: np.ndarray, r_arousal: np.ndarray, r_leave: np.ndarray, recall_level: float, micro_aro: np.ndarray | None = None
) -> dict:
    n_pos = int(target_pos.sum())
    if n_pos == 0:
        return dict(n_trig=0, recall=0.0)
    order = np.argsort(-score, kind="mergesort")
    tp_cum = np.cumsum(target_pos[order])
    need_tp = int(np.ceil(recall_level * n_pos))
    hit_idx = min(int(np.searchsorted(tp_cum, need_tp, side="left")), len(order) - 1)
    sel = order[: hit_idx + 1]
    res = dict(
        threshold=float(score[order[hit_idx]]),
        n_trig=int(len(sel)),
        recall=float(tp_cum[hit_idx] / n_pos),
        precision=float(np.mean(target_pos[sel])),
        acr=float(np.mean(r_arousal[sel])),
        leave_n3_rate=float(np.mean(r_leave[sel])),
        non_n3_fp=float(np.mean(Y[sel] != 3)),
    )
    if micro_aro is not None:
        res["micro_acr"] = float(np.mean(micro_aro[sel]))
    return res


def bootstrap_matched_recall(
    score_base: np.ndarray, score_cand: np.ndarray, target_pos: np.ndarray, r_arousal: np.ndarray, r_leave: np.ndarray, SUB: np.ndarray, recall_level: float = 0.70, B: int = 2000, seed: int = 20261118, micro_aro: np.ndarray | None = None
) -> dict:
    uniq = sorted(set(SUB.tolist()))
    sub_idx = [np.flatnonzero(SUB == s) for s in uniq]
    order_pos = [i for i, idx in enumerate(sub_idx) if target_pos[idx].sum() > 0]

    def _rates(sc, idx):
        m = matched_recall_metrics(sc[idx], target_pos[idx], target_pos[idx], r_arousal[idx], r_leave[idx], recall_level, micro_aro=micro_aro[idx] if micro_aro is not None else None)
        return m["acr"], m["leave_n3_rate"], m.get("micro_acr", 0.0)

    wins_acr = sum(int(_rates(score_cand, sub_idx[i])[0] < _rates(score_base, sub_idx[i])[0]) for i in order_pos)
    rng = np.random.default_rng(seed)
    d_acr, d_lve, d_mic = [], [], []
    for _ in range(B):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([sub_idx[i] for i in draw])
        if target_pos[idx].sum() == 0:
            continue
        ab, lb, mb = _rates(score_base, idx)
        ac, lc, mc = _rates(score_cand, idx)
        d_acr.append((ac - ab) * 100.0)
        d_lve.append((lc - lb) * 100.0)
        if micro_aro is not None:
            d_mic.append((mc - mb) * 100.0)

    out = dict(
        wins_acr=f"{wins_acr}/{len(order_pos)}",
        d_acr_pp_mean=float(np.mean(d_acr)),
        d_acr_pp_ci=[float(np.percentile(d_acr, 2.5)), float(np.percentile(d_acr, 97.5))],
        p_acr_improved=float(np.mean(np.array(d_acr) < 0.0)),
        d_leave_pp_mean=float(np.mean(d_lve)),
        d_leave_pp_ci=[float(np.percentile(d_lve, 2.5)), float(np.percentile(d_lve, 97.5))],
        p_leave_improved=float(np.mean(np.array(d_lve) < 0.0)),
    )
    if micro_aro is not None and d_mic:
        out["d_micro_pp_mean"] = float(np.mean(d_mic))
        out["d_micro_pp_ci"] = [float(np.percentile(d_mic, 2.5)), float(np.percentile(d_mic, 97.5))]
        out["p_micro_improved"] = float(np.mean(np.array(d_mic) < 0.0))
    return out


def boot_diff_fast(probs_a: np.ndarray, probs_b: np.ndarray, y: np.ndarray, subs: np.ndarray, seed: int = 20261118) -> dict:
    uniq = sorted(set(subs.tolist()))
    sub_idx = [np.flatnonzero(subs == s) for s in uniq]
    yp_a, yp_b = probs_a.argmax(axis=-1), probs_b.argmax(axis=-1)
    cm_a = np.stack([np.bincount(y[idx] * 5 + yp_a[idx], minlength=25).reshape(5, 5) for idx in sub_idx])
    cm_b = np.stack([np.bincount(y[idx] * 5 + yp_b[idx], minlength=25).reshape(5, 5) for idx in sub_idx])
    ce_a = np.array([-np.log(np.clip(probs_a[idx, y[idx]], 1e-12, 1.0)).sum() for idx in sub_idx])
    ce_b = np.array([-np.log(np.clip(probs_b[idx, y[idx]], 1e-12, 1.0)).sum() for idx in sub_idx])
    cnt_s = np.array([len(idx) for idx in sub_idx], dtype=np.float64)

    def _mf1(cm: np.ndarray) -> float:
        tp = np.diag(cm).astype(np.float64)
        denom = 2.0 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
        return float(np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0).mean())

    wins_mf1 = sum(int(_mf1(cm_b[i]) > _mf1(cm_a[i])) for i in range(len(uniq)))
    rng = np.random.default_rng(seed)
    dm, dce = [], []
    for _ in range(2000):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        dm.append((_mf1(cm_b[draw].sum(axis=0)) - _mf1(cm_a[draw].sum(axis=0))) * 100.0)
        dce.append((ce_b[draw].sum() - ce_a[draw].sum()) / cnt_s[draw].sum())
    return dict(
        wins_mf1=f"{wins_mf1}/{len(uniq)}",
        dmf1_mean=float(np.mean(dm)),
        dmf1_ci=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
        p_mf1_pos=float(np.mean(np.array(dm) > 0.0)),
        dce_mean=float(np.mean(dce)),
        dce_ci=[float(np.percentile(dce, 2.5)), float(np.percentile(dce, 97.5))],
        p_ce_imp=float(np.mean(np.array(dce) < 0.0)),
    )


def eval_risk_bin(yt: np.ndarray, yp: np.ndarray) -> dict:
    if len(yt) == 0 or yt.sum() == 0 or yt.sum() == len(yt):
        return dict(n=int(len(yt)), pos_rate=float(yt.mean()) if len(yt) else 0.0, auroc=float("nan"), auprc=float("nan"), brier=float("nan"), ece10=float("nan"))
    return dict(
        n=int(len(yt)),
        pos_rate=float(yt.mean()),
        auroc=float(roc_auc_score(yt, yp)),
        auprc=float(average_precision_score(yt, yp)),
        brier=float(brier_score_loss(yt, yp)),
        ece10=compute_ece(yt, yp),
    )


def fit_semimarkov_table(Y_tr: np.ndarray, REC_tr: np.ndarray, ORIG_tr: np.ndarray, valid_tr: np.ndarray, risk_tr: np.ndarray) -> np.ndarray:
    dur = np.zeros(len(Y_tr), dtype=np.int64)
    for a, b in recording_spans(REC_tr):
        orig, c = ORIG_tr[a:b], 0
        for t in range(b - a):
            if t > 0 and orig[t] != orig[t - 1] + 1:
                c = 0
            c = (c + 1) if Y_tr[a + t] == 3 else 0
            dur[a + t] = c
    m_n3 = valid_tr & (Y_tr == 3)
    glob = float(np.mean(risk_tr[m_n3] == 0)) if m_n3.any() else 0.5
    table = np.full(len(DUR_EDGES) - 1, glob, dtype=np.float64)
    for bi in range(len(DUR_EDGES) - 1):
        mb = m_n3 & (dur >= DUR_EDGES[bi]) & (dur < DUR_EDGES[bi + 1])
        if mb.any():
            table[bi] = (float(np.sum(risk_tr[mb] == 0)) + 20.0 * glob) / (int(mb.sum()) + 20.0)
    return table


def score_semimarkov(p_n3: np.ndarray, pred_bout_dur: np.ndarray, table: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(DUR_EDGES[1:], np.maximum(pred_bout_dur, 1), side="right"), 0, len(table) - 1)
    return p_n3 * table[idx]


def fit_markov_matrices(Y_tr: np.ndarray, y_fut_tr: np.ndarray) -> list[np.ndarray]:
    mats = []
    for hi in range(3):
        yf = y_fut_tr[:, hi]
        ok = yf >= 0
        T = np.zeros((5, 5), dtype=np.float64)
        for c in range(5):
            m = ok & (Y_tr == c)
            cnt = np.bincount(yf[m], minlength=5).astype(np.float64) if m.any() else np.ones(5)
            T[c] = (cnt + 1.0) / (cnt.sum() + 5.0)
        mats.append(T)
    return mats


def eval_budget_nightly(scores_per_fold: list[tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], budget: int, cooldown: int) -> dict:
    tot_trig = tot_safe = tot_sust = tot_aro = tot_lve = n_recs = 0
    low5_trigs, low5_aros = [], []
    for sc, thr, Y, REC, r_aro, r_lve, sust in scores_per_fold:
        safe = ((Y == 3) & (r_aro == 0)).astype(np.int64)
        for a, b in recording_spans(REC):
            n_recs += 1
            is_low5 = 100.0 * float(np.mean(Y[a:b] == 3)) < 5.0
            rem, last_t, r_trig, r_aro_rec = budget, -(10**9), 0, 0
            for t in range(b - a):
                if rem <= 0:
                    break
                if t - last_t <= cooldown:
                    continue
                if sc[a + t] >= thr:
                    rem -= 1; last_t = t; r_trig += 1
                    tot_trig += 1; tot_safe += int(safe[a + t]); tot_sust += int(sust[a + t])
                    tot_aro += int(r_aro[a + t]); r_aro_rec += int(r_aro[a + t]); tot_lve += int(r_lve[a + t])
            if is_low5:
                low5_trigs.append(r_trig)
                low5_aros.append(r_aro_rec)
    return dict(
        budget=budget, cooldown=cooldown, n_recs=n_recs,
        triggers_per_night=float(tot_trig / max(n_recs, 1)),
        safe_hits_per_night=float(tot_safe / max(n_recs, 1)),
        sust_hits_per_night=float(tot_sust / max(n_recs, 1)),
        acr=float(tot_aro / max(tot_trig, 1)),
        leave_n3_rate=float(tot_lve / max(tot_trig, 1)),
        n_low5_recs=len(low5_trigs),
        low5_false_triggers_per_night=float(np.mean(low5_trigs)) if low5_trigs else 0.0,
        low5_arousals_per_night=float(np.mean(low5_aros)) if low5_aros else 0.0,
    )
