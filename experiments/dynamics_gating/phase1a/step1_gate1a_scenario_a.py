"""Phase 1A Step 1 (Gate 1A-1): Scenario A Outer-Loop 30s Safe Gating Baselines & Headroom.

Strictly zero-leakage (fold0 + fold1 train -> val only, test_calls = 0):
Evaluates on both Sleep-EDF-SC (TinySleepNet val) and ISRUC-S1 (TinySleepNet val; Probe 2B & CLC b=0.20):
- Nested future stability targets with strict contiguity (orig[t + H] == orig[t] + H):
  - Safe-N3 (H=4, 2 min): y_t == N3 and r_arousal_{t,4} == 0 (next 2 min no W/N1)
  - Sustained-N3 (H=4, 2 min): y_t == N3 and r_leaveN3_{t,4} == 0 (next 2 min stay N3)
- Strong baselines fit per-fold on train, scored on val, then pooled across fold0+fold1 val:
  - B1_FixedSWA (relative SWA log-power; also reports swa_abs)
  - B2_ConfSweep (p_t(N3) full curve)
  - B3_SemiMarkov (p_t(N3) * P_train(no exit | y==3, pred_n3_dur_bin))
  - B4_StrongLR (LogisticRegression on 15 causal features: p_t, ent, SWA/HF + trends, N3 bout dur, night_pos)
  - B4b_EmbProbe (Regularized LR adding frozen 256d h_t and delta h_t - h_{t-1})
  - Oracle (ground-truth Safe-N3 / Sustained-N3)
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from common_m2_eval import causal_logit_center_logits, recording_spans, softmax_np


CACHE_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\caches")
OUT_PATH = Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\scenario_a_results.json")
DUR_EDGES = np.array([0, 1, 2, 4, 8, 16, 10**9], dtype=np.int64)


def compute_future_labels(
    Y: np.ndarray,
    REC: np.ndarray,
    ORIG_IDX: np.ndarray,
    horizons: tuple[int, ...] = (1, 2, 4),
) -> dict[int, dict[str, np.ndarray]]:
    """Compute strictly contiguous future stability/risk labels per horizon H."""
    N = len(Y)
    out: dict[int, dict[str, np.ndarray]] = {}
    for H in horizons:
        valid = np.zeros(N, dtype=bool)
        r_arousal = np.zeros(N, dtype=np.int64)
        r_leave = np.zeros(N, dtype=np.int64)
        for a, b in recording_spans(REC):
            L = b - a
            orig = ORIG_IDX[a:b]
            yr = Y[a:b]
            for t in range(L):
                if t + H < L and orig[t + H] == orig[t] + H:
                    valid[a + t] = True
                    fut = yr[t + 1 : t + H + 1]
                    r_arousal[a + t] = int(np.any((fut == 0) | (fut == 1)))
                    r_leave[a + t] = int(np.any(fut != 3))
        out[H] = dict(
            valid=valid,
            r_arousal=r_arousal,
            r_leave=r_leave,
            safe_n3=((Y == 3) & (r_arousal == 0)).astype(np.int64),
            sust_n3=((Y == 3) & (r_leave == 0)).astype(np.int64),
        )
    return out


def build_causal_features(
    Z: np.ndarray,
    REC: np.ndarray,
    ORIG_IDX: np.ndarray,
    SWA_REL: np.ndarray,
    SWA_ABS: np.ndarray,
    HF_REL: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal (s <= t) 15-d feature matrix + pred N3 bout duration array + entropy."""
    N = len(Z)
    P = softmax_np(Z.astype(np.float64))
    ent = -(P * np.log(np.clip(P, 1e-12, 1.0))).sum(axis=-1)
    yp = P.argmax(axis=-1)

    d_swa2 = np.zeros(N, dtype=np.float64)
    d_swa4 = np.zeros(N, dtype=np.float64)
    d_hf2 = np.zeros(N, dtype=np.float64)
    bout_dur = np.zeros(N, dtype=np.int64)
    soft_n3 = np.zeros(N, dtype=np.float64)
    cum_n3 = np.zeros(N, dtype=np.float64)
    night_pos = np.zeros(N, dtype=np.float64)

    for a, b in recording_spans(REC):
        L = b - a
        orig = ORIG_IDX[a:b]
        cur_bout = 0
        ema_n3 = 0.0
        n3_cnt = 0
        for t in range(L):
            contiguous = t > 0 and orig[t] == orig[t - 1] + 1
            if not contiguous:
                cur_bout = 1 if yp[a + t] == 3 else 0
                ema_n3 = float(P[a + t, 3])
            else:
                cur_bout = (cur_bout + 1) if yp[a + t] == 3 else 0
                ema_n3 = 0.8 * ema_n3 + 0.2 * float(P[a + t, 3])
            if yp[a + t] == 3:
                n3_cnt += 1
            bout_dur[a + t] = cur_bout
            soft_n3[a + t] = ema_n3
            cum_n3[a + t] = n3_cnt / float(t + 1)
            night_pos[a + t] = float(t) / 1000.0

            # Causal trend vs prior contiguous epochs (0 if at recording/gap start)
            w2 = [a + t - k for k in (1, 2) if t - k >= 0 and orig[t] - orig[t - k] == k]
            w4 = [a + t - k for k in (1, 2, 3, 4) if t - k >= 0 and orig[t] - orig[t - k] == k]
            if w2:
                d_swa2[a + t] = SWA_REL[a + t] - float(np.mean(SWA_REL[w2]))
                d_hf2[a + t] = HF_REL[a + t] - float(np.mean(HF_REL[w2]))
            if w4:
                d_swa4[a + t] = SWA_REL[a + t] - float(np.mean(SWA_REL[w4]))

    X = np.column_stack(
        [
            P[:, 0],
            P[:, 1],
            P[:, 2],
            P[:, 3],
            P[:, 4],
            ent,
            SWA_REL.astype(np.float64),
            SWA_ABS.astype(np.float64),
            HF_REL.astype(np.float64),
            d_swa2,
            d_swa4,
            d_hf2,
            np.minimum(bout_dur, 60).astype(np.float64),
            soft_n3,
            cum_n3,
            night_pos,
        ]
    )
    return X, bout_dur, ent


def build_emb_features(X_scalar: np.ndarray, H: np.ndarray, REC: np.ndarray, ORIG_IDX: np.ndarray) -> np.ndarray:
    """Concatenate scalar causal features + current H_t + causal delta H_t - H_{t-1}."""
    H64 = H.astype(np.float64)
    dH = np.zeros_like(H64)
    for a, b in recording_spans(REC):
        orig = ORIG_IDX[a:b]
        for t in range(1, b - a):
            if orig[t] == orig[t - 1] + 1:
                dH[a + t] = H64[a + t] - H64[a + t - 1]
    return np.hstack([X_scalar, H64, dH])


def fit_true_n3_dur(Y: np.ndarray, REC: np.ndarray, ORIG_IDX: np.ndarray) -> np.ndarray:
    dur = np.zeros(len(Y), dtype=np.int64)
    for a, b in recording_spans(REC):
        orig = ORIG_IDX[a:b]
        c = 0
        for t in range(b - a):
            if t > 0 and orig[t] != orig[t - 1] + 1:
                c = 0
            c = (c + 1) if Y[a + t] == 3 else 0
            dur[a + t] = c
    return dur


def fit_semimarkov_table(
    Y_tr: np.ndarray,
    REC_tr: np.ndarray,
    ORIG_tr: np.ndarray,
    valid_tr: np.ndarray,
    risk_tr: np.ndarray,
) -> np.ndarray:
    """Empirical P(risk==0 | y_t == N3, dur_bin) smoothed with overall N3 survival rate."""
    dur_tr = fit_true_n3_dur(Y_tr, REC_tr, ORIG_tr)
    m_n3 = valid_tr & (Y_tr == 3)
    global_surv = float(np.mean(risk_tr[m_n3] == 0)) if m_n3.any() else 0.5
    table = np.full(len(DUR_EDGES) - 1, global_surv, dtype=np.float64)
    for bi in range(len(DUR_EDGES) - 1):
        m_bin = m_n3 & (dur_tr >= DUR_EDGES[bi]) & (dur_tr < DUR_EDGES[bi + 1])
        n = int(m_bin.sum())
        if n > 0:
            # Laplace / empirical Bayes shrinkage toward global N3 survival (strength 20)
            k_surv = float(np.sum(risk_tr[m_bin] == 0))
            table[bi] = (k_surv + 20.0 * global_surv) / (n + 20.0)
    return table


def score_semimarkov(p_n3: np.ndarray, pred_bout_dur: np.ndarray, table: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(DUR_EDGES[1:], np.maximum(pred_bout_dur, 1), side="right"), 0, len(table) - 1)
    return p_n3 * table[idx]


def matched_recall_metrics(
    score: np.ndarray,
    target_pos: np.ndarray,
    Y: np.ndarray,
    r_arousal: np.ndarray,
    r_leave: np.ndarray,
    recall_level: float,
) -> dict:
    """Find operating threshold achieving exact target Recall on `target_pos` (Safe-N3 or Sustained-N3)."""
    n_pos_total = int(target_pos.sum())
    if n_pos_total == 0:
        return dict(n_trig=0, recall=0.0)
    order = np.argsort(-score, kind="mergesort")
    tp_cum = np.cumsum(target_pos[order])
    need_tp = int(np.ceil(recall_level * n_pos_total))
    hit_idx = int(np.searchsorted(tp_cum, need_tp, side="left"))
    hit_idx = min(hit_idx, len(order) - 1)
    thr = float(score[order[hit_idx]])
    # Include ties cleanly or exact prefix `order[:hit_idx+1]`
    sel = order[: hit_idx + 1]
    n_trig = int(len(sel))
    acr = float(np.mean(r_arousal[sel]))
    leave_rate = float(np.mean(r_leave[sel]))
    non_n3_fp = float(np.mean(Y[sel] != 3))
    prec = float(np.mean(target_pos[sel]))
    rec = float(tp_cum[hit_idx] / n_pos_total)
    return dict(
        threshold=thr,
        n_trig=n_trig,
        recall=rec,
        precision=prec,
        acr=acr,
        leave_n3_rate=leave_rate,
        non_n3_fp=non_n3_fp,
        sel_indices=sel,
    )


def bootstrap_matched_recall(
    score_base: np.ndarray,
    score_cand: np.ndarray,
    target_pos: np.ndarray,
    r_arousal: np.ndarray,
    r_leave: np.ndarray,
    SUB: np.ndarray,
    recall_level: float = 0.70,
    B: int = 2000,
    seed: int = 20261118,
) -> dict:
    """Subject-block paired bootstrap of ACR and Leave-N3 difference (cand - base) at fixed Recall=70%."""
    uniq = sorted(set(SUB.tolist()))
    sub_idx = {s: np.flatnonzero(SUB == s) for s in uniq}

    def _rates(sc, idx):
        m = matched_recall_metrics(sc[idx], target_pos[idx], target_pos[idx], r_arousal[idx], r_leave[idx], recall_level)
        return m["acr"], m["leave_n3_rate"]

    rng = np.random.default_rng(seed)
    d_acr, d_leave = [], []
    wins_acr = 0
    for s in uniq:
        idx_s = sub_idx[s]
        if target_pos[idx_s].sum() == 0:
            continue
        ab, _ = _rates(score_base, idx_s)
        ac, _ = _rates(score_cand, idx_s)
        if ac < ab:
            wins_acr += 1
    n_with_pos = sum(1 for s in uniq if target_pos[sub_idx[s]].sum() > 0)

    for _ in range(B):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([sub_idx[uniq[i]] for i in draw])
        ab, lb = _rates(score_base, idx)
        ac, lc = _rates(score_cand, idx)
        d_acr.append((ac - ab) * 100.0)
        d_leave.append((lc - lb) * 100.0)

    return dict(
        wins_acr=f"{wins_acr}/{n_with_pos}",
        d_acr_pp_mean=float(np.mean(d_acr)),
        d_acr_pp_ci=[float(np.percentile(d_acr, 2.5)), float(np.percentile(d_acr, 97.5))],
        p_acr_improved=float(np.mean(np.array(d_acr) < 0.0)),
        d_leave_pp_mean=float(np.mean(d_leave)),
        d_leave_pp_ci=[float(np.percentile(d_leave, 2.5)), float(np.percentile(d_leave, 97.5))],
        p_leave_improved=float(np.mean(np.array(d_leave) < 0.0)),
    )


def eval_naive_point(p_n3: np.ndarray, Y: np.ndarray, r_arousal: np.ndarray, r_leave: np.ndarray, safe_n3: np.ndarray, sust_n3: np.ndarray) -> dict:
    sel = p_n3 >= 0.50
    n_trig = int(sel.sum())
    return dict(
        n_trig=n_trig,
        acr=float(np.mean(r_arousal[sel])) if n_trig else 0.0,
        leave_n3_rate=float(np.mean(r_leave[sel])) if n_trig else 0.0,
        non_n3_fp=float(np.mean(Y[sel] != 3)) if n_trig else 0.0,
        safe_n3_prec=float(np.mean(safe_n3[sel])) if n_trig else 0.0,
        safe_n3_recall=float(safe_n3[sel].sum() / max(int(safe_n3.sum()), 1)),
        sust_n3_prec=float(np.mean(sust_n3[sel])) if n_trig else 0.0,
        sust_n3_recall=float(sust_n3[sel].sum() / max(int(sust_n3.sum()), 1)),
    )


def eval_budgeted_nightly(
    score_val: np.ndarray,
    thr: float,
    Y: np.ndarray,
    REC: np.ndarray,
    r_arousal: np.ndarray,
    r_leave: np.ndarray,
    safe_n3: np.ndarray,
    budget: int = 40,
    cooldown: int = 1,
) -> dict:
    tot_trig = 0
    tot_safe = 0
    tot_arousal = 0
    tot_leave = 0
    low5_trigs = []
    low5_arousals = []

    for a, b in recording_spans(REC):
        is_low5 = 100.0 * float(np.mean(Y[a:b] == 3)) < 5.0
        rem = budget
        last_trig = -10**9
        rec_trig = 0
        rec_aro = 0
        for t in range(b - a):
            if rem <= 0:
                break
            if t - last_trig <= cooldown:
                continue
            if score_val[a + t] >= thr:
                rem -= 1
                last_trig = t
                rec_trig += 1
                tot_trig += 1
                tot_safe += int(safe_n3[a + t])
                aro = int(r_arousal[a + t])
                rec_aro += aro
                tot_arousal += aro
                tot_leave += int(r_leave[a + t])
        if is_low5:
            low5_trigs.append(rec_trig)
            low5_arousals.append(rec_aro)

    n_recs = len(recording_spans(REC))
    return dict(
        budget=budget,
        cooldown=cooldown,
        n_recs=n_recs,
        total_triggers=tot_trig,
        triggers_per_night=float(tot_trig / max(n_recs, 1)),
        safe_hits_per_night=float(tot_safe / max(n_recs, 1)),
        acr=float(tot_arousal / max(tot_trig, 1)),
        leave_n3_rate=float(tot_leave / max(tot_trig, 1)),
        n_low5_recs=len(low5_trigs),
        low5_false_triggers_per_night=float(np.mean(low5_trigs)) if low5_trigs else 0.0,
        low5_arousals_per_night=float(np.mean(low5_arousals)) if low5_arousals else 0.0,
    )


def run_cohort_scenario_a(prefix: str, label: str, use_clc: bool = False) -> dict:
    folds_val = []
    method_scores: dict[str, list[np.ndarray]] = {
        k: [] for k in ("B1_FixedSWA", "B1b_AbsSWA", "B2_ConfSweep", "B3_SemiMarkov", "B4_StrongLR", "B4b_EmbProbe")
    }
    risk_scores: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "p_n3",
            "lr_arousal_H2",
            "lr_arousal_H4",
            "lr_leave_H2",
            "lr_leave_H4",
            "emb_arousal_H4",
            "emb_leave_H4",
        )
    }

    thr_lr_safe_list = []

    for fold in (0, 1):
        d = np.load(CACHE_DIR / f"{prefix}_f{fold}.npz", allow_pickle=False)
        Z_tr = d["tr_Z2B"]
        Z_va = d["val_Z2B"]
        if use_clc:
            Z_tr = causal_logit_center_logits(Z_tr, d["tr_REC"], beta=0.20)
            Z_va = causal_logit_center_logits(Z_va, d["val_REC"], beta=0.20)

        fut_tr = compute_future_labels(d["tr_Y"], d["tr_REC"], d["tr_ORIG_IDX"], horizons=(1, 2, 4))
        fut_va = compute_future_labels(d["val_Y"], d["val_REC"], d["val_ORIG_IDX"], horizons=(1, 2, 4))

        X_tr, dur_tr, _ = build_causal_features(
            Z_tr, d["tr_REC"], d["tr_ORIG_IDX"], d["tr_SWA_REL"], d["tr_SWA_ABS"], d["tr_HF_REL"]
        )
        X_va, dur_va, _ = build_causal_features(
            Z_va, d["val_REC"], d["val_ORIG_IDX"], d["val_SWA_REL"], d["val_SWA_ABS"], d["val_HF_REL"]
        )
        E_tr = build_emb_features(X_tr, d["tr_H"], d["tr_REC"], d["tr_ORIG_IDX"])
        E_va = build_emb_features(X_va, d["val_H"], d["val_REC"], d["val_ORIG_IDX"])

        v4_tr = fut_tr[4]["valid"]
        v4_va = fut_va[4]["valid"]
        v2_tr = fut_tr[2]["valid"]

        # Fit B3 Semi-Markov on train H=4 survival
        sm_table_safe = fit_semimarkov_table(d["tr_Y"], d["tr_REC"], d["tr_ORIG_IDX"], v4_tr, fut_tr[4]["r_arousal"])
        sm_table_sust = fit_semimarkov_table(d["tr_Y"], d["tr_REC"], d["tr_ORIG_IDX"], v4_tr, fut_tr[4]["r_leave"])

        # Fit B4 StrongLR and B4b EmbProbe on train
        lr_safe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, solver="lbfgs"))
        lr_safe.fit(X_tr[v4_tr], fut_tr[4]["safe_n3"][v4_tr])
        lr_sust = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, solver="lbfgs"))
        lr_sust.fit(X_tr[v4_tr], fut_tr[4]["sust_n3"][v4_tr])

        emb_safe = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500, solver="lbfgs"))
        emb_safe.fit(E_tr[v4_tr], fut_tr[4]["safe_n3"][v4_tr])
        emb_sust = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500, solver="lbfgs"))
        emb_sust.fit(E_tr[v4_tr], fut_tr[4]["sust_n3"][v4_tr])

        # Risk heads fit on N3-candidate boundary (p_N3 >= 0.20) on train
        cand2_tr = v2_tr & (X_tr[:, 3] >= 0.20)
        cand4_tr = v4_tr & (X_tr[:, 3] >= 0.20)

        def _fit_risk(Xmat, msk, target, C_val=0.5):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=500, solver="lbfgs"))
            clf.fit(Xmat[msk], target[msk])
            return clf

        lr_aro2 = _fit_risk(X_tr, cand2_tr, fut_tr[2]["r_arousal"])
        lr_aro4 = _fit_risk(X_tr, cand4_tr, fut_tr[4]["r_arousal"])
        lr_lve2 = _fit_risk(X_tr, cand2_tr, fut_tr[2]["r_leave"])
        lr_lve4 = _fit_risk(X_tr, cand4_tr, fut_tr[4]["r_leave"])
        emb_aro4 = _fit_risk(E_tr, cand4_tr, fut_tr[4]["r_arousal"], C_val=0.05)
        emb_lve4 = _fit_risk(E_tr, cand4_tr, fut_tr[4]["r_leave"], C_val=0.05)

        # Calibrate 70% recall threshold on train predictions for budgeted nightly eval
        tr_safe_score = lr_safe.predict_proba(X_tr[v4_tr])[:, 1]
        m_tr70 = matched_recall_metrics(
            tr_safe_score,
            fut_tr[4]["safe_n3"][v4_tr],
            d["tr_Y"][v4_tr],
            fut_tr[4]["r_arousal"][v4_tr],
            fut_tr[4]["r_leave"][v4_tr],
            0.70,
        )
        thr_lr_safe_list.append(m_tr70["threshold"])

        # Score val (keep only valid H=4 epochs for unified Scenario A table)
        method_scores["B1_FixedSWA"].append(d["val_SWA_REL"][v4_va].astype(np.float64))
        method_scores["B1b_AbsSWA"].append(d["val_SWA_ABS"][v4_va].astype(np.float64))
        method_scores["B2_ConfSweep"].append(X_va[v4_va, 3])
        method_scores["B3_SemiMarkov"].append(
            dict(
                safe=score_semimarkov(X_va[v4_va, 3], dur_va[v4_va], sm_table_safe),
                sust=score_semimarkov(X_va[v4_va, 3], dur_va[v4_va], sm_table_sust),
            )
        )
        method_scores["B4_StrongLR"].append(
            dict(
                safe=lr_safe.predict_proba(X_va[v4_va])[:, 1],
                sust=lr_sust.predict_proba(X_va[v4_va])[:, 1],
            )
        )
        method_scores["B4b_EmbProbe"].append(
            dict(
                safe=emb_safe.predict_proba(E_va[v4_va])[:, 1],
                sust=emb_sust.predict_proba(E_va[v4_va])[:, 1],
            )
        )

        risk_scores["p_n3"].append(X_va[v4_va, 3])
        risk_scores["lr_arousal_H2"].append(lr_aro2.predict_proba(X_va[v4_va])[:, 1])
        risk_scores["lr_arousal_H4"].append(lr_aro4.predict_proba(X_va[v4_va])[:, 1])
        risk_scores["lr_leave_H2"].append(lr_lve2.predict_proba(X_va[v4_va])[:, 1])
        risk_scores["lr_leave_H4"].append(lr_lve4.predict_proba(X_va[v4_va])[:, 1])
        risk_scores["emb_arousal_H4"].append(emb_aro4.predict_proba(E_va[v4_va])[:, 1])
        risk_scores["emb_leave_H4"].append(emb_lve4.predict_proba(E_va[v4_va])[:, 1])

        folds_val.append(
            dict(
                Y=d["val_Y"][v4_va],
                SUB=d["val_SUB"][v4_va],
                REC=d["val_REC"][v4_va],
                r_aro2=fut_va[2]["r_arousal"][v4_va],
                r_lve2=fut_va[2]["r_leave"][v4_va],
                r_aro4=fut_va[4]["r_arousal"][v4_va],
                r_lve4=fut_va[4]["r_leave"][v4_va],
                safe_n3=fut_va[4]["safe_n3"][v4_va],
                sust_n3=fut_va[4]["sust_n3"][v4_va],
            )
        )

    Y = np.concatenate([x["Y"] for x in folds_val])
    SUB = np.concatenate([x["SUB"] for x in folds_val])
    REC = np.concatenate([x["REC"] for x in folds_val])
    r_aro2 = np.concatenate([x["r_aro2"] for x in folds_val])
    r_lve2 = np.concatenate([x["r_lve2"] for x in folds_val])
    r_aro4 = np.concatenate([x["r_aro4"] for x in folds_val])
    r_lve4 = np.concatenate([x["r_lve4"] for x in folds_val])
    safe_n3 = np.concatenate([x["safe_n3"] for x in folds_val])
    sust_n3 = np.concatenate([x["sust_n3"] for x in folds_val])

    sc_safe = {
        "B1_FixedSWA": np.concatenate(method_scores["B1_FixedSWA"]),
        "B1b_AbsSWA": np.concatenate(method_scores["B1b_AbsSWA"]),
        "B2_ConfSweep": np.concatenate(method_scores["B2_ConfSweep"]),
        "B3_SemiMarkov": np.concatenate([x["safe"] for x in method_scores["B3_SemiMarkov"]]),
        "B4_StrongLR": np.concatenate([x["safe"] for x in method_scores["B4_StrongLR"]]),
        "B4b_EmbProbe": np.concatenate([x["safe"] for x in method_scores["B4b_EmbProbe"]]),
        "Oracle": safe_n3.astype(np.float64),
    }
    sc_sust = {
        "B1_FixedSWA": sc_safe["B1_FixedSWA"],
        "B1b_AbsSWA": sc_safe["B1b_AbsSWA"],
        "B2_ConfSweep": sc_safe["B2_ConfSweep"],
        "B3_SemiMarkov": np.concatenate([x["sust"] for x in method_scores["B3_SemiMarkov"]]),
        "B4_StrongLR": np.concatenate([x["sust"] for x in method_scores["B4_StrongLR"]]),
        "B4b_EmbProbe": np.concatenate([x["sust"] for x in method_scores["B4b_EmbProbe"]]),
        "Oracle": sust_n3.astype(np.float64),
    }

    naive = eval_naive_point(sc_safe["B2_ConfSweep"], Y, r_aro4, r_lve4, safe_n3, sust_n3)

    # Matched recall tables
    safe_curve, sust_curve = {}, {}
    for mk, sc in sc_safe.items():
        safe_curve[mk] = {}
        for rlvl in (0.50, 0.70, 0.80):
            m = matched_recall_metrics(sc, safe_n3, Y, r_aro4, r_lve4, rlvl)
            m.pop("sel_indices", None)
            safe_curve[mk][f"rec_{int(rlvl*100)}"] = m

    for mk, sc in sc_sust.items():
        sust_curve[mk] = {}
        for rlvl in (0.50, 0.70, 0.80):
            m = matched_recall_metrics(sc, sust_n3, Y, r_aro4, r_lve4, rlvl)
            m.pop("sel_indices", None)
            sust_curve[mk][f"rec_{int(rlvl*100)}"] = m

    # Subject-block paired bootstrap at Recall=70%
    boot = dict(
        safe_n3_B4_vs_B2=bootstrap_matched_recall(sc_safe["B2_ConfSweep"], sc_safe["B4_StrongLR"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
        safe_n3_B4b_vs_B2=bootstrap_matched_recall(sc_safe["B2_ConfSweep"], sc_safe["B4b_EmbProbe"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
        safe_n3_B4b_vs_B4=bootstrap_matched_recall(sc_safe["B4_StrongLR"], sc_safe["B4b_EmbProbe"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
        sust_n3_B4_vs_B2=bootstrap_matched_recall(sc_sust["B2_ConfSweep"], sc_sust["B4_StrongLR"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
        sust_n3_B4b_vs_B2=bootstrap_matched_recall(sc_sust["B2_ConfSweep"], sc_sust["B4b_EmbProbe"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
        sust_n3_B4b_vs_B4=bootstrap_matched_recall(sc_sust["B4_StrongLR"], sc_sust["B4b_EmbProbe"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
    )

    # Risk prediction AUROC / AUPRC / Brier on predicted N3 (p>=0.5) & true N3
    p_n3_all = np.concatenate(risk_scores["p_n3"])
    m_pred_n3 = p_n3_all >= 0.50
    m_true_n3 = Y == 3

    def _risk_metrics(y_bin: np.ndarray, prob: np.ndarray, mask: np.ndarray) -> dict:
        yt = y_bin[mask]
        yp = prob[mask]
        if len(yt) == 0 or yt.sum() == 0 or yt.sum() == len(yt):
            return dict(n=int(len(yt)), pos_rate=float(yt.mean()) if len(yt) else 0.0, auroc=float("nan"), auprc=float("nan"), brier=float("nan"))
        return dict(
            n=int(len(yt)),
            pos_rate=float(yt.mean()),
            auroc=float(roc_auc_score(yt, yp)),
            auprc=float(average_precision_score(yt, yp)),
            brier=float(brier_score_loss(yt, yp)),
        )

    risk_eval = {}
    for subset_name, msk in (("pred_n3_ge_050", m_pred_n3), ("true_n3", m_true_n3)):
        risk_eval[subset_name] = {
            "lr_arousal_H2": _risk_metrics(r_aro2, np.concatenate(risk_scores["lr_arousal_H2"]), msk),
            "lr_arousal_H4": _risk_metrics(r_aro4, np.concatenate(risk_scores["lr_arousal_H4"]), msk),
            "emb_arousal_H4": _risk_metrics(r_aro4, np.concatenate(risk_scores["emb_arousal_H4"]), msk),
            "lr_leave_H2": _risk_metrics(r_lve2, np.concatenate(risk_scores["lr_leave_H2"]), msk),
            "lr_leave_H4": _risk_metrics(r_lve4, np.concatenate(risk_scores["lr_leave_H4"]), msk),
            "emb_leave_H4": _risk_metrics(r_lve4, np.concatenate(risk_scores["emb_leave_H4"]), msk),
        }

    # Budgeted nightly simulation using train-calibrated 70%-recall thresholds (mean over folds)
    thr_b2_70 = safe_curve["B2_ConfSweep"]["rec_70"]["threshold"]
    thr_b4_70 = float(np.mean(thr_lr_safe_list))
    budget_sim = dict(
        B2_naive_p050_b40=eval_budgeted_nightly(sc_safe["B2_ConfSweep"], 0.50, Y, REC, r_aro4, r_lve4, safe_n3, budget=40, cooldown=1),
        B2_cal70_b40=eval_budgeted_nightly(sc_safe["B2_ConfSweep"], thr_b2_70, Y, REC, r_aro4, r_lve4, safe_n3, budget=40, cooldown=1),
        B4_StrongLR_cal70_b40=eval_budgeted_nightly(sc_safe["B4_StrongLR"], thr_b4_70, Y, REC, r_aro4, r_lve4, safe_n3, budget=40, cooldown=1),
        B4_StrongLR_cal70_b20=eval_budgeted_nightly(sc_safe["B4_StrongLR"], thr_b4_70, Y, REC, r_aro4, r_lve4, safe_n3, budget=20, cooldown=1),
    )

    return dict(
        label=label,
        n_val_subs=len(set(SUB.tolist())),
        n_val_recs=len(set(REC.tolist())),
        n_valid_epochs=int(len(Y)),
        n_true_n3=int(m_true_n3.sum()),
        n_safe_n3=int(safe_n3.sum()),
        n_sust_n3=int(sust_n3.sum()),
        naive_p050=naive,
        safe_n3_curve=safe_curve,
        sust_n3_curve=sust_curve,
        bootstrap_rec70=boot,
        risk_prediction=risk_eval,
        budgeted_nightly_sim=budget_sim,
    )


def print_summary(res: dict) -> None:
    print(f"\n=== [{res['label']}] subs={res['n_val_subs']}, recs={res['n_val_recs']}, epochs={res['n_valid_epochs']}, trueN3={res['n_true_n3']} ===", flush=True)
    nv = res["naive_p050"]
    print(
        f"  Naive p_N3>=0.50: n_trig={nv['n_trig']} | ACR={nv['acr']*100:.2f}% | LeaveN3={nv['leave_n3_rate']*100:.2f}% | "
        f"NonN3_FP={nv['non_n3_fp']*100:.2f}% | SafeRec={nv['safe_n3_recall']*100:.1f}%",
        flush=True,
    )
    print("  [Safe-N3 (no W/N1 in 2min) @ Recall = 50% / 70% / 80%] -> ACR% (LeaveN3%)", flush=True)
    for mk in ("B1_FixedSWA", "B1b_AbsSWA", "B2_ConfSweep", "B3_SemiMarkov", "B4_StrongLR", "B4b_EmbProbe", "Oracle"):
        c = res["safe_n3_curve"][mk]
        print(
            f"    {mk:14s}: "
            f"R50={c['rec_50']['acr']*100:5.2f}%({c['rec_50']['leave_n3_rate']*100:5.2f}%) | "
            f"R70={c['rec_70']['acr']*100:5.2f}%({c['rec_70']['leave_n3_rate']*100:5.2f}%) | "
            f"R80={c['rec_80']['acr']*100:5.2f}%({c['rec_80']['leave_n3_rate']*100:5.2f}%)",
            flush=True,
        )
    print("  [Sustained-N3 (stay N3 in 2min) @ Recall = 50% / 70% / 80%] -> LeaveN3% (ACR%)", flush=True)
    for mk in ("B1_FixedSWA", "B1b_AbsSWA", "B2_ConfSweep", "B3_SemiMarkov", "B4_StrongLR", "B4b_EmbProbe", "Oracle"):
        c = res["sust_n3_curve"][mk]
        print(
            f"    {mk:14s}: "
            f"R50={c['rec_50']['leave_n3_rate']*100:5.2f}%({c['rec_50']['acr']*100:5.2f}%) | "
            f"R70={c['rec_70']['leave_n3_rate']*100:5.2f}%({c['rec_70']['acr']*100:5.2f}%) | "
            f"R80={c['rec_80']['leave_n3_rate']*100:5.2f}%({c['rec_80']['acr']*100:5.2f}%)",
            flush=True,
        )
    print("  [Risk AUROC / Brier on pred_N3>=0.50 & true_N3]", flush=True)
    for sname in ("pred_n3_ge_050", "true_n3"):
        rp = res["risk_prediction"][sname]
        print(
            f"    {sname:14s} (n={rp['lr_arousal_H4']['n']}): "
            f"aroH4 LR={rp['lr_arousal_H4']['auroc']:.3f} Emb={rp['emb_arousal_H4']['auroc']:.3f} | "
            f"lveH4 LR={rp['lr_leave_H4']['auroc']:.3f} Emb={rp['emb_leave_H4']['auroc']:.3f}",
            flush=True,
        )
    bs = res["bootstrap_rec70"]
    print(
        f"  [Boot R=70% Safe-N3 ACR] B4-B2={bs['safe_n3_B4_vs_B2']['d_acr_pp_mean']:+.2f} pp (P_imp={bs['safe_n3_B4_vs_B2']['p_acr_improved']*100:.1f}%) | "
        f"B4b-B2={bs['safe_n3_B4b_vs_B2']['d_acr_pp_mean']:+.2f} pp (P_imp={bs['safe_n3_B4b_vs_B2']['p_acr_improved']*100:.1f}%)",
        flush=True,
    )
    print(
        f"  [Boot R=70% Sust-N3 Lve] B4-B2={bs['sust_n3_B4_vs_B2']['d_leave_pp_mean']:+.2f} pp (P_imp={bs['sust_n3_B4_vs_B2']['p_leave_improved']*100:.1f}%) | "
        f"B4b-B2={bs['sust_n3_B4b_vs_B2']['d_leave_pp_mean']:+.2f} pp (P_imp={bs['sust_n3_B4b_vs_B2']['p_leave_improved']*100:.1f}%)",
        flush=True,
    )


def main() -> None:
    t0 = time.monotonic()
    sc_res = run_cohort_scenario_a("sc_tiny", "Sleep-EDF-SC TinySleepNet Val (Probe 2B)", use_clc=False)
    isruc_2b = run_cohort_scenario_a("isruc_tiny", "ISRUC-S1 TinySleepNet Val (Probe 2B)", use_clc=False)
    isruc_clc = run_cohort_scenario_a("isruc_tiny", "ISRUC-S1 TinySleepNet Val (CLC b=0.20)", use_clc=True)

    for r in (sc_res, isruc_2b, isruc_clc):
        print_summary(r)

    payload = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=0,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        cohorts=dict(
            sleepedf_sc_tiny_2b=sc_res,
            isruc_s1_tiny_2b=isruc_2b,
            isruc_s1_tiny_clc=isruc_clc,
        ),
    )
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Gate 1A-1 DONE] Saved {OUT_PATH} ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
