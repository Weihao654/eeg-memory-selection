"""Phase 2A Step 1: Train & Evaluate Causal Multi-Horizon Sleep-Dynamics Forecasting (H in {1, 2, 4})
and 3-Tier Memory Ablation Across All 4 Tracks (fold0 + fold1 val, test_calls = 0).

Tiers evaluated per fold (strictly causal s <= t, locked V1_StaticAlign_Guard50 front-end):
- T1_LocalSeq       : 10-min (L=20) GRU over local epoch embeddings + Tier 1 calibrated/spectral scalars
- T2_PlusUltradian  : T1 + 14-d causal ultradian clock & within-night SWA slope scalars (56 B)
- T3_FIFO32Mem      : T2 + causal s <= t-20 self-observed FIFO-32 prototype retrieval (23-d)
- T3_PlusBal32Mem   : T2 + causal s <= t-20 self-observed Online Balanced-32 retrieval (23-d)

Baselines compared on identical valid_h4 epochs (fit strictly on fold f train):
- Persistence / Markov1 (for multi-step stage forecasting)
- B2_ConfSweep (P_cal(N3))
- B4_StrongScalarLR (LogisticRegression on Tier 1 + Tier 2 causal scalars, 31-d!)
- B4b_FrozenEmbLR (GPU L2-regularized linear probe on Tier1 + Tier2 + H_t, 287-d)
"""

from __future__ import annotations

import json
import os
import random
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
import torch
import torch.nn as nn
import torch.nn.functional as F

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
P1A_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase1a")
P2_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase2")
for p in (str(R2_DIR), str(P1A_DIR), str(P2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_m2_eval import CLASSES, eval_probs, recording_spans, softmax_np
from dynamics_core import (
    CausalDynamicsForecaster,
    apply_v1_static_align_guard50,
    build_sliding_window_indices,
    build_tier1_tier2_features,
    build_tier3_dynamics_memory,
    compute_multihorizon_targets,
)
from step1_gate1a_scenario_a import bootstrap_matched_recall, eval_budgeted_nightly, matched_recall_metrics


P1A_CACHE = Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\caches")
P2A_CACHE = Path(r"D:\EEG\code\paper2_dynamics\results\phase2a\caches")
OUT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase2a")
CKPT_DIR = OUT_DIR / "ckpts"
OUT_JSON = OUT_DIR / "phase2a_3tier_results.json"


def seed_everything(seed: int = 20261118) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_fold_track(track: str, fold: int) -> dict[str, np.ndarray]:
    if track in ("sc_tiny", "isruc_tiny"):
        d = np.load(P1A_CACHE / f"{track}_f{fold}.npz", allow_pickle=False)
        return {k: d[k] for k in d.files}
    # CBraMod: combine P1A val+refs with P2A train cache
    dv = np.load(P1A_CACHE / f"{track}_f{fold}.npz", allow_pickle=False)
    dt = np.load(P2A_CACHE / f"{track}_tr_f{fold}.npz", allow_pickle=False)
    out = {k: dv[k] for k in dv.files}
    for k in dt.files:
        out[k] = dt[k]
    return out


def prepare_fold_bundle(track: str, fold: int) -> dict:
    d = load_fold_track(track, fold)
    mu_tr = d["mu_train"]
    pi_tr = d["pi_train"]

    assert set(d["tr_SUB"].tolist()).isdisjoint(set(d["val_SUB"].tolist())), f"{track} f{fold} leakage!"

    Z_tr, P_tr = apply_v1_static_align_guard50(d["tr_Z2B"], d["tr_REC"], mu_tr, pi_tr)
    Z_va, P_va = apply_v1_static_align_guard50(d["val_Z2B"], d["val_REC"], mu_tr, pi_tr)

    tgt_tr = compute_multihorizon_targets(d["tr_Y"], d["tr_SWA_REL"], d["tr_REC"], d["tr_ORIG_IDX"])
    tgt_va = compute_multihorizon_targets(d["val_Y"], d["val_SWA_REL"], d["val_REC"], d["val_ORIG_IDX"])

    t1_tr, t2_tr = build_tier1_tier2_features(
        Z_tr, P_tr, d["tr_SWA_REL"], d["tr_SWA_ABS"], d["tr_HF_REL"], d["tr_REC"], d["tr_ORIG_IDX"]
    )
    t1_va, t2_va = build_tier1_tier2_features(
        Z_va, P_va, d["val_SWA_REL"], d["val_SWA_ABS"], d["val_HF_REL"], d["val_REC"], d["val_ORIG_IDX"]
    )

    m3_fifo_tr = build_tier3_dynamics_memory(
        d["tr_H"], P_tr, d["tr_SWA_REL"], d["tr_REC"], d["tr_ORIG_IDX"], policy="fifo"
    )
    m3_fifo_va = build_tier3_dynamics_memory(
        d["val_H"], P_va, d["val_SWA_REL"], d["val_REC"], d["val_ORIG_IDX"], policy="fifo"
    )
    m3_bal_tr = build_tier3_dynamics_memory(
        d["tr_H"], P_tr, d["tr_SWA_REL"], d["tr_REC"], d["tr_ORIG_IDX"], policy="balanced"
    )
    m3_bal_va = build_tier3_dynamics_memory(
        d["val_H"], P_va, d["val_SWA_REL"], d["val_REC"], d["val_ORIG_IDX"], policy="balanced"
    )

    # Standardize strictly using train statistics
    def _zscale(tr_a: np.ndarray, va_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = tr_a.mean(axis=0, keepdims=True)
        sd = np.maximum(tr_a.std(axis=0, keepdims=True), 1e-5)
        return np.clip((tr_a - mu) / sd, -10.0, 10.0).astype(np.float32), np.clip(
            (va_a - mu) / sd, -10.0, 10.0
        ).astype(np.float32)

    t1_tr_s, t1_va_s = _zscale(t1_tr, t1_va)
    t2_tr_s, t2_va_s = _zscale(t2_tr, t2_va)
    m3f_tr_s, m3f_va_s = _zscale(m3_fifo_tr, m3_fifo_va)
    m3b_tr_s, m3b_va_s = _zscale(m3_bal_tr, m3_bal_va)

    widx_tr, wval_tr = build_sliding_window_indices(d["tr_REC"], d["tr_ORIG_IDX"], L=20)
    widx_va, wval_va = build_sliding_window_indices(d["val_REC"], d["val_ORIG_IDX"], L=20)

    # Boundary-emphasis weight for risk head (focus gradient near N2/N3 where gating decisions happen)
    w_risk_tr = np.where((d["tr_Y"] == 2) | (d["tr_Y"] == 3) | (P_tr[:, 3] >= 0.10), 3.0, 1.0).astype(np.float32)

    return dict(
        fold=fold,
        tr=dict(
            H=d["tr_H"].astype(np.float16),
            Y=d["tr_Y"],
            REC=d["tr_REC"],
            P_cal=P_tr,
            t1_raw=t1_tr,
            t2_raw=t2_tr,
            t1=t1_tr_s,
            t2=t2_tr_s,
            m3_fifo=m3f_tr_s,
            m3_bal=m3b_tr_s,
            widx=widx_tr,
            wval=wval_tr,
            w_risk=w_risk_tr,
            tgt=tgt_tr,
        ),
        va=dict(
            H=d["val_H"].astype(np.float16),
            Y=d["val_Y"],
            SUB=d["val_SUB"],
            REC=d["val_REC"],
            P_cal=P_va,
            t1_raw=t1_va,
            t2_raw=t2_va,
            t1=t1_va_s,
            t2=t2_va_s,
            m3_fifo=m3f_va_s,
            m3_bal=m3b_va_s,
            widx=widx_va,
            wval=wval_va,
            tgt=tgt_va,
        ),
    )


def fit_markov_baselines(bundle: dict) -> dict[str, np.ndarray]:
    """Fit 1st-order transition matrices T_h on fold train for h in (1, 2, 4) and score val."""
    Y_tr = bundle["tr"]["Y"]
    y_fut_tr = bundle["tr"]["tgt"]["y_fut"]
    P_va = bundle["va"]["P_cal"].astype(np.float64)
    N_va = len(P_va)
    p_markov = np.zeros((N_va, 3, 5), dtype=np.float32)
    p_persist = np.stack([P_va, P_va, P_va], axis=1).astype(np.float32)
    for hi in range(3):
        yf = y_fut_tr[:, hi]
        ok = yf >= 0
        T = np.zeros((5, 5), dtype=np.float64)
        for c in range(5):
            m = ok & (Y_tr == c)
            cnt = np.bincount(yf[m], minlength=5).astype(np.float64) if m.any() else np.ones(5)
            T[c] = (cnt + 1.0) / (cnt.sum() + 5.0)
        p_markov[:, hi, :] = (P_va @ T).astype(np.float32)
    return dict(persistence=p_persist, markov1=p_markov)


def fit_scalar_lr_baseline(bundle: dict) -> dict[str, np.ndarray]:
    """Fit B4_StrongScalarLR strictly on fold train [t1_raw, t2_raw] (31-d causal scalars) and score val."""
    tr, va = bundle["tr"], bundle["va"]
    X_tr = np.hstack([tr["t1_raw"], tr["t2_raw"]]).astype(np.float64)
    X_va = np.hstack([va["t1_raw"], va["t2_raw"]]).astype(np.float64)
    v4 = tr["tgt"]["valid_h4"]
    cand4 = v4 & (tr["P_cal"][:, 3] >= 0.20)

    def _fit_pred(msk, y_bin):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, solver="lbfgs"))
        clf.fit(X_tr[msk], y_bin[msk].astype(np.int64))
        return clf.predict_proba(X_va)[:, 1].astype(np.float64)

    return dict(
        safe_score=_fit_pred(v4, tr["tgt"]["joint_y"][:, 0]),
        sust_score=_fit_pred(v4, tr["tgt"]["joint_y"][:, 1]),
        r_aro4=_fit_pred(cand4, tr["tgt"]["risk_y"][:, 1]),
        r_lve4=_fit_pred(cand4, tr["tgt"]["risk_y"][:, 3]),
    )


def fit_frozen_emb_lr_gpu(bundle: dict, device: torch.device) -> dict[str, np.ndarray]:
    """Fit regularized linear probe on [t1, t2, H_t] via GPU L-BFGS/AdamW in <2s."""
    tr, va = bundle["tr"], bundle["va"]
    X_tr = torch.from_numpy(np.hstack([tr["t1"], tr["t2"], tr["H"].astype(np.float32)])).to(device)
    X_va = torch.from_numpy(np.hstack([va["t1"], va["t2"], va["H"].astype(np.float32)])).to(device)
    v4 = tr["tgt"]["valid_h4"]
    cand4 = v4 & (tr["P_cal"][:, 3] >= 0.20)
    targets = [
        ("safe_score", v4, tr["tgt"]["joint_y"][:, 0]),
        ("sust_score", v4, tr["tgt"]["joint_y"][:, 1]),
        ("r_aro4", cand4, tr["tgt"]["risk_y"][:, 1]),
        ("r_lve4", cand4, tr["tgt"]["risk_y"][:, 3]),
    ]
    out = {}
    for name, msk, yb in targets:
        seed_everything(20261118)
        idx = torch.from_numpy(np.flatnonzero(msk)).to(device)
        Xt = X_tr[idx]
        yt = torch.from_numpy(yb[msk].astype(np.float32)).to(device)
        lin = nn.Linear(Xt.size(1), 1).to(device)
        opt = torch.optim.LBFGS(lin.parameters(), lr=0.8, max_iter=60, line_search_fn="strong_wolfe")

        def _closure():
            opt.zero_grad()
            logit = lin(Xt).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logit, yt) + 0.005 * (lin.weight**2).sum()
            loss.backward()
            return loss

        opt.step(_closure)
        with torch.no_grad():
            out[name] = torch.sigmoid(lin(X_va).squeeze(-1)).cpu().numpy().astype(np.float64)
    return out


def train_and_eval_tier(
    bundle: dict,
    tier: str,
    track: str,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    use_t2 = tier != "T1_LocalSeq"
    use_t3 = tier in ("T3_FIFO32Mem", "T3_PlusBal32Mem")
    m3_key = "m3_fifo" if tier == "T3_FIFO32Mem" else "m3_bal"

    seed_everything(20261118 + bundle["fold"] * 17)
    tr, va = bundle["tr"], bundle["va"]

    # Pad row 0 with zeros for O(1) GPU window gather
    def _pad(arr: np.ndarray, dtype) -> torch.Tensor:
        z = np.zeros((1,) + arr.shape[1:], dtype=dtype)
        return torch.from_numpy(np.concatenate([z, arr.astype(dtype, copy=False)], axis=0)).to(device)

    H_tr_pad = _pad(tr["H"], np.float16)
    T1_tr_pad = _pad(tr["t1"], np.float32)
    H_va_pad = _pad(va["H"], np.float16)
    T1_va_pad = _pad(va["t1"], np.float32)

    T2_tr = torch.from_numpy(tr["t2"]).to(device)
    T2_va = torch.from_numpy(va["t2"]).to(device)
    M3_tr = torch.from_numpy(tr[m3_key]).to(device)
    M3_va = torch.from_numpy(va[m3_key]).to(device)

    widx_tr = torch.from_numpy(tr["widx"]).to(device)
    wval_tr = torch.from_numpy(tr["wval"]).unsqueeze(-1).to(device)
    widx_va = torch.from_numpy(va["widx"]).to(device)
    wval_va = torch.from_numpy(va["wval"]).unsqueeze(-1).to(device)

    y_fut_tr = torch.from_numpy(tr["tgt"]["y_fut"]).to(device)
    swa_fut_tr = torch.from_numpy(tr["tgt"]["swa_fut"]).to(device)
    risk_y_tr = torch.from_numpy(tr["tgt"]["risk_y"]).to(device)
    joint_y_tr = torch.from_numpy(tr["tgt"]["joint_y"]).to(device)
    w_risk_tr = torch.from_numpy(tr["w_risk"]).to(device)
    vh2_tr = torch.from_numpy(tr["tgt"]["valid_h2"]).to(device)
    vh4_tr = torch.from_numpy(tr["tgt"]["valid_h4"]).to(device)

    y_fut_va = torch.from_numpy(va["tgt"]["y_fut"]).to(device)
    risk_y_va = torch.from_numpy(va["tgt"]["risk_y"]).to(device)
    joint_y_va = torch.from_numpy(va["tgt"]["joint_y"]).to(device)
    vh4_va = torch.from_numpy(va["tgt"]["valid_h4"]).to(device)

    # Train only on epochs with at least valid h=1
    tr_idx_np = np.flatnonzero(tr["tgt"]["valid_h1"])
    model = CausalDynamicsForecaster(use_t2=use_t2, use_t3=use_t3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_nll = 1e9
    best_state = None
    best_ep = 0

    def _gather(H_pad, T1_pad, widx, wval, T2, M3, idx_t):
        wi = widx[idx_t]
        wv = wval[idx_t]
        h_seq = H_pad[wi]
        x_seq = torch.cat([T1_pad[wi], wv], dim=-1)
        u2 = T2[idx_t] if use_t2 else None
        m3 = M3[idx_t] if use_t3 else None
        return h_seq, x_seq, u2, m3

    rng = np.random.default_rng(20261118 + bundle["fold"])
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx_np)
        for i0 in range(0, len(perm), batch_size):
            b_idx = torch.from_numpy(perm[i0 : i0 + batch_size]).to(device)
            h_seq, x_seq, u2, m3 = _gather(H_tr_pad, T1_tr_pad, widx_tr, wval_tr, T2_tr, M3_tr, b_idx)
            out = model(h_seq, x_seq, u2, m3)

            # Multi-horizon stage loss
            yf_b = y_fut_tr[b_idx]
            st_losses = []
            for hi in range(3):
                m_h = yf_b[:, hi] >= 0
                if m_h.any():
                    st_losses.append(F.cross_entropy(out["stage_logits"][m_h, hi, :], yf_b[m_h, hi]))
            loss_stage = sum(st_losses) / max(len(st_losses), 1)

            # Risk loss with N2/N3 boundary emphasis
            ry_b = risk_y_tr[b_idx]
            wr_b = w_risk_tr[b_idx]
            m_h2 = vh2_tr[b_idx]
            m_h4 = vh4_tr[b_idx]
            r_bce = F.binary_cross_entropy_with_logits(out["risk_logits"], ry_b, reduction="none")
            r_mask = torch.stack([m_h2, m_h4, m_h2, m_h4], dim=-1).float() * wr_b[:, None]
            loss_risk = (r_bce * r_mask).sum() / torch.clamp(r_mask.sum(), min=1.0)

            # Joint Safe-N3 & Sustained-N3 loss on valid h4
            jy_b = joint_y_tr[b_idx]
            j_bce = F.binary_cross_entropy_with_logits(out["joint_logits"], jy_b, reduction="none")
            j_mask = m_h4.float()[:, None].expand_as(j_bce)
            loss_joint = (j_bce * j_mask).sum() / torch.clamp(j_mask.sum(), min=1.0)

            # Future SWA regression loss
            sf_b = swa_fut_tr[b_idx]
            swa_ok = (yf_b >= 0).float()
            loss_swa = (F.smooth_l1_loss(out["swa_pred"], sf_b, reduction="none") * swa_ok).sum() / torch.clamp(
                swa_ok.sum(), min=1.0
            )

            loss = loss_stage + 3.0 * loss_risk + 2.0 * loss_joint + 0.25 * loss_swa
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Validation proper NLL on valid_h4 epochs
        model.eval()
        with torch.no_grad():
            n_va = len(va["Y"])
            st_list, rk_list, jt_list, sw_list = [], [], [], []
            for j0 in range(0, n_va, 1024):
                j_idx = torch.arange(j0, min(n_va, j0 + 1024), device=device)
                h_seq, x_seq, u2, m3 = _gather(H_va_pad, T1_va_pad, widx_va, wval_va, T2_va, M3_va, j_idx)
                vo = model(h_seq, x_seq, u2, m3)
                st_list.append(vo["stage_logits"])
                rk_list.append(vo["risk_logits"])
                jt_list.append(vo["joint_logits"])
                sw_list.append(vo["swa_pred"])
            st_all = torch.cat(st_list, dim=0)
            rk_all = torch.cat(rk_list, dim=0)
            jt_all = torch.cat(jt_list, dim=0)
            sw_all = torch.cat(sw_list, dim=0)

            m4 = vh4_va
            ce_v = sum(F.cross_entropy(st_all[m4, hi, :], y_fut_va[m4, hi]) for hi in range(3)) / 3.0
            rk_v = F.binary_cross_entropy_with_logits(rk_all[m4], risk_y_va[m4])
            jt_v = F.binary_cross_entropy_with_logits(jt_all[m4], joint_y_va[m4])
            val_nll = float((ce_v + rk_v + jt_v).item())

            if val_nll < best_nll:
                best_nll = val_nll
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_preds = dict(
                    stage_probs=torch.softmax(st_all, dim=-1).cpu().numpy(),
                    risk_probs=torch.sigmoid(rk_all).cpu().numpy(),
                    joint_probs=torch.sigmoid(jt_all).cpu().numpy(),
                    swa_pred=sw_all.cpu().numpy(),
                )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(track=track, fold=bundle["fold"], tier=tier, best_ep=best_ep, best_val_nll=best_nll, test_calls=0, model=best_state),
        CKPT_DIR / f"{track}_f{bundle['fold']}_{tier}.pt",
    )
    return best_preds


def bench_forecaster_cpu_1t(n_warmup: int = 50, n_eval: int = 200) -> dict:
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    model = CausalDynamicsForecaster(use_t2=True, use_t3=True).eval()
    n_params = sum(p.numel() for p in model.parameters())
    rng = np.random.default_rng(1)
    h_seq = torch.from_numpy(rng.standard_normal((n_warmup + n_eval, 1, 20, 256)).astype(np.float32))
    x_seq = torch.from_numpy(rng.standard_normal((n_warmup + n_eval, 1, 20, 18)).astype(np.float32))
    u2 = torch.from_numpy(rng.standard_normal((n_warmup + n_eval, 1, 14)).astype(np.float32))
    m3 = torch.from_numpy(rng.standard_normal((n_warmup + n_eval, 1, 23)).astype(np.float32))
    times = []
    with torch.no_grad():
        for i in range(n_warmup + n_eval):
            t0 = time.perf_counter()
            _ = model(h_seq[i], x_seq[i], u2[i], m3[i])
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= n_warmup:
                times.append(dt)
    torch.set_num_threads(prev)
    arr = np.array(times)
    return dict(
        n_params=n_params,
        mean_ms=float(arr.mean()),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
    )


def eval_risk_bin(yt: np.ndarray, yp: np.ndarray) -> dict:
    if len(yt) == 0 or yt.sum() == 0 or yt.sum() == len(yt):
        return dict(n=int(len(yt)), pos_rate=0.0, auroc=float("nan"), auprc=float("nan"), brier=float("nan"))
    return dict(
        n=int(len(yt)),
        pos_rate=float(yt.mean()),
        auroc=float(roc_auc_score(yt, yp)),
        auprc=float(average_precision_score(yt, yp)),
        brier=float(brier_score_loss(yt, yp)),
    )


def run_track(track: str, label: str, device: torch.device) -> dict:
    t0 = time.monotonic()
    tiers = ("T1_LocalSeq", "T2_PlusUltradian", "T3_FIFO32Mem", "T3_PlusBal32Mem")
    folds = [prepare_fold_bundle(track, 0), prepare_fold_bundle(track, 1)]

    # Sanity check current staging V1_StaticAlign_Guard50
    P_cur = np.concatenate([b["va"]["P_cal"] for b in folds], axis=0)
    Y_cur = np.concatenate([b["va"]["Y"] for b in folds], axis=0)
    cur_eval = eval_probs(P_cur, Y_cur)

    # Mask everything to valid_h4 epochs for unified multi-horizon & Scenario A evaluation
    v4 = np.concatenate([b["va"]["tgt"]["valid_h4"] for b in folds], axis=0)
    Y = Y_cur[v4]
    SUB = np.concatenate([b["va"]["SUB"] for b in folds], axis=0)[v4]
    REC = np.concatenate([b["va"]["REC"] for b in folds], axis=0)[v4]
    P_cal = P_cur[v4]

    y_fut = np.concatenate([b["va"]["tgt"]["y_fut"] for b in folds], axis=0)[v4]
    swa_fut = np.concatenate([b["va"]["tgt"]["swa_fut"] for b in folds], axis=0)[v4]
    risk_y = np.concatenate([b["va"]["tgt"]["risk_y"] for b in folds], axis=0)[v4]
    joint_y = np.concatenate([b["va"]["tgt"]["joint_y"] for b in folds], axis=0)[v4]
    r_aro4 = risk_y[:, 1].astype(np.int64)
    r_lve4 = risk_y[:, 3].astype(np.int64)
    safe_n3 = joint_y[:, 0].astype(np.int64)
    sust_n3 = joint_y[:, 1].astype(np.int64)

    # Fit baselines
    mk_list = [fit_markov_baselines(b) for b in folds]
    p_persist = np.concatenate([x["persistence"] for x in mk_list], axis=0)[v4]
    p_markov = np.concatenate([x["markov1"] for x in mk_list], axis=0)[v4]

    b4_list = [fit_scalar_lr_baseline(b) for b in folds]
    b4b_list = [fit_frozen_emb_lr_gpu(b, device) for b in folds]

    b4_pred = {k: np.concatenate([x[k] for x in b4_list])[v4] for k in b4_list[0]}
    b4b_pred = {k: np.concatenate([x[k] for x in b4b_list])[v4] for k in b4b_list[0]}

    tier_preds = {}
    for tier in tiers:
        p0 = train_and_eval_tier(folds[0], tier, track, device)
        p1 = train_and_eval_tier(folds[1], tier, track, device)
        tier_preds[tier] = {k: np.concatenate([p0[k], p1[k]], axis=0)[v4] for k in p0}

    # 1. Multi-horizon stage & SWA forecasting
    forecast_metrics = {}
    for bname, arr_p in (("Persistence", p_persist), ("Markov1", p_markov)):
        forecast_metrics[bname] = {}
        for hi, h in enumerate((1, 2, 4)):
            ev = eval_probs(arr_p[:, hi, :], y_fut[:, hi])
            forecast_metrics[bname][f"h{h}"] = dict(ce=ev["ce"], acc=ev["accuracy"], mf1=ev["macro_f1"])

    for tier in tiers:
        sp = tier_preds[tier]["stage_probs"]
        sw = tier_preds[tier]["swa_pred"]
        forecast_metrics[tier] = {}
        for hi, h in enumerate((1, 2, 4)):
            ev = eval_probs(sp[:, hi, :], y_fut[:, hi])
            mae = float(np.mean(np.abs(sw[:, hi] - swa_fut[:, hi])))
            forecast_metrics[tier][f"h{h}"] = dict(ce=ev["ce"], acc=ev["accuracy"], mf1=ev["macro_f1"], swa_mae=mae)

    # 2. Risk AUROC / AUPRC / Brier on pred_N3 >= 0.50 & true_N3
    m_pred_n3 = P_cal[:, 3] >= 0.50
    m_true_n3 = Y == 3
    risk_metrics = {}
    for sname, msk in (("pred_n3_ge_050", m_pred_n3), ("true_n3", m_true_n3)):
        risk_metrics[sname] = dict(
            B4_ScalarLR=dict(aroH4=eval_risk_bin(r_aro4[msk], b4_pred["r_aro4"][msk]), lveH4=eval_risk_bin(r_lve4[msk], b4_pred["r_lve4"][msk])),
            B4b_EmbLR=dict(aroH4=eval_risk_bin(r_aro4[msk], b4b_pred["r_aro4"][msk]), lveH4=eval_risk_bin(r_lve4[msk], b4b_pred["r_lve4"][msk])),
        )
        for tier in tiers:
            rp = tier_preds[tier]["risk_probs"]
            risk_metrics[sname][tier] = dict(
                aroH4=eval_risk_bin(r_aro4[msk], rp[msk, 1]),
                lveH4=eval_risk_bin(r_lve4[msk], rp[msk, 3]),
            )

    # 3. Scenario A closed-loop scores & curves (test factored, joint, hybrid)
    scores_safe = dict(
        B2_ConfSweep=P_cal[:, 3].astype(np.float64),
        B4_ScalarLR=b4_pred["safe_score"],
        B4b_EmbLR=b4b_pred["safe_score"],
        Oracle=safe_n3.astype(np.float64),
    )
    scores_sust = dict(
        B2_ConfSweep=P_cal[:, 3].astype(np.float64),
        B4_ScalarLR=b4_pred["sust_score"],
        B4b_EmbLR=b4b_pred["sust_score"],
        Oracle=sust_n3.astype(np.float64),
    )
    for tier in tiers:
        rp = tier_preds[tier]["risk_probs"]
        jp = tier_preds[tier]["joint_probs"]
        f_safe = P_cal[:, 3] * (1.0 - rp[:, 1])
        f_sust = P_cal[:, 3] * (1.0 - rp[:, 3])
        scores_safe[f"{tier}_factored"] = f_safe.astype(np.float64)
        scores_safe[f"{tier}_joint"] = jp[:, 0].astype(np.float64)
        scores_safe[f"{tier}_hybrid"] = (0.5 * f_safe + 0.5 * jp[:, 0]).astype(np.float64)
        scores_sust[f"{tier}_factored"] = f_sust.astype(np.float64)
        scores_sust[f"{tier}_joint"] = jp[:, 1].astype(np.float64)
        scores_sust[f"{tier}_hybrid"] = (0.5 * f_sust + 0.5 * jp[:, 1]).astype(np.float64)

    safe_curves, sust_curves = {}, {}
    for mk, sc in scores_safe.items():
        safe_curves[mk] = {}
        for rl in (0.50, 0.70, 0.80):
            m = matched_recall_metrics(sc, safe_n3, Y, r_aro4, r_lve4, rl)
            m.pop("sel_indices", None)
            safe_curves[mk][f"rec_{int(rl*100)}"] = m
    for mk, sc in scores_sust.items():
        sust_curves[mk] = {}
        for rl in (0.50, 0.70, 0.80):
            m = matched_recall_metrics(sc, sust_n3, Y, r_aro4, r_lve4, rl)
            m.pop("sel_indices", None)
            sust_curves[mk][f"rec_{int(rl*100)}"] = m

    # Subject-block paired bootstrap at R=70% for T3_PlusBal32Mem_hybrid (and factored) vs baselines & tiers
    boot = dict(
        T3Bal_hyb_vs_B2=dict(
            safe=bootstrap_matched_recall(scores_safe["B2_ConfSweep"], scores_safe["T3_PlusBal32Mem_hybrid"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
            sust=bootstrap_matched_recall(scores_sust["B2_ConfSweep"], scores_sust["T3_PlusBal32Mem_hybrid"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
        ),
        T3Bal_hyb_vs_B4=dict(
            safe=bootstrap_matched_recall(scores_safe["B4_ScalarLR"], scores_safe["T3_PlusBal32Mem_hybrid"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
            sust=bootstrap_matched_recall(scores_sust["B4_ScalarLR"], scores_sust["T3_PlusBal32Mem_hybrid"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
        ),
        T3Bal_hyb_vs_B4b=dict(
            safe=bootstrap_matched_recall(scores_safe["B4b_EmbLR"], scores_safe["T3_PlusBal32Mem_hybrid"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
            sust=bootstrap_matched_recall(scores_sust["B4b_EmbLR"], scores_sust["T3_PlusBal32Mem_hybrid"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
        ),
        T3Bal_vs_T1_hyb=dict(
            safe=bootstrap_matched_recall(scores_safe["T1_LocalSeq_hybrid"], scores_safe["T3_PlusBal32Mem_hybrid"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
            sust=bootstrap_matched_recall(scores_sust["T1_LocalSeq_hybrid"], scores_sust["T3_PlusBal32Mem_hybrid"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
        ),
        T3Bal_vs_T2_hyb=dict(
            safe=bootstrap_matched_recall(scores_safe["T2_PlusUltradian_hybrid"], scores_safe["T3_PlusBal32Mem_hybrid"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
            sust=bootstrap_matched_recall(scores_sust["T2_PlusUltradian_hybrid"], scores_sust["T3_PlusBal32Mem_hybrid"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
        ),
        T3Bal_vs_T3FIFO_hyb=dict(
            safe=bootstrap_matched_recall(scores_safe["T3_FIFO32Mem_hybrid"], scores_safe["T3_PlusBal32Mem_hybrid"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
            sust=bootstrap_matched_recall(scores_sust["T3_FIFO32Mem_hybrid"], scores_sust["T3_PlusBal32Mem_hybrid"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
        ),
    )

    print(f"\n=== [{label}] Current V1_Guard50 MF1={cur_eval['macro_f1']*100:.2f}% CE={cur_eval['ce']:.4f} (t={time.monotonic()-t0:.1f}s) ===", flush=True)
    print("  [Multi-Horizon CE / Acc%] h=1 | h=2 | h=4", flush=True)
    for k in ("Persistence", "Markov1") + tiers:
        fm = forecast_metrics[k]
        print(
            f"    {k:16s}: h1={fm['h1']['ce']:.4f}({fm['h1']['acc']*100:5.2f}%) | "
            f"h2={fm['h2']['ce']:.4f}({fm['h2']['acc']*100:5.2f}%) | "
            f"h4={fm['h4']['ce']:.4f}({fm['h4']['acc']*100:5.2f}%)",
            flush=True,
        )
    print("  [Risk H=4 AUROC / Brier on pred_N3>=0.50]", flush=True)
    rm = risk_metrics["pred_n3_ge_050"]
    for k in ("B4_ScalarLR", "B4b_EmbLR") + tiers:
        print(
            f"    {k:16s}: aro={rm[k]['aroH4']['auroc']:.3f}({rm[k]['aroH4']['brier']:.4f}) | "
            f"lve={rm[k]['lveH4']['auroc']:.3f}({rm[k]['lveH4']['brier']:.4f})",
            flush=True,
        )
    print("  [Scenario A @ R=70%: Safe-N3 ACR% | Sust-N3 LeaveN3%]", flush=True)
    for k in ("B2_ConfSweep", "B4_ScalarLR", "B4b_EmbLR", "T1_LocalSeq_hybrid", "T2_PlusUltradian_hybrid", "T3_FIFO32Mem_hybrid", "T3_PlusBal32Mem_hybrid", "T3_PlusBal32Mem_factored", "T3_PlusBal32Mem_joint"):
        sa = safe_curves[k]["rec_70"]["acr"] * 100.0
        su = sust_curves[k]["rec_70"]["leave_n3_rate"] * 100.0
        print(f"    {k:26s}: Safe ACR={sa:5.2f}% | Sust LeaveN3={su:5.2f}%", flush=True)
    for bk, bv in boot.items():
        print(
            f"  [Boot {bk:18s}] Safe ACR={bv['safe']['d_acr_pp_mean']:+.2f}pp(P={bv['safe']['p_acr_improved']*100:.1f}%) | "
            f"Sust Lve={bv['sust']['d_leave_pp_mean']:+.2f}pp(P={bv['sust']['p_leave_improved']*100:.1f}%)",
            flush=True,
        )

    return dict(
        label=label,
        n_val_subs=len(set(SUB.tolist())),
        n_val_recs=len(set(REC.tolist())),
        n_valid_h4_epochs=int(len(Y)),
        current_v1_eval=cur_eval,
        forecast_metrics=forecast_metrics,
        risk_metrics=risk_metrics,
        safe_curves=safe_curves,
        sust_curves=sust_curves,
        bootstrap_rec70=boot,
        elapsed_seconds=round(time.monotonic() - t0, 1),
    )


def main() -> None:
    t_all = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cpu_bench = bench_forecaster_cpu_1t()
    print(f"[Phase 2A] Device={device}, CausalDynamicsForecaster(T3) params={cpu_bench['n_params']:,}, CPU 1T={cpu_bench['mean_ms']:.3f} ms (p95={cpu_bench['p95_ms']:.3f} ms)", flush=True)

    tracks = {}
    for tk, lbl in (
        ("sc_tiny", "Sleep-EDF-SC TinySleepNet"),
        ("sc_cbramod", "Sleep-EDF-SC CBraMod"),
        ("isruc_tiny", "ISRUC-S1 TinySleepNet"),
        ("isruc_cbramod", "ISRUC-S1 CBraMod"),
    ):
        tracks[tk] = run_track(tk, lbl, device)

    payload = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=0,
        sleepedf_st_touched=False,
        cpu_bench_1t=cpu_bench,
        elapsed_seconds=round(time.monotonic() - t_all, 1),
        tracks=tracks,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Phase 2A DONE] Saved {OUT_JSON} (total {payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
