"""Phase 3 Step 1: 4-Track V2 Zero-Init Gated Tier 3 Ablation, Calibration & Policy Lock.

Zero-leakage guardrail (test_calls = 0):
- Runs solely on fold0 + fold1 train -> val splits for Sleep-EDF-SC & ISRUC-S1.
- Uses CausalDynamicsForecasterV2 with binary bank_ready flag and confidence-modulated
  LayerScale gated residual Tier 3 memory (policy in {fifo, balanced}).
- Locks _joint Scenario A scoring and train-calibrated operating thresholds & budgeted nightly sim.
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
import torch
import torch.nn.functional as F

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
P1A_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase1a")
P2_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase2")
P3_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase3")
for p in (str(R2_DIR), str(P1A_DIR), str(P2_DIR), str(P3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_m2_eval import eval_probs, recording_spans
from dynamics_core_v2 import (
    CausalDynamicsForecasterV2,
    apply_v1_static_align_guard50,
    build_sliding_window_indices,
    build_tier1_tier2_features,
    build_tier3_dynamics_memory,
    compute_ece,
    compute_multihorizon_targets,
    extract_bank_ready_flag,
)
from step1_gate1a_scenario_a import bootstrap_matched_recall, matched_recall_metrics
from step1_train_eval_3tier_phase2a import (
    eval_risk_bin,
    fit_frozen_emb_lr_gpu,
    fit_markov_baselines,
    fit_scalar_lr_baseline,
    load_fold_track,
    seed_everything,
)


OUT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase3")
CKPT_DIR = OUT_DIR / "ckpts"
OUT_JSON = OUT_DIR / "phase3_ablation_and_policy_results.json"


def prepare_v2_bundle(track: str, fold: int) -> dict:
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

    m3f_tr_raw = build_tier3_dynamics_memory(d["tr_H"], P_tr, d["tr_SWA_REL"], d["tr_REC"], d["tr_ORIG_IDX"], policy="fifo")
    m3f_va_raw = build_tier3_dynamics_memory(d["val_H"], P_va, d["val_SWA_REL"], d["val_REC"], d["val_ORIG_IDX"], policy="fifo")
    m3b_tr_raw = build_tier3_dynamics_memory(d["tr_H"], P_tr, d["tr_SWA_REL"], d["tr_REC"], d["tr_ORIG_IDX"], policy="balanced")
    m3b_va_raw = build_tier3_dynamics_memory(d["val_H"], P_va, d["val_SWA_REL"], d["val_REC"], d["val_ORIG_IDX"], policy="balanced")

    def _zscale(tr_a: np.ndarray, va_a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mu = tr_a.mean(axis=0, keepdims=True).astype(np.float32)
        sd = np.maximum(tr_a.std(axis=0, keepdims=True), 1e-5).astype(np.float32)
        tr_s = np.clip((tr_a - mu) / sd, -10.0, 10.0).astype(np.float32)
        va_s = np.clip((va_a - mu) / sd, -10.0, 10.0).astype(np.float32)
        return tr_s, va_s, mu[0], sd[0]

    t1_tr_s, t1_va_s, t1_mu, t1_sd = _zscale(t1_tr, t1_va)
    t2_tr_s, t2_va_s, t2_mu, t2_sd = _zscale(t2_tr, t2_va)
    m3f_tr_s, m3f_va_s, m3f_mu, m3f_sd = _zscale(m3f_tr_raw, m3f_va_raw)
    m3b_tr_s, m3b_va_s, m3b_mu, m3b_sd = _zscale(m3b_tr_raw, m3b_va_raw)

    br_f_tr = extract_bank_ready_flag(m3f_tr_raw)
    br_f_va = extract_bank_ready_flag(m3f_va_raw)
    br_b_tr = extract_bank_ready_flag(m3b_tr_raw)
    br_b_va = extract_bank_ready_flag(m3b_va_raw)

    sim_f_tr = m3f_tr_raw[:, 22:23].astype(np.float32)
    sim_f_va = m3f_va_raw[:, 22:23].astype(np.float32)
    sim_b_tr = m3b_tr_raw[:, 22:23].astype(np.float32)
    sim_b_va = m3b_va_raw[:, 22:23].astype(np.float32)

    widx_tr, wval_tr = build_sliding_window_indices(d["tr_REC"], d["tr_ORIG_IDX"], L=20)
    widx_va, wval_va = build_sliding_window_indices(d["val_REC"], d["val_ORIG_IDX"], L=20)
    w_risk_tr = np.where((d["tr_Y"] == 2) | (d["tr_Y"] == 3) | (P_tr[:, 3] >= 0.10), 3.0, 1.0).astype(np.float32)

    return dict(
        fold=fold,
        scalers=dict(
            t1_mu=t1_mu, t1_sd=t1_sd,
            t2_mu=t2_mu, t2_sd=t2_sd,
            m3f_mu=m3f_mu, m3f_sd=m3f_sd,
            m3b_mu=m3b_mu, m3b_sd=m3b_sd,
        ),
        tr=dict(
            H=d["tr_H"].astype(np.float16), Y=d["tr_Y"], REC=d["tr_REC"], P_cal=P_tr,
            t1_raw=t1_tr, t2_raw=t2_tr, t1=t1_tr_s, t2=t2_tr_s,
            m3_fifo=m3f_tr_s, m3_bal=m3b_tr_s,
            br_fifo=br_f_tr, br_bal=br_b_tr,
            sim_fifo=sim_f_tr, sim_bal=sim_b_tr,
            widx=widx_tr, wval=wval_tr, w_risk=w_risk_tr, tgt=tgt_tr,
        ),
        va=dict(
            H=d["val_H"].astype(np.float16), Y=d["val_Y"], SUB=d["val_SUB"], REC=d["val_REC"], P_cal=P_va,
            t1_raw=t1_va, t2_raw=t2_va, t1=t1_va_s, t2=t2_va_s,
            m3_fifo=m3f_va_s, m3_bal=m3b_va_s,
            br_fifo=br_f_va, br_bal=br_b_va,
            sim_fifo=sim_f_va, sim_bal=sim_b_va,
            widx=widx_va, wval=wval_va, tgt=tgt_va,
        ),
    )


def train_and_eval_v2(
    bundle: dict,
    tier: str,
    track: str,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 512,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    use_t2 = tier != "T1_LocalSeq"
    use_t3 = tier in ("T3_FIFO32_Gated", "T3_Bal32_Gated")
    sfx = "fifo" if tier == "T3_FIFO32_Gated" else "bal"

    seed_everything(20261118 + bundle["fold"] * 17)
    tr, va = bundle["tr"], bundle["va"]

    def _pad(arr: np.ndarray, dtype) -> torch.Tensor:
        z = np.zeros((1,) + arr.shape[1:], dtype=dtype)
        return torch.from_numpy(np.concatenate([z, arr.astype(dtype, copy=False)], axis=0)).to(device)

    H_tr_pad = _pad(tr["H"], np.float16)
    T1_tr_pad = _pad(tr["t1"], np.float32)
    H_va_pad = _pad(va["H"], np.float16)
    T1_va_pad = _pad(va["t1"], np.float32)

    T2_tr = torch.from_numpy(tr["t2"]).to(device)
    T2_va = torch.from_numpy(va["t2"]).to(device)
    M3_tr = torch.from_numpy(tr[f"m3_{sfx}"]).to(device)
    M3_va = torch.from_numpy(va[f"m3_{sfx}"]).to(device)
    BR_tr = torch.from_numpy(tr[f"br_{sfx}"]).to(device)
    BR_va = torch.from_numpy(va[f"br_{sfx}"]).to(device)
    SM_tr = torch.from_numpy(tr[f"sim_{sfx}"]).to(device)
    SM_va = torch.from_numpy(va[f"sim_{sfx}"]).to(device)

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

    tr_idx_np = np.flatnonzero(tr["tgt"]["valid_h1"])
    model = CausalDynamicsForecasterV2(use_t2=use_t2, use_t3=use_t3).to(device)

    t3_params = [p for n, p in model.named_parameters() if n.startswith(("t3_proj.", "t3_gate_net.", "t3_alpha"))]
    main_params = [p for n, p in model.named_parameters() if not n.startswith(("t3_proj.", "t3_gate_net.", "t3_alpha"))]
    opt = torch.optim.AdamW(
        [
            {"params": main_params, "lr": 2.0e-3, "weight_decay": 2.0e-2},
            {"params": t3_params, "lr": 2.0e-3, "weight_decay": 5.0e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    def _gather(H_pad, T1_pad, widx, wval, T2, M3, BR, SM, idx_t):
        wi = widx[idx_t]
        wv = wval[idx_t]
        h_seq = H_pad[wi]
        x_seq = torch.cat([T1_pad[wi], wv], dim=-1)
        u2 = T2[idx_t] if use_t2 else None
        m3 = M3[idx_t] if use_t3 else None
        br = BR[idx_t] if use_t3 else None
        sm = SM[idx_t] if use_t3 else None
        return h_seq, x_seq, u2, m3, br, sm

    def _infer_all(H_pad, T1_pad, widx, wval, T2, M3, BR, SM, n_tot):
        st_l, rk_l, jt_l, sw_l = [], [], [], []
        for j0 in range(0, n_tot, 1024):
            j_idx = torch.arange(j0, min(n_tot, j0 + 1024), device=device)
            vo = model(*_gather(H_pad, T1_pad, widx, wval, T2, M3, BR, SM, j_idx))
            st_l.append(vo["stage_logits"])
            rk_l.append(vo["risk_logits"])
            jt_l.append(vo["joint_logits"])
            sw_l.append(vo["swa_pred"])
        return torch.cat(st_l), torch.cat(rk_l), torch.cat(jt_l), torch.cat(sw_l)

    best_nll = 1e9
    best_ep = 0
    best_state = None
    best_val_preds = None
    rng = np.random.default_rng(20261118 + bundle["fold"])

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx_np)
        for i0 in range(0, len(perm), batch_size):
            b_idx = torch.from_numpy(perm[i0 : i0 + batch_size]).to(device)
            out = model(*_gather(H_tr_pad, T1_tr_pad, widx_tr, wval_tr, T2_tr, M3_tr, BR_tr, SM_tr, b_idx))

            yf_b = y_fut_tr[b_idx]
            st_losses = [F.cross_entropy(out["stage_logits"][yf_b[:, hi] >= 0, hi, :], yf_b[yf_b[:, hi] >= 0, hi]) for hi in range(3) if (yf_b[:, hi] >= 0).any()]
            loss_stage = sum(st_losses) / max(len(st_losses), 1)

            ry_b = risk_y_tr[b_idx]
            wr_b = w_risk_tr[b_idx]
            m_h2 = vh2_tr[b_idx]
            m_h4 = vh4_tr[b_idx]
            r_bce = F.binary_cross_entropy_with_logits(out["risk_logits"], ry_b, reduction="none")
            r_mask = torch.stack([m_h2, m_h4, m_h2, m_h4], dim=-1).float() * wr_b[:, None]
            loss_risk = (r_bce * r_mask).sum() / torch.clamp(r_mask.sum(), min=1.0)

            jy_b = joint_y_tr[b_idx]
            j_bce = F.binary_cross_entropy_with_logits(out["joint_logits"], jy_b, reduction="none")
            j_mask = m_h4.float()[:, None].expand_as(j_bce)
            loss_joint = (j_bce * j_mask).sum() / torch.clamp(j_mask.sum(), min=1.0)

            sf_b = swa_fut_tr[b_idx]
            swa_ok = (yf_b >= 0).float()
            loss_swa = (F.smooth_l1_loss(out["swa_pred"], sf_b, reduction="none") * swa_ok).sum() / torch.clamp(swa_ok.sum(), min=1.0)

            loss = loss_stage + 3.0 * loss_risk + 2.0 * loss_joint + 0.25 * loss_swa
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            st_v, rk_v, jt_v, sw_v = _infer_all(H_va_pad, T1_va_pad, widx_va, wval_va, T2_va, M3_va, BR_va, SM_va, len(va["Y"]))
            m4 = vh4_va
            ce_v = sum(F.cross_entropy(st_v[m4, hi, :], y_fut_va[m4, hi]) for hi in range(3)) / 3.0
            rk_nll = F.binary_cross_entropy_with_logits(rk_v[m4], risk_y_va[m4])
            jt_nll = F.binary_cross_entropy_with_logits(jt_v[m4], joint_y_va[m4])
            val_nll = float((ce_v + rk_nll + jt_nll).item())
            if val_nll < best_nll:
                best_nll = val_nll
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_preds = dict(
                    stage_probs=torch.softmax(st_v, dim=-1).cpu().numpy(),
                    risk_probs=torch.sigmoid(rk_v).cpu().numpy(),
                    joint_probs=torch.sigmoid(jt_v).cpu().numpy(),
                    swa_pred=sw_v.cpu().numpy(),
                )

    # Restore best state and extract train predictions (for strict train-only threshold calibration)
    model.load_state_dict(best_state, strict=True)
    model.eval()
    with torch.no_grad():
        _, _, jt_t, _ = _infer_all(H_tr_pad, T1_tr_pad, widx_tr, wval_tr, T2_tr, M3_tr, BR_tr, SM_tr, len(tr["Y"]))
        tr_joint_probs = torch.sigmoid(jt_t).cpu().numpy()

    alpha_mean = float(torch.tanh(model.t3_alpha).abs().mean().item()) if use_t3 else 0.0
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            track=track,
            fold=bundle["fold"],
            tier=tier,
            best_ep=best_ep,
            best_val_nll=best_nll,
            alpha_mean=alpha_mean,
            test_calls=0,
            scalers=bundle["scalers"],
            model=best_state,
        ),
        CKPT_DIR / f"{track}_f{bundle['fold']}_{tier}.pt",
    )
    return best_val_preds, dict(joint_probs=tr_joint_probs), dict(best_ep=best_ep, val_nll=best_nll, alpha_mean=alpha_mean)


def eval_threshold_point(score: np.ndarray, thr: float, target_pos: np.ndarray, Y: np.ndarray, r_aro: np.ndarray, r_lve: np.ndarray) -> dict:
    sel = score >= thr
    n_trig = int(sel.sum())
    n_pos = int(target_pos.sum())
    return dict(
        threshold=float(thr),
        n_trig=n_trig,
        recall=float(target_pos[sel].sum() / max(n_pos, 1)),
        precision=float(np.mean(target_pos[sel])) if n_trig else 0.0,
        acr=float(np.mean(r_aro[sel])) if n_trig else 0.0,
        leave_n3_rate=float(np.mean(r_lve[sel])) if n_trig else 0.0,
        non_n3_fp=float(np.mean(Y[sel] != 3)) if n_trig else 0.0,
    )


def eval_budget_nightly_per_fold(
    scores_per_fold: list[tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    budget: int,
    cooldown: int,
) -> dict:
    """Apply fold-specific train-calibrated thresholds to val split and pool across fold0+fold1."""
    tot_trig = 0
    tot_safe = 0
    tot_sust = 0
    tot_aro = 0
    tot_lve = 0
    n_recs = 0
    low5_trigs = []
    low5_aros = []

    for sc, thr, Y, REC, r_aro, r_lve, sust in scores_per_fold:
        safe = ((Y == 3) & (r_aro == 0)).astype(np.int64)
        for a, b in recording_spans(REC):
            n_recs += 1
            is_low5 = 100.0 * float(np.mean(Y[a:b] == 3)) < 5.0
            rem = budget
            last_t = -(10**9)
            r_trig = 0
            r_aro_rec = 0
            for t in range(b - a):
                if rem <= 0:
                    break
                if t - last_t <= cooldown:
                    continue
                if sc[a + t] >= thr:
                    rem -= 1
                    last_t = t
                    r_trig += 1
                    tot_trig += 1
                    tot_safe += int(safe[a + t])
                    tot_sust += int(sust[a + t])
                    tot_aro += int(r_aro[a + t])
                    r_aro_rec += int(r_aro[a + t])
                    tot_lve += int(r_lve[a + t])
            if is_low5:
                low5_trigs.append(r_trig)
                low5_aros.append(r_aro_rec)

    return dict(
        budget=budget,
        cooldown=cooldown,
        n_recs=n_recs,
        triggers_per_night=float(tot_trig / max(n_recs, 1)),
        safe_hits_per_night=float(tot_safe / max(n_recs, 1)),
        sust_hits_per_night=float(tot_sust / max(n_recs, 1)),
        acr=float(tot_aro / max(tot_trig, 1)),
        leave_n3_rate=float(tot_lve / max(tot_trig, 1)),
        n_low5_recs=len(low5_trigs),
        low5_false_triggers_per_night=float(np.mean(low5_trigs)) if low5_trigs else 0.0,
        low5_arousals_per_night=float(np.mean(low5_aros)) if low5_aros else 0.0,
    )


def run_track(track: str, label: str, device: torch.device) -> dict:
    t0 = time.monotonic()
    tiers = ("T1_LocalSeq", "T2_PlusUltradian", "T3_FIFO32_Gated", "T3_Bal32_Gated")
    folds = [prepare_v2_bundle(track, 0), prepare_v2_bundle(track, 1)]

    P_cur = np.concatenate([b["va"]["P_cal"] for b in folds], axis=0)
    Y_cur = np.concatenate([b["va"]["Y"] for b in folds], axis=0)
    cur_eval = eval_probs(P_cur, Y_cur)

    v4_list = [b["va"]["tgt"]["valid_h4"] for b in folds]
    v4 = np.concatenate(v4_list, axis=0)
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

    mk_list = [fit_markov_baselines(b) for b in folds]
    p_persist = np.concatenate([x["persistence"] for x in mk_list], axis=0)[v4]
    p_markov = np.concatenate([x["markov1"] for x in mk_list], axis=0)[v4]

    b4_list = [fit_scalar_lr_baseline(b) for b in folds]
    b4b_list = [fit_frozen_emb_lr_gpu(b, device) for b in folds]
    b4_pred = {k: np.concatenate([x[k] for x in b4_list])[v4] for k in b4_list[0]}
    b4b_pred = {k: np.concatenate([x[k] for x in b4b_list])[v4] for k in b4b_list[0]}

    # Also get train-calibrated thresholds for B2 & B4_ScalarLR per fold
    def _fold_cal70_thr(score_tr: np.ndarray, tgt_tr_bin: np.ndarray, b_tr: dict) -> float:
        m = b_tr["tgt"]["valid_h4"]
        res_m = matched_recall_metrics(
            score_tr[m], tgt_tr_bin[m].astype(np.int64), b_tr["Y"][m],
            b_tr["tgt"]["risk_y"][m, 1].astype(np.int64), b_tr["tgt"]["risk_y"][m, 3].astype(np.int64), 0.70
        )
        return float(res_m["threshold"])

    # Compute B4 on train too for fold-wise threshold calibration
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    b2_thrs_safe, b4_thrs_safe = [], []
    for fi in (0, 1):
        b_tr = folds[fi]["tr"]
        m_tr = b_tr["tgt"]["valid_h4"]
        b2_thrs_safe.append(_fold_cal70_thr(b_tr["P_cal"][:, 3].astype(np.float64), b_tr["tgt"]["joint_y"][:, 0], b_tr))
        X_tr_sc = np.hstack([b_tr["t1_raw"], b_tr["t2_raw"]]).astype(np.float64)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, solver="lbfgs"))
        clf.fit(X_tr_sc[m_tr], b_tr["tgt"]["joint_y"][m_tr, 0].astype(np.int64))
        sc_tr = clf.predict_proba(X_tr_sc)[:, 1]
        b4_thrs_safe.append(_fold_cal70_thr(sc_tr, b_tr["tgt"]["joint_y"][:, 0], b_tr))

    tier_preds = {}
    tier_tr_thrs = {}
    gate_metas = {}
    per_fold_val_joint = {}

    for tier in tiers:
        p0, tr0, m0 = train_and_eval_v2(folds[0], tier, track, device)
        p1, tr1, m1 = train_and_eval_v2(folds[1], tier, track, device)
        tier_preds[tier] = {k: np.concatenate([p0[k], p1[k]], axis=0)[v4] for k in p0}
        gate_metas[tier] = dict(
            f0=m0, f1=m1,
            alpha_mean_avg=float(0.5 * (m0["alpha_mean"] + m1["alpha_mean"])),
        )
        per_fold_val_joint[tier] = (p0["joint_probs"][v4_list[0]], p1["joint_probs"][v4_list[1]])

        thr_safe_0 = _fold_cal70_thr(tr0["joint_probs"][:, 0].astype(np.float64), folds[0]["tr"]["tgt"]["joint_y"][:, 0], folds[0]["tr"])
        thr_safe_1 = _fold_cal70_thr(tr1["joint_probs"][:, 0].astype(np.float64), folds[1]["tr"]["tgt"]["joint_y"][:, 0], folds[1]["tr"])
        thr_sust_0 = _fold_cal70_thr(tr0["joint_probs"][:, 1].astype(np.float64), folds[0]["tr"]["tgt"]["joint_y"][:, 1], folds[0]["tr"])
        thr_sust_1 = _fold_cal70_thr(tr1["joint_probs"][:, 1].astype(np.float64), folds[1]["tr"]["tgt"]["joint_y"][:, 1], folds[1]["tr"])
        tier_tr_thrs[tier] = dict(
            safe_cal70=[thr_safe_0, thr_safe_1],
            sust_cal70=[thr_sust_0, thr_sust_1],
        )

    # 1. Forecasting metrics
    forecast_metrics = {}
    for bname, arr_p in (("Persistence", p_persist), ("Markov1", p_markov)):
        forecast_metrics[bname] = {f"h{h}": dict(ce=ev["ce"], acc=ev["accuracy"], mf1=ev["macro_f1"]) for hi, h in enumerate((1, 2, 4)) for ev in [eval_probs(arr_p[:, hi, :], y_fut[:, hi])]}

    for tier in tiers:
        sp = tier_preds[tier]["stage_probs"]
        sw = tier_preds[tier]["swa_pred"]
        forecast_metrics[tier] = {}
        for hi, h in enumerate((1, 2, 4)):
            ev = eval_probs(sp[:, hi, :], y_fut[:, hi])
            mae = float(np.mean(np.abs(sw[:, hi] - swa_fut[:, hi])))
            ece_top1 = compute_ece(y_fut[:, hi], sp[:, hi, :])
            forecast_metrics[tier][f"h{h}"] = dict(ce=ev["ce"], acc=ev["accuracy"], mf1=ev["macro_f1"], ece_top1=ece_top1, swa_mae=mae)

    # 2. Risk & Joint AUROC / Brier / 10-bin ECE on pred_N3 >= 0.50 & true_N3
    m_pred_n3 = P_cal[:, 3] >= 0.50
    m_true_n3 = Y == 3

    def _rk_ece(yt, yp, mask):
        d_m = eval_risk_bin(yt[mask], yp[mask])
        d_m["ece10"] = compute_ece(yt[mask], yp[mask])
        return d_m

    risk_metrics = {}
    for sname, msk in (("pred_n3_ge_050", m_pred_n3), ("true_n3", m_true_n3)):
        risk_metrics[sname] = dict(
            B4_ScalarLR=dict(aroH4=_rk_ece(r_aro4, b4_pred["r_aro4"], msk), lveH4=_rk_ece(r_lve4, b4_pred["r_lve4"], msk)),
            B4b_EmbLR=dict(aroH4=_rk_ece(r_aro4, b4b_pred["r_aro4"], msk), lveH4=_rk_ece(r_lve4, b4b_pred["r_lve4"], msk)),
        )
        for tier in tiers:
            rp = tier_preds[tier]["risk_probs"]
            risk_metrics[sname][tier] = dict(
                aroH4=_rk_ece(r_aro4, rp[:, 1], msk),
                lveH4=_rk_ece(r_lve4, rp[:, 3], msk),
            )
    joint_calib = {
        tier: dict(
            safe_n3_ece10=compute_ece(safe_n3, tier_preds[tier]["joint_probs"][:, 0]),
            sust_n3_ece10=compute_ece(sust_n3, tier_preds[tier]["joint_probs"][:, 1]),
            safe_n3_brier=float(np.mean((tier_preds[tier]["joint_probs"][:, 0] - safe_n3) ** 2)),
            sust_n3_brier=float(np.mean((tier_preds[tier]["joint_probs"][:, 1] - sust_n3) ** 2)),
        )
        for tier in tiers
    }

    # 3. Scenario A curves (primary _joint + reference _hybrid)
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
        scores_safe[f"{tier}_joint"] = jp[:, 0].astype(np.float64)
        scores_sust[f"{tier}_joint"] = jp[:, 1].astype(np.float64)
        scores_safe[f"{tier}_hybrid"] = (0.5 * P_cal[:, 3] * (1.0 - rp[:, 1]) + 0.5 * jp[:, 0]).astype(np.float64)
        scores_sust[f"{tier}_hybrid"] = (0.5 * P_cal[:, 3] * (1.0 - rp[:, 3]) + 0.5 * jp[:, 1]).astype(np.float64)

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

    # Bootstrap on primary _joint score at Recall=70%
    boot = {
        f"T3Bal_vs_{ref_name}": dict(
            safe=bootstrap_matched_recall(scores_safe[ref_key], scores_safe["T3_Bal32_Gated_joint"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
            sust=bootstrap_matched_recall(scores_sust[ref_key], scores_sust["T3_Bal32_Gated_joint"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
        )
        for ref_name, ref_key in (
            ("B2", "B2_ConfSweep"),
            ("B4", "B4_ScalarLR"),
            ("B4b", "B4b_EmbLR"),
            ("T1", "T1_LocalSeq_joint"),
            ("T2", "T2_PlusUltradian_joint"),
            ("T3FIFO", "T3_FIFO32_Gated_joint"),
        )
    }

    # 4. Fixed probability threshold sweep + train-calibrated threshold check
    t3j_safe = scores_safe["T3_Bal32_Gated_joint"]
    t3j_sust = scores_sust["T3_Bal32_Gated_joint"]
    fixed_thr_check = dict(
        safe={f"q{int(q*100)}": eval_threshold_point(t3j_safe, q, safe_n3, Y, r_aro4, r_lve4) for q in (0.40, 0.50, 0.60, 0.70)},
        sust={f"q{int(q*100)}": eval_threshold_point(t3j_sust, q, sust_n3, Y, r_aro4, r_lve4) for q in (0.40, 0.50, 0.60, 0.70)},
        train_cal70_mean_thr=dict(
            safe=float(np.mean(tier_tr_thrs["T3_Bal32_Gated"]["safe_cal70"])),
            sust=float(np.mean(tier_tr_thrs["T3_Bal32_Gated"]["sust_cal70"])),
        ),
    )

    # 5. Budgeted nightly simulation using fold-specific train-calibrated thresholds
    def _pack_folds(sc_pair, thrs):
        out_f = []
        for fi in (0, 1):
            m = v4_list[fi]
            b_va = folds[fi]["va"]
            out_f.append((
                sc_pair[fi], thrs[fi], b_va["Y"][m], b_va["REC"][m],
                b_va["tgt"]["risk_y"][m, 1].astype(np.int64),
                b_va["tgt"]["risk_y"][m, 3].astype(np.int64),
                b_va["tgt"]["joint_y"][m, 1].astype(np.int64),
            ))
        return out_f

    b2_f = (folds[0]["va"]["P_cal"][v4_list[0], 3], folds[1]["va"]["P_cal"][v4_list[1], 3])
    b4_f = (b4_list[0]["safe_score"][v4_list[0]], b4_list[1]["safe_score"][v4_list[1]])
    t3_safe_f = (per_fold_val_joint["T3_Bal32_Gated"][0][:, 0], per_fold_val_joint["T3_Bal32_Gated"][1][:, 0])
    t3_sust_f = (per_fold_val_joint["T3_Bal32_Gated"][0][:, 1], per_fold_val_joint["T3_Bal32_Gated"][1][:, 1])

    budget_sims = {}
    for B0 in (20, 40):
        for cd in (0, 1, 2):
            key = f"B{B0}_cd{cd}"
            budget_sims[key] = dict(
                B2_naive_p050=eval_budget_nightly_per_fold(_pack_folds(b2_f, [0.50, 0.50]), B0, cd),
                B2_cal70=eval_budget_nightly_per_fold(_pack_folds(b2_f, b2_thrs_safe), B0, cd),
                B4_ScalarLR_cal70=eval_budget_nightly_per_fold(_pack_folds(b4_f, b4_thrs_safe), B0, cd),
                T3_Bal32_Safe_cal70=eval_budget_nightly_per_fold(_pack_folds(t3_safe_f, tier_tr_thrs["T3_Bal32_Gated"]["safe_cal70"]), B0, cd),
                T3_Bal32_Sust_cal70=eval_budget_nightly_per_fold(_pack_folds(t3_sust_f, tier_tr_thrs["T3_Bal32_Gated"]["sust_cal70"]), B0, cd),
            )

    print(f"\n=== [{label}] V2 Gated Phase 3 (t={time.monotonic()-t0:.1f}s) ===", flush=True)
    for tier in tiers:
        fm = forecast_metrics[tier]
        rk = risk_metrics["pred_n3_ge_050"][tier]
        sa = safe_curves[f"{tier}_joint"]["rec_70"]["acr"] * 100.0
        su = sust_curves[f"{tier}_joint"]["rec_70"]["leave_n3_rate"] * 100.0
        print(
            f"  {tier:18s} (alpha={gate_metas[tier]['alpha_mean_avg']:.3f}): "
            f"h1/h4_CE={fm['h1']['ce']:.4f}/{fm['h4']['ce']:.4f} | "
            f"lveAUROC={rk['lveH4']['auroc']:.3f}(ECE={rk['lveH4']['ece10']:.3f}) | "
            f"R70_joint SafeACR={sa:5.2f}% SustLve={su:5.2f}%",
            flush=True,
        )
    print(
        f"  Baselines R70: B2={safe_curves['B2_ConfSweep']['rec_70']['acr']*100:.2f}%/{sust_curves['B2_ConfSweep']['rec_70']['leave_n3_rate']*100:.2f}% | "
        f"B4={safe_curves['B4_ScalarLR']['rec_70']['acr']*100:.2f}%/{sust_curves['B4_ScalarLR']['rec_70']['leave_n3_rate']*100:.2f}% | "
        f"B4b={safe_curves['B4b_EmbLR']['rec_70']['acr']*100:.2f}%/{sust_curves['B4b_EmbLR']['rec_70']['leave_n3_rate']*100:.2f}%",
        flush=True,
    )
    for bk, bv in boot.items():
        print(
            f"  [Boot {bk:16s}] SafeACR={bv['safe']['d_acr_pp_mean']:+.2f}pp(P={bv['safe']['p_acr_improved']*100:.1f}%) | "
            f"SustLve={bv['sust']['d_leave_pp_mean']:+.2f}pp(P={bv['sust']['p_leave_improved']*100:.1f}%)",
            flush=True,
        )
    b40 = budget_sims["B40_cd1"]
    print(
        f"  [Nightly B40 cd=1]: B2_p50 trig={b40['B2_naive_p050']['triggers_per_night']:.1f} low5FP={b40['B2_naive_p050']['low5_false_triggers_per_night']:.2f} | "
        f"B4 trig={b40['B4_ScalarLR_cal70']['triggers_per_night']:.1f} safe/n={b40['B4_ScalarLR_cal70']['safe_hits_per_night']:.1f} low5FP={b40['B4_ScalarLR_cal70']['low5_false_triggers_per_night']:.2f} | "
        f"T3_Safe trig={b40['T3_Bal32_Safe_cal70']['triggers_per_night']:.1f} safe/n={b40['T3_Bal32_Safe_cal70']['safe_hits_per_night']:.1f} ACR={b40['T3_Bal32_Safe_cal70']['acr']*100:.2f}% low5FP={b40['T3_Bal32_Safe_cal70']['low5_false_triggers_per_night']:.2f}",
        flush=True,
    )

    return dict(
        label=label,
        n_val_subs=len(set(SUB.tolist())),
        n_val_recs=len(set(REC.tolist())),
        n_valid_h4_epochs=int(len(Y)),
        current_v1_eval=cur_eval,
        gate_metas=gate_metas,
        forecast_metrics=forecast_metrics,
        risk_metrics=risk_metrics,
        joint_calibration=joint_calib,
        safe_curves=safe_curves,
        sust_curves=sust_curves,
        bootstrap_rec70=boot,
        fixed_threshold_check=fixed_thr_check,
        train_calibrated_thresholds=dict(b2_safe_cal70=b2_thrs_safe, b4_safe_cal70=b4_thrs_safe, **tier_tr_thrs),
        budgeted_nightly_sim=budget_sims,
        elapsed_seconds=round(time.monotonic() - t0, 1),
    )


def main() -> None:
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m_v2 = CausalDynamicsForecasterV2(use_t2=True, use_t3=True)
    n_params = sum(p.numel() for p in m_v2.parameters())
    print(f"[Phase 3 Step 1] Device={device}, CausalDynamicsForecasterV2(T3) params={n_params:,}", flush=True)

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
        v2_params=n_params,
        elapsed_seconds=round(time.monotonic() - t_all, 1),
        tracks=tracks,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Phase 3 Step 1 DONE] Saved {OUT_JSON} (total {payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
