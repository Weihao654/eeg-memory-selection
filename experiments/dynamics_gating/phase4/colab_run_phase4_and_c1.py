"""Colab A100 Phase 4 (One-Shot 5-Fold + Zero-Shot ST Seal) + C1 (3-Seed + 4-Arch Benchmarks).

Strictly executes locked Phase 3 specification (`phase3_locked_config.json`) with ZERO
hyperparameter retuning on held-out test folds or Sleep-EDF-ST.
All outputs and SHA-256 receipts are written directly to Google Drive (`--drive-dir`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

from colab_phase4_utils import (
    apply_v1_static_align_guard50,
    boot_diff_fast,
    bootstrap_matched_recall,
    build_sliding_window_indices,
    build_tier1_tier2_features,
    build_tier3_dynamics_memory,
    causal_logit_center_logits,
    compute_ece,
    compute_multihorizon_targets,
    eval_budget_nightly,
    eval_probs,
    eval_risk_bin,
    extract_bank_ready_flag,
    fit_markov_matrices,
    fit_semimarkov_table,
    matched_recall_metrics,
    recording_spans,
    score_semimarkov,
    seed_everything,
    sha256_file,
    softmax_np,
)
from colab_sequence_heads import build_sequence_head


TIERS = ("T1_LocalSeq", "T2_PlusUltradian", "T3_FIFO32_Gated", "T3_Bal32_Gated")
TRACKS = ("isruc_tiny", "isruc_cbramod", "sc_tiny", "sc_cbramod")
SEEDS = (20261118, 20261119, 20261120)
ARCHS = ("CausalGRU", "CausalTCN", "CausalTransformer", "CausalSSM")


def _load_raw_fold(cache_dir: Path, track: str, fold: int) -> dict[str, np.ndarray]:
    if track in ("sc_tiny", "isruc_tiny"):
        d = np.load(cache_dir / f"{track}_f{fold}.npz", allow_pickle=False)
        return {k: d[k] for k in d.files}
    cohort = "sc" if track.startswith("sc_") else "isruc"
    ref = np.load(cache_dir / f"{cohort}_tiny_f{fold}.npz", allow_pickle=False)
    cb = np.load(cache_dir / f"{track}_f{fold}.npz", allow_pickle=False)
    out = {k: ref[k] for k in ref.files}
    for k in cb.files:
        out[k] = cb[k]
    return out


def _zscale_3(tr_a: np.ndarray, va_a: np.ndarray, te_a: np.ndarray):
    mu = tr_a.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(tr_a.std(axis=0, keepdims=True), 1e-5).astype(np.float32)
    tr_s = np.clip((tr_a - mu) / sd, -10.0, 10.0).astype(np.float32)
    va_s = np.clip((va_a - mu) / sd, -10.0, 10.0).astype(np.float32)
    te_s = np.clip((te_a - mu) / sd, -10.0, 10.0).astype(np.float32)
    return tr_s, va_s, te_s, mu[0], sd[0]


def prepare_and_save_bundle(cache_dir: Path, prep_dir: Path, track: str, fold: int) -> Path:
    out_p = prep_dir / f"{track}_f{fold}_prep.npz"
    if out_p.exists():
        return out_p

    d = _load_raw_fold(cache_dir, track, fold)
    mu_tr, pi_tr = d["mu_train"], d["pi_train"]
    assert set(d["tr_SUB"].tolist()).isdisjoint(set(d["val_SUB"].tolist()))
    assert set(d["val_SUB"].tolist()).isdisjoint(set(d["test_SUB"].tolist()))
    assert set(d["tr_SUB"].tolist()).isdisjoint(set(d["test_SUB"].tolist()))

    pack = dict(mu_train=mu_tr, pi_train=pi_tr)
    raw_t1, raw_t2, raw_m3f, raw_m3b = {}, {}, {}, {}
    for sp in ("tr", "val", "test"):
        Z_cal, P_cal = apply_v1_static_align_guard50(d[f"{sp}_Z2B"], d[f"{sp}_REC"], mu_tr, pi_tr)
        tgt = compute_multihorizon_targets(d[f"{sp}_Y"], d[f"{sp}_SWA_REL"], d[f"{sp}_REC"], d[f"{sp}_ORIG_IDX"])
        t1, t2, bout = build_tier1_tier2_features(Z_cal, P_cal, d[f"{sp}_SWA_REL"], d[f"{sp}_SWA_ABS"], d[f"{sp}_HF_REL"], d[f"{sp}_REC"], d[f"{sp}_ORIG_IDX"])
        m3f = build_tier3_dynamics_memory(d[f"{sp}_H"], P_cal, d[f"{sp}_SWA_REL"], d[f"{sp}_REC"], d[f"{sp}_ORIG_IDX"], policy="fifo")
        m3b = build_tier3_dynamics_memory(d[f"{sp}_H"], P_cal, d[f"{sp}_SWA_REL"], d[f"{sp}_REC"], d[f"{sp}_ORIG_IDX"], policy="balanced")
        widx, wval = build_sliding_window_indices(d[f"{sp}_REC"], d[f"{sp}_ORIG_IDX"], L=20)

        raw_t1[sp], raw_t2[sp], raw_m3f[sp], raw_m3b[sp] = t1, t2, m3f, m3b
        pack[f"{sp}_P2B"] = softmax_np(d[f"{sp}_Z2B"].astype(np.float64)).astype(np.float32)
        pack[f"{sp}_PCLC"] = softmax_np(causal_logit_center_logits(d[f"{sp}_Z2B"], d[f"{sp}_REC"], beta=0.20)).astype(np.float32)
        pack[f"{sp}_Pcal"] = P_cal
        pack[f"{sp}_Y"] = d[f"{sp}_Y"]
        pack[f"{sp}_SUB"] = d[f"{sp}_SUB"]
        pack[f"{sp}_REC"] = d[f"{sp}_REC"]
        pack[f"{sp}_SWA_REL"] = d[f"{sp}_SWA_REL"]
        pack[f"{sp}_bout"] = bout
        pack[f"{sp}_widx"] = widx
        pack[f"{sp}_wval"] = wval
        pack[f"{sp}_br_fifo"] = extract_bank_ready_flag(m3f)
        pack[f"{sp}_br_bal"] = extract_bank_ready_flag(m3b)
        pack[f"{sp}_sim_fifo"] = m3f[:, 22:23].astype(np.float32)
        pack[f"{sp}_sim_bal"] = m3b[:, 22:23].astype(np.float32)
        for tk, tv in tgt.items():
            pack[f"{sp}_{tk}"] = tv
        if sp == "tr":
            pack["tr_w_risk"] = np.where((d["tr_Y"] == 2) | (d["tr_Y"] == 3) | (P_cal[:, 3] >= 0.10), 3.0, 1.0).astype(np.float32)
            pack["tr_t1_raw"] = t1
            pack["tr_t2_raw"] = t2
        if sp == "test":
            pack["test_t1_raw"] = t1
            pack["test_t2_raw"] = t2

    t1_tr, t1_va, t1_te, t1_mu, t1_sd = _zscale_3(raw_t1["tr"], raw_t1["val"], raw_t1["test"])
    t2_tr, t2_va, t2_te, t2_mu, t2_sd = _zscale_3(raw_t2["tr"], raw_t2["val"], raw_t2["test"])
    mf_tr, mf_va, mf_te, mf_mu, mf_sd = _zscale_3(raw_m3f["tr"], raw_m3f["val"], raw_m3f["test"])
    mb_tr, mb_va, mb_te, mb_mu, mb_sd = _zscale_3(raw_m3b["tr"], raw_m3b["val"], raw_m3b["test"])

    for sp, a1, a2, af, ab in (("tr", t1_tr, t2_tr, mf_tr, mb_tr), ("val", t1_va, t2_va, mf_va, mb_va), ("test", t1_te, t2_te, mf_te, mb_te)):
        pack[f"{sp}_t1"] = a1
        pack[f"{sp}_t2"] = a2
        pack[f"{sp}_m3_fifo"] = af
        pack[f"{sp}_m3_bal"] = ab

    for k, v in (
        ("t1_mu", t1_mu), ("t1_sd", t1_sd),
        ("t2_mu", t2_mu), ("t2_sd", t2_sd),
        ("m3f_mu", mf_mu), ("m3f_sd", mf_sd),
        ("m3b_mu", mb_mu), ("m3b_sd", mb_sd),
    ):
        pack[f"sc_{k}"] = v

    np.savez(out_p, **pack)
    return out_p


def train_single_forecaster(
    cache_dir: Path,
    prep_dir: Path,
    track: str,
    fold: int,
    tier: str,
    arch: str,
    seed: int,
    device: torch.device,
    st_bundle: dict | None = None,
    save_ckpt_path: Path | None = None,
    extra_ckpt: dict | None = None,
) -> dict:
    """Train one (track, fold, tier, arch, seed) forecaster on train, early-stop on val, infer one-shot on test (+ optional ST)."""
    seed_everything(seed + fold * 17)
    d_raw = _load_raw_fold(cache_dir, track, fold)
    dp = np.load(prep_dir / f"{track}_f{fold}_prep.npz", allow_pickle=False)

    use_t2 = tier != "T1_LocalSeq"
    use_t3 = tier in ("T3_FIFO32_Gated", "T3_Bal32_Gated")
    sfx = "fifo" if tier == "T3_FIFO32_Gated" else "bal"

    def _pad(arr: np.ndarray, dtype) -> torch.Tensor:
        z = np.zeros((1,) + arr.shape[1:], dtype=dtype)
        return torch.from_numpy(np.concatenate([z, arr.astype(dtype, copy=False)], axis=0)).to(device)

    H_tr_pad = _pad(d_raw["tr_H"], np.float16)
    H_va_pad = _pad(d_raw["val_H"], np.float16)
    H_te_pad = _pad(d_raw["test_H"], np.float16)
    T1_tr_pad = _pad(dp["tr_t1"], np.float32)
    T1_va_pad = _pad(dp["val_t1"], np.float32)
    T1_te_pad = _pad(dp["test_t1"], np.float32)

    T2_tr, T2_va, T2_te = torch.from_numpy(dp["tr_t2"]).to(device), torch.from_numpy(dp["val_t2"]).to(device), torch.from_numpy(dp["test_t2"]).to(device)
    M3_tr, M3_va, M3_te = torch.from_numpy(dp[f"tr_m3_{sfx}"]).to(device), torch.from_numpy(dp[f"val_m3_{sfx}"]).to(device), torch.from_numpy(dp[f"test_m3_{sfx}"]).to(device)
    BR_tr, BR_va, BR_te = torch.from_numpy(dp[f"tr_br_{sfx}"]).to(device), torch.from_numpy(dp[f"val_br_{sfx}"]).to(device), torch.from_numpy(dp[f"test_br_{sfx}"]).to(device)
    SM_tr, SM_va, SM_te = torch.from_numpy(dp[f"tr_sim_{sfx}"]).to(device), torch.from_numpy(dp[f"val_sim_{sfx}"]).to(device), torch.from_numpy(dp[f"test_sim_{sfx}"]).to(device)

    widx_tr, wval_tr = torch.from_numpy(dp["tr_widx"]).to(device), torch.from_numpy(dp["tr_wval"]).unsqueeze(-1).to(device)
    widx_va, wval_va = torch.from_numpy(dp["val_widx"]).to(device), torch.from_numpy(dp["val_wval"]).unsqueeze(-1).to(device)
    widx_te, wval_te = torch.from_numpy(dp["test_widx"]).to(device), torch.from_numpy(dp["test_wval"]).unsqueeze(-1).to(device)

    yf_tr = torch.from_numpy(dp["tr_y_fut"]).to(device)
    sf_tr = torch.from_numpy(dp["tr_swa_fut"]).to(device)
    ry_tr = torch.from_numpy(dp["tr_risk_y"]).to(device)
    jy_tr = torch.from_numpy(dp["tr_joint_y"]).to(device)
    wr_tr = torch.from_numpy(dp["tr_w_risk"]).to(device)
    vh2_tr = torch.from_numpy(dp["tr_valid_h2"]).to(device)
    vh4_tr = torch.from_numpy(dp["tr_valid_h4"]).to(device)

    yf_va = torch.from_numpy(dp["val_y_fut"]).to(device)
    ry_va = torch.from_numpy(dp["val_risk_y"]).to(device)
    jy_va = torch.from_numpy(dp["val_joint_y"]).to(device)
    vh4_va = torch.from_numpy(dp["val_valid_h4"]).to(device)

    tr_idx_np = np.flatnonzero(dp["tr_valid_h1"])
    model = build_sequence_head(arch, use_t2=use_t2, use_t3=use_t3).to(device)
    t3_params = [p for n, p in model.named_parameters() if n.startswith(("t3_proj.", "t3_gate_net.", "t3_alpha"))]
    main_params = [p for n, p in model.named_parameters() if not n.startswith(("t3_proj.", "t3_gate_net.", "t3_alpha"))]
    opt = torch.optim.AdamW([{"params": main_params, "lr": 2.0e-3, "weight_decay": 2.0e-2}, {"params": t3_params, "lr": 2.0e-3, "weight_decay": 5.0e-2}])
    epochs, batch_size = 20, 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    def _gather(H_pad, T1_pad, widx, wval, T2, M3, BR, SM, idx_t):
        wi, wv = widx[idx_t], wval[idx_t]
        return H_pad[wi], torch.cat([T1_pad[wi], wv], dim=-1), (T2[idx_t] if use_t2 else None), (M3[idx_t] if use_t3 else None), (BR[idx_t] if use_t3 else None), (SM[idx_t] if use_t3 else None)

    def _infer(H_pad, T1_pad, widx, wval, T2, M3, BR, SM, n_tot):
        st_l, rk_l, jt_l, sw_l = [], [], [], []
        for j0 in range(0, n_tot, 1024):
            j_idx = torch.arange(j0, min(n_tot, j0 + 1024), device=device)
            vo = model(*_gather(H_pad, T1_pad, widx, wval, T2, M3, BR, SM, j_idx))
            st_l.append(vo["stage_logits"]); rk_l.append(vo["risk_logits"]); jt_l.append(vo["joint_logits"]); sw_l.append(vo["swa_pred"])
        return torch.cat(st_l), torch.cat(rk_l), torch.cat(jt_l), torch.cat(sw_l)

    best_nll, best_ep, best_state = 1e9, 0, None
    rng = np.random.default_rng(seed + fold)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx_np)
        for i0 in range(0, len(perm), batch_size):
            b_idx = torch.from_numpy(perm[i0 : i0 + batch_size]).to(device)
            out = model(*_gather(H_tr_pad, T1_tr_pad, widx_tr, wval_tr, T2_tr, M3_tr, BR_tr, SM_tr, b_idx))
            yf_b = yf_tr[b_idx]
            st_l = [F.cross_entropy(out["stage_logits"][yf_b[:, hi] >= 0, hi, :], yf_b[yf_b[:, hi] >= 0, hi]) for hi in range(3) if (yf_b[:, hi] >= 0).any()]
            loss_stage = sum(st_l) / max(len(st_l), 1)

            r_bce = F.binary_cross_entropy_with_logits(out["risk_logits"], ry_tr[b_idx], reduction="none")
            r_msk = torch.stack([vh2_tr[b_idx], vh4_tr[b_idx], vh2_tr[b_idx], vh4_tr[b_idx]], dim=-1).float() * wr_tr[b_idx][:, None]
            loss_risk = (r_bce * r_msk).sum() / torch.clamp(r_msk.sum(), min=1.0)

            j_bce = F.binary_cross_entropy_with_logits(out["joint_logits"], jy_tr[b_idx], reduction="none")
            j_msk = vh4_tr[b_idx].float()[:, None].expand_as(j_bce)
            loss_joint = (j_bce * j_msk).sum() / torch.clamp(j_msk.sum(), min=1.0)

            swa_ok = (yf_b >= 0).float()
            loss_swa = (F.smooth_l1_loss(out["swa_pred"], sf_tr[b_idx], reduction="none") * swa_ok).sum() / torch.clamp(swa_ok.sum(), min=1.0)

            loss = loss_stage + 3.0 * loss_risk + 2.0 * loss_joint + 0.25 * loss_swa
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            st_v, rk_v, jt_v, _ = _infer(H_va_pad, T1_va_pad, widx_va, wval_va, T2_va, M3_va, BR_va, SM_va, len(dp["val_Y"]))
            m4 = vh4_va
            val_nll = float((
                sum(F.cross_entropy(st_v[m4, hi, :], yf_va[m4, hi]) for hi in range(3)) / 3.0
                + F.binary_cross_entropy_with_logits(rk_v[m4], ry_va[m4])
                + F.binary_cross_entropy_with_logits(jt_v[m4], jy_va[m4])
            ).item())
            if val_nll < best_nll:
                best_nll, best_ep = val_nll, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state, strict=True)
    model.eval()
    with torch.no_grad():
        _, _, jt_tr, _ = _infer(H_tr_pad, T1_tr_pad, widx_tr, wval_tr, T2_tr, M3_tr, BR_tr, SM_tr, len(dp["tr_Y"]))
        tr_joint = torch.sigmoid(jt_tr).cpu().numpy()
        st_te, rk_te, jt_te, sw_te = _infer(H_te_pad, T1_te_pad, widx_te, wval_te, T2_te, M3_te, BR_te, SM_te, len(dp["test_Y"]))
        test_preds = dict(
            stage_probs=torch.softmax(st_te, dim=-1).cpu().numpy(),
            risk_probs=torch.sigmoid(rk_te).cpu().numpy(),
            joint_probs=torch.sigmoid(jt_te).cpu().numpy(),
            swa_pred=sw_te.cpu().numpy(),
        )
        st_preds = None
        if st_bundle is not None:
            H_st_pad = _pad(st_bundle["H"], np.float16)
            T1_st_pad = _pad(st_bundle["t1"], np.float32)
            T2_st = torch.from_numpy(st_bundle["t2"]).to(device)
            M3_st = torch.from_numpy(st_bundle[f"m3_{sfx}"]).to(device)
            BR_st = torch.from_numpy(st_bundle[f"br_{sfx}"]).to(device)
            SM_st = torch.from_numpy(st_bundle[f"sim_{sfx}"]).to(device)
            widx_st, wval_st = torch.from_numpy(st_bundle["widx"]).to(device), torch.from_numpy(st_bundle["wval"]).unsqueeze(-1).to(device)
            s_st, r_st, j_st, w_st = _infer(H_st_pad, T1_st_pad, widx_st, wval_st, T2_st, M3_st, BR_st, SM_st, len(st_bundle["Y"]))
            st_preds = dict(
                stage_probs=torch.softmax(s_st, dim=-1).cpu().numpy(),
                risk_probs=torch.sigmoid(r_st).cpu().numpy(),
                joint_probs=torch.sigmoid(j_st).cpu().numpy(),
                swa_pred=w_st.cpu().numpy(),
            )

    # Train-calibrated 70%-recall thresholds on tr_joint
    m4_tr = dp["tr_valid_h4"]
    thr_safe = matched_recall_metrics(tr_joint[m4_tr, 0], dp["tr_joint_y"][m4_tr, 0].astype(np.int64), dp["tr_Y"][m4_tr], dp["tr_risk_y"][m4_tr, 1].astype(np.int64), dp["tr_risk_y"][m4_tr, 3].astype(np.int64), 0.70)["threshold"]
    thr_sust = matched_recall_metrics(tr_joint[m4_tr, 1], dp["tr_joint_y"][m4_tr, 1].astype(np.int64), dp["tr_Y"][m4_tr], dp["tr_risk_y"][m4_tr, 1].astype(np.int64), dp["tr_risk_y"][m4_tr, 3].astype(np.int64), 0.70)["threshold"]

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        scalers = {k[3:]: dp[k] for k in dp.files if k.startswith("sc_")}
        ckpt_payload = dict(
            track=track, fold=fold, tier=tier, arch=arch, seed=seed, best_ep=best_ep, best_val_nll=best_nll,
            mu_train=dp["mu_train"], pi_train=dp["pi_train"], scalers=scalers,
            cal70_thr_safe=thr_safe, cal70_thr_sust=thr_sust,
            model=best_state,
        )
        if extra_ckpt:
            ckpt_payload.update(extra_ckpt)
        torch.save(ckpt_payload, save_ckpt_path)

    res_out = dict(
        track=track, fold=fold, tier=tier, arch=arch, seed=seed, best_ep=best_ep, val_nll=best_nll,
        alpha_mean=float(torch.tanh(model.t3_alpha).abs().mean().item()) if use_t3 else 0.0,
        thr_safe=float(thr_safe), thr_sust=float(thr_sust),
        test_preds=test_preds, st_preds=st_preds,
    )
    del model, opt, sched, H_tr_pad, H_va_pad, H_te_pad, T1_tr_pad, T1_va_pad, T1_te_pad
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res_out


def prepare_st_fold_bundle(st_d: dict, prep_p: Path, kind_key: str, fold: int) -> dict:
    """Apply fold's exact train calibration & scalers to Sleep-EDF-ST for zero-shot evaluation."""
    dp = np.load(prep_p, allow_pickle=False)
    mu_tr, pi_tr = dp["mu_train"], dp["pi_train"]
    H = st_d[f"{kind_key}_f{fold}_H"]
    Z2B = st_d[f"{kind_key}_f{fold}_Z2B"]
    Y, REC, ORIG = st_d["Y"], st_d["REC"], st_d["ORIG_IDX"]
    SWA_REL, SWA_ABS, HF_REL = st_d["SWA_REL"], st_d["SWA_ABS"], st_d["HF_REL"]

    Z_cal, P_cal = apply_v1_static_align_guard50(Z2B, REC, mu_tr, pi_tr)
    P_2b = softmax_np(Z2B.astype(np.float64)).astype(np.float32)
    P_clc = softmax_np(causal_logit_center_logits(Z2B, REC, beta=0.20)).astype(np.float32)

    t1, t2, bout = build_tier1_tier2_features(Z_cal, P_cal, SWA_REL, SWA_ABS, HF_REL, REC, ORIG)
    m3f = build_tier3_dynamics_memory(H, P_cal, SWA_REL, REC, ORIG, policy="fifo")
    m3b = build_tier3_dynamics_memory(H, P_cal, SWA_REL, REC, ORIG, policy="balanced")
    widx, wval = build_sliding_window_indices(REC, ORIG, L=20)

    def _apply_sc(arr, prefix):
        return np.clip((arr - dp[f"sc_{prefix}_mu"]) / dp[f"sc_{prefix}_sd"], -10.0, 10.0).astype(np.float32)

    return dict(
        H=H, Y=Y, SUB=st_d["SUB"], REC=REC, ORIG=ORIG, SWA_REL=SWA_REL,
        P_2b=P_2b, P_clc=P_clc, P_cal=P_cal, bout=bout,
        t1_raw=t1, t2_raw=t2,
        t1=_apply_sc(t1, "t1"), t2=_apply_sc(t2, "t2"),
        m3_fifo=_apply_sc(m3f, "m3f"), m3_bal=_apply_sc(m3b, "m3b"),
        br_fifo=extract_bank_ready_flag(m3f), br_bal=extract_bank_ready_flag(m3b),
        sim_fifo=m3f[:, 22:23].astype(np.float32), sim_bal=m3b[:, 22:23].astype(np.float32),
        widx=widx, wval=wval,
    )


def fit_fold_baselines(dp, st_bundle: dict | None = None) -> dict:
    """Fit Persistence, Markov1, B3_SemiMarkov, B4_ScalarLR, B4b_EmbLR strictly on fold train."""
    tr_Y, tr_yf = dp["tr_Y"], dp["tr_y_fut"]
    T_mats = fit_markov_matrices(tr_Y, tr_yf)
    te_P = dp["test_Pcal"].astype(np.float64)
    p_persist = np.stack([te_P, te_P, te_P], axis=1).astype(np.float32)
    p_markov = np.stack([(te_P @ T).astype(np.float32) for T in T_mats], axis=1)

    m4_tr = dp["tr_valid_h4"]
    orig_tr = dp["tr_ORIG_IDX"] if "tr_ORIG_IDX" in dp else np.arange(len(tr_Y))
    sm_safe = fit_semimarkov_table(tr_Y, dp["tr_REC"], orig_tr, m4_tr, dp["tr_risk_y"][:, 1])
    sm_sust = fit_semimarkov_table(tr_Y, dp["tr_REC"], orig_tr, m4_tr, dp["tr_risk_y"][:, 3])

    X_tr = np.hstack([dp["tr_t1_raw"], dp["tr_t2_raw"]]).astype(np.float64)
    X_te = np.hstack([dp["test_t1_raw"], dp["test_t2_raw"]]).astype(np.float64)
    cand4 = m4_tr & (dp["tr_Pcal"][:, 3] >= 0.20)

    def _fit_lr(msk, y_bin):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, solver="lbfgs"))
        clf.fit(X_tr[msk], y_bin[msk].astype(np.int64))
        return clf

    clf_safe = _fit_lr(m4_tr, dp["tr_joint_y"][:, 0])
    clf_sust = _fit_lr(m4_tr, dp["tr_joint_y"][:, 1])
    clf_aro4 = _fit_lr(cand4, dp["tr_risk_y"][:, 1])
    clf_lve4 = _fit_lr(cand4, dp["tr_risk_y"][:, 3])

    tr_b4_safe = clf_safe.predict_proba(X_tr)[:, 1]
    thr_b2 = matched_recall_metrics(dp["tr_Pcal"][m4_tr, 3].astype(np.float64), dp["tr_joint_y"][m4_tr, 0].astype(np.int64), tr_Y[m4_tr], dp["tr_risk_y"][m4_tr, 1].astype(np.int64), dp["tr_risk_y"][m4_tr, 3].astype(np.int64), 0.70)["threshold"]
    thr_b4 = matched_recall_metrics(tr_b4_safe[m4_tr], dp["tr_joint_y"][m4_tr, 0].astype(np.int64), tr_Y[m4_tr], dp["tr_risk_y"][m4_tr, 1].astype(np.int64), dp["tr_risk_y"][m4_tr, 3].astype(np.int64), 0.70)["threshold"]

    b4_export = dict(
        b4_safe_mu=clf_safe.named_steps["standardscaler"].mean_.astype(np.float64),
        b4_safe_sd=np.maximum(clf_safe.named_steps["standardscaler"].scale_, 1e-8).astype(np.float64),
        b4_safe_w=clf_safe.named_steps["logisticregression"].coef_[0].astype(np.float64),
        b4_safe_b=float(clf_safe.named_steps["logisticregression"].intercept_[0]),
        b4_sust_mu=clf_sust.named_steps["standardscaler"].mean_.astype(np.float64),
        b4_sust_sd=np.maximum(clf_sust.named_steps["standardscaler"].scale_, 1e-8).astype(np.float64),
        b4_sust_w=clf_sust.named_steps["logisticregression"].coef_[0].astype(np.float64),
        b4_sust_b=float(clf_sust.named_steps["logisticregression"].intercept_[0]),
    )

    out = dict(
        p_persist=p_persist,
        p_markov=p_markov,
        sm_safe=score_semimarkov(te_P[:, 3], dp["test_bout"], sm_safe),
        sm_sust=score_semimarkov(te_P[:, 3], dp["test_bout"], sm_sust),
        b4_safe=clf_safe.predict_proba(X_te)[:, 1],
        b4_sust=clf_sust.predict_proba(X_te)[:, 1],
        b4_aro4=clf_aro4.predict_proba(X_te)[:, 1],
        b4_lve4=clf_lve4.predict_proba(X_te)[:, 1],
        thr_b2_cal70=float(thr_b2),
        thr_b4_cal70=float(thr_b4),
        b4_export=b4_export,
    )
    if st_bundle is not None:
        X_st = np.hstack([st_bundle["t1_raw"], st_bundle["t2_raw"]]).astype(np.float64)
        st_P = st_bundle["P_cal"].astype(np.float64)
        out["st"] = dict(
            p_persist=np.stack([st_P, st_P, st_P], axis=1).astype(np.float32),
            p_markov=np.stack([(st_P @ T).astype(np.float32) for T in T_mats], axis=1),
            sm_safe=score_semimarkov(st_P[:, 3], st_bundle["bout"], sm_safe),
            sm_sust=score_semimarkov(st_P[:, 3], st_bundle["bout"], sm_sust),
            b4_safe=clf_safe.predict_proba(X_st)[:, 1],
            b4_sust=clf_sust.predict_proba(X_st)[:, 1],
            b4_aro4=clf_aro4.predict_proba(X_st)[:, 1],
            b4_lve4=clf_lve4.predict_proba(X_st)[:, 1],
        )
    return out


def compute_phenotypes(Y: np.ndarray, REC: np.ndarray, SUB: np.ndarray) -> dict[str, np.ndarray]:
    """Stratify recordings strictly by ground-truth hypnogram into clinical extreme phenotypes."""
    spans = recording_spans(REC)
    se_vals, frag_vals, n3_vals = [], [], []
    rec_stats = []
    for a, b in spans:
        yr = Y[a:b]
        se = 100.0 * float(np.mean(yr != 0))
        n3 = 100.0 * float(np.mean(yr == 3))
        trans_h = float(np.sum(yr[1:] != yr[:-1])) / max((b - a) / 120.0, 1e-6)
        se_vals.append(se); n3_vals.append(n3); frag_vals.append(trans_h)
        rec_stats.append((a, b, se, n3, trans_h))
    med_frag = float(np.median(frag_vals))
    m_low_se = np.zeros(len(Y), dtype=bool)
    m_low_n3 = np.zeros(len(Y), dtype=bool)
    m_hi_frag = np.zeros(len(Y), dtype=bool)
    for a, b, se, n3, frag in rec_stats:
        if se < 70.0:
            m_low_se[a:b] = True
        if n3 < 5.0:
            m_low_n3[a:b] = True
        if frag >= med_frag:
            m_hi_frag[a:b] = True
    return dict(low_se_lt70=m_low_se, low_n3_lt5=m_low_n3, high_frag_ge_med=m_hi_frag, median_frag_per_h=med_frag)


def evaluate_pooled_pack(
    label: str,
    Y_all: np.ndarray,
    SUB_all: np.ndarray,
    REC_all: np.ndarray,
    v4: np.ndarray,
    P2B_all: np.ndarray,
    PCLC_all: np.ndarray,
    Pcal_all: np.ndarray,
    SWA_all: np.ndarray,
    y_fut: np.ndarray,
    swa_fut: np.ndarray,
    risk_y: np.ndarray,
    joint_y: np.ndarray,
    base_dict: dict,
    tier_dict: dict,
    nightly_folds: dict | None = None,
    run_bootstrap: bool = True,
) -> dict:
    # 1. Current staging upgrade (V1_StaticAlign_Guard50 vs Probe 2B vs Fixed CLC)
    cur_staging = dict(
        Probe2B=eval_probs(P2B_all, Y_all),
        FixedCLC=eval_probs(PCLC_all, Y_all),
        V1_StaticAlign_Guard50=eval_probs(Pcal_all, Y_all),
        boot_v1_vs_2b=boot_diff_fast(P2B_all, Pcal_all, Y_all, SUB_all) if run_bootstrap else None,
        boot_v1_vs_clc=boot_diff_fast(PCLC_all, Pcal_all, Y_all, SUB_all) if run_bootstrap else None,
    )

    Y = Y_all[v4]; SUB = SUB_all[v4]; REC = REC_all[v4]
    P_cal = Pcal_all[v4]
    yf = y_fut[v4]; sf = swa_fut[v4]
    rk = risk_y[v4]; jt = joint_y[v4]
    r_aro4 = rk[:, 1].astype(np.int64)
    r_lve4 = rk[:, 3].astype(np.int64)
    safe_n3 = jt[:, 0].astype(np.int64)
    sust_n3 = jt[:, 1].astype(np.int64)

    # 2. Multi-horizon stage & SWA forecasting
    forecast = {}
    for bname, arr_p in (("Persistence", base_dict["p_persist"][v4]), ("Markov1", base_dict["p_markov"][v4])):
        forecast[bname] = {f"h{h}": dict(ce=ev["ce"], acc=ev["accuracy"], mf1=ev["macro_f1"]) for hi, h in enumerate((1, 2, 4)) for ev in [eval_probs(arr_p[:, hi, :], yf[:, hi])]}
    for tier, tp in tier_dict.items():
        sp, sw = tp["stage_probs"][v4], tp["swa_pred"][v4]
        forecast[tier] = {}
        for hi, h in enumerate((1, 2, 4)):
            ev = eval_probs(sp[:, hi, :], yf[:, hi])
            forecast[tier][f"h{h}"] = dict(ce=ev["ce"], acc=ev["accuracy"], mf1=ev["macro_f1"], ece_top1=compute_ece(yf[:, hi], sp[:, hi, :]), swa_mae=float(np.mean(np.abs(sw[:, hi] - sf[:, hi]))))

    # 3. Risk calibration & discrimination
    m_pn3 = P_cal[:, 3] >= 0.50
    m_tn3 = Y == 3
    risk_res = {}
    for sname, msk in (("pred_n3_ge_050", m_pn3), ("true_n3", m_tn3)):
        risk_res[sname] = dict(B4_ScalarLR=dict(aroH4=eval_risk_bin(r_aro4[msk], base_dict["b4_aro4"][v4][msk]), lveH4=eval_risk_bin(r_lve4[msk], base_dict["b4_lve4"][v4][msk])))
        for tier, tp in tier_dict.items():
            rp = tp["risk_probs"][v4]
            risk_res[sname][tier] = dict(aroH4=eval_risk_bin(r_aro4[msk], rp[msk, 1]), lveH4=eval_risk_bin(r_lve4[msk], rp[msk, 3]))

    # 4. Scenario A matched recall curves
    sc_safe = dict(
        B1_FixedSWA=SWA_all[v4].astype(np.float64),
        B2_ConfSweep=P_cal[:, 3].astype(np.float64),
        B3_SemiMarkov=base_dict["sm_safe"][v4].astype(np.float64),
        B4_ScalarLR=base_dict["b4_safe"][v4].astype(np.float64),
        Oracle=safe_n3.astype(np.float64),
    )
    sc_sust = dict(
        B1_FixedSWA=SWA_all[v4].astype(np.float64),
        B2_ConfSweep=P_cal[:, 3].astype(np.float64),
        B3_SemiMarkov=base_dict["sm_sust"][v4].astype(np.float64),
        B4_ScalarLR=base_dict["b4_sust"][v4].astype(np.float64),
        Oracle=sust_n3.astype(np.float64),
    )
    for tier, tp in tier_dict.items():
        jp = tp["joint_probs"][v4]
        sc_safe[f"{tier}_joint"] = jp[:, 0].astype(np.float64)
        sc_sust[f"{tier}_joint"] = jp[:, 1].astype(np.float64)

    safe_curves = {mk: {f"rec_{int(rl*100)}": matched_recall_metrics(sc, safe_n3, Y, r_aro4, r_lve4, rl) for rl in (0.50, 0.70, 0.80)} for mk, sc in sc_safe.items()}
    sust_curves = {mk: {f"rec_{int(rl*100)}": matched_recall_metrics(sc, sust_n3, Y, r_aro4, r_lve4, rl) for rl in (0.50, 0.70, 0.80)} for mk, sc in sc_sust.items()}

    boot = None
    if run_bootstrap and "T3_Bal32_Gated_joint" in sc_safe:
        boot = {
            f"T3Bal_vs_{rn}": dict(
                safe=bootstrap_matched_recall(sc_safe[rk_k], sc_safe["T3_Bal32_Gated_joint"], safe_n3, r_aro4, r_lve4, SUB, 0.70),
                sust=bootstrap_matched_recall(sc_sust[rk_k], sc_sust["T3_Bal32_Gated_joint"], sust_n3, r_aro4, r_lve4, SUB, 0.70),
            )
            for rn, rk_k in (("B1_SWA", "B1_FixedSWA"), ("B2", "B2_ConfSweep"), ("B3_SM", "B3_SemiMarkov"), ("B4", "B4_ScalarLR"), ("T1", "T1_LocalSeq_joint"), ("T2", "T2_PlusUltradian_joint"), ("T3FIFO", "T3_FIFO32_Gated_joint"))
            if rk_k in sc_safe
        }

    # 5. Extreme Clinical Subgroup Stress Test (R=70% Scenario A + V1 current staging on LowSE, LowN3, HighFrag)
    phen = compute_phenotypes(Y, REC, SUB)
    subgroups = {}
    phen_full = compute_phenotypes(Y_all, REC_all, SUB_all)
    for sg_name in ("low_se_lt70", "low_n3_lt5", "high_frag_ge_med"):
        mf = phen_full[sg_name]
        mv = phen[sg_name]
        if int(mv.sum()) < 50 or int(safe_n3[mv].sum()) < 20:
            subgroups[sg_name] = dict(n_epochs=int(mv.sum()), n_safe_n3=int(safe_n3[mv].sum()), skipped=True)
            continue
        sg_cur = dict(Probe2B=eval_probs(P2B_all[mf], Y_all[mf]), FixedCLC=eval_probs(PCLC_all[mf], Y_all[mf]), V1_Guard50=eval_probs(Pcal_all[mf], Y_all[mf]))
        n3_fp_2b = int(np.sum((P2B_all[mf].argmax(-1) == 3) & (Y_all[mf] != 3)))
        n3_fp_clc = int(np.sum((PCLC_all[mf].argmax(-1) == 3) & (Y_all[mf] != 3)))
        n3_fp_v1 = int(np.sum((Pcal_all[mf].argmax(-1) == 3) & (Y_all[mf] != 3)))
        sg_r70 = {
            mk: dict(
                safe_acr=matched_recall_metrics(sc_safe[mk][mv], safe_n3[mv], Y[mv], r_aro4[mv], r_lve4[mv], 0.70)["acr"],
                sust_lve=matched_recall_metrics(sc_sust[mk][mv], sust_n3[mv], Y[mv], r_aro4[mv], r_lve4[mv], 0.70)["leave_n3_rate"],
            )
            for mk in ("B2_ConfSweep", "B4_ScalarLR", "T3_Bal32_Gated_joint") if mk in sc_safe
        }
        subgroups[sg_name] = dict(n_epochs=int(mv.sum()), n_safe_n3=int(safe_n3[mv].sum()), cur_staging=sg_cur, n3_fp=dict(p2b=n3_fp_2b, clc=n3_fp_clc, v1=n3_fp_v1), scenario_a_r70=sg_r70)

    budget_sims = None
    if nightly_folds is not None:
        budget_sims = {
            f"B{B0}_cd1": {k: eval_budget_nightly(v, B0, 1) for k, v in nightly_folds.items()}
            for B0 in (20, 40)
        }

    return dict(
        label=label, n_subs=len(set(SUB.tolist())), n_recs=len(set(REC.tolist())), n_epochs_h4=int(len(Y)),
        cur_staging=cur_staging, forecast=forecast, risk=risk_res,
        safe_curves=safe_curves, sust_curves=sust_curves,
        bootstrap_rec70=boot, subgroups=subgroups, budgeted_nightly=budget_sims,
    )


_CUDA_CAPPED = False


def _worker_task(job: tuple) -> dict:
    global _CUDA_CAPPED
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cache_dir, prep_dir, track, fold, tier, arch, seed, ckpt_path = job
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and not _CUDA_CAPPED:
        torch.cuda.set_per_process_memory_fraction(0.42, device=0)
        _CUDA_CAPPED = True
    res = train_single_forecaster(Path(cache_dir), Path(prep_dir), track, fold, tier, arch, seed, dev, st_bundle=None, save_ckpt_path=Path(ckpt_path) if ckpt_path else None)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--drive-dir", required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    t_all = time.monotonic()
    work_dir = Path(args.work_dir)
    cache_dir = work_dir / "caches"
    prep_dir = work_dir / "prepped"
    prep_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir)
    drive_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = drive_dir / "isruc_phase4_ckpts"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Lock config sanity verification
    locked_cfg = json.loads((work_dir / "phase3_locked_config.json").read_text(encoding="utf-8"))
    assert locked_cfg["training_schedule"]["epochs"] == 20 and locked_cfg["training_schedule"]["batch_size"] == 512

    print(f"[Phase 4] Running tracks in order {TRACKS} on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...", flush=True)

    st_d = np.load(cache_dir / "sleepedf_st_zeroshot.npz", allow_pickle=False)
    st_tgt = compute_multihorizon_targets(st_d["Y"], st_d["SWA_REL"], st_d["REC"], st_d["ORIG_IDX"])
    st_v4 = st_tgt["valid_h4"]

    # =========================================================================
    # PART A: One-Shot Sealed 5-Fold Evaluation + Zero-Shot ST (seed=20261118)
    # =========================================================================
    p4_path = drive_dir / "phase4_sealed_results.json"
    part_a_cache_dir = prep_dir / "part_a_cache"
    part_a_cache_dir.mkdir(parents=True, exist_ok=True)
    part_a_gru_t3: dict = {tk: [] for tk in TRACKS}
    all_t3_cached = all((part_a_cache_dir / f"{tk}_f{f}_T3_Bal32_Gated.npz").exists() for tk in TRACKS for f in range(5))

    skip_part_a = p4_path.exists() and all_t3_cached
    if skip_part_a:
        p4_results = json.loads(p4_path.read_text(encoding="utf-8"))
        for tk in TRACKS:
            for f in range(5):
                pd = np.load(part_a_cache_dir / f"{tk}_f{f}_T3_Bal32_Gated.npz", allow_pickle=False)
                part_a_gru_t3[tk].append({k: pd[k].astype(np.float32) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")})
        print(f"[Part A Loaded from Disk] {p4_path} (skipped Part A bootstrap)", flush=True)
    else:
        p4_results = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), seed=20261118, locked_version=locked_cfg["version"], tracks={}, zeroshot_st={})
        fold_baselines: dict = {tk: {} for tk in TRACKS}

    for tk in TRACKS:
        if skip_part_a or tk in p4_results["tracks"]:
            continue
        t_tk = time.monotonic()
        for f in range(5):
            prepare_and_save_bundle(cache_dir, prep_dir, tk, f)
        print(f"  [Phase 4 {tk}] 5-fold causal bundles ready ({time.monotonic()-t_tk:.1f}s)", flush=True)
        Y_l, SUB_l, REC_l, v4_l, P2B_l, PCLC_l, Pcal_l, SWA_l = [], [], [], [], [], [], [], []
        yf_l, sf_l, rk_l, jt_l = [], [], [], []
        base_cat = {k: [] for k in ("p_persist", "p_markov", "sm_safe", "sm_sust", "b4_safe", "b4_sust", "b4_aro4", "b4_lve4")}
        tier_cat = {tr: {k: [] for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")} for tr in TIERS}
        nightly_folds = {k: [] for k in ("B2_naive_p050", "B2_cal70", "B4_ScalarLR_cal70", "T3_Bal32_Safe_cal70", "T3_Bal32_Sust_cal70")}

        st_fold_pack = None if not tk.startswith("sc_") else {tr: [] for tr in TIERS}
        st_fold_base = None if not tk.startswith("sc_") else {k: [] for k in ("p_persist", "p_markov", "sm_safe", "sm_sust", "b4_safe", "b4_sust", "b4_aro4", "b4_lve4")}
        st_p2b_l, st_pclc_l, st_pcal_l = [], [], []

        for f in range(5):
            prep_p = prep_dir / f"{tk}_f{f}_prep.npz"
            dp = np.load(prep_p, allow_pickle=False)
            st_b = None
            if tk.startswith("sc_"):
                st_b = prepare_st_fold_bundle(st_d, prep_p, "tiny" if tk == "sc_tiny" else "cb", f)
                st_p2b_l.append(st_b["P_2b"]); st_pclc_l.append(st_b["P_clc"]); st_pcal_l.append(st_b["P_cal"])

            # Fit fold baselines
            d_raw = _load_raw_fold(cache_dir, tk, f)
            dp_dict = {k: dp[k] for k in dp.files}
            dp_dict["tr_ORIG_IDX"] = d_raw["tr_ORIG_IDX"]
            fb = fit_fold_baselines(dp_dict, st_bundle=st_b)
            fold_baselines[tk][f] = fb
            for k in base_cat:
                base_cat[k].append(fb[k])
            if st_b is not None:
                for k in st_fold_base:
                    st_fold_base[k].append(fb["st"][k])

            m4_te = dp["test_valid_h4"]
            nightly_folds["B2_naive_p050"].append((dp["test_Pcal"][m4_te, 3], 0.50, dp["test_Y"][m4_te], dp["test_REC"][m4_te], dp["test_risk_y"][m4_te, 1].astype(np.int64), dp["test_risk_y"][m4_te, 3].astype(np.int64), dp["test_joint_y"][m4_te, 1].astype(np.int64)))
            nightly_folds["B2_cal70"].append((dp["test_Pcal"][m4_te, 3], fb["thr_b2_cal70"], dp["test_Y"][m4_te], dp["test_REC"][m4_te], dp["test_risk_y"][m4_te, 1].astype(np.int64), dp["test_risk_y"][m4_te, 3].astype(np.int64), dp["test_joint_y"][m4_te, 1].astype(np.int64)))
            nightly_folds["B4_ScalarLR_cal70"].append((fb["b4_safe"][m4_te], fb["thr_b4_cal70"], dp["test_Y"][m4_te], dp["test_REC"][m4_te], dp["test_risk_y"][m4_te, 1].astype(np.int64), dp["test_risk_y"][m4_te, 3].astype(np.int64), dp["test_joint_y"][m4_te, 1].astype(np.int64)))

            for tr in TIERS:
                save_isruc = tk.startswith("isruc_") and tr == "T3_Bal32_Gated"
                ck_p = (ckpt_dir / f"{tk}_f{f}_{tr}.pt") if save_isruc else None
                pa_npz = part_a_cache_dir / f"{tk}_f{f}_{tr}.npz"
                pa_meta = part_a_cache_dir / f"{tk}_f{f}_{tr}.json"
                need_ckpt = ck_p is not None and not ck_p.exists()
                if pa_npz.exists() and pa_meta.exists() and not need_ckpt:
                    pd = np.load(pa_npz, allow_pickle=False)
                    meta = json.loads(pa_meta.read_text(encoding="utf-8"))
                    tp = {k: pd[k].astype(np.float32) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")}
                    stp = {k: pd[f"st_{k}"].astype(np.float32) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")} if st_b is not None else None
                    out = dict(thr_safe=meta["thr_safe"], thr_sust=meta["thr_sust"], test_preds=tp, st_preds=stp)
                else:
                    out = train_single_forecaster(
                        cache_dir, prep_dir, tk, f, tr, "CausalGRU", 20261118, device,
                        st_bundle=st_b, save_ckpt_path=ck_p,
                        extra_ckpt=fb["b4_export"] if save_isruc else None,
                    )
                    save_arr = {k: out["test_preds"][k].astype(np.float32) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")}
                    if out["st_preds"] is not None:
                        for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred"):
                            save_arr[f"st_{k}"] = out["st_preds"][k].astype(np.float32)
                    np.savez(pa_npz, **save_arr)
                    pa_meta.write_text(json.dumps(dict(thr_safe=out["thr_safe"], thr_sust=out["thr_sust"])), encoding="utf-8")
                for k in tier_cat[tr]:
                    tier_cat[tr][k].append(out["test_preds"][k])
                if st_b is not None:
                    st_fold_pack[tr].append(out["st_preds"])
                if tr == "T3_Bal32_Gated":
                    part_a_gru_t3[tk].append(out["test_preds"])
                    jp = out["test_preds"]["joint_probs"]
                    nightly_folds["T3_Bal32_Safe_cal70"].append((jp[m4_te, 0], out["thr_safe"], dp["test_Y"][m4_te], dp["test_REC"][m4_te], dp["test_risk_y"][m4_te, 1].astype(np.int64), dp["test_risk_y"][m4_te, 3].astype(np.int64), dp["test_joint_y"][m4_te, 1].astype(np.int64)))
                    nightly_folds["T3_Bal32_Sust_cal70"].append((jp[m4_te, 1], out["thr_sust"], dp["test_Y"][m4_te], dp["test_REC"][m4_te], dp["test_risk_y"][m4_te, 1].astype(np.int64), dp["test_risk_y"][m4_te, 3].astype(np.int64), dp["test_joint_y"][m4_te, 1].astype(np.int64)))

            Y_l.append(dp["test_Y"]); SUB_l.append(dp["test_SUB"]); REC_l.append(dp["test_REC"])
            v4_l.append(m4_te); P2B_l.append(dp["test_P2B"]); PCLC_l.append(dp["test_PCLC"]); Pcal_l.append(dp["test_Pcal"]); SWA_l.append(dp["test_SWA_REL"])
            yf_l.append(dp["test_y_fut"]); sf_l.append(dp["test_swa_fut"]); rk_l.append(dp["test_risk_y"]); jt_l.append(dp["test_joint_y"])

        p4_results["tracks"][tk] = evaluate_pooled_pack(
            f"5-Fold Sealed {tk}", np.concatenate(Y_l), np.concatenate(SUB_l), np.concatenate(REC_l), np.concatenate(v4_l),
            np.concatenate(P2B_l), np.concatenate(PCLC_l), np.concatenate(Pcal_l), np.concatenate(SWA_l),
            np.concatenate(yf_l), np.concatenate(sf_l), np.concatenate(rk_l), np.concatenate(jt_l),
            {k: np.concatenate(v) for k, v in base_cat.items()},
            {tr: {k: np.concatenate(v) for k, v in tier_cat[tr].items()} for tr in TIERS},
            nightly_folds=nightly_folds, run_bootstrap=True,
        )
        print(f"  [Phase 4 Part A {tk}] 5-fold done in {time.monotonic()-t_tk:.1f}s | V1 MF1={p4_results['tracks'][tk]['cur_staging']['V1_StaticAlign_Guard50']['macro_f1']*100:.2f}% | T3_Bal R70 ACR={p4_results['tracks'][tk]['safe_curves']['T3_Bal32_Gated_joint']['rec_70']['acr']*100:.2f}% SustLve={p4_results['tracks'][tk]['sust_curves']['T3_Bal32_Gated_joint']['rec_70']['leave_n3_rate']*100:.2f}%", flush=True)

        if st_fold_pack is not None:
            st_ens_tier = {tr: {k: np.mean([p[k] for p in st_fold_pack[tr]], axis=0) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")} for tr in TIERS}
            st_ens_base = {k: np.mean(st_fold_base[k], axis=0) for k in st_fold_base}
            st_ens_p2b = np.mean(st_p2b_l, axis=0)
            st_ens_pclc = np.mean(st_pclc_l, axis=0)
            st_ens_pcal = np.mean(st_pcal_l, axis=0)
            st_k = "st_tiny" if tk == "sc_tiny" else "st_cbramod"
            p4_results["zeroshot_st"][st_k] = evaluate_pooled_pack(
                f"Zero-Shot Sleep-EDF-ST 5-Fold Ens ({st_k})", st_d["Y"], st_d["SUB"], st_d["REC"], st_v4,
                st_ens_p2b, st_ens_pclc, st_ens_pcal, st_d["SWA_REL"],
                st_tgt["y_fut"], st_tgt["swa_fut"], st_tgt["risk_y"], st_tgt["joint_y"],
                st_ens_base, st_ens_tier, nightly_folds=None, run_bootstrap=True,
            )
            print(f"  [Phase 4 ST {st_k}] Zero-Shot 5-Ens | V1 MF1={p4_results['zeroshot_st'][st_k]['cur_staging']['V1_StaticAlign_Guard50']['macro_f1']*100:.2f}% | T3_Bal R70 ACR={p4_results['zeroshot_st'][st_k]['safe_curves']['T3_Bal32_Gated_joint']['rec_70']['acr']*100:.2f}%", flush=True)

    if not skip_part_a:
        p4_path.write_text(json.dumps(p4_results, indent=2), encoding="utf-8")
        print(f"[Part A Saved] {p4_path}", flush=True)

    # =========================================================================
    # PART B & C: Colab C1 (3-Seed Robustness + 4 Sequence-Head Architectures)
    # =========================================================================
    c1_cache_dir = prep_dir / "c1_cache"
    c1_cache_dir.mkdir(parents=True, exist_ok=True)
    c1_jobs_all = []
    for sd in (20261119, 20261120):
        for tk in TRACKS:
            for f in range(5):
                for tr in TIERS:
                    c1_jobs_all.append((str(cache_dir), str(prep_dir), tk, f, tr, "CausalGRU", sd, None))
    for arch in ("CausalTCN", "CausalTransformer", "CausalSSM"):
        for tk in TRACKS:
            for f in range(5):
                c1_jobs_all.append((str(cache_dir), str(prep_dir), tk, f, "T3_Bal32_Gated", arch, 20261118, None))

    lookup = {}
    pending_jobs = []
    for job in c1_jobs_all:
        _, _, tk, f, tr, arch, sd, _ = job
        cp = c1_cache_dir / f"{arch}_{sd}_{tk}_{tr}_f{f}.npz"
        if cp.exists():
            cd = np.load(cp, allow_pickle=False)
            lookup[(arch, sd, tk, tr, f)] = {k: cd[k].astype(np.float32) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")}
        else:
            pending_jobs.append(job)

    print(f"\n[Phase 4 C1] Total={len(c1_jobs_all)} | Cached={len(lookup)} | Pending={len(pending_jobs)} | workers={args.workers}", flush=True)
    t_c1 = time.monotonic()
    if pending_jobs:
        if args.workers <= 1:
            for idx, job in enumerate(pending_jobs, 1):
                _, _, tk, f, tr, arch, sd, _ = job
                res = train_single_forecaster(Path(job[0]), Path(job[1]), tk, f, tr, arch, sd, device, st_bundle=None, save_ckpt_path=None)
                tp = res["test_preds"]
                cp = c1_cache_dir / f"{arch}_{sd}_{tk}_{tr}_f{f}.npz"
                np.savez(cp, **{k: tp[k].astype(np.float16 if "probs" in k else np.float32) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")})
                lookup[(arch, sd, tk, tr, f)] = tp
                if idx == 1 or idx % 10 == 0 or idx == len(pending_jobs):
                    print(f"  [C1 {idx}/{len(pending_jobs)}] {tk} f{f} {tr} {arch} sd={sd} elapsed={time.monotonic()-t_c1:.1f}s", flush=True)
        else:
            ctx = torch.multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                futs = [ex.submit(_worker_task, job) for job in pending_jobs]
                for idx, fut in enumerate(as_completed(futs), 1):
                    res = fut.result()
                    arch, sd, tk, tr, f = res["arch"], res["seed"], res["track"], res["tier"], res["fold"]
                    tp = res["test_preds"]
                    cp = c1_cache_dir / f"{arch}_{sd}_{tk}_{tr}_f{f}.npz"
                    np.savez(cp, **{k: tp[k].astype(np.float16 if "probs" in k else np.float32) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")})
                    lookup[(arch, sd, tk, tr, f)] = tp
                    if idx == 1 or idx % 10 == 0 or idx == len(pending_jobs):
                        print(f"  [C1 {idx}/{len(pending_jobs)}] {tk} f{f} {tr} {arch} sd={sd} elapsed={time.monotonic()-t_c1:.1f}s", flush=True)

    # Organize Part B & Part C outputs
    c1_results = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), multiseed={}, architectures={})

    for tk in TRACKS:
        # Load concatenated fold test targets
        dps = [np.load(prep_dir / f"{tk}_f{f}_prep.npz", allow_pickle=False) for f in range(5)]
        Y = np.concatenate([dp["test_Y"] for dp in dps]); SUB = np.concatenate([dp["test_SUB"] for dp in dps]); REC = np.concatenate([dp["test_REC"] for dp in dps])
        v4 = np.concatenate([dp["test_valid_h4"] for dp in dps]); P_cal = np.concatenate([dp["test_Pcal"] for dp in dps])[v4]
        yf = np.concatenate([dp["test_y_fut"] for dp in dps])[v4]; rk = np.concatenate([dp["test_risk_y"] for dp in dps])[v4]; jt = np.concatenate([dp["test_joint_y"] for dp in dps])[v4]
        Yt = Y[v4]; r_aro4 = rk[:, 1].astype(np.int64); r_lve4 = rk[:, 3].astype(np.int64); safe_n3 = jt[:, 0].astype(np.int64); sust_n3 = jt[:, 1].astype(np.int64)

        # C1-A: 3-seed summary for T3_Bal32_Gated (plus T1/T2)
        c1_results["multiseed"][tk] = {}
        for tr in TIERS:
            seed_rows = []
            for sd in SEEDS:
                if sd == 20261118 and tr == "T3_Bal32_Gated":
                    preds = {k: np.concatenate([p[k] for p in part_a_gru_t3[tk]]) for k in ("stage_probs", "risk_probs", "joint_probs")}
                elif sd == 20261118:
                    # Skip re-running seed 0 T1/T2/T3FIFO; Part A already evaluated them!
                    tr_parta = p4_results["tracks"][tk]
                    seed_rows.append(dict(
                        seed=sd,
                        h1_ce=tr_parta["forecast"][tr]["h1"]["ce"],
                        h4_ce=tr_parta["forecast"][tr]["h4"]["ce"],
                        lve_auroc=tr_parta["risk"]["pred_n3_ge_050"][tr]["lveH4"]["auroc"],
                        safe_acr_70=tr_parta["safe_curves"][f"{tr}_joint"]["rec_70"]["acr"],
                        sust_lve_70=tr_parta["sust_curves"][f"{tr}_joint"]["rec_70"]["leave_n3_rate"],
                    ))
                    continue
                else:
                    preds = {k: np.concatenate([lookup[("CausalGRU", sd, tk, tr, f)][k] for f in range(5)]) for k in ("stage_probs", "risk_probs", "joint_probs")}

                sp = preds["stage_probs"][v4]; rp = preds["risk_probs"][v4]; jp = preds["joint_probs"][v4]
                m_pn3 = P_cal[:, 3] >= 0.50
                seed_rows.append(dict(
                    seed=sd,
                    h1_ce=eval_probs(sp[:, 0, :], yf[:, 0])["ce"],
                    h4_ce=eval_probs(sp[:, 2, :], yf[:, 2])["ce"],
                    lve_auroc=eval_risk_bin(r_lve4[m_pn3], rp[m_pn3, 3])["auroc"],
                    safe_acr_70=matched_recall_metrics(jp[:, 0].astype(np.float64), safe_n3, Yt, r_aro4, r_lve4, 0.70)["acr"],
                    sust_lve_70=matched_recall_metrics(jp[:, 1].astype(np.float64), sust_n3, Yt, r_aro4, r_lve4, 0.70)["leave_n3_rate"],
                ))
            c1_results["multiseed"][tk][tr] = dict(
                per_seed=seed_rows,
                mean={k: float(np.mean([r[k] for r in seed_rows])) for k in ("h1_ce", "h4_ce", "lve_auroc", "safe_acr_70", "sust_lve_70")},
                sd={k: float(np.std([r[k] for r in seed_rows], ddof=1)) for k in ("h1_ce", "h4_ce", "lve_auroc", "safe_acr_70", "sust_lve_70")},
            )

        # C1-B: 4 sequence architectures on T3_Bal32_Gated
        c1_results["architectures"][tk] = {}
        for arch in ARCHS:
            if arch == "CausalGRU":
                preds = {k: np.concatenate([p[k] for p in part_a_gru_t3[tk]]) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")}
            else:
                preds = {k: np.concatenate([lookup[(arch, 20261118, tk, "T3_Bal32_Gated", f)][k] for f in range(5)]) for k in ("stage_probs", "risk_probs", "joint_probs", "swa_pred")}
            sp = preds["stage_probs"][v4]; rp = preds["risk_probs"][v4]; jp = preds["joint_probs"][v4]
            m_pn3 = P_cal[:, 3] >= 0.50
            m_arch = build_sequence_head(arch)
            c1_results["architectures"][tk][arch] = dict(
                n_params=sum(p.numel() for p in m_arch.parameters()),
                h1_ce=eval_probs(sp[:, 0, :], yf[:, 0])["ce"],
                h4_ce=eval_probs(sp[:, 2, :], yf[:, 2])["ce"],
                lve_auroc=eval_risk_bin(r_lve4[m_pn3], rp[m_pn3, 3])["auroc"],
                aro_auroc=eval_risk_bin(r_aro4[m_pn3], rp[m_pn3, 1])["auroc"],
                safe_ece10=compute_ece(safe_n3, jp[:, 0]),
                sust_ece10=compute_ece(sust_n3, jp[:, 1]),
                safe_acr_70=matched_recall_metrics(jp[:, 0].astype(np.float64), safe_n3, Yt, r_aro4, r_lve4, 0.70)["acr"],
                sust_lve_70=matched_recall_metrics(jp[:, 1].astype(np.float64), sust_n3, Yt, r_aro4, r_lve4, 0.70)["leave_n3_rate"],
            )
        print(f"  [C1 Summary {tk}] T3_Bal32 3-seed SafeACR={c1_results['multiseed'][tk]['T3_Bal32_Gated']['mean']['safe_acr_70']*100:.2f}+/-{c1_results['multiseed'][tk]['T3_Bal32_Gated']['sd']['safe_acr_70']*100:.2f}% | " + " | ".join(f"{a}={c1_results['architectures'][tk][a]['safe_acr_70']*100:.2f}%/{c1_results['architectures'][tk][a]['sust_lve_70']*100:.2f}%" for a in ARCHS), flush=True)

    c1_path = drive_dir / "c1_multiseed_and_arch_results.json"
    c1_path.write_text(json.dumps(c1_results, indent=2), encoding="utf-8")
    receipt = dict(
        status="SEALED_PHASE4_AND_C1",
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(time.monotonic() - t_all, 1),
        phase4_sha256=sha256_file(p4_path),
        c1_sha256=sha256_file(c1_path),
    )
    (drive_dir / "seal_receipt_phase4_c1.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Phase 4 + C1 SEALED] elapsed={receipt['elapsed_seconds']}s, receipt saved to {drive_dir}", flush=True)


if __name__ == "__main__":
    main()
