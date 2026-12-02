"""Colab A100 Major-Revision Single-Pass Verification on PhysioNet 2018 (MGH-994):
Answers Review Comments M1 (T1->T2->T3_FIFO32->T3_Bal32 on MGH-994), M4 (Zero-shot fixed-threshold
B=40 closed-loop sim on MGH-994), and M5 (MGH-994 Low-N3 <5% FP, subgroup n counts, Causal T3A/LAME).

Strictly read-only over SHA-256-locked ISRUC-S1 checkpoints (seed=20261118) with ZERO retuning.
Two-stage execution (resumable):
  Stage 1 (~20s, CPU-only over existing Drive `mgh_chunks/*.npz`):
    Computes M4 (B=40 zero-shot closed-loop sim using exact ISRUC-S1 train thresholds)
    and M5 (MGH-994 Low-N3 <5% FP + exact subgroup sample sizes n) -> `revision_mgh_m4_m5_chunks.json`.
  Stage 2 (~28 min on A100, chunk-resumable into `mgh_rev_chunks/rev_chunk_XXXX.npz`):
    Streams all 994 PhysioNet 2018 recordings, extracts penultimate features + runs Causal T3A/LAME
    + forwards all 4 locked forecaster tiers (T1, T2, T3_FIFO32, T3_Bal32) across 5 folds,
    producing `revision_mgh_m1_m5_full.json` + SHA-256 `seal_receipt_revision_mgh.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
import torch.nn as nn

# Will locate colab_phase4_utils / colab_backbones / colab_sequence_heads / colab_run_c2_physionet2018_mgh in --work-dir


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def _tiny_context_with_feat(model: nn.Module, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out, _ = model.lstm(h)
    f_ctx = model.norm(out + model.skip(h))
    logits = model.head(model.drop(f_ctx))
    return logits, f_ctx


def _cbramod_context_with_feat(model: nn.Module, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    L = h.size(1)
    if L <= model.pos_emb.size(1):
        h_in = h + model.pos_emb[:, :L, :]
    else:
        pad_pos = model.pos_emb[:, -1:, :].expand(1, L - model.pos_emb.size(1), -1)
        h_in = h + torch.cat([model.pos_emb, pad_pos], dim=1)
    causal_mask = nn.Transformer.generate_square_subsequent_mask(L, device=h.device, dtype=h.dtype)
    out = model.context_encoder(h_in, mask=causal_mask, is_causal=True)
    f_ctx = model.ctx_norm(out + h)
    logits = model.classifier(f_ctx)
    return logits, f_ctx


def _run_2b_with_feat(
    H: np.ndarray,
    model: nn.Module,
    kind: str,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Mathematically identical to colab_run_c2_physionet2018_mgh._run_2b_causal, plus F2B."""
    L_seg = len(H)
    ctx_fn = _tiny_context_with_feat if kind == "tinysleepnet" else _cbramod_context_with_feat
    feat_dim = 128 if kind == "tinysleepnet" else 256
    Z2B = np.zeros((L_seg, 5), dtype=np.float32)
    F2B = np.zeros((L_seg, feat_dim), dtype=np.float32)
    seg_h = torch.from_numpy(H).to(device, non_blocking=True)
    amp_dt = _amp_dtype(device)

    def _call(t_in: torch.Tensor):
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                return ctx_fn(model, t_in)
        return ctx_fn(model, t_in)

    p_len = min(19, L_seg)
    if p_len > 0:
        z, f = _call(seg_h[:p_len].unsqueeze(0))
        Z2B[:p_len] = z[0].float().cpu().numpy()
        F2B[:p_len] = f[0].float().cpu().numpy()
    if L_seg > 19:
        win_idx = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
        for j0 in range(0, len(win_idx), 1024):
            bh = torch.from_numpy(H[win_idx[j0 : j0 + 1024]]).to(device, non_blocking=True)
            z, f = _call(bh)
            Z2B[19 + j0 : 19 + j0 + len(bh)] = z[:, -1, :].float().cpu().numpy()
            F2B[19 + j0 : 19 + j0 + len(bh)] = f[:, -1, :].float().cpu().numpy()
    return Z2B, F2B


@torch.no_grad()
def encode_mgh_record_with_feat(
    X_raw: np.ndarray,
    orig: np.ndarray,
    model: nn.Module,
    kind: str,
    device: torch.device,
    xin_pre: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    N = len(X_raw)
    if device.type == "cuda":
        vram = torch.cuda.get_device_properties(device).total_memory
        bs = (256 if vram >= 30e9 else (128 if vram >= 20e9 else 64)) if kind == "cbramod" else (512 if vram >= 30e9 else 256)
    else:
        bs = 128 if kind == "cbramod" else 256
    use_amp = kind == "cbramod"
    amp_dt = _amp_dtype(device)

    h_chunks = []
    for i0 in range(0, N, bs):
        xt = torch.from_numpy(xin_pre[i0 : min(N, i0 + bs)]).unsqueeze(0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            hb = model.encode(xt)[0]
        h_chunks.append(hb.float().cpu().numpy().astype(np.float32))
    H = np.concatenate(h_chunks, axis=0)

    feat_dim = 128 if kind == "tinysleepnet" else 256
    breaks = [0] + [i for i in range(1, N) if orig[i] != orig[i - 1] + 1] + [N]
    Z2B = np.zeros((N, 5), dtype=np.float32)
    F2B = np.zeros((N, feat_dim), dtype=np.float32)
    for s, e in zip(breaks[:-1], breaks[1:]):
        z_s, f_s = _run_2b_with_feat(H[s:e], model, kind, device, use_amp)
        Z2B[s:e] = z_s
        F2B[s:e] = f_s
    return H.astype(np.float16), Z2B, F2B


def run_causal_t3a(
    F: np.ndarray,
    Z2B: np.ndarray,
    REC: np.ndarray,
    W: np.ndarray,
    b_vec: np.ndarray,
    M_f: int = 20,
) -> np.ndarray:
    """Bit-for-bit match to route2_generalization/eval_tta_and_cpu_bench.py:run_causal_t3a."""
    from colab_phase4_utils import recording_spans, softmax_np

    Z_out = Z2B.astype(np.float64).copy()
    P_2b = softmax_np(Z2B.astype(np.float64))
    ent = -(P_2b * np.log(np.clip(P_2b, 1e-12, 1.0))).sum(axis=-1)
    F64 = F.astype(np.float64)
    F_norm = F64 / np.maximum(np.linalg.norm(F64, axis=-1, keepdims=True), 1e-12)
    w_norm = np.linalg.norm(W, axis=-1)
    W_hat = W / np.maximum(w_norm[:, None], 1e-12)

    for a, b in recording_spans(REC):
        L = b - a
        supports: list[list[tuple[float, np.ndarray]]] = [[(0.0, W_hat[c])] for c in range(5)]
        sum_vecs = W_hat.copy()
        mu_hat = W_hat.copy()
        for t in range(L):
            idx = a + t
            c_pred = int(np.argmax(Z2B[idx]))
            e_t = float(ent[idx])
            sc = supports[c_pred]
            changed = False
            if len(sc) < M_f:
                sc.append((e_t, F_norm[idx]))
                sum_vecs[c_pred] += F_norm[idx]
                changed = True
            else:
                worst_i = max(range(len(sc)), key=lambda i: sc[i][0])
                if e_t < sc[worst_i][0]:
                    sum_vecs[c_pred] += F_norm[idx] - sc[worst_i][1]
                    sc[worst_i] = (e_t, F_norm[idx])
                    changed = True
            if changed:
                m_c = sum_vecs[c_pred] / len(sc)
                mu_hat[c_pred] = m_c / max(float(np.linalg.norm(m_c)), 1e-12)
            if t >= 20:
                Z_out[idx] = (mu_hat @ F64[idx]) * w_norm + b_vec
    return softmax_np(Z_out).astype(np.float32)


def run_causal_lame(
    F: np.ndarray,
    Z2B: np.ndarray,
    REC: np.ndarray,
    win_len: int = 20,
    knn_k: int = 5,
    lam: float = 1.0,
    n_iters: int = 5,
) -> np.ndarray:
    """Bit-for-bit match to route2_generalization/eval_tta_and_cpu_bench.py:run_causal_lame."""
    from colab_phase4_utils import recording_spans, softmax_np

    P_2b = softmax_np(Z2B.astype(np.float64))
    P_out = P_2b.copy()
    F64 = F.astype(np.float64)
    F_norm = F64 / np.maximum(np.linalg.norm(F64, axis=-1, keepdims=True), 1e-12)

    for a, b in recording_spans(REC):
        L = b - a
        Fr = F_norm[a:b]
        Pr = P_2b[a:b]
        log_Pr = np.log(np.clip(Pr, 1e-12, 1.0))
        S_full = np.maximum(Fr @ Fr.T, 0.0)
        np.fill_diagonal(S_full, 0.0)

        for t in range(1, L):
            s0 = max(0, t - win_len + 1)
            m = t - s0 + 1
            S_sub = S_full[s0 : t + 1, s0 : t + 1]
            k_eff = min(knn_k, m - 1)
            if k_eff <= 0:
                continue
            W_dir = np.zeros_like(S_sub)
            top_idx = np.argpartition(-S_sub, k_eff - 1, axis=1)[:, :k_eff]
            rows = np.arange(m)[:, None]
            W_dir[rows, top_idx] = S_sub[rows, top_idx]
            W_sym = 0.5 * (W_dir + W_dir.T)

            log_p = log_Pr[s0 : t + 1]
            q = Pr[s0 : t + 1].copy()
            for _ in range(n_iters):
                logits_upd = log_p + lam * (W_sym @ q)
                logits_upd -= logits_upd.max(axis=1, keepdims=True)
                e = np.exp(logits_upd)
                q = e / e.sum(axis=1, keepdims=True)
            P_out[a + t] = q[-1]
    return P_out.astype(np.float32)


def _prep_rev_fold_cpu_worker(task: tuple) -> tuple:
    from colab_phase4_utils import (
        apply_v1_static_align_guard50,
        build_sliding_window_indices,
        build_tier1_tier2_features,
        build_tier3_dynamics_memory,
        causal_logit_center_logits,
        extract_bank_ready_flag,
        softmax_np,
    )

    fi, H_r, Z2B_r, F2B_r, rec_id, ORIG, SWA_REL, SWA_ABS, HF_REL, cpu_meta = task
    N = len(H_r)
    REC = np.array([rec_id] * N)
    P_2b = softmax_np(Z2B_r.astype(np.float64)).astype(np.float32)
    P_clc = softmax_np(causal_logit_center_logits(Z2B_r, REC, beta=0.20)).astype(np.float32)
    Z_cal, P_cal = apply_v1_static_align_guard50(Z2B_r, REC, cpu_meta["mu_train"], cpu_meta["pi_train"])
    P_t3a = run_causal_t3a(F2B_r, Z2B_r, REC, W=cpu_meta["W"], b_vec=cpu_meta["b"], M_f=20)
    P_lame = run_causal_lame(F2B_r, Z2B_r, REC, win_len=20, knn_k=5, lam=1.0, n_iters=5)

    t1, t2, _ = build_tier1_tier2_features(Z_cal, P_cal, SWA_REL, SWA_ABS, HF_REL, REC, ORIG)
    m3f = build_tier3_dynamics_memory(H_r, P_cal, SWA_REL, REC, ORIG, policy="fifo")
    m3b = build_tier3_dynamics_memory(H_r, P_cal, SWA_REL, REC, ORIG, policy="balanced")
    br_f, sim_f = extract_bank_ready_flag(m3f), m3f[:, 22:23].astype(np.float32)
    br_b, sim_b = extract_bank_ready_flag(m3b), m3b[:, 22:23].astype(np.float32)
    widx, wval = build_sliding_window_indices(REC, ORIG, L=20)

    sc = cpu_meta["scalers"]
    t1_s = np.clip((t1 - sc["t1_mu"]) / sc["t1_sd"], -10.0, 10.0).astype(np.float32)
    t2_s = np.clip((t2 - sc["t2_mu"]) / sc["t2_sd"], -10.0, 10.0).astype(np.float32)
    m3f_s = np.clip((m3f - sc["m3f_mu"]) / sc["m3f_sd"], -10.0, 10.0).astype(np.float32)
    m3b_s = np.clip((m3b - sc["m3b_mu"]) / sc["m3b_sd"], -10.0, 10.0).astype(np.float32)

    X_sc = np.hstack([t1, t2]).astype(np.float64)
    Xs_safe = (X_sc - cpu_meta["b4_safe_mu"]) / cpu_meta["b4_safe_sd"]
    b4_safe = (1.0 / (1.0 + np.exp(-np.clip(Xs_safe @ cpu_meta["b4_safe_w"] + cpu_meta["b4_safe_b"], -30.0, 30.0)))).astype(np.float32)
    Xs_sust = (X_sc - cpu_meta["b4_sust_mu"]) / cpu_meta["b4_sust_sd"]
    b4_sust = (1.0 / (1.0 + np.exp(-np.clip(Xs_sust @ cpu_meta["b4_sust_w"] + cpu_meta["b4_sust_b"], -30.0, 30.0)))).astype(np.float32)

    return (
        fi, H_r, t1_s, t2_s,
        m3f_s, br_f, sim_f,
        m3b_s, br_b, sim_b,
        widx, wval,
        P_2b, P_clc, P_cal, P_t3a, P_lame, b4_safe, b4_sust,
    )


@torch.no_grad()
def forward_4tiers_prepped(prepped: tuple, fc_dict: dict[str, nn.Module], device: torch.device) -> dict:
    (
        _, H_r, t1_s, t2_s,
        m3f_s, br_f, sim_f,
        m3b_s, br_b, sim_b,
        widx, wval,
        P_2b, P_clc, P_cal, P_t3a, P_lame, b4_safe, b4_sust,
    ) = prepped
    N = len(H_r)
    H_pad = torch.from_numpy(np.concatenate([np.zeros((1, 256), dtype=np.float16), H_r], axis=0)).to(device, non_blocking=True)
    T1_pad = torch.from_numpy(np.concatenate([np.zeros((1, 17), dtype=np.float32), t1_s], axis=0)).to(device, non_blocking=True)
    T2_t = torch.from_numpy(t2_s).to(device, non_blocking=True)
    M3F_t = torch.from_numpy(m3f_s).to(device, non_blocking=True)
    BRF_t = torch.from_numpy(br_f).to(device, non_blocking=True)
    SMF_t = torch.from_numpy(sim_f).to(device, non_blocking=True)
    M3B_t = torch.from_numpy(m3b_s).to(device, non_blocking=True)
    BRB_t = torch.from_numpy(br_b).to(device, non_blocking=True)
    SMB_t = torch.from_numpy(sim_b).to(device, non_blocking=True)
    widx_t = torch.from_numpy(widx).to(device, non_blocking=True)
    wval_t = torch.from_numpy(wval).unsqueeze(-1).to(device, non_blocking=True)

    out = {
        "P_2b": P_2b, "P_clc": P_clc, "P_cal": P_cal,
        "P_t3a": P_t3a, "P_lame": P_lame,
        "b4_safe": b4_safe, "b4_sust": b4_sust,
    }
    tier_inputs = {
        "T1_LocalSeq": (None, None, None, None),
        "T2_PlusUltradian": (T2_t, None, None, None),
        "T3_FIFO32_Gated": (T2_t, M3F_t, BRF_t, SMF_t),
        "T3_Bal32_Gated": (T2_t, M3B_t, BRB_t, SMB_t),
    }

    for tr, (u_t2_full, m_t3_full, br_full, sm_full) in tier_inputs.items():
        fc_model = fc_dict[tr]
        rk_l, jt_l = [], []
        for j0 in range(0, N, 2048):
            j_idx = torch.arange(j0, min(N, j0 + 2048), device=device)
            wi, wv = widx_t[j_idx], wval_t[j_idx]
            vo = fc_model(
                H_pad[wi],
                torch.cat([T1_pad[wi], wv], dim=-1),
                u_t2_full[j_idx] if u_t2_full is not None else None,
                m_t3_full[j_idx] if m_t3_full is not None else None,
                br_full[j_idx] if br_full is not None else None,
                sm_full[j_idx] if sm_full is not None else None,
            )
            rk_l.append(torch.sigmoid(vo["risk_logits"]).cpu().numpy())
            jt_l.append(torch.sigmoid(vo["joint_logits"]).cpu().numpy())
        out[f"{tr}_risk_probs"] = np.concatenate(rk_l, axis=0)
        out[f"{tr}_joint_probs"] = np.concatenate(jt_l, axis=0)
    return out


def bootstrap_matched_recall_fast(
    score_base: np.ndarray,
    score_cand: np.ndarray,
    target_pos: np.ndarray,
    r_arousal: np.ndarray,
    r_leave: np.ndarray,
    SUB: np.ndarray,
    recall_level: float = 0.70,
    B: int = 2000,
    seed: int = 20261118,
    micro_aro: np.ndarray | None = None,
) -> dict:
    """Subject-block paired bootstrap (B=2000) using global pre-sorting + bincount weights (~100x faster on 887k epochs)."""
    from colab_phase4_utils import matched_recall_metrics

    uniq, sub_int = np.unique(SUB, return_inverse=True)
    n_u = len(uniq)
    sub_idx = [np.flatnonzero(sub_int == i) for i in range(n_u)]
    order_pos = [i for i, idx in enumerate(sub_idx) if target_pos[idx].sum() > 0]

    def _sub_acr(sc, idx):
        return matched_recall_metrics(
            sc[idx], target_pos[idx], target_pos[idx], r_arousal[idx], r_leave[idx],
            recall_level, micro_aro=micro_aro[idx] if micro_aro is not None else None,
        )["acr"]

    wins_acr = sum(int(_sub_acr(score_cand, sub_idx[i]) < _sub_acr(score_base, sub_idx[i])) for i in order_pos)

    tp_b = target_pos.astype(np.int64)
    aro_b = r_arousal.astype(np.int64)
    lve_b = r_leave.astype(np.int64)
    mic_b = micro_aro.astype(np.int64) if micro_aro is not None else np.zeros_like(tp_b)

    def _prep_sorted(sc):
        ord_i = np.argsort(-sc, kind="mergesort")
        return sub_int[ord_i], tp_b[ord_i], aro_b[ord_i], lve_b[ord_i], mic_b[ord_i]

    b_sub, b_tp, b_aro, b_lve, b_mic = _prep_sorted(score_base)
    c_sub, c_tp, c_aro, c_lve, c_mic = _prep_sorted(score_cand)
    sub_pos_cnt = np.bincount(sub_int, weights=tp_b, minlength=n_u).astype(np.int64)

    def _eval_sorted(w: np.ndarray, s_arr, tp_s, aro_s, lve_s, mic_s, need_tp: int):
        wt = w[s_arr]
        tp_cum = np.cumsum(wt * tp_s)
        hit = min(int(np.searchsorted(tp_cum, need_tp, side="left")), len(wt) - 1)
        w_sel = wt[: hit + 1]
        denom = float(w_sel.sum())
        return (
            float((w_sel * aro_s[: hit + 1]).sum() / denom),
            float((w_sel * lve_s[: hit + 1]).sum() / denom),
            float((w_sel * mic_s[: hit + 1]).sum() / denom),
        )

    rng = np.random.default_rng(seed)
    d_acr, d_lve, d_mic = [], [], []
    for _ in range(B):
        draw = rng.integers(0, n_u, size=n_u)
        w = np.bincount(draw, minlength=n_u)
        tot_tp = int((w * sub_pos_cnt).sum())
        if tot_tp == 0:
            continue
        need_tp = int(np.ceil(recall_level * tot_tp))
        ab, lb, mb = _eval_sorted(w, b_sub, b_tp, b_aro, b_lve, b_mic, need_tp)
        ac, lc, mc = _eval_sorted(w, c_sub, c_tp, c_aro, c_lve, c_mic, need_tp)
        d_acr.append((ac - ab) * 100.0)
        d_lve.append((lc - lb) * 100.0)
        if micro_aro is not None:
            d_mic.append((mc - mb) * 100.0)

    out = {
        "wins_acr": f"{wins_acr}/{len(order_pos)}",
        "d_acr_pp_mean": float(np.mean(d_acr)),
        "d_acr_pp_ci": [float(np.percentile(d_acr, 2.5)), float(np.percentile(d_acr, 97.5))],
        "p_acr_improved": float(np.mean(np.array(d_acr) < 0.0)),
        "d_leave_pp_mean": float(np.mean(d_lve)),
        "d_leave_pp_ci": [float(np.percentile(d_lve, 2.5)), float(np.percentile(d_lve, 97.5))],
        "p_leave_improved": float(np.mean(np.array(d_lve) < 0.0)),
    }
    if micro_aro is not None and d_mic:
        out["d_micro_pp_mean"] = float(np.mean(d_mic))
        out["d_micro_pp_ci"] = [float(np.percentile(d_mic, 2.5)), float(np.percentile(d_mic, 97.5))]
        out["p_micro_improved"] = float(np.mean(np.array(d_mic) < 0.0))
    return out


def compute_phenotypes_with_counts(Y: np.ndarray, REC: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    from colab_phase4_utils import recording_spans

    spans = recording_spans(REC)
    se_vals, n3_vals, frag_vals, rec_stats = [], [], [], []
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
    n_se = n_n3 = n_fr = 0
    for a, b, se, n3, frag in rec_stats:
        if se < 70.0:
            m_low_se[a:b] = True; n_se += 1
        if n3 < 5.0:
            m_low_n3[a:b] = True; n_n3 += 1
        if frag >= med_frag:
            m_hi_frag[a:b] = True; n_fr += 1
    masks = {"low_se_lt70": m_low_se, "low_n3_lt5": m_low_n3, "high_frag_ge_med": m_hi_frag}
    meta = {
        "n_nights_total": len(spans),
        "median_frag_per_h": round(med_frag, 3),
        "low_se_lt70_nights": n_se,
        "low_n3_lt5_nights": n_n3,
        "high_frag_ge_med_nights": n_fr,
    }
    return masks, meta


def eval_budget_nightly_with_micro(
    score: np.ndarray,
    thr: float,
    Y: np.ndarray,
    REC: np.ndarray,
    r_aro: np.ndarray,
    r_lve: np.ndarray,
    sust: np.ndarray,
    micro_aro: np.ndarray,
    budget: int = 40,
    cooldown: int = 1,
) -> dict:
    from colab_phase4_utils import recording_spans

    tot_trig = tot_safe = tot_sust = tot_aro = tot_mic = tot_lve = tot_fp = n_recs = 0
    low5_trigs, low5_aros, low5_mics = [], [], []
    safe = ((Y == 3) & (r_aro == 0)).astype(np.int64)
    for a, b in recording_spans(REC):
        n_recs += 1
        is_low5 = 100.0 * float(np.mean(Y[a:b] == 3)) < 5.0
        rem, last_t, r_trig, r_aro_rec, r_mic_rec = budget, -(10**9), 0, 0, 0
        for t in range(b - a):
            if rem <= 0:
                break
            if t - last_t <= cooldown:
                continue
            if score[a + t] >= thr:
                rem -= 1
                last_t = t
                r_trig += 1
                tot_trig += 1
                tot_safe += int(safe[a + t])
                tot_sust += int(sust[a + t])
                tot_aro += int(r_aro[a + t])
                tot_mic += int(micro_aro[a + t])
                tot_lve += int(r_lve[a + t])
                tot_fp += int(Y[a + t] != 3)
                r_aro_rec += int(r_aro[a + t])
                r_mic_rec += int(micro_aro[a + t])
        if is_low5:
            low5_trigs.append(r_trig)
            low5_aros.append(r_aro_rec)
            low5_mics.append(r_mic_rec)
    return {
        "threshold_applied": float(thr),
        "budget": budget,
        "cooldown": cooldown,
        "n_recs": n_recs,
        "triggers_total": int(tot_trig),
        "triggers_per_night": float(tot_trig / max(n_recs, 1)),
        "safe_hits_per_night": float(tot_safe / max(n_recs, 1)),
        "sust_hits_per_night": float(tot_sust / max(n_recs, 1)),
        "macro_acr": float(tot_aro / max(tot_trig, 1)),
        "micro_acr": float(tot_mic / max(tot_trig, 1)),
        "leave_n3_rate": float(tot_lve / max(tot_trig, 1)),
        "non_n3_fp": float(tot_fp / max(tot_trig, 1)),
        "n_low5_recs": len(low5_trigs),
        "low5_false_triggers_per_night": float(np.mean(low5_trigs)) if low5_trigs else 0.0,
        "low5_arousals_per_night": float(np.mean(low5_aros)) if low5_aros else 0.0,
        "low5_micro_arousals_per_night": float(np.mean(low5_mics)) if low5_mics else 0.0,
    }


def run_stage1_existing_chunks(drive_dir: Path, thr_json_path: Path, out_dir: Path) -> Path:
    """CPU-only aggregation over existing 50 MGH chunks for M4 + M5 (Low-N3 FP + exact subgroup n)."""
    out_p = out_dir / "revision_mgh_m4_m5_chunks.json"
    if out_p.exists():
        print(f"[Stage 1] Existing {out_p} found; skipping.", flush=True)
        return out_p

    t0 = time.monotonic()
    chunk_files = sorted((drive_dir / "mgh_chunks").glob("chunk_*.npz"))
    assert len(chunk_files) == 50, f"Expected 50 existing chunks under {drive_dir / 'mgh_chunks'}, got {len(chunk_files)}"
    isruc_thrs = json.loads(thr_json_path.read_text(encoding="utf-8"))

    meta_keys = ("Y", "SUB", "REC", "v4", "r_aro4", "r_lve4", "safe_n3", "sust_n3", "micro_h4", "micro_h4_scored")
    agg_meta = {k: [] for k in meta_keys}
    tk_keys = ("P_2b", "P_clc", "P_cal", "joint_probs", "b4_safe", "b4_sust")
    agg_tk = {tk: {k: [] for k in tk_keys} for tk in ("isruc_tiny", "isruc_cbramod")}

    for cf in chunk_files:
        d = np.load(cf, allow_pickle=False)
        for k in meta_keys:
            agg_meta[k].append(d[k])
        for tk in ("isruc_tiny", "isruc_cbramod"):
            for k in tk_keys:
                agg_tk[tk][k].append(d[f"{tk}_{k}"].astype(np.float32))

    Y = np.concatenate(agg_meta["Y"])
    REC = np.concatenate(agg_meta["REC"])
    v4 = np.concatenate(agg_meta["v4"])
    micro_ok = np.concatenate(agg_meta["micro_h4_scored"])
    v4_m = v4 & micro_ok

    Ym = Y[v4_m]
    RECm = REC[v4_m]
    aro_m = np.concatenate(agg_meta["r_aro4"]).astype(np.int64)[v4_m]
    lve_m = np.concatenate(agg_meta["r_lve4"]).astype(np.int64)[v4_m]
    mic_m = np.concatenate(agg_meta["micro_h4"]).astype(np.int64)[v4_m]
    sn3_m = np.concatenate(agg_meta["safe_n3"]).astype(np.int64)[v4_m]
    sun3_m = np.concatenate(agg_meta["sust_n3"]).astype(np.int64)[v4_m]

    masks_full, meta_full = compute_phenotypes_with_counts(Y, REC)
    masks_v4m, meta_v4m = compute_phenotypes_with_counts(Ym, RECm)

    subgroup_counts = {"full_staging": meta_full, "valid_h4_micro": meta_v4m, "subgroups": {}}
    for sg in ("low_se_lt70", "low_n3_lt5", "high_frag_ge_med"):
        mf, mv = masks_full[sg], masks_v4m[sg]
        subgroup_counts["subgroups"][sg] = {
            "n_nights_full": len(set(REC[mf].tolist())) if mf.any() else 0,
            "n_epochs_full": int(mf.sum()),
            "n_non_n3_epochs_full": int(np.sum(Y[mf] != 3)) if mf.any() else 0,
            "n_nights_h4m": len(set(RECm[mv].tolist())) if mv.any() else 0,
            "n_epochs_h4m": int(mv.sum()),
            "n_safe_n3_h4m": int(sn3_m[mv].sum()) if mv.any() else 0,
            "n_sust_n3_h4m": int(sun3_m[mv].sum()) if mv.any() else 0,
        }

    m_low5_full = masks_full["low_n3_lt5"]
    res = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_calls": 0,
        "n_records": len(set(REC.tolist())),
        "n_epochs_total": int(len(Y)),
        "n_epochs_v4m": int(v4_m.sum()),
        "subgroup_counts": subgroup_counts,
        "backbones": {},
    }

    m_low5_v4m = masks_v4m["low_n3_lt5"]
    for tk in ("isruc_tiny", "isruc_cbramod"):
        P2b = np.concatenate(agg_tk[tk]["P_2b"]).astype(np.float64)
        Pclc = np.concatenate(agg_tk[tk]["P_clc"]).astype(np.float64)
        Pcal = np.concatenate(agg_tk[tk]["P_cal"]).astype(np.float64)
        jp_m = np.concatenate(agg_tk[tk]["joint_probs"]).astype(np.float64)[v4_m]
        b4s_m = np.concatenate(agg_tk[tk]["b4_safe"]).astype(np.float64)[v4_m]
        pcal_m = Pcal[v4_m]

        low5_fp_table1 = {}
        for mname, pr in (("Probe2B", P2b), ("FixedCLC", Pclc), ("V1_StaticAlign_Guard50", Pcal)):
            fp = int(np.sum((pr[m_low5_full].argmax(-1) == 3) & (Y[m_low5_full] != 3)))
            fp_rate = float(fp / max(int(np.sum(Y[m_low5_full] != 3)), 1))
            low5_fp_table1[mname] = {
                "n3_fp_count": fp,
                "n3_fp_pct_non_n3": round(fp_rate * 100.0, 3),
                "n_low5_nights": subgroup_counts["subgroups"]["low_n3_lt5"]["n_nights_full"],
                "n_low5_epochs": int(m_low5_full.sum()),
            }

        # Subgroup R70 (matched recall) with exact Micro-ACR on Low-N3, Low-SE, High-Frag
        from colab_phase4_utils import matched_recall_metrics
        sg_r70 = {}
        for sg in ("low_se_lt70", "low_n3_lt5", "high_frag_ge_med"):
            mv = masks_v4m[sg]
            sg_r70[sg] = {
                "n_nights": subgroup_counts["subgroups"][sg]["n_nights_h4m"],
                "n_epochs": int(mv.sum()),
                "n_safe_n3": int(sn3_m[mv].sum()),
            }
            for mk, sc_s, sc_u in (
                ("B2_ConfSweep", pcal_m[:, 3], pcal_m[:, 3]),
                ("B4_ScalarLR", b4s_m, np.concatenate(agg_tk[tk]["b4_sust"]).astype(np.float64)[v4_m]),
                ("T3_Bal32_Gated_joint", jp_m[:, 0], jp_m[:, 1]),
            ):
                ms = matched_recall_metrics(sc_s[mv], sn3_m[mv], Ym[mv], aro_m[mv], lve_m[mv], 0.70, micro_aro=mic_m[mv])
                mu = matched_recall_metrics(sc_u[mv], sun3_m[mv], Ym[mv], aro_m[mv], lve_m[mv], 0.70, micro_aro=mic_m[mv])
                sg_r70[sg][mk] = {
                    "safe_macro_acr": ms["acr"],
                    "safe_micro_acr": ms["micro_acr"],
                    "sust_leave_n3": mu["leave_n3_rate"],
                    "sust_micro_acr": mu["micro_acr"],
                }

        mt = isruc_thrs["tracks"][tk]["five_fold_mean"]
        b40_sim = {
            "B2_naive_p050": eval_budget_nightly_with_micro(pcal_m[:, 3], 0.50, Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1),
            "B2_cal70": eval_budget_nightly_with_micro(pcal_m[:, 3], mt["b2_cal70_safe"], Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1),
            "B4_ScalarLR_cal70": eval_budget_nightly_with_micro(b4s_m, mt["b4_cal70_safe"], Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1),
            "T3_Bal32_Safe_cal70": eval_budget_nightly_with_micro(jp_m[:, 0], mt["T3_Bal32_Gated"]["thr_safe"], Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1),
            "T3_Bal32_Sust_cal70": eval_budget_nightly_with_micro(jp_m[:, 1], mt["T3_Bal32_Gated"]["thr_sust"], Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1),
        }

        res["backbones"][tk] = {
            "table1_low_n3_lt5_fp": low5_fp_table1,
            "subgroups_r70": sg_r70,
            "budgeted_nightly_B40_cd1": b40_sim,
            "isruc_thresholds_applied": mt,
        }
        print(
            f"[Stage 1 {tk}] Low-N3 FP (2B/CLC/V1) = {low5_fp_table1['Probe2B']['n3_fp_count']}/"
            f"{low5_fp_table1['FixedCLC']['n3_fp_count']}/{low5_fp_table1['V1_StaticAlign_Guard50']['n3_fp_count']} | "
            f"B40 T3_Safe Micro-ACR={b40_sim['T3_Bal32_Safe_cal70']['micro_acr']*100:.2f}% "
            f"(vs B2_cal70 {b40_sim['B2_cal70']['micro_acr']*100:.2f}%)",
            flush=True,
        )

    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Stage 1 Saved] {out_p} in {time.monotonic()-t0:.1f}s", flush=True)
    return out_p


def run_stage2_full_m1_m5(work_dir: Path, rev_dir: Path, out_dir: Path, thr_json_path: Path, batch_size: int) -> Path:
    from colab_backbones import CausalCBraModSleepNet, CausalTinySleepNet
    from colab_phase4_utils import (
        boot_diff_fast,
        bootstrap_matched_recall,
        eval_probs,
        eval_risk_bin,
        matched_recall_metrics,
    )
    from colab_run_c2_physionet2018_mgh import S3_BASE, _download_and_parse_batch, download_file
    from colab_sequence_heads import build_sequence_head

    t_all = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"[Stage 2 A100] device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})", flush=True)

    sealed_ckpt_dir = work_dir / "isruc_phase4_ckpts"
    rev_ckpt_dir = rev_dir / "isruc_ablation_ckpts"
    tiers = ("T1_LocalSeq", "T2_PlusUltradian", "T3_FIFO32_Gated", "T3_Bal32_Gated")

    models = {tk: [] for tk in ("isruc_tiny", "isruc_cbramod")}
    for tk, kind, r2_sub in (("isruc_tiny", "tinysleepnet", "r2c_isruc_s1_tinysleepnet"), ("isruc_cbramod", "cbramod", "r2c_isruc_s1_cbramod")):
        for f in range(5):
            bb_saved = torch.load(work_dir / "isruc_bb_ckpts" / r2_sub / f"fold{f}_best.pt", map_location="cpu", weights_only=False)
            bb = CausalTinySleepNet(in_ch=6, emb_dim=256, hidden_dim=128, num_classes=5).to(device) if kind == "tinysleepnet" else CausalCBraModSleepNet(in_ch=6, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
            bb.load_state_dict(bb_saved["model"], strict=True)
            bb.eval()

            cls_layer = bb.head if kind == "tinysleepnet" else bb.classifier
            W_cls = cls_layer.weight.detach().cpu().numpy().astype(np.float64)
            b_cls = cls_layer.bias.detach().cpu().numpy().astype(np.float64)

            fc_sealed = torch.load(sealed_ckpt_dir / f"{tk}_f{f}_T3_Bal32_Gated.pt", map_location="cpu", weights_only=False)
            cpu_meta = dict(mu_train=fc_sealed["mu_train"], pi_train=fc_sealed["pi_train"], scalers=fc_sealed["scalers"], W=W_cls, b=b_cls)
            for bk in ("b4_safe_mu", "b4_safe_sd", "b4_safe_w", "b4_safe_b", "b4_sust_mu", "b4_sust_sd", "b4_sust_w", "b4_sust_b"):
                cpu_meta[bk] = fc_sealed[bk]

            fc_dict = {}
            for tr in tiers:
                use_t2 = tr != "T1_LocalSeq"
                use_t3 = tr in ("T3_FIFO32_Gated", "T3_Bal32_Gated")
                fc_obj = fc_sealed if tr == "T3_Bal32_Gated" else torch.load(rev_ckpt_dir / f"{tk}_f{f}_{tr}.pt", map_location="cpu", weights_only=False)
                fc = build_sequence_head("CausalGRU", use_t2=use_t2, use_t3=use_t3).to(device)
                fc.load_state_dict(fc_obj["model"], strict=True)
                fc.eval()
                fc_dict[tr] = fc

            models[tk].append((bb, cpu_meta, fc_dict))

    chunk_dir = out_dir / "mgh_rev_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    rec_txt = Path("/tmp/mgh_RECORDS.txt")
    download_file(f"{S3_BASE}/RECORDS", rec_txt)
    rec_ids = [line.strip().strip("/").split("/")[-1] for line in rec_txt.read_text().splitlines() if line.strip()]

    pending_batches = []
    for b_idx in range(0, len(rec_ids), batch_size):
        cf = chunk_dir / f"rev_chunk_{b_idx:04d}.npz"
        if not cf.exists():
            pending_batches.append((b_idx, rec_ids[b_idx : b_idx + batch_size]))

    n_cpu = os.cpu_count() or 4
    n_parse = min(5, max(2, n_cpu // 2))
    n_feat = min(5, max(2, n_cpu - n_parse))
    print(f"[Stage 2] Total records={len(rec_ids)} | Pending batches={len(pending_batches)} | CPU={n_cpu} (parse={n_parse}, feat={n_feat})", flush=True)

    tk_keys = (
        "P_2b", "P_clc", "P_cal", "P_t3a", "P_lame", "b4_safe", "b4_sust",
        "T1_LocalSeq_joint_probs", "T1_LocalSeq_risk_probs",
        "T2_PlusUltradian_joint_probs", "T2_PlusUltradian_risk_probs",
        "T3_FIFO32_Gated_joint_probs", "T3_FIFO32_Gated_risk_probs",
        "T3_Bal32_Gated_joint_probs", "T3_Bal32_Gated_risk_probs",
    )

    skipped = []
    if pending_batches:
        with (
            ProcessPoolExecutor(max_workers=n_parse) as parse_pool,
            ProcessPoolExecutor(max_workers=n_feat) as feat_pool,
            ThreadPoolExecutor(max_workers=1) as prefetch_ex,
        ):
            cur_fut = prefetch_ex.submit(_download_and_parse_batch, pending_batches[0][1], Path(f"/tmp/mgh_rev_batch_{pending_batches[0][0]:04d}"), parse_pool)
            for bi, (b_idx, batch) in enumerate(pending_batches):
                ok_list, skip_list = cur_fut.result()
                skipped.extend(skip_list)
                if bi + 1 < len(pending_batches):
                    nxt_idx, nxt_batch = pending_batches[bi + 1]
                    cur_fut = prefetch_ex.submit(_download_and_parse_batch, nxt_batch, Path(f"/tmp/mgh_rev_batch_{nxt_idx:04d}"), parse_pool)

                cf = chunk_dir / f"rev_chunk_{b_idx:04d}.npz"
                pack = {tk: {k: [] for k in tk_keys} for tk in models}
                meta_l = {k: [] for k in ("Y", "SUB", "REC", "v4", "r_aro4", "r_lve4", "safe_n3", "sust_n3", "micro_h4", "micro_h4_scored")}

                for parsed in ok_list:
                    rec_id = parsed["rec_id"]
                    N = len(parsed["Y"])
                    REC = np.array([rec_id] * N)
                    tgt = parsed["tgt"]
                    meta_l["Y"].append(parsed["Y"])
                    meta_l["SUB"].append(REC)
                    meta_l["REC"].append(REC)
                    meta_l["v4"].append(tgt["valid_h4"])
                    meta_l["r_aro4"].append(tgt["risk_y"][:, 1].astype(np.int8))
                    meta_l["r_lve4"].append(tgt["risk_y"][:, 3].astype(np.int8))
                    meta_l["safe_n3"].append(tgt["joint_y"][:, 0].astype(np.int8))
                    meta_l["sust_n3"].append(tgt["joint_y"][:, 1].astype(np.int8))
                    meta_l["micro_h4"].append(parsed["MICRO_H4"].astype(np.int8))
                    meta_l["micro_h4_scored"].append(parsed["MICRO_H4_SCORED"])

                    X_raw, orig = parsed["X"], parsed["ORIG_IDX"]
                    x100 = X_raw.reshape(N, 6, 3000, 2).mean(axis=-1)
                    mu100 = x100.mean(axis=-1, keepdims=True)
                    sd100 = x100.std(axis=-1, keepdims=True)
                    xin_by_kind = {
                        "tinysleepnet": np.clip((x100 - mu100) / np.maximum(sd100, 1e-5), -10.0, 10.0).astype(np.float32, copy=False),
                        "cbramod": np.clip(X_raw / 100.0, -15.0, 15.0).reshape(N, 6, 30, 200).astype(np.float32, copy=False),
                    }

                    for tk, kind in (("isruc_tiny", "tinysleepnet"), ("isruc_cbramod", "cbramod")):
                        xin_pre = xin_by_kind[kind]
                        prep_tasks = []
                        for fi, (bb, cpu_meta, _) in enumerate(models[tk]):
                            H_r, Z2B_r, F2B_r = encode_mgh_record_with_feat(X_raw, orig, bb, kind, device, xin_pre=xin_pre)
                            prep_tasks.append((fi, H_r, Z2B_r, F2B_r, rec_id, orig, parsed["SWA_REL"], parsed["SWA_ABS"], parsed["HF_REL"], cpu_meta))

                        prepped_folds = list(feat_pool.map(_prep_rev_fold_cpu_worker, prep_tasks))
                        ens_acc = {k: [] for k in tk_keys}
                        for prepped in prepped_folds:
                            fi = prepped[0]
                            ev_r = forward_4tiers_prepped(prepped, models[tk][fi][2], device)
                            for k in tk_keys:
                                ens_acc[k].append(ev_r[k])
                        for k in tk_keys:
                            pack[tk][k].append(np.mean(ens_acc[k], axis=0).astype(np.float16 if ("probs" in k or "P_" in k) else np.float32))

                if meta_l["Y"]:
                    save_d = {k: np.concatenate(v) for k, v in meta_l.items()}
                    for tk in models:
                        for k in tk_keys:
                            save_d[f"{tk}_{k}"] = np.concatenate(pack[tk][k])
                    np.savez(cf, **save_d)
                print(
                    f"  [MGH Rev Batch {b_idx:04d}..{min(b_idx+len(batch), len(rec_ids))-1:04d}] "
                    f"ok={len(ok_list)}/{len(batch)} saved {cf.name}, t={time.monotonic()-t_all:.1f}s",
                    flush=True,
                )

    # Final aggregation over all 50 chunks
    chunk_files = sorted(chunk_dir.glob("rev_chunk_*.npz"))
    assert len(chunk_files) == 50, f"Expected 50 rev_chunk files, got {len(chunk_files)}"
    meta_keys = ("Y", "SUB", "REC", "v4", "r_aro4", "r_lve4", "safe_n3", "sust_n3", "micro_h4", "micro_h4_scored")
    agg_meta = {k: [] for k in meta_keys}
    agg_tk = {tk: {k: [] for k in tk_keys} for tk in ("isruc_tiny", "isruc_cbramod")}
    for cf in chunk_files:
        d = np.load(cf, allow_pickle=False)
        for k in meta_keys:
            agg_meta[k].append(d[k])
        for tk in ("isruc_tiny", "isruc_cbramod"):
            for k in tk_keys:
                agg_tk[tk][k].append(d[f"{tk}_{k}"].astype(np.float32))

    Y = np.concatenate(agg_meta["Y"])
    SUB = np.concatenate(agg_meta["SUB"])
    REC = np.concatenate(agg_meta["REC"])
    v4 = np.concatenate(agg_meta["v4"])
    micro_ok = np.concatenate(agg_meta["micro_h4_scored"])
    v4_m = v4 & micro_ok

    Ym, SUBm, RECm = Y[v4_m], SUB[v4_m], REC[v4_m]
    aro_m = np.concatenate(agg_meta["r_aro4"]).astype(np.int64)[v4_m]
    lve_m = np.concatenate(agg_meta["r_lve4"]).astype(np.int64)[v4_m]
    mic_m = np.concatenate(agg_meta["micro_h4"]).astype(np.int64)[v4_m]
    sn3_m = np.concatenate(agg_meta["safe_n3"]).astype(np.int64)[v4_m]
    sun3_m = np.concatenate(agg_meta["sust_n3"]).astype(np.int64)[v4_m]

    masks_full, meta_full = compute_phenotypes_with_counts(Y, REC)
    m_low5_full = masks_full["low_n3_lt5"]
    isruc_thrs = json.loads(thr_json_path.read_text(encoding="utf-8"))

    res = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_calls": 0,
        "n_records_evaluated": len(set(REC.tolist())),
        "n_epochs_total": int(len(Y)),
        "n_epochs_v4m": int(v4_m.sum()),
        "n_skipped": len(skipped),
        "backbones": {},
    }

    for tk in ("isruc_tiny", "isruc_cbramod"):
        P2b = np.concatenate(agg_tk[tk]["P_2b"]).astype(np.float64)
        Pclc = np.concatenate(agg_tk[tk]["P_clc"]).astype(np.float64)
        Pcal = np.concatenate(agg_tk[tk]["P_cal"]).astype(np.float64)
        Pt3a = np.concatenate(agg_tk[tk]["P_t3a"]).astype(np.float64)
        Plame = np.concatenate(agg_tk[tk]["P_lame"]).astype(np.float64)
        b4s_m = np.concatenate(agg_tk[tk]["b4_safe"]).astype(np.float64)[v4_m]
        b4u_m = np.concatenate(agg_tk[tk]["b4_sust"]).astype(np.float64)[v4_m]

        def _low5_fp(pr: np.ndarray) -> dict:
            fp = int(np.sum((pr[m_low5_full].argmax(-1) == 3) & (Y[m_low5_full] != 3)))
            den = max(int(np.sum(Y[m_low5_full] != 3)), 1)
            return {"count": fp, "pct_non_n3": round(100.0 * fp / den, 3)}

        staging_tta = {
            "Probe2B": {**eval_probs(P2b, Y), "low5_n3_fp": _low5_fp(P2b)},
            "FixedCLC": {**eval_probs(Pclc, Y), "low5_n3_fp": _low5_fp(Pclc)},
            "V1_StaticAlign_Guard50": {**eval_probs(Pcal, Y), "low5_n3_fp": _low5_fp(Pcal)},
            "CausalT3A": {**eval_probs(Pt3a, Y), "low5_n3_fp": _low5_fp(Pt3a)},
            "CausalLAME": {**eval_probs(Plame, Y), "low5_n3_fp": _low5_fp(Plame)},
            "boot_v1_vs_2b": boot_diff_fast(P2b, Pcal, Y, SUB),
            "boot_v1_vs_t3a": boot_diff_fast(Pt3a, Pcal, Y, SUB),
            "boot_v1_vs_lame": boot_diff_fast(Plame, Pcal, Y, SUB),
        }

        pcal_m = Pcal[v4_m]
        m_pn3 = pcal_m[:, 3] >= 0.50
        sc_safe = {"B2_ConfSweep": pcal_m[:, 3], "B4_ScalarLR": b4s_m}
        sc_sust = {"B2_ConfSweep": pcal_m[:, 3], "B4_ScalarLR": b4u_m}
        risk_res = {}
        for tr in tiers:
            jp = np.concatenate(agg_tk[tk][f"{tr}_joint_probs"]).astype(np.float64)[v4_m]
            rp = np.concatenate(agg_tk[tk][f"{tr}_risk_probs"]).astype(np.float64)[v4_m]
            sc_safe[f"{tr}_joint"] = jp[:, 0]
            sc_sust[f"{tr}_joint"] = jp[:, 1]
            risk_res[tr] = {
                "aroH4_predN3": eval_risk_bin(aro_m[m_pn3], rp[m_pn3, 1]),
                "lveH4_predN3": eval_risk_bin(lve_m[m_pn3], rp[m_pn3, 3]),
            }

        safe_curves = {
            mk: {f"rec_{int(rl*100)}": matched_recall_metrics(sc, sn3_m, Ym, aro_m, lve_m, rl, micro_aro=mic_m) for rl in (0.50, 0.70, 0.80)}
            for mk, sc in sc_safe.items()
        }
        sust_curves = {
            mk: {f"rec_{int(rl*100)}": matched_recall_metrics(sc, sun3_m, Ym, aro_m, lve_m, rl, micro_aro=mic_m) for rl in (0.50, 0.70, 0.80)}
            for mk, sc in sc_sust.items()
        }

        boot_pairs = {}
        for cname, base_k, cand_k in (
            ("T3Bal_vs_B2", "B2_ConfSweep", "T3_Bal32_Gated_joint"),
            ("T3Bal_vs_B4", "B4_ScalarLR", "T3_Bal32_Gated_joint"),
            ("T3Bal_vs_T1", "T1_LocalSeq_joint", "T3_Bal32_Gated_joint"),
            ("T3Bal_vs_T2", "T2_PlusUltradian_joint", "T3_Bal32_Gated_joint"),
            ("T3Bal_vs_T3FIFO", "T3_FIFO32_Gated_joint", "T3_Bal32_Gated_joint"),
            ("T2_vs_T1", "T1_LocalSeq_joint", "T2_PlusUltradian_joint"),
        ):
            boot_pairs[cname] = {
                "safe": bootstrap_matched_recall_fast(sc_safe[base_k], sc_safe[cand_k], sn3_m, aro_m, lve_m, SUBm, 0.70, B=2000, micro_aro=mic_m),
                "sust": bootstrap_matched_recall_fast(sc_sust[base_k], sc_sust[cand_k], sun3_m, aro_m, lve_m, SUBm, 0.70, B=2000, micro_aro=mic_m),
            }

        # Zero-shot B=40 sim across all 4 tiers too!
        mt = isruc_thrs["tracks"][tk]["five_fold_mean"]
        b40_all = {
            "B2_naive_p050": eval_budget_nightly_with_micro(pcal_m[:, 3], 0.50, Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1),
            "B2_cal70": eval_budget_nightly_with_micro(pcal_m[:, 3], mt["b2_cal70_safe"], Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1),
            "B4_ScalarLR_cal70": eval_budget_nightly_with_micro(b4s_m, mt["b4_cal70_safe"], Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1),
        }
        for tr in tiers:
            b40_all[f"{tr}_Safe_cal70"] = eval_budget_nightly_with_micro(sc_safe[f"{tr}_joint"], mt[tr]["thr_safe"], Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1)
            b40_all[f"{tr}_Sust_cal70"] = eval_budget_nightly_with_micro(sc_sust[f"{tr}_joint"], mt[tr]["thr_sust"], Ym, RECm, aro_m, lve_m, sun3_m, mic_m, 40, 1)

        res["backbones"][tk] = {
            "cur_staging_and_tta": staging_tta,
            "risk_pred_n3_ge_050": risk_res,
            "safe_curves": safe_curves,
            "sust_curves": sust_curves,
            "bootstrap_rec70_4tiers": boot_pairs,
            "budgeted_nightly_B40_cd1": b40_all,
        }
        t3m = safe_curves["T3_Bal32_Gated_joint"]["rec_70"]["micro_acr"] * 100.0
        t2m = safe_curves["T2_PlusUltradian_joint"]["rec_70"]["micro_acr"] * 100.0
        t1m = safe_curves["T1_LocalSeq_joint"]["rec_70"]["micro_acr"] * 100.0
        b2m = safe_curves["B2_ConfSweep"]["rec_70"]["micro_acr"] * 100.0
        print(
            f"[Stage 2 {tk}] V1 MF1={staging_tta['V1_StaticAlign_Guard50']['macro_f1']*100:.2f}% "
            f"T3A={staging_tta['CausalT3A']['macro_f1']*100:.2f}% LAME={staging_tta['CausalLAME']['macro_f1']*100:.2f}% | "
            f"Safe-R70 Micro-ACR: B2={b2m:.2f}% T1={t1m:.2f}% T2={t2m:.2f}% T3={t3m:.2f}%",
            flush=True,
        )

    out_full = out_dir / "revision_mgh_m1_m5_full.json"
    out_full.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return out_full


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--rev-dir", required=True)
    ap.add_argument("--drive-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--stage1-only", action="store_true")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    rev_dir = Path(args.rev_dir)
    drive_dir = Path(args.drive_dir)
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))

    from colab_phase4_utils import sha256_file

    thr_p = rev_dir / "isruc_train_thresholds.json"
    out_dir = drive_dir
    try:
        test_p = drive_dir / ".rev_write_test"
        test_p.write_text("ok", encoding="utf-8")
        test_p.unlink()
    except (OSError, PermissionError) as exc:
        out_dir = Path("/content/drive/MyDrive/EEG_Paper2_Phase4_Outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Revision] {drive_dir} is read-only ({exc}); writing outputs to {out_dir}", flush=True)

    s1_p = run_stage1_existing_chunks(drive_dir, thr_p, out_dir)
    if args.stage1_only:
        return

    s2_p = run_stage2_full_m1_m5(work_dir, rev_dir, out_dir, thr_p, args.batch_size)
    receipt = {
        "status": "SEALED_PAPER2_REVISION_MGH994",
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_calls": 0,
        "stage1_sha256": sha256_file(s1_p),
        "stage2_sha256": sha256_file(s2_p),
    }
    rcp_p = out_dir / "seal_receipt_revision_mgh.json"
    rcp_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[SEALED] {rcp_p}\n  stage1={receipt['stage1_sha256']}\n  stage2={receipt['stage2_sha256']}", flush=True)


if __name__ == "__main__":
    main()
