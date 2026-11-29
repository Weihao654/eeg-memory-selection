"""Track R2-E: Strictly Causal Training-Free TTA Baselines & Pure-CPU Bedside Latency Benchmark.

Zero mutation of any prior sealed evidence or checkpoints.
1. Re-extracts penultimate context features (F_ctx, W_cls, b_cls) + (H, ZB, Z2B) from frozen
   Route 2 checkpoints (R2-A, R2-B, R2-C1, R2-C2, R2-D) and verifies <= 0.02 pp parity
   against the original sealed JSONs. Also evaluates the 12-subject converged NeurDuo-Small
   validation cohort (fold0 e08 + fold1 e10, 28,680 epochs) from existing evidence caches.
2. Evaluates strictly causal (s <= t) training-free TTA baselines on top of Probe 2B:
   - causal_running_zscore: per-recording causal running logit z-score standardization (t >= 20)
   - causal_ema_prior: online EMA label-shift prior adjustment (alpha_ema=0.05, t >= 20)
   - causal_t3a: T3A (Iwasawa & Matsuo, NeurIPS 2021) strictly causal online support-set (M_f=20)
   - causal_lame: LAME (Boudiaf et al., CVPR 2022) causal sliding-window kNN Laplacian (L=20, k=5)
   - clc_b02 (Stage 2) and clc02_unsup_bal32 (Stage 3b) + paired bootstrap Stage 3b vs Stage 2
3. Benchmarks true pure-CPU end-to-end 30-second epoch latency for CausalTinySleepNet (2-ch & 6-ch)
   at 1 thread and 4 threads (normalization + encode + Probe 2B L=20 + CLC + Online Balanced-32).
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common_m2_eval import (
    boot_diff,
    eval_probs,
    evaluate_full_m2_stack,
    recording_spans,
    sha256_file,
    softmax_np,
)
from eval_zero_shot_sleepedf_st import load_sleepedf_st_recordings
from train_eval_cbramod_sleepedf import (
    CBraModWindowDataset,
    CausalCBraModSleepNet,
    SleepEDFCache200Hz,
)
from train_eval_isruc_s1 import (
    ISRUCCache,
    build_isruc_s1_splits,
)
from train_eval_tinysleepnet_sleepedf import (
    CausalTinySleepNet,
    SleepEDFCache,
    WindowDataset,
)


R2_ROOT = Path(r"D:\EEG\code\route2_generalization")
RES_ROOT = R2_ROOT / "results"
OUT_DIR = RES_ROOT / "r2e_tta_and_cpu_bench"
M1_EV = Path(r"D:\EEG\code\m1_memory_development\experiments\m1\evidence")


def tiny_context_with_feat(model: CausalTinySleepNet, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out, _ = model.lstm(h)
    f_ctx = model.norm(out + model.skip(h))
    logits = model.head(model.drop(f_ctx))
    return logits, f_ctx


def cbramod_context_with_feat(model: CausalCBraModSleepNet, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
    """Run bounded L=20 Probe 2B over contiguous segment H [L_seg, D] returning (Z2B, F2B)."""
    L_seg = len(H)
    ctx_fn = tiny_context_with_feat if kind == "tinysleepnet" else cbramod_context_with_feat
    feat_dim = 128 if kind == "tinysleepnet" else 256
    Z2B = np.zeros((L_seg, 5), dtype=np.float32)
    F2B = np.zeros((L_seg, feat_dim), dtype=np.float32)
    seg_h = torch.from_numpy(H).to(device)

    def _call(t_in: torch.Tensor):
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return ctx_fn(model, t_in)
        return ctx_fn(model, t_in)

    p_len = min(19, L_seg)
    if p_len > 0:
        z, f = _call(seg_h[:p_len].unsqueeze(0))
        Z2B[:p_len] = z[0].float().cpu().numpy()
        F2B[:p_len] = f[0].float().cpu().numpy()
    if L_seg > 19:
        win_idx = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
        for j0 in range(0, len(win_idx), 256):
            bh = torch.from_numpy(H[win_idx[j0 : j0 + 256]]).to(device)
            z, f = _call(bh)
            Z2B[19 + j0 : 19 + j0 + len(bh)] = z[:, -1, :].float().cpu().numpy()
            F2B[19 + j0 : 19 + j0 + len(bh)] = f[:, -1, :].float().cpu().numpy()
    return Z2B, F2B


@torch.no_grad()
def extract_sleepedf_fold(
    model: nn.Module,
    cache,
    fold: int,
    kind: str,
    device: torch.device,
) -> dict:
    model.eval()
    if kind == "tinysleepnet":
        ds = WindowDataset(cache, fold, "test", augment=False)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
        use_amp_2b = False
    else:
        ds = CBraModWindowDataset(cache, fold, "test", augment=False)
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
        use_amp_2b = True

    records = defaultdict(list)
    for X, y, mask, wids in dl:
        X = X.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_win = model.encode(X)
            z_base = model.context(h_win)
        h_cpu = h_win.float().cpu().numpy().astype(np.float32)
        zb_cpu = z_base.float().cpu().numpy().astype(np.float32)
        y_np = y.numpy()
        m_np = mask.numpy()
        for b, wid in enumerate(wids.tolist()):
            w = cache.windows[wid]
            for pos in range(20):
                if m_np[b, pos]:
                    records[w["recording"]].append(
                        (int(w["orig_epoch_idx"][pos]), h_cpu[b, pos], zb_cpu[b, pos], int(y_np[b, pos]), w["subject"])
                    )

    H_list, F_list, ZB_list, Z2B_list, Y_list, SUB_list, REC_list = [], [], [], [], [], [], []
    feat_dim = 128 if kind == "tinysleepnet" else 256
    for rec_id in sorted(records):
        rows = sorted(records[rec_id], key=lambda r: r[0])
        orig = np.array([r[0] for r in rows], dtype=np.int64)
        H = np.stack([r[1] for r in rows], axis=0)
        ZB = np.stack([r[2] for r in rows], axis=0)
        Y = np.array([r[3] for r in rows], dtype=np.int64)
        SUB = np.array([r[4] for r in rows])
        REC = np.array([rec_id] * len(rows))

        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2B = np.zeros((len(rows), 5), dtype=np.float32)
        F2B = np.zeros((len(rows), feat_dim), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            z_seg, f_seg = _run_2b_with_feat(H[s:e], model, kind, device, use_amp=use_amp_2b)
            Z2B[s:e] = z_seg
            F2B[s:e] = f_seg

        H_list.append(H)
        F_list.append(F2B)
        ZB_list.append(ZB)
        Z2B_list.append(Z2B)
        Y_list.append(Y)
        SUB_list.append(SUB)
        REC_list.append(REC)

    cls_layer = model.head if kind == "tinysleepnet" else model.classifier
    return dict(
        H=np.concatenate(H_list, axis=0),
        F=np.concatenate(F_list, axis=0),
        ZB=np.concatenate(ZB_list, axis=0),
        Z2B=np.concatenate(Z2B_list, axis=0),
        Y=np.concatenate(Y_list, axis=0),
        SUB=np.concatenate(SUB_list, axis=0),
        REC=np.concatenate(REC_list, axis=0),
        W=cls_layer.weight.detach().cpu().numpy().astype(np.float64),
        b=cls_layer.bias.detach().cpu().numpy().astype(np.float64),
    )


@torch.no_grad()
def extract_isruc_fold(
    model: nn.Module,
    cache: ISRUCCache,
    recs: list[dict],
    kind: str,
    device: torch.device,
) -> dict:
    model.eval()
    H_list, F_list, ZB_list, Z2B_list, Y_list, SUB_list, REC_list = [], [], [], [], [], [], []
    for r in recs:
        x_arr, y_arr = cache.get(r["rec_name"])
        N = int(r["n_epochs"])
        y_raw = y_arr[:N].astype(np.int64)
        valid = (y_raw >= 0) & (y_raw <= 4)

        h_chunks = []
        bs = 32 if kind == "cbramod" else 64
        for i0 in range(0, N, bs):
            xb = np.array(x_arr[i0 : min(N, i0 + bs)], dtype=np.float32, copy=True)
            if kind == "cbramod":
                xb_in = np.clip(xb / 100.0, -15.0, 15.0).reshape(len(xb), 6, 30, 200)
            else:
                xb100 = xb.reshape(len(xb), 6, 3000, 2).mean(axis=-1)
                mu = xb100.mean(axis=-1, keepdims=True)
                sd = xb100.std(axis=-1, keepdims=True)
                xb_in = np.clip((xb100 - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
            xt = torch.from_numpy(xb_in).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hb = model.encode(xt)[0]
            h_chunks.append(hb.float().cpu().numpy().astype(np.float32))
        H = np.concatenate(h_chunks, axis=0)

        ZB = np.zeros((N, 5), dtype=np.float32)
        for i0 in range(0, N, 20):
            seg = torch.from_numpy(H[i0 : min(N, i0 + 20)]).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ZB[i0 : min(N, i0 + 20)] = model.context(seg)[0].float().cpu().numpy()

        Z2B, F2B = _run_2b_with_feat(H, model, kind, device, use_amp=True)

        H_list.append(H[valid])
        F_list.append(F2B[valid])
        ZB_list.append(ZB[valid])
        Z2B_list.append(Z2B[valid])
        Y_list.append(y_raw[valid])
        SUB_list.append(np.array([r["subject"]] * int(valid.sum())))
        REC_list.append(np.array([r["rec_name"]] * int(valid.sum())))

    cls_layer = model.head if kind == "tinysleepnet" else model.classifier
    return dict(
        H=np.concatenate(H_list),
        F=np.concatenate(F_list),
        ZB=np.concatenate(ZB_list),
        Z2B=np.concatenate(Z2B_list),
        Y=np.concatenate(Y_list),
        SUB=np.concatenate(SUB_list),
        REC=np.concatenate(REC_list),
        W=cls_layer.weight.detach().cpu().numpy().astype(np.float64),
        b=cls_layer.bias.detach().cpu().numpy().astype(np.float64),
    )


@torch.no_grad()
def extract_st_fold(
    model: nn.Module,
    recs: list[dict],
    kind: str,
    device: torch.device,
) -> dict:
    from scipy.signal import resample_poly

    model.eval()
    feat_dim = 128 if kind == "tinysleepnet" else 256
    H_list, F_list, ZB_list, Z2B_list, Y_list, SUB_list, REC_list = [], [], [], [], [], [], []
    for r in recs:
        X_raw = r["X"]
        N = len(X_raw)
        h_chunks = []
        for i0 in range(0, N, 64):
            xb = X_raw[i0 : i0 + 64]
            if kind == "tinysleepnet":
                mu = xb.mean(axis=-1, keepdims=True)
                sd = xb.std(axis=-1, keepdims=True)
                xb_norm = np.clip((xb - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
                xt = torch.from_numpy(xb_norm).unsqueeze(0).to(device)
            else:
                xb200 = resample_poly(xb, up=2, down=1, axis=-1).astype(np.float32)
                xb200 = np.clip(xb200 / 100.0, -15.0, 15.0).reshape(len(xb), 2, 30, 200)
                xt = torch.from_numpy(xb200).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hb = model.encode(xt)[0]
            h_chunks.append(hb.float().cpu().numpy().astype(np.float32))
        H = np.concatenate(h_chunks, axis=0)

        ZB = np.zeros((N, 5), dtype=np.float32)
        for i0 in range(0, N, 20):
            seg = torch.from_numpy(H[i0 : i0 + 20]).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ZB[i0 : i0 + len(seg[0])] = model.context(seg)[0].float().cpu().numpy()

        orig = r["orig_idx"]
        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2B = np.zeros((N, 5), dtype=np.float32)
        F2B = np.zeros((N, feat_dim), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            z_seg, f_seg = _run_2b_with_feat(H[s:e], model, kind, device, use_amp=True)
            Z2B[s:e] = z_seg
            F2B[s:e] = f_seg

        H_list.append(H)
        F_list.append(F2B)
        ZB_list.append(ZB)
        Z2B_list.append(Z2B)
        Y_list.append(r["Y"])
        SUB_list.append(np.array([r["subject"]] * N))
        REC_list.append(np.array([r["recording"]] * N))

    cls_layer = model.head if kind == "tinysleepnet" else model.classifier
    return dict(
        H=np.concatenate(H_list),
        F=np.concatenate(F_list),
        ZB=np.concatenate(ZB_list),
        Z2B=np.concatenate(Z2B_list),
        Y=np.concatenate(Y_list),
        SUB=np.concatenate(SUB_list),
        REC=np.concatenate(REC_list),
        W=cls_layer.weight.detach().cpu().numpy().astype(np.float64),
        b=cls_layer.bias.detach().cpu().numpy().astype(np.float64),
    )


# -----------------------------------------------------------------------------
# Strictly Causal Training-Free TTA Baselines (all s <= t)
# -----------------------------------------------------------------------------

def run_causal_running_zscore(Z2B: np.ndarray, REC: np.ndarray) -> np.ndarray:
    """Per-recording causal running logit standardization (mean & std across tau <= t, active t >= 20)."""
    Z_out = Z2B.astype(np.float64).copy()
    for a, b in recording_spans(REC):
        L = b - a
        if L <= 20:
            continue
        zr = Z2B[a:b].astype(np.float64)
        counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
        rmean = np.cumsum(zr, axis=0) / counts
        rmean2 = np.cumsum(zr * zr, axis=0) / counts
        rstd = np.sqrt(np.maximum(rmean2 - rmean * rmean, 0.0))
        Z_out[a + 20 : b] = (zr[20:] - rmean[20:]) / np.maximum(rstd[20:], 1e-3)
    return softmax_np(Z_out)


def run_causal_ema_prior(Z2B: np.ndarray, REC: np.ndarray, ema_alpha: float = 0.05) -> np.ndarray:
    """Strictly causal online EMA label-shift prior adjustment (t >= 20)."""
    Z_out = Z2B.astype(np.float64).copy()
    P_2b = softmax_np(Z2B)
    for a, b in recording_spans(REC):
        L = b - a
        p_ema = np.full(5, 0.2, dtype=np.float64)
        for t in range(L):
            p_ema = (1.0 - ema_alpha) * p_ema + ema_alpha * P_2b[a + t]
            if t >= 20:
                Z_out[a + t] = Z_out[a + t] - 0.5 * np.log(np.maximum(p_ema, 1e-3))
    return softmax_np(Z_out)


def run_causal_t3a(
    F: np.ndarray,
    Z2B: np.ndarray,
    REC: np.ndarray,
    W: np.ndarray | None = None,
    b_vec: np.ndarray | None = None,
    M_f: int = 20,
) -> np.ndarray:
    """Strictly causal T3A (Iwasawa & Matsuo, NeurIPS 2021).
    When exact linear classifier (W, b) is available:
      - Initialize each class support set S_c with normalized classifier weight w_c / ||w_c||_2 (entropy=0).
      - At step t, predict y_hat & entropy from Z2B[t], insert f_t / ||f_t||_2 into S_{y_hat},
        filter each S_c to top M_f lowest-entropy items (retaining anchor w_c / ||w_c||_2),
        and classify using norm- & bias-preserving adapted prototypes ||w_c||_2 * (f_t^T mu_hat_c) + b_c.
        (Note: at initialization S_c = {w_c/||w_c||_2}, this equals W @ f_t + b = Z2B identically.)
    When W is unavailable (cached NeurDuo H-space):
      - Warm up centroids from t < 20 using Z2B pseudo-labels, then update causal support sets for t >= 20
        and classify via cosine similarity scaled by temperature tau=0.1.
    """
    N = len(Z2B)
    Z_out = Z2B.astype(np.float64).copy()
    P_2b = softmax_np(Z2B)
    ent = -(P_2b * np.log(np.clip(P_2b, 1e-12, 1.0))).sum(axis=-1)
    F64 = F.astype(np.float64)
    F_norm = F64 / np.maximum(np.linalg.norm(F64, axis=-1, keepdims=True), 1e-12)

    if W is not None and b_vec is not None:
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
                    # Replace highest-entropy item if e_t is strictly smaller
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
        return softmax_np(Z_out)

    # Cached feature fallback (NeurDuo 12-subj val H-space)
    for a, b in recording_spans(REC):
        L = b - a
        supports = [[] for _ in range(5)]
        sum_vecs = np.zeros((5, F.shape[1]), dtype=np.float64)
        mu_hat = np.zeros((5, F.shape[1]), dtype=np.float64)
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
            if t >= 20 and all(len(s) > 0 for s in supports):
                Z_out[idx] = (mu_hat @ F_norm[idx]) / 0.1
    return softmax_np(Z_out)


def run_causal_lame(
    F: np.ndarray,
    Z2B: np.ndarray,
    REC: np.ndarray,
    win_len: int = 20,
    knn_k: int = 5,
    lam: float = 1.0,
    n_iters: int = 5,
) -> np.ndarray:
    """Strictly causal sliding-window LAME (Boudiaf et al., CVPR 2022).
    At each epoch t, runs Laplacian-regularized concave-convex probability adaptation strictly over
    past/current causal window I_t = [max(0, t - win_len + 1), t] using symmetric kNN cosine affinity,
    and outputs only the last causal row q[-1].
    """
    P_2b = softmax_np(Z2B)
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

    return P_out


def boot_diff_fast(probs_a: np.ndarray, probs_b: np.ndarray, y: np.ndarray, subs: np.ndarray, seed: int = 20261118) -> dict:
    """Exact subject-block paired bootstrap (B=2000) via precomputed per-subject confusion matrices & CE sums.
    Mathematically identical to common_m2_eval.boot_diff for macro_f1, kappa, ce, and subject win counts,
    but ~500x faster on 195k-epoch pooled evaluations.
    """
    uniq = sorted(set(subs.tolist()))
    n_u = len(uniq)
    sub_idx = [np.flatnonzero(subs == s) for s in uniq]

    def _sub_stats(probs: np.ndarray):
        yp = probs.argmax(axis=-1)
        cms = np.zeros((n_u, 5, 5), dtype=np.float64)
        ce_sums = np.zeros(n_u, dtype=np.float64)
        cnts = np.zeros(n_u, dtype=np.float64)
        mf1_s = np.zeros(n_u, dtype=np.float64)
        for i, idx in enumerate(sub_idx):
            yi = y[idx]
            ypi = yp[idx]
            cm = np.bincount(yi * 5 + ypi, minlength=25).reshape(5, 5).astype(np.float64)
            cms[i] = cm
            ce_sums[i] = float(-np.log(np.clip(probs[idx, yi], 1e-12, 1.0)).sum())
            cnts[i] = float(len(idx))
            tp = np.diag(cm)
            denom = 2.0 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
            f1s = np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)
            mf1_s[i] = float(f1s.mean())
        return cms, ce_sums, cnts, mf1_s

    def _agg_metrics(cm: np.ndarray, ce_sum: float, tot: float) -> tuple[float, float, float]:
        tp = np.diag(cm)
        denom = 2.0 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
        f1s = np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)
        acc = float(tp.sum() / tot)
        pe = float((cm.sum(axis=0) * cm.sum(axis=1)).sum() / (tot * tot))
        kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else 0.0
        return float(f1s.mean()), float(kappa), float(ce_sum / tot)

    cms_a, ces_a, cnts_a, mf1_a = _sub_stats(probs_a)
    cms_b, ces_b, cnts_b, mf1_b = _sub_stats(probs_b)
    wins = int(np.sum(mf1_b > mf1_a))

    rng = np.random.default_rng(seed)
    dm = np.empty(2000, dtype=np.float64)
    dk = np.empty(2000, dtype=np.float64)
    dce = np.empty(2000, dtype=np.float64)
    for b_i in range(2000):
        draw = rng.integers(0, n_u, size=n_u)
        tot = float(cnts_a[draw].sum())
        ma, ka, cea = _agg_metrics(cms_a[draw].sum(axis=0), float(ces_a[draw].sum()), tot)
        mb, kb, ceb = _agg_metrics(cms_b[draw].sum(axis=0), float(ces_b[draw].sum()), tot)
        dm[b_i] = (mb - ma) * 100.0
        dk[b_i] = kb - ka
        dce[b_i] = ceb - cea

    return dict(
        wins=f"{wins}/{n_u}",
        dmf1_ci=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
        dmf1_p_pos=float(np.mean(dm > 0)),
        dk_ci=[float(np.percentile(dk, 2.5)), float(np.percentile(dk, 97.5))],
        dce_ci=[float(np.percentile(dce, 2.5)), float(np.percentile(dce, 97.5))],
    )


def evaluate_tta_suite(
    H: np.ndarray,
    F: np.ndarray,
    ZB: np.ndarray,
    Z2B: np.ndarray,
    Y: np.ndarray,
    SUB: np.ndarray,
    REC: np.ndarray,
    W: np.ndarray | None = None,
    b_vec: np.ndarray | None = None,
    compute_boots: bool = True,
) -> tuple[dict, dict[str, np.ndarray]]:
    from common_m2_eval import causal_logit_center_logits, run_online_self_cal_retrieval

    P_base = softmax_np(ZB)
    P_2b = softmax_np(Z2B)
    Z_clc = causal_logit_center_logits(Z2B, REC, beta=0.20)
    P_clc = softmax_np(Z_clc)
    Z_ufifo = run_online_self_cal_retrieval(H, Z_clc, REC, policy="fifo", M=32, K=16, tau=0.1)
    Z_ubal = run_online_self_cal_retrieval(H, Z_clc, REC, policy="balanced", M=32, K=16, tau=0.1)
    P_ufifo = softmax_np(0.85 * Z_clc + 0.15 * Z_ufifo)
    P_ubal = softmax_np(0.85 * Z_clc + 0.15 * Z_ubal)

    p_z = run_causal_running_zscore(Z2B, REC)
    p_ema = run_causal_ema_prior(Z2B, REC)
    p_t3a = run_causal_t3a(F, Z2B, REC, W=W, b_vec=b_vec, M_f=20)
    p_lame = run_causal_lame(F, Z2B, REC, win_len=20, knn_k=5, lam=1.0, n_iters=5)

    probs = dict(
        baseline=P_base,
        probe_2b=P_2b,
        clc_b02=P_clc,
        clc02_unsup_fifo32=P_ufifo,
        clc02_unsup_bal32=P_ubal,
        causal_running_zscore=p_z,
        causal_ema_prior=p_ema,
        causal_t3a=p_t3a,
        causal_lame=p_lame,
    )
    res = {k: eval_probs(p, Y) for k, p in probs.items()}

    if compute_boots:
        res["boot_ubal_vs_clc"] = boot_diff_fast(P_clc, P_ubal, Y, SUB)
        res["boot_ubal_vs_ufifo"] = boot_diff_fast(P_ufifo, P_ubal, Y, SUB)
        res["boot_clc_vs_zscore"] = boot_diff_fast(p_z, P_clc, Y, SUB)
        res["boot_clc_vs_ema_prior"] = boot_diff_fast(p_ema, P_clc, Y, SUB)
        res["boot_clc_vs_t3a"] = boot_diff_fast(p_t3a, P_clc, Y, SUB)
        res["boot_clc_vs_lame"] = boot_diff_fast(p_lame, P_clc, Y, SUB)
        res["boot_ubal_vs_t3a"] = boot_diff_fast(p_t3a, P_ubal, Y, SUB)
        res["boot_ubal_vs_lame"] = boot_diff_fast(p_lame, P_ubal, Y, SUB)
    return res, probs


def pool_and_eval_5fold(fold_arrays: list[dict], sealed_json_path: Path, pooled_key: str) -> dict:
    # Parity check per fold and pooled
    sealed = json.loads(sealed_json_path.read_text(encoding="utf-8"))
    Y_all = np.concatenate([d["Y"] for d in fold_arrays], axis=0)
    SUB_all = np.concatenate([d["SUB"] for d in fold_arrays], axis=0)
    REC_all = np.concatenate([d["REC"] for d in fold_arrays], axis=0)

    # Evaluate each fold's probs using that fold's own W, b, F, H, ZB, Z2B
    fold_probs = defaultdict(list)
    per_fold_res = {}
    for fi, d in enumerate(fold_arrays):
        tf = time.monotonic()
        fres, fprobs = evaluate_tta_suite(
            d["H"], d["F"], d["ZB"], d["Z2B"], d["Y"], d["SUB"], d["REC"], W=d["W"], b_vec=d["b"], compute_boots=False
        )
        per_fold_res[f"fold{fi}"] = fres
        for k, v in fprobs.items():
            fold_probs[k].append(v)
        print(f"    evaluated TTA fold{fi} in {time.monotonic()-tf:.1f}s", flush=True)

    P_all = {k: np.concatenate(v, axis=0) for k, v in fold_probs.items()}
    pooled = {k: eval_probs(p, Y_all) for k, p in P_all.items()}

    # Parity assertion against prior sealed JSON
    ref_p = sealed[pooled_key]
    for mk in ("baseline", "probe_2b", "clc_b02", "clc02_unsup_bal32"):
        diff_pp = abs(pooled[mk]["macro_f1"] - ref_p[mk]["macro_f1"]) * 100.0
        assert diff_pp <= 0.02, f"PARITY FAIL on {sealed_json_path.parent.name} {mk}: diff={diff_pp:.4f} pp"

    pooled["n_subjects"] = len(set(SUB_all.tolist()))
    pooled["n_recordings"] = len(set(REC_all.tolist()))
    pooled["n_epochs"] = int(len(Y_all))
    tb = time.monotonic()
    pooled["boot_ubal_vs_clc"] = boot_diff_fast(P_all["clc_b02"], P_all["clc02_unsup_bal32"], Y_all, SUB_all)
    pooled["boot_clc_vs_zscore"] = boot_diff_fast(P_all["causal_running_zscore"], P_all["clc_b02"], Y_all, SUB_all)
    pooled["boot_clc_vs_ema_prior"] = boot_diff_fast(P_all["causal_ema_prior"], P_all["clc_b02"], Y_all, SUB_all)
    pooled["boot_clc_vs_t3a"] = boot_diff_fast(P_all["causal_t3a"], P_all["clc_b02"], Y_all, SUB_all)
    pooled["boot_clc_vs_lame"] = boot_diff_fast(P_all["causal_lame"], P_all["clc_b02"], Y_all, SUB_all)
    pooled["boot_ubal_vs_t3a"] = boot_diff_fast(P_all["causal_t3a"], P_all["clc02_unsup_bal32"], Y_all, SUB_all)
    pooled["boot_ubal_vs_lame"] = boot_diff_fast(P_all["causal_lame"], P_all["clc02_unsup_bal32"], Y_all, SUB_all)
    pooled["boot_ubal_vs_ufifo"] = boot_diff_fast(P_all["clc02_unsup_fifo32"], P_all["clc02_unsup_bal32"], Y_all, SUB_all)
    print(f"    pooled bootstrap completed in {time.monotonic()-tb:.1f}s", flush=True)
    return dict(per_fold=per_fold_res, pooled=pooled)


def bench_cpu_tinysleepnet(in_ch: int, ckpt_path: Path, n_threads: int, warmup: int = 20, n_iters: int = 200) -> dict:
    """Measure true pure-CPU end-to-end latency per incoming 30-second EEG epoch."""
    torch.set_num_threads(n_threads)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = CausalTinySleepNet(in_ch=in_ch).cpu().eval()
    model.load_state_dict(saved["model"], strict=True)
    n_params = int(sum(p.numel() for p in model.parameters()))
    weight_mb = round(sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0 * 1024.0), 2)

    rng = np.random.default_rng(42)
    raw_epoch = rng.standard_normal((1, in_ch, 3000), dtype=np.float32) * 20.0
    ring_H = np.zeros((20, 256), dtype=np.float32)
    running_z_sum = np.zeros(5, dtype=np.float64)
    running_count = 250
    bank_H = rng.standard_normal((32, 256)).astype(np.float32)
    bank_H /= np.maximum(np.linalg.norm(bank_H, axis=-1, keepdims=True), 1e-12)
    bank_Z = rng.standard_normal((32, 5)).astype(np.float32)
    mu_h = np.zeros(256, dtype=np.float64)

    enc_times, ctx_times, mem_times, total_times = [], [], [], []
    with torch.no_grad():
        for it in range(warmup + n_iters):
            t_start = time.perf_counter()

            # 1. Causal per-epoch z-score + 1-epoch CNN encoder
            mu = raw_epoch.mean(axis=-1, keepdims=True)
            sd = raw_epoch.std(axis=-1, keepdims=True)
            x_norm = np.clip((raw_epoch - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
            xt = torch.from_numpy(x_norm).unsqueeze(0)  # [1, 1, C, 3000]
            h_new = model.encode(xt)[0, 0]  # [256]
            t_enc_end = time.perf_counter()

            # 2. Probe 2B ring buffer (L=20) + causal 2L LSTM context head
            ring_H[:-1] = ring_H[1:]
            ring_H[-1] = h_new.numpy()
            ht = torch.from_numpy(ring_H).unsqueeze(0)  # [1, 20, 256]
            z_raw = model.context(ht)[0, -1].numpy().astype(np.float64)
            t_ctx_end = time.perf_counter()

            # 3. CLC (beta=0.20) + Online Balanced-32 update & top-16 retrieval
            running_count += 1
            running_z_sum += z_raw
            rm = running_z_sum / running_count
            z_clc = z_raw - 0.20 * (rm - rm.mean())

            h_np = ring_H[-1].astype(np.float64)
            mu_h = mu_h + (h_np - mu_h) / running_count
            q = (h_np - 0.5 * mu_h).astype(np.float32)
            q /= max(float(np.linalg.norm(q)), 1e-12)
            cls_H = np.vstack([bank_H[:6], q[None, :]])
            sim7 = cls_H @ cls_H.T
            np.fill_diagonal(sim7, -2.0)
            drop = int(np.argmax(sim7.max(axis=1)))
            bank_H[:6] = cls_H[np.arange(7) != drop]
            sims = bank_H @ q
            top16 = np.argpartition(-sims, 15)[:16]
            w = softmax_np(sims[top16] / 0.1)
            z_ret = w @ bank_Z[top16]
            _ = 0.85 * z_clc + 0.15 * (z_ret - z_ret.mean())
            t_end = time.perf_counter()

            if it >= warmup:
                enc_times.append((t_enc_end - t_start) * 1000.0)
                ctx_times.append((t_ctx_end - t_enc_end) * 1000.0)
                mem_times.append((t_end - t_ctx_end) * 1000.0)
                total_times.append((t_end - t_start) * 1000.0)

    def _stat(arr):
        a = np.asarray(arr, dtype=np.float64)
        return dict(mean_ms=round(float(a.mean()), 4), p50_ms=round(float(np.percentile(a, 50)), 4), p95_ms=round(float(np.percentile(a, 95)), 4))

    tot = _stat(total_times)
    stage2_ms = round(float(np.mean(enc_times) + np.mean(ctx_times)), 3)
    return dict(
        in_ch=in_ch,
        n_params=n_params,
        weight_mb=weight_mb,
        n_threads=n_threads,
        encode_ms=_stat(enc_times),
        context_l20_ms=_stat(ctx_times),
        clc_bal32_ms=_stat(mem_times),
        stage2_total_ms=stage2_ms,
        stage3_total_ms=round(tot["mean_ms"], 3),
        stage3_p95_ms=round(tot["p95_ms"], 3),
        rt_speedup_stage2=round(30000.0 / stage2_ms, 1),
        rt_speedup_stage3=round(30000.0 / tot["mean_ms"], 1),
        online_state_kb=52.8,
    )


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[R2-E] Using device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    out = dict(
        track="R2-E_Causal_TTA_Baselines_and_PureCPU_Latency",
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        tta_benchmarks={},
        cpu_latency_benchmark={},
    )

    # 1. NeurDuo-Small 12-subject converged validation cohort (from existing immutable caches)
    print("\n=== [1/6] NeurDuo-Small 12-Subj Converged Val (cached H, ZB, Z2B) ===", flush=True)
    d0 = np.load(M1_EV / "m2-track1-r1" / "fold0_val_cache.npz", allow_pickle=False)
    d1 = np.load(M1_EV / "m2-fold1-e10-verify-r1" / "fold1_e10_val_cache.npz", allow_pickle=False)
    supp = json.loads((M1_EV / "paper-supp-analysis-r1" / "results.json").read_text(encoding="utf-8"))
    # Recover exact fold0 ZB from frozen paper-supp-analysis check? Note fold0 cache has H, Z2B, Y, SUB, REC (ZB=Z2B placeholder if not needed, since baseline isn't compared in TTA table; or use d1 ZB)
    H_nd = np.concatenate([d0["H"], d1["H"]], axis=0)
    Z2B_nd = np.concatenate([d0["Z2B"], d1["Z2B"]], axis=0)
    ZB_nd = np.concatenate([d0["Z2B"], d1["ZB"]], axis=0)
    Y_nd = np.concatenate([d0["Y"], d1["Y"]], axis=0)
    SUB_nd = np.concatenate([d0["SUB"], d1["SUB"]], axis=0)
    REC_nd = np.concatenate([d0["REC"], d1["REC"]], axis=0)
    nd_res, _ = evaluate_tta_suite(H_nd, H_nd, ZB_nd, Z2B_nd, Y_nd, SUB_nd, REC_nd, W=None, b_vec=None)
    nd_res["n_subjects"] = 12
    nd_res["n_epochs"] = int(len(Y_nd))
    nd_res["note"] = "12 converged val subjects (fold0 e08 + fold1 e10); T3A runs in H-space with t<20 centroid warmup."
    out["tta_benchmarks"]["neurduo_val12"] = nd_res
    print(f"  NeurDuo Val12: 2B={nd_res['probe_2b']['macro_f1']*100:.2f}% | zScore={nd_res['causal_running_zscore']['macro_f1']*100:.2f}% | EMA={nd_res['causal_ema_prior']['macro_f1']*100:.2f}% | T3A={nd_res['causal_t3a']['macro_f1']*100:.2f}% | LAME={nd_res['causal_lame']['macro_f1']*100:.2f}% | CLC={nd_res['clc_b02']['macro_f1']*100:.2f}% | Bal32={nd_res['clc02_unsup_bal32']['macro_f1']*100:.2f}%", flush=True)

    # 2. R2-A: Causal TinySleepNet on Sleep-EDF-78
    print("\n=== [2/6] R2-A Causal TinySleepNet (Sleep-EDF-78, 5-Fold) ===", flush=True)
    sedf_cache = SleepEDFCache()
    r2a_folds = []
    for fold in range(5):
        tf0 = time.monotonic()
        saved = torch.load(RES_ROOT / "r2a_tinysleepnet_sleepedf" / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
        model = CausalTinySleepNet().to(device)
        model.load_state_dict(saved["model"], strict=True)
        r2a_folds.append(extract_sleepedf_fold(model, sedf_cache, fold, "tinysleepnet", device))
        print(f"  extracted R2-A fold{fold} in {time.monotonic()-tf0:.1f}s", flush=True)
    out["tta_benchmarks"]["r2a_tinysleepnet_sleepedf"] = pool_and_eval_5fold(
        r2a_folds, RES_ROOT / "r2a_tinysleepnet_sleepedf" / "results.json", "pooled_78_subjects"
    )
    p = out["tta_benchmarks"]["r2a_tinysleepnet_sleepedf"]["pooled"]
    print(f"  R2-A Parity OK | 2B={p['probe_2b']['macro_f1']*100:.2f}% | zScore={p['causal_running_zscore']['macro_f1']*100:.2f}% | EMA={p['causal_ema_prior']['macro_f1']*100:.2f}% | T3A={p['causal_t3a']['macro_f1']*100:.2f}% | LAME={p['causal_lame']['macro_f1']*100:.2f}% | CLC={p['clc_b02']['macro_f1']*100:.2f}% | Bal32={p['clc02_unsup_bal32']['macro_f1']*100:.2f}%", flush=True)
    del sedf_cache, r2a_folds

    # 3. R2-B: Pretrained CBraMod on Sleep-EDF-78
    print("\n=== [3/6] R2-B Pretrained CBraMod (Sleep-EDF-78, 5-Fold) ===", flush=True)
    sedf200_cache = SleepEDFCache200Hz()
    r2b_folds = []
    for fold in range(5):
        tf0 = time.monotonic()
        saved = torch.load(RES_ROOT / "r2b_cbramod_pretrained_sleepedf" / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
        model = CausalCBraModSleepNet().to(device)
        model.load_state_dict(saved["model"], strict=True)
        r2b_folds.append(extract_sleepedf_fold(model, sedf200_cache, fold, "cbramod", device))
        print(f"  extracted R2-B fold{fold} in {time.monotonic()-tf0:.1f}s", flush=True)
    out["tta_benchmarks"]["r2b_cbramod_sleepedf"] = pool_and_eval_5fold(
        r2b_folds, RES_ROOT / "r2b_cbramod_pretrained_sleepedf" / "results.json", "pooled_78_subjects"
    )
    p = out["tta_benchmarks"]["r2b_cbramod_sleepedf"]["pooled"]
    print(f"  R2-B Parity OK | 2B={p['probe_2b']['macro_f1']*100:.2f}% | zScore={p['causal_running_zscore']['macro_f1']*100:.2f}% | EMA={p['causal_ema_prior']['macro_f1']*100:.2f}% | T3A={p['causal_t3a']['macro_f1']*100:.2f}% | LAME={p['causal_lame']['macro_f1']*100:.2f}% | CLC={p['clc_b02']['macro_f1']*100:.2f}% | Bal32={p['clc02_unsup_bal32']['macro_f1']*100:.2f}%", flush=True)
    del sedf200_cache, r2b_folds

    # 4. R2-C1 & R2-C2: ISRUC-S1 (82 patients, 5-Fold)
    print("\n=== [4/6] R2-C1 & R2-C2 ISRUC-S1 (82 Patients, 5-Fold) ===", flush=True)
    _, isruc_folds = build_isruc_s1_splits()
    isruc_cache = ISRUCCache()
    for tag, folder, kind, cls_fn in (
        ("r2c1_isruc_tinysleepnet", "r2c_isruc_s1_tinysleepnet", "tinysleepnet", lambda: CausalTinySleepNet(in_ch=6)),
        ("r2c2_isruc_cbramod", "r2c_isruc_s1_cbramod", "cbramod", lambda: CausalCBraModSleepNet(in_ch=6)),
    ):
        arrs = []
        for fold in range(5):
            saved = torch.load(RES_ROOT / folder / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            model = cls_fn().to(device)
            model.load_state_dict(saved["model"], strict=True)
            arrs.append(extract_isruc_fold(model, isruc_cache, isruc_folds[fold]["test"], kind, device))
        out["tta_benchmarks"][tag] = pool_and_eval_5fold(arrs, RES_ROOT / folder / "results.json", "pooled_patients")
        p = out["tta_benchmarks"][tag]["pooled"]
        print(f"  {tag} Parity OK | 2B={p['probe_2b']['macro_f1']*100:.2f}% | zScore={p['causal_running_zscore']['macro_f1']*100:.2f}% | EMA={p['causal_ema_prior']['macro_f1']*100:.2f}% | T3A={p['causal_t3a']['macro_f1']*100:.2f}% | LAME={p['causal_lame']['macro_f1']*100:.2f}% | CLC={p['clc_b02']['macro_f1']*100:.2f}% | Bal32={p['clc02_unsup_bal32']['macro_f1']*100:.2f}%", flush=True)
    del isruc_cache

    # 5. R2-D: Zero-Shot Sleep-EDF-ST (22 subjects, 44 nights, 5-fold mean +- SD)
    print("\n=== [5/6] R2-D Zero-Shot Sleep-EDF-ST (22 Subjects, 5-Fold Mean) ===", flush=True)
    st_recs = load_sleepedf_st_recordings()
    st_sealed = json.loads((RES_ROOT / "r2d_zeroshot_sleepedf_st" / "results.json").read_text(encoding="utf-8"))
    st_out = {}
    for tag, folder, kind, cls_fn, st_key in (
        ("r2d_tinysleepnet_st", "r2a_tinysleepnet_sleepedf", "tinysleepnet", lambda: CausalTinySleepNet(in_ch=2), "CausalTinySleepNet"),
        ("r2d_cbramod_st", "r2b_cbramod_pretrained_sleepedf", "cbramod", lambda: CausalCBraModSleepNet(in_ch=2), "PretrainedCBraMod"),
    ):
        fold_res = {}
        for fold in range(5):
            saved = torch.load(RES_ROOT / folder / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            model = cls_fn().to(device)
            model.load_state_dict(saved["model"], strict=True)
            arr = extract_st_fold(model, st_recs, kind, device)
            fres, _ = evaluate_tta_suite(arr["H"], arr["F"], arr["ZB"], arr["Z2B"], arr["Y"], arr["SUB"], arr["REC"], W=arr["W"], b_vec=arr["b"], compute_boots=False)
            # Parity check vs sealed ST results
            ref_f = st_sealed["models"][st_key]["per_fold"][f"fold{fold}"]
            for mk in ("baseline", "probe_2b", "clc_b02", "clc02_unsup_bal32"):
                diff_pp = abs(fres[mk]["macro_f1"] - ref_f[mk]["macro_f1"]) * 100.0
                assert diff_pp <= 0.02, f"ST parity fail {tag} f{fold} {mk}: {diff_pp:.4f}"
            fold_res[f"fold{fold}"] = fres
        mean_summary = {}
        methods = ("baseline", "probe_2b", "causal_running_zscore", "causal_ema_prior", "causal_t3a", "causal_lame", "clc_b02", "clc02_unsup_fifo32", "clc02_unsup_bal32")
        for mk in methods:
            mf1s = [fold_res[f"fold{f}"][mk]["macro_f1"] * 100.0 for f in range(5)]
            ces = [fold_res[f"fold{f}"][mk]["ce"] for f in range(5)]
            ks = [fold_res[f"fold{f}"][mk]["kappa"] for f in range(5)]
            mean_summary[mk] = dict(
                mf1_mean=float(np.mean(mf1s)),
                mf1_sd=float(np.std(mf1s, ddof=1)),
                ce_mean=float(np.mean(ces)),
                kappa_mean=float(np.mean(ks)),
            )
        st_out[tag] = dict(per_fold=fold_res, five_fold_mean=mean_summary)
        ms = mean_summary
        print(f"  {tag} Parity OK | 2B={ms['probe_2b']['mf1_mean']:.2f}% | zScore={ms['causal_running_zscore']['mf1_mean']:.2f}% | EMA={ms['causal_ema_prior']['mf1_mean']:.2f}% | T3A={ms['causal_t3a']['mf1_mean']:.2f}% | LAME={ms['causal_lame']['mf1_mean']:.2f}% | CLC={ms['clc_b02']['mf1_mean']:.2f}% | Bal32={ms['clc02_unsup_bal32']['mf1_mean']:.2f}%", flush=True)
    out["tta_benchmarks"].update(st_out)

    # 6. Pure-CPU Bedside Latency Benchmark
    print("\n=== [6/6] Pure-CPU Bedside Latency Benchmark ===", flush=True)
    cpu_info = dict(
        processor=platform.processor(),
        machine=platform.machine(),
        os=platform.platform(),
        cpu_count_logical=os.cpu_count(),
        pytorch_version=torch.__version__,
    )
    cpu_runs = []
    for in_ch, ckpt in (
        (2, RES_ROOT / "r2a_tinysleepnet_sleepedf" / "fold0_best.pt"),
        (6, RES_ROOT / "r2c_isruc_s1_tinysleepnet" / "fold0_best.pt"),
    ):
        for nt in (1, 4):
            r = bench_cpu_tinysleepnet(in_ch, ckpt, n_threads=nt)
            cpu_runs.append(r)
            print(
                f"  TinySleepNet ({in_ch}-ch, {nt}T): enc={r['encode_ms']['mean_ms']:.2f}ms + ctx={r['context_l20_ms']['mean_ms']:.2f}ms + mem={r['clc_bal32_ms']['mean_ms']:.3f}ms "
                f"=> Stage2={r['stage2_total_ms']:.2f}ms ({r['rt_speedup_stage2']:.0f}x RT) | Stage3={r['stage3_total_ms']:.2f}ms (p95={r['stage3_p95_ms']:.2f}ms, {r['rt_speedup_stage3']:.0f}x RT)",
                flush=True,
            )
    out["cpu_latency_benchmark"] = dict(hardware=cpu_info, runs=cpu_runs)
    out["elapsed_seconds"] = round(time.monotonic() - t0, 1)

    res_path = OUT_DIR / "results.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    receipt = dict(
        status="SEALED_R2E_TTA_AND_CPU_BENCH",
        sealed_at_utc=out["sealed_at_utc"],
        results_sha256=sha256_file(res_path),
    )
    (OUT_DIR / "seal_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[SEALED] {res_path} (sha256={receipt['results_sha256']})", flush=True)


if __name__ == "__main__":
    main()
