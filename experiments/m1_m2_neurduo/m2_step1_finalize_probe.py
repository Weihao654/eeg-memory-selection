"""M2 Step 1 Finalize Probe (<1 min, 0 backbone retraining, test_calls=0):
1. Cache fold1_val_cache.npz (if not cached) so fold0 + fold1 (12 unseen subjects, 23 nights, 28,680 epochs) run in <2s.
2. Suspicion A (Online Causal, s <= t - 20):
   - A1: Zero-training online self-calibrated memory retrieval on top of 2B + CLC(b=0.2) with subject-centered features (FIFO-32 vs Balanced-32).
   - A2: Class-balanced / prior-preserving Track 2 WholeNightMemoryHead on top of 2B + CLC(b=0.2) (fixing the N1 marginal collapse from unweighted CE).
3. Suspicion B (Offline Full-Night Clinical PSG, 0 params, 0 labels):
   - B1: Offline Full-Night Global Logit Centering (b=0.2, 0.3).
   - B2: Offline Full-Night Bidirectional (|t - s| >= 20) Unsupervised Balanced-32 Prototype Retrieval on top of Offline Centering.
"""

import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


BASE = Path("/var/lib/nd055-vss-20261118-r1")
F1_RELEASE = BASE / "release-m1-5-fold1-seed1-fifo16-headlr2e4-e05-r1"
F1_CKPT = BASE / "control-m1-5-fold1-seed1-fifo16-headlr2e4-e05-r1/runs/m1-5-fold1-fresh-seed1-fifo16-headlr2e4-e05-r1/fold1/best.pt"
F0_VAL_CACHE = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track1-r1/fold0_val_cache.npz")
F0_TRAIN_CACHE = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track2-r1/fold0_train_cache.npz")
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-step1-finalize-r1")
F1_VAL_CACHE = OUT_DIR / "fold1_val_cache.npz"
CLASSES = ("W", "N1", "N2", "N3", "REM")
M_SLOTS = 32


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
    sel = (y == 1) | (y == 4)
    y_rem = (y[sel] == 1).astype(np.int64)
    n1_rem = average_precision(y_rem, probs[sel, 1] / np.clip(probs[sel, 1] + probs[sel, 4], 1e-30, None))
    return dict(
        macro_f1=float(f1s.mean()),
        kappa=float(kappa),
        accuracy=acc,
        ce=ce,
        n1_ap=n1_ap,
        n1_vs_rem_ap=n1_rem,
        per_class={CLASSES[c]: float(f1s[c]) for c in range(5)},
    )


def boot_diff(probs_a, probs_b, y, subs, seed=20261118):
    uniq = sorted(set(subs))
    sub_idx = {s: np.flatnonzero(subs == s) for s in uniq}
    wins = sum(
        int(eval_probs(probs_b[sub_idx[s]], y[sub_idx[s]])["macro_f1"]
            > eval_probs(probs_a[sub_idx[s]], y[sub_idx[s]])["macro_f1"])
        for s in uniq
    )
    rng = np.random.default_rng(seed)
    dm, dk, dap = [], [], []
    for _ in range(2000):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([sub_idx[uniq[i]] for i in draw])
        ea = eval_probs(probs_a[idx], y[idx])
        eb = eval_probs(probs_b[idx], y[idx])
        dm.append((eb["macro_f1"] - ea["macro_f1"]) * 100.0)
        dk.append(eb["kappa"] - ea["kappa"])
        dap.append(eb["n1_ap"] - ea["n1_ap"])
    return dict(
        wins=f"{wins}/{len(uniq)}",
        dmf1_ci=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
        dmf1_p_pos=float(np.mean(np.array(dm) > 0)),
        dk_ci=[float(np.percentile(dk, 2.5)), float(np.percentile(dk, 97.5))],
        dap_ci=[float(np.percentile(dap, 2.5)), float(np.percentile(dap, 97.5))],
    )


def recording_spans(REC: np.ndarray):
    spans = []
    start = 0
    for i in range(1, len(REC)):
        if REC[i] != REC[start]:
            spans.append((start, i))
            start = i
    spans.append((start, len(REC)))
    return spans


@torch.no_grad()
def run_context_varlen(ctx, h_seq):
    x = h_seq
    for layer, ln in zip(ctx.layers, ctx.lns):
        x = x + ctx.drop(layer(ln(x)))
    return ctx.out(ctx.norm(x))


@torch.no_grad()
def get_or_extract_fold1_cache():
    if F1_VAL_CACHE.exists():
        d = np.load(F1_VAL_CACHE, allow_pickle=False)
        return {k: d[k] for k in d.files}

    sys.path[:0] = [str(F1_RELEASE), str(F1_RELEASE / "source"), str(F1_RELEASE / "experiments/ND-029"),
                    str(F1_RELEASE / "experiments/ND-039")]
    from eeg_fm.finetune.net_eegfm import Model, load_model_config
    from eeg_fm.finetune.net_seq import SeqModel
    from loader import NativeWindowLoader

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    loader = NativeWindowLoader(
        window_policy="recording-bridge", fold=1, split="val",
        data_root=BASE / "input/ND-028", reference_root=F1_RELEASE / "input/ND-029",
    )
    params = SimpleNamespace(
        channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        model_config=load_model_config(pretrain_config=str(F1_RELEASE / "source/configs/pretrain/small.json")),
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=0.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False,
    )
    model = SeqModel(Model(params), params)
    saved = torch.load(F1_CKPT, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 4 and saved["counts"]["test_calls"] == 0
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()

    t0 = time.monotonic()
    records = defaultdict(list)
    for wid in sorted(loader.allowed):
        batch = loader.batch([wid])
        x = torch.as_tensor(batch["X"], device=device)
        m_np = batch["mask"][0]
        m_t = torch.as_tensor(batch["mask"], device=device)
        y = batch["y"][0]
        sources = batch["sources"][0]
        h_win = model.encode(x)
        z_base = model.context(h_win, m_t)[0].detach().cpu().numpy().astype(np.float32)
        h_cpu = h_win[0].detach().cpu().numpy().astype(np.float32)
        for pos in range(20):
            if m_np[pos]:
                src = sources[pos]
                records[src["recording"]].append((int(src["orig_epoch_idx"]), h_cpu[pos], z_base[pos], int(y[pos]), src["subject"]))

    H_list, ZB_list, Z2B_list, Y_list, SUB_list, REC_list = [], [], [], [], [], []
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
        for s, e in zip(breaks[:-1], breaks[1:]):
            L_seg = e - s
            seg_h = torch.from_numpy(H[s:e]).to(device)
            if L_seg > 0:
                Z2B[s:s + min(19, L_seg)] = run_context_varlen(model.context, seg_h[:min(19, L_seg)].unsqueeze(0))[0].cpu().numpy()
            if L_seg > 19:
                win_idx = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
                for j0 in range(0, len(win_idx), 256):
                    bh = torch.from_numpy(H[s:e][win_idx[j0:j0 + 256]]).to(device)
                    Z2B[s + 19 + j0:s + 19 + j0 + len(bh)] = model.context(bh)[:, -1, :].cpu().numpy()
        H_list.append(H); ZB_list.append(ZB); Z2B_list.append(Z2B)
        Y_list.append(Y); SUB_list.append(SUB); REC_list.append(REC)

    cache = dict(
        H=np.concatenate(H_list),
        ZB=np.concatenate(ZB_list),
        Z2B=np.concatenate(Z2B_list),
        Y=np.concatenate(Y_list),
        SUB=np.concatenate(SUB_list),
        REC=np.concatenate(REC_list),
    )
    np.savez_compressed(F1_VAL_CACHE, **cache)
    print(f"[fold1 cache] saved {len(cache['Y'])} epochs in {time.monotonic()-t0:.1f}s -> {F1_VAL_CACHE}", flush=True)
    return cache


def causal_logit_center_logits(Z2B: np.ndarray, REC: np.ndarray, beta: float) -> np.ndarray:
    Z_cal = Z2B.astype(np.float64).copy()
    for a, b in recording_spans(REC):
        counts = np.arange(1, b - a + 1)[:, None]
        rm = np.cumsum(Z_cal[a:b], axis=0) / counts
        Z_cal[a + 20:b] = Z_cal[a + 20:b] - beta * (rm[20:] - rm[20:].mean(axis=1, keepdims=True))
    return Z_cal


def offline_full_night_center_logits(Z2B: np.ndarray, REC: np.ndarray, beta: float) -> np.ndarray:
    Z_cal = Z2B.astype(np.float64).copy()
    for a, b in recording_spans(REC):
        mu = Z_cal[a:b].mean(axis=0, keepdims=True)
        mu_centered = mu - mu.mean(axis=1, keepdims=True)
        Z_cal[a:b] = Z_cal[a:b] - beta * mu_centered
    return Z_cal


def evict_most_redundant(bank_idx, sim_matrix):
    idx = np.array(bank_idx, dtype=np.int64)
    sub_sim = sim_matrix[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub_sim, -2.0)
    bank_idx.pop(int(np.argmax(sub_sim.max(axis=1))))


def run_online_self_cal_retrieval(H: np.ndarray, Z_clc: np.ndarray, REC: np.ndarray, policy: str, M: int = 32, K: int = 16, tau: float = 0.1):
    """0-training online retrieval on top of Z_clc using causally centered features H_diff."""
    N = len(H)
    P_clc = softmax_np(Z_clc)
    ent = -(P_clc * np.log(np.clip(P_clc, 1e-12, 1.0))).sum(axis=-1)
    Z_mem_raw = Z_clc.copy()
    Z_mem_adj = Z_clc.copy()

    per_cls_q = M // 5
    ent_q = M - 5 * per_cls_q

    for a, b in recording_spans(REC):
        L = b - a
        counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
        mu_h = np.cumsum(H[a:b].astype(np.float64), axis=0) / counts
        # Causally centered L2-normalized representation removes subject baseline offset
        Hc = H[a:b].astype(np.float64) - 0.5 * mu_h
        Hc = Hc / np.maximum(np.linalg.norm(Hc, axis=-1, keepdims=True), 1e-12)
        sim = Hc @ Hc.T
        Pr = P_clc[a:b]
        Zr = Z_clc[a:b]
        er = ent[a:b]

        bank = []
        cls_banks = [[] for _ in range(5)]
        ent_bank = []

        for t in range(20, L):
            new_s = t - 20
            if policy == "fifo":
                bank.append(new_s)
                if len(bank) > M:
                    bank.pop(0)
            elif policy == "balanced":
                c = int(Pr[new_s].argmax())
                cls_banks[c].append(new_s)
                if len(cls_banks[c]) > per_cls_q:
                    evict_most_redundant(cls_banks[c], sim)
                if ent_q > 0:
                    ent_bank.append(new_s)
                    if len(ent_bank) > ent_q:
                        worst = int(np.argmin([er[idx] for idx in ent_bank]))
                        ent_bank.pop(worst)
                bank = [idx for cb in cls_banks for idx in cb] + ent_bank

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
            # Logit-space retrieval preserves CLC calibration!
            z_ret = w @ Zr[sel_idx]
            z_ret = z_ret - z_ret.mean()
            Z_mem_raw[a + t] = z_ret

            # Prior-debiasing inside bank: subtract bank mean logit so majority slots don't shift threshold
            bank_mean_z = Zr[b_arr].mean(axis=0)
            z_adj = z_ret - (bank_mean_z - bank_mean_z.mean())
            Z_mem_adj[a + t] = z_adj

    return Z_mem_raw, Z_mem_adj


def run_offline_bidirectional_balanced32(H: np.ndarray, Z_off: np.ndarray, REC: np.ndarray, M: int = 32, K: int = 16, tau: float = 0.1):
    """Offline full-night bidirectional (|t - s| >= 20) unsupervised prototype retrieval in logit space."""
    P_off = softmax_np(Z_off)
    Z_ret_all = Z_off.copy()
    per_cls_q = M // 5  # 6 prototypes per class

    for a, b in recording_spans(REC):
        L = b - a
        Hc = H[a:b].astype(np.float64) - H[a:b].astype(np.float64).mean(axis=0, keepdims=True)
        Hc = Hc / np.maximum(np.linalg.norm(Hc, axis=-1, keepdims=True), 1e-12)
        sim = Hc @ Hc.T
        Pr = P_off[a:b]
        Zr = Z_off[a:b]
        pred_c = Pr.argmax(axis=1)
        conf = Pr.max(axis=1)

        # Select up to per_cls_q high-confidence diverse prototypes per class across the night
        bank = []
        for c in range(5):
            c_idx = np.flatnonzero(pred_c == c)
            if len(c_idx) == 0:
                c_idx = np.argsort(-Pr[:, c])[:per_cls_q]
            else:
                # Top candidates by confidence, then greedy k-center diversity
                top_cand = c_idx[np.argsort(-conf[c_idx])[:min(len(c_idx), per_cls_q * 4)]]
                chosen = [int(top_cand[0])]
                for cand in top_cand[1:]:
                    if len(chosen) >= per_cls_q:
                        break
                    chosen.append(int(cand))
                c_idx = np.array(chosen, dtype=np.int64)
            bank.extend(c_idx.tolist())
        b_arr = np.array(bank, dtype=np.int64)

        for t in range(L):
            valid_mask = np.abs(b_arr - t) >= 20
            vb = b_arr[valid_mask]
            if len(vb) == 0:
                continue
            s_vec = sim[t, vb]
            if len(vb) > K:
                top_l = np.argpartition(-s_vec, K - 1)[:K]
                sel_idx = vb[top_l]
                sel_sim = s_vec[top_l]
            else:
                sel_idx = vb
                sel_sim = s_vec
            w = softmax_np(sel_sim / tau)
            z_ret = w @ Zr[sel_idx]
            bank_mean = Zr[vb].mean(axis=0)
            Z_ret_all[a + t] = (z_ret - bank_mean) - (z_ret - bank_mean).mean()
    return Z_ret_all


# --- Suspicion A2: Prior-Preserving / Class-Balanced Track 2 WholeNightMemoryHead on top of Z_CLC(0.2) ---
def precompute_causal_stats(H: np.ndarray, Z2B: np.ndarray, REC: np.ndarray, beta: float = 0.2):
    N = len(H)
    Z_CLC = causal_logit_center_logits(Z2B, REC, beta).astype(np.float32)
    P_CLC = softmax_np(Z_CLC.astype(np.float64)).astype(np.float32)
    ENT = -(P_CLC * np.log(np.clip(P_CLC, 1e-12, 1.0))).sum(axis=-1, keepdims=True).astype(np.float32)
    H_DIFF = np.zeros_like(H, dtype=np.float32)
    Z_BIAS = np.zeros_like(Z2B, dtype=np.float32)
    T_ENC = np.zeros((N, 1), dtype=np.float32)

    for a, b in recording_spans(REC):
        L = b - a
        counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
        mu_h = np.cumsum(H[a:b].astype(np.float64), axis=0) / counts
        H_DIFF[a:b] = (H[a:b].astype(np.float64) - mu_h).astype(np.float32)
        mu_z = np.cumsum(Z2B[a:b].astype(np.float64), axis=0) / counts
        Z_BIAS[a:b] = (mu_z - mu_z.mean(axis=1, keepdims=True)).astype(np.float32)
        T_ENC[a:b, 0] = np.log1p(np.arange(L, dtype=np.float32) / 20.0)
    return Z_CLC, P_CLC, ENT, H_DIFF, Z_BIAS, T_ENC


def build_policy_banks(H_DIFF: np.ndarray, P_CLC: np.ndarray, ENT: np.ndarray, REC: np.ndarray, policy: str, M: int = M_SLOTS):
    N = len(H_DIFF)
    Hn = H_DIFF.astype(np.float32)
    Hn = Hn / np.maximum(np.linalg.norm(Hn, axis=-1, keepdims=True), 1e-12)
    slot_idx = np.zeros((N, M), dtype=np.int32)
    slot_mask = np.zeros((N, M), dtype=np.bool_)
    slot_age = np.zeros((N, M), dtype=np.float32)

    per_cls_q = M // 5
    ent_q = M - 5 * per_cls_q

    for a, b in recording_spans(REC):
        L = b - a
        sim = Hn[a:b] @ Hn[a:b].T
        Pr = P_CLC[a:b]
        er = ENT[a:b, 0]
        bank = []
        cls_banks = [[] for _ in range(5)]
        ent_bank = []

        for t in range(20, L):
            new_s = t - 20
            if policy == "fifo":
                bank.append(new_s)
                if len(bank) > M:
                    bank.pop(0)
            elif policy == "balanced":
                c = int(Pr[new_s].argmax())
                cls_banks[c].append(new_s)
                if len(cls_banks[c]) > per_cls_q:
                    evict_most_redundant(cls_banks[c], sim)
                if ent_q > 0:
                    ent_bank.append(new_s)
                    if len(ent_bank) > ent_q:
                        worst = int(np.argmin([er[idx] for idx in ent_bank]))
                        ent_bank.pop(worst)
                bank = [idx for cb in cls_banks for idx in cb] + ent_bank
            else:
                raise ValueError(policy)

            k = len(bank)
            if k > 0:
                b_arr = np.array(bank, dtype=np.int32)
                slot_idx[a + t, :k] = a + b_arr
                slot_mask[a + t, :k] = True
                slot_age[a + t, :k] = np.log1p((t - b_arr).astype(np.float32) / 20.0)
    return slot_idx, slot_mask, slot_age


class PriorPreservingMemoryHead(nn.Module):
    """Residual memory head on top of Z_CLC that zeroes batch mean class shift to prevent minority N1 threshold collapse."""
    def __init__(self, use_memory: bool = True, d_h: int = 256, d_mem: int = 64, n_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.use_memory = use_memory
        self.ln_diff = nn.LayerNorm(d_h)
        q_dim = d_h + 5 + 1  # LN(h_diff), z_clc, t_enc
        self.q_proj = nn.Sequential(nn.Linear(q_dim, d_mem), nn.LayerNorm(d_mem), nn.GELU(), nn.Dropout(dropout))

        if use_memory:
            m_dim = d_h + 5 + 1 + 1  # LN(h_diff_s), p_clc_s, ent_s, age_s
            self.k_proj = nn.Linear(m_dim, d_mem)
            self.v_proj = nn.Linear(m_dim, d_mem)
            self.attn = nn.MultiheadAttention(d_mem, n_heads, dropout=dropout, batch_first=True)
            self.mem_ln = nn.LayerNorm(d_mem)
            fuse_in = d_mem * 2
        else:
            fuse_in = d_mem

        self.mlp = nn.Sequential(
            nn.Linear(fuse_in, d_mem),
            nn.LayerNorm(d_mem),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(d_mem, 5, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, h_diff, z_clc, t_enc, mem_hd=None, mem_p=None, mem_ent=None, mem_age=None, mem_mask=None):
        q = self.q_proj(torch.cat([self.ln_diff(h_diff), z_clc, t_enc], dim=-1))
        if self.use_memory:
            m_feat = torch.cat([self.ln_diff(mem_hd), mem_p, mem_ent, mem_age.unsqueeze(-1)], dim=-1)
            k = self.k_proj(m_feat)
            v = self.v_proj(m_feat)
            has_any = mem_mask.any(dim=1)
            safe_kpm = (~mem_mask).clone()
            safe_kpm[~has_any, 0] = False
            ctx, _ = self.attn(q.unsqueeze(1), k, v, key_padding_mask=safe_kpm, need_weights=False)
            ctx = self.mem_ln(ctx.squeeze(1)) * has_any.unsqueeze(-1).to(q.dtype)
            fused = torch.cat([q, ctx], dim=-1)
        else:
            fused = q
        delta = self.out(self.mlp(fused))
        # Center across classes AND across batch so the head cannot induce global class-threshold shift against N1
        delta = delta - delta.mean(dim=-1, keepdim=True)
        if delta.shape[0] > 1:
            delta = delta - delta.mean(dim=0, keepdim=True)
        return z_clc + delta


def pack_split(cache, policy_name):
    H = cache["H"].astype(np.float32)
    Z2B = cache["Z2B"].astype(np.float32)
    Y = cache["Y"].astype(np.int64)
    SUB = cache["SUB"]
    REC = cache["REC"]
    Z_CLC, P_CLC, ENT, H_DIFF, Z_BIAS, T_ENC = precompute_causal_stats(H, Z2B, REC, beta=0.2)
    banks = None
    if policy_name != "no_mem":
        banks = build_policy_banks(H_DIFF, P_CLC, ENT, REC, policy_name, M=M_SLOTS)
    return dict(Z_CLC=Z_CLC, P_CLC=P_CLC, ENT=ENT, H_DIFF=H_DIFF, T_ENC=T_ENC, Y=Y, SUB=SUB, REC=REC, banks=banks)


@torch.no_grad()
def predict_split(model, split_data, indices, device, batch_size=2048):
    model.eval()
    Z_CLC = torch.from_numpy(split_data["Z_CLC"])
    P_CLC = torch.from_numpy(split_data["P_CLC"])
    ENT = torch.from_numpy(split_data["ENT"])
    H_DIFF = torch.from_numpy(split_data["H_DIFF"])
    T_ENC = torch.from_numpy(split_data["T_ENC"])
    banks = split_data["banks"]

    out_logits = np.zeros((len(indices), 5), dtype=np.float64)
    for b0 in range(0, len(indices), batch_size):
        idx = indices[b0:b0 + batch_size]
        hd = H_DIFF[idx].to(device)
        zc = Z_CLC[idx].to(device)
        te = T_ENC[idx].to(device)
        if model.use_memory:
            s_idx = torch.from_numpy(banks[0][idx]).long()
            s_msk = torch.from_numpy(banks[1][idx]).to(device)
            s_age = torch.from_numpy(banks[2][idx]).to(device)
            mhd = H_DIFF[s_idx].to(device)
            mp = P_CLC[s_idx].to(device)
            me = ENT[s_idx].to(device)
            logits = model(hd, zc, te, mhd, mp, me, s_age, s_msk)
        else:
            logits = model(hd, zc, te)
        out_logits[b0:b0 + len(idx)] = logits.cpu().numpy().astype(np.float64)
    return softmax_np(out_logits)


def train_eval_track2_fixed(policy_name: str, tr_data: dict, fit_idx: np.ndarray, dev_idx: np.ndarray,
                            va0_data: dict, va1_data: dict, cls_weights: torch.Tensor, device: torch.device):
    torch.manual_seed(20261124)
    np.random.seed(20261124)
    use_mem = policy_name != "no_mem"
    model = PriorPreservingMemoryHead(use_memory=use_mem).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    Z_CLC = torch.from_numpy(tr_data["Z_CLC"])
    P_CLC = torch.from_numpy(tr_data["P_CLC"])
    ENT = torch.from_numpy(tr_data["ENT"])
    H_DIFF = torch.from_numpy(tr_data["H_DIFF"])
    T_ENC = torch.from_numpy(tr_data["T_ENC"])
    Y = torch.from_numpy(tr_data["Y"])
    banks = tr_data["banks"]

    epochs = 8
    batch_size = 512
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    total_steps = epochs * ((len(fit_idx) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    best_dev_mf1 = eval_probs(softmax_np(tr_data["Z_CLC"][dev_idx].astype(np.float64)), tr_data["Y"][dev_idx])["macro_f1"]
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(20261124)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(fit_idx)
        for b0 in range(0, len(perm), batch_size):
            idx = perm[b0:b0 + batch_size]
            hd = H_DIFF[idx].to(device)
            zc = Z_CLC[idx].to(device)
            te = T_ENC[idx].to(device)
            yb = Y[idx].to(device)

            if use_mem:
                s_idx = torch.from_numpy(banks[0][idx]).long()
                s_msk = torch.from_numpy(banks[1][idx]).to(device)
                s_age = torch.from_numpy(banks[2][idx]).to(device)
                mhd = H_DIFF[s_idx].to(device)
                mp = P_CLC[s_idx].to(device)
                me = ENT[s_idx].to(device)
                logits = model(hd, zc, te, mhd, mp, me, s_age, s_msk)
            else:
                logits = model(hd, zc, te)

            loss = F.cross_entropy(logits, yb, weight=cls_weights)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        p_dev = predict_split(model, tr_data, dev_idx, device)
        dev_m = eval_probs(p_dev, tr_data["Y"][dev_idx])
        if dev_m["macro_f1"] > best_dev_mf1:
            best_dev_mf1 = dev_m["macro_f1"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    p_va0 = predict_split(model, va0_data, np.arange(len(va0_data["Y"])), device)
    p_va1 = predict_split(model, va1_data, np.arange(len(va1_data["Y"])), device)
    return dict(n_params=n_params, best_dev_epoch=best_epoch, best_dev_mf1=best_dev_mf1), p_va0, p_va1


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    va0 = {k: v for k, v in np.load(F0_VAL_CACHE, allow_pickle=False).items()}
    va1 = get_or_extract_fold1_cache()

    H0, Z2B0, Y0, SUB0, REC0 = va0["H"].astype(np.float64), va0["Z2B"].astype(np.float64), va0["Y"].astype(np.int64), va0["SUB"], va0["REC"]
    H1, Z2B1, Y1, SUB1, REC1 = va1["H"].astype(np.float64), va1["Z2B"].astype(np.float64), va1["Y"].astype(np.int64), va1["SUB"], va1["REC"]
    Y12 = np.concatenate([Y0, Y1])
    SUB12 = np.concatenate([SUB0, SUB1])

    Z_clc0 = causal_logit_center_logits(Z2B0, REC0, 0.2)
    Z_clc1 = causal_logit_center_logits(Z2B1, REC1, 0.2)
    P_2b12 = np.concatenate([softmax_np(Z2B0), softmax_np(Z2B1)])
    P_clc0 = softmax_np(Z_clc0)
    P_clc1 = softmax_np(Z_clc1)
    P_clc12 = np.concatenate([P_clc0, P_clc1])

    results = dict(
        baselines_12sub=dict(
            probe_2b=eval_probs(P_2b12, Y12),
            clc_b02=eval_probs(P_clc12, Y12),
        ),
        suspicion_A1_zero_train_online_mem={},
        suspicion_A2_fixed_track2={},
        suspicion_B_offline_full_night={},
    )

    print("\n=== 1. SUSPICION A1: ZERO-TRAINING ONLINE SELF-CALIBRATED MEMORY ON TOP OF 2B + CLC(0.2) (12 UNSEEN SUBJECTS) ===")
    m_clc = results["baselines_12sub"]["clc_b02"]
    print(f"  Ref 2B + CLC(0.2)                  | f0={eval_probs(P_clc0, Y0)['macro_f1']*100:6.3f}% | f1={eval_probs(P_clc1, Y1)['macro_f1']*100:6.3f}% | 12Sub MF1={m_clc['macro_f1']*100:6.3f}% | k={m_clc['kappa']:.4f} | N1={m_clc['per_class']['N1']*100:5.2f}% | N1AP={m_clc['n1_ap']:.4f}")
    for pol in ("fifo", "balanced"):
        zm_raw0, zm_adj0 = run_online_self_cal_retrieval(H0, Z_clc0, REC0, pol, M=32)
        zm_raw1, zm_adj1 = run_online_self_cal_retrieval(H1, Z_clc1, REC1, pol, M=32)
        for mode, z0_m, z1_m in [("raw_logit", zm_raw0, zm_raw1), ("prior_debiased", zm_adj0, zm_adj1)]:
            for alpha in (0.10, 0.15):
                p0 = softmax_np((1.0 - alpha) * Z_clc0 + alpha * z0_m)
                p1 = softmax_np((1.0 - alpha) * Z_clc1 + alpha * z1_m)
                p12 = np.concatenate([p0, p1])
                m0, m1, m12 = eval_probs(p0, Y0), eval_probs(p1, Y1), eval_probs(p12, Y12)
                bd = boot_diff(P_clc12, p12, Y12, SUB12)
                key = f"{pol}32_{mode}_a{int(alpha*100):02d}"
                results["suspicion_A1_zero_train_online_mem"][key] = dict(fold0=m0, fold1=m1, pooled12=m12, vs_clc02=bd)
                print(
                    f"  {key:34s} | f0={m0['macro_f1']*100:6.3f}% | f1={m1['macro_f1']*100:6.3f}% | 12Sub MF1={m12['macro_f1']*100:6.3f}% ({(m12['macro_f1']-m_clc['macro_f1'])*100:+.3f}pp) | "
                    f"k={m12['kappa']:.4f} | N1={m12['per_class']['N1']*100:5.2f}% | N1AP={m12['n1_ap']:.4f} | wins={bd['wins']} CI=[{bd['dmf1_ci'][0]:+.2f},{bd['dmf1_ci'][1]:+.2f}] ({bd['dmf1_p_pos']*100:4.1f}%)"
                )

    print("\n=== 2. SUSPICION A2: PRIOR-PRESERVING & CLASS-BALANCED TRACK 2 HEAD ON TOP OF 2B + CLC(0.2) ===")
    tr0 = {k: v for k, v in np.load(F0_TRAIN_CACHE, allow_pickle=False).items()}
    tr_subs = sorted(set(tr0["SUB"].tolist()))
    ordered_tr = sorted(tr_subs, key=lambda s: hashlib.sha256(f"m2-inner-split-v1|{s}".encode()).hexdigest())
    dev_subs = set(ordered_tr[:12])
    fit_subs = set(ordered_tr[12:])
    fit_idx = np.flatnonzero(np.isin(tr0["SUB"], list(fit_subs)))
    dev_idx = np.flatnonzero(np.isin(tr0["SUB"], list(dev_subs)))

    device = torch.device("cuda:0")
    counts = np.bincount(tr0["Y"][fit_idx], minlength=5).astype(np.float64)
    inv_sqrt = (counts.sum() / (5.0 * counts)) ** 0.5
    inv_sqrt = inv_sqrt / inv_sqrt.mean()
    cls_w = torch.tensor(inv_sqrt, dtype=torch.float32, device=device)

    for pol in ("no_mem", "fifo", "balanced"):
        tr_p = pack_split(tr0, pol)
        va0_p = pack_split(va0, pol)
        va1_p = pack_split(va1, pol)
        info, p0, p1 = train_eval_track2_fixed(pol, tr_p, fit_idx, dev_idx, va0_p, va1_p, cls_w, device)
        p12 = np.concatenate([p0, p1])
        m0, m1, m12 = eval_probs(p0, Y0), eval_probs(p1, Y1), eval_probs(p12, Y12)
        bd0 = boot_diff(P_clc0, p0, Y0, SUB0)
        bd12 = boot_diff(P_clc12, p12, Y12, SUB12)
        results["suspicion_A2_fixed_track2"][pol] = dict(info=info, fold0=m0, fold1=m1, pooled12=m12, fold0_vs_clc02=bd0, pooled12_vs_clc02=bd12)
        print(
            f"  Track2-Fixed {pol:10s} (ep={info['best_dev_epoch']})     | f0={m0['macro_f1']*100:6.3f}% | f1={m1['macro_f1']*100:6.3f}% | 12Sub MF1={m12['macro_f1']*100:6.3f}% ({(m12['macro_f1']-m_clc['macro_f1'])*100:+.3f}pp) | "
            f"k={m12['kappa']:.4f} | N1={m12['per_class']['N1']*100:5.2f}% | N1AP={m12['n1_ap']:.4f} | 12Sub wins={bd12['wins']} CI=[{bd12['dmf1_ci'][0]:+.2f},{bd12['dmf1_ci'][1]:+.2f}] ({bd12['dmf1_p_pos']*100:4.1f}%)"
        )

    print("\n=== 3. SUSPICION B: OFFLINE FULL-NIGHT CLINICAL PSG (0 PARAMS, 0 LABELS, 12 UNSEEN SUBJECTS) ===")
    for beta in (0.2, 0.3):
        z_off0 = offline_full_night_center_logits(Z2B0, REC0, beta)
        z_off1 = offline_full_night_center_logits(Z2B1, REC1, beta)
        p0, p1 = softmax_np(z_off0), softmax_np(z_off1)
        p12 = np.concatenate([p0, p1])
        m0, m1, m12 = eval_probs(p0, Y0), eval_probs(p1, Y1), eval_probs(p12, Y12)
        bd_vs_2b = boot_diff(P_2b12, p12, Y12, SUB12)
        bd_vs_clc = boot_diff(P_clc12, p12, Y12, SUB12)
        key = f"offline_full_center_b{int(beta*10):02d}"
        results["suspicion_B_offline_full_night"][key] = dict(fold0=m0, fold1=m1, pooled12=m12, vs_2b=bd_vs_2b, vs_online_clc02=bd_vs_clc)
        print(
            f"  {key:34s} | f0={m0['macro_f1']*100:6.3f}% | f1={m1['macro_f1']*100:6.3f}% | 12Sub MF1={m12['macro_f1']*100:6.3f}% (vs 2B {(m12['macro_f1']-results['baselines_12sub']['probe_2b']['macro_f1'])*100:+.3f}pp) | "
            f"k={m12['kappa']:.4f} | N1={m12['per_class']['N1']*100:5.2f}% | N1AP={m12['n1_ap']:.4f} | vs 2B wins={bd_vs_2b['wins']} CI=[{bd_vs_2b['dmf1_ci'][0]:+.2f},{bd_vs_2b['dmf1_ci'][1]:+.2f}] ({bd_vs_2b['dmf1_p_pos']*100:4.1f}%)"
        )
        if beta == 0.2:
            zr0 = run_offline_bidirectional_balanced32(H0, z_off0, REC0, M=32)
            zr1 = run_offline_bidirectional_balanced32(H1, z_off1, REC1, M=32)
            for alpha in (0.10, 0.15):
                pb0 = softmax_np((1.0 - alpha) * z_off0 + alpha * zr0)
                pb1 = softmax_np((1.0 - alpha) * z_off1 + alpha * zr1)
                pb12 = np.concatenate([pb0, pb1])
                mb0, mb1, mb12 = eval_probs(pb0, Y0), eval_probs(pb1, Y1), eval_probs(pb12, Y12)
                bd_b = boot_diff(p12, pb12, Y12, SUB12)
                bkey = f"offline_b02_bidir_bal32_a{int(alpha*100):02d}"
                results["suspicion_B_offline_full_night"][bkey] = dict(fold0=mb0, fold1=mb1, pooled12=mb12, vs_offline_b02=bd_b)
                print(
                    f"  {bkey:34s} | f0={mb0['macro_f1']*100:6.3f}% | f1={mb1['macro_f1']*100:6.3f}% | 12Sub MF1={mb12['macro_f1']*100:6.3f}% (vs Off-b02 {(mb12['macro_f1']-m12['macro_f1'])*100:+.3f}pp) | "
                    f"k={mb12['kappa']:.4f} | N1={mb12['per_class']['N1']*100:5.2f}% | N1AP={mb12['n1_ap']:.4f} | vs Off-b02 wins={bd_b['wins']} CI=[{bd_b['dmf1_ci'][0]:+.2f},{bd_b['dmf1_ci'][1]:+.2f}] ({bd_b['dmf1_p_pos']*100:4.1f}%)"
                )

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.monotonic()-t0:.1f}s -> {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
