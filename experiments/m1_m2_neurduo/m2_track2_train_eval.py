"""M2 Track 2: Lightweight learned WholeNightMemoryHead (~200K params) comparing 4 matched M=32 policies + No-Memory ablation."""

import hashlib
import json
import os
import time
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


VAL_CACHE = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track1-r1/fold0_val_cache.npz")
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track2-r1")
TRAIN_CACHE = OUT_DIR / "fold0_train_cache.npz"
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


def precompute_causal_stats(H: np.ndarray, Z2B: np.ndarray, REC: np.ndarray):
    """Strictly causal running mean of H and centered Z2B, plus log1p(t/20) and per-epoch entropy."""
    N = len(H)
    P2B = softmax_np(Z2B.astype(np.float64)).astype(np.float32)
    ENT = -(P2B * np.log(np.clip(P2B, 1e-12, 1.0))).sum(axis=-1, keepdims=True).astype(np.float32)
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
    return P2B, ENT, H_DIFF, Z_BIAS, T_ENC


def evict_most_redundant(bank_idx, sim_matrix):
    idx = np.array(bank_idx, dtype=np.int64)
    sub_sim = sim_matrix[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub_sim, -2.0)
    bank_idx.pop(int(np.argmax(sub_sim.max(axis=1))))


def build_policy_banks(H: np.ndarray, P2B: np.ndarray, ENT: np.ndarray, REC: np.ndarray, policy: str, M: int = M_SLOTS):
    """Return global_slot_idx [N, M] (int32), slot_mask [N, M] (bool), slot_age [N, M] (float32)."""
    N = len(H)
    Hn = H.astype(np.float32)
    Hn = Hn / np.maximum(np.linalg.norm(Hn, axis=-1, keepdims=True), 1e-12)
    slot_idx = np.zeros((N, M), dtype=np.int32)
    slot_mask = np.zeros((N, M), dtype=np.bool_)
    slot_age = np.zeros((N, M), dtype=np.float32)
    rng = np.random.default_rng(20261124)

    per_cls_q = M // 5
    ent_q = M - 5 * per_cls_q

    for a, b in recording_spans(REC):
        L = b - a
        sim = Hn[a:b] @ Hn[a:b].T
        Pr = P2B[a:b]
        er = ENT[a:b, 0]
        bank = []
        cls_banks = [[] for _ in range(5)]
        ent_bank = []

        for t in range(L):
            if t < 20:
                continue
            new_s = t - 20
            if policy == "fifo":
                bank.append(new_s)
                if len(bank) > M:
                    bank.pop(0)
            elif policy == "random":
                seen = new_s + 1
                if len(bank) < M:
                    bank.append(new_s)
                else:
                    j = int(rng.integers(0, seen))
                    if j < M:
                        bank[j] = new_s
            elif policy == "diversity":
                bank.append(new_s)
                if len(bank) > M:
                    evict_most_redundant(bank, sim)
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


class WholeNightMemoryHead(nn.Module):
    def __init__(self, use_memory: bool = True, d_h: int = 256, d_mem: int = 128, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.use_memory = use_memory
        self.ln_h = nn.LayerNorm(d_h)
        self.ln_diff = nn.LayerNorm(d_h)
        q_dim = d_h + d_h + 5 + 5 + 1  # h_t, h_t - mu_h, z_2b, z_bias, t_enc
        self.q_proj = nn.Sequential(nn.Linear(q_dim, d_mem), nn.LayerNorm(d_mem), nn.GELU(), nn.Dropout(dropout))

        if use_memory:
            m_dim = d_h + 5 + 1 + 1  # LN(h_s), p_s, ent_s, age_s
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
        self.out = nn.Linear(d_mem, 5)
        # Zero-initialized residual head: step 0 == Probe 2B bit-for-bit!
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h_t, h_diff, z_in, z_base, z_bias, t_enc, mem_h=None, mem_p=None, mem_ent=None, mem_age=None, mem_mask=None):
        q_feat = torch.cat([self.ln_h(h_t), self.ln_diff(h_diff), z_in, z_bias, t_enc], dim=-1)
        q = self.q_proj(q_feat)  # [B, d_mem]

        if self.use_memory:
            m_feat = torch.cat([self.ln_h(mem_h), mem_p, mem_ent, mem_age.unsqueeze(-1)], dim=-1)  # [B, M, m_dim]
            k = self.k_proj(m_feat)
            v = self.v_proj(m_feat)
            has_any = mem_mask.any(dim=1)  # [B]
            # Avoid all-masked NaN in MHA by temporarily unmasking slot 0 for rows with 0 memory, then zeroing output
            safe_kpm = ~mem_mask
            safe_kpm = safe_kpm.clone()
            safe_kpm[~has_any, 0] = False
            ctx, _ = self.attn(q.unsqueeze(1), k, v, key_padding_mask=safe_kpm, need_weights=False)
            ctx = self.mem_ln(ctx.squeeze(1)) * has_any.unsqueeze(-1).to(q.dtype)
            fused = torch.cat([q, ctx], dim=-1)
        else:
            fused = q

        delta = self.out(self.mlp(fused))
        return z_base + delta


def pack_split(cache, policy_name):
    H = cache["H"].astype(np.float32)
    Z2B = cache["Z2B"].astype(np.float32)
    Y = cache["Y"].astype(np.int64)
    SUB = cache["SUB"]
    REC = cache["REC"]
    P2B, ENT, H_DIFF, Z_BIAS, T_ENC = precompute_causal_stats(H, Z2B, REC)
    banks = None
    if policy_name != "no_mem_offset":
        banks = build_policy_banks(H, P2B, ENT, REC, policy_name, M=M_SLOTS)
    return dict(H=H, Z2B=Z2B, P2B=P2B, ENT=ENT, H_DIFF=H_DIFF, Z_BIAS=Z_BIAS, T_ENC=T_ENC, Y=Y, SUB=SUB, banks=banks)


@torch.no_grad()
def predict_split(model, split_data, indices, device, batch_size=1024):
    model.eval()
    H = torch.from_numpy(split_data["H"])
    Z2B = torch.from_numpy(split_data["Z2B"])
    P2B = torch.from_numpy(split_data["P2B"])
    ENT = torch.from_numpy(split_data["ENT"])
    H_DIFF = torch.from_numpy(split_data["H_DIFF"])
    Z_BIAS = torch.from_numpy(split_data["Z_BIAS"])
    T_ENC = torch.from_numpy(split_data["T_ENC"])
    banks = split_data["banks"]

    out_logits = np.zeros((len(indices), 5), dtype=np.float64)
    for b0 in range(0, len(indices), batch_size):
        idx = indices[b0:b0 + batch_size]
        ht = H[idx].to(device)
        hd = H_DIFF[idx].to(device)
        zb = Z2B[idx].to(device)
        zbi = Z_BIAS[idx].to(device)
        te = T_ENC[idx].to(device)
        if model.use_memory:
            s_idx = torch.from_numpy(banks[0][idx]).long()
            s_msk = torch.from_numpy(banks[1][idx]).to(device)
            s_age = torch.from_numpy(banks[2][idx]).to(device)
            mh = H[s_idx].to(device)
            mp = P2B[s_idx].to(device)
            me = ENT[s_idx].to(device)
            logits = model(ht, hd, zb, zb, zbi, te, mh, mp, me, s_age, s_msk)
        else:
            logits = model(ht, hd, zb, zb, zbi, te)
        out_logits[b0:b0 + len(idx)] = logits.cpu().numpy().astype(np.float64)
    return softmax_np(out_logits)


def train_one_arm(policy_name: str, tr_data: dict, fit_idx: np.ndarray, dev_idx: np.ndarray, val_data: dict, device: torch.device):
    torch.manual_seed(20261124)
    np.random.seed(20261124)
    use_mem = policy_name != "no_mem_offset"
    model = WholeNightMemoryHead(use_memory=use_mem, d_h=256, d_mem=128, n_heads=4, dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    H = torch.from_numpy(tr_data["H"])
    Z2B = torch.from_numpy(tr_data["Z2B"])
    P2B = torch.from_numpy(tr_data["P2B"])
    ENT = torch.from_numpy(tr_data["ENT"])
    H_DIFF = torch.from_numpy(tr_data["H_DIFF"])
    Z_BIAS = torch.from_numpy(tr_data["Z_BIAS"])
    T_ENC = torch.from_numpy(tr_data["T_ENC"])
    Y = torch.from_numpy(tr_data["Y"])
    banks = tr_data["banks"]

    epochs = 12
    batch_size = 512
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    total_steps = epochs * ((len(fit_idx) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    best_dev_mf1 = -1.0
    best_epoch = 0
    best_state = None
    rng = np.random.default_rng(20261124)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(fit_idx)
        for b0 in range(0, len(perm), batch_size):
            idx = perm[b0:b0 + batch_size]
            ht = H[idx].to(device)
            hd = H_DIFF[idx].to(device)
            zb_raw = Z2B[idx].to(device)
            zbi = Z_BIAS[idx].to(device)
            te = T_ENC[idx].to(device)
            yb = Y[idx].to(device)

            # Anti-overfit calibration: soften/perturb train-split logits to simulate unseen-subject uncertainty
            temp = torch.empty((len(idx), 1), device=device).uniform_(1.0, 1.8)
            zb_cal = zb_raw / temp + 0.25 * torch.randn_like(zb_raw)
            z_in = zb_cal.clone()
            drop_mask = torch.rand((len(idx), 1), device=device) < 0.20
            z_in = torch.where(drop_mask, torch.zeros_like(z_in), z_in)

            if use_mem:
                s_idx = torch.from_numpy(banks[0][idx]).long()
                s_msk = torch.from_numpy(banks[1][idx]).to(device)
                s_age = torch.from_numpy(banks[2][idx]).to(device)
                mh = H[s_idx].to(device)
                mp = P2B[s_idx].to(device)
                me = ENT[s_idx].to(device)
                logits = model(ht, hd, z_in, zb_cal, zbi, te, mh, mp, me, s_age, s_msk)
            else:
                logits = model(ht, hd, z_in, zb_cal, zbi, te)

            loss = F.cross_entropy(logits, yb, label_smoothing=0.03)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        # Evaluate strictly on 12 inner-dev subjects (NEVER touches fold0 val!)
        p_dev = predict_split(model, tr_data, dev_idx, device)
        dev_m = eval_probs(p_dev, tr_data["Y"][dev_idx])
        if dev_m["macro_f1"] > best_dev_mf1:
            best_dev_mf1 = dev_m["macro_f1"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_idx = np.arange(len(val_data["Y"]), dtype=np.int64)
    p_val = predict_split(model, val_data, val_idx, device)
    val_m = eval_probs(p_val, val_data["Y"])
    return dict(
        n_params=n_params,
        best_inner_dev_epoch=best_epoch,
        best_inner_dev_mf1=best_dev_mf1,
        val_metrics=val_m,
    ), p_val


def main():
    t0 = time.monotonic()
    assert TRAIN_CACHE.exists() and VAL_CACHE.exists(), "Run m2_extract_train_cache.py and m2_track1_eval.py first"
    tr_raw = {k: v for k, v in np.load(TRAIN_CACHE, allow_pickle=False).items()}
    va_raw = {k: v for k, v in np.load(VAL_CACHE, allow_pickle=False).items()}

    # Deterministic 44-fit / 12-inner-dev split strictly inside the 56 fold0 train subjects
    tr_subs = sorted(set(tr_raw["SUB"].tolist()))
    va_subs = sorted(set(va_raw["SUB"].tolist()))
    assert len(tr_subs) == 56 and len(va_subs) == 6 and not set(tr_subs).intersection(va_subs)
    ordered_tr = sorted(tr_subs, key=lambda s: hashlib.sha256(f"m2-inner-split-v1|{s}".encode()).hexdigest())
    dev_subs = set(ordered_tr[:12])
    fit_subs = set(ordered_tr[12:])
    fit_idx = np.flatnonzero(np.isin(tr_raw["SUB"], list(fit_subs)))
    dev_idx = np.flatnonzero(np.isin(tr_raw["SUB"], list(dev_subs)))
    print(f"Split OK: 44 fit subjects ({len(fit_idx)} epochs) | 12 inner-dev subjects ({len(dev_idx)} epochs) | 6 unseen val ({len(va_raw['Y'])} epochs)", flush=True)

    device = torch.device("cuda:0")
    P2B_val = softmax_np(va_raw["Z2B"].astype(np.float64))
    Y_val = va_raw["Y"].astype(np.int64)
    SUB_val = va_raw["SUB"]
    base_val = eval_probs(P2B_val, Y_val)

    # Also compute Track 1B causal_logit_center b=0.3 for reference
    Z_cal = va_raw["Z2B"].astype(np.float64).copy()
    for a, b in recording_spans(va_raw["REC"]):
        counts = np.arange(1, b - a + 1)[:, None]
        rm = np.cumsum(Z_cal[a:b], axis=0) / counts
        Z_cal[a + 20:b] = Z_cal[a + 20:b] - 0.3 * (rm[20:] - rm[20:].mean(axis=1, keepdims=True))
    P_clc = softmax_np(Z_cal)

    policies = ("no_mem_offset", "fifo", "random", "diversity", "balanced")
    results = dict(
        fit_subjects=sorted(fit_subs),
        inner_dev_subjects=sorted(dev_subs),
        unseen_val_subjects=va_subs,
        probe_2b_baseline=base_val,
        track1b_causal_center_b03=eval_probs(P_clc, Y_val),
        track1b_vs_2b=boot_diff(P2B_val, P_clc, Y_val, SUB_val),
        arms={},
        pairwise_bootstrap={},
    )
    arm_probs = {}

    print("\n=== TRACK 2: LIGHTWEIGHT LEARNED WholeNightMemoryHead (44 FIT / 12 INNER-DEV -> 6 UNSEEN VAL) ===")
    print(f"{'Arm':15s} {'Params':>7s} {'BestEp':>6s} | {'Val MF1':>7s} {'dMF1':>8s} | {'Kappa':>6s} | {'CE':>6s} | {'N1F1':>6s} {'N3F1':>6s} {'REM':>6s} | {'N1AP':>6s} | {'Wins':>4s} {'95% CI (P>0)':>24s}")
    for pol in policies:
        t_p = time.monotonic()
        tr_packed = pack_split(tr_raw, pol)
        va_packed = pack_split(va_raw, pol)
        arm_res, p_val = train_one_arm(pol, tr_packed, fit_idx, dev_idx, va_packed, device)
        bd = boot_diff(P2B_val, p_val, Y_val, SUB_val)
        arm_res["vs_probe_2b"] = bd
        arm_res["seconds"] = time.monotonic() - t_p
        results["arms"][pol] = arm_res
        arm_probs[pol] = p_val
        vm = arm_res["val_metrics"]
        print(
            f"{pol:15s} {arm_res['n_params']:7d} {arm_res['best_inner_dev_epoch']:6d} | "
            f"{vm['macro_f1']*100:6.3f}% {(vm['macro_f1']-base_val['macro_f1'])*100:+7.3f}pp | "
            f"{vm['kappa']:6.4f} | {vm['ce']:6.4f} | "
            f"{vm['per_class']['N1']*100:5.2f}% {vm['per_class']['N3']*100:5.2f}% {vm['per_class']['REM']*100:5.2f}% | "
            f"{vm['n1_ap']:6.4f} | {bd['wins']:>4s} [{bd['dmf1_ci'][0]:+.2f},{bd['dmf1_ci'][1]:+.2f}] ({bd['dmf1_p_pos']*100:4.1f}%)"
        )

    print("\n--- TRACK 2 PAIRWISE BOOTSTRAP (MATCHED M=32 POLICIES & NO-MEMORY ABLATION) ---")
    for a_k, b_k in [("no_mem_offset", "balanced"), ("fifo", "balanced"), ("random", "balanced"),
                     ("no_mem_offset", "diversity"), ("fifo", "diversity")]:
        bd = boot_diff(arm_probs[a_k], arm_probs[b_k], Y_val, SUB_val)
        results["pairwise_bootstrap"][f"{b_k}_vs_{a_k}"] = bd
        print(f"  {b_k:12s} vs {a_k:13s} | wins={bd['wins']} | dMF1 CI=[{bd['dmf1_ci'][0]:+.3f}, {bd['dmf1_ci'][1]:+.3f}]pp (P>0: {bd['dmf1_p_pos']*100:.1f}%) | dAP CI=[{bd['dap_ci'][0]:+.4f}, {bd['dap_ci'][1]:+.4f}]")

    print(f"\n  Ref Track 1B causal_logit_center(0.3) vs 2B: wins={results['track1b_vs_2b']['wins']} | dMF1 CI=[{results['track1b_vs_2b']['dmf1_ci'][0]:+.3f}, {results['track1b_vs_2b']['dmf1_ci'][1]:+.3f}]pp (P>0: {results['track1b_vs_2b']['dmf1_p_pos']*100:.1f}%)")
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.monotonic()-t0:.1f}s -> {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
