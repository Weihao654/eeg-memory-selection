"""M2 Track 1: Whole-night external memory retention policies (A-D) & zero-training unsupervised retrieval on fold0 FIFO16 e08."""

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


BASE = Path("/var/lib/nd055-vss-20261118-r1")
RELEASE = BASE / "release-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4"
CKPT = BASE / "control-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4/runs/m1-5-fold0-resume-seed1-fifo16-headlr2e4-e17-e20-r4/fold0/best.pt"
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track1-r1")
CACHE_PATH = OUT_DIR / "fold0_val_cache.npz"
CLASSES = ("W", "N1", "N2", "N3", "REM")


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
    dm, dce, dap = [], [], []
    for _ in range(2000):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([sub_idx[uniq[i]] for i in draw])
        ea = eval_probs(probs_a[idx], y[idx])
        eb = eval_probs(probs_b[idx], y[idx])
        dm.append((eb["macro_f1"] - ea["macro_f1"]) * 100.0)
        dce.append(eb["ce"] - ea["ce"])
        dap.append(eb["n1_ap"] - ea["n1_ap"])
    return dict(
        wins=f"{wins}/{len(uniq)}",
        dmf1_ci=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
        dmf1_p_pos=float(np.mean(np.array(dm) > 0)),
        dce_ci=[float(np.percentile(dce, 2.5)), float(np.percentile(dce, 97.5))],
        dap_ci=[float(np.percentile(dap, 2.5)), float(np.percentile(dap, 97.5))],
    )


@torch.no_grad()
def run_context_varlen(ctx, h_seq):
    x = h_seq
    for layer, ln in zip(ctx.layers, ctx.lns):
        x = x + ctx.drop(layer(ln(x)))
    return ctx.out(ctx.norm(x))


@torch.no_grad()
def extract_or_load_cache():
    if CACHE_PATH.exists():
        d = np.load(CACHE_PATH, allow_pickle=False)
        return {k: d[k] for k in d.files}

    sys.path[:0] = [str(RELEASE), str(RELEASE / "source"), str(RELEASE / "experiments/ND-029"),
                    str(RELEASE / "experiments/ND-039")]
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
        window_policy="recording-bridge", fold=0, split="val",
        data_root=BASE / "input/ND-028", reference_root=RELEASE / "input/ND-029",
    )
    params = SimpleNamespace(
        channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        model_config=load_model_config(pretrain_config=str(RELEASE / "source/configs/pretrain/small.json")),
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=0.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False,
    )
    model = SeqModel(Model(params), params)
    saved = torch.load(CKPT, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 8 and saved["counts"]["test_calls"] == 0
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()

    t0 = time.monotonic()
    records = defaultdict(list)
    for wid in sorted(loader.allowed):
        batch = loader.batch([wid])
        x = torch.as_tensor(batch["X"], device=device)
        m_np = batch["mask"][0]
        y = batch["y"][0]
        sources = batch["sources"][0]
        h_cpu = model.encode(x)[0].detach().cpu().numpy().astype(np.float32)
        for pos in range(20):
            if m_np[pos]:
                src = sources[pos]
                records[src["recording"]].append((int(src["orig_epoch_idx"]), h_cpu[pos], int(y[pos]), src["subject"]))

    H_list, Z2B_list, Y_list, SUB_list, REC_list, IDX_list = [], [], [], [], [], []
    for rec_id in sorted(records):
        rows = sorted(records[rec_id], key=lambda r: r[0])
        orig = np.array([r[0] for r in rows], dtype=np.int64)
        H = np.stack([r[1] for r in rows], axis=0)
        Y = np.array([r[2] for r in rows], dtype=np.int64)
        SUB = np.array([r[3] for r in rows])
        REC = np.array([rec_id] * len(rows))

        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2B = np.zeros((len(rows), 5), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            L_seg = e - s
            seg_h = torch.from_numpy(H[s:e]).to(device)
            if L_seg > 0:
                pref = run_context_varlen(model.context, seg_h[:min(19, L_seg)].unsqueeze(0))[0]
                Z2B[s:s + min(19, L_seg)] = pref.cpu().numpy()
            if L_seg > 19:
                win_idx = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
                for b0 in range(0, len(win_idx), 256):
                    bh = torch.from_numpy(H[s:e][win_idx[b0:b0 + 256]]).to(device)
                    Z2B[s + 19 + b0:s + 19 + b0 + len(bh)] = model.context(bh)[:, -1, :].cpu().numpy()

        H_list.append(H); Z2B_list.append(Z2B); Y_list.append(Y)
        SUB_list.append(SUB); REC_list.append(REC); IDX_list.append(orig)

    cache = dict(
        H=np.concatenate(H_list, axis=0),
        Z2B=np.concatenate(Z2B_list, axis=0),
        Y=np.concatenate(Y_list, axis=0),
        SUB=np.concatenate(SUB_list, axis=0),
        REC=np.concatenate(REC_list, axis=0),
        ORIG_IDX=np.concatenate(IDX_list, axis=0),
    )
    np.savez_compressed(CACHE_PATH, **cache)
    print(f"[cache] extracted & saved {len(cache['Y'])} epochs in {time.monotonic()-t0:.1f}s -> {CACHE_PATH}", flush=True)
    return cache


def evict_most_redundant(bank_idx, sim_matrix):
    """Given list of indices `bank_idx`, drop the one with highest max cosine similarity to another slot."""
    idx = np.array(bank_idx, dtype=np.int64)
    sub_sim = sim_matrix[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub_sim, -2.0)
    redundancy = sub_sim.max(axis=1)
    drop_pos = int(np.argmax(redundancy))
    bank_idx.pop(drop_pos)


def run_policy_retrieval(H_norm, P_2b, Y, REC, policy: str, M: int, K: int = 16, tau: float = 0.1):
    """Strictly causal external memory bank (s <= t - 20) returning (P_unsup_raw, P_unsup_prior_adj, P_oracle)."""
    N = len(Y)
    Y_oh = np.eye(5, dtype=np.float64)[Y]
    P_unsup_raw = P_2b.copy()
    P_unsup_adj = P_2b.copy()
    P_oracle = P_2b.copy()
    ent = -(P_2b * np.log(np.clip(P_2b, 1e-12, 1.0))).sum(axis=-1)

    recs = []
    start = 0
    for i in range(1, N):
        if REC[i] != REC[start]:
            recs.append((start, i))
            start = i
    recs.append((start, N))

    rng = np.random.default_rng(20261124)

    for a, b in recs:
        Hr = H_norm[a:b]
        Pr = P_2b[a:b]
        Yr = Y_oh[a:b]
        er = ent[a:b]
        L = b - a
        sim = Hr @ Hr.T

        bank = []  # list of local indices in [0..L-1]
        # For Policy D (balanced per-class quotas + high-entropy pool)
        per_cls_q = M // 5 if M > 0 else 0
        ent_q = M - 5 * per_cls_q if M > 0 else 0
        cls_banks = [[] for _ in range(5)]
        ent_bank = []

        for t in range(L):
            if t < 20:
                continue
            new_s = t - 20
            # 1. Update bank strictly causally with new_s
            if policy == "full":
                bank.append(new_s)
            elif policy == "fifo":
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
                        # Keep highest entropy among candidates
                        worst = int(np.argmin([er[idx] for idx in ent_bank]))
                        ent_bank.pop(worst)
                bank = [idx for cb in cls_banks for idx in cb] + ent_bank
            else:
                raise ValueError(policy)

            if not bank:
                continue
            b_arr = np.array(bank, dtype=np.int64)
            s_vec = sim[t, b_arr]
            k_eff = min(K, len(b_arr))
            if k_eff < len(b_arr):
                top_local = np.argpartition(-s_vec, k_eff - 1)[:k_eff]
                sel_idx = b_arr[top_local]
                sel_sim = s_vec[top_local]
            else:
                sel_idx = b_arr
                sel_sim = s_vec

            w = softmax_np(sel_sim / tau)
            # Oracle retrieval
            P_oracle[a + t] = w @ Yr[sel_idx]
            # Unsupervised raw retrieval (similarity-weighted only, no confidence bias)
            p_raw = w @ Pr[sel_idx]
            P_unsup_raw[a + t] = p_raw
            # Prior-adjusted unsupervised retrieval (correct for bank marginal class imbalance)
            bank_prior = np.clip(Pr[b_arr].mean(axis=0), 0.02, 1.0)
            adj = p_raw / (bank_prior ** 0.5)
            P_unsup_adj[a + t] = adj / max(adj.sum(), 1e-12)

    return P_unsup_raw, P_unsup_adj, P_oracle


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = extract_or_load_cache()
    H = cache["H"].astype(np.float64)
    Hn = H / np.maximum(np.linalg.norm(H, axis=-1, keepdims=True), 1e-12)
    Z2B = cache["Z2B"].astype(np.float64)
    P2B = softmax_np(Z2B)
    Y = cache["Y"].astype(np.int64)
    SUB = cache["SUB"]
    REC = cache["REC"]

    base_2b = eval_probs(P2B, Y)
    print(f"\n=== PROBE 2B BASELINE (fold0 FIFO16 e08, L=20 causal slide) ===")
    print(f"  MF1={base_2b['macro_f1']*100:.3f}% | k={base_2b['kappa']:.4f} | CE={base_2b['ce']:.4f} | N1={base_2b['per_class']['N1']*100:.2f}% | N3={base_2b['per_class']['N3']*100:.2f}% | REM={base_2b['per_class']['REM']*100:.2f}% | N1AP={base_2b['n1_ap']:.4f}")

    results = dict(probe_2b_baseline=base_2b, track_1a_oracle={}, track_1b_unsup={})
    oracle_probs = {}
    unsup_probs = {}

    print("\n=== TRACK 1A: ORACLE PAST-LABEL RETENTION CURVE (alpha=0.3 blend with Probe 2B) ===")
    print(f"{'Policy':14s} {'M':>4s} | {'MF1':>7s} {'dMF1':>8s} | {'Kappa':>6s} | {'CE':>6s} {'dCE':>8s} | {'N1F1':>6s} {'N3F1':>6s} {'REM':>6s} | {'N1AP':>6s}")
    configs = [("full", 0)] + [(pol, M) for M in (16, 32, 64) for pol in ("fifo", "random", "diversity", "balanced")]
    for pol, M in configs:
        pu_raw, pu_adj, po = run_policy_retrieval(Hn, P2B, Y, REC, pol, M, K=16, tau=0.1)
        p_or_blend = 0.7 * P2B + 0.3 * po
        mo = eval_probs(p_or_blend, Y)
        key = f"{pol}_{M}" if M > 0 else "full_inf"
        results["track_1a_oracle"][key] = mo
        oracle_probs[key] = p_or_blend
        unsup_probs[key] = (pu_raw, pu_adj)
        m_str = "inf" if M == 0 else str(M)
        print(
            f"{pol:14s} {m_str:>4s} | {mo['macro_f1']*100:6.3f}% {(mo['macro_f1']-base_2b['macro_f1'])*100:+7.3f}pp | "
            f"{mo['kappa']:6.4f} | {mo['ce']:6.4f} {mo['ce']-base_2b['ce']:+8.4f} | "
            f"{mo['per_class']['N1']*100:5.2f}% {mo['per_class']['N3']*100:5.2f}% {mo['per_class']['REM']*100:5.2f}% | {mo['n1_ap']:6.4f}"
        )

    print("\n--- TRACK 1A GATE 1 BOOTSTRAP COMPARISONS AT M=32 ---")
    gate1_boots = {}
    for a_key, b_key in [("fifo_32", "diversity_32"), ("random_32", "diversity_32"),
                         ("fifo_32", "balanced_32"), ("random_32", "balanced_32"),
                         ("diversity_32", "full_inf")]:
        bd = boot_diff(oracle_probs[a_key], oracle_probs[b_key], Y, SUB)
        gate1_boots[f"{b_key}_vs_{a_key}"] = bd
        print(f"  {b_key:12s} vs {a_key:12s} | wins={bd['wins']} | dMF1 CI=[{bd['dmf1_ci'][0]:+.3f}, {bd['dmf1_ci'][1]:+.3f}]pp (P>0: {bd['dmf1_p_pos']*100:.1f}%) | dCE CI=[{bd['dce_ci'][0]:+.4f}, {bd['dce_ci'][1]:+.4f}]")
    results["gate1_bootstrap"] = gate1_boots

    print("\n=== TRACK 1B: TRAINING-FREE UNSUPERVISED RETRIEVAL & CAUSAL LOGIT CENTERING ===")
    for key in ("fifo_32", "random_32", "diversity_32", "balanced_32", "full_inf"):
        pu_raw, pu_adj = unsup_probs[key]
        for tag, p_mem in (("raw", pu_raw), ("prior_adj", pu_adj)):
            for alpha in (0.1, 0.2):
                pb = (1.0 - alpha) * P2B + alpha * p_mem
                m = eval_probs(pb, Y)
                results["track_1b_unsup"][f"{key}_{tag}_a{alpha:.1f}"] = m
                if alpha == 0.2:
                    print(
                        f"  {key:12s} {tag:9s} a=0.2 | MF1={m['macro_f1']*100:6.3f}% ({(m['macro_f1']-base_2b['macro_f1'])*100:+6.3f}pp) | "
                        f"k={m['kappa']:.4f} | CE={m['ce']:.4f} | N1={m['per_class']['N1']*100:5.2f}% | REM={m['per_class']['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}"
                    )

    # Causal subject-level logit centering (unsupervised, strictly past 0..t, global mean from uniform/neutral)
    recs = []
    start = 0
    for i in range(1, len(Y)):
        if REC[i] != REC[start]:
            recs.append((start, i)); start = i
    recs.append((start, len(Y)))
    # Compute global mean logit across recording as reference? No, strictly causal per-recording mean centering toward 0-mean per class!
    for beta in (0.1, 0.2, 0.3):
        Z_cal = Z2B.copy()
        for a, b in recs:
            # Causal running mean of Z2B[a..a+t] minus its across-class average (so we only remove per-subject class-offset drift)
            csum = np.cumsum(Z2B[a:b], axis=0)
            counts = np.arange(1, b - a + 1)[:, None]
            rmean = csum / counts
            # Compare against recording-neutral mean (global Z2B mean is ~known from training set; use 0-centered deviation)
            z_centered = Z2B[a:b] - beta * (rmean - rmean.mean(axis=1, keepdims=True))
            # Only apply after t >= 20
            Z_cal[a + 20:b] = z_centered[20:]
        m = eval_probs(softmax_np(Z_cal), Y)
        results["track_1b_unsup"][f"causal_logit_center_b{beta:.1f}"] = m
        print(
            f"  causal_logit_center b={beta:.1f} | MF1={m['macro_f1']*100:6.3f}% ({(m['macro_f1']-base_2b['macro_f1'])*100:+6.3f}pp) | "
            f"k={m['kappa']:.4f} | CE={m['ce']:.4f} | N1={m['per_class']['N1']*100:5.2f}% | REM={m['per_class']['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}"
        )

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Track 1 results -> {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
