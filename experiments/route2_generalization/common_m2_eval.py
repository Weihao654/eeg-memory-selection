"""Shared, bit-for-bit faithful M2 Training-Free Causal Whole-Night Inference & Paired Bootstrap Engine.
Matches m2_step1_finalize_probe.py and m2_full_5fold_test_seal.py with 0 hyperparameter retuning:
  - Stage 1: Probe 2B (bounded causal sliding L=20 prefix)
  - Stage 2: 2B + Causal Logit Centering (beta=0.20, t>=20)
  - Stage 3a/3b: CLC(0.20) + Unsup FIFO-32 vs Online Balanced-32 (M=32, K=16, tau=0.1, alpha=0.15)
  - Stage 4a/4b/4c: Oracle FIFO-32 / Random-32 / Balanced-32 (M=32, K=16, tau=0.1, alpha=0.30)
  - Paired Subject-Block Bootstrap (B=2000, seed=20261118)
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


CLASSES = ("W", "N1", "N2", "N3", "REM")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def boot_diff(probs_a: np.ndarray, probs_b: np.ndarray, y: np.ndarray, subs: np.ndarray, seed: int = 20261118) -> dict:
    uniq = sorted(set(subs.tolist()))
    sub_idx = {s: np.flatnonzero(subs == s) for s in uniq}
    wins = sum(
        int(
            eval_probs(probs_b[sub_idx[s]], y[sub_idx[s]])["macro_f1"]
            > eval_probs(probs_a[sub_idx[s]], y[sub_idx[s]])["macro_f1"]
        )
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


def evict_most_redundant(bank_idx: list[int], sim_matrix: np.ndarray) -> None:
    idx = np.array(bank_idx, dtype=np.int64)
    sub_sim = sim_matrix[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub_sim, -2.0)
    bank_idx.pop(int(np.argmax(sub_sim.max(axis=1))))


def run_online_self_cal_retrieval(
    H: np.ndarray,
    Z_clc: np.ndarray,
    REC: np.ndarray,
    policy: str,
    M: int = 32,
    K: int = 16,
    tau: float = 0.1,
) -> np.ndarray:
    """Locked training-free online logit-space retrieval on top of Z_clc (s <= t - 20)."""
    P_clc = softmax_np(Z_clc)
    ent = -(P_clc * np.log(np.clip(P_clc, 1e-12, 1.0))).sum(axis=-1)
    Z_mem = Z_clc.astype(np.float64).copy()

    per_cls_q = M // 5
    ent_q = M - 5 * per_cls_q

    for a, b in recording_spans(REC):
        L = b - a
        if L <= 20:
            continue
        counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
        mu_h = np.cumsum(H[a:b].astype(np.float64), axis=0) / counts
        Hc = H[a:b].astype(np.float64) - 0.5 * mu_h
        Hc = Hc / np.maximum(np.linalg.norm(Hc, axis=-1, keepdims=True), 1e-12)
        sim = Hc @ Hc.T
        Pr = P_clc[a:b]
        Zr = Z_clc[a:b]
        er = ent[a:b]

        bank: list[int] = []
        cls_banks: list[list[int]] = [[] for _ in range(5)]
        ent_bank: list[int] = []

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
                raise ValueError(f"Unknown policy: {policy}")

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
            z_ret = w @ Zr[sel_idx]
            z_ret = z_ret - z_ret.mean()
            Z_mem[a + t] = z_ret

    return Z_mem


def eval_oracle_policies(
    H: np.ndarray,
    P_2b: np.ndarray,
    Y: np.ndarray,
    REC: np.ndarray,
    M: int = 32,
    K: int = 16,
    tau: float = 0.1,
    alpha: float = 0.30,
) -> dict[str, np.ndarray]:
    """Locked Gate 1 Oracle retention benchmark (FIFO-32 vs Random-32 vs Balanced-32, s <= t - 20)."""
    N = len(Y)
    out = {k: P_2b.astype(np.float64).copy() for k in ("fifo", "random", "balanced")}
    per_cls_q = M // 5
    extra_q = M - 5 * per_cls_q
    rng = np.random.default_rng(20261118)
    eye5 = np.eye(5, dtype=np.float64)

    for a, b in recording_spans(REC):
        L = b - a
        if L <= 20:
            continue
        Hn = H[a:b].astype(np.float64)
        Hn = Hn / np.maximum(np.linalg.norm(Hn, axis=-1, keepdims=True), 1e-12)
        sim = Hn @ Hn.T
        Yr = Y[a:b]
        Pr = P_2b[a:b]

        fifo_bank: list[int] = []
        rand_bank: list[int] = []
        cls_banks: list[list[int]] = [[] for _ in range(5)]
        extra_bank: list[int] = []

        for t in range(20, L):
            new_s = t - 20
            # FIFO
            fifo_bank.append(new_s)
            if len(fifo_bank) > M:
                fifo_bank.pop(0)
            # Random reservoir
            n_seen = new_s + 1
            if len(rand_bank) < M:
                rand_bank.append(new_s)
            else:
                j = int(rng.integers(0, n_seen))
                if j < M:
                    rand_bank[j] = new_s
            # Class-balanced redundancy eviction
            c_true = int(Yr[new_s])
            cls_banks[c_true].append(new_s)
            if len(cls_banks[c_true]) > per_cls_q:
                evict_most_redundant(cls_banks[c_true], sim)
            if extra_q > 0:
                extra_bank.append(new_s)
                if len(extra_bank) > extra_q:
                    extra_bank.pop(0)
            bal_bank = [idx for cb in cls_banks for idx in cb] + extra_bank

            for key, bank in (("fifo", fifo_bank), ("random", rand_bank), ("balanced", bal_bank)):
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
                p_ret = w @ eye5[Yr[sel_idx]]
                out[key][a + t] = (1.0 - alpha) * Pr[t] + alpha * p_ret

    return out


def evaluate_full_m2_stack(
    H: np.ndarray,
    ZB: np.ndarray,
    Z2B: np.ndarray,
    Y: np.ndarray,
    SUB: np.ndarray,
    REC: np.ndarray,
    Z2A: np.ndarray | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Run the complete locked M2 stack + paired subject-block bootstrap."""
    P_base = softmax_np(ZB)
    P_2b = softmax_np(Z2B)
    Z_clc = causal_logit_center_logits(Z2B, REC, beta=0.20)
    P_clc = softmax_np(Z_clc)

    Z_ufifo = run_online_self_cal_retrieval(H, Z_clc, REC, policy="fifo", M=32, K=16, tau=0.1)
    Z_ubal = run_online_self_cal_retrieval(H, Z_clc, REC, policy="balanced", M=32, K=16, tau=0.1)
    P_ufifo = softmax_np(0.85 * Z_clc + 0.15 * Z_ufifo)
    P_ubal = softmax_np(0.85 * Z_clc + 0.15 * Z_ubal)

    oracle = eval_oracle_policies(H, P_2b, Y, REC, M=32, K=16, tau=0.1, alpha=0.30)

    probs = dict(
        baseline=P_base,
        probe_2b=P_2b,
        clc_b02=P_clc,
        clc02_unsup_fifo32=P_ufifo,
        clc02_unsup_bal32=P_ubal,
        oracle_fifo32=oracle["fifo"],
        oracle_random32=oracle["random"],
        oracle_balanced32=oracle["balanced"],
    )
    if Z2A is not None:
        probs["probe_2a"] = softmax_np(Z2A)

    res = {k: eval_probs(p, Y) for k, p in probs.items()}
    res["boot_2b_vs_base"] = boot_diff(P_base, P_2b, Y, SUB)
    res["boot_clc02_vs_2b"] = boot_diff(P_2b, P_clc, Y, SUB)
    res["boot_clc02_vs_base"] = boot_diff(P_base, P_clc, Y, SUB)
    res["boot_ubal_vs_base"] = boot_diff(P_base, P_ubal, Y, SUB)
    res["boot_ubal_vs_ufifo"] = boot_diff(P_ufifo, P_ubal, Y, SUB)
    res["boot_oracle_bal_vs_fifo"] = boot_diff(oracle["fifo"], oracle["balanced"], Y, SUB)
    if Z2A is not None:
        res["boot_2a_vs_base"] = boot_diff(P_base, probs["probe_2a"], Y, SUB)

    return res, probs
