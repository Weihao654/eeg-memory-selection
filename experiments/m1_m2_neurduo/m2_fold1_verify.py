"""Cross-fold verification of zero-training Probe 2B + Track 1B causal logit centering + Gate 1 on fold1 (11 full nights) + 12-subject pooled bootstrap."""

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
F1_RELEASE = BASE / "release-m1-5-fold1-seed1-fifo16-headlr2e4-e05-r1"
F1_CKPT = BASE / "control-m1-5-fold1-seed1-fifo16-headlr2e4-e05-r1/runs/m1-5-fold1-fresh-seed1-fifo16-headlr2e4-e05-r1/fold1/best.pt"
F0_VAL_CACHE = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track1-r1/fold0_val_cache.npz")
F0_BASE_NPZ = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/whole-night-probe-r1/results.json")
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-fold1-verify-r1")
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
            spans.append((start, i)); start = i
    spans.append((start, len(REC)))
    return spans


def apply_causal_logit_center(Z2B: np.ndarray, REC: np.ndarray, beta: float) -> np.ndarray:
    Z_cal = Z2B.astype(np.float64).copy()
    for a, b in recording_spans(REC):
        counts = np.arange(1, b - a + 1)[:, None]
        rm = np.cumsum(Z_cal[a:b], axis=0) / counts
        Z_cal[a + 20:b] = Z_cal[a + 20:b] - beta * (rm[20:] - rm[20:].mean(axis=1, keepdims=True))
    return softmax_np(Z_cal)


@torch.no_grad()
def run_context_varlen(ctx, h_seq):
    x = h_seq
    for layer, ln in zip(ctx.layers, ctx.lns):
        x = x + ctx.drop(layer(ln(x)))
    return ctx.out(ctx.norm(x))


def evict_most_redundant(bank_idx, sim_matrix):
    idx = np.array(bank_idx, dtype=np.int64)
    sub_sim = sim_matrix[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub_sim, -2.0)
    bank_idx.pop(int(np.argmax(sub_sim.max(axis=1))))


def eval_oracle_policies(H, P2B, Y, REC):
    Hn = H.astype(np.float64)
    Hn = Hn / np.maximum(np.linalg.norm(Hn, axis=-1, keepdims=True), 1e-12)
    Y_oh = np.eye(5, dtype=np.float64)[Y]
    ent = -(P2B * np.log(np.clip(P2B, 1e-12, 1.0))).sum(axis=-1)
    spans = recording_spans(REC)
    out = {}
    for pol in ("fifo", "random", "balanced"):
        P_or = P2B.copy()
        rng = np.random.default_rng(20261124)
        for a, b in spans:
            Hr, Pr, Yr, er = Hn[a:b], P2B[a:b], Y_oh[a:b], ent[a:b]
            L = b - a
            sim = Hr @ Hr.T
            bank, cls_banks, ent_bank = [], [[] for _ in range(5)], []
            for t in range(L):
                if t < 20:
                    continue
                new_s = t - 20
                if pol == "fifo":
                    bank.append(new_s)
                    if len(bank) > 32:
                        bank.pop(0)
                elif pol == "random":
                    if len(bank) < 32:
                        bank.append(new_s)
                    else:
                        j = int(rng.integers(0, new_s + 1))
                        if j < 32:
                            bank[j] = new_s
                elif pol == "balanced":
                    c = int(Pr[new_s].argmax())
                    cls_banks[c].append(new_s)
                    if len(cls_banks[c]) > 6:
                        evict_most_redundant(cls_banks[c], sim)
                    ent_bank.append(new_s)
                    if len(ent_bank) > 2:
                        ent_bank.pop(int(np.argmin([er[idx] for idx in ent_bank])))
                    bank = [idx for cb in cls_banks for idx in cb] + ent_bank
                b_arr = np.array(bank, dtype=np.int64)
                s_vec = sim[t, b_arr]
                k_eff = min(16, len(b_arr))
                top = np.argpartition(-s_vec, k_eff - 1)[:k_eff] if k_eff < len(b_arr) else np.arange(len(b_arr))
                w = softmax_np(s_vec[top] / 0.1)
                P_or[a + t] = w @ Yr[b_arr[top]]
        out[pol] = 0.7 * P2B + 0.3 * P_or
    return out


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
    val_ids = sorted(loader.allowed)
    assert len(val_ids) == 670

    params = SimpleNamespace(
        channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        model_config=load_model_config(pretrain_config=str(F1_RELEASE / "source/configs/pretrain/small.json")),
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=0.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False,
    )
    assert params.model_config.memory_bank_size == 16
    model = SeqModel(Model(params), params)
    saved = torch.load(F1_CKPT, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 4 and saved["counts"]["test_calls"] == 0
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()

    t0 = time.monotonic()
    records = defaultdict(list)
    for wid in val_ids:
        batch = loader.batch([wid])
        x = torch.as_tensor(batch["X"], device=device)
        mask = torch.as_tensor(batch["mask"], device=device)
        m_np = batch["mask"][0]
        y = batch["y"][0]
        sources = batch["sources"][0]
        h_win = model.encode(x)
        l_win = model.context(h_win, mask)
        h_cpu = h_win[0].detach().cpu().numpy().astype(np.float32)
        l_cpu = l_win[0].detach().cpu().numpy().astype(np.float64)
        for pos in range(20):
            if m_np[pos]:
                src = sources[pos]
                records[src["recording"]].append((int(src["orig_epoch_idx"]), h_cpu[pos], l_cpu[pos], int(y[pos]), src["subject"]))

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
        Z2B = np.zeros((len(rows), 5), dtype=np.float64)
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

    H1 = np.concatenate(H_list)
    ZB1 = np.concatenate(ZB_list)
    Z2B1 = np.concatenate(Z2B_list)
    Y1 = np.concatenate(Y_list)
    SUB1 = np.concatenate(SUB_list)
    REC1 = np.concatenate(REC_list)
    assert len(Y1) == 13265
    print(f"[fold1] extracted 670 val windows (11 recordings, 13265 epochs) in {time.monotonic()-t0:.1f}s", flush=True)

    P_base1 = softmax_np(ZB1)
    P_2b1 = softmax_np(Z2B1)
    P_clc1 = {b: apply_causal_logit_center(Z2B1, REC1, b) for b in (0.1, 0.2, 0.3)}
    or1 = eval_oracle_policies(H1, P_2b1, Y1, REC1)

    res = dict(
        fold1=dict(
            baseline=eval_probs(P_base1, Y1),
            probe_2b=eval_probs(P_2b1, Y1),
            probe_2b_vs_base=boot_diff(P_base1, P_2b1, Y1, SUB1),
            clc_b01=eval_probs(P_clc1[0.1], Y1),
            clc_b02=eval_probs(P_clc1[0.2], Y1),
            clc_b03=eval_probs(P_clc1[0.3], Y1),
            clc_b02_vs_2b=boot_diff(P_2b1, P_clc1[0.2], Y1, SUB1),
            clc_b03_vs_2b=boot_diff(P_2b1, P_clc1[0.3], Y1, SUB1),
            clc_b03_vs_base=boot_diff(P_base1, P_clc1[0.3], Y1, SUB1),
            oracle_fifo32=eval_probs(or1["fifo"], Y1),
            oracle_random32=eval_probs(or1["random"], Y1),
            oracle_balanced32=eval_probs(or1["balanced"], Y1),
            oracle_balanced_vs_fifo=boot_diff(or1["fifo"], or1["balanced"], Y1, SUB1),
        )
    )

    print("\n=== FOLD1 (11 UNSEEN FULL-NIGHT RECORDINGS, 6 SUBJECTS, 13,265 EPOCHS) ===")
    for tag, m in [
        ("Baseline (indep 10m)", res["fold1"]["baseline"]),
        ("Probe 2B (causal L=20)", res["fold1"]["probe_2b"]),
        ("2B + Causal Center b=0.1", res["fold1"]["clc_b01"]),
        ("2B + Causal Center b=0.2", res["fold1"]["clc_b02"]),
        ("2B + Causal Center b=0.3", res["fold1"]["clc_b03"]),
        ("Oracle FIFO-32 (a=0.3)", res["fold1"]["oracle_fifo32"]),
        ("Oracle Random-32 (a=0.3)", res["fold1"]["oracle_random32"]),
        ("Oracle Balanced-32 (a=0.3)", res["fold1"]["oracle_balanced32"]),
    ]:
        pc = m["per_class"]
        print(f"  {tag:27s} | MF1={m['macro_f1']*100:6.3f}% | k={m['kappa']:.4f} | CE={m['ce']:.4f} | N1={pc['N1']*100:5.2f}% | N3={pc['N3']*100:5.2f}% | REM={pc['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}")

    for k in ("probe_2b_vs_base", "clc_b02_vs_2b", "clc_b03_vs_2b", "clc_b03_vs_base", "oracle_balanced_vs_fifo"):
        b = res["fold1"][k]
        print(f"  Boot {k:24s}: wins={b['wins']} | dMF1 CI=[{b['dmf1_ci'][0]:+.3f}, {b['dmf1_ci'][1]:+.3f}]pp (P>0: {b['dmf1_p_pos']*100:.1f}%)")

    # 12-Subject Cross-Fold Pooled (fold0 + fold1 = 23 full nights, 28,680 valid epochs)
    f0 = np.load(F0_VAL_CACHE, allow_pickle=False)
    Z2B0, Y0, SUB0, REC0 = f0["Z2B"].astype(np.float64), f0["Y"].astype(np.int64), f0["SUB"], f0["REC"]
    P_2b0 = softmax_np(Z2B0)
    P_clc0_02 = apply_causal_logit_center(Z2B0, REC0, 0.2)
    P_clc0_03 = apply_causal_logit_center(Z2B0, REC0, 0.3)

    Y12 = np.concatenate([Y0, Y1])
    SUB12 = np.concatenate([SUB0, SUB1])
    P2B12 = np.concatenate([P_2b0, P_2b1])
    PCLC12_02 = np.concatenate([P_clc0_02, P_clc1[0.2]])
    PCLC12_03 = np.concatenate([P_clc0_03, P_clc1[0.3]])

    res["cross_fold_12_subjects"] = dict(
        n_epochs=int(len(Y12)),
        probe_2b=eval_probs(P2B12, Y12),
        clc_b02=eval_probs(PCLC12_02, Y12),
        clc_b03=eval_probs(PCLC12_03, Y12),
        clc_b02_vs_2b=boot_diff(P2B12, PCLC12_02, Y12, SUB12),
        clc_b03_vs_2b=boot_diff(P2B12, PCLC12_03, Y12, SUB12),
    )
    print("\n=== CROSS-FOLD POOLED 12 UNSEEN SUBJECTS (23 FULL NIGHTS, 28,680 EPOCHS) ===")
    for tag, m in [("Probe 2B (L=20 causal)", res["cross_fold_12_subjects"]["probe_2b"]),
                   ("2B + Causal Center b=0.2", res["cross_fold_12_subjects"]["clc_b02"]),
                   ("2B + Causal Center b=0.3", res["cross_fold_12_subjects"]["clc_b03"])]:
        pc = m["per_class"]
        print(f"  {tag:27s} | MF1={m['macro_f1']*100:6.3f}% | k={m['kappa']:.4f} | N1={pc['N1']*100:5.2f}% | N3={pc['N3']*100:5.2f}% | REM={pc['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}")
    for k in ("clc_b02_vs_2b", "clc_b03_vs_2b"):
        b = res["cross_fold_12_subjects"][k]
        print(f"  12-Sub Boot {k:16s}: wins={b['wins']} | dMF1 CI=[{b['dmf1_ci'][0]:+.3f}, {b['dmf1_ci'][1]:+.3f}]pp (P>0: {b['dmf1_p_pos']*100:.1f}%)")

    (OUT_DIR / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
