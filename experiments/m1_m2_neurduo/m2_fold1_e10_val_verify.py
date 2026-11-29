"""Verify fold1 FIFO16 e10 best.pt on fold1 val (11 full nights, 13,265 epochs) + 12-subject cross-fold pooled val (fold0 e08 + fold1 e10, 23 nights, 28,680 epochs). Strict test_calls = 0."""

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

from m2_step1_finalize_probe import (
    CLASSES,
    F0_VAL_CACHE,
    boot_diff,
    causal_logit_center_logits,
    eval_probs,
    evict_most_redundant,
    recording_spans,
    run_context_varlen,
    run_online_self_cal_retrieval,
    softmax_np,
)


BASE = Path("/var/lib/nd055-vss-20261118-r1")
F1_E10_RELEASE = BASE / "release-m1-5-fold1-seed1-fifo16-headlr2e4-e10-r2"
F1_E10_CKPT = BASE / "control-m1-5-fold1-seed1-fifo16-headlr2e4-e10-r2/runs/m1-5-fold1-resume-seed1-fifo16-headlr2e4-e06-e10-r2/fold1/best.pt"
F0_PROBE_JSON = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/whole-night-probe-r1/results.json")
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-fold1-e10-verify-r1")
F1_E10_CACHE = OUT_DIR / "fold1_e10_val_cache.npz"


def eval_oracle_policies(H, P2B, Y, REC, M=32, K=16, tau=0.1, alpha=0.3):
    Hn = H / np.maximum(np.linalg.norm(H, axis=-1, keepdims=True), 1e-12)
    Y_oh = np.eye(5, dtype=np.float64)[Y]
    ent = -(P2B * np.log(np.clip(P2B, 1e-12, 1.0))).sum(axis=-1)
    out = {}
    for pol in ("fifo", "random", "balanced"):
        P_or = P2B.copy()
        rng = np.random.default_rng(20261124)
        per_cls_q = M // 5
        ent_q = M - 5 * per_cls_q
        for a, b in recording_spans(REC):
            L = b - a
            sim = Hn[a:b] @ Hn[a:b].T
            Pr = P2B[a:b]
            Yr = Y_oh[a:b]
            er = ent[a:b]
            bank, cls_banks, ent_bank = [], [[] for _ in range(5)], []
            for t in range(20, L):
                new_s = t - 20
                if pol == "fifo":
                    bank.append(new_s)
                    if len(bank) > M:
                        bank.pop(0)
                elif pol == "random":
                    seen = new_s + 1
                    if len(bank) < M:
                        bank.append(new_s)
                    else:
                        j = int(rng.integers(0, seen))
                        if j < M:
                            bank[j] = new_s
                elif pol == "balanced":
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
                P_or[a + t] = (1.0 - alpha) * Pr[t] + alpha * (w @ Yr[sel_idx])
        out[pol] = P_or
    return out


@torch.no_grad()
def extract_fold1_e10_val():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if F1_E10_CACHE.exists():
        d = np.load(F1_E10_CACHE, allow_pickle=False)
        return {k: d[k] for k in d.files}

    sys.path[:0] = [str(F1_E10_RELEASE), str(F1_E10_RELEASE / "source"),
                    str(F1_E10_RELEASE / "experiments/ND-029"), str(F1_E10_RELEASE / "experiments/ND-039")]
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
        data_root=BASE / "input/ND-028", reference_root=F1_E10_RELEASE / "input/ND-029",
    )
    params = SimpleNamespace(
        channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        model_config=load_model_config(pretrain_config=str(F1_E10_RELEASE / "source/configs/pretrain/small.json")),
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=0.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False,
    )
    model = SeqModel(Model(params), params)
    saved = torch.load(F1_E10_CKPT, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 10 and saved["counts"]["test_calls"] == 0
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
    np.savez_compressed(F1_E10_CACHE, **cache)
    print(f"[fold1 e10 cache] extracted & saved {len(cache['Y'])} epochs in {time.monotonic()-t0:.1f}s -> {F1_E10_CACHE}", flush=True)
    return cache


def main():
    va1 = extract_fold1_e10_val()
    va0 = {k: v for k, v in np.load(F0_VAL_CACHE, allow_pickle=False).items()}

    H0, Z2B0, Y0, SUB0, REC0 = va0["H"].astype(np.float64), va0["Z2B"].astype(np.float64), va0["Y"].astype(np.int64), va0["SUB"], va0["REC"]
    H1, ZB1, Z2B1, Y1, SUB1, REC1 = va1["H"].astype(np.float64), va1["ZB"].astype(np.float64), va1["Z2B"].astype(np.float64), va1["Y"].astype(np.int64), va1["SUB"], va1["REC"]

    P_base1 = softmax_np(ZB1)
    P_2b1 = softmax_np(Z2B1)
    Z_clc1_02 = causal_logit_center_logits(Z2B1, REC1, 0.2)
    Z_clc1_03 = causal_logit_center_logits(Z2B1, REC1, 0.3)
    P_clc1_02 = softmax_np(Z_clc1_02)
    P_clc1_03 = softmax_np(Z_clc1_03)

    zm_f1_raw, _ = run_online_self_cal_retrieval(H1, Z_clc1_02, REC1, "fifo", M=32)
    zm_b1_raw, _ = run_online_self_cal_retrieval(H1, Z_clc1_02, REC1, "balanced", M=32)
    P_ubal1 = softmax_np(0.85 * Z_clc1_02 + 0.15 * zm_b1_raw)
    P_ufifo1 = softmax_np(0.85 * Z_clc1_02 + 0.15 * zm_f1_raw)

    or1 = eval_oracle_policies(H1, P_2b1, Y1, REC1)
    or0 = eval_oracle_policies(H0, softmax_np(Z2B0), Y0, REC0)

    # Fold0 probabilities
    P_2b0 = softmax_np(Z2B0)
    Z_clc0_02 = causal_logit_center_logits(Z2B0, REC0, 0.2)
    Z_clc0_03 = causal_logit_center_logits(Z2B0, REC0, 0.3)
    P_clc0_02 = softmax_np(Z_clc0_02)
    P_clc0_03 = softmax_np(Z_clc0_03)
    zm_f0_raw, _ = run_online_self_cal_retrieval(H0, Z_clc0_02, REC0, "fifo", M=32)
    zm_b0_raw, _ = run_online_self_cal_retrieval(H0, Z_clc0_02, REC0, "balanced", M=32)
    P_ubal0 = softmax_np(0.85 * Z_clc0_02 + 0.15 * zm_b0_raw)
    P_ufifo0 = softmax_np(0.85 * Z_clc0_02 + 0.15 * zm_f0_raw)

    # 12-Subject Pooled
    Y12 = np.concatenate([Y0, Y1])
    SUB12 = np.concatenate([SUB0, SUB1])
    P_2b12 = np.concatenate([P_2b0, P_2b1])
    P_clc12_02 = np.concatenate([P_clc0_02, P_clc1_02])
    P_clc12_03 = np.concatenate([P_clc0_03, P_clc1_03])
    P_ubal12 = np.concatenate([P_ubal0, P_ubal1])
    P_ufifo12 = np.concatenate([P_ufifo0, P_ufifo1])
    P_or_fifo12 = np.concatenate([or0["fifo"], or1["fifo"]])
    P_or_rand12 = np.concatenate([or0["random"], or1["random"]])
    P_or_bal12 = np.concatenate([or0["balanced"], or1["balanced"]])

    res = dict(
        fold1_e10=dict(
            baseline=eval_probs(P_base1, Y1),
            probe_2b=eval_probs(P_2b1, Y1),
            clc_b02=eval_probs(P_clc1_02, Y1),
            clc_b03=eval_probs(P_clc1_03, Y1),
            clc02_unsup_fifo32=eval_probs(P_ufifo1, Y1),
            clc02_unsup_bal32=eval_probs(P_ubal1, Y1),
            oracle_fifo32=eval_probs(or1["fifo"], Y1),
            oracle_random32=eval_probs(or1["random"], Y1),
            oracle_balanced32=eval_probs(or1["balanced"], Y1),
            boot_2b_vs_base=boot_diff(P_base1, P_2b1, Y1, SUB1),
            boot_clc02_vs_2b=boot_diff(P_2b1, P_clc1_02, Y1, SUB1),
            boot_clc02_vs_base=boot_diff(P_base1, P_clc1_02, Y1, SUB1),
            boot_oracle_bal_vs_fifo=boot_diff(or1["fifo"], or1["balanced"], Y1, SUB1),
        ),
        cross_fold_12sub_e08_e10=dict(
            n_epochs=int(len(Y12)),
            probe_2b=eval_probs(P_2b12, Y12),
            clc_b02=eval_probs(P_clc12_02, Y12),
            clc_b03=eval_probs(P_clc12_03, Y12),
            clc02_unsup_fifo32=eval_probs(P_ufifo12, Y12),
            clc02_unsup_bal32=eval_probs(P_ubal12, Y12),
            oracle_fifo32=eval_probs(P_or_fifo12, Y12),
            oracle_random32=eval_probs(P_or_rand12, Y12),
            oracle_balanced32=eval_probs(P_or_bal12, Y12),
            boot_clc02_vs_2b=boot_diff(P_2b12, P_clc12_02, Y12, SUB12),
            boot_clc03_vs_2b=boot_diff(P_2b12, P_clc12_03, Y12, SUB12),
            boot_unsup_bal_vs_fifo=boot_diff(P_ufifo12, P_ubal12, Y12, SUB12),
            boot_oracle_bal_vs_fifo=boot_diff(P_or_fifo12, P_or_bal12, Y12, SUB12),
        ),
    )

    print("\n=== FOLD1 E10 BEST.PT (11 UNSEEN FULL-NIGHT RECORDINGS, 6 SUBJECTS, 13,265 EPOCHS) ===")
    for tag, m in [
        ("Baseline (indep 10m)", res["fold1_e10"]["baseline"]),
        ("Probe 2B (causal L=20)", res["fold1_e10"]["probe_2b"]),
        ("2B + CLC (b=0.2) [LOCKED]", res["fold1_e10"]["clc_b02"]),
        ("2B + CLC (b=0.3)", res["fold1_e10"]["clc_b03"]),
        ("CLC(0.2) + Unsup FIFO-32", res["fold1_e10"]["clc02_unsup_fifo32"]),
        ("CLC(0.2) + Unsup Balanced-32", res["fold1_e10"]["clc02_unsup_bal32"]),
        ("Oracle FIFO-32 (a=0.3)", res["fold1_e10"]["oracle_fifo32"]),
        ("Oracle Random-32 (a=0.3)", res["fold1_e10"]["oracle_random32"]),
        ("Oracle Balanced-32 (a=0.3)", res["fold1_e10"]["oracle_balanced32"]),
    ]:
        pc = m["per_class"]
        print(f"  {tag:30s} | MF1={m['macro_f1']*100:6.3f}% | k={m['kappa']:.4f} | CE={m['ce']:.4f} | N1={pc['N1']*100:5.2f}% | N3={pc['N3']*100:5.2f}% | REM={pc['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}")
    for k in ("boot_2b_vs_base", "boot_clc02_vs_2b", "boot_clc02_vs_base", "boot_oracle_bal_vs_fifo"):
        b = res["fold1_e10"][k]
        print(f"  {k:28s}: wins={b['wins']} | dMF1 CI=[{b['dmf1_ci'][0]:+.3f}, {b['dmf1_ci'][1]:+.3f}]pp (P>0: {b['dmf1_p_pos']*100:.1f}%)")

    print("\n=== UPDATED 12-SUBJECT CROSS-FOLD POOLED VAL (fold0 e08 + fold1 e10, 23 NIGHTS, 28,680 EPOCHS) ===")
    for tag, m in [
        ("Probe 2B (causal L=20)", res["cross_fold_12sub_e08_e10"]["probe_2b"]),
        ("2B + CLC (b=0.2) [LOCKED]", res["cross_fold_12sub_e08_e10"]["clc_b02"]),
        ("2B + CLC (b=0.3)", res["cross_fold_12sub_e08_e10"]["clc_b03"]),
        ("CLC(0.2) + Unsup FIFO-32", res["cross_fold_12sub_e08_e10"]["clc02_unsup_fifo32"]),
        ("CLC(0.2) + Unsup Balanced-32", res["cross_fold_12sub_e08_e10"]["clc02_unsup_bal32"]),
        ("Oracle FIFO-32 (a=0.3)", res["cross_fold_12sub_e08_e10"]["oracle_fifo32"]),
        ("Oracle Random-32 (a=0.3)", res["cross_fold_12sub_e08_e10"]["oracle_random32"]),
        ("Oracle Balanced-32 (a=0.3)", res["cross_fold_12sub_e08_e10"]["oracle_balanced32"]),
    ]:
        pc = m["per_class"]
        print(f"  {tag:30s} | MF1={m['macro_f1']*100:6.3f}% | k={m['kappa']:.4f} | CE={m['ce']:.4f} | N1={pc['N1']*100:5.2f}% | N3={pc['N3']*100:5.2f}% | REM={pc['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}")
    for k in ("boot_clc02_vs_2b", "boot_clc03_vs_2b", "boot_unsup_bal_vs_fifo", "boot_oracle_bal_vs_fifo"):
        b = res["cross_fold_12sub_e08_e10"][k]
        print(f"  12-Sub {k:23s}: wins={b['wins']} | dMF1 CI=[{b['dmf1_ci'][0]:+.3f}, {b['dmf1_ci'][1]:+.3f}]pp (P>0: {b['dmf1_p_pos']*100:.1f}%)")

    (OUT_DIR / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
