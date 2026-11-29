"""0-training-cost whole-night cross-window upper-bound probe (Probes 2A / 2B / 2C) on frozen fold0 e08 checkpoints."""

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
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/whole-night-probe-r1")
CLASSES = ("W", "N1", "N2", "N3", "REM")

TARGETS = {
    "fold0_fifo16_e08": dict(
        release=BASE / "release-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4",
        ckpt=BASE / "control-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4/runs/m1-5-fold0-resume-seed1-fifo16-headlr2e4-e17-e20-r4/fold0/best.pt",
        expected_epoch=8,
        memory_bank_size=16,
    ),
    "fold0_fifo8_e08": dict(
        release=BASE / "release-m1-1-fold0-seed1-fifo8-headlr2e4-e20-r2",
        ckpt=BASE / "control-m1-1-fold0-seed1-fifo8-headlr2e4-e20-r2/runs/m1-1-fold0-resume-seed1-fifo8-headlr2e4-e06-e20-r2/fold0/best.pt",
        expected_epoch=8,
        memory_bank_size=8,
    ),
}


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


def subject_bootstrap_diff(probs_a, probs_b, y, subs, seed=20261118):
    uniq = sorted(set(subs))
    sub_idx = {s: np.flatnonzero(subs == s) for s in uniq}
    rng = np.random.default_rng(seed)
    dm, dk, dap = [], [], []
    wins_m = sum(
        int(eval_probs(probs_b[sub_idx[s]], y[sub_idx[s]])["macro_f1"]
            > eval_probs(probs_a[sub_idx[s]], y[sub_idx[s]])["macro_f1"])
        for s in uniq
    )
    for _ in range(2000):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([sub_idx[uniq[i]] for i in draw])
        ea = eval_probs(probs_a[idx], y[idx])
        eb = eval_probs(probs_b[idx], y[idx])
        dm.append((eb["macro_f1"] - ea["macro_f1"]) * 100.0)
        dk.append(eb["kappa"] - ea["kappa"])
        dap.append(eb["n1_ap"] - ea["n1_ap"])
    return dict(
        wins_mf1=f"{wins_m}/{len(uniq)}",
        dmf1_ci95=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
        dmf1_p_pos=float(np.mean(np.array(dm) > 0)),
        dk_ci95=[float(np.percentile(dk, 2.5)), float(np.percentile(dk, 97.5))],
        dap_ci95=[float(np.percentile(dap, 2.5)), float(np.percentile(dap, 97.5))],
    )


@torch.no_grad()
def run_context_head_varlen(context_head, h_seq: torch.Tensor) -> torch.Tensor:
    """Run frozen causal StreamContextHead on arbitrary length [B, L, D] in eval mode."""
    x = h_seq
    for layer, ln in zip(context_head.layers, context_head.lns):
        x = x + context_head.drop(layer(ln(x)))
    return context_head.out(context_head.norm(x))


@torch.no_grad()
def run_probe_for_target(name: str, spec: dict, device: torch.device) -> dict:
    release = spec["release"]
    sys.path[:0] = [str(release), str(release / "source"), str(release / "experiments/ND-029"),
                    str(release / "experiments/ND-039")]
    from eeg_fm.finetune.net_eegfm import Model, load_model_config
    from eeg_fm.finetune.net_seq import SeqModel
    from loader import NativeWindowLoader

    loader = NativeWindowLoader(
        window_policy="recording-bridge", fold=0, split="val",
        data_root=BASE / "input/ND-028",
        reference_root=release / "input/ND-029",
    )
    val_ids = sorted(loader.allowed)
    assert len(val_ids) == 778, f"Expected 778 fold0 val windows, got {len(val_ids)}"

    params = SimpleNamespace(
        channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        model_config=load_model_config(pretrain_config=str(release / "source/configs/pretrain/small.json")),
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=0.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False,
    )
    assert params.model_config.memory_bank_size == spec["memory_bank_size"]
    model = SeqModel(Model(params), params)
    saved = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
    assert saved["epoch"] == spec["expected_epoch"] and saved["counts"]["test_calls"] == 0
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()

    # Extract frozen STHead.readout [256] and baseline independent-window logits [5] for all 778 val windows
    t0 = time.monotonic()
    records = defaultdict(list)  # rec_id -> list of (orig_epoch_idx, h_vec, base_logits, y, subject, win_pos)
    for wid in val_ids:
        batch = loader.batch([wid])
        x = torch.as_tensor(batch["X"], device=device)
        mask = torch.as_tensor(batch["mask"], device=device)
        y = batch["y"][0]
        m_np = batch["mask"][0]
        sources = batch["sources"][0]

        # Exact SeqModel forward decomposition
        h_win = model.encode(x)  # [1, 20, 256]
        logits_win = model.context(h_win, mask)  # [1, 20, 5]

        h_cpu = h_win[0].detach().cpu().numpy().astype(np.float32)
        l_cpu = logits_win[0].detach().cpu().numpy().astype(np.float64)
        for pos in range(20):
            if not m_np[pos]:
                continue
            src = sources[pos]
            records[src["recording"]].append((
                int(src["orig_epoch_idx"]),
                h_cpu[pos],
                l_cpu[pos],
                int(y[pos]),
                src["subject"],
                pos,
            ))

    extract_sec = time.monotonic() - t0
    print(f"[{name}] extracted 778 val windows ({len(records)} recordings) in {extract_sec:.1f}s", flush=True)

    # Sort each recording chronologically and verify uniqueness
    all_y, all_sub, all_pos, all_base_logits = [], [], [], []
    all_2a_logits, all_2b_logits = [], []
    all_h_norm = []
    rec_slices = []

    offset = 0
    for rec_id in sorted(records):
        rows = sorted(records[rec_id], key=lambda r: r[0])
        orig_idxs = [r[0] for r in rows]
        assert len(set(orig_idxs)) == len(orig_idxs), f"Duplicate epoch in {rec_id}"
        H = np.stack([r[1] for r in rows], axis=0)  # [L_rec, 256]
        L_base = np.stack([r[2] for r in rows], axis=0)  # [L_rec, 5]
        Y = np.array([r[3] for r in rows], dtype=np.int64)
        SUB = np.array([r[4] for r in rows])
        POS = np.array([r[5] for r in rows], dtype=np.int64)

        # Split into contiguous segments (reset ONLY at genuine recording gaps)
        breaks = [0]
        for i in range(1, len(orig_idxs)):
            if orig_idxs[i] != orig_idxs[i - 1] + 1:
                breaks.append(i)
        breaks.append(len(orig_idxs))

        L_2a = np.zeros_like(L_base)
        L_2b = np.zeros_like(L_base)

        for s, e in zip(breaks[:-1], breaks[1:]):
            seg_h = torch.from_numpy(H[s:e]).to(device)  # [L_seg, 256]
            # Probe 2A: continuous whole-segment causal Mamba pass (no 10-min reset)
            out_2a = run_context_head_varlen(model.context, seg_h.unsqueeze(0))[0]
            L_2a[s:e] = out_2a.cpu().numpy().astype(np.float64)

            # Probe 2B: strictly causal sliding window L<=20 (stride 1, zero cold-start for t>=19, zero L>20 drift)
            L_seg = e - s
            # First 19 positions: prefixes of length 1..19
            for t in range(min(19, L_seg)):
                L_2b[s + t] = L_2a[s + t]  # identical to prefix [0..t] since Mamba is strictly causal!
            if L_seg > 19:
                # Build all length-20 windows [t-19..t] for t in 19..L_seg-1
                win_indices = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
                seg_np = H[s:e]
                bs = 256
                for b0 in range(0, len(win_indices), bs):
                    batch_h = torch.from_numpy(seg_np[win_indices[b0:b0 + bs]]).to(device)
                    out_w = model.context(batch_h)  # [B, 20, 5]
                    L_2b[s + 19 + b0:s + 19 + b0 + len(batch_h)] = out_w[:, -1, :].cpu().numpy().astype(np.float64)

        all_y.append(Y)
        all_sub.append(SUB)
        all_pos.append(POS)
        all_base_logits.append(L_base)
        all_2a_logits.append(L_2a)
        all_2b_logits.append(L_2b)
        Hn = H.astype(np.float64)
        Hn = Hn / np.maximum(np.linalg.norm(Hn, axis=-1, keepdims=True), 1e-12)
        all_h_norm.append(Hn)
        rec_slices.append((rec_id, offset, offset + len(Y)))
        offset += len(Y)

    Y_all = np.concatenate(all_y)
    SUB_all = np.concatenate(all_sub)
    POS_all = np.concatenate(all_pos)
    LB_all = np.concatenate(all_base_logits)
    L2A_all = np.concatenate(all_2a_logits)
    L2B_all = np.concatenate(all_2b_logits)
    HN_all = np.concatenate(all_h_norm)
    assert len(Y_all) == 15415

    P_base = softmax_np(LB_all)
    P_2a = softmax_np(L2A_all)
    P_2b = softmax_np(L2B_all)

    # Probe 2C: Long-range (>10 min, t - s >= 20) external memory in frozen STHead.readout space on top of P_2b
    # Compute cosine similarity within each recording strictly for past epochs s <= t - 20
    K = 16
    TAU = 0.1
    P_unsup_mem = np.zeros_like(P_2b)
    P_oracle_mem = np.zeros_like(P_2b)
    has_long_past = np.zeros(len(Y_all), dtype=bool)
    Y_onehot = np.eye(5, dtype=np.float64)[Y_all]

    for rec_id, a, b in rec_slices:
        H_r = HN_all[a:b]  # [L, 256]
        P_r = P_2b[a:b]    # [L, 5]
        Y_r = Y_onehot[a:b]
        L_r = b - a
        sim = H_r @ H_r.T  # [L, L]
        for t in range(L_r):
            if t < 20:
                P_unsup_mem[a + t] = P_r[t]
                P_oracle_mem[a + t] = P_r[t]
                continue
            has_long_past[a + t] = True
            s_vec = sim[t, :t - 19]  # strictly s <= t - 20 (>10 min earlier!)
            k_eff = min(K, len(s_vec))
            top_idx = np.argpartition(-s_vec, k_eff - 1)[:k_eff]
            w = softmax_np(s_vec[top_idx] / TAU)  # [k_eff]
            # Confidence-weighted unsupervised past memory
            conf = P_r[top_idx].max(axis=-1)
            w_u = w * conf
            w_u = w_u / max(w_u.sum(), 1e-12)
            P_unsup_mem[a + t] = w_u @ P_r[top_idx]
            # Oracle-labeled past memory (theoretical ceiling of same-subject past retrieval)
            P_oracle_mem[a + t] = w @ Y_r[top_idx]

    # Collect results
    res = dict(
        extract_seconds=extract_sec,
        n_valid=int(len(Y_all)),
        n_recordings=len(rec_slices),
        baseline=eval_probs(P_base, Y_all),
        probe_2a_whole_night_mamba=eval_probs(P_2a, Y_all),
        probe_2a_vs_base=subject_bootstrap_diff(P_base, P_2a, Y_all, SUB_all),
        probe_2b_causal_sliding20=eval_probs(P_2b, Y_all),
        probe_2b_vs_base=subject_bootstrap_diff(P_base, P_2b, Y_all, SUB_all),
        probe_2b_coldstart_pos0_2=dict(
            base=eval_probs(P_base[POS_all <= 2], Y_all[POS_all <= 2]),
            probe_2a=eval_probs(P_2a[POS_all <= 2], Y_all[POS_all <= 2]),
            probe_2b=eval_probs(P_2b[POS_all <= 2], Y_all[POS_all <= 2]),
        ),
        probe_2c_unsup_blend={},
        probe_2c_oracle_blend={},
    )
    for alpha in (0.1, 0.2, 0.3, 0.5):
        pu = (1.0 - alpha) * P_2b + alpha * P_unsup_mem
        po = (1.0 - alpha) * P_2b + alpha * P_oracle_mem
        res["probe_2c_unsup_blend"][f"a{alpha:.1f}"] = eval_probs(pu, Y_all)
        res["probe_2c_oracle_blend"][f"a{alpha:.1f}"] = eval_probs(po, Y_all)
    res["probe_2c_unsup_a0.2_vs_2b"] = subject_bootstrap_diff(P_2b, 0.8 * P_2b + 0.2 * P_unsup_mem, Y_all, SUB_all)
    res["probe_2c_oracle_a0.3_vs_2b"] = subject_bootstrap_diff(P_2b, 0.7 * P_2b + 0.3 * P_oracle_mem, Y_all, SUB_all)
    res["probe_2c_oracle_only_longpast"] = eval_probs(P_oracle_mem[has_long_past], Y_all[has_long_past])
    res["probe_2c_2b_only_longpast"] = eval_probs(P_2b[has_long_past], Y_all[has_long_past])

    # Print crisp summary
    print(f"\n================ {name} ================")
    for tag, m in [
        ("Baseline (indep 10m)", res["baseline"]),
        ("Probe 2A (whole-night Mamba)", res["probe_2a_whole_night_mamba"]),
        ("Probe 2B (causal slide L=20)", res["probe_2b_causal_sliding20"]),
        ("Probe 2C Unsup Mem (a=0.2) ", res["probe_2c_unsup_blend"]["a0.2"]),
        ("Probe 2C Oracle Mem (a=0.3)", res["probe_2c_oracle_blend"]["a0.3"]),
        ("Probe 2C Oracle Mem (a=0.5)", res["probe_2c_oracle_blend"]["a0.5"]),
    ]:
        pc = m["per_class"]
        print(
            f"  {tag:28s} | MF1={m['macro_f1']*100:6.3f}% | k={m['kappa']:.4f} | CE={m['ce']:.4f} | "
            f"N1={pc['N1']*100:5.2f}% | N3={pc['N3']*100:5.2f}% | REM={pc['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}"
        )
    print(f"  2A vs Base bootstrap: wins={res['probe_2a_vs_base']['wins_mf1']}, dMF1 CI={res['probe_2a_vs_base']['dmf1_ci95']}, P>0={res['probe_2a_vs_base']['dmf1_p_pos']*100:.1f}%")
    print(f"  2B vs Base bootstrap: wins={res['probe_2b_vs_base']['wins_mf1']}, dMF1 CI={res['probe_2b_vs_base']['dmf1_ci95']}, P>0={res['probe_2b_vs_base']['dmf1_p_pos']*100:.1f}%")
    print(f"  2C Unsup(0.2) vs 2B : wins={res['probe_2c_unsup_a0.2_vs_2b']['wins_mf1']}, dMF1 CI={res['probe_2c_unsup_a0.2_vs_2b']['dmf1_ci95']}, P>0={res['probe_2c_unsup_a0.2_vs_2b']['dmf1_p_pos']*100:.1f}%")
    print(f"  2C Oracle(0.3) vs 2B: wins={res['probe_2c_oracle_a0.3_vs_2b']['wins_mf1']}, dMF1 CI={res['probe_2c_oracle_a0.3_vs_2b']['dmf1_ci95']}, P>0={res['probe_2c_oracle_a0.3_vs_2b']['dmf1_p_pos']*100:.1f}%")
    cs = res["probe_2b_coldstart_pos0_2"]
    print(f"  pos 0..2 cold-start recovery: Base={cs['base']['macro_f1']*100:.2f}% -> 2A={cs['probe_2a']['macro_f1']*100:.2f}% -> 2B={cs['probe_2b']['macro_f1']*100:.2f}% (REM: {cs['base']['per_class']['REM']*100:.2f}% -> {cs['probe_2a']['per_class']['REM']*100:.2f}% -> {cs['probe_2b']['per_class']['REM']*100:.2f}%)")
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    results = {}
    for name, spec in TARGETS.items():
        results[name] = run_probe_for_target(name, spec, device)

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
