"""0-Training Paper Supplementary Analysis (strictly 0 test calls, 0 parameter updates):
1. Real-Time Bedside Deployment Benchmark (GPU/CPU latency p50/p95/p99, throughput, VRAM, state memory bytes).
2. Validation-Only Hyperparameter Robustness Plateau (12 converged val subjects: fold0 e08 + fold1 e10, 28,680 epochs):
   - CLC beta sweep: {0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50}
   - Unsup Balanced-M vs FIFO-M capacity sweep: M in {8, 16, 32, 64} at alpha=0.15
   - Unsup Balanced-32 vs FIFO-32 alpha sweep: alpha in {0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30}
   - Oracle Gate 1 capacity curve: M in {8, 16, 32, 64} (FIFO vs Random vs Balanced)
3. Mechanistic Error-Flow & Night-Trajectory Breakdown (12 converged val subjects, 23 nights, 28,680 epochs):
   - Exact 5x5 confusion matrices & critical transition error shifts (N1<->W, N1<->N2, N1<->REM, N2<->N3)
   - Window-position cold-start cliff breakdown (pos 0..2 vs 3..9 vs 10..19)
   - Full-night quartile trajectory breakdown (Q1..Q4 of recording progress)
4. High-DPI publication figures (if matplotlib is available).
"""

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

from m2_fold1_e10_val_verify import eval_oracle_policies
from m2_step1_finalize_probe import (
    CLASSES,
    F0_VAL_CACHE,
    boot_diff,
    causal_logit_center_logits,
    eval_probs,
    evict_most_redundant,
    recording_spans,
    run_online_self_cal_retrieval,
    softmax_np,
)


BASE = Path("/var/lib/nd055-vss-20261118-r1")
F0_RELEASE = BASE / "release-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4"
F0_CKPT = BASE / "control-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4/runs/m1-5-fold0-resume-seed1-fifo16-headlr2e4-e17-e20-r4/fold0/best.pt"
F1_RELEASE = BASE / "release-m1-5-fold1-seed1-fifo16-headlr2e4-e10-r2"
F1_E10_CACHE = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-fold1-e10-verify-r1/fold1_e10_val_cache.npz")
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/paper-supp-analysis-r1")


@torch.no_grad()
def recover_fold0_base_and_pos(va0: dict, device: torch.device):
    """Fast (<2s) recovery of exact Baseline logits ZB0 and within-window positions POS0 using cached H0 + frozen model.context."""
    for p in (str(F0_RELEASE / "experiments/ND-039"), str(F0_RELEASE / "experiments/ND-029"), str(F0_RELEASE / "source"), str(F0_RELEASE)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from eeg_fm.finetune.net_eegfm import Model, load_model_config
    from eeg_fm.finetune.net_seq import SeqModel
    from loader import NativeWindowLoader

    loader = NativeWindowLoader(
        window_policy="recording-bridge", fold=0, split="val",
        data_root=BASE / "input/ND-028", reference_root=F0_RELEASE / "input/ND-029",
    )
    params = SimpleNamespace(
        channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        model_config=load_model_config(pretrain_config=str(F0_RELEASE / "source/configs/pretrain/small.json")),
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=0.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False,
    )
    model = SeqModel(Model(params), params)
    saved = torch.load(F0_CKPT, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 8 and saved["counts"]["test_calls"] == 0
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()

    # Index cached H0 by (recording, orig_epoch_idx)
    key_to_row = {(str(va0["REC"][i]), int(va0["ORIG_IDX"][i])): i for i in range(len(va0["Y"]))}
    H0 = va0["H"].astype(np.float32)
    ZB0 = np.zeros((len(va0["Y"]), 5), dtype=np.float64)
    POS0 = np.full(len(va0["Y"]), -1, dtype=np.int64)

    win_H, win_M, win_rows, win_pos = [], [], [], []
    for wid in sorted(loader.allowed):
        batch = loader.batch([wid])
        m_np = batch["mask"][0]
        sources = batch["sources"][0]
        h_buf = np.zeros((20, 256), dtype=np.float32)
        rows_this, pos_this = [], []
        for pos in range(20):
            if m_np[pos]:
                src = sources[pos]
                r_idx = key_to_row[(src["recording"], int(src["orig_epoch_idx"]))]
                h_buf[pos] = H0[r_idx]
                rows_this.append(r_idx)
                pos_this.append(pos)
        win_H.append(h_buf)
        win_M.append(m_np)
        win_rows.append(rows_this)
        win_pos.append(pos_this)

    # Batch run model.context on GPU
    H_t = torch.from_numpy(np.stack(win_H, axis=0)).to(device)
    M_t = torch.from_numpy(np.stack(win_M, axis=0)).to(device)
    Z_out = []
    for b0 in range(0, len(H_t), 128):
        Z_out.append(model.context(H_t[b0:b0 + 128], M_t[b0:b0 + 128]).cpu().numpy())
    Z_out = np.concatenate(Z_out, axis=0)
    for w_i, (r_list, p_list) in enumerate(zip(win_rows, win_pos)):
        for r_idx, pos in zip(r_list, p_list):
            ZB0[r_idx] = Z_out[w_i, pos]
            POS0[r_idx] = pos

    assert (POS0 >= 0).all()
    m_check = eval_probs(softmax_np(ZB0), va0["Y"].astype(np.int64))
    assert abs(m_check["macro_f1"] - 0.68795) < 1e-4, f"Fold0 base mismatch: {m_check['macro_f1']}"
    print(f"[fold0 base check] reproduced exact MF1={m_check['macro_f1']*100:.3f}%, k={m_check['kappa']:.4f}", flush=True)

    # Also recover fold1 within-window POS1 cleanly from fold1 loader
    loader1 = NativeWindowLoader(
        window_policy="recording-bridge", fold=1, split="val",
        data_root=BASE / "input/ND-028", reference_root=F1_RELEASE / "input/ND-029",
    )
    recs1 = defaultdict(list)
    for wid in sorted(loader1.allowed):
        batch = loader1.batch([wid])
        m_np = batch["mask"][0]
        sources = batch["sources"][0]
        for pos in range(20):
            if m_np[pos]:
                src = sources[pos]
                recs1[src["recording"]].append((int(src["orig_epoch_idx"]), pos))
    pos1_list = []
    for rec_id in sorted(recs1):
        rows = sorted(recs1[rec_id], key=lambda r: r[0])
        pos1_list.append(np.array([r[1] for r in rows], dtype=np.int64))
    POS1 = np.concatenate(pos1_list)

    return model, loader, ZB0, POS0, POS1


@torch.no_grad()
def benchmark_realtime_latency(model, loader, device: torch.device):
    """Benchmark online per-epoch (30s EEG) real-time bedside latency, VRAM, and state footprint."""
    wid0 = sorted(loader.allowed)[0]
    batch = loader.batch([wid0])
    x_20 = torch.as_tensor(batch["X"], device=device)      # [1, 20, 2, 3000] (10-min window)
    x_1 = x_20[:, :1].contiguous()                         # [1, 1, 2, 3000]  (single 30s epoch)
    m_20 = torch.as_tensor(batch["mask"], device=device)
    h_20 = model.encode(x_20)                              # [1, 20, 256]

    def time_gpu(fn, warmup=15, iters=100):
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        arr = np.array(times)
        return dict(
            mean_ms=float(arr.mean()),
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
            peak_vram_mb=float(peak_mb),
        )

    # 1. Single-epoch encoder (streaming new 30s epoch) vs 20-epoch window encoder
    t_enc_1 = time_gpu(lambda: model.encode(x_1))
    t_enc_20 = time_gpu(lambda: model.encode(x_20), warmup=5, iters=30)
    # 2. Context head (Probe 2B single causal L=20 prefix forward)
    t_ctx_20 = time_gpu(lambda: model.context(h_20))

    # 3. CPU overhead of CLC (beta=0.2) per epoch (1000 iterations)
    rng = np.random.default_rng(42)
    z_seq = rng.standard_normal((1500, 5))
    h_seq = rng.standard_normal((1500, 256))
    h_seq /= np.linalg.norm(h_seq, axis=-1, keepdims=True)
    clc_times = []
    csum = np.zeros(5, dtype=np.float64)
    for t in range(1, 1001):
        t0 = time.perf_counter()
        csum += z_seq[t]
        rm = csum / t
        _ = z_seq[t] - 0.2 * (rm - rm.mean())
        clc_times.append((time.perf_counter() - t0) * 1000.0)
    clc_arr = np.array(clc_times)
    t_clc = dict(mean_ms=float(clc_arr.mean()), p50_ms=float(np.percentile(clc_arr, 50)), p95_ms=float(np.percentile(clc_arr, 95)), p99_ms=float(np.percentile(clc_arr, 99)))

    # 4. CPU overhead of Online Balanced-32 update + cosine retrieval per epoch (steady state M=32)
    bank_H = rng.standard_normal((32, 256)).astype(np.float32)
    bank_H /= np.linalg.norm(bank_H, axis=-1, keepdims=True)
    bank_Z = rng.standard_normal((32, 5)).astype(np.float32)
    bal_times = []
    for t in range(200, 1000):
        q = h_seq[t].astype(np.float32)
        new_h = h_seq[t - 20].astype(np.float32)
        t0 = time.perf_counter()
        # Simulate class-bucket redundancy eviction (6+1=7 items) + retrieval over 32 slots
        cls_H = np.vstack([bank_H[:6], new_h[None, :]])
        sim7 = cls_H @ cls_H.T
        np.fill_diagonal(sim7, -2.0)
        drop = int(np.argmax(sim7.max(axis=1)))
        keep_mask = np.arange(7) != drop
        bank_H[:6] = cls_H[keep_mask]
        # Retrieve top-16 over 32 slots
        sims = bank_H @ q
        top16 = np.argpartition(-sims, 15)[:16]
        w = softmax_np(sims[top16] / 0.1)
        z_ret = w @ bank_Z[top16]
        _ = 0.85 * z_seq[t] + 0.15 * (z_ret - z_ret.mean())
        bal_times.append((time.perf_counter() - t0) * 1000.0)
    bal_arr = np.array(bal_times)
    t_bal = dict(mean_ms=float(bal_arr.mean()), p50_ms=float(np.percentile(bal_arr, 50)), p95_ms=float(np.percentile(bal_arr, 95)), p99_ms=float(np.percentile(bal_arr, 99)))

    # Online streaming totals per new 30-second epoch
    total_base_per_epoch = (t_enc_20["mean_ms"] + t_ctx_20["mean_ms"]) / 20.0
    total_2b_ms = t_enc_1["mean_ms"] + t_ctx_20["mean_ms"]
    total_clc_ms = total_2b_ms + t_clc["mean_ms"]
    total_bal32_ms = total_clc_ms + t_bal["mean_ms"]

    # State memory footprint (bytes)
    state_bytes = dict(
        probe_2b_ring_buffer_bytes=20 * 256 * 4,                # 20 x 256 fp32 = 20 KB
        clc_running_sum_bytes=5 * 8 + 8,                        # 48 B
        balanced32_bank_bytes=32 * (256 * 4 + 5 * 4 + 4),       # 33,536 B (~32.8 KB)
        total_online_state_kb=round((20 * 256 * 4 + 48 + 32 * (256 * 4 + 24)) / 1024.0, 2),
    )

    bench = dict(
        gpu_name=torch.cuda.get_device_name(device),
        epoch_realtime_budget_ms=30000.0,
        encode_1epoch=t_enc_1,
        encode_20epoch_window=t_enc_20,
        context_20epoch=t_ctx_20,
        clc_cpu_step=t_clc,
        balanced32_cpu_step=t_bal,
        streaming_total_ms=dict(
            baseline_amortized_per_epoch_ms=round(total_base_per_epoch, 3),
            stage1_probe_2b_per_epoch_ms=round(total_2b_ms, 3),
            stage2_2b_clc_per_epoch_ms=round(total_clc_ms, 3),
            stage3_clc_bal32_per_epoch_ms=round(total_bal32_ms, 3),
            realtime_speedup_factor_stage2=round(30000.0 / total_clc_ms, 1),
            realtime_speedup_factor_stage3=round(30000.0 / total_bal32_ms, 1),
        ),
        state_memory=state_bytes,
    )
    print(f"\n=== 1. REAL-TIME DEPLOYMENT BENCHMARK ({bench['gpu_name']}) ===")
    print(f"  encode(1 epoch, 30s)   : {t_enc_1['mean_ms']:.2f} ms (p95={t_enc_1['p95_ms']:.2f} ms, VRAM={t_enc_1['peak_vram_mb']:.1f} MB)")
    print(f"  context(L=20 prefix)   : {t_ctx_20['mean_ms']:.2f} ms (p95={t_ctx_20['p95_ms']:.2f} ms)")
    print(f"  CLC(beta=0.2) CPU step : {t_clc['mean_ms']:.4f} ms (p95={t_clc['p95_ms']:.4f} ms)")
    print(f"  Bal-32 CPU step        : {t_bal['mean_ms']:.4f} ms (p95={t_bal['p95_ms']:.4f} ms)")
    print(f"  Streaming Stage 2 total: {total_clc_ms:.2f} ms / 30s epoch ({bench['streaming_total_ms']['realtime_speedup_factor_stage2']:.0f}x faster than real-time)")
    print(f"  Streaming Stage 3 total: {total_bal32_ms:.2f} ms / 30s epoch ({bench['streaming_total_ms']['realtime_speedup_factor_stage3']:.0f}x faster than real-time, state={state_bytes['total_online_state_kb']} KB)")
    return bench


def compute_cm(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    yp = probs.argmax(axis=-1)
    return np.bincount(y * 5 + yp, minlength=25).reshape(5, 5)


def error_flow_summary(cm_a: np.ndarray, cm_b: np.ndarray) -> dict:
    """Compare key clinical sleep-staging confusion pairs between method A and method B."""
    pairs = [
        ("N1_as_W", 1, 0), ("W_as_N1", 0, 1),
        ("N1_as_N2", 1, 2), ("N2_as_N1", 2, 1),
        ("N1_as_REM", 1, 4), ("REM_as_N1", 4, 1),
        ("N2_as_N3", 2, 3), ("N3_as_N2", 3, 2),
        ("REM_as_N2", 4, 2), ("N2_as_REM", 2, 4),
    ]
    out = {}
    for name, r, c in pairs:
        a, b = int(cm_a[r, c]), int(cm_b[r, c])
        out[name] = dict(before=a, after=b, delta=b - a, rel_pct=round((b - a) / max(a, 1) * 100.0, 2))
    out["diag_tp_delta"] = {CLASSES[c]: int(cm_b[c, c] - cm_a[c, c]) for c in range(5)}
    out["total_errors_before"] = int(cm_a.sum() - np.trace(cm_a))
    out["total_errors_after"] = int(cm_b.sum() - np.trace(cm_b))
    out["net_errors_eliminated"] = int((cm_a.sum() - np.trace(cm_a)) - (cm_b.sum() - np.trace(cm_b)))
    return out


def make_figures(results: dict, fig_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[figures] matplotlib unavailable ({exc}); skipping PNG plots.", flush=True)
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # Figure 1: Hyperparameter Robustness Plateau (3-panel: beta, M, alpha on 12 val subjects)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=200)

    # Panel A: CLC beta sweep
    betas = [row["beta"] for row in results["val_robustness"]["clc_beta_sweep"]]
    mf1_b = [row["pooled12"]["macro_f1"] * 100 for row in results["val_robustness"]["clc_beta_sweep"]]
    kap_b = [row["pooled12"]["kappa"] * 100 for row in results["val_robustness"]["clc_beta_sweep"]]
    ax = axes[0]
    ax.plot(betas, mf1_b, "o-", color="#1f77b4", lw=2, label="Macro-F1 (%)")
    ax.plot(betas, kap_b, "s--", color="#ff7f0e", lw=1.8, label="Cohen's κ (×100)")
    ax.axvline(0.20, color="#2ca02c", ls=":", lw=2, label="Locked β = 0.20")
    ax.axvspan(0.10, 0.35, color="#2ca02c", alpha=0.08)
    ax.set_title("(a) Causal Logit Centering β Plateau", fontsize=11, fontweight="bold")
    ax.set_xlabel("Centering Strength β")
    ax.set_ylabel("Score (%) / κ×100")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel B: Unsup Balanced-M vs FIFO-M across M in {8, 16, 32, 64}
    Ms = [row["M"] for row in results["val_robustness"]["unsup_capacity_sweep"]]
    bal_m = [row["balanced"]["macro_f1"] * 100 for row in results["val_robustness"]["unsup_capacity_sweep"]]
    fifo_m = [row["fifo"]["macro_f1"] * 100 for row in results["val_robustness"]["unsup_capacity_sweep"]]
    clc_ref = results["val_robustness"]["clc_beta_sweep"][4]["pooled12"]["macro_f1"] * 100  # beta=0.2
    ax = axes[1]
    ax.plot(Ms, bal_m, "o-", color="#2ca02c", lw=2.2, label="CLC(0.2) + Unsup Balanced-M")
    ax.plot(Ms, fifo_m, "s--", color="#d62728", lw=2.0, label="CLC(0.2) + Unsup FIFO-M")
    ax.axhline(clc_ref, color="#555555", ls=":", lw=1.5, label=f"2B + CLC(0.2) ({clc_ref:.2f}%)")
    ax.set_xticks(Ms)
    ax.set_title("(b) External Bank Capacity M (α=0.15)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Memory Bank Slots M")
    ax.set_ylabel("12-Subject Val Macro-F1 (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel C: Unsup Balanced-32 vs FIFO-32 across alpha
    alphas = [row["alpha"] for row in results["val_robustness"]["unsup_alpha_sweep"]]
    bal_a = [row["balanced"]["macro_f1"] * 100 for row in results["val_robustness"]["unsup_alpha_sweep"]]
    fifo_a = [row["fifo"]["macro_f1"] * 100 for row in results["val_robustness"]["unsup_alpha_sweep"]]
    ax = axes[2]
    ax.plot(alphas, bal_a, "o-", color="#2ca02c", lw=2.2, label="Unsup Balanced-32")
    ax.plot(alphas, fifo_a, "s--", color="#d62728", lw=2.0, label="Unsup FIFO-32")
    ax.axvline(0.15, color="#1f77b4", ls=":", lw=1.8, label="Locked α = 0.15")
    ax.set_title("(c) Retrieval Blend α Sensitivity (M=32)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Logit Blend Weight α")
    ax.set_ylabel("12-Subject Val Macro-F1 (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    fig.tight_layout()
    p1 = fig_dir / "fig1_val_robustness_plateau.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # Figure 2: Night-Trajectory & Window-Position Cold-Start Recovery (2-panel)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=200)
    pos_bins = ["pos 0..2\n(Cold Start)", "pos 3..9\n(Mid Window)", "pos 10..19\n(Full Context)"]
    x = np.arange(len(pos_bins))
    w = 0.25
    pb = results["mechanistic_analysis"]["window_position_breakdown"]
    base_pos = [pb[k]["baseline"]["macro_f1"] * 100 for k in ("pos_0_2", "pos_3_9", "pos_10_19")]
    p2b_pos = [pb[k]["probe_2b"]["macro_f1"] * 100 for k in ("pos_0_2", "pos_3_9", "pos_10_19")]
    clc_pos = [pb[k]["clc_b02"]["macro_f1"] * 100 for k in ("pos_0_2", "pos_3_9", "pos_10_19")]
    ax = axes[0]
    ax.bar(x - w, base_pos, w, label="Baseline (indep 10m)", color="#7f7f7f")
    ax.bar(x, p2b_pos, w, label="Stage 1: Probe 2B", color="#1f77b4")
    ax.bar(x + w, clc_pos, w, label="Stage 2: 2B + CLC(0.2)", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(pos_bins)
    ax.set_ylim(62, 76)
    ax.set_ylabel("12-Subject Val Macro-F1 (%)")
    ax.set_title("(a) 10-Min Boundary Cold-Start Cliff Recovery", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel B: Full-Night Quartiles Q1..Q4
    q_keys = ("Q1_0_25", "Q2_25_50", "Q3_50_75", "Q4_75_100")
    q_labels = ["Q1 (0–25%)\nOnset / N3", "Q2 (25–50%)\nMid-Early", "Q3 (50–75%)\nMid-Late", "Q4 (75–100%)\nLate REM / Wake"]
    qb = results["mechanistic_analysis"]["night_quartile_breakdown"]
    ax = axes[1]
    ax.plot(q_labels, [qb[k]["baseline"]["macro_f1"] * 100 for k in q_keys], "o--", color="#7f7f7f", lw=2, label="Baseline (indep 10m)")
    ax.plot(q_labels, [qb[k]["probe_2b"]["macro_f1"] * 100 for k in q_keys], "s-", color="#1f77b4", lw=2, label="Stage 1: Probe 2B")
    ax.plot(q_labels, [qb[k]["clc_b02"]["macro_f1"] * 100 for k in q_keys], "^-", color="#2ca02c", lw=2.2, label="Stage 2: 2B + CLC(0.2)")
    ax.plot(q_labels, [qb[k]["clc02_unsup_bal32"]["macro_f1"] * 100 for k in q_keys], "D-", color="#9467bd", lw=2, label="Stage 3: CLC + Bal-32")
    ax.set_ylabel("12-Subject Val Macro-F1 (%)")
    ax.set_title("(b) Full-Night Temporal Trajectory (Q1–Q4)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    p2 = fig_dir / "fig2_coldstart_and_night_trajectory.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # Figure 3: Normalized Confusion Matrices (Baseline vs Stage 2 2B+CLC(0.2) & Delta)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    cm_base = np.array(results["mechanistic_analysis"]["confusion_matrices"]["baseline"], dtype=np.float64)
    cm_clc = np.array(results["mechanistic_analysis"]["confusion_matrices"]["clc_b02"], dtype=np.float64)
    cm_clc_row = cm_clc / cm_clc.sum(axis=1, keepdims=True) * 100.0
    cm_diff_row = (cm_clc / cm_clc.sum(axis=1, keepdims=True) - cm_base / cm_base.sum(axis=1, keepdims=True)) * 100.0

    im0 = axes[0].imshow(cm_clc_row, cmap="Blues", vmin=0, vmax=100)
    axes[0].set_title("(a) Stage 2: 2B + CLC(0.2) Row-Norm CM (%)", fontsize=11, fontweight="bold")
    im1 = axes[1].imshow(cm_diff_row, cmap="RdBu_r", vmin=-6, vmax=6)
    axes[1].set_title("(b) Error Shift: 2B+CLC(0.2) minus Baseline (pp)", fontsize=11, fontweight="bold")
    for ax_i, mat in ((axes[0], cm_clc_row), (axes[1], cm_diff_row)):
        ax_i.set_xticks(range(5)); ax_i.set_xticklabels(CLASSES)
        ax_i.set_yticks(range(5)); ax_i.set_yticklabels(CLASSES)
        ax_i.set_xlabel("Predicted Stage"); ax_i.set_ylabel("True Stage")
        for r in range(5):
            for c in range(5):
                txt = f"{mat[r, c]:.1f}%" if ax_i is axes[0] else f"{mat[r, c]:+.1f}"
                color = "white" if (ax_i is axes[0] and mat[r, c] > 55) else "black"
                ax_i.text(c, r, txt, ha="center", va="center", fontsize=9, color=color, fontweight="bold" if r == c else "normal")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    p3 = fig_dir / "fig3_confusion_matrix_shift.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    print(f"[figures] saved {len(saved)} high-DPI PNG plots -> {fig_dir}", flush=True)
    return saved


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    va0 = {k: v for k, v in np.load(F0_VAL_CACHE, allow_pickle=False).items()}
    va1 = {k: v for k, v in np.load(F1_E10_CACHE, allow_pickle=False).items()}

    model, loader0, ZB0, POS0, POS1 = recover_fold0_base_and_pos(va0, device)
    bench = benchmark_realtime_latency(model, loader0, device)

    H0, Z2B0, Y0, SUB0, REC0 = va0["H"].astype(np.float64), va0["Z2B"].astype(np.float64), va0["Y"].astype(np.int64), va0["SUB"], va0["REC"]
    H1, ZB1, Z2B1, Y1, SUB1, REC1 = va1["H"].astype(np.float64), va1["ZB"].astype(np.float64), va1["Z2B"].astype(np.float64), va1["Y"].astype(np.int64), va1["SUB"], va1["REC"]
    Y12 = np.concatenate([Y0, Y1])
    SUB12 = np.concatenate([SUB0, SUB1])
    POS12 = np.concatenate([POS0, POS1])

    # Compute normalized night-progress [0..1) per recording for Q1..Q4 breakdown
    prog0 = np.zeros(len(Y0), dtype=np.float64)
    for a, b in recording_spans(REC0):
        prog0[a:b] = np.arange(b - a) / max(b - a, 1)
    prog1 = np.zeros(len(Y1), dtype=np.float64)
    for a, b in recording_spans(REC1):
        prog1[a:b] = np.arange(b - a) / max(b - a, 1)
    PROG12 = np.concatenate([prog0, prog1])

    # === 2. VALIDATION-ONLY HYPERPARAMETER ROBUSTNESS PLATEAU (12 CONVERGED VAL SUBJECTS) ===
    print("\n=== 2. VAL-ONLY HYPERPARAMETER ROBUSTNESS PLATEAU (12 SUBJECTS, 28,680 EPOCHS) ===")
    beta_sweep = []
    for beta in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        p0 = softmax_np(causal_logit_center_logits(Z2B0, REC0, beta))
        p1 = softmax_np(causal_logit_center_logits(Z2B1, REC1, beta))
        p12 = np.concatenate([p0, p1])
        m12 = eval_probs(p12, Y12)
        beta_sweep.append(dict(beta=beta, fold0_mf1=eval_probs(p0, Y0)["macro_f1"], fold1_mf1=eval_probs(p1, Y1)["macro_f1"], pooled12=m12))
        print(f"  CLC beta={beta:.2f} | 12Sub MF1={m12['macro_f1']*100:6.3f}% | k={m12['kappa']:.4f} | CE={m12['ce']:.4f} | N1={m12['per_class']['N1']*100:5.2f}% | N3={m12['per_class']['N3']*100:5.2f}% | REM={m12['per_class']['REM']*100:5.2f}%")

    Z_clc0 = causal_logit_center_logits(Z2B0, REC0, 0.2)
    Z_clc1 = causal_logit_center_logits(Z2B1, REC1, 0.2)

    cap_sweep = []
    oracle_cap_sweep = []
    P_2b0, P_2b1 = softmax_np(Z2B0), softmax_np(Z2B1)
    zm_cache_32 = {}
    for M in (8, 16, 32, 64):
        zmf0, _ = run_online_self_cal_retrieval(H0, Z_clc0, REC0, "fifo", M=M)
        zmf1, _ = run_online_self_cal_retrieval(H1, Z_clc1, REC1, "fifo", M=M)
        zmb0, _ = run_online_self_cal_retrieval(H0, Z_clc0, REC0, "balanced", M=M)
        zmb1, _ = run_online_self_cal_retrieval(H1, Z_clc1, REC1, "balanced", M=M)
        if M == 32:
            zm_cache_32 = dict(f0=zmf0, f1=zmf1, b0=zmb0, b1=zmb1)
        pf12 = np.concatenate([softmax_np(0.85 * Z_clc0 + 0.15 * zmf0), softmax_np(0.85 * Z_clc1 + 0.15 * zmf1)])
        pb12 = np.concatenate([softmax_np(0.85 * Z_clc0 + 0.15 * zmb0), softmax_np(0.85 * Z_clc1 + 0.15 * zmb1)])
        mf, mb = eval_probs(pf12, Y12), eval_probs(pb12, Y12)
        cap_sweep.append(dict(M=M, fifo=mf, balanced=mb, delta_mf1_pp=(mb["macro_f1"] - mf["macro_f1"]) * 100.0))
        print(f"  Unsup M={M:2d} (a=0.15) | FIFO={mf['macro_f1']*100:6.3f}% | Bal={mb['macro_f1']*100:6.3f}% (dMF1={(mb['macro_f1']-mf['macro_f1'])*100:+.3f}pp, Bal k={mb['kappa']:.4f}, N1AP={mb['n1_ap']:.4f})")

        or0 = eval_oracle_policies(H0, P_2b0, Y0, REC0, M=M)
        or1 = eval_oracle_policies(H1, P_2b1, Y1, REC1, M=M)
        orf = eval_probs(np.concatenate([or0["fifo"], or1["fifo"]]), Y12)
        orr = eval_probs(np.concatenate([or0["random"], or1["random"]]), Y12)
        orb = eval_probs(np.concatenate([or0["balanced"], or1["balanced"]]), Y12)
        oracle_cap_sweep.append(dict(M=M, fifo=orf, random=orr, balanced=orb))
        print(f"  Oracle M={M:2d} (a=0.30)| FIFO={orf['macro_f1']*100:6.3f}% | Rand={orr['macro_f1']*100:6.3f}% | Bal={orb['macro_f1']*100:6.3f}%")

    alpha_sweep = []
    for alpha in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        pf12 = np.concatenate([softmax_np((1 - alpha) * Z_clc0 + alpha * zm_cache_32["f0"]),
                               softmax_np((1 - alpha) * Z_clc1 + alpha * zm_cache_32["f1"])])
        pb12 = np.concatenate([softmax_np((1 - alpha) * Z_clc0 + alpha * zm_cache_32["b0"]),
                               softmax_np((1 - alpha) * Z_clc1 + alpha * zm_cache_32["b1"])])
        mf, mb = eval_probs(pf12, Y12), eval_probs(pb12, Y12)
        alpha_sweep.append(dict(alpha=alpha, fifo=mf, balanced=mb, delta_mf1_pp=(mb["macro_f1"] - mf["macro_f1"]) * 100.0))
        print(f"  Alpha={alpha:.2f} (M=32)  | FIFO={mf['macro_f1']*100:6.3f}% | Bal={mb['macro_f1']*100:6.3f}% (dMF1={(mb['macro_f1']-mf['macro_f1'])*100:+.3f}pp)")

    # === 3. MECHANISTIC ERROR-FLOW, CONFUSION MATRICES & TRAJECTORY BREAKDOWN ===
    P_base12 = np.concatenate([softmax_np(ZB0), softmax_np(ZB1)])
    P_2b12 = np.concatenate([P_2b0, P_2b1])
    P_clc12 = np.concatenate([softmax_np(Z_clc0), softmax_np(Z_clc1)])
    P_ufifo12 = np.concatenate([softmax_np(0.85 * Z_clc0 + 0.15 * zm_cache_32["f0"]),
                                softmax_np(0.85 * Z_clc1 + 0.15 * zm_cache_32["f1"])])
    P_ubal12 = np.concatenate([softmax_np(0.85 * Z_clc0 + 0.15 * zm_cache_32["b0"]),
                               softmax_np(0.85 * Z_clc1 + 0.15 * zm_cache_32["b1"])])

    cms = {
        "baseline": compute_cm(P_base12, Y12),
        "probe_2b": compute_cm(P_2b12, Y12),
        "clc_b02": compute_cm(P_clc12, Y12),
        "clc02_unsup_fifo32": compute_cm(P_ufifo12, Y12),
        "clc02_unsup_bal32": compute_cm(P_ubal12, Y12),
    }
    flows = {
        "probe_2b_vs_base": error_flow_summary(cms["baseline"], cms["probe_2b"]),
        "clc_b02_vs_base": error_flow_summary(cms["baseline"], cms["clc_b02"]),
        "clc_b02_vs_2b": error_flow_summary(cms["probe_2b"], cms["clc_b02"]),
        "ubal32_vs_base": error_flow_summary(cms["baseline"], cms["clc02_unsup_bal32"]),
        "ubal32_vs_ufifo32": error_flow_summary(cms["clc02_unsup_fifo32"], cms["clc02_unsup_bal32"]),
    }

    # Window position breakdown
    pos_breakdown = {}
    for pname, mask in [("pos_0_2", POS12 <= 2), ("pos_3_9", (POS12 >= 3) & (POS12 <= 9)), ("pos_10_19", POS12 >= 10)]:
        pos_breakdown[pname] = dict(
            n_epochs=int(mask.sum()),
            baseline=eval_probs(P_base12[mask], Y12[mask]),
            probe_2b=eval_probs(P_2b12[mask], Y12[mask]),
            clc_b02=eval_probs(P_clc12[mask], Y12[mask]),
            clc02_unsup_bal32=eval_probs(P_ubal12[mask], Y12[mask]),
        )

    # Full-night quartile breakdown (Q1..Q4)
    q_breakdown = {}
    for qname, lo, hi in [("Q1_0_25", 0.0, 0.25), ("Q2_25_50", 0.25, 0.50), ("Q3_50_75", 0.50, 0.75), ("Q4_75_100", 0.75, 1.01)]:
        mask = (PROG12 >= lo) & (PROG12 < hi)
        q_breakdown[qname] = dict(
            n_epochs=int(mask.sum()),
            stage_share={CLASSES[c]: round(float((Y12[mask] == c).mean()) * 100.0, 2) for c in range(5)},
            baseline=eval_probs(P_base12[mask], Y12[mask]),
            probe_2b=eval_probs(P_2b12[mask], Y12[mask]),
            clc_b02=eval_probs(P_clc12[mask], Y12[mask]),
            clc02_unsup_bal32=eval_probs(P_ubal12[mask], Y12[mask]),
        )

    print("\n=== 3. MECHANISTIC BREAKDOWN (12 CONVERGED VAL SUBJECTS, 28,680 EPOCHS) ===")
    for pname in ("pos_0_2", "pos_3_9", "pos_10_19"):
        d = pos_breakdown[pname]
        print(f"  {pname:10s} (N={d['n_epochs']:5d}) | Base={d['baseline']['macro_f1']*100:6.2f}% | 2B={d['probe_2b']['macro_f1']*100:6.2f}% ({(d['probe_2b']['macro_f1']-d['baseline']['macro_f1'])*100:+.2f}pp) | CLC={d['clc_b02']['macro_f1']*100:6.2f}% | Bal32={d['clc02_unsup_bal32']['macro_f1']*100:6.2f}%")
    for qname in ("Q1_0_25", "Q2_25_50", "Q3_50_75", "Q4_75_100"):
        d = q_breakdown[qname]
        print(f"  {qname:10s} (N={d['n_epochs']:5d}, N3={d['stage_share']['N3']:4.1f}%, REM={d['stage_share']['REM']:4.1f}%) | Base={d['baseline']['macro_f1']*100:6.2f}% | 2B={d['probe_2b']['macro_f1']*100:6.2f}% | CLC={d['clc_b02']['macro_f1']*100:6.2f}% | Bal32={d['clc02_unsup_bal32']['macro_f1']*100:6.2f}%")
    f_clc = flows["clc_b02_vs_base"]
    print(f"  Error Flow (2B+CLC vs Base): net errors eliminated = {f_clc['net_errors_eliminated']} ({f_clc['total_errors_before']} -> {f_clc['total_errors_after']}), TP deltas={f_clc['diag_tp_delta']}")
    f_ubal = flows["ubal32_vs_base"]
    print(f"  Error Flow (Bal32 vs Base) : net errors eliminated = {f_ubal['net_errors_eliminated']} ({f_ubal['total_errors_before']} -> {f_ubal['total_errors_after']}), TP deltas={f_ubal['diag_tp_delta']}")

    results = dict(
        scope="12 converged val subjects (fold0 e08 + fold1 e10, 23 nights, 28,680 epochs); 0 test calls",
        deployment_benchmark=bench,
        val_robustness=dict(
            clc_beta_sweep=beta_sweep,
            unsup_capacity_sweep=cap_sweep,
            unsup_alpha_sweep=alpha_sweep,
            oracle_capacity_sweep=oracle_cap_sweep,
        ),
        mechanistic_analysis=dict(
            pooled12_val=dict(
                baseline=eval_probs(P_base12, Y12),
                probe_2b=eval_probs(P_2b12, Y12),
                clc_b02=eval_probs(P_clc12, Y12),
                clc02_unsup_fifo32=eval_probs(P_ufifo12, Y12),
                clc02_unsup_bal32=eval_probs(P_ubal12, Y12),
                boot_2b_vs_base=boot_diff(P_base12, P_2b12, Y12, SUB12),
                boot_clc02_vs_base=boot_diff(P_base12, P_clc12, Y12, SUB12),
                boot_ubal_vs_base=boot_diff(P_base12, P_ubal12, Y12, SUB12),
            ),
            confusion_matrices={k: v.tolist() for k, v in cms.items()},
            error_flows=flows,
            window_position_breakdown=pos_breakdown,
            night_quartile_breakdown=q_breakdown,
        ),
    )

    figs = make_figures(results, OUT_DIR / "figures")
    results["figures"] = figs
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.monotonic()-t0:.1f}s -> {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
