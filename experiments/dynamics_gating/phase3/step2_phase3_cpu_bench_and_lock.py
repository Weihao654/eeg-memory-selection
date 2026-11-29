"""Phase 3 Step 2: End-to-End Pure 1-Thread CPU Bedside Latency & State Byte Audit
+ Integrity Verification + Immutable `phase3_locked_config.json` Export.

Measures component-wise real-time latency per 30-second epoch on pure 1-thread CPU:
  1. Raw EEG Welch spectral power extraction (Fpz-Cz 100 Hz / F3+F4 200 Hz)
  2. Z-score (+ decimation for 6ch) + CausalTinySleepNet encode + Probe 2B (L=20) context
  3. V1_StaticAlign_Guard50 + Tier 2 ultradian scalar update
  4. Tier 3 Online Balanced-32 maintenance + top-16 attention retrieval
  5. CausalDynamicsForecasterV2(T3) forward + Scenario A joint safety gate
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy.signal import welch
import torch

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
P2_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase2")
P3_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase3")
for p in (str(R2_DIR), str(P2_DIR), str(P3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_m2_eval import softmax_np
from dynamics_core_v2 import CausalDynamicsForecasterV2
from train_eval_tinysleepnet_sleepedf import CausalTinySleepNet


OUT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase3")
P3_RES = OUT_DIR / "phase3_ablation_and_policy_results.json"
OUT_BENCH = OUT_DIR / "phase3_cpu_bench.json"
OUT_LOCK = OUT_DIR / "phase3_locked_config.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bench_end_to_end_1t(in_ch: int, fs_raw: float, n_warmup: int = 50, n_eval: int = 200) -> dict:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    backbone = CausalTinySleepNet(in_ch=in_ch, emb_dim=256, hidden_dim=128, num_classes=5).eval()
    forecaster = CausalDynamicsForecasterV2(use_t2=True, use_t3=True).eval()
    n_bb_params = sum(p.numel() for p in backbone.parameters())
    n_fc_params = sum(p.numel() for p in forecaster.parameters())

    rng = np.random.default_rng(20261118 + in_ch)
    n_raw_samples = int(30 * fs_raw)
    raw_epochs = rng.standard_normal((n_warmup + n_eval, in_ch, n_raw_samples)).astype(np.float32) * 35.0
    nperseg = 400 if fs_raw == 100.0 else 800

    # Persistent runtime buffers (pre-populated as if t=60 in a night so bank has M=32 items)
    h_ring = np.zeros((20, 256), dtype=np.float32)
    x1_ring = np.zeros((20, 17), dtype=np.float32)
    wv_ring = np.ones((20, 1), dtype=np.float32)

    z_sum = np.zeros(5, dtype=np.float64)
    p_sum = np.zeros(5, dtype=np.float64)
    mu_train_c = np.array([0.8, 0.4, 1.1, -1.2, -1.1], dtype=np.float64)
    pi_thresh = np.array([0.1, 0.04, 0.2, 0.06, 0.1], dtype=np.float64)
    h_mean = rng.standard_normal(256).astype(np.float64)

    # Full M=32 bank keys [32, 256] and outcomes [32, 22] + dummy cosine similarities
    bank_keys = rng.standard_normal((32, 256)).astype(np.float64)
    bank_keys /= np.linalg.norm(bank_keys, axis=-1, keepdims=True)
    bank_vals = rng.random((32, 22)).astype(np.float64)
    cls_buckets = [list(range(c * 6, (c + 1) * 6)) for c in range(5)]
    cls_sims = [rng.random((6, 6)).astype(np.float64) for _ in range(5)]
    ent_slots = [30, 31]

    swa_prev, swaa_prev, hf_prev = -1.0, 4.0, -2.0
    u2_vec = np.zeros((1, 14), dtype=np.float32)
    m3_vec = np.zeros((1, 23), dtype=np.float32)
    br_t = torch.ones((1, 1), dtype=torch.float32)
    sm_t = torch.ones((1, 1), dtype=torch.float32) * 0.8

    t_spec, t_bb, t_v1t2, t_t3, t_fc, t_tot = [], [], [], [], [], []

    with torch.no_grad():
        for i in range(n_warmup + n_eval):
            sig = raw_epochs[i]
            t0 = time.perf_counter()

            # 1. Raw EEG causal Welch SWA/HF
            sel_sig = sig[0] if in_ch == 2 else sig[2:4]
            freqs, psd = welch(sel_sig.astype(np.float64, copy=False), fs=fs_raw, nperseg=nperseg, axis=-1)
            if psd.ndim == 2:
                psd = psd.mean(axis=0)
            df = freqs[1] - freqs[0]
            p_d = psd[(freqs >= 0.5) & (freqs <= 4.0)].sum() * df
            p_tot = psd[(freqs >= 0.5) & (freqs <= 30.0)].sum() * df
            p_hf = psd[(freqs >= 8.0) & (freqs <= 30.0)].sum() * df
            swa_rel = float(np.log((p_d + 1e-12) / (p_tot + 1e-12)))
            swa_abs = float(np.log(p_d + 1e-12))
            hf_rel = float(np.log((p_hf + 1e-12) / (p_tot + 1e-12)))
            t1 = time.perf_counter()

            # 2. Decimate (if 200 Hz) + Z-score + TinySleepNet encode + Probe 2B
            s100 = sig if fs_raw == 100.0 else sig.reshape(in_ch, 3000, 2).mean(axis=-1)
            mu_s = s100.mean(axis=-1, keepdims=True)
            sd_s = s100.std(axis=-1, keepdims=True)
            s_norm = np.clip((s100 - mu_s) / np.maximum(sd_s, 1e-5), -10.0, 10.0)
            h_t = backbone.encode(torch.from_numpy(s_norm).unsqueeze(0).unsqueeze(0))[0, 0].numpy()
            h_ring[:-1] = h_ring[1:]
            h_ring[-1] = h_t
            z_2b = backbone.context(torch.from_numpy(h_ring).unsqueeze(0))[0, -1].numpy()
            t2 = time.perf_counter()

            # 3. V1_StaticAlign_Guard50 + Tier 1/2 scalar update
            step_cnt = float(61 + i)
            p_2b = softmax_np(z_2b)
            z_sum += z_2b
            p_sum += p_2b
            z_bar = z_sum / step_cnt
            p_bar = p_sum / step_cnt
            delta = (z_bar - z_bar.mean()) - mu_train_c
            damp = np.where((delta < 0.0) & (p_bar < pi_thresh), np.clip(p_bar / pi_thresh, 0.0, 1.0), 1.0)
            z_cal = (z_2b - 0.20 * (delta * damp)).astype(np.float32)
            p_cal = softmax_np(z_cal).astype(np.float32)
            ent = float(-(p_cal * np.log(np.clip(p_cal, 1e-12, 1.0))).sum())
            x1_row = np.array(
                list(z_cal) + list(p_cal) + [ent, swa_rel, swa_abs, hf_rel, swa_rel - swa_prev, swa_abs - swaa_prev, hf_rel - hf_prev],
                dtype=np.float32,
            )
            swa_prev, swaa_prev, hf_prev = swa_rel, swa_abs, hf_rel
            x1_ring[:-1] = x1_ring[1:]
            x1_ring[-1] = x1_row
            u2_vec[0, 3:8] = p_bar.astype(np.float32)
            t3 = time.perf_counter()

            # 4. Tier 3 Balanced-32 maintenance (including 6x6 bucket eviction step) + top-16 retrieval
            h_mean = h_mean + (h_t - h_mean) / step_cnt
            hc = h_t - 0.5 * h_mean
            hc /= max(float(np.linalg.norm(hc)), 1e-12)
            # Eviction cost simulation on bucket of size 7
            sub_s = cls_sims[i % 5]
            _ = int(np.argmax(sub_s.max(axis=1)))
            # Cosine sim vs M=32 keys & top-16 attention
            s_vec = bank_keys @ hc
            top_l = np.argpartition(-s_vec, 15)[:16]
            w_att = softmax_np(s_vec[top_l] / 0.10)
            m3_vec[0, :22] = (w_att @ bank_vals[top_l]).astype(np.float32)
            m3_vec[0, 22] = float(s_vec.max())
            t4 = time.perf_counter()

            # 5. V2 Forecaster + outer-loop joint gate decision
            h_seq_t = torch.from_numpy(h_ring).unsqueeze(0)
            x_seq_t = torch.from_numpy(np.concatenate([x1_ring, wv_ring], axis=-1)).unsqueeze(0)
            u2_t = torch.from_numpy(u2_vec)
            m3_t = torch.from_numpy(m3_vec)
            sm_t[0, 0] = float(m3_vec[0, 22])
            out = forecaster(h_seq_t, x_seq_t, u2_t, m3_t, br_t, sm_t)
            safe_prob = float(torch.sigmoid(out["joint_logits"][0, 0]).item())
            _ = safe_prob >= 0.50
            t5 = time.perf_counter()

            if i >= n_warmup:
                t_spec.append((t1 - t0) * 1000.0)
                t_bb.append((t2 - t1) * 1000.0)
                t_v1t2.append((t3 - t2) * 1000.0)
                t_t3.append((t4 - t3) * 1000.0)
                t_fc.append((t5 - t4) * 1000.0)
                t_tot.append((t5 - t0) * 1000.0)

    torch.set_num_threads(prev_threads)

    def _stats(arr):
        a = np.array(arr)
        return dict(mean_ms=float(a.mean()), p50_ms=float(np.percentile(a, 50)), p95_ms=float(np.percentile(a, 95)))

    tot_s = _stats(t_tot)
    return dict(
        in_ch=in_ch,
        fs_raw_hz=fs_raw,
        backbone_params=n_bb_params,
        forecaster_params=n_fc_params,
        total_params=n_bb_params + n_fc_params,
        components=dict(
            welch_spec=_stats(t_spec),
            backbone_encode_2b=_stats(t_bb),
            v1_and_t2_update=_stats(t_v1t2),
            t3_bal32_update=_stats(t_t3),
            v2_forecaster_and_gate=_stats(t_fc),
        ),
        total_e2e=tot_s,
        realtime_speedup=float(30000.0 / tot_s["mean_ms"]),
    )


def compute_persistent_state_bytes() -> dict:
    parts = dict(
        v1_train_refs_mu_pi_bytes=(5 + 5) * 4,                         # 40 B
        v1_running_accum_bytes=(5 + 5 + 1) * 8,                        # 88 B (fp64)
        l20_ring_buffer_bytes=20 * (256 + 17 + 1) * 4,                 # 21,920 B
        t2_ultradian_state_bytes=16 * 8,                               # 128 B
        t3_bal32_keys_values_bytes=32 * (256 + 22) * 4 + 256 * 4,      # 36,608 B
        t3_delay_20epoch_buffer_bytes=20 * (256 + 5 + 1 + 1) * 4,      # 21,040 B (causal lag s=t-20..t)
    )
    parts["total_bytes"] = int(sum(parts.values()))
    parts["total_kb"] = round(parts["total_bytes"] / 1024.0, 2)
    return parts


def verify_all_integrity() -> dict:
    r2_res = Path(r"D:\EEG\code\route2_generalization\results")
    paper1 = {}
    for d in sorted(r2_res.iterdir()):
        rcp, res = d / "seal_receipt.json", d / "results.json"
        if rcp.exists() and res.exists():
            expected = json.loads(rcp.read_text(encoding="utf-8")).get("results_sha256")
            actual = sha256_file(res)
            assert actual == expected, f"Paper 1 SHA-256 mismatch in {d.name}"
            paper1[d.name] = actual

    p_checks = {}
    for p in (
        Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\cache_manifest.json"),
        Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\scenario_a_results.json"),
        Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\isruc_channel_gap_results.json"),
        Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\adaptive_beta_results.json"),
        Path(r"D:\EEG\code\paper2_dynamics\results\phase2a\cbramod_tr_cache_manifest.json"),
        Path(r"D:\EEG\code\paper2_dynamics\results\phase2a\phase2a_3tier_results.json"),
        Path(r"D:\EEG\code\paper2_dynamics\results\phase2a\phase2b_unfrozen_tiny_pilot.json"),
        P3_RES,
    ):
        obj = json.loads(p.read_text(encoding="utf-8"))
        assert obj.get("test_calls") == 0, f"Non-zero test_calls in {p}"
        p_checks[p.name] = obj.get("test_calls")
    return dict(paper1_sha256_verified=True, paper1_hashes=paper1, prior_test_calls=p_checks)


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench_2ch = bench_end_to_end_1t(in_ch=2, fs_raw=100.0)
    bench_6ch = bench_end_to_end_1t(in_ch=6, fs_raw=200.0)
    state_bytes = compute_persistent_state_bytes()
    integrity = verify_all_integrity()

    bench_payload = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=0,
        platform=dict(cpu=platform.processor(), machine=platform.machine(), python=platform.python_version(), torch=torch.__version__),
        bench_2ch_100hz=bench_2ch,
        bench_6ch_200hz=bench_6ch,
        persistent_state=state_bytes,
        integrity=integrity,
        elapsed_seconds=round(time.monotonic() - t0, 2),
    )
    OUT_BENCH.write_text(json.dumps(bench_payload, indent=2), encoding="utf-8")

    # Export immutable Phase 3 locked config for Phase 4 & Colab RTX PRO 6000
    p3_res = json.loads(P3_RES.read_text(encoding="utf-8"))
    locked_thrs = {
        tk: p3_res["tracks"][tk]["fixed_threshold_check"]["train_cal70_mean_thr"]
        for tk in ("sc_tiny", "sc_cbramod", "isruc_tiny", "isruc_cbramod")
    }
    locked_cfg = dict(
        version="phase3_locked_v1",
        locked_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=0,
        code_hashes=dict(
            dynamics_core_py=sha256_file(P2_DIR / "dynamics_core.py"),
            dynamics_core_v2_py=sha256_file(P3_DIR / "dynamics_core_v2.py"),
        ),
        frontend_calibration=dict(
            method="V1_StaticAlign_Guard50",
            beta=0.20,
            rho_scarce=0.50,
            t_start=20,
            train_ref_bytes=40,
        ),
        memory_bank=dict(
            policy="balanced",
            M=32,
            K=16,
            tau=0.10,
            q_cls=6,
            q_ent=2,
            causal_lag=20,
            outcome_max_horizon=4,
            ground_truth_labels_in_memory=False,
        ),
        forecaster=dict(
            class_name="CausalDynamicsForecasterV2",
            n_params=bench_2ch["forecaster_params"],
            window_L=20,
            horizons=[1, 2, 4],
            tier3_fusion="confidence_modulated_layerscale_gated_residual",
            t3_alpha_init=0.05,
        ),
        training_schedule=dict(
            batch_size=512,
            epochs=20,
            lr=2.0e-3,
            main_weight_decay=2.0e-2,
            t3_weight_decay=5.0e-2,
            loss_weights=dict(stage=1.0, risk=3.0, joint=2.0, swa=0.25, risk_boundary_mult=3.0),
            early_stop="min_val_unweighted_proper_nll",
            phase4_c1_seeds=[20261118, 20261119, 20261120],
        ),
        scenario_a_policy=dict(
            primary_score="joint_head_prob",
            targets=["Safe-N3 (y==N3 & no W/N1 in 2min)", "Sustained-N3 (y==N3 & stay N3 in 2min)"],
            matched_recall_levels=[0.50, 0.70, 0.80],
            budgeted_nightly_configs=[dict(B0=20, cooldown=1), dict(B0=40, cooldown=1)],
            val_mean_cal70_thresholds=locked_thrs,
        ),
        cpu_1t_total_ms=dict(tiny_2ch=bench_2ch["total_e2e"]["mean_ms"], tiny_6ch=bench_6ch["total_e2e"]["mean_ms"]),
        persistent_state_kb=state_bytes["total_kb"],
    )
    OUT_LOCK.write_text(json.dumps(locked_cfg, indent=2), encoding="utf-8")

    print("\n=== [Phase 3 Step 2] Pure 1-Thread CPU End-to-End Audit ===", flush=True)
    for tag, b in (("TinySleepNet 2-ch (100Hz)", bench_2ch), ("TinySleepNet 6-ch (200Hz)", bench_6ch)):
        c = b["components"]
        print(
            f"  {tag:26s}: total={b['total_e2e']['mean_ms']:.2f} ms (p95={b['total_e2e']['p95_ms']:.2f} ms, {b['realtime_speedup']:,.0f}x RT) | "
            f"spec={c['welch_spec']['mean_ms']:.2f} + bb={c['backbone_encode_2b']['mean_ms']:.2f} + "
            f"v1t2={c['v1_and_t2_update']['mean_ms']:.2f} + t3={c['t3_bal32_update']['mean_ms']:.2f} + "
            f"v2={c['v2_forecaster_and_gate']['mean_ms']:.2f}",
            flush=True,
        )
    print(f"  Persistent runtime state: {state_bytes['total_bytes']:,} B ({state_bytes['total_kb']} KB)", flush=True)
    print(f"  Paper 1 SHA-256 integrity: {integrity['paper1_sha256_verified']} | Prior test_calls==0: OK", flush=True)
    print(f"[Phase 3 Step 2 DONE] Exported {OUT_LOCK}", flush=True)


if __name__ == "__main__":
    main()
