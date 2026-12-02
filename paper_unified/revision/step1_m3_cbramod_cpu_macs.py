"""Step 1 (M3 Revision): Pure-CPU Latency (1-Thread & 4-Thread), Exact MACs/FLOPs,
Static Weights vs Dynamic Persistent Runtime State, and Embedded Deployment Projections
for both CausalTinySleepNet (2-ch & 6-ch) and CausalCBraModSleepNet (2-ch & 6-ch)
paired with the locked CausalGRU T3_Bal32_Gated Pillar-2 forecaster.

Strictly read-only over frozen checkpoints; outputs saved to:
  D:/EEG/code/paper_unified/revision/m3_cbramod_cpu_macs.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy.signal import resample_poly, welch
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

PHASE4_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase4")
if str(PHASE4_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE4_DIR))

from colab_backbones import CausalCBraModSleepNet, CausalTinySleepNet
from colab_phase4_utils import softmax_np
from colab_sequence_heads import build_sequence_head


R2_RES = Path(r"D:\EEG\code\route2_generalization\results")
P4_CKPTS = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\outputs_local\isruc_phase4_ckpts")
OUT_JSON = Path(r"D:\EEG\code\paper_unified\revision\m3_cbramod_cpu_macs.json")

PERSISTENT_STATE_BREAKDOWN = {
    "v1_train_refs_mu_pi_bytes": 40,       # mu_train[5] + pi_train[5] float32
    "v1_running_accum_bytes": 88,          # sum_z[5], sum_p[5] float64 + n int64
    "l20_ring_buffer_bytes": 21920,        # H_win[20,256] f32 + X_win[20,18] f32
    "t2_ultradian_state_bytes": 128,       # Stage/N3 bout counters, EMA, SWA running stats
    "t3_bal32_keys_values_bytes": 36608,   # M=32 balanced bank keys[32,256] + outcomes[32,22] + ages
    "t3_delay_20epoch_buffer_bytes": 21040, # 20-epoch pending anchor ring for strictly causal admission
    "total_bytes": 79824,
    "total_kb": 77.95,
    "note": "Dynamic persistent runtime RAM only; excludes read-only static model weights.",
}


def _load_bb_ckpt(model: nn.Module, ckpt_path: Path) -> None:
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = saved["model"] if isinstance(saved, dict) and "model" in saved else saved
    model.load_state_dict(sd, strict=True)


def _measure_flops_and_macs(
    bb: nn.Module,
    forecaster: nn.Module,
    kind: str,
    in_ch: int,
) -> dict:
    """Measure exact forward FLOPs & MACs per single incoming 30-s epoch:
    1) backbone.encode([1, 1, C, ...])
    2) backbone.context([1, 20, 256]) (L=20 bounded window)
    3) CausalGRU T3_Bal32_Gated ([1, 20, 256], [1, 20, 18], [1, 14], [1, 23], [1, 1], [1, 1])
    Cross-checks PyTorch FlopCounterMode against hook-based MACs where needed.
    """
    if kind == "cbramod":
        x_in = torch.randn(1, 1, in_ch, 30, 200, dtype=torch.float32)
    else:
        x_in = torch.randn(1, 1, in_ch, 3000, dtype=torch.float32)

    h_win = torch.randn(1, 20, 256, dtype=torch.float32)
    x_seq = torch.randn(1, 20, 18, dtype=torch.float32)
    u_t2 = torch.randn(1, 14, dtype=torch.float32)
    m_t3 = torch.randn(1, 23, dtype=torch.float32)
    br = torch.ones(1, 1, dtype=torch.float32)
    sim = torch.full((1, 1), 0.75, dtype=torch.float32)

    def _run_fc(root_mod: nn.Module, fn) -> tuple[int, int]:
        rnn_macs = [0]
        handles = []

        def _rnn_hook(mod: nn.Module, inputs: tuple, _out) -> None:
            x0 = inputs[0]
            B = x0.shape[0] if mod.batch_first else x0.shape[1]
            L = x0.shape[1] if mod.batch_first else x0.shape[0]
            ndir = 2 if mod.bidirectional else 1
            gates = 4 if isinstance(mod, nn.LSTM) else 3
            for layer in range(mod.num_layers):
                in_d = mod.input_size if layer == 0 else mod.hidden_size * ndir
                rnn_macs[0] += ndir * B * L * gates * (in_d * mod.hidden_size + mod.hidden_size * mod.hidden_size)

        for sub in root_mod.modules():
            if isinstance(sub, (nn.LSTM, nn.GRU)):
                handles.append(sub.register_forward_hook(_rnn_hook))

        prev_fp = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            root_mod.eval()
            with torch.enable_grad(), FlopCounterMode(display=False) as fc:
                out_t = fn()
            del out_t
            glob = fc.get_flop_counts().get("Global", {})
            for op in glob:
                assert "lstm" not in str(op).lower() and "gru" not in str(op).lower(), f"Double-counted RNN op: {op}"
            fc_flops = int(fc.get_total_flops())
        finally:
            torch.backends.mha.set_fastpath_enabled(prev_fp)
            for h in handles:
                h.remove()

        tot_flops = fc_flops + 2 * int(rnn_macs[0])
        return tot_flops, int(rnn_macs[0])

    fl_enc, _ = _run_fc(bb, lambda: bb.encode(x_in))
    fl_ctx, _ = _run_fc(bb, lambda: bb.context(h_win))
    fl_p2, rnn_p2 = _run_fc(forecaster, lambda: forecaster(h_win, x_seq, u_t2, m_t3, br, sim))
    fl_tot = fl_enc + fl_ctx + fl_p2

    # Note: FlopCounterMode counts 1 MAC (multiply-accumulate in matmul/conv) = 2 FLOPs.
    return {
        "encode_flops": fl_enc,
        "encode_macs": fl_enc // 2,
        "context_l20_flops": fl_ctx,
        "context_l20_macs": fl_ctx // 2,
        "forecaster_p2_flops": fl_p2,
        "forecaster_p2_macs": fl_p2 // 2,
        "total_flops": fl_tot,
        "total_macs": fl_tot // 2,
        "total_gflops": round(fl_tot / 1e9, 6),
        "total_gmacs": round((fl_tot / 2.0) / 1e9, 6),
        "total_mflops": round(fl_tot / 1e6, 3),
        "total_mmacs": round((fl_tot / 2.0) / 1e6, 3),
    }


def _stat(arr: list[float]) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean_ms": round(float(a.mean()), 4),
        "std_ms": round(float(a.std()), 4),
        "p50_ms": round(float(np.percentile(a, 50)), 4),
        "p95_ms": round(float(np.percentile(a, 95)), 4),
        "p99_ms": round(float(np.percentile(a, 99)), 4),
    }


@torch.no_grad()
def benchmark_pipeline_cpu(
    bb: nn.Module,
    forecaster: nn.Module,
    kind: str,
    in_ch: int,
    fs_raw: int,
    n_threads: int,
    warmup: int,
    iters: int,
) -> dict:
    torch.set_num_threads(n_threads)
    bb.eval()
    forecaster.eval()

    rng = np.random.default_rng(20261118)
    raw_epoch = rng.standard_normal((1, in_ch, 30 * fs_raw), dtype=np.float32) * 20.0
    ring_H = torch.zeros((1, 20, 256), dtype=torch.float32)
    ring_X = torch.zeros((1, 20, 18), dtype=torch.float32)

    running_z_sum = np.zeros(5, dtype=np.float64)
    running_p_sum = np.zeros(5, dtype=np.float64)
    running_count = 250
    mu_train = np.zeros(5, dtype=np.float64)
    pi_train = np.array([0.15, 0.08, 0.42, 0.17, 0.18], dtype=np.float64)

    bank_H = rng.standard_normal((32, 256)).astype(np.float32)
    bank_H /= np.maximum(np.linalg.norm(bank_H, axis=-1, keepdims=True), 1e-12)
    bank_V = rng.standard_normal((32, 22)).astype(np.float32)
    mu_h = np.zeros(256, dtype=np.float64)
    u_t2_t = torch.zeros((1, 14), dtype=torch.float32)
    br_t = torch.ones((1, 1), dtype=torch.float32)

    t_prep_enc, t_ctx, t_p1_t3, t_p2, t_tot = [], [], [], [], []
    nperseg = 400 if fs_raw == 200 else 200

    for it in range(warmup + iters):
        ts = time.perf_counter()

        # 1. Causal preprocessing + Welch spectral features + 1-epoch backbone encode
        _, psd = welch(raw_epoch[0], fs=fs_raw, nperseg=nperseg, axis=-1)
        _ = float(psd[:, :8].mean())  # Welch spectral band power proxy matching online SWA/HF step

        if kind == "tinysleepnet":
            if fs_raw == 200:
                x100 = raw_epoch.reshape(1, in_ch, 3000, 2).mean(axis=-1)
            else:
                x100 = raw_epoch
            mu = x100.mean(axis=-1, keepdims=True)
            sd = x100.std(axis=-1, keepdims=True)
            x_in = np.clip((x100 - mu) / np.maximum(sd, 1e-5), -10.0, 10.0).astype(np.float32, copy=False)
            xt = torch.from_numpy(x_in).unsqueeze(0)  # [1, 1, C, 3000]
        else:
            if fs_raw == 100:
                x200 = resample_poly(raw_epoch, up=2, down=1, axis=-1).astype(np.float32, copy=False)
            else:
                x200 = raw_epoch
            x_in = np.clip(x200 / 100.0, -15.0, 15.0).reshape(1, 1, in_ch, 30, 200).astype(np.float32, copy=False)
            xt = torch.from_numpy(x_in)

        h_new = bb.encode(xt)[0, 0]
        te1 = time.perf_counter()

        # 2. Bounded L=20 context head
        ring_H[0, :-1] = ring_H[0, 1:].clone()
        ring_H[0, -1] = h_new
        z_raw = bb.context(ring_H)[0, -1].numpy().astype(np.float64)
        te2 = time.perf_counter()

        # 3. Pillar 1 V1_StaticAlign_Guard50 + T2 clock & T3 Bal-32 memory update/retrieval
        running_count += 1
        p_raw = softmax_np(z_raw)
        running_z_sum += z_raw
        running_p_sum += p_raw
        z_bar = running_z_sum / running_count
        p_bar = running_p_sum / running_count
        delta = (z_bar - z_bar.mean()) - (mu_train - mu_train.mean())
        thresh = 0.50 * pi_train
        damp = np.where((delta < 0.0) & (p_bar < thresh), np.clip(p_bar / thresh, 0.0, 1.0), 1.0)
        z_cal = z_raw - 0.20 * (delta * damp)
        _ = softmax_np(z_cal)

        h_np = h_new.numpy().astype(np.float64)
        mu_h += (h_np - mu_h) / running_count
        q = (h_np - 0.5 * mu_h).astype(np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        cls_H = np.vstack([bank_H[:6], q[None, :]])
        sim7 = cls_H @ cls_H.T
        np.fill_diagonal(sim7, -2.0)
        drop = int(np.argmax(sim7.max(axis=1)))
        bank_H[:6] = cls_H[np.arange(7) != drop]
        sims = bank_H @ q
        top16 = np.argpartition(-sims, 15)[:16]
        w = softmax_np(sims[top16] / 0.10)
        m22 = w @ bank_V[top16]
        smax = float(sims[top16].max())
        m_t3_t = torch.from_numpy(np.append(m22, smax).astype(np.float32)).unsqueeze(0)
        sim_t = torch.tensor([[smax]], dtype=torch.float32)
        te3 = time.perf_counter()

        # 4. Pillar 2 CausalGRU T3_Bal32_Gated forward
        ring_X[0, :-1] = ring_X[0, 1:].clone()
        _ = forecaster(ring_H, ring_X, u_t2_t, m_t3_t, br_t, sim_t)
        te4 = time.perf_counter()

        if it >= warmup:
            t_prep_enc.append((te1 - ts) * 1000.0)
            t_ctx.append((te2 - te1) * 1000.0)
            t_p1_t3.append((te3 - te2) * 1000.0)
            t_p2.append((te4 - te3) * 1000.0)
            t_tot.append((te4 - ts) * 1000.0)

    tot_s = _stat(t_tot)
    p1_only_ms = float(np.mean(t_prep_enc) + np.mean(t_ctx) + np.mean(t_p1_t3))
    return {
        "n_threads": n_threads,
        "warmup": warmup,
        "iters": iters,
        "components_ms": {
            "prep_welch_encode": _stat(t_prep_enc),
            "context_l20": _stat(t_ctx),
            "pillar1_v1_plus_t3_bank": _stat(t_p1_t3),
            "pillar2_causal_gru_head": _stat(t_p2),
        },
        "pillar1_plus_t3_ms": round(p1_only_ms, 3),
        "total_e2e": tot_s,
        "rt_speedup_30s": round(30000.0 / tot_s["mean_ms"], 1),
    }


def _arm_projections(total_macs: int, kind: str) -> dict:
    """Analytical conservative projections to representative embedded ARM/MCU targets.
    Assume effective sustained utilization efficiency of 25% on scalar/NEON fp32
    and 35% on int8 SIMD/NPU microkernels.
    1 MAC = 2 ops -> GFLOPs_req = 2 * total_macs / 1e9.
    """
    flops = 2.0 * float(total_macs)
    targets = {
        "cortex_a72_1t_fp32_rpi4": {"peak_gops": 6.0, "eff": 0.25, "desc": "ARM Cortex-A72 (1.5 GHz, 1T NEON fp32)"},
        "cortex_a76_1t_fp32_rpi5": {"peak_gops": 19.2, "eff": 0.25, "desc": "ARM Cortex-A76 (2.4 GHz, 1T NEON fp32)"},
        "cortex_a55_1t_int8_wearable": {"peak_gops": 14.4, "eff": 0.35, "desc": "ARM Cortex-A55 (1.8 GHz, 1T int8 dotprod)"},
        "cortex_m55_ethos_mcu_int8": {"peak_gops": 1.0, "eff": 0.35, "desc": "ARM Cortex-M55 / low-power MCU (400 MHz int8)"},
    }
    proj = {}
    for k, cfg in targets.items():
        eff_ops_per_sec = cfg["peak_gops"] * 1e9 * cfg["eff"]
        est_ms = (flops / eff_ops_per_sec) * 1000.0
        proj[k] = {
            "desc": cfg["desc"],
            "est_epoch_ms": round(est_ms, 2),
            "rt_speedup_30s": round(30000.0 / est_ms, 1),
            "feasible_30s_budget": bool(est_ms < 5000.0),
        }
    return proj


def main() -> None:
    t0 = time.monotonic()
    forecaster = build_sequence_head("CausalGRU", use_t2=True, use_t3=True).cpu().eval()
    f_ckpt = torch.load(P4_CKPTS / "isruc_cbramod_f0_T3_Bal32_Gated.pt", map_location="cpu", weights_only=False)
    forecaster.load_state_dict(f_ckpt["model"], strict=True)
    f_params = int(sum(p.numel() for p in forecaster.parameters()))

    configs = [
        ("sc_tiny", "tinysleepnet", 2, 100, R2_RES / "r2a_tinysleepnet_sleepedf" / "fold0_best.pt", 30, 200),
        ("isruc_tiny", "tinysleepnet", 6, 200, R2_RES / "r2c_isruc_s1_tinysleepnet" / "fold0_best.pt", 30, 200),
        ("sc_cbramod", "cbramod", 2, 100, R2_RES / "r2b_cbramod_pretrained_sleepedf" / "fold0_best.pt", 15, 60),
        ("isruc_cbramod", "cbramod", 6, 200, R2_RES / "r2c_isruc_s1_cbramod" / "fold0_best.pt", 15, 60),
    ]

    results = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_calls": 0,
        "platform": {
            "cpu": platform.processor(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "note": "Desktop/workstation Intel x86-64 reference; analytical ARM projections included.",
        },
        "forecaster_head_params": f_params,
        "persistent_runtime_state": PERSISTENT_STATE_BREAKDOWN,
        "models": {},
    }

    for name, kind, in_ch, fs_raw, ckpt_p, warmup, iters in configs:
        if kind == "tinysleepnet":
            bb = CausalTinySleepNet(in_ch=in_ch).cpu().eval()
        else:
            bb = CausalCBraModSleepNet(in_ch=in_ch).cpu().eval()
        _load_bb_ckpt(bb, ckpt_p)

        bb_total = int(sum(p.numel() for p in bb.parameters()))
        bb_train = int(sum(p.numel() for p in bb.parameters() if p.requires_grad))
        tot_params = bb_total + f_params

        macs_info = _measure_flops_and_macs(bb, forecaster, kind, in_ch)
        bench_1t = benchmark_pipeline_cpu(bb, forecaster, kind, in_ch, fs_raw, 1, warmup, iters)
        bench_4t = benchmark_pipeline_cpu(bb, forecaster, kind, in_ch, fs_raw, 4, warmup, iters)

        results["models"][name] = {
            "kind": kind,
            "in_ch": in_ch,
            "fs_raw_hz": fs_raw,
            "backbone_params_total": bb_total,
            "backbone_params_trainable": bb_train,
            "forecaster_params": f_params,
            "combined_params_total": tot_params,
            "static_weights_mb": {
                "backbone_fp32_mb": round(bb_total * 4 / (1024**2), 2),
                "combined_fp32_mb": round(tot_params * 4 / (1024**2), 2),
                "combined_fp16_mb": round(tot_params * 2 / (1024**2), 2),
                "combined_int8_est_mb": round(tot_params * 1 / (1024**2), 2),
            },
            "compute_cost": macs_info,
            "bench_1t": bench_1t,
            "bench_4t": bench_4t,
            "embedded_projections": _arm_projections(macs_info["total_macs"], kind),
        }
        m = results["models"][name]
        print(
            f"[{name:14s}] params={tot_params:,} | fp32={m['static_weights_mb']['combined_fp32_mb']}MB | "
            f"int8={m['static_weights_mb']['combined_int8_est_mb']}MB | "
            f"MACs={macs_info['total_mmacs']:.1f}M | "
            f"1T={bench_1t['total_e2e']['mean_ms']:.2f}ms (RT {bench_1t['rt_speedup_30s']:.0f}x) | "
            f"4T={bench_4t['total_e2e']['mean_ms']:.2f}ms (RT {bench_4t['rt_speedup_30s']:.0f}x)",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
