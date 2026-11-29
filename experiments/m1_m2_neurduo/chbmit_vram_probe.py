"""2-minute read-only CHB-MIT VRAM & throughput feasibility probe on RTX 4070 Laptop 8 GB.

Uses the exact 8 candidate fold0 train windows from ND-037/chb-resource-probe-disabled.json
via memmap on data/cache/chbmit-approx-v1.0/X.npy (0 val calls, 0 test calls, 0 checkpoints).
Tests:
  1. 15-ch FP32 (official ND-037 spec: readout_budget=90000, L=20, FIFO16, grad_accum=8)
  2. 15-ch BF16 AMP (readout_budget=90000, L=20, FIFO16, grad_accum=8)
  3. 2-ch  FP32 (ND-034 view2 T7/P8: readout_budget=12000, L=20, FIFO16, grad_accum=8)
  4. 2-ch  BF16 AMP (ND-034 view2 T7/P8: readout_budget=12000, L=20, FIFO16, grad_accum=8)
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
import torch.nn as nn

REPO = Path("/mnt/d/EEG/code/m1_memory_development")
sys.path.insert(0, str(REPO))

from eeg_fm.finetune.net_eegfm import Model, load_model_config
from eeg_fm.finetune.net_seq import SeqModel


CACHE_DIR = Path("/mnt/d/EEG/code/neurduo_reproduction/data/cache/chbmit-approx-v1.0")
PROBE_SPEC = Path("/mnt/d/EEG/code/neurduo_reproduction/results/ND-037/chb-resource-probe-disabled.json")
SMALL_CFG = Path("/mnt/d/EEG/code/m1_memory_development/configs/pretrain/small.json")
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/chbmit-vram-probe-r1")

FOLD0_TRAIN_WINDOWS = 2749
FOLD0_VAL_WINDOWS = 953


def load_8_windows(spec: dict):
    X_mm = np.load(CACHE_DIR / "X.npy", mmap_mode="r")
    y_arr = np.load(CACHE_DIR / "y.npy")
    windows = []
    for w in spec["selected_windows"]:
        s, e = int(w["global_row_start"]), int(w["global_row_stop_exclusive"])
        n_valid = e - s
        assert n_valid == int(w["n_valid"])
        x_buf = np.zeros((20, 15, 7680), dtype=np.float32)
        y_buf = np.full((20,), -100, dtype=np.int64)
        m_buf = np.zeros((20,), dtype=np.bool_)
        x_buf[:n_valid] = np.array(X_mm[s:e], dtype=np.float32)
        y_buf[:n_valid] = y_arr[s:e].astype(np.int64)
        m_buf[:n_valid] = True
        windows.append((x_buf, y_buf, m_buf, n_valid))
    return windows


def run_one_probe(tag: str, windows, channels, ch_indices, readout_budget: int, use_bf16: bool, device: torch.device):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cfg = load_model_config(pretrain_config=str(SMALL_CFG))
    cfg.memory_bank_size = 16
    params = SimpleNamespace(
        channels=list(channels),
        seg_sec=30,
        context_len=20,
        model_config=cfg,
        cont_normalize="sequence",
        use_pretrained_weights=False,
        foundation_dir="",
        num_of_classes=2,
        dropout=0.1,
        readout_budget=readout_budget,
        dataset="chbmit",
        task="seq2seq",
    )

    t_init0 = time.perf_counter()
    try:
        torch.manual_seed(1)
        model = SeqModel(Model(params), params).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
        crit = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)

        # 1 warmup optimizer step (8 micro-batches) + 2 timed optimizer steps (16 micro-batches)
        step_times = []
        losses = []
        for upd in range(3):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            upd_loss = 0.0
            for x_np, y_np, m_np, _ in windows:
                x_slice = x_np[:, ch_indices, :] if ch_indices is not None else x_np
                x = torch.from_numpy(x_slice).unsqueeze(0).to(device, non_blocking=False)
                y = torch.from_numpy(y_np).unsqueeze(0).to(device)
                m = torch.from_numpy(m_np).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(x, m)
                    loss = crit(logits.reshape(-1, 2), y.reshape(-1)) / 8.0
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Non-finite loss: {loss.item()}")
                loss.backward()
                upd_loss += float(loss.detach().cpu())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            losses.append(upd_loss)
            if upd >= 1:
                step_times.append(dt)

        peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
        mean_step_s = float(np.mean(step_times))
        # Fold0 has 2749 train windows -> 344 optimizer updates; val ~953 windows (~0.25x train forward cost)
        train_epoch_s = mean_step_s * (FOLD0_TRAIN_WINDOWS / 8.0)
        est_epoch_min = (train_epoch_s * 1.08) / 60.0
        est_10ep_hr = (est_epoch_min * 10.0) / 60.0

        res = dict(
            status="PASS",
            channels=len(channels),
            readout_budget=readout_budget,
            precision="BF16_AMP" if use_bf16 else "FP32",
            peak_allocated_mb=round(peak_alloc_mb, 1),
            peak_reserved_mb=round(peak_res_mb, 1),
            vram_total_mb=round(torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2), 1),
            sec_per_8win_update=round(mean_step_s, 3),
            sec_per_window=round(mean_step_s / 8.0, 4),
            est_fold0_epoch_min=round(est_epoch_min, 1),
            est_fold0_10ep_hours=round(est_10ep_hr, 2),
            losses=[round(v, 4) for v in losses],
            finite=True,
        )
        print(
            f"  [PASS] {tag:18s} | VRAM alloc={res['peak_allocated_mb']:6.1f} MB / res={res['peak_reserved_mb']:6.1f} MB (of {res['vram_total_mb']:.0f} MB) | "
            f"{res['sec_per_8win_update']:6.3f} s/upd ({res['sec_per_window']:.3f} s/win) | est fold0: {res['est_fold0_epoch_min']:5.1f} min/ep ({res['est_fold0_10ep_hours']:.2f} h / 10 ep)",
            flush=True,
        )
    except torch.cuda.OutOfMemoryError as exc:
        peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
        res = dict(
            status="OOM",
            channels=len(channels),
            readout_budget=readout_budget,
            precision="BF16_AMP" if use_bf16 else "FP32",
            peak_allocated_mb=round(peak_alloc_mb, 1),
            peak_reserved_mb=round(peak_res_mb, 1),
            error=str(exc)[:300],
        )
        print(f"  [OOM ] {tag:18s} | alloc={peak_alloc_mb:.1f} MB / res={peak_res_mb:.1f} MB | {str(exc)[:140]}", flush=True)
    except Exception as exc:
        res = dict(status="ERROR", error=repr(exc))
        print(f"  [ERR ] {tag:18s} | {exc!r}", flush=True)
    finally:
        for obj_name in ("model", "opt", "crit"):
            if obj_name in locals():
                del locals()[obj_name]
        gc.collect()
        torch.cuda.empty_cache()
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = json.loads(PROBE_SPEC.read_text(encoding="utf-8"))
    t0 = time.monotonic()
    windows = load_8_windows(spec)
    print(f"[CHB-MIT PROBE] loaded 8 real fold0 train windows via memmap in {time.monotonic()-t0:.2f}s", flush=True)

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(device)} ({torch.cuda.get_device_properties(device).total_memory/1024**2:.0f} MB)", flush=True)

    ch15 = spec["model_channels"]
    ch2 = ["T7", "P8"]
    idx2 = [2, 9]

    results = dict(
        gpu=torch.cuda.get_device_name(device),
        vram_total_mb=round(torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2), 1),
        fold0_train_windows=FOLD0_TRAIN_WINDOWS,
        fold0_val_windows=FOLD0_VAL_WINDOWS,
        probes={},
    )
    configs = [
        ("15ch_fp32_fifo16", ch15, None, 90000, False),
        ("15ch_bf16_fifo16", ch15, None, 90000, True),
        ("2ch_fp32_fifo16", ch2, idx2, 12000, False),
        ("2ch_bf16_fifo16", ch2, idx2, 12000, True),
    ]
    for tag, chs, idx, budget, bf16 in configs:
        results["probes"][tag] = run_one_probe(tag, windows, chs, idx, budget, bf16, device)

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.monotonic()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
