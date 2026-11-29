"""Phase 1A Step 2 (Gate 1A-2): ISRUC-S1 fold0 1-Ch & 2-Ch vs 6-Ch Active Sensing Gap.

Zero-leakage guardrail (test_calls = 0):
- Uses ONLY `build_isruc_s1_splits()` folds[0]["train"] (57 patients) and folds[0]["val"] (8 patients).
- NEVER accesses folds[0]["test"] or any other fold.
- Reuses identical CausalTinySleepNet recipe (epochs=25, bs=32, AdamW lr=1.2e-3, wd=1e-3, seed=100).
- Compares 1-Ch (C3-M2), 2-Ch (C3-M2 + F3-M2), and frozen 6-Ch on folds[0]["val"] under Probe 2B & CLC(0.20).
- Evaluates passive-entropy wake-up curves (tau_H sweep with hysteresis L_hold in {1, 2}) and Oracle switch ceiling.
- Benchmarks pure single-thread CPU latency (in_ch=1 vs in_ch=6) over 200 timed 30s epochs.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from common_m2_eval import causal_logit_center_logits, eval_probs, recording_spans, softmax_np
from eval_tta_and_cpu_bench import _run_2b_with_feat
from train_eval_isruc_s1 import ISRUCCache, build_isruc_s1_splits
from train_eval_tinysleepnet_sleepedf import CausalTinySleepNet


OUT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase1a")
RES_ROOT = R2_DIR / "results"
OUT_JSON = OUT_DIR / "isruc_channel_gap_results.json"


def seed_everything(seed: int = 100) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ISRUCSliceDataset(Dataset):
    """Non-overlapping 10-min (L=20) windows slicing specific channel indices of ISRUC-S1."""

    def __init__(self, cache: ISRUCCache, recs: list[dict], ch_idx: list[int], augment: bool = False) -> None:
        self.cache = cache
        self.ch_idx = ch_idx
        self.augment = augment
        self.windows: list[tuple[str, int, int]] = []
        for r in recs:
            N = int(r["n_epochs"])
            for s in range(0, N, 20):
                self.windows.append((r["rec_name"], s, min(20, N - s)))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        rec_name, start, n = self.windows[idx]
        x_arr, y_arr = self.cache.get(rec_name)
        real = np.array(x_arr[start : start + n][:, self.ch_idx, :], dtype=np.float32, copy=True)
        y_raw = y_arr[start : start + n].astype(np.int64)
        valid_y = (y_raw >= 0) & (y_raw <= 4)

        C = len(self.ch_idx)
        X = np.zeros((20, C, 3000), dtype=np.float32)
        y = np.full((20,), -100, dtype=np.int64)
        mask = np.zeros((20,), dtype=bool)
        y[:n] = np.where(valid_y, y_raw, -100)
        mask[:n] = valid_y

        real_100 = real.reshape(n, C, 3000, 2).mean(axis=-1)
        mu = real_100.mean(axis=-1, keepdims=True)
        sd = real_100.std(axis=-1, keepdims=True)
        real_100 = np.clip((real_100 - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
        if self.augment:
            real_100 = real_100 * np.random.uniform(0.9, 1.1, size=(n, C, 1)).astype(np.float32)
            if np.random.rand() < 0.5:
                real_100 = np.roll(real_100, int(np.random.randint(-150, 151)), axis=-1)
        X[:n] = real_100
        return X, y, mask, idx


@torch.no_grad()
def eval_val(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    probs_list, y_list = [], []
    for X, y, mask, _ in loader:
        X = X.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model(X)
        m_np = mask.numpy()
        if m_np.any():
            probs_list.append(softmax_np(z.float().cpu().numpy()[m_np]))
            y_list.append(y.numpy()[m_np])
    return eval_probs(np.concatenate(probs_list), np.concatenate(y_list))


def train_fold0_subset(
    cache: ISRUCCache,
    train_recs: list[dict],
    val_recs: list[dict],
    ch_idx: list[int],
    tag: str,
    device: torch.device,
) -> Path:
    ckpt_path = OUT_DIR / f"isruc_fold0_{tag}_best.pt"
    if ckpt_path.exists():
        print(f"  [ISRUC fold0 {tag}] Reusing {ckpt_path.name}", flush=True)
        return ckpt_path

    seed_everything(100)
    tr_ds = ISRUCSliceDataset(cache, train_recs, ch_idx, augment=True)
    va_ds = ISRUCSliceDataset(cache, val_recs, ch_idx, augment=False)
    tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    epochs = 25
    model = CausalTinySleepNet(in_ch=len(ch_idx), emb_dim=256, hidden_dim=128, num_classes=5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    total_steps = len(tr_dl) * epochs
    warmup_steps = min(len(tr_dl), 300)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_kappa, best_ep, best_state, best_vm = -1.0, 0, None, None
    t0 = time.monotonic()
    print(f"\n=== [ISRUC fold0 {tag} ch={ch_idx}] train_win={len(tr_ds)}, val_win={len(va_ds)} ===", flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for X, y, _, _ in tr_dl:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(X)
                loss = F.cross_entropy(logits.reshape(-1, 5), y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())

        vm = eval_val(model, va_dl, device)
        is_best = vm["kappa"] > best_kappa
        if is_best:
            best_kappa = vm["kappa"]
            best_ep = ep
            best_vm = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, 25) or is_best:
            mark = " *BEST*" if is_best else ""
            print(
                f"  ep {ep:02d}/25 | loss={loss_sum/len(tr_dl):.4f} | val MF1={vm['macro_f1']*100:6.2f}% | "
                f"k={vm['kappa']:.4f} | N1={vm['per_class']['N1']*100:5.2f}% | t={time.monotonic()-t0:.0f}s{mark}",
                flush=True,
            )

    torch.save(
        dict(
            fold=0,
            ch_idx=ch_idx,
            best_epoch=best_ep,
            best_val_metrics=best_vm,
            test_calls=0,
            model=best_state,
        ),
        ckpt_path,
    )
    return ckpt_path


@torch.no_grad()
def extract_val_full_nights(
    model: nn.Module,
    cache: ISRUCCache,
    val_recs: list[dict],
    ch_idx: list[int],
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    Z2B_list, Y_list, REC_list = [], [], []
    C = len(ch_idx)
    for r in val_recs:
        x_arr, y_arr = cache.get(r["rec_name"])
        N = int(r["n_epochs"])
        y_raw = y_arr[:N].astype(np.int64)
        valid = (y_raw >= 0) & (y_raw <= 4)

        h_chunks = []
        for i0 in range(0, N, 64):
            xb = np.array(x_arr[i0 : min(N, i0 + 64)][:, ch_idx, :], dtype=np.float32, copy=True)
            xb100 = xb.reshape(len(xb), C, 3000, 2).mean(axis=-1)
            mu = xb100.mean(axis=-1, keepdims=True)
            sd = xb100.std(axis=-1, keepdims=True)
            xb_in = np.clip((xb100 - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
            xt = torch.from_numpy(xb_in).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hb = model.encode(xt)[0]
            h_chunks.append(hb.float().cpu().numpy().astype(np.float32))
        H = np.concatenate(h_chunks, axis=0)
        Z2B, _ = _run_2b_with_feat(H, model, "tinysleepnet", device, use_amp=False)
        Z2B_list.append(Z2B[valid])
        Y_list.append(y_raw[valid])
        REC_list.append(np.array([r["rec_name"]] * int(valid.sum())))

    Z2B_all = np.concatenate(Z2B_list, axis=0)
    Y_all = np.concatenate(Y_list, axis=0)
    REC_all = np.concatenate(REC_list, axis=0)
    Z_clc = causal_logit_center_logits(Z2B_all, REC_all, beta=0.20)
    return dict(Z2B=Z2B_all, Z_clc=Z_clc, Y=Y_all, REC=REC_all)


def eval_passive_entropy_switch(
    P_1ch: np.ndarray,
    P_6ch: np.ndarray,
    Y: np.ndarray,
    REC: np.ndarray,
    tau_H_list: tuple[float, ...],
    l_hold_list: tuple[int, ...],
) -> list[dict]:
    """Causal active-sensing proxy: use 1-ch by default; wake up 6-ch for t+1 when H(p_1ch[t]) >= tau_H."""
    ent = -(P_1ch * np.log(np.clip(P_1ch, 1e-12, 1.0))).sum(axis=-1)
    spans = recording_spans(REC)
    rows = []
    for l_hold in l_hold_list:
        for tau_H in tau_H_list:
            use_6ch = np.zeros(len(Y), dtype=bool)
            for a, b in spans:
                rem = 0
                for t in range(b - a):
                    if rem > 0:
                        use_6ch[a + t] = True
                        rem -= 1
                    if ent[a + t] >= tau_H:
                        rem = max(rem, l_hold)
            P_mix = np.where(use_6ch[:, None], P_6ch, P_1ch)
            frac_6ch = float(use_6ch.mean())
            active_ch_ratio = (1.0 + 5.0 * frac_6ch) / 6.0
            m = eval_probs(P_mix, Y)
            rows.append(
                dict(
                    l_hold=l_hold,
                    tau_H=tau_H,
                    frac_6ch=frac_6ch,
                    active_ch_ratio=active_ch_ratio,
                    macro_f1=m["macro_f1"],
                    ce=m["ce"],
                    n1_f1=m["per_class"]["N1"],
                    rem_f1=m["per_class"]["REM"],
                )
            )
    return rows


def bench_cpu_1t(in_ch: int, n_warmup: int = 50, n_eval: int = 200) -> dict:
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    model = CausalTinySleepNet(in_ch=in_ch, emb_dim=256, hidden_dim=128, num_classes=5).eval()
    rng = np.random.default_rng(1)
    x_raw = rng.standard_normal((n_warmup + n_eval, in_ch, 6000), dtype=np.float32) * 30.0
    hist = np.zeros((20, 256), dtype=np.float32)
    times = []
    with torch.no_grad():
        for i in range(n_warmup + n_eval):
            t0 = time.perf_counter()
            x100 = x_raw[i].reshape(in_ch, 3000, 2).mean(axis=-1)
            mu = x100.mean(axis=-1, keepdims=True)
            sd = x100.std(axis=-1, keepdims=True)
            xin = np.clip((x100 - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
            h_t = model.encode(torch.from_numpy(xin).unsqueeze(0).unsqueeze(0))[0, 0].numpy()
            hist[:-1] = hist[1:]
            hist[-1] = h_t
            _ = model.context(torch.from_numpy(hist).unsqueeze(0))[0, -1].numpy()
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= n_warmup:
                times.append(dt)
    torch.set_num_threads(prev)
    arr = np.array(times)
    return dict(
        in_ch=in_ch,
        mean_ms=float(arr.mean()),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
    )


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    _, isruc_folds = build_isruc_s1_splits()
    f0 = isruc_folds[0]
    tr_subs = {r["subject"] for r in f0["train"]}
    va_subs = {r["subject"] for r in f0["val"]}
    te_subs = {r["subject"] for r in f0["test"]}
    assert tr_subs.isdisjoint(va_subs) and va_subs.isdisjoint(te_subs)

    cache = ISRUCCache()
    ck_1ch = train_fold0_subset(cache, f0["train"], f0["val"], [0], "1ch_c3", device)
    ck_2ch = train_fold0_subset(cache, f0["train"], f0["val"], [0, 2], "2ch_c3f3", device)
    ck_6ch = RES_ROOT / "r2c_isruc_s1_tinysleepnet" / "fold0_best.pt"

    extracted = {}
    for tag, ck_p, ch_idx in (
        ("1ch_C3", ck_1ch, [0]),
        ("2ch_C3F3", ck_2ch, [0, 2]),
        ("6ch_All", ck_6ch, [0, 1, 2, 3, 4, 5]),
    ):
        saved = torch.load(ck_p, map_location="cpu", weights_only=False)
        assert saved["test_calls"] == 0
        m = CausalTinySleepNet(in_ch=len(ch_idx), emb_dim=256, hidden_dim=128, num_classes=5).to(device)
        m.load_state_dict(saved["model"], strict=True)
        extracted[tag] = extract_val_full_nights(m, cache, f0["val"], ch_idx, device)
        del m
        torch.cuda.empty_cache()

    Y = extracted["6ch_All"]["Y"]
    REC = extracted["6ch_All"]["REC"]
    assert np.array_equal(Y, extracted["1ch_C3"]["Y"]) and np.array_equal(Y, extracted["2ch_C3F3"]["Y"])

    summary_table = {}
    for tag in ("1ch_C3", "2ch_C3F3", "6ch_All"):
        summary_table[tag] = dict(
            probe_2b=eval_probs(softmax_np(extracted[tag]["Z2B"]), Y),
            clc_020=eval_probs(softmax_np(extracted[tag]["Z_clc"]), Y),
        )

    gap_2b = (summary_table["6ch_All"]["probe_2b"]["macro_f1"] - summary_table["1ch_C3"]["probe_2b"]["macro_f1"]) * 100.0
    gap_clc = (summary_table["6ch_All"]["clc_020"]["macro_f1"] - summary_table["1ch_C3"]["clc_020"]["macro_f1"]) * 100.0
    gap_2ch_clc = (summary_table["6ch_All"]["clc_020"]["macro_f1"] - summary_table["2ch_C3F3"]["clc_020"]["macro_f1"]) * 100.0

    P_1ch_clc = softmax_np(extracted["1ch_C3"]["Z_clc"])
    P_6ch_clc = softmax_np(extracted["6ch_All"]["Z_clc"])
    # Oracle upper bound if switching to 6ch on exact epochs where 1ch is wrong & 6ch is right
    err_1 = P_1ch_clc.argmax(axis=-1) != Y
    cor_6 = P_6ch_clc.argmax(axis=-1) == Y
    oracle_sw = err_1 & cor_6
    P_oracle_sw = np.where(oracle_sw[:, None], P_6ch_clc, P_1ch_clc)
    oracle_metrics = eval_probs(P_oracle_sw, Y)

    # Also evaluate "random switch at 40% frac" as null sanity check
    rng = np.random.default_rng(20261118)
    rand_mask = rng.random(len(Y)) < 0.40
    P_rand40 = np.where(rand_mask[:, None], P_6ch_clc, P_1ch_clc)
    rand40_metrics = eval_probs(P_rand40, Y)

    switch_curves = eval_passive_entropy_switch(
        P_1ch_clc,
        P_6ch_clc,
        Y,
        REC,
        tau_H_list=(0.50, 0.70, 0.90, 1.10, 1.25),
        l_hold_list=(1, 2),
    )

    cpu_bench = dict(
        in_ch_1=bench_cpu_1t(1),
        in_ch_6=bench_cpu_1t(6),
    )

    decision = (
        "KEEP_CHANNEL_SENSING"
        if gap_clc >= 1.5
        else ("CHECK_COMPUTE_OR_ADAPT" if gap_clc >= 0.8 else "CUT_OR_PIVOT_COMPUTE")
    )

    print("\n=== [Gate 1A-2] ISRUC-S1 fold0 val (8 patients) ===", flush=True)
    for tag in ("1ch_C3", "2ch_C3F3", "6ch_All"):
        for st in ("probe_2b", "clc_020"):
            m = summary_table[tag][st]
            print(
                f"  {tag:9s} | {st:8s} | MF1={m['macro_f1']*100:6.2f}% | k={m['kappa']:.4f} | CE={m['ce']:.4f} | "
                f"N1={m['per_class']['N1']*100:5.2f}% | N3={m['per_class']['N3']*100:5.2f}% | REM={m['per_class']['REM']*100:5.2f}%",
                flush=True,
            )
    print(f"  Gap (6ch - 1ch): Probe2B={gap_2b:+.2f} pp, CLC={gap_clc:+.2f} pp | (6ch - 2ch CLC)={gap_2ch_clc:+.2f} pp", flush=True)
    print(
        f"  Oracle error-triggered 6ch switch: frac_6ch={oracle_sw.mean()*100:.1f}%, "
        f"MF1={oracle_metrics['macro_f1']*100:.2f}%, CE={oracle_metrics['ce']:.4f}",
        flush=True,
    )
    print(f"  Random 40% 6ch switch: MF1={rand40_metrics['macro_f1']*100:.2f}%, CE={rand40_metrics['ce']:.4f}", flush=True)
    print("  [Passive Entropy Switch (t+1 wake-up from H(p_1ch[t]) >= tau_H)]", flush=True)
    for r in switch_curves:
        print(
            f"    L={r['l_hold']} tau={r['tau_H']:.2f} -> frac6ch={r['frac_6ch']*100:5.1f}% "
            f"(actCh={r['active_ch_ratio']*100:5.1f}%) | MF1={r['macro_f1']*100:6.2f}% | CE={r['ce']:.4f}",
            flush=True,
        )
    print(
        f"  CPU 1T Latency: 1-ch={cpu_bench['in_ch_1']['mean_ms']:.2f} ms (p95={cpu_bench['in_ch_1']['p95_ms']:.2f}) vs "
        f"6-ch={cpu_bench['in_ch_6']['mean_ms']:.2f} ms (p95={cpu_bench['in_ch_6']['p95_ms']:.2f}) -> Decision={decision}",
        flush=True,
    )

    payload = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=0,
        fold=0,
        n_val_patients=len(va_subs),
        val_subjects=sorted(va_subs),
        n_val_epochs=int(len(Y)),
        summary_table=summary_table,
        gaps_pp=dict(probe_2b_6v1=gap_2b, clc_6v1=gap_clc, clc_6v2=gap_2ch_clc),
        oracle_switch=dict(frac_6ch=float(oracle_sw.mean()), metrics=oracle_metrics),
        random_40_switch=rand40_metrics,
        passive_entropy_switch=switch_curves,
        cpu_bench_1t=cpu_bench,
        decision=decision,
        elapsed_seconds=round(time.monotonic() - t0, 1),
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Gate 1A-2 DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
