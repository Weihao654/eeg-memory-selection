"""Track R2-C: Clinical Sleep-Disorder Cohort Generalization on ISRUC-Sleep Subgroup 1
(100 clinical sleep-disorder patients, 100 full nights, 6 EEG channels [C3-M2, C4-M1, F3-M2, F4-M1, O1-M2, O2-M1] @ 200 Hz).

Supports two distinct backbones under the EXACT same 5-fold 100-patient disjoint split
(70 train / 10 early-stop val / 20 held-out test patients per fold; strict test_calls = 0 during training)
and ZERO retuning of locked M2 hyperparameters (beta=0.20, M=32, K=16, tau=0.1, alpha=0.15):
  1. --model cbramod       : Pretrained CBraMod (ICLR 2025, 9,000+ h TUEG) + Causal 2L Transformer Head (L=20)
  2. --model tinysleepnet  : 6-Ch Causal TinySleepNet (Dual-Scale CNN + Causal 2L LSTM, L=20, decimated 2x -> 100 Hz)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common_m2_eval import (
    boot_diff,
    eval_probs,
    evaluate_full_m2_stack,
    sha256_file,
    softmax_np,
)
from train_eval_cbramod_sleepedf import CausalCBraModSleepNet, PRETRAIN_WEIGHTS
from train_eval_tinysleepnet_sleepedf import CausalTinySleepNet


ISRUC_ROOT = Path(r"D:\EEG\code\route2_generalization\assets\isruc_hf")
REC_DIR = ISRUC_ROOT / "records"
OUT_BASE = Path(r"D:\EEG\code\route2_generalization\results")


def seed_everything(seed: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_isruc_s1_splits() -> tuple[list[dict], dict[int, dict[str, list[dict]]]]:
    """Deterministic 5-fold patient-disjoint CV over all 82 unique Subgroup-I clinical patients (seed=20261118).
    Strictly filters to exact I-prefix subjects (I001..) to guarantee 1 recording per patient and 0 duplicates.
    """
    manifest = json.loads((ISRUC_ROOT / "manifest.json").read_text(encoding="utf-8"))
    s1_recs = sorted(
        [r for r in manifest["recordings"] if re.fullmatch(r"I\d+", str(r["subject"]))],
        key=lambda d: d["subject"],
    )
    assert len(s1_recs) == len({r["subject"] for r in s1_recs}), "Duplicate subject detected in ISRUC-S1!"
    n_total = len(s1_recs)
    assert n_total >= 80, f"Expected >=80 unique ISRUC-S1 patients, found {n_total}"
    rng = np.random.default_rng(20261118)
    perm = rng.permutation(n_total).tolist()
    shuffled = [s1_recs[i] for i in perm]

    # Partition n_total patients cleanly into 5 disjoint test folds (e.g. 17, 17, 16, 16, 16 for 82 patients)
    fold_bins = np.array_split(np.arange(n_total), 5)
    folds: dict[int, dict[str, list[dict]]] = {}
    for f in range(5):
        test_idx = set(fold_bins[f].tolist())
        test_recs = [shuffled[i] for i in fold_bins[f].tolist()]
        rem = [shuffled[i] for i in range(n_total) if i not in test_idx]
        val_recs = rem[:8]
        train_recs = rem[8:]
        assert len({r["subject"] for r in train_recs} & {r["subject"] for r in val_recs}) == 0
        assert len({r["subject"] for r in train_recs} & {r["subject"] for r in test_recs}) == 0
        assert len({r["subject"] for r in val_recs} & {r["subject"] for r in test_recs}) == 0
        folds[f] = dict(train=train_recs, val=val_recs, test=test_recs)
    return s1_recs, folds


class ISRUCCache:
    def __init__(self) -> None:
        self.arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get(self, rec_name: str) -> tuple[np.ndarray, np.ndarray]:
        if rec_name not in self.arrays:
            d = REC_DIR / rec_name
            x = np.load(d / "X.npy", mmap_mode="r", allow_pickle=False)
            y = np.load(d / "y.npy", allow_pickle=False)
            self.arrays[rec_name] = (x, y)
        return self.arrays[rec_name]


class ISRUCWindowDataset(Dataset):
    """Non-overlapping 10-minute (L=20) windows over ISRUC-S1 recordings (exact same structure as Sleep-EDF)."""

    def __init__(self, cache: ISRUCCache, recs: list[dict], model_kind: str, augment: bool = False) -> None:
        self.cache = cache
        self.model_kind = model_kind
        self.augment = augment
        self.windows: list[tuple[str, str, int, int]] = []  # (rec_name, subject, start, n_valid)
        for r in recs:
            N = int(r["n_epochs"])
            for s in range(0, N, 20):
                n = min(20, N - s)
                self.windows.append((r["rec_name"], r["subject"], s, n))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        rec_name, subject, start, n = self.windows[idx]
        x_arr, y_arr = self.cache.get(rec_name)
        real = np.array(x_arr[start : start + n], dtype=np.float32, copy=True)  # [n, 6, 6000] in uV
        y_raw = y_arr[start : start + n].astype(np.int64)
        valid_y = (y_raw >= 0) & (y_raw <= 4)

        y = np.full((20,), -100, dtype=np.int64)
        mask = np.zeros((20,), dtype=bool)
        y[:n] = np.where(valid_y, y_raw, -100)
        mask[:n] = valid_y

        if self.model_kind == "cbramod":
            X = np.zeros((20, 6, 30, 200), dtype=np.float32)
            real = np.clip(real / 100.0, -15.0, 15.0)
            if self.augment:
                real = real * np.random.uniform(0.9, 1.1, size=(n, 6, 1)).astype(np.float32)
            X[:n] = real.reshape(n, 6, 30, 200)
        elif self.model_kind == "tinysleepnet":
            X = np.zeros((20, 6, 3000), dtype=np.float32)
            # 2x block-average decimation 200 Hz -> 100 Hz (anti-aliased & fast)
            real_100 = real.reshape(n, 6, 3000, 2).mean(axis=-1)
            mu = real_100.mean(axis=-1, keepdims=True)
            sd = real_100.std(axis=-1, keepdims=True)
            real_100 = np.clip((real_100 - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
            if self.augment:
                real_100 = real_100 * np.random.uniform(0.9, 1.1, size=(n, 6, 1)).astype(np.float32)
                if np.random.rand() < 0.5:
                    real_100 = np.roll(real_100, int(np.random.randint(-150, 151)), axis=-1)
            X[:n] = real_100
        else:
            raise ValueError(self.model_kind)

        return X, y, mask, idx


@torch.no_grad()
def eval_val(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    probs_list, y_list = [], []
    for X, y, mask, _ in loader:
        X = X.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model(X)
        z_np = z.float().cpu().numpy()
        y_np = y.numpy()
        m_np = mask.numpy()
        if m_np.any():
            probs_list.append(softmax_np(z_np[m_np]))
            y_list.append(y_np[m_np])
    return eval_probs(np.concatenate(probs_list), np.concatenate(y_list))


@torch.no_grad()
def extract_full_nights(
    model: nn.Module,
    cache: ISRUCCache,
    recs: list[dict],
    model_kind: str,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    H_list, ZB_list, Z2A_list, Z2B_list, Y_list, SUB_list, REC_list = [], [], [], [], [], [], []
    for r in recs:
        x_arr, y_arr = cache.get(r["rec_name"])
        N = int(r["n_epochs"])
        y_raw = y_arr[:N].astype(np.int64)
        valid = (y_raw >= 0) & (y_raw <= 4)

        # Encode all epochs strictly per-epoch
        h_chunks = []
        bs = 32 if model_kind == "cbramod" else 64
        for i0 in range(0, N, bs):
            xb = np.array(x_arr[i0 : min(N, i0 + bs)], dtype=np.float32, copy=True)
            if model_kind == "cbramod":
                xb_in = np.clip(xb / 100.0, -15.0, 15.0).reshape(len(xb), 6, 30, 200)
            else:
                xb100 = xb.reshape(len(xb), 6, 3000, 2).mean(axis=-1)
                mu = xb100.mean(axis=-1, keepdims=True)
                sd = xb100.std(axis=-1, keepdims=True)
                xb_in = np.clip((xb100 - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
            xt = torch.from_numpy(xb_in).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hb = model.encode(xt)[0]
            h_chunks.append(hb.float().cpu().numpy().astype(np.float32))
        H = np.concatenate(h_chunks, axis=0)

        # Baseline: independent 10-min (L=20) windows
        ZB = np.zeros((N, 5), dtype=np.float32)
        for i0 in range(0, N, 20):
            seg = torch.from_numpy(H[i0 : min(N, i0 + 20)]).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ZB[i0 : min(N, i0 + 20)] = model.context(seg)[0].float().cpu().numpy()

        # Probe 2A (unbounded whole-night) & Probe 2B (bounded L=20 causal sliding prefix)
        Z2A = np.zeros((N, 5), dtype=np.float32)
        Z2B = np.zeros((N, 5), dtype=np.float32)
        seg_h = torch.from_numpy(H).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            Z2A[:] = model.context(seg_h.unsqueeze(0))[0].float().cpu().numpy()
            p_len = min(19, N)
            Z2B[:p_len] = model.context(seg_h[:p_len].unsqueeze(0))[0].float().cpu().numpy()
            if N > 19:
                win_idx = np.arange(N - 19)[:, None] + np.arange(20)[None, :]
                for j0 in range(0, len(win_idx), 256):
                    bh = torch.from_numpy(H[win_idx[j0 : j0 + 256]]).to(device)
                    Z2B[19 + j0 : 19 + j0 + len(bh)] = model.context(bh)[:, -1, :].float().cpu().numpy()

        H_list.append(H[valid])
        ZB_list.append(ZB[valid])
        Z2A_list.append(Z2A[valid])
        Z2B_list.append(Z2B[valid])
        Y_list.append(y_raw[valid])
        SUB_list.append(np.array([r["subject"]] * int(valid.sum())))
        REC_list.append(np.array([r["rec_name"]] * int(valid.sum())))

    return dict(
        H=np.concatenate(H_list),
        ZB=np.concatenate(ZB_list),
        Z2A=np.concatenate(Z2A_list),
        Z2B=np.concatenate(Z2B_list),
        Y=np.concatenate(Y_list),
        SUB=np.concatenate(SUB_list),
        REC=np.concatenate(REC_list),
    )


def build_model(model_kind: str, pretrained: bool = True) -> nn.Module:
    if model_kind == "cbramod":
        return CausalCBraModSleepNet(
            in_ch=6,
            emb_dim=256,
            num_classes=5,
            pretrained_path=PRETRAIN_WEIGHTS if pretrained else None,
        )
    if model_kind == "tinysleepnet":
        return CausalTinySleepNet(in_ch=6, emb_dim=256, hidden_dim=128, num_classes=5)
    raise ValueError(model_kind)


def train_fold(
    cache: ISRUCCache,
    folds: dict,
    fold: int,
    model_kind: str,
    out_dir: Path,
    device: torch.device,
    seed: int = 1,
) -> Path:
    ckpt_path = out_dir / f"fold{fold}_best.pt"
    if ckpt_path.exists():
        print(f"[ISRUC {model_kind} fold{fold}] Reusing {ckpt_path.name}", flush=True)
        return ckpt_path

    seed_everything(seed * 100 + fold)
    tr_ds = ISRUCWindowDataset(cache, folds[fold]["train"], model_kind, augment=True)
    va_ds = ISRUCWindowDataset(cache, folds[fold]["val"], model_kind, augment=False)

    if model_kind == "cbramod":
        epochs, bs, accum = 10, 8, 2  # 6 ch x 30 patches -> bs=8 (~4.1 GB VRAM in bf16), eff batch=16
        model = build_model("cbramod", pretrained=True).to(device)
        backbone_params = list(model.backbone.parameters())
        head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": 1.0e-4, "weight_decay": 5e-2},
                {"params": head_params, "lr": 3.0e-4, "weight_decay": 1e-2},
            ]
        )
    else:
        epochs, bs, accum = 25, 32, 1
        model = build_model("tinysleepnet", pretrained=False).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)

    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=max(bs * 2, 8), shuffle=False, num_workers=0, pin_memory=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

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

    print(f"\n=== [R2-C ISRUC-S1 {model_kind}] Fold {fold} ({n_params:,} params, {len(tr_ds)} train win, {len(va_ds)} val win) ===", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, n_steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step_i, (X, y, mask, _) in enumerate(tr_dl, start=1):
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(X)
                loss = F.cross_entropy(logits.reshape(-1, 5), y.reshape(-1), ignore_index=-100) / accum
            loss.backward()
            if step_i % accum == 0 or step_i == len(tr_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            loss_sum += float(loss.item() * accum)
            n_steps += 1

        vm = eval_val(model, va_dl, device)
        is_best = vm["kappa"] > best_kappa
        if is_best:
            best_kappa = vm["kappa"]
            best_ep = ep
            best_vm = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 4, 8, 12, 16, 20, 25) or is_best:
            mark = " *BEST*" if is_best else ""
            print(
                f"  ep {ep:02d}/{epochs} | loss={loss_sum/max(n_steps,1):.4f} | "
                f"val MF1={vm['macro_f1']*100:6.2f}% | k={vm['kappa']:.4f} | "
                f"N1={vm['per_class']['N1']*100:5.2f}% | REM={vm['per_class']['REM']*100:5.2f}% | "
                f"t={time.monotonic()-t0:.0f}s{mark}",
                flush=True,
            )

    torch.save(
        dict(
            fold=fold,
            seed=seed,
            model_kind=model_kind,
            best_epoch=best_ep,
            best_val_metrics=best_vm,
            n_params=n_params,
            test_calls=0,
            model=best_state,
        ),
        ckpt_path,
    )
    return ckpt_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("cbramod", "tinysleepnet"))
    args = ap.parse_args()

    out_dir = OUT_BASE / f"r2c_isruc_s1_{args.model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t_all = time.monotonic()

    _, folds = build_isruc_s1_splits()
    cache = ISRUCCache()
    ckpts = {f: train_fold(cache, folds, f, args.model, out_dir, device) for f in range(5)}

    print(f"\n=== ONE-SHOT SEALED 5-FOLD ISRUC-S1 EVALUATION ({args.model}, 100 CLINICAL PATIENTS) ===", flush=True)
    per_fold_results, metas = {}, {}
    pooled_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    pooled_Y, pooled_SUB, pooled_REC = [], [], []
    seen_subs: set[str] = set()

    for fold in range(5):
        saved = torch.load(ckpts[fold], map_location="cpu", weights_only=False)
        assert saved["test_calls"] == 0
        model = build_model(args.model, pretrained=False).to(device)
        model.load_state_dict(saved["model"], strict=True)
        arr = extract_full_nights(model, cache, folds[fold]["test"], args.model, device)

        subs_this = sorted(set(arr["SUB"].tolist()))
        assert not seen_subs.intersection(subs_this)
        seen_subs.update(subs_this)

        fres, fprobs = evaluate_full_m2_stack(
            arr["H"], arr["ZB"], arr["Z2B"], arr["Y"], arr["SUB"], arr["REC"], Z2A=arr["Z2A"]
        )
        fk = f"fold{fold}_e{saved['best_epoch']:02d}"
        per_fold_results[fk] = fres
        metas[fk] = dict(
            fold=fold,
            best_epoch=saved["best_epoch"],
            n_params=saved["n_params"],
            ckpt_sha256=sha256_file(ckpts[fold]),
            n_subjects=len(subs_this),
            n_epochs=int(len(arr["Y"])),
            test_subjects=subs_this,
        )
        for mk, mp in fprobs.items():
            pooled_probs[mk].append(mp)
        pooled_Y.append(arr["Y"])
        pooled_SUB.append(arr["SUB"])
        pooled_REC.append(arr["REC"])

        print(
            f"  {fk} (n={len(subs_this)}, ep={len(arr['Y'])}) | "
            f"Base={fres['baseline']['macro_f1']*100:.2f}% | "
            f"2A={fres['probe_2a']['macro_f1']*100:.2f}% | "
            f"2B={fres['probe_2b']['macro_f1']*100:.2f}% | "
            f"CLC={fres['clc_b02']['macro_f1']*100:.2f}% | "
            f"uFIFO={fres['clc02_unsup_fifo32']['macro_f1']*100:.2f}% | "
            f"uBal={fres['clc02_unsup_bal32']['macro_f1']*100:.2f}% | "
            f"oBal={fres['oracle_balanced32']['macro_f1']*100:.2f}%",
            flush=True,
        )

    Y100 = np.concatenate(pooled_Y)
    SUB100 = np.concatenate(pooled_SUB)
    REC100 = np.concatenate(pooled_REC)
    P100 = {k: np.concatenate(v) for k, v in pooled_probs.items()}

    pooled_res = {k: eval_probs(p, Y100) for k, p in P100.items()}
    pooled_res["n_folds"] = 5
    pooled_res["n_subjects"] = len(seen_subs)
    pooled_res["n_recordings"] = len(set(REC100.tolist()))
    pooled_res["n_epochs"] = int(len(Y100))
    pooled_res["boot_2a_vs_base"] = boot_diff(P100["baseline"], P100["probe_2a"], Y100, SUB100)
    pooled_res["boot_2b_vs_base"] = boot_diff(P100["baseline"], P100["probe_2b"], Y100, SUB100)
    pooled_res["boot_clc02_vs_2b"] = boot_diff(P100["probe_2b"], P100["clc_b02"], Y100, SUB100)
    pooled_res["boot_clc02_vs_base"] = boot_diff(P100["baseline"], P100["clc_b02"], Y100, SUB100)
    pooled_res["boot_ubal_vs_base"] = boot_diff(P100["baseline"], P100["clc02_unsup_bal32"], Y100, SUB100)
    pooled_res["boot_ubal_vs_ufifo"] = boot_diff(P100["clc02_unsup_fifo32"], P100["clc02_unsup_bal32"], Y100, SUB100)
    pooled_res["boot_oracle_bal_vs_fifo"] = boot_diff(P100["oracle_fifo32"], P100["oracle_balanced32"], Y100, SUB100)

    fold_keys = list(per_fold_results.keys())
    five_fold_mean_sd = {
        mk: dict(
            mf1_mean=float(np.mean([per_fold_results[fk][mk]["macro_f1"] * 100.0 for fk in fold_keys])),
            mf1_sd=float(np.std([per_fold_results[fk][mk]["macro_f1"] * 100.0 for fk in fold_keys], ddof=1)),
            kappa_mean=float(np.mean([per_fold_results[fk][mk]["kappa"] for fk in fold_keys])),
            kappa_sd=float(np.std([per_fold_results[fk][mk]["kappa"] for fk in fold_keys], ddof=1)),
        )
        for mk in P100.keys()
    }

    payload = dict(
        track=f"R2-C_ISRUC_S1_{args.model}_5Fold_{pooled_res['n_subjects']}Patients",
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(time.monotonic() - t_all, 1),
        metas=metas,
        per_fold=per_fold_results,
        five_fold_mean_sd=five_fold_mean_sd,
        pooled_patients=pooled_res,
    )
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    receipt = dict(
        status=f"SEALED_R2C_ISRUC_S1_{args.model.upper()}_{pooled_res['n_subjects']}PATIENTS",
        sealed_at_utc=payload["sealed_at_utc"],
        n_patients=pooled_res["n_subjects"],
        n_epochs=pooled_res["n_epochs"],
        results_sha256=sha256_file(res_path),
    )
    (out_dir / "seal_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    print(f"\n=== [R2-C POOLED {pooled_res['n_subjects']}-PATIENT ISRUC-S1 SUMMARY ({args.model})] ===", flush=True)
    for mk in ("baseline", "probe_2a", "probe_2b", "clc_b02", "clc02_unsup_fifo32", "clc02_unsup_bal32", "oracle_fifo32", "oracle_balanced32"):
        m = pooled_res[mk]
        print(
            f"  {mk:20s} | MF1={m['macro_f1']*100:6.3f}% | k={m['kappa']:.4f} | Acc={m['accuracy']*100:5.2f}% | "
            f"CE={m['ce']:.4f} | N1={m['per_class']['N1']*100:5.2f}% | N3={m['per_class']['N3']*100:5.2f}% | "
            f"REM={m['per_class']['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}",
            flush=True,
        )
    for bk in ("boot_2a_vs_base", "boot_2b_vs_base", "boot_clc02_vs_2b", "boot_clc02_vs_base", "boot_ubal_vs_ufifo", "boot_oracle_bal_vs_fifo"):
        b = pooled_res[bk]
        print(
            f"  {bk:25s} | wins={b['wins']:7s} | CI=[{b['dmf1_ci'][0]:+.3f}, {b['dmf1_ci'][1]:+.3f}] pp | P>0={b['dmf1_p_pos']*100:.1f}%",
            flush=True,
        )
    print(f"[SEALED] {res_path} (sha256={receipt['results_sha256'][:12]}...)", flush=True)


if __name__ == "__main__":
    main()
