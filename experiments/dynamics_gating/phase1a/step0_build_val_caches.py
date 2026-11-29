"""Phase 1A Step 0: Build strict zero-leakage (test_calls = 0) fold0 + fold1
validation & training reference caches for Gate 1A diagnostics.

Strict leakage guardrails:
- Reads ONLY fold0 and fold1 `train` and `val` splits from Sleep-EDF-SC and ISRUC-S1.
- NEVER accesses any fold's `test` split and NEVER accesses Sleep-EDF-ST.
- Computes causal raw-EEG spectral features (relative SWA, absolute SWA, high-freq ratio)
  prior to any per-epoch z-scoring so amplitude information is preserved alongside relative power.
- Computes train-only reference statistics (mu_train, M_train [5x5], pi_train) on each fold's
  `train` split separately so fold0 and fold1 remain cleanly separated during evaluation.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy.signal import welch
import torch
from torch.utils.data import DataLoader

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from common_m2_eval import softmax_np
from eval_tta_and_cpu_bench import _run_2b_with_feat
from train_eval_cbramod_sleepedf import CBraModWindowDataset, CausalCBraModSleepNet, SleepEDFCache200Hz
from train_eval_isruc_s1 import ISRUCCache, ISRUCWindowDataset, build_isruc_s1_splits
from train_eval_tinysleepnet_sleepedf import CausalTinySleepNet, SleepEDFCache, WindowDataset


RES_ROOT = R2_DIR / "results"
OUT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase1a")
CACHE_DIR = OUT_DIR / "caches"


def compute_spectral_features(sig: np.ndarray, fs: float, nperseg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal per-epoch spectral power features from raw un-normalized EEG [N, ..., T].

    If sig is 3D [N, C_sel, T], averages PSD across selected channels before log ratios.
    Returns (swa_rel, swa_abs, hf_rel), each shape [N] float32.
    """
    freqs, psd = welch(sig.astype(np.float64, copy=False), fs=fs, nperseg=nperseg, axis=-1)
    if psd.ndim == 3:
        psd = psd.mean(axis=1)
    df = freqs[1] - freqs[0]
    m_delta = (freqs >= 0.5) & (freqs <= 4.0)
    m_total = (freqs >= 0.5) & (freqs <= 30.0)
    m_hf = (freqs >= 8.0) & (freqs <= 30.0)

    p_delta = psd[:, m_delta].sum(axis=-1) * df
    p_total = psd[:, m_total].sum(axis=-1) * df
    p_hf = psd[:, m_hf].sum(axis=-1) * df

    swa_rel = np.log((p_delta + 1e-12) / (p_total + 1e-12)).astype(np.float32)
    swa_abs = np.log(p_delta + 1e-12).astype(np.float32)
    hf_rel = np.log((p_hf + 1e-12) / (p_total + 1e-12)).astype(np.float32)
    return swa_rel, swa_abs, hf_rel


def compute_train_ref_stats(Z: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
    """Compute mu_train [5], M_train [5, 5], pi_train [5] on training logits & labels."""
    Z64 = Z.astype(np.float64, copy=False)
    mu_train = Z64.mean(axis=0)
    M_train = np.zeros((5, 5), dtype=np.float64)
    counts = np.bincount(Y, minlength=5).astype(np.float64)
    pi_train = counts / max(counts.sum(), 1.0)
    for c in range(5):
        m = Y == c
        if m.any():
            M_train[c] = Z64[m].mean(axis=0)
        else:
            M_train[c] = mu_train
    return dict(
        mu_train=mu_train.astype(np.float32),
        M_train=M_train.astype(np.float32),
        pi_train=pi_train.astype(np.float32),
    )


def assert_sc_split_disjoint(cache: SleepEDFCache, fold: int) -> tuple[list[str], list[str]]:
    def _subs(split: str) -> set[str]:
        return {cache.windows[wid]["subject"] for wid in cache.fold_refs[str(fold)][split]}

    tr = _subs("train")
    va = _subs("val")
    te = _subs("test")
    assert tr.isdisjoint(va), f"SC fold{fold} train/val overlap!"
    assert va.isdisjoint(te), f"SC fold{fold} val/test overlap!"
    assert tr.isdisjoint(te), f"SC fold{fold} train/test overlap!"
    return sorted(tr), sorted(va)


@torch.no_grad()
def extract_sc_full_split(
    model: torch.nn.Module,
    cache,
    fold: int,
    split: str,
    kind: str,
    device: torch.device,
    compute_spec: bool,
) -> dict[str, np.ndarray]:
    """Extract aligned full-night (H, ZB, Z2B, Y, SUB, REC, ORIG_IDX, optional spectral) for Sleep-EDF-SC."""
    assert split in ("train", "val"), f"Refusing forbidden split {split!r}"
    model.eval()
    if kind == "tinysleepnet":
        ds = WindowDataset(cache, fold, split, augment=False)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
        use_amp_2b = False
    else:
        ds = CBraModWindowDataset(cache, fold, split, augment=False)
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
        use_amp_2b = True

    records = defaultdict(list)
    rec_cache_dir: dict[str, str] = {}
    for X, y, mask, wids in dl:
        X = X.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_win = model.encode(X)
            z_base = model.context(h_win)
        h_cpu = h_win.float().cpu().numpy().astype(np.float32)
        zb_cpu = z_base.float().cpu().numpy().astype(np.float32)
        y_np = y.numpy()
        m_np = mask.numpy()
        for b, wid in enumerate(wids.tolist()):
            w = cache.windows[wid]
            rec_cache_dir[w["recording"]] = w["cache_directory"]
            start = int(w["cache_row_start"])
            for pos in range(20):
                if m_np[b, pos]:
                    records[w["recording"]].append(
                        (
                            int(w["orig_epoch_idx"][pos]),
                            start + pos,
                            h_cpu[b, pos],
                            zb_cpu[b, pos],
                            int(y_np[b, pos]),
                            w["subject"],
                        )
                    )

    H_list, ZB_list, Z2B_list, Y_list, SUB_list, REC_list, ORIG_list = [], [], [], [], [], [], []
    SWA_REL_list, SWA_ABS_list, HF_REL_list = [], [], []

    for rec_id in sorted(records):
        rows = sorted(records[rec_id], key=lambda r: r[0])
        orig = np.array([r[0] for r in rows], dtype=np.int64)
        row_idx = np.array([r[1] for r in rows], dtype=np.int64)
        H = np.stack([r[2] for r in rows], axis=0)
        ZB = np.stack([r[3] for r in rows], axis=0)
        Y = np.array([r[4] for r in rows], dtype=np.int64)
        SUB = np.array([r[5] for r in rows])
        REC = np.array([rec_id] * len(rows))

        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2B = np.zeros((len(rows), 5), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            z2b_seg, _ = _run_2b_with_feat(H[s:e], model, kind, device, use_amp_2b)
            Z2B[s:e] = z2b_seg

        H_list.append(H)
        ZB_list.append(ZB)
        Z2B_list.append(Z2B)
        Y_list.append(Y)
        SUB_list.append(SUB)
        REC_list.append(REC)
        ORIG_list.append(orig)

        if compute_spec:
            x_raw, _ = cache.get_rec(rec_id, rec_cache_dir[rec_id])
            # Channel 0 is Fpz-Cz @ 100 Hz in uV
            sig = np.array(x_raw[row_idx, 0, :], dtype=np.float32, copy=True)
            swa_rel, swa_abs, hf_rel = compute_spectral_features(sig, fs=100.0, nperseg=400)
            SWA_REL_list.append(swa_rel)
            SWA_ABS_list.append(swa_abs)
            HF_REL_list.append(hf_rel)

    out = dict(
        H=np.concatenate(H_list, axis=0),
        ZB=np.concatenate(ZB_list, axis=0),
        Z2B=np.concatenate(Z2B_list, axis=0),
        Y=np.concatenate(Y_list, axis=0),
        SUB=np.concatenate(SUB_list, axis=0),
        REC=np.concatenate(REC_list, axis=0),
        ORIG_IDX=np.concatenate(ORIG_list, axis=0),
    )
    if compute_spec:
        out["SWA_REL"] = np.concatenate(SWA_REL_list, axis=0)
        out["SWA_ABS"] = np.concatenate(SWA_ABS_list, axis=0)
        out["HF_REL"] = np.concatenate(HF_REL_list, axis=0)
    return out


@torch.no_grad()
def extract_sc_cbramod_train_refs(
    model: CausalCBraModSleepNet,
    cache: SleepEDFCache200Hz,
    fold: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Fast 1-pass window logits on Sleep-EDF-SC train split for CBraMod mu_train / M_train / pi_train."""
    model.eval()
    ds = CBraModWindowDataset(cache, fold, "train", augment=False)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    z_list, y_list = [], []
    for X, y, mask, _ in dl:
        X = X.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model(X)
        m_np = mask.numpy()
        z_list.append(z.float().cpu().numpy()[m_np])
        y_list.append(y.numpy()[m_np])
    return compute_train_ref_stats(np.concatenate(z_list, axis=0), np.concatenate(y_list, axis=0))


@torch.no_grad()
def extract_isruc_full_split(
    model: torch.nn.Module,
    cache: ISRUCCache,
    recs: list[dict],
    model_kind: str,
    device: torch.device,
    compute_spec: bool,
) -> dict[str, np.ndarray]:
    """Extract aligned full-night (H, ZB, Z2B, Y, SUB, REC, ORIG_IDX, optional spectral) for ISRUC-S1."""
    model.eval()
    H_list, ZB_list, Z2B_list, Y_list, SUB_list, REC_list, ORIG_list = [], [], [], [], [], [], []
    SWA_REL_list, SWA_ABS_list, HF_REL_list = [], [], []
    use_amp_2b = model_kind == "cbramod"
    bs = 24 if model_kind == "cbramod" else 64

    for r in recs:
        x_arr, y_arr = cache.get(r["rec_name"])
        N = int(r["n_epochs"])
        y_raw = y_arr[:N].astype(np.int64)
        valid = (y_raw >= 0) & (y_raw <= 4)

        h_chunks = []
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

        ZB = np.zeros((N, 5), dtype=np.float32)
        for i0 in range(0, N, 20):
            seg = torch.from_numpy(H[i0 : min(N, i0 + 20)]).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ZB[i0 : min(N, i0 + 20)] = model.context(seg)[0].float().cpu().numpy()

        Z2B, _ = _run_2b_with_feat(H, model, model_kind, device, use_amp_2b)
        v_idx = np.flatnonzero(valid).astype(np.int64)

        H_list.append(H[valid])
        ZB_list.append(ZB[valid])
        Z2B_list.append(Z2B[valid])
        Y_list.append(y_raw[valid])
        SUB_list.append(np.array([r["subject"]] * int(valid.sum())))
        REC_list.append(np.array([r["rec_name"]] * int(valid.sum())))
        ORIG_list.append(v_idx)

        if compute_spec:
            # Channels 2 (F3-M2) and 3 (F4-M1) @ 200 Hz in uV
            sig_f = np.array(x_arr[:N][valid][:, [2, 3], :], dtype=np.float32, copy=True)
            swa_rel, swa_abs, hf_rel = compute_spectral_features(sig_f, fs=200.0, nperseg=800)
            SWA_REL_list.append(swa_rel)
            SWA_ABS_list.append(swa_abs)
            HF_REL_list.append(hf_rel)

    out = dict(
        H=np.concatenate(H_list, axis=0),
        ZB=np.concatenate(ZB_list, axis=0),
        Z2B=np.concatenate(Z2B_list, axis=0),
        Y=np.concatenate(Y_list, axis=0),
        SUB=np.concatenate(SUB_list, axis=0),
        REC=np.concatenate(REC_list, axis=0),
        ORIG_IDX=np.concatenate(ORIG_list, axis=0),
    )
    if compute_spec:
        out["SWA_REL"] = np.concatenate(SWA_REL_list, axis=0)
        out["SWA_ABS"] = np.concatenate(SWA_ABS_list, axis=0)
        out["HF_REL"] = np.concatenate(HF_REL_list, axis=0)
    return out


@torch.no_grad()
def extract_isruc_cbramod_train_refs(
    model: CausalCBraModSleepNet,
    cache: ISRUCCache,
    train_recs: list[dict],
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Fast 1-pass window logits on ISRUC train split for CBraMod mu_train / M_train / pi_train."""
    model.eval()
    ds = ISRUCWindowDataset(cache, train_recs, "cbramod", augment=False)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    z_list, y_list = [], []
    for X, y, mask, _ in dl:
        X = X.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model(X)
        m_np = mask.numpy()
        z_list.append(z.float().cpu().numpy()[m_np])
        y_list.append(y.numpy()[m_np])
    return compute_train_ref_stats(np.concatenate(z_list, axis=0), np.concatenate(y_list, axis=0))


def summarize_low_n3(Y: np.ndarray, REC: np.ndarray) -> tuple[int, int, list[tuple[str, float]]]:
    recs = sorted(set(REC.tolist()))
    low5 = []
    for r in recs:
        m = REC == r
        pct = 100.0 * float(np.mean(Y[m] == 3))
        if pct < 5.0:
            low5.append((r, round(pct, 2)))
    return len(recs), len(low5), low5


def main() -> None:
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Step 0] Device={device}, building strictly zero-leakage fold0+fold1 caches...", flush=True)

    manifest: dict = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=0,
        sleepedf_st_touched=False,
        folds=[0, 1],
        caches={},
    )

    # ------------------------------------------------------------------
    # 1. Sleep-EDF-SC (TinySleepNet -> full train+val; CBraMod -> full val + train refs)
    # ------------------------------------------------------------------
    sc_cache = SleepEDFCache()
    sc_cache_200 = SleepEDFCache200Hz()

    for fold in (0, 1):
        tr_subs, va_subs = assert_sc_split_disjoint(sc_cache, fold)

        # 1a. TinySleepNet Sleep-EDF-SC
        ckpt_path = RES_ROOT / "r2a_tinysleepnet_sleepedf" / f"fold{fold}_best.pt"
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert saved["test_calls"] == 0
        m_tiny = CausalTinySleepNet().to(device)
        m_tiny.load_state_dict(saved["model"], strict=True)

        tr_arr = extract_sc_full_split(m_tiny, sc_cache, fold, "train", "tinysleepnet", device, compute_spec=True)
        va_arr = extract_sc_full_split(m_tiny, sc_cache, fold, "val", "tinysleepnet", device, compute_spec=True)
        refs = compute_train_ref_stats(tr_arr["Z2B"], tr_arr["Y"])
        n_recs, n_low5, low5_list = summarize_low_n3(va_arr["Y"], va_arr["REC"])

        out_p = CACHE_DIR / f"sc_tiny_f{fold}.npz"
        np.savez(
            out_p,
            val_H=va_arr["H"],
            val_ZB=va_arr["ZB"],
            val_Z2B=va_arr["Z2B"],
            val_Y=va_arr["Y"],
            val_SUB=va_arr["SUB"],
            val_REC=va_arr["REC"],
            val_ORIG_IDX=va_arr["ORIG_IDX"],
            val_SWA_REL=va_arr["SWA_REL"],
            val_SWA_ABS=va_arr["SWA_ABS"],
            val_HF_REL=va_arr["HF_REL"],
            tr_H=tr_arr["H"],
            tr_Z2B=tr_arr["Z2B"],
            tr_Y=tr_arr["Y"],
            tr_SUB=tr_arr["SUB"],
            tr_REC=tr_arr["REC"],
            tr_ORIG_IDX=tr_arr["ORIG_IDX"],
            tr_SWA_REL=tr_arr["SWA_REL"],
            tr_SWA_ABS=tr_arr["SWA_ABS"],
            tr_HF_REL=tr_arr["HF_REL"],
            mu_train=refs["mu_train"],
            M_train=refs["M_train"],
            pi_train=refs["pi_train"],
        )
        manifest["caches"][f"sc_tiny_f{fold}"] = dict(
            path=str(out_p),
            n_train_subs=len(tr_subs),
            n_val_subs=len(va_subs),
            val_subs=va_subs,
            n_val_recs=n_recs,
            n_val_epochs=int(len(va_arr["Y"])),
            n_low5_val_recs=n_low5,
            low5_val_recs=low5_list,
        )
        print(
            f"  [SC Tiny f{fold}] val_subs={len(va_subs)}, recs={n_recs} (N3<5%: {n_low5}), "
            f"val_ep={len(va_arr['Y'])}, tr_ep={len(tr_arr['Y'])}, t={time.monotonic()-t0:.1f}s",
            flush=True,
        )
        del m_tiny
        torch.cuda.empty_cache()

        # 1b. CBraMod Sleep-EDF-SC (save val spectral too, plus train refs)
        ckpt_cb = RES_ROOT / "r2b_cbramod_pretrained_sleepedf" / f"fold{fold}_best.pt"
        saved_cb = torch.load(ckpt_cb, map_location="cpu", weights_only=False)
        assert saved_cb["test_calls"] == 0
        m_cb = CausalCBraModSleepNet(in_ch=2, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
        m_cb.load_state_dict(saved_cb["model"], strict=True)

        va_cb = extract_sc_full_split(m_cb, sc_cache_200, fold, "val", "cbramod", device, compute_spec=False)
        refs_cb = extract_sc_cbramod_train_refs(m_cb, sc_cache_200, fold, device)
        assert np.array_equal(va_cb["Y"], va_arr["Y"]) and np.array_equal(va_cb["REC"], va_arr["REC"])

        out_cb = CACHE_DIR / f"sc_cbramod_f{fold}.npz"
        np.savez(
            out_cb,
            val_H=va_cb["H"],
            val_ZB=va_cb["ZB"],
            val_Z2B=va_cb["Z2B"],
            val_Y=va_cb["Y"],
            val_SUB=va_cb["SUB"],
            val_REC=va_cb["REC"],
            val_ORIG_IDX=va_cb["ORIG_IDX"],
            val_SWA_REL=va_arr["SWA_REL"],
            val_SWA_ABS=va_arr["SWA_ABS"],
            val_HF_REL=va_arr["HF_REL"],
            mu_train=refs_cb["mu_train"],
            M_train=refs_cb["M_train"],
            pi_train=refs_cb["pi_train"],
        )
        manifest["caches"][f"sc_cbramod_f{fold}"] = dict(
            path=str(out_cb),
            n_val_subs=len(va_subs),
            n_val_recs=n_recs,
            n_val_epochs=int(len(va_cb["Y"])),
        )
        print(
            f"  [SC CBraMod f{fold}] val_ep={len(va_cb['Y'])}, mu_train={np.round(refs_cb['mu_train'], 2).tolist()}, t={time.monotonic()-t0:.1f}s",
            flush=True,
        )
        del m_cb
        torch.cuda.empty_cache()

    # Drop large raw SC memory maps before loading ISRUC
    sc_cache.arrays.clear()
    sc_cache_200.arrays.clear()

    # ------------------------------------------------------------------
    # 2. ISRUC-S1 (82 unique clinical patients, fold0 + fold1 val = 16 disjoint patients)
    # ------------------------------------------------------------------
    _, isruc_folds = build_isruc_s1_splits()
    isruc_cache = ISRUCCache()
    seen_isruc_val_subs: set[str] = set()

    for fold in (0, 1):
        tr_recs = isruc_folds[fold]["train"]
        va_recs = isruc_folds[fold]["val"]
        te_recs = isruc_folds[fold]["test"]
        tr_subs = {r["subject"] for r in tr_recs}
        va_subs = {r["subject"] for r in va_recs}
        te_subs = {r["subject"] for r in te_recs}
        assert tr_subs.isdisjoint(va_subs) and va_subs.isdisjoint(te_subs) and tr_subs.isdisjoint(te_subs)
        assert not seen_isruc_val_subs.intersection(va_subs), "ISRUC val overlap between fold0 and fold1!"
        seen_isruc_val_subs.update(va_subs)

        # 2a. TinySleepNet ISRUC-S1 (6-ch)
        ckpt_it = RES_ROOT / "r2c_isruc_s1_tinysleepnet" / f"fold{fold}_best.pt"
        saved_it = torch.load(ckpt_it, map_location="cpu", weights_only=False)
        assert saved_it["test_calls"] == 0
        m_it = CausalTinySleepNet(in_ch=6, emb_dim=256, hidden_dim=128, num_classes=5).to(device)
        m_it.load_state_dict(saved_it["model"], strict=True)

        tr_it = extract_isruc_full_split(m_it, isruc_cache, tr_recs, "tinysleepnet", device, compute_spec=True)
        va_it = extract_isruc_full_split(m_it, isruc_cache, va_recs, "tinysleepnet", device, compute_spec=True)
        refs_it = compute_train_ref_stats(tr_it["Z2B"], tr_it["Y"])
        n_recs_i, n_low5_i, low5_i = summarize_low_n3(va_it["Y"], va_it["REC"])

        out_it = CACHE_DIR / f"isruc_tiny_f{fold}.npz"
        np.savez(
            out_it,
            val_H=va_it["H"],
            val_ZB=va_it["ZB"],
            val_Z2B=va_it["Z2B"],
            val_Y=va_it["Y"],
            val_SUB=va_it["SUB"],
            val_REC=va_it["REC"],
            val_ORIG_IDX=va_it["ORIG_IDX"],
            val_SWA_REL=va_it["SWA_REL"],
            val_SWA_ABS=va_it["SWA_ABS"],
            val_HF_REL=va_it["HF_REL"],
            tr_H=tr_it["H"],
            tr_Z2B=tr_it["Z2B"],
            tr_Y=tr_it["Y"],
            tr_SUB=tr_it["SUB"],
            tr_REC=tr_it["REC"],
            tr_ORIG_IDX=tr_it["ORIG_IDX"],
            tr_SWA_REL=tr_it["SWA_REL"],
            tr_SWA_ABS=tr_it["SWA_ABS"],
            tr_HF_REL=tr_it["HF_REL"],
            mu_train=refs_it["mu_train"],
            M_train=refs_it["M_train"],
            pi_train=refs_it["pi_train"],
        )
        manifest["caches"][f"isruc_tiny_f{fold}"] = dict(
            path=str(out_it),
            n_train_subs=len(tr_subs),
            n_val_subs=len(va_subs),
            val_subs=sorted(va_subs),
            n_val_recs=n_recs_i,
            n_val_epochs=int(len(va_it["Y"])),
            n_low5_val_recs=n_low5_i,
            low5_val_recs=low5_i,
        )
        print(
            f"  [ISRUC Tiny f{fold}] val_subs={len(va_subs)}, val_ep={len(va_it['Y'])}, "
            f"tr_ep={len(tr_it['Y'])}, N3<5%={n_low5_i}, t={time.monotonic()-t0:.1f}s",
            flush=True,
        )
        del m_it
        torch.cuda.empty_cache()

        # 2b. CBraMod ISRUC-S1 (6-ch)
        ckpt_ic = RES_ROOT / "r2c_isruc_s1_cbramod" / f"fold{fold}_best.pt"
        saved_ic = torch.load(ckpt_ic, map_location="cpu", weights_only=False)
        assert saved_ic["test_calls"] == 0
        m_ic = CausalCBraModSleepNet(in_ch=6, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
        m_ic.load_state_dict(saved_ic["model"], strict=True)

        va_ic = extract_isruc_full_split(m_ic, isruc_cache, va_recs, "cbramod", device, compute_spec=False)
        refs_ic = extract_isruc_cbramod_train_refs(m_ic, isruc_cache, tr_recs, device)
        assert np.array_equal(va_ic["Y"], va_it["Y"]) and np.array_equal(va_ic["REC"], va_it["REC"])

        out_ic = CACHE_DIR / f"isruc_cbramod_f{fold}.npz"
        np.savez(
            out_ic,
            val_H=va_ic["H"],
            val_ZB=va_ic["ZB"],
            val_Z2B=va_ic["Z2B"],
            val_Y=va_ic["Y"],
            val_SUB=va_ic["SUB"],
            val_REC=va_ic["REC"],
            val_ORIG_IDX=va_ic["ORIG_IDX"],
            val_SWA_REL=va_it["SWA_REL"],
            val_SWA_ABS=va_it["SWA_ABS"],
            val_HF_REL=va_it["HF_REL"],
            mu_train=refs_ic["mu_train"],
            M_train=refs_ic["M_train"],
            pi_train=refs_ic["pi_train"],
        )
        manifest["caches"][f"isruc_cbramod_f{fold}"] = dict(
            path=str(out_ic),
            n_val_subs=len(va_subs),
            n_val_recs=n_recs_i,
            n_val_epochs=int(len(va_ic["Y"])),
        )
        print(
            f"  [ISRUC CBraMod f{fold}] val_ep={len(va_ic['Y'])}, mu_train={np.round(refs_ic['mu_train'], 2).tolist()}, t={time.monotonic()-t0:.1f}s",
            flush=True,
        )
        del m_ic
        torch.cuda.empty_cache()

    manifest["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    manifest["isruc_total_unique_val_subs"] = len(seen_isruc_val_subs)
    sc_all_val_subs = set(manifest["caches"]["sc_tiny_f0"]["val_subs"]) | set(manifest["caches"]["sc_tiny_f1"]["val_subs"])
    manifest["sc_total_unique_val_subs"] = len(sc_all_val_subs)
    (OUT_DIR / "cache_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[Step 0 DONE] SC unique val subs={len(sc_all_val_subs)}, ISRUC unique val subs={len(seen_isruc_val_subs)}, "
        f"test_calls=0, elapsed={manifest['elapsed_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
