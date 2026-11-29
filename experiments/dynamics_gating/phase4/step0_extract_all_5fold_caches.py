"""Phase 4 Step 0: Extract complete 5-fold full-night caches (train/val/test)
+ zero-shot Sleep-EDF-ST across all 5 SC folds (TinySleepNet & CBraMod).

Zero-retuning guardrail: uses exact frozen checkpoints from Route 2 (R2-A, R2-B, R2-C1, R2-C2).
Verifies strict subject disjointness and exact pooled subject/night/epoch counts.
Stores H in float16, Z2B in float32, plus raw-EEG causal SWA_REL, SWA_ABS, HF_REL and
fold train reference stats (mu_train, M_train, pi_train).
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
from scipy.signal import resample_poly
import torch
from torch.utils.data import DataLoader

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
P1A_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase1a")
for p in (str(R2_DIR), str(P1A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_tta_and_cpu_bench import _run_2b_with_feat
from eval_zero_shot_sleepedf_st import load_sleepedf_st_recordings
from step0_build_val_caches import compute_spectral_features, compute_train_ref_stats
from train_eval_cbramod_sleepedf import CBraModWindowDataset, CausalCBraModSleepNet, SleepEDFCache200Hz
from train_eval_isruc_s1 import ISRUCCache, build_isruc_s1_splits
from train_eval_tinysleepnet_sleepedf import CausalTinySleepNet, SleepEDFCache, WindowDataset


RES_ROOT = R2_DIR / "results"
OUT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase4")
CACHE_DIR = OUT_DIR / "caches"


@torch.no_grad()
def extract_sc_split_any(
    model: torch.nn.Module,
    cache,
    fold: int,
    split: str,
    kind: str,
    device: torch.device,
    compute_spec: bool,
) -> dict[str, np.ndarray]:
    """Extract aligned full-night arrays on SC split in {'train', 'val', 'test'}."""
    assert split in ("train", "val", "test")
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
        h_cpu = h_win.float().cpu().numpy().astype(np.float32)
        y_np = y.numpy()
        m_np = mask.numpy()
        for b, wid in enumerate(wids.tolist()):
            w = cache.windows[wid]
            rec_cache_dir[w["recording"]] = w["cache_directory"]
            start = int(w["cache_row_start"])
            for pos in range(20):
                if m_np[b, pos]:
                    records[w["recording"]].append(
                        (int(w["orig_epoch_idx"][pos]), start + pos, h_cpu[b, pos], int(y_np[b, pos]), w["subject"])
                    )

    H_list, Z2B_list, Y_list, SUB_list, REC_list, ORIG_list = [], [], [], [], [], []
    SWA_REL_list, SWA_ABS_list, HF_REL_list = [], [], []

    for rec_id in sorted(records):
        rows = sorted(records[rec_id], key=lambda r: r[0])
        orig = np.array([r[0] for r in rows], dtype=np.int64)
        row_idx = np.array([r[1] for r in rows], dtype=np.int64)
        H = np.stack([r[2] for r in rows], axis=0)
        Y = np.array([r[3] for r in rows], dtype=np.int64)
        SUB = np.array([r[4] for r in rows])
        REC = np.array([rec_id] * len(rows))

        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2B = np.zeros((len(rows), 5), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            z2b_seg, _ = _run_2b_with_feat(H[s:e], model, kind, device, use_amp_2b)
            Z2B[s:e] = z2b_seg

        H_list.append(H)
        Z2B_list.append(Z2B)
        Y_list.append(Y)
        SUB_list.append(SUB)
        REC_list.append(REC)
        ORIG_list.append(orig)

        if compute_spec:
            x_raw, _ = cache.get_rec(rec_id, rec_cache_dir[rec_id])
            sig = np.array(x_raw[row_idx, 0, :], dtype=np.float32, copy=True)
            sr, sa, hr = compute_spectral_features(sig, fs=100.0, nperseg=400)
            SWA_REL_list.append(sr)
            SWA_ABS_list.append(sa)
            HF_REL_list.append(hr)

    out = dict(
        H=np.concatenate(H_list).astype(np.float16),
        Z2B=np.concatenate(Z2B_list).astype(np.float32),
        Y=np.concatenate(Y_list),
        SUB=np.concatenate(SUB_list),
        REC=np.concatenate(REC_list),
        ORIG_IDX=np.concatenate(ORIG_list),
    )
    if compute_spec:
        out["SWA_REL"] = np.concatenate(SWA_REL_list)
        out["SWA_ABS"] = np.concatenate(SWA_ABS_list)
        out["HF_REL"] = np.concatenate(HF_REL_list)
    return out


@torch.no_grad()
def extract_isruc_split_any(
    model: torch.nn.Module,
    cache: ISRUCCache,
    recs: list[dict],
    kind: str,
    device: torch.device,
    compute_spec: bool,
) -> dict[str, np.ndarray]:
    model.eval()
    use_amp_2b = kind == "cbramod"
    bs = 24 if kind == "cbramod" else 64
    H_list, Z2B_list, Y_list, SUB_list, REC_list, ORIG_list = [], [], [], [], [], []
    SWA_REL_list, SWA_ABS_list, HF_REL_list = [], [], []

    for r in recs:
        x_arr, y_arr = cache.get(r["rec_name"])
        N = int(r["n_epochs"])
        y_raw = y_arr[:N].astype(np.int64)
        valid = (y_raw >= 0) & (y_raw <= 4)

        h_chunks = []
        for i0 in range(0, N, bs):
            xb = np.array(x_arr[i0 : min(N, i0 + bs)], dtype=np.float32, copy=True)
            if kind == "cbramod":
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
        Z2B, _ = _run_2b_with_feat(H, model, kind, device, use_amp_2b)

        H_list.append(H[valid])
        Z2B_list.append(Z2B[valid])
        Y_list.append(y_raw[valid])
        SUB_list.append(np.array([r["subject"]] * int(valid.sum())))
        REC_list.append(np.array([r["rec_name"]] * int(valid.sum())))
        ORIG_list.append(np.flatnonzero(valid).astype(np.int64))

        if compute_spec:
            sig_f = np.array(x_arr[:N][valid][:, [2, 3], :], dtype=np.float32, copy=True)
            sr, sa, hr = compute_spectral_features(sig_f, fs=200.0, nperseg=800)
            SWA_REL_list.append(sr)
            SWA_ABS_list.append(sa)
            HF_REL_list.append(hr)

    out = dict(
        H=np.concatenate(H_list).astype(np.float16),
        Z2B=np.concatenate(Z2B_list).astype(np.float32),
        Y=np.concatenate(Y_list),
        SUB=np.concatenate(SUB_list),
        REC=np.concatenate(REC_list),
        ORIG_IDX=np.concatenate(ORIG_list),
    )
    if compute_spec:
        out["SWA_REL"] = np.concatenate(SWA_REL_list)
        out["SWA_ABS"] = np.concatenate(SWA_ABS_list)
        out["HF_REL"] = np.concatenate(HF_REL_list)
    return out


@torch.no_grad()
def extract_st_zeroshot_fold(
    model: torch.nn.Module,
    st_recs: list[dict],
    kind: str,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    use_amp = kind == "cbramod"
    H_list, Z2B_list = [], []
    for r in st_recs:
        X_raw = r["X"]
        N = len(X_raw)
        h_chunks = []
        bs = 32 if kind == "cbramod" else 64
        for i0 in range(0, N, bs):
            xb = X_raw[i0 : min(N, i0 + bs)]
            if kind == "tinysleepnet":
                mu = xb.mean(axis=-1, keepdims=True)
                sd = xb.std(axis=-1, keepdims=True)
                xin = np.clip((xb - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
                xt = torch.from_numpy(xin).unsqueeze(0).to(device)
            else:
                xb200 = resample_poly(xb, up=2, down=1, axis=-1).astype(np.float32)
                xb200 = np.clip(xb200 / 100.0, -15.0, 15.0).reshape(len(xb), 2, 30, 200)
                xt = torch.from_numpy(xb200).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hb = model.encode(xt)[0]
            h_chunks.append(hb.float().cpu().numpy().astype(np.float32))
        H = np.concatenate(h_chunks, axis=0)
        orig = r["orig_idx"]
        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2B = np.zeros((N, 5), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            z_seg, _ = _run_2b_with_feat(H[s:e], model, kind, device, use_amp)
            Z2B[s:e] = z_seg
        H_list.append(H)
        Z2B_list.append(Z2B)
    return dict(H=np.concatenate(H_list).astype(np.float16), Z2B=np.concatenate(Z2B_list).astype(np.float32))


def main() -> None:
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 4 Step 0] Device={device}, extracting complete 5-fold + ST caches...", flush=True)

    # 1. Sleep-EDF-SC (78 subs, 153 nights, 5 folds)
    sc_cache = SleepEDFCache()
    sc_cache_200 = SleepEDFCache200Hz()

    sc_tiny_test_ep, sc_tiny_test_subs = 0, set()
    for fold in range(5):
        def _subs(sp):
            return {sc_cache.windows[wid]["subject"] for wid in sc_cache.fold_refs[str(fold)][sp]}
        tr_s, va_s, te_s = _subs("train"), _subs("val"), _subs("test")
        assert tr_s.isdisjoint(va_s) and va_s.isdisjoint(te_s) and tr_s.isdisjoint(te_s)
        assert not sc_tiny_test_subs.intersection(te_s)
        sc_tiny_test_subs.update(te_s)

        # 1a. SC TinySleepNet (includes spectral features shared with CBraMod)
        out_t = CACHE_DIR / f"sc_tiny_f{fold}.npz"
        if not out_t.exists():
            saved = torch.load(RES_ROOT / "r2a_tinysleepnet_sleepedf" / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            assert saved["test_calls"] == 0
            m = CausalTinySleepNet().to(device)
            m.load_state_dict(saved["model"], strict=True)
            tr = extract_sc_split_any(m, sc_cache, fold, "train", "tinysleepnet", device, compute_spec=True)
            va = extract_sc_split_any(m, sc_cache, fold, "val", "tinysleepnet", device, compute_spec=True)
            te = extract_sc_split_any(m, sc_cache, fold, "test", "tinysleepnet", device, compute_spec=True)
            refs = compute_train_ref_stats(tr["Z2B"], tr["Y"])
            np.savez(
                out_t,
                **{f"tr_{k}": v for k, v in tr.items()},
                **{f"val_{k}": v for k, v in va.items()},
                **{f"test_{k}": v for k, v in te.items()},
                mu_train=refs["mu_train"], M_train=refs["M_train"], pi_train=refs["pi_train"],
            )
            del m
            torch.cuda.empty_cache()
        d_t = np.load(out_t, allow_pickle=False)
        sc_tiny_test_ep += len(d_t["test_Y"])
        print(f"  [SC Tiny f{fold}] tr={len(d_t['tr_Y'])} va={len(d_t['val_Y'])} te={len(d_t['test_Y'])} t={time.monotonic()-t0:.1f}s", flush=True)

        # 1b. SC CBraMod (shares Y/SUB/REC/ORIG_IDX/spectral arrays; saves H & Z2B + refs)
        out_c = CACHE_DIR / f"sc_cbramod_f{fold}.npz"
        if not out_c.exists():
            saved = torch.load(RES_ROOT / "r2b_cbramod_pretrained_sleepedf" / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            assert saved["test_calls"] == 0
            m = CausalCBraModSleepNet(in_ch=2, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
            m.load_state_dict(saved["model"], strict=True)
            tr = extract_sc_split_any(m, sc_cache_200, fold, "train", "cbramod", device, compute_spec=False)
            va = extract_sc_split_any(m, sc_cache_200, fold, "val", "cbramod", device, compute_spec=False)
            te = extract_sc_split_any(m, sc_cache_200, fold, "test", "cbramod", device, compute_spec=False)
            for sp, arr in (("tr", tr), ("val", va), ("test", te)):
                assert np.array_equal(arr["Y"], d_t[f"{sp}_Y"])
                assert np.array_equal(arr["REC"], d_t[f"{sp}_REC"])
                assert np.array_equal(arr["ORIG_IDX"], d_t[f"{sp}_ORIG_IDX"])
            refs = compute_train_ref_stats(tr["Z2B"], tr["Y"])
            np.savez(
                out_c,
                tr_H=tr["H"], tr_Z2B=tr["Z2B"],
                val_H=va["H"], val_Z2B=va["Z2B"],
                test_H=te["H"], test_Z2B=te["Z2B"],
                mu_train=refs["mu_train"], M_train=refs["M_train"], pi_train=refs["pi_train"],
            )
            del m
            torch.cuda.empty_cache()
        print(f"  [SC CBraMod f{fold}] synced OK t={time.monotonic()-t0:.1f}s", flush=True)

    assert len(sc_tiny_test_subs) == 78 and sc_tiny_test_ep == 195469, f"Unexpected SC totals: {len(sc_tiny_test_subs)} / {sc_tiny_test_ep}"
    sc_cache.arrays.clear()
    sc_cache_200.arrays.clear()

    # 2. Zero-Shot Sleep-EDF-ST (22 subs, 44 nights, 42,467 epochs)
    out_st = CACHE_DIR / "sleepedf_st_zeroshot.npz"
    if not out_st.exists():
        st_recs = load_sleepedf_st_recordings()
        st_Y = np.concatenate([r["Y"] for r in st_recs])
        st_SUB = np.concatenate([np.array([r["subject"]] * len(r["Y"])) for r in st_recs])
        st_REC = np.concatenate([np.array([r["recording"]] * len(r["Y"])) for r in st_recs])
        st_ORIG = np.concatenate([r["orig_idx"] for r in st_recs])
        sr_l, sa_l, hr_l = [], [], []
        for r in st_recs:
            sr, sa, hr = compute_spectral_features(r["X"][:, 0, :], fs=100.0, nperseg=400)
            sr_l.append(sr); sa_l.append(sa); hr_l.append(hr)
        st_pack = dict(
            Y=st_Y, SUB=st_SUB, REC=st_REC, ORIG_IDX=st_ORIG,
            SWA_REL=np.concatenate(sr_l), SWA_ABS=np.concatenate(sa_l), HF_REL=np.concatenate(hr_l),
        )
        for fold in range(5):
            st_ckpt = torch.load(RES_ROOT / "r2a_tinysleepnet_sleepedf" / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            mt = CausalTinySleepNet().to(device)
            mt.load_state_dict(st_ckpt["model"], strict=True)
            rt = extract_st_zeroshot_fold(mt, st_recs, "tinysleepnet", device)
            st_pack[f"tiny_f{fold}_H"] = rt["H"]
            st_pack[f"tiny_f{fold}_Z2B"] = rt["Z2B"]
            del mt
            torch.cuda.empty_cache()

            sc_ckpt = torch.load(RES_ROOT / "r2b_cbramod_pretrained_sleepedf" / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            mc = CausalCBraModSleepNet(in_ch=2, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
            mc.load_state_dict(sc_ckpt["model"], strict=True)
            rc = extract_st_zeroshot_fold(mc, st_recs, "cbramod", device)
            st_pack[f"cb_f{fold}_H"] = rc["H"]
            st_pack[f"cb_f{fold}_Z2B"] = rc["Z2B"]
            del mc
            torch.cuda.empty_cache()
        np.savez(out_st, **st_pack)
        print(f"  [ST Zero-Shot] subs={len(set(st_SUB.tolist()))}, recs={len(st_recs)}, ep={len(st_Y)}, t={time.monotonic()-t0:.1f}s", flush=True)
    else:
        st_d = np.load(out_st, allow_pickle=False)
        print(f"  [ST Zero-Shot] Reusing existing ({len(st_d['Y'])} ep)", flush=True)

    # 3. ISRUC-S1 (82 unique clinical patients, 73,692 epochs, 5 folds)
    _, isruc_folds = build_isruc_s1_splits()
    isruc_cache = ISRUCCache()
    isruc_test_subs, isruc_test_ep = set(), 0

    for fold in range(5):
        f_sp = isruc_folds[fold]
        tr_s = {r["subject"] for r in f_sp["train"]}
        va_s = {r["subject"] for r in f_sp["val"]}
        te_s = {r["subject"] for r in f_sp["test"]}
        assert tr_s.isdisjoint(va_s) and va_s.isdisjoint(te_s) and tr_s.isdisjoint(te_s)
        assert not isruc_test_subs.intersection(te_s)
        isruc_test_subs.update(te_s)

        out_it = CACHE_DIR / f"isruc_tiny_f{fold}.npz"
        if not out_it.exists():
            saved = torch.load(RES_ROOT / "r2c_isruc_s1_tinysleepnet" / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            assert saved["test_calls"] == 0
            m = CausalTinySleepNet(in_ch=6, emb_dim=256, hidden_dim=128, num_classes=5).to(device)
            m.load_state_dict(saved["model"], strict=True)
            tr = extract_isruc_split_any(m, isruc_cache, f_sp["train"], "tinysleepnet", device, compute_spec=True)
            va = extract_isruc_split_any(m, isruc_cache, f_sp["val"], "tinysleepnet", device, compute_spec=True)
            te = extract_isruc_split_any(m, isruc_cache, f_sp["test"], "tinysleepnet", device, compute_spec=True)
            refs = compute_train_ref_stats(tr["Z2B"], tr["Y"])
            np.savez(
                out_it,
                **{f"tr_{k}": v for k, v in tr.items()},
                **{f"val_{k}": v for k, v in va.items()},
                **{f"test_{k}": v for k, v in te.items()},
                mu_train=refs["mu_train"], M_train=refs["M_train"], pi_train=refs["pi_train"],
            )
            del m
            torch.cuda.empty_cache()
        d_it = np.load(out_it, allow_pickle=False)
        isruc_test_ep += len(d_it["test_Y"])
        print(f"  [ISRUC Tiny f{fold}] tr={len(d_it['tr_Y'])} va={len(d_it['val_Y'])} te={len(d_it['test_Y'])} t={time.monotonic()-t0:.1f}s", flush=True)

        out_ic = CACHE_DIR / f"isruc_cbramod_f{fold}.npz"
        if not out_ic.exists():
            saved = torch.load(RES_ROOT / "r2c_isruc_s1_cbramod" / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            assert saved["test_calls"] == 0
            m = CausalCBraModSleepNet(in_ch=6, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
            m.load_state_dict(saved["model"], strict=True)
            tr = extract_isruc_split_any(m, isruc_cache, f_sp["train"], "cbramod", device, compute_spec=False)
            va = extract_isruc_split_any(m, isruc_cache, f_sp["val"], "cbramod", device, compute_spec=False)
            te = extract_isruc_split_any(m, isruc_cache, f_sp["test"], "cbramod", device, compute_spec=False)
            for sp, arr in (("tr", tr), ("val", va), ("test", te)):
                assert np.array_equal(arr["Y"], d_it[f"{sp}_Y"])
                assert np.array_equal(arr["REC"], d_it[f"{sp}_REC"])
                assert np.array_equal(arr["ORIG_IDX"], d_it[f"{sp}_ORIG_IDX"])
            refs = compute_train_ref_stats(tr["Z2B"], tr["Y"])
            np.savez(
                out_ic,
                tr_H=tr["H"], tr_Z2B=tr["Z2B"],
                val_H=va["H"], val_Z2B=va["Z2B"],
                test_H=te["H"], test_Z2B=te["Z2B"],
                mu_train=refs["mu_train"], M_train=refs["M_train"], pi_train=refs["pi_train"],
            )
            del m
            torch.cuda.empty_cache()
        print(f"  [ISRUC CBraMod f{fold}] synced OK t={time.monotonic()-t0:.1f}s", flush=True)

    assert len(isruc_test_subs) == 82 and isruc_test_ep == 73692, f"Unexpected ISRUC totals: {len(isruc_test_subs)} / {isruc_test_ep}"
    manifest = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        sc_test_subs=len(sc_tiny_test_subs),
        sc_test_epochs=sc_tiny_test_ep,
        isruc_test_subs=len(isruc_test_subs),
        isruc_test_epochs=isruc_test_ep,
        elapsed_seconds=round(time.monotonic() - t0, 1),
    )
    (OUT_DIR / "phase4_cache_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Phase 4 Step 0 DONE] {manifest}", flush=True)


if __name__ == "__main__":
    main()
