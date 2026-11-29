"""Phase 2 Step 0: Extract missing CBraMod full-night `train` caches on fold0 & fold1
strictly under test_calls = 0 for Sleep-EDF-SC and ISRUC-S1.

Reuses spectral features (SWA_REL, SWA_ABS, HF_REL) from Phase 1A TinySleepNet
caches after verifying exact alignment of (Y, REC, ORIG_IDX). Stores `tr_H` in
float16 to keep disk & RAM compact and `tr_Z2B` in float32.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
P1A_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase1a")
for p in (str(R2_DIR), str(P1A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from step0_build_val_caches import (
    assert_sc_split_disjoint,
    extract_isruc_full_split,
    extract_sc_full_split,
)
from train_eval_cbramod_sleepedf import CausalCBraModSleepNet, SleepEDFCache200Hz
from train_eval_isruc_s1 import ISRUCCache, build_isruc_s1_splits
from train_eval_tinysleepnet_sleepedf import SleepEDFCache


RES_ROOT = R2_DIR / "results"
P1A_CACHE = Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\caches")
OUT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase2a")
CACHE_DIR = OUT_DIR / "caches"


def main() -> None:
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 2 Step 0] Device={device}, extracting CBraMod fold0+fold1 train caches...", flush=True)

    manifest = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=0,
        sleepedf_st_touched=False,
        caches={},
    )

    # 1. Sleep-EDF-SC CBraMod train extraction
    sc_cache_tiny = SleepEDFCache()
    sc_cache_200 = SleepEDFCache200Hz()

    for fold in (0, 1):
        tr_subs, va_subs = assert_sc_split_disjoint(sc_cache_tiny, fold)
        out_p = CACHE_DIR / f"sc_cbramod_tr_f{fold}.npz"
        if out_p.exists():
            print(f"  [SC CBraMod tr f{fold}] Reusing {out_p.name}", flush=True)
            d_chk = np.load(out_p, allow_pickle=False)
            manifest["caches"][f"sc_cbramod_tr_f{fold}"] = dict(
                path=str(out_p), n_train_subs=len(tr_subs), n_train_epochs=int(len(d_chk["tr_Y"]))
            )
            continue

        ckpt = RES_ROOT / "r2b_cbramod_pretrained_sleepedf" / f"fold{fold}_best.pt"
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert saved["test_calls"] == 0

        model = CausalCBraModSleepNet(in_ch=2, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
        model.load_state_dict(saved["model"], strict=True)

        tr_cb = extract_sc_full_split(model, sc_cache_200, fold, "train", "cbramod", device, compute_spec=False)
        tiny_ref = np.load(P1A_CACHE / f"sc_tiny_f{fold}.npz", allow_pickle=False)
        assert np.array_equal(tr_cb["Y"], tiny_ref["tr_Y"]), f"SC f{fold} Y mismatch"
        assert np.array_equal(tr_cb["REC"], tiny_ref["tr_REC"]), f"SC f{fold} REC mismatch"
        assert np.array_equal(tr_cb["ORIG_IDX"], tiny_ref["tr_ORIG_IDX"]), f"SC f{fold} ORIG_IDX mismatch"
        assert len(set(tr_subs) & set(va_subs)) == 0

        np.savez(
            out_p,
            tr_H=tr_cb["H"].astype(np.float16),
            tr_ZB=tr_cb["ZB"].astype(np.float32),
            tr_Z2B=tr_cb["Z2B"].astype(np.float32),
            tr_Y=tr_cb["Y"],
            tr_SUB=tr_cb["SUB"],
            tr_REC=tr_cb["REC"],
            tr_ORIG_IDX=tr_cb["ORIG_IDX"],
            tr_SWA_REL=tiny_ref["tr_SWA_REL"],
            tr_SWA_ABS=tiny_ref["tr_SWA_ABS"],
            tr_HF_REL=tiny_ref["tr_HF_REL"],
        )
        manifest["caches"][f"sc_cbramod_tr_f{fold}"] = dict(
            path=str(out_p), n_train_subs=len(tr_subs), n_train_epochs=int(len(tr_cb["Y"]))
        )
        print(
            f"  [SC CBraMod tr f{fold}] tr_subs={len(tr_subs)}, tr_ep={len(tr_cb['Y'])}, t={time.monotonic()-t0:.1f}s",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    sc_cache_tiny.arrays.clear()
    sc_cache_200.arrays.clear()

    # 2. ISRUC-S1 CBraMod train extraction
    _, isruc_folds = build_isruc_s1_splits()
    isruc_cache = ISRUCCache()

    for fold in (0, 1):
        tr_recs = isruc_folds[fold]["train"]
        va_recs = isruc_folds[fold]["val"]
        te_recs = isruc_folds[fold]["test"]
        tr_subs = {r["subject"] for r in tr_recs}
        va_subs = {r["subject"] for r in va_recs}
        te_subs = {r["subject"] for r in te_recs}
        assert tr_subs.isdisjoint(va_subs) and va_subs.isdisjoint(te_subs) and tr_subs.isdisjoint(te_subs)

        out_p = CACHE_DIR / f"isruc_cbramod_tr_f{fold}.npz"
        if out_p.exists():
            print(f"  [ISRUC CBraMod tr f{fold}] Reusing {out_p.name}", flush=True)
            d_chk = np.load(out_p, allow_pickle=False)
            manifest["caches"][f"isruc_cbramod_tr_f{fold}"] = dict(
                path=str(out_p), n_train_subs=len(tr_subs), n_train_epochs=int(len(d_chk["tr_Y"]))
            )
            continue

        ckpt = RES_ROOT / "r2c_isruc_s1_cbramod" / f"fold{fold}_best.pt"
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert saved["test_calls"] == 0

        model = CausalCBraModSleepNet(in_ch=6, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
        model.load_state_dict(saved["model"], strict=True)

        tr_cb = extract_isruc_full_split(model, isruc_cache, tr_recs, "cbramod", device, compute_spec=False)
        tiny_ref = np.load(P1A_CACHE / f"isruc_tiny_f{fold}.npz", allow_pickle=False)
        assert np.array_equal(tr_cb["Y"], tiny_ref["tr_Y"]), f"ISRUC f{fold} Y mismatch"
        assert np.array_equal(tr_cb["REC"], tiny_ref["tr_REC"]), f"ISRUC f{fold} REC mismatch"
        assert np.array_equal(tr_cb["ORIG_IDX"], tiny_ref["tr_ORIG_IDX"]), f"ISRUC f{fold} ORIG_IDX mismatch"

        np.savez(
            out_p,
            tr_H=tr_cb["H"].astype(np.float16),
            tr_ZB=tr_cb["ZB"].astype(np.float32),
            tr_Z2B=tr_cb["Z2B"].astype(np.float32),
            tr_Y=tr_cb["Y"],
            tr_SUB=tr_cb["SUB"],
            tr_REC=tr_cb["REC"],
            tr_ORIG_IDX=tr_cb["ORIG_IDX"],
            tr_SWA_REL=tiny_ref["tr_SWA_REL"],
            tr_SWA_ABS=tiny_ref["tr_SWA_ABS"],
            tr_HF_REL=tiny_ref["tr_HF_REL"],
        )
        manifest["caches"][f"isruc_cbramod_tr_f{fold}"] = dict(
            path=str(out_p), n_train_subs=len(tr_subs), n_train_epochs=int(len(tr_cb["Y"]))
        )
        print(
            f"  [ISRUC CBraMod tr f{fold}] tr_subs={len(tr_subs)}, tr_ep={len(tr_cb['Y'])}, t={time.monotonic()-t0:.1f}s",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    manifest["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    (OUT_DIR / "cbramod_tr_cache_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Phase 2 Step 0 DONE] elapsed={manifest['elapsed_seconds']}s, test_calls=0", flush=True)


if __name__ == "__main__":
    main()
