"""Track R2-D: Zero-Shot Cross-Population Clinical Evaluation on Sleep-EDF Telemetry (ST)
(22 subjects with mild difficulty falling asleep, Temazepam vs Placebo, 44 full-night recordings).

Evaluates ALREADY-TRAINED Sleep-EDF-SC 5-fold checkpoints (Causal TinySleepNet and Pretrained CBraMod)
with ZERO retraining on ST and ZERO hyperparameter retuning (locked beta=0.20, M=32, alpha=0.15).
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import pyedflib
from scipy.signal import resample_poly
import torch

from common_m2_eval import evaluate_full_m2_stack, sha256_file
from train_eval_tinysleepnet_sleepedf import CausalTinySleepNet
from train_eval_cbramod_sleepedf import CausalCBraModSleepNet


ST_DIR = Path(r"D:\EEG\code\route2_generalization\assets\sleepedf_st")
OUT_DIR = Path(r"D:\EEG\code\route2_generalization\results\r2d_zeroshot_sleepedf_st")
R2A_DIR = Path(r"D:\EEG\code\route2_generalization\results\r2a_tinysleepnet_sleepedf")
R2B_DIR = Path(r"D:\EEG\code\route2_generalization\results\r2b_cbramod_pretrained_sleepedf")

STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}


def load_sleepedf_st_recordings() -> list[dict]:
    """Parse all 44 Sleep-EDF Telemetry (ST) full-night PSG+Hypnogram pairs in uV at 100 Hz (standard +/-30m trim)."""
    psg_files = sorted(ST_DIR.glob("ST*-PSG.edf"))
    hyp_files = {p.name[:6]: p for p in ST_DIR.glob("ST*-Hypnogram.edf")}
    recs = []
    for psg_path in psg_files:
        prefix = psg_path.name[:6]  # e.g., ST7011
        hyp_path = hyp_files.get(prefix)
        if hyp_path is None:
            continue
        with pyedflib.EdfReader(str(psg_path)) as f:
            labels = list(f.getSignalLabels())
            i_fpz = labels.index("EEG Fpz-Cz")
            i_pz = labels.index("EEG Pz-Oz")
            fs = int(round(f.getSampleFrequency(i_fpz)))
            assert fs == 100, f"Unexpected sfreq {fs} in {psg_path.name}"
            dim = f.getPhysicalDimension(i_fpz).strip().lower()
            scale = 1.0 if "uv" in dim else (1e6 if dim == "v" else 1.0)
            s_fpz = f.readSignal(i_fpz).astype(np.float32) * scale
            s_pz = f.readSignal(i_pz).astype(np.float32) * scale
        n_samp = min(len(s_fpz), len(s_pz))
        data_uv = np.stack([s_fpz[:n_samp], s_pz[:n_samp]], axis=0)
        n_total_ep = n_samp // 3000

        # Parse EDF+ TAL annotations directly (tolerant to legacy PhysioNet ST header fields)
        hyp_bytes = hyp_path.read_bytes()
        tal_hits = re.findall(rb"\+(\d+(?:\.\d+)?)\x15(\d+(?:\.\d+)?)\x14([^\x14\x00]+)", hyp_bytes)
        y_full = np.full(n_total_ep, -1, dtype=np.int64)
        for onset_b, dur_b, desc_b in tal_hits:
            desc_s = desc_b.decode("latin1", errors="ignore").strip()
            if desc_s in STAGE_MAP:
                s_ep = int(round(float(onset_b) / 30.0))
                n_ep = int(round(float(dur_b) / 30.0))
                y_full[max(0, s_ep) : min(n_total_ep, s_ep + n_ep)] = STAGE_MAP[desc_s]

        # Standard Sleep-EDF trimming: keep 30 min (60 epochs) before first sleep and after last sleep
        sleep_idx = np.flatnonzero((y_full >= 1) & (y_full <= 4))
        if len(sleep_idx) == 0:
            continue
        lo = max(0, int(sleep_idx[0]) - 60)
        hi = min(n_total_ep, int(sleep_idx[-1]) + 61)
        valid = np.flatnonzero((y_full[lo:hi] >= 0) & (y_full[lo:hi] <= 4)) + lo

        X_ep = np.stack([data_uv[:, idx * 3000 : (idx + 1) * 3000] for idx in valid], axis=0).astype(np.float32)
        Y_ep = y_full[valid]
        recs.append(
            dict(
                recording=prefix,
                subject=prefix[:5],  # ST701..ST724 (22 subjects)
                X=X_ep,
                Y=Y_ep,
                orig_idx=valid.astype(np.int64),
            )
        )
    print(f"[ST] Loaded {len(recs)} full-night recordings, {len({r['subject'] for r in recs})} subjects, {sum(len(r['Y']) for r in recs):,} valid epochs.", flush=True)
    return recs


@torch.no_grad()
def eval_model_zeroshot_st(model: torch.nn.Module, recs: list[dict], mode: str, device: torch.device) -> dict:
    """Zero-shot evaluate a frozen Sleep-EDF-SC model on all 44 ST full nights."""
    model.eval()
    H_list, ZB_list, Z2A_list, Z2B_list, Y_list, SUB_list, REC_list = [], [], [], [], [], [], []

    for r in recs:
        X_raw = r["X"]  # [N, 2, 3000] in uV
        N = len(X_raw)
        # Encode all epochs strictly per-epoch
        h_chunks = []
        for i0 in range(0, N, 64):
            xb = X_raw[i0 : i0 + 64]
            if mode == "tinysleepnet":
                mu = xb.mean(axis=-1, keepdims=True)
                sd = xb.std(axis=-1, keepdims=True)
                xb_norm = np.clip((xb - mu) / np.maximum(sd, 1e-5), -10.0, 10.0)
                xt = torch.from_numpy(xb_norm).unsqueeze(0).to(device)  # [1, B, 2, 3000]
            elif mode == "cbramod":
                xb200 = resample_poly(xb, up=2, down=1, axis=-1).astype(np.float32)
                xb200 = np.clip(xb200 / 100.0, -15.0, 15.0).reshape(len(xb), 2, 30, 200)
                xt = torch.from_numpy(xb200).unsqueeze(0).to(device)
            else:
                raise ValueError(mode)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hb = model.encode(xt)[0]
            h_chunks.append(hb.float().cpu().numpy().astype(np.float32))
        H = np.concatenate(h_chunks, axis=0)

        # Baseline: independent non-overlapping 10-min (L=20) windows
        ZB = np.zeros((N, 5), dtype=np.float32)
        for i0 in range(0, N, 20):
            seg = torch.from_numpy(H[i0 : i0 + 20]).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ZB[i0 : i0 + len(seg[0])] = model.context(seg)[0].float().cpu().numpy()

        # Probe 2A (unbounded whole-night) & Probe 2B (bounded L=20 causal sliding prefix)
        orig = r["orig_idx"]
        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2A = np.zeros((N, 5), dtype=np.float32)
        Z2B = np.zeros((N, 5), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            L_seg = e - s
            seg_h = torch.from_numpy(H[s:e]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                Z2A[s:e] = model.context(seg_h.unsqueeze(0))[0].float().cpu().numpy()
                p_len = min(19, L_seg)
                Z2B[s : s + p_len] = model.context(seg_h[:p_len].unsqueeze(0))[0].float().cpu().numpy()
                if L_seg > 19:
                    win_idx = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
                    for j0 in range(0, len(win_idx), 256):
                        bh = torch.from_numpy(H[s:e][win_idx[j0 : j0 + 256]]).to(device)
                        Z2B[s + 19 + j0 : s + 19 + j0 + len(bh)] = model.context(bh)[:, -1, :].float().cpu().numpy()

        H_list.append(H)
        ZB_list.append(ZB)
        Z2A_list.append(Z2A)
        Z2B_list.append(Z2B)
        Y_list.append(r["Y"])
        SUB_list.append(np.array([r["subject"]] * N))
        REC_list.append(np.array([r["recording"]] * N))

    res, _ = evaluate_full_m2_stack(
        np.concatenate(H_list),
        np.concatenate(ZB_list),
        np.concatenate(Z2B_list),
        np.concatenate(Y_list),
        np.concatenate(SUB_list),
        np.concatenate(REC_list),
        Z2A=np.concatenate(Z2A_list),
    )
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    recs = load_sleepedf_st_recordings()

    all_out = dict(
        track="R2-D_ZeroShot_SleepEDF_Telemetry_ST",
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        n_subjects=len({r["subject"] for r in recs}),
        n_recordings=len(recs),
        n_epochs=int(sum(len(r["Y"]) for r in recs)),
        models={},
    )

    for tag, ckpt_dir, mode in (
        ("CausalTinySleepNet", R2A_DIR, "tinysleepnet"),
        ("PretrainedCBraMod", R2B_DIR, "cbramod"),
    ):
        fold_res = {}
        for fold in range(5):
            ckpt = ckpt_dir / f"fold{fold}_best.pt"
            if not ckpt.exists():
                continue
            saved = torch.load(ckpt, map_location="cpu", weights_only=False)
            model = CausalTinySleepNet().to(device) if mode == "tinysleepnet" else CausalCBraModSleepNet().to(device)
            model.load_state_dict(saved["model"], strict=True)
            fres = eval_model_zeroshot_st(model, recs, mode, device)
            fold_res[f"fold{fold}"] = fres
            print(
                f"  [{tag} f{fold} -> ST Zero-Shot] Base={fres['baseline']['macro_f1']*100:.2f}% | "
                f"2B={fres['probe_2b']['macro_f1']*100:.2f}% | CLC={fres['clc_b02']['macro_f1']*100:.2f}% ({fres['boot_clc02_vs_base']['wins']}) | "
                f"uFIFO={fres['clc02_unsup_fifo32']['macro_f1']*100:.2f}% | uBal={fres['clc02_unsup_bal32']['macro_f1']*100:.2f}% ({fres['boot_ubal_vs_ufifo']['wins']}) | "
                f"oBal={fres['oracle_balanced32']['macro_f1']*100:.2f}%",
                flush=True,
            )
        if fold_res:
            # Compute 5-fold mean across the 5 independently trained SC models on ST
            mean_summary = {}
            for mk in ("baseline", "probe_2a", "probe_2b", "clc_b02", "clc02_unsup_fifo32", "clc02_unsup_bal32", "oracle_fifo32", "oracle_balanced32"):
                vals = [fold_res[f][mk]["macro_f1"] * 100.0 for f in fold_res]
                ks = [fold_res[f][mk]["kappa"] for f in fold_res]
                mean_summary[mk] = dict(mf1_mean=float(np.mean(vals)), mf1_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, kappa_mean=float(np.mean(ks)))
            all_out["models"][tag] = dict(per_fold=fold_res, five_fold_mean=mean_summary)

    res_path = OUT_DIR / "results.json"
    res_path.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"[SEALED] {res_path} (sha256={sha256_file(res_path)[:12]}...)", flush=True)


if __name__ == "__main__":
    main()
