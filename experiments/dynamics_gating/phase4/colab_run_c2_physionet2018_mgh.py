"""Colab A100 C2: Full 994-Patient Zero-Shot Cross-Hospital Evaluation on PhysioNet 2018 (MGH)
with Real 3-15 s AASM Cortical Arousal Collision Rate (Micro-ACR) Verification.

Transfers 5-fold ensembles trained solely on Portuguese ISRUC-S1 (zero retraining, zero retuning)
for BOTH 6-ch CausalTinySleepNet and 6-ch Pretrained CBraMod + V1_StaticAlign_Guard50 +
Locked CausalDynamicsForecasterV2(T3_Bal32_Gated).

Supports `--probe-only` first to verify live AWS S3 schema, HDF5 layout, and units on tr03-0005.
Streams recordings in resumable batches (saves chunked stats every 25 patients to Drive and
immediately deletes raw downloaded .mat files after each batch).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import h5py
import numpy as np
from scipy.signal import butter, sosfilt, welch
import torch
import torch.nn as nn

from colab_phase4_utils import (
    apply_v1_static_align_guard50,
    bootstrap_matched_recall,
    boot_diff_fast,
    build_sliding_window_indices,
    build_tier1_tier2_features,
    build_tier3_dynamics_memory,
    causal_logit_center_logits,
    compute_multihorizon_targets,
    eval_probs,
    eval_risk_bin,
    extract_bank_ready_flag,
    matched_recall_metrics,
    sha256_file,
    softmax_np,
)
from colab_sequence_heads import build_sequence_head


S3_BASE = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/training"
REQ_CHANNELS = ("C3-M2", "C4-M1", "F3-M2", "F4-M1", "O1-M2", "O2-M1")


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as resp, dst.open("wb") as f:
        shutil.copyfileobj(resp, f, length=1 << 20)


def download_record(rec_id: str, out_dir: Path) -> tuple[str, Path | None, str | None]:
    rec_dir = out_dir / rec_id
    try:
        for ext in (".hea", ".mat", "-arousal.mat"):
            p = rec_dir / f"{rec_id}{ext}"
            if not p.exists():
                download_file(f"{S3_BASE}/{rec_id}/{rec_id}{ext}", p)
        return rec_id, rec_dir, None
    except Exception as exc:
        return rec_id, None, repr(exc)


def parse_mgh_record(rec_dir: Path, rec_id: str) -> dict | None:
    """Load 6 standard EEG channels @ 200 Hz in uV + 30s stages + sample-level AASM arousals."""
    import wfdb
    rec = wfdb.rdrecord(str(rec_dir / rec_id))
    fs = int(round(float(rec.fs)))
    if fs != 200:
        raise ValueError(f"{rec_id}: unexpected fs={fs}")

    sig_upper = {s.upper(): i for i, s in enumerate(rec.sig_name)}
    ch_idx = []
    for ch in REQ_CHANNELS:
        if ch.upper() not in sig_upper:
            return None
        ch_idx.append(sig_upper[ch.upper()])

    psig = rec.p_signal[:, ch_idx].T.astype(np.float64, copy=True)  # [6, T]
    for ci, orig_i in enumerate(ch_idx):
        unit = str(rec.units[orig_i]).strip().lower()
        if unit == "mv":
            psig[ci] *= 1000.0
        elif unit == "v":
            psig[ci] *= 1e6
    psig = np.nan_to_num(psig, nan=0.0, posinf=0.0, neginf=0.0)

    # Causal 0.1 Hz high-pass filter matching ISRUC baseline DC removal
    sos = butter(2, 0.1 / 100.0, btype="highpass", output="sos")
    psig = sosfilt(sos, psig, axis=-1).astype(np.float32)

    ar_path = rec_dir / f"{rec_id}-arousal.mat"
    with h5py.File(ar_path, "r") as hf:
        dg = hf["data"]
        arousals = np.asarray(dg["arousals"]).reshape(-1)
        ss_obj = dg["sleep_stages"]
        n_samp = psig.shape[1]
        stages = np.full(n_samp, -1, dtype=np.int8)
        if isinstance(ss_obj, h5py.Group):
            # Standard Challenge-2018 HDF5 layout: wake, nonrem1, nonrem2, nonrem3, rem, undefined
            field_map = (("wake", 0), ("nonrem1", 1), ("nonrem2", 2), ("nonrem3", 3), ("rem", 4))
            for fname, cid in field_map:
                if fname in ss_obj:
                    arr = np.asarray(ss_obj[fname]).reshape(-1)[:n_samp]
                    stages[arr > 0] = cid
        else:
            raw_ss = np.asarray(ss_obj).reshape(-1)[:n_samp]
            stages[:] = raw_ss.astype(np.int8)

    n_ep = min(psig.shape[1], len(stages), len(arousals)) // 6000
    if n_ep < 40:
        return None
    psig = psig[:, : n_ep * 6000].reshape(6, n_ep, 6000).transpose(1, 0, 2)  # [N, 6, 6000]
    st_ep = stages[: n_ep * 6000].reshape(n_ep, 6000)
    ar_ep = arousals[: n_ep * 6000].reshape(n_ep, 6000)

    # Epoch stage = valid if consistent (>=90% of samples match one valid class 0..4)
    y_ep = np.full(n_ep, -1, dtype=np.int64)
    for t in range(n_ep):
        s_row = st_ep[t]
        v = s_row[s_row >= 0]
        if len(v) >= 5400:
            vals, cnts = np.unique(v, return_counts=True)
            best_i = int(np.argmax(cnts))
            if cnts[best_i] >= 5400:
                y_ep[t] = int(vals[best_i])

    valid = (y_ep >= 0) & (y_ep <= 4)
    # Trim +/- 30 min around sleep if scored sleep exists, matching standard Sleep-EDF / ISRUC PSG staging
    sleep_idx = np.flatnonzero((y_ep >= 1) & (y_ep <= 4))
    if len(sleep_idx) == 0:
        return None
    lo = max(0, int(sleep_idx[0]) - 60)
    hi = min(n_ep, int(sleep_idx[-1]) + 61)
    idx_sel = np.flatnonzero(valid[lo:hi]) + lo
    if len(idx_sel) < 30:
        return None

    # Per-epoch cortical micro-arousal flags (sample == +1 within 30s epoch; scored if not all -1)
    ar_has_pos = (ar_ep == 1).any(axis=-1)
    ar_scored = (ar_ep != -1).any(axis=-1)
    # Also compute future micro-arousal collision in next H in {1, 2, 4} contiguous epochs
    N_full = n_ep
    micro_h1 = np.zeros(N_full, dtype=np.int8)
    micro_h2 = np.zeros(N_full, dtype=np.int8)
    micro_h4 = np.zeros(N_full, dtype=np.int8)
    micro_h4_scored = np.zeros(N_full, dtype=bool)
    for t in range(N_full - 4):
        micro_h1[t] = int(ar_has_pos[t + 1])
        micro_h2[t] = int(np.any(ar_has_pos[t + 1 : t + 3]))
        micro_h4[t] = int(np.any(ar_has_pos[t + 1 : t + 5]))
        micro_h4_scored[t] = bool(np.any(ar_scored[t + 1 : t + 5]))

    X_sel = psig[idx_sel].astype(np.float32)
    Y_sel = y_ep[idx_sel].astype(np.int64)
    # Frontal F3-M2 (2) and F4-M1 (3) Welch spectral features prior to z-score
    freqs, psd = welch(X_sel[:, [2, 3], :].astype(np.float64, copy=False), fs=200.0, nperseg=800, axis=-1)
    psd = psd.mean(axis=1)
    df = freqs[1] - freqs[0]
    p_d = psd[:, (freqs >= 0.5) & (freqs <= 4.0)].sum(axis=-1) * df
    p_t = psd[:, (freqs >= 0.5) & (freqs <= 30.0)].sum(axis=-1) * df
    p_h = psd[:, (freqs >= 8.0) & (freqs <= 30.0)].sum(axis=-1) * df

    return dict(
        rec_id=rec_id,
        X=X_sel,
        Y=Y_sel,
        ORIG_IDX=idx_sel.astype(np.int64),
        SWA_REL=np.log((p_d + 1e-12) / (p_t + 1e-12)).astype(np.float32),
        SWA_ABS=np.log(p_d + 1e-12).astype(np.float32),
        HF_REL=np.log((p_h + 1e-12) / (p_t + 1e-12)).astype(np.float32),
        MICRO_H1=micro_h1[idx_sel].astype(np.int64),
        MICRO_H2=micro_h2[idx_sel].astype(np.int64),
        MICRO_H4=micro_h4[idx_sel].astype(np.int64),
        MICRO_CUR=ar_has_pos[idx_sel].astype(np.int64),
        MICRO_H4_SCORED=micro_h4_scored[idx_sel],
    )


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def _parse_record_worker(item: tuple[str, str | None, str | None]) -> tuple[str, dict | None, str | None]:
    rec_id, rdir_s, err = item
    if rdir_s is None or err is not None:
        return rec_id, None, err or "download_err"
    try:
        parsed = parse_mgh_record(Path(rdir_s), rec_id)
        if parsed is None:
            return rec_id, None, "missing_ch_or_no_sleep"
        rec_arr = np.array([rec_id] * len(parsed["Y"]))
        parsed["tgt"] = compute_multihorizon_targets(parsed["Y"], parsed["SWA_REL"], rec_arr, parsed["ORIG_IDX"])
        return rec_id, parsed, None
    except Exception as exc:
        return rec_id, None, repr(exc)


def _prep_fold_cpu_worker(task: tuple) -> tuple:
    fi, H_r, Z2B_r, rec_id, ORIG, SWA_REL, SWA_ABS, HF_REL, cpu_meta = task
    N = len(H_r)
    REC = np.array([rec_id] * N)
    P_2b = softmax_np(Z2B_r.astype(np.float64)).astype(np.float32)
    P_clc = softmax_np(causal_logit_center_logits(Z2B_r, REC, beta=0.20)).astype(np.float32)
    Z_cal, P_cal = apply_v1_static_align_guard50(Z2B_r, REC, cpu_meta["mu_train"], cpu_meta["pi_train"])

    t1, t2, _ = build_tier1_tier2_features(Z_cal, P_cal, SWA_REL, SWA_ABS, HF_REL, REC, ORIG)
    m3b = build_tier3_dynamics_memory(H_r, P_cal, SWA_REL, REC, ORIG, policy="balanced")
    br = extract_bank_ready_flag(m3b)
    sim = m3b[:, 22:23].astype(np.float32)
    widx, wval = build_sliding_window_indices(REC, ORIG, L=20)

    sc = cpu_meta["scalers"]
    t1_s = np.clip((t1 - sc["t1_mu"]) / sc["t1_sd"], -10.0, 10.0).astype(np.float32)
    t2_s = np.clip((t2 - sc["t2_mu"]) / sc["t2_sd"], -10.0, 10.0).astype(np.float32)
    m3_s = np.clip((m3b - sc["m3b_mu"]) / sc["m3b_sd"], -10.0, 10.0).astype(np.float32)

    b4_safe = np.zeros(N, dtype=np.float32)
    b4_sust = np.zeros(N, dtype=np.float32)
    if "b4_safe_w" in cpu_meta:
        X_sc = np.hstack([t1, t2]).astype(np.float64)
        Xs_safe = (X_sc - cpu_meta["b4_safe_mu"]) / cpu_meta["b4_safe_sd"]
        b4_safe = (1.0 / (1.0 + np.exp(-np.clip(Xs_safe @ cpu_meta["b4_safe_w"] + cpu_meta["b4_safe_b"], -30.0, 30.0)))).astype(np.float32)
        Xs_sust = (X_sc - cpu_meta["b4_sust_mu"]) / cpu_meta["b4_sust_sd"]
        b4_sust = (1.0 / (1.0 + np.exp(-np.clip(Xs_sust @ cpu_meta["b4_sust_w"] + cpu_meta["b4_sust_b"], -30.0, 30.0)))).astype(np.float32)

    return (fi, H_r, t1_s, t2_s, m3_s, br, sim, widx, wval, P_2b, P_clc, P_cal, b4_safe, b4_sust)


def _download_and_parse_batch(
    batch_ids: list[str],
    batch_tmp_dir: Path,
    parse_pool: ProcessPoolExecutor,
) -> tuple[list[dict], list[tuple[str, str]]]:
    if batch_tmp_dir.exists():
        shutil.rmtree(batch_tmp_dir, ignore_errors=True)
    batch_tmp_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=12) as ex:
        dl_res = list(ex.map(lambda r: download_record(r, batch_tmp_dir), batch_ids))
    items = [(rec_id, str(rdir) if rdir is not None else None, err) for rec_id, rdir, err in dl_res]
    parsed_res = list(parse_pool.map(_parse_record_worker, items))
    shutil.rmtree(batch_tmp_dir, ignore_errors=True)
    ok_list, skip_list = [], []
    for rec_id, parsed, err in parsed_res:
        if parsed is None:
            skip_list.append((rec_id, err or "parse_err"))
        else:
            ok_list.append(parsed)
    return ok_list, skip_list


def _run_2b_causal(H: np.ndarray, model: nn.Module, kind: str, device: torch.device, use_amp: bool) -> np.ndarray:
    L_seg = len(H)
    Z2B = np.zeros((L_seg, 5), dtype=np.float32)
    seg_h = torch.from_numpy(H).to(device, non_blocking=True)
    amp_dt = _amp_dtype(device)

    def _ctx(t_in):
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                return model.context(t_in)
        return model.context(t_in)

    p_len = min(19, L_seg)
    if p_len > 0:
        Z2B[:p_len] = _ctx(seg_h[:p_len].unsqueeze(0))[0].float().cpu().numpy()
    if L_seg > 19:
        win_idx = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
        for j0 in range(0, len(win_idx), 1024):
            bh = torch.from_numpy(H[win_idx[j0 : j0 + 1024]]).to(device, non_blocking=True)
            Z2B[19 + j0 : 19 + j0 + len(bh)] = _ctx(bh)[:, -1, :].float().cpu().numpy()
    return Z2B


@torch.no_grad()
def encode_mgh_record(
    X_raw: np.ndarray,
    orig: np.ndarray,
    model: nn.Module,
    kind: str,
    device: torch.device,
    xin_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    N = len(X_raw)
    h_chunks = []
    if device.type == "cuda":
        vram = torch.cuda.get_device_properties(device).total_memory
        if kind == "cbramod":
            bs = 256 if vram >= 30e9 else (128 if vram >= 20e9 else 64)
        else:
            bs = 512 if vram >= 30e9 else 256
    else:
        bs = 128 if kind == "cbramod" else 256
    use_amp = kind == "cbramod"
    amp_dt = _amp_dtype(device)

    if xin_pre is None:
        if kind == "cbramod":
            xin_pre = np.clip(X_raw / 100.0, -15.0, 15.0).reshape(N, 6, 30, 200).astype(np.float32, copy=False)
        else:
            x100 = X_raw.reshape(N, 6, 3000, 2).mean(axis=-1)
            mu = x100.mean(axis=-1, keepdims=True)
            sd = x100.std(axis=-1, keepdims=True)
            xin_pre = np.clip((x100 - mu) / np.maximum(sd, 1e-5), -10.0, 10.0).astype(np.float32, copy=False)

    for i0 in range(0, N, bs):
        xt = torch.from_numpy(xin_pre[i0 : min(N, i0 + bs)]).unsqueeze(0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            hb = model.encode(xt)[0]
        h_chunks.append(hb.float().cpu().numpy().astype(np.float32))
    H = np.concatenate(h_chunks, axis=0)
    breaks = [0] + [i for i in range(1, N) if orig[i] != orig[i - 1] + 1] + [N]
    Z2B = np.zeros((N, 5), dtype=np.float32)
    for s, e in zip(breaks[:-1], breaks[1:]):
        Z2B[s:e] = _run_2b_causal(H[s:e], model, kind, device, use_amp)
    return H.astype(np.float16), Z2B


@torch.no_grad()
def forward_prepped_forecaster(prepped: tuple, fc_model: nn.Module, device: torch.device) -> dict:
    _, H_r, t1_s, t2_s, m3_s, br, sim, widx, wval, P_2b, P_clc, P_cal, b4_safe, b4_sust = prepped
    N = len(H_r)
    H_pad = torch.from_numpy(np.concatenate([np.zeros((1, 256), dtype=np.float16), H_r], axis=0)).to(device, non_blocking=True)
    T1_pad = torch.from_numpy(np.concatenate([np.zeros((1, 17), dtype=np.float32), t1_s], axis=0)).to(device, non_blocking=True)
    T2_t = torch.from_numpy(t2_s).to(device, non_blocking=True)
    M3_t = torch.from_numpy(m3_s).to(device, non_blocking=True)
    BR_t = torch.from_numpy(br).to(device, non_blocking=True)
    SM_t = torch.from_numpy(sim).to(device, non_blocking=True)
    widx_t = torch.from_numpy(widx).to(device, non_blocking=True)
    wval_t = torch.from_numpy(wval).unsqueeze(-1).to(device, non_blocking=True)

    st_l, rk_l, jt_l = [], [], []
    for j0 in range(0, N, 2048):
        j_idx = torch.arange(j0, min(N, j0 + 2048), device=device)
        wi, wv = widx_t[j_idx], wval_t[j_idx]
        vo = fc_model(H_pad[wi], torch.cat([T1_pad[wi], wv], dim=-1), T2_t[j_idx], M3_t[j_idx], BR_t[j_idx], SM_t[j_idx])
        st_l.append(torch.softmax(vo["stage_logits"], dim=-1).cpu().numpy())
        rk_l.append(torch.sigmoid(vo["risk_logits"]).cpu().numpy())
        jt_l.append(torch.sigmoid(vo["joint_logits"]).cpu().numpy())

    return dict(
        P_2b=P_2b, P_clc=P_clc, P_cal=P_cal,
        stage_probs=np.concatenate(st_l, axis=0),
        risk_probs=np.concatenate(rk_l, axis=0),
        joint_probs=np.concatenate(jt_l, axis=0),
        b4_safe=b4_safe, b4_sust=b4_sust,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--drive-dir", required=True)
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-records", type=int, default=0)
    args = ap.parse_args()

    t_all = time.monotonic()
    work_dir = Path(args.work_dir)
    drive_dir = Path(args.drive_dir)
    tmp_dir = Path("/tmp/mgh_batch")

    if args.probe_only:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        rec_id, rec_dir, err = download_record("tr03-0005", tmp_dir)
        assert err is None and rec_dir is not None, f"Download failed: {err}"
        parsed = parse_mgh_record(rec_dir, rec_id)
        assert parsed is not None, "Failed parsing tr03-0005!"
        print(
            f"[MGH PROBE OK] rec={rec_id} | epochs={len(parsed['Y'])} | X_shape={parsed['X'].shape} | "
            f"uV_std={parsed['X'].std():.2f} | stages={np.bincount(parsed['Y'], minlength=5).tolist()} | "
            f"micro_cur={int(parsed['MICRO_CUR'].sum())} | micro_h4={int(parsed['MICRO_H4'].sum())}",
            flush=True,
        )
        shutil.rmtree(tmp_dir)
        return

    import sys
    sys.path.insert(0, str(work_dir))
    from colab_backbones import CausalCBraModSleepNet, CausalTinySleepNet

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    ckpt_dir = work_dir / "isruc_phase4_ckpts"
    if not ckpt_dir.exists():
        ckpt_dir = drive_dir / "isruc_phase4_ckpts"
    out_dir = drive_dir
    try:
        test_p = drive_dir / ".c2_write_test"
        test_p.write_text("ok", encoding="utf-8")
        test_p.unlink()
    except (OSError, PermissionError) as exc:
        out_dir = Path("/content/drive/MyDrive/EEG_Paper2_Phase4_Outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[MGH C2] {drive_dir} is read-only ({exc}); falling back to {out_dir}", flush=True)
    chunk_dir = out_dir / "mgh_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Load all 5-fold ISRUC backbones & forecasters into RAM/GPU + lightweight CPU metadata
    models = {tk: [] for tk in ("isruc_tiny", "isruc_cbramod")}
    for tk, kind, r2_sub in (("isruc_tiny", "tinysleepnet", "r2c_isruc_s1_tinysleepnet"), ("isruc_cbramod", "cbramod", "r2c_isruc_s1_cbramod")):
        for f in range(5):
            bb_saved = torch.load(work_dir / "isruc_bb_ckpts" / r2_sub / f"fold{f}_best.pt", map_location="cpu", weights_only=False)
            if kind == "tinysleepnet":
                bb = CausalTinySleepNet(in_ch=6, emb_dim=256, hidden_dim=128, num_classes=5).to(device)
            else:
                bb = CausalCBraModSleepNet(in_ch=6, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
            bb.load_state_dict(bb_saved["model"], strict=True)
            bb.eval()

            fc_saved = torch.load(ckpt_dir / f"{tk}_f{f}_T3_Bal32_Gated.pt", map_location="cpu", weights_only=False)
            fc = build_sequence_head("CausalGRU", use_t2=True, use_t3=True).to(device)
            fc.load_state_dict(fc_saved["model"], strict=True)
            fc.eval()

            cpu_meta = dict(mu_train=fc_saved["mu_train"], pi_train=fc_saved["pi_train"], scalers=fc_saved["scalers"])
            if "b4_safe_w" in fc_saved:
                for bk in ("b4_safe_mu", "b4_safe_sd", "b4_safe_w", "b4_safe_b", "b4_sust_mu", "b4_sust_sd", "b4_sust_w", "b4_sust_b"):
                    cpu_meta[bk] = fc_saved[bk]
            models[tk].append((bb, cpu_meta, fc))

    # Fetch full RECORDS list (994 recordings)
    rec_txt = Path("/tmp/mgh_RECORDS.txt")
    download_file(f"{S3_BASE}/RECORDS", rec_txt)
    rec_ids = [line.strip().strip("/").split("/")[-1] for line in rec_txt.read_text().splitlines() if line.strip()]
    if args.max_records > 0:
        rec_ids = rec_ids[: args.max_records]

    pending_batches = []
    for b_idx in range(0, len(rec_ids), args.batch_size):
        chunk_file = chunk_dir / f"chunk_{b_idx:04d}.npz"
        if not chunk_file.exists():
            pending_batches.append((b_idx, rec_ids[b_idx : b_idx + args.batch_size]))

    n_cpu = os.cpu_count() or 4
    n_parse_workers = min(5, max(2, n_cpu // 2))
    n_feat_workers = min(5, max(2, n_cpu - n_parse_workers))
    print(
        f"[MGH C2] Total records={len(rec_ids)} | Pending batches={len(pending_batches)} | "
        f"CPU={n_cpu} (parse={n_parse_workers}, feat={n_feat_workers}, dl=12, prefetch=1)",
        flush=True,
    )

    # Resumable parallel pipeline: async download+parse prefetch overlapped with GPU encode + 5-fold CPU feat prep
    skipped = []
    if pending_batches:
        with (
            ProcessPoolExecutor(max_workers=n_parse_workers) as parse_pool,
            ProcessPoolExecutor(max_workers=n_feat_workers) as feat_pool,
            ThreadPoolExecutor(max_workers=1) as prefetch_ex,
        ):
            cur_fut = prefetch_ex.submit(
                _download_and_parse_batch,
                pending_batches[0][1],
                Path(f"/tmp/mgh_batch_{pending_batches[0][0]:04d}"),
                parse_pool,
            )
            for bi, (b_idx, batch) in enumerate(pending_batches):
                ok_list, skip_list = cur_fut.result()
                skipped.extend(skip_list)
                if bi + 1 < len(pending_batches):
                    nxt_idx, nxt_batch = pending_batches[bi + 1]
                    cur_fut = prefetch_ex.submit(
                        _download_and_parse_batch,
                        nxt_batch,
                        Path(f"/tmp/mgh_batch_{nxt_idx:04d}"),
                        parse_pool,
                    )

                chunk_file = chunk_dir / f"chunk_{b_idx:04d}.npz"
                pack = {tk: {k: [] for k in ("P_2b", "P_clc", "P_cal", "stage_probs", "joint_probs", "risk_probs", "b4_safe", "b4_sust")} for tk in models}
                meta_l = {k: [] for k in ("Y", "SUB", "REC", "SWA_REL", "v4", "y_fut", "r_aro4", "r_lve4", "safe_n3", "sust_n3", "micro_h1", "micro_h2", "micro_h4", "micro_h4_scored")}

                for parsed in ok_list:
                    rec_id = parsed["rec_id"]
                    N = len(parsed["Y"])
                    REC = np.array([rec_id] * N)
                    tgt = parsed["tgt"]
                    meta_l["Y"].append(parsed["Y"])
                    meta_l["SUB"].append(REC)
                    meta_l["REC"].append(REC)
                    meta_l["SWA_REL"].append(parsed["SWA_REL"])
                    meta_l["v4"].append(tgt["valid_h4"])
                    meta_l["y_fut"].append(tgt["y_fut"].astype(np.int16))
                    meta_l["r_aro4"].append(tgt["risk_y"][:, 1].astype(np.int8))
                    meta_l["r_lve4"].append(tgt["risk_y"][:, 3].astype(np.int8))
                    meta_l["safe_n3"].append(tgt["joint_y"][:, 0].astype(np.int8))
                    meta_l["sust_n3"].append(tgt["joint_y"][:, 1].astype(np.int8))
                    meta_l["micro_h1"].append(parsed["MICRO_H1"].astype(np.int8))
                    meta_l["micro_h2"].append(parsed["MICRO_H2"].astype(np.int8))
                    meta_l["micro_h4"].append(parsed["MICRO_H4"].astype(np.int8))
                    meta_l["micro_h4_scored"].append(parsed["MICRO_H4_SCORED"])

                    X_raw = parsed["X"]
                    orig = parsed["ORIG_IDX"]
                    x100 = X_raw.reshape(N, 6, 3000, 2).mean(axis=-1)
                    mu100 = x100.mean(axis=-1, keepdims=True)
                    sd100 = x100.std(axis=-1, keepdims=True)
                    xin_by_kind = {
                        "tinysleepnet": np.clip((x100 - mu100) / np.maximum(sd100, 1e-5), -10.0, 10.0).astype(np.float32, copy=False),
                        "cbramod": np.clip(X_raw / 100.0, -15.0, 15.0).reshape(N, 6, 30, 200).astype(np.float32, copy=False),
                    }

                    for tk, kind in (("isruc_tiny", "tinysleepnet"), ("isruc_cbramod", "cbramod")):
                        xin_pre = xin_by_kind[kind]
                        prep_tasks = []
                        for fi, (bb, cpu_meta, _) in enumerate(models[tk]):
                            H_r, Z2B_r = encode_mgh_record(X_raw, orig, bb, kind, device, xin_pre=xin_pre)
                            prep_tasks.append((fi, H_r, Z2B_r, rec_id, orig, parsed["SWA_REL"], parsed["SWA_ABS"], parsed["HF_REL"], cpu_meta))

                        prepped_folds = list(feat_pool.map(_prep_fold_cpu_worker, prep_tasks))
                        ens_acc = {k: [] for k in ("P_2b", "P_clc", "P_cal", "stage_probs", "joint_probs", "risk_probs", "b4_safe", "b4_sust")}
                        for prepped in prepped_folds:
                            fi = prepped[0]
                            ev_r = forward_prepped_forecaster(prepped, models[tk][fi][2], device)
                            for k in ens_acc:
                                ens_acc[k].append(ev_r[k])
                        for k in ens_acc:
                            pack[tk][k].append(np.mean(ens_acc[k], axis=0).astype(np.float16 if "probs" in k or "P_" in k else np.float32))

                if meta_l["Y"]:
                    save_d = {k: np.concatenate(v) for k, v in meta_l.items()}
                    for tk in models:
                        for k, v in pack[tk].items():
                            save_d[f"{tk}_{k}"] = np.concatenate(v)
                    np.savez(chunk_file, **save_d)
                print(
                    f"  [MGH Batch {b_idx:04d}..{min(b_idx+len(batch), len(rec_ids))-1:04d}] "
                    f"ok={len(ok_list)}/{len(batch)} saved {chunk_file.name}, t={time.monotonic()-t_all:.1f}s",
                    flush=True,
                )

    # Aggregate all chunk files into full MGH summary
    chunk_files = sorted(chunk_dir.glob("chunk_*.npz"))
    agg_meta = {k: [] for k in ("Y", "SUB", "REC", "SWA_REL", "v4", "y_fut", "r_aro4", "r_lve4", "safe_n3", "sust_n3", "micro_h1", "micro_h2", "micro_h4", "micro_h4_scored")}
    agg_tk = {tk: {k: [] for k in ("P_2b", "P_clc", "P_cal", "stage_probs", "joint_probs", "risk_probs", "b4_safe", "b4_sust")} for tk in models}
    for cf in chunk_files:
        d = np.load(cf, allow_pickle=False)
        for k in agg_meta:
            agg_meta[k].append(d[k])
        for tk in models:
            for k in agg_tk[tk]:
                agg_tk[tk][k].append(d[f"{tk}_{k}"].astype(np.float32))

    Y = np.concatenate(agg_meta["Y"])
    SUB = np.concatenate(agg_meta["SUB"])
    REC = np.concatenate(agg_meta["REC"])
    SWA = np.concatenate(agg_meta["SWA_REL"])
    v4 = np.concatenate(agg_meta["v4"])
    y_fut = np.concatenate(agg_meta["y_fut"]).astype(np.int64)
    r_aro4 = np.concatenate(agg_meta["r_aro4"]).astype(np.int64)
    r_lve4 = np.concatenate(agg_meta["r_lve4"]).astype(np.int64)
    safe_n3 = np.concatenate(agg_meta["safe_n3"]).astype(np.int64)
    sust_n3 = np.concatenate(agg_meta["sust_n3"]).astype(np.int64)
    micro_h4 = np.concatenate(agg_meta["micro_h4"]).astype(np.int64)
    micro_ok = np.concatenate(agg_meta["micro_h4_scored"])

    res = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        n_records_evaluated=len(set(REC.tolist())),
        n_epochs_total=int(len(Y)),
        n_skipped=len(skipped),
        skipped_sample=skipped[:20],
        backbones={},
    )

    v4_m = v4 & micro_ok
    Ym, SUBm = Y[v4_m], SUB[v4_m]
    yf_m = y_fut[v4_m]
    aro_m, lve_m, mic_m = r_aro4[v4_m], r_lve4[v4_m], micro_h4[v4_m]
    sn3_m, sun3_m = safe_n3[v4_m], sust_n3[v4_m]

    for tk in ("isruc_tiny", "isruc_cbramod"):
        P2b = np.concatenate(agg_tk[tk]["P_2b"]).astype(np.float64)
        Pclc = np.concatenate(agg_tk[tk]["P_clc"]).astype(np.float64)
        Pcal = np.concatenate(agg_tk[tk]["P_cal"]).astype(np.float64)
        sp = np.concatenate(agg_tk[tk]["stage_probs"]).astype(np.float64)
        jp = np.concatenate(agg_tk[tk]["joint_probs"]).astype(np.float64)
        rp = np.concatenate(agg_tk[tk]["risk_probs"]).astype(np.float64)
        b4_safe = np.concatenate(agg_tk[tk]["b4_safe"]).astype(np.float64)
        b4_sust = np.concatenate(agg_tk[tk]["b4_sust"]).astype(np.float64)

        cur_s = dict(
            Probe2B=eval_probs(P2b, Y),
            FixedCLC=eval_probs(Pclc, Y),
            V1_Guard50=eval_probs(Pcal, Y),
            boot_v1_vs_2b=boot_diff_fast(P2b, Pcal, Y, SUB),
            boot_v1_vs_clc=boot_diff_fast(Pclc, Pcal, Y, SUB),
        )
        forecast_r = dict(
            Persistence={f"h{h}": eval_probs(Pcal[v4_m], yf_m[:, hi]) for hi, h in enumerate((1, 2, 4))},
            T3_Bal32_Gated_Ens={f"h{h}": eval_probs(sp[v4_m, hi, :], yf_m[:, hi]) for hi, h in enumerate((1, 2, 4))},
        )
        m_pn3 = (Pcal[v4_m, 3] >= 0.50)
        risk_r = dict(
            lveH4_predN3=eval_risk_bin(lve_m[m_pn3], rp[v4_m][m_pn3, 3]),
            aroH4_predN3=eval_risk_bin(aro_m[m_pn3], rp[v4_m][m_pn3, 1]),
            microH4_predN3=eval_risk_bin(mic_m[m_pn3], rp[v4_m][m_pn3, 1]),
        )
        sc_safe = dict(
            B1_FixedSWA=SWA[v4_m].astype(np.float64),
            B2_ConfSweep=Pcal[v4_m, 3],
            B4_ScalarLR=b4_safe[v4_m],
            T3_Bal32_Gated_joint=jp[v4_m, 0],
            Oracle=sn3_m.astype(np.float64),
        )
        sc_sust = dict(
            B1_FixedSWA=SWA[v4_m].astype(np.float64),
            B2_ConfSweep=Pcal[v4_m, 3],
            B4_ScalarLR=b4_sust[v4_m],
            T3_Bal32_Gated_joint=jp[v4_m, 1],
            Oracle=sun3_m.astype(np.float64),
        )
        safe_c = {mk: {f"rec_{int(rl*100)}": matched_recall_metrics(sc, sn3_m, Ym, aro_m, lve_m, rl, micro_aro=mic_m) for rl in (0.50, 0.70, 0.80)} for mk, sc in sc_safe.items()}
        sust_c = {mk: {f"rec_{int(rl*100)}": matched_recall_metrics(sc, sun3_m, Ym, aro_m, lve_m, rl, micro_aro=mic_m) for rl in (0.50, 0.70, 0.80)} for mk, sc in sc_sust.items()}
        boot_m = dict(
            T3_vs_B2=bootstrap_matched_recall(sc_safe["B2_ConfSweep"], sc_safe["T3_Bal32_Gated_joint"], sn3_m, aro_m, lve_m, SUBm, 0.70, micro_aro=mic_m),
            T3_vs_B4=bootstrap_matched_recall(sc_safe["B4_ScalarLR"], sc_safe["T3_Bal32_Gated_joint"], sn3_m, aro_m, lve_m, SUBm, 0.70, micro_aro=mic_m),
        )
        res["backbones"][tk] = dict(cur_staging=cur_s, forecast=forecast_r, risk=risk_r, safe_curves=safe_c, sust_curves=sust_c, bootstrap_rec70=boot_m)
        print(
            f"[MGH {tk}] N={res['n_records_evaluated']} | V1 MF1={cur_s['V1_Guard50']['macro_f1']*100:.2f}% | "
            f"R70 MacroACR={safe_c['T3_Bal32_Gated_joint']['rec_70']['acr']*100:.2f}% (vs B2 {safe_c['B2_ConfSweep']['rec_70']['acr']*100:.2f}%) | "
            f"R70 MicroACR={safe_c['T3_Bal32_Gated_joint']['rec_70']['micro_acr']*100:.2f}% (vs B2 {safe_c['B2_ConfSweep']['rec_70']['micro_acr']*100:.2f}%)",
            flush=True,
        )

    out_p = out_dir / "c2_physionet2018_mgh994_results.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    rcp = dict(
        status="SEALED_C2_PHYSIONET2018_MGH994",
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(time.monotonic() - t_all, 1),
        n_records=res["n_records_evaluated"],
        n_epochs=res["n_epochs_total"],
        c2_sha256=sha256_file(out_p),
    )
    (out_dir / "seal_receipt_c2_mgh994.json").write_text(json.dumps(rcp, indent=2), encoding="utf-8")
    print(f"[MGH C2 SEALED] Saved {out_p} & receipt", flush=True)


if __name__ == "__main__":
    main()
