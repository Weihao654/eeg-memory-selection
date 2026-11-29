"""Phase 1A Step 3 (Gate 1A-3): mu_train-Gated, Composition-Adjusted M_train, and Scarce-Class-Guarded Adaptive beta_t.

Strictly zero-leakage (fold0 + fold1 train -> val only, test_calls = 0):
Evaluates across all 4 frozen backbone x cohort tracks (Sleep-EDF-SC TinySleepNet, Sleep-EDF-SC CBraMod,
ISRUC-S1 TinySleepNet, ISRUC-S1 CBraMod) PLUS the 12 N3<5% nights inside Sleep-EDF-SC val (6 in f0, 6 in f1).

Variants tested (all strictly causal, t >= 20, zero future leakage):
- Stage1_Probe2B          : beta = 0
- Stage2_FixedCLC         : z_cal = z - 0.20 * cent(z_bar)
- V1_StaticMu_Align       : z_cal = z - 0.20 * (cent(z_bar) - cent(mu_train))
- V2a_StaticMu_GatedRaw   : d_t = ||cent(z_bar) - cent(mu_train)||_2, beta_t = 0.20 * sig(g*(d_t - tau)), z - beta_t * cent(z_bar)
- V2b_StaticMu_GatedAlign : same beta_t, z - beta_t * (cent(z_bar) - cent(mu_train))
- V3a_CompAdj_Fixed020    : mu_exp_t = p_bar_2b @ M_train, delta_t = cent(z_bar) - cent(mu_exp_t), z - 0.20 * delta_t
- V3b_CompAdj_Fixed035    : z - 0.35 * delta_t (stronger pure drift removal)
- V3c_CompAdj_Gated       : d_t = ||delta_t||_2, beta_t = 0.35 * sig(g*(d_t - tau)), z - beta_t * delta_t
- V4_ScarceGuard          : Anti-hallucination guard attenuating negative delta_t[c] (which would boost c)
                            when cumulative p_bar[c] < rho * pi_train[c], applied to FixedCLC / V1 / V3a.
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

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from common_m2_eval import eval_probs, recording_spans, softmax_np


CACHE_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\caches")
OUT_JSON = Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\adaptive_beta_results.json")


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _cent(v: np.ndarray) -> np.ndarray:
    return v - v.mean(axis=-1, keepdims=True)


def run_adaptive_variant(
    Z2B: np.ndarray,
    REC: np.ndarray,
    mu_train: np.ndarray,
    M_train: np.ndarray,
    pi_train: np.ndarray,
    *,
    mode: str,
    beta_max: float = 0.20,
    tau_d: float = 0.50,
    gamma: float = 5.0,
    rho_scarce: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Run strictly causal adaptive logit centering for t >= 20 on cached logits."""
    Z_cal = Z2B.astype(np.float64).copy()
    P_2b = softmax_np(Z2B.astype(np.float64))
    mu_c = _cent(mu_train.astype(np.float64)[None, :])[0]
    M_64 = M_train.astype(np.float64)
    pi_64 = np.maximum(pi_train.astype(np.float64), 1e-6)

    norms_static, norms_comp, betas_used = [], [], []

    for a, b in recording_spans(REC):
        L = b - a
        if L <= 20:
            continue
        Zr = Z2B[a:b].astype(np.float64)
        Pr = P_2b[a:b]
        counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
        z_bar = np.cumsum(Zr, axis=0) / counts  # [L, 5]
        p_bar = np.cumsum(Pr, axis=0) / counts  # [L, 5]

        zc_bar = _cent(z_bar[20:])  # [L-20, 5]
        pb_tail = p_bar[20:]        # [L-20, 5]

        d_static = zc_bar - mu_c[None, :]
        n_static = np.linalg.norm(d_static, axis=-1)
        mu_exp = pb_tail @ M_64
        d_comp = zc_bar - _cent(mu_exp)
        n_comp = np.linalg.norm(d_comp, axis=-1)

        norms_static.append(n_static)
        norms_comp.append(n_comp)

        if mode == "probe2b":
            continue
        elif mode == "fixed_clc":
            delta = zc_bar
            beta_vec = np.full((len(zc_bar), 1), beta_max, dtype=np.float64)
        elif mode == "static_align":
            delta = d_static
            beta_vec = np.full((len(zc_bar), 1), beta_max, dtype=np.float64)
        elif mode == "static_gated_raw":
            delta = zc_bar
            beta_vec = (beta_max * _sigmoid(gamma * (n_static - tau_d)))[:, None]
        elif mode == "static_gated_align":
            delta = d_static
            beta_vec = (beta_max * _sigmoid(gamma * (n_static - tau_d)))[:, None]
        elif mode == "comp_fixed":
            delta = d_comp
            beta_vec = np.full((len(zc_bar), 1), beta_max, dtype=np.float64)
        elif mode == "comp_gated":
            delta = d_comp
            beta_vec = (beta_max * _sigmoid(gamma * (n_comp - tau_d)))[:, None]
        elif mode == "comp_gated_raw":
            delta = zc_bar
            beta_vec = (beta_max * _sigmoid(gamma * (n_comp - tau_d)))[:, None]
        else:
            raise ValueError(mode)

        if rho_scarce > 0.0:
            # Anti-hallucination guard: only when delta[c] < 0 (subtracting boosts c) and p_bar[c] < rho * pi_train[c]
            thresh = rho_scarce * pi_64[None, :]
            ratio = np.clip(pb_tail / thresh, 0.0, 1.0)
            damp = np.where((delta < 0.0) & (pb_tail < thresh), ratio, 1.0)
            delta = delta * damp

        betas_used.append(beta_vec[:, 0])
        Z_cal[a + 20 : b] = Zr[20:] - beta_vec * delta

    ns = np.concatenate(norms_static) if norms_static else np.zeros(1)
    nc = np.concatenate(norms_comp) if norms_comp else np.zeros(1)
    bu = np.concatenate(betas_used) if betas_used else np.zeros(1)
    diag = dict(
        norm_static_q=[float(np.percentile(ns, q)) for q in (10, 50, 90)],
        norm_comp_q=[float(np.percentile(nc, q)) for q in (10, 50, 90)],
        beta_mean=float(bu.mean()),
    )
    return Z_cal, diag


def boot_diff_fast(probs_a: np.ndarray, probs_b: np.ndarray, y: np.ndarray, subs: np.ndarray, seed: int = 20261118) -> dict:
    uniq = sorted(set(subs.tolist()))
    sub_idx = [np.flatnonzero(subs == s) for s in uniq]
    yp_a = probs_a.argmax(axis=-1)
    yp_b = probs_b.argmax(axis=-1)

    cm_a = np.stack([np.bincount(y[idx] * 5 + yp_a[idx], minlength=25).reshape(5, 5) for idx in sub_idx])
    cm_b = np.stack([np.bincount(y[idx] * 5 + yp_b[idx], minlength=25).reshape(5, 5) for idx in sub_idx])
    ce_a = np.array([-np.log(np.clip(probs_a[idx, y[idx]], 1e-12, 1.0)).sum() for idx in sub_idx])
    ce_b = np.array([-np.log(np.clip(probs_b[idx, y[idx]], 1e-12, 1.0)).sum() for idx in sub_idx])
    cnt_s = np.array([len(idx) for idx in sub_idx], dtype=np.float64)

    def _mf1_from_cm(cm: np.ndarray) -> float:
        tp = np.diag(cm).astype(np.float64)
        denom = 2.0 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
        return float(np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0).mean())

    wins_mf1 = sum(int(_mf1_from_cm(cm_b[i]) > _mf1_from_cm(cm_a[i])) for i in range(len(uniq)))
    wins_ce = sum(int(ce_b[i] < ce_a[i]) for i in range(len(uniq)))
    rng = np.random.default_rng(seed)
    dm, dce = [], []
    for _ in range(2000):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        cma = cm_a[draw].sum(axis=0)
        cmb = cm_b[draw].sum(axis=0)
        tot = cnt_s[draw].sum()
        dm.append((_mf1_from_cm(cmb) - _mf1_from_cm(cma)) * 100.0)
        dce.append((ce_b[draw].sum() - ce_a[draw].sum()) / tot)
    return dict(
        wins_mf1=f"{wins_mf1}/{len(uniq)}",
        dmf1_mean=float(np.mean(dm)),
        dmf1_ci=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
        p_mf1_pos=float(np.mean(np.array(dm) > 0.0)),
        wins_ce=f"{wins_ce}/{len(uniq)}",
        dce_mean=float(np.mean(dce)),
        dce_ci=[float(np.percentile(dce, 2.5)), float(np.percentile(dce, 97.5))],
        p_ce_imp=float(np.mean(np.array(dce) < 0.0)),
    )


def eval_track_variant(cache_prefix: str, **kw) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    P_list, Y_list, SUB_list, REC_list = [], [], [], []
    diags = []
    for fold in (0, 1):
        d = np.load(CACHE_DIR / f"{cache_prefix}_f{fold}.npz", allow_pickle=False)
        Z_cal, dg = run_adaptive_variant(
            d["val_Z2B"], d["val_REC"], d["mu_train"], d["M_train"], d["pi_train"], **kw
        )
        P_list.append(softmax_np(Z_cal))
        Y_list.append(d["val_Y"])
        SUB_list.append(d["val_SUB"])
        REC_list.append(d["val_REC"])
        diags.append(dg)
    P = np.concatenate(P_list, axis=0)
    Y = np.concatenate(Y_list, axis=0)
    SUB = np.concatenate(SUB_list, axis=0)
    REC = np.concatenate(REC_list, axis=0)
    res = eval_probs(P, Y)
    mean_diag = dict(
        norm_static_q=np.round(np.mean([x["norm_static_q"] for x in diags], axis=0), 3).tolist(),
        norm_comp_q=np.round(np.mean([x["norm_comp_q"] for x in diags], axis=0), 3).tolist(),
        beta_mean=round(float(np.mean([x["beta_mean"] for x in diags])), 4),
    )
    return P, Y, SUB, REC, res, mean_diag


def low_n3_metrics(P: np.ndarray, Y: np.ndarray, REC: np.ndarray) -> dict:
    spans = recording_spans(REC)
    mask = np.zeros(len(Y), dtype=bool)
    n3_fp_per_rec = []
    ce_recs = []
    for a, b in spans:
        if 100.0 * float(np.mean(Y[a:b] == 3)) < 5.0:
            mask[a:b] = True
            yp = P[a:b].argmax(axis=-1)
            n3_fp_per_rec.append(int(np.sum((yp == 3) & (Y[a:b] != 3))))
            ce_recs.append(float(-np.log(np.clip(P[a:b, Y[a:b]], 1e-12, 1.0)).mean()))
    res = eval_probs(P[mask], Y[mask])
    res["n_low5_recs"] = len(n3_fp_per_rec)
    res["n3_fp_total"] = int(sum(n3_fp_per_rec))
    res["n3_fp_mean_per_night"] = float(np.mean(n3_fp_per_rec)) if n3_fp_per_rec else 0.0
    res["mean_rec_ce"] = float(np.mean(ce_recs)) if ce_recs else 0.0
    return res


def main() -> None:
    t0 = time.monotonic()
    tracks = [
        ("sc_tiny", "SC TinySleepNet"),
        ("sc_cbramod", "SC CBraMod"),
        ("isruc_tiny", "ISRUC TinySleepNet"),
        ("isruc_cbramod", "ISRUC CBraMod"),
    ]

    # First print norm distributions across all 4 tracks
    print("=== [Gate 1A-3] Norm Quantiles [p10, p50, p90] on fold0+fold1 val ===", flush=True)
    for pf, lbl in tracks:
        _, _, _, _, _, dg = eval_track_variant(pf, mode="probe2b")
        print(f"  {lbl:20s} | d_static={dg['norm_static_q']} | d_comp={dg['norm_comp_q']}", flush=True)

    configs = [
        ("Stage1_Probe2B", dict(mode="probe2b", beta_max=0.0, rho_scarce=0.0)),
        ("Stage2_FixedCLC_b020", dict(mode="fixed_clc", beta_max=0.20, rho_scarce=0.0)),
        ("Stage2_FixedCLC_Guard30", dict(mode="fixed_clc", beta_max=0.20, rho_scarce=0.30)),
        ("Stage2_FixedCLC_Guard50", dict(mode="fixed_clc", beta_max=0.20, rho_scarce=0.50)),
        ("V1_StaticAlign_b020", dict(mode="static_align", beta_max=0.20, rho_scarce=0.0)),
        ("V1_StaticAlign_Guard50", dict(mode="static_align", beta_max=0.20, rho_scarce=0.50)),
        ("V2a_StaticGatedRaw_t06", dict(mode="static_gated_raw", beta_max=0.20, tau_d=0.60, gamma=6.0, rho_scarce=0.0)),
        ("V2a_StaticGatedRaw_t08", dict(mode="static_gated_raw", beta_max=0.20, tau_d=0.80, gamma=6.0, rho_scarce=0.0)),
        ("V2b_StaticGatedAlign_t06", dict(mode="static_gated_align", beta_max=0.20, tau_d=0.60, gamma=6.0, rho_scarce=0.0)),
        ("V2b_StaticGatedAlign_t08", dict(mode="static_gated_align", beta_max=0.20, tau_d=0.80, gamma=6.0, rho_scarce=0.0)),
        ("V3a_CompAdj_b020", dict(mode="comp_fixed", beta_max=0.20, rho_scarce=0.0)),
        ("V3b_CompAdj_b035", dict(mode="comp_fixed", beta_max=0.35, rho_scarce=0.0)),
        ("V3b_CompAdj_b035_G50", dict(mode="comp_fixed", beta_max=0.35, rho_scarce=0.50)),
        ("V3c_CompGated_t035_b035", dict(mode="comp_gated", beta_max=0.35, tau_d=0.35, gamma=8.0, rho_scarce=0.50)),
        ("V3c_CompGated_t045_b035", dict(mode="comp_gated", beta_max=0.35, tau_d=0.45, gamma=8.0, rho_scarce=0.50)),
        ("V3d_CompGatedRaw_t035_b025", dict(mode="comp_gated_raw", beta_max=0.25, tau_d=0.35, gamma=8.0, rho_scarce=0.30)),
        ("V3d_CompGatedRaw_t045_b025", dict(mode="comp_gated_raw", beta_max=0.25, tau_d=0.45, gamma=8.0, rho_scarce=0.30)),
    ]

    all_res: dict = {pf: {} for pf, _ in tracks}
    low_n3_res: dict = {}
    prob_cache: dict = {pf: {} for pf, _ in tracks}
    meta_cache: dict = {}

    for name, kw in configs:
        for pf, _ in tracks:
            P, Y, SUB, REC, res, dg = eval_track_variant(pf, **kw)
            prob_cache[pf][name] = P
            meta_cache[pf] = (Y, SUB, REC)
            all_res[pf][name] = dict(metrics=res, diag=dg)
            if pf == "sc_tiny":
                low_n3_res[name] = low_n3_metrics(P, Y, REC)

    print("\n=== [Gate 1A-3] 4-Track Summary: MF1% (CE) ===", flush=True)
    header = f"  {'Variant':28s} | {'SC Tiny':16s} | {'SC N3<5% (FP)':17s} | {'SC CBraMod':16s} | {'ISRUC Tiny':16s} | {'ISRUC CBraMod':16s}"
    print(header, flush=True)
    for name, _ in configs:
        cols = []
        for pf, _ in tracks:
            m = all_res[pf][name]["metrics"]
            cols.append(f"{m['macro_f1']*100:6.2f}%({m['ce']:.3f})")
        ln = low_n3_res[name]
        ln_str = f"{ln['macro_f1']*100:5.2f}%({ln['ce']:.3f},{ln['n3_fp_total']:3d})"
        print(f"  {name:28s} | {cols[0]:16s} | {ln_str:17s} | {cols[1]:16s} | {cols[2]:16s} | {cols[3]:16s}", flush=True)

    # Bootstrap comparisons for top promising variants vs Probe2B and vs FixedCLC
    focus = [
        "Stage2_FixedCLC_b020",
        "Stage2_FixedCLC_Guard30",
        "V1_StaticAlign_Guard50",
        "V3b_CompAdj_b035_G50",
        "V3c_CompGated_t035_b035",
        "V3d_CompGatedRaw_t035_b025",
    ]
    boot_summary = {}
    for name in focus:
        boot_summary[name] = {}
        for pf, _ in tracks:
            Y, SUB, _ = meta_cache[pf]
            P_c = prob_cache[pf][name]
            P_2b = prob_cache[pf]["Stage1_Probe2B"]
            P_clc = prob_cache[pf]["Stage2_FixedCLC_b020"]
            boot_summary[name][pf] = dict(
                vs_probe2b=boot_diff_fast(P_2b, P_c, Y, SUB),
                vs_fixed_clc=boot_diff_fast(P_clc, P_c, Y, SUB),
            )

    payload = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=0,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        tracks=all_res,
        sc_tiny_low_n3_lt5=low_n3_res,
        bootstrap=boot_summary,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Gate 1A-3 DONE] Saved {OUT_JSON} ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
