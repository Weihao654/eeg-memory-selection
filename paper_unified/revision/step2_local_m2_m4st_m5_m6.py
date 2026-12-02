"""Step 2 (Local Revision Suite): M2, M4 (ST), M5 (Subgroup n & ST TTA Ensemble), M6 (Val-only rho/beta sweep & B4 31-d schema).

Strictly read-only over sealed caches and checkpoints; zero test_calls for hyperparameter sensitivity (fold0+fold1 val only).
Outputs saved to: D:/EEG/code/paper_unified/revision/local_m2_m4st_m5_m6_results.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
import torch.nn as nn

PHASE4_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase4")
R2_DIR = Path(r"D:\EEG\code\route2_generalization")
for p in (PHASE4_DIR, R2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from colab_backbones import CausalCBraModSleepNet, CausalTinySleepNet
from colab_phase4_utils import (
    apply_v1_static_align_guard50,
    boot_diff_fast,
    causal_logit_center_logits,
    compute_multihorizon_targets,
    eval_budget_nightly,
    eval_probs,
    recording_spans,
    softmax_np,
)
from colab_run_phase4_and_c1 import (
    _load_raw_fold,
    compute_phenotypes,
    fit_fold_baselines,
    prepare_st_fold_bundle,
)
from eval_tta_and_cpu_bench import (
    _run_2b_with_feat,
    run_causal_lame,
    run_causal_t3a,
)

CACHE_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\caches")
PREP_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\prepped")
PA_DIR = PREP_DIR / "part_a_cache"
P4_RES = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\outputs_local\phase4_sealed_results.json")
C2_RES = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\outputs_local\c2_physionet2018_mgh994_results.json")
R2E_RES = R2_DIR / "results" / "r2e_tta_and_cpu_bench" / "results.json"
OUT_JSON = Path(r"D:\EEG\code\paper_unified\revision\local_m2_m4st_m5_m6_results.json")


def run_m6_val_sensitivity() -> dict:
    """Strictly validation-only (fold0+fold1 val_*, test_calls = 0) sweep of Pillar 1 (beta, rho)."""
    tracks = ("sc_tiny", "sc_cbramod", "isruc_tiny", "isruc_cbramod")
    rhos = (0.0, 0.25, 0.50, 0.75, 1.0)
    betas = (0.10, 0.20, 0.30)
    out = {}

    for tk in tracks:
        val_Y_l, val_REC_l, val_Z2B_l = [], [], []
        val_Z_clc_l = []
        grid_Z: dict[tuple[float, float], list[np.ndarray]] = {(b, r): [] for b in betas for r in rhos}

        for f in (0, 1):
            d = _load_raw_fold(CACHE_DIR, tk, f)
            vY = d["val_Y"]
            vREC = np.array([f"f{f}_{r}" for r in d["val_REC"]])
            vZ2B = d["val_Z2B"]
            mu_tr, pi_tr = d["mu_train"], d["pi_train"]

            val_Y_l.append(vY)
            val_REC_l.append(vREC)
            val_Z2B_l.append(vZ2B)
            val_Z_clc_l.append(causal_logit_center_logits(vZ2B, vREC, beta=0.20).astype(np.float32))
            with np.errstate(divide="ignore", invalid="ignore"):
                for b in betas:
                    for r in rhos:
                        Zc, _ = apply_v1_static_align_guard50(vZ2B, vREC, mu_tr, pi_tr, beta=b, rho=r)
                        grid_Z[(b, r)].append(Zc)

        Y = np.concatenate(val_Y_l)
        REC = np.concatenate(val_REC_l)
        Z2B = np.concatenate(val_Z2B_l)
        Zclc = np.concatenate(val_Z_clc_l)
        phen = compute_phenotypes(Y, REC, REC)
        m_low5 = phen["low_n3_lt5"]
        n_low5_recs = len(set(REC[m_low5].tolist()))

        def _metrics(probs: np.ndarray) -> dict:
            ev = eval_probs(probs, Y)
            n3_fp_all = int(np.sum((probs.argmax(-1) == 3) & (Y != 3)))
            if m_low5.any():
                n3_fp_low5 = int(np.sum((probs[m_low5].argmax(-1) == 3) & (Y[m_low5] != 3)))
                n3_fp_low5_rate = float(n3_fp_low5 / int(np.sum(Y[m_low5] != 3)))
            else:
                n3_fp_low5 = 0
                n3_fp_low5_rate = 0.0
            return {
                "macro_f1": round(ev["macro_f1"] * 100.0, 3),
                "ce": round(ev["ce"], 4),
                "kappa": round(ev["kappa"], 4),
                "n3_fp_all": n3_fp_all,
                "low5_n_recs": n_low5_recs,
                "low5_n_epochs": int(m_low5.sum()),
                "low5_n3_fp": n3_fp_low5,
                "low5_n3_fp_pct": round(n3_fp_low5_rate * 100.0, 3),
            }

        tk_res = {
            "val_folds": [0, 1],
            "val_n_epochs": int(len(Y)),
            "val_n_recs": len(set(REC.tolist())),
            "val_low5_recs": n_low5_recs,
            "probe_2b": _metrics(softmax_np(Z2B.astype(np.float64))),
            "fixed_clc_b020": _metrics(softmax_np(Zclc.astype(np.float64))),
            "grid": {},
        }
        for b in betas:
            bkey = f"beta_{b:.2f}"
            tk_res["grid"][bkey] = {}
            for r in rhos:
                Zc = np.concatenate(grid_Z[(b, r)])
                tk_res["grid"][bkey][f"rho_{r:.2f}"] = _metrics(softmax_np(Zc.astype(np.float64)))
        out[tk] = tk_res
    return out


def run_m6_b4_inventory() -> dict:
    """Verify exact 31-d B4 feature vector = T1 (17-d) + T2 (14-d)."""
    shapes = {}
    for tk in ("sc_tiny", "isruc_cbramod"):
        dp = np.load(PREP_DIR / f"{tk}_f0_prep.npz", allow_pickle=False)
        d1, d2 = dp["tr_t1_raw"].shape[1], dp["tr_t2_raw"].shape[1]
        X = np.hstack([dp["tr_t1_raw"], dp["tr_t2_raw"]])
        shapes[tk] = {"t1_dim": int(d1), "t2_dim": int(d2), "b4_total_dim": int(X.shape[1])}
        assert X.shape[1] == 31

    schema = {
        "t1_instantaneous_and_welch_17d": [
            "0-4: Calibrated stage logits Z_cal[W,N1,N2,N3,REM] (5-d)",
            "5-9: Calibrated stage probs P_cal[W,N1,N2,N3,REM] (5-d)",
            "10: Predictive Shannon entropy H(P_cal) (1-d)",
            "11: Relative SWA power (0.5-4.0 Hz / 0.5-30 Hz) (1-d)",
            "12: Log absolute SWA power log(P_SWA + eps) (1-d)",
            "13: Relative high-frequency HF power (15-30 Hz / 0.5-30 Hz) (1-d)",
            "14: First difference d_SWA_rel = SWA_rel[t] - SWA_rel[t-1] (1-d)",
            "15: First difference d_SWA_abs = SWA_abs[t] - SWA_abs[t-1] (1-d)",
            "16: First difference d_HF_rel = HF_rel[t] - HF_rel[t-1] (1-d)",
        ],
        "t2_ultradian_and_homeostatic_clocks_14d": [
            "17: log(1 + min(cur_stage_bout_dur, 240)) (1-d)",
            "18: log(1 + min(n3_bout_dur, 120)) (1-d)",
            "19: Exponential moving average of P_cal(N3) (decay=0.8) (1-d)",
            "20-24: Nightly cumulative stage occupancy fractions p_cum[5] (5-d)",
            "25: Normalized time since last REM epoch min(since_rem,240)/240 (1-d)",
            "26: Normalized time since last N3 epoch min(since_n3,240)/240 (1-d)",
            "27: Normalized recording elapsed time t/1000 (1-d)",
            "28: Causal running z-score of SWA_rel (clipped [-4,4], active t>=5) (1-d)",
            "29: 5-min (10-epoch) local SWA_rel slope (1-d)",
            "30: 2-min (4-epoch) local HF_rel slope (1-d)",
        ],
    }
    return {"verified_shapes": shapes, "feature_schema_31d": schema}


def run_m4_st_and_m5_st_tta(device: torch.device) -> tuple[dict, dict]:
    """Compute Sleep-EDF-ST zero-shot B=40 budgeted closed-loop sim (M4)
    and 5-fold ensemble Causal T3A/LAME + Low-N3 FP + bootstrap (M5).
    """
    st_d = np.load(CACHE_DIR / "sleepedf_st_zeroshot.npz", allow_pickle=False)
    st_tgt = compute_multihorizon_targets(st_d["Y"], st_d["SWA_REL"], st_d["REC"], st_d["ORIG_IDX"])
    st_v4 = st_tgt["valid_h4"]

    Y_all = st_d["Y"]
    SUB_all = st_d["SUB"]
    REC_all = st_d["REC"]
    ORIG_all = st_d["ORIG_IDX"]

    Y_v = Y_all[st_v4]
    REC_v = REC_all[st_v4]
    r_aro4 = st_tgt["risk_y"][st_v4, 1].astype(np.int64)
    r_lve4 = st_tgt["risk_y"][st_v4, 3].astype(np.int64)
    sust_v = st_tgt["joint_y"][st_v4, 1].astype(np.int64)

    phen_st = compute_phenotypes(Y_all, REC_all, SUB_all)
    m_low5 = phen_st["low_n3_lt5"]

    spans_all = recording_spans(REC_all)
    spans_breaks = []
    for a, b in spans_all:
        orig = ORIG_all[a:b]
        br = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        spans_breaks.append((a, b, br))

    m4_st_out = {}
    m5_st_tta_out = {}

    specs = (
        ("sc_tiny", "st_tiny", "tiny", "tinysleepnet", R2_DIR / "results" / "r2a_tinysleepnet_sleepedf", lambda: CausalTinySleepNet(in_ch=2)),
        ("sc_cbramod", "st_cbramod", "cb", "cbramod", R2_DIR / "results" / "r2b_cbramod_pretrained_sleepedf", lambda: CausalCBraModSleepNet(in_ch=2)),
    )

    for tk, st_key, st_pfx, kind, ckpt_dir, cls_fn in specs:
        # ---- Part A: M4 B=40 Fixed-Threshold Sim on Sleep-EDF-ST ----
        b2_scores_f, b4_scores_f, t3_safe_f, t3_sust_f = [], [], [], []
        thr_b2_l, thr_b4_l, thr_t3s_l, thr_t3u_l = [], [], [], []
        per_fold_pack = {k: [] for k in ("B2_naive_p050", "B2_cal70", "B4_ScalarLR_cal70", "T3_Bal32_Safe_cal70", "T3_Bal32_Sust_cal70")}

        p2b_l, pclc_l, pcal_l, pt3a_l, plame_l = [], [], [], [], []
        max_z2b_diff = 0.0

        for f in range(5):
            prep_p = PREP_DIR / f"{tk}_f{f}_prep.npz"
            dp = np.load(prep_p, allow_pickle=False)
            d_raw = _load_raw_fold(CACHE_DIR, tk, f)
            dp_dict = {k: dp[k] for k in dp.files}
            dp_dict["tr_ORIG_IDX"] = d_raw["tr_ORIG_IDX"]

            st_b = prepare_st_fold_bundle(st_d, prep_p, st_pfx, f)
            fb = fit_fold_baselines(dp_dict, st_bundle=st_b)
            pa_arr = np.load(PA_DIR / f"{tk}_f{f}_T3_Bal32_Gated.npz", allow_pickle=False)
            pa_meta = json.loads((PA_DIR / f"{tk}_f{f}_T3_Bal32_Gated.json").read_text(encoding="utf-8"))

            b2_sc = st_b["P_cal"][st_v4, 3].astype(np.float64)
            b4_sc = fb["st"]["b4_safe"][st_v4].astype(np.float64)
            t3s_sc = pa_arr["st_joint_probs"][st_v4, 0].astype(np.float64)
            t3u_sc = pa_arr["st_joint_probs"][st_v4, 1].astype(np.float64)

            b2_scores_f.append(b2_sc)
            b4_scores_f.append(b4_sc)
            t3_safe_f.append(t3s_sc)
            t3_sust_f.append(t3u_sc)

            thr_b2_l.append(float(fb["thr_b2_cal70"]))
            thr_b4_l.append(float(fb["thr_b4_cal70"]))
            thr_t3s_l.append(float(pa_meta["thr_safe"]))
            thr_t3u_l.append(float(pa_meta["thr_sust"]))

            per_fold_pack["B2_naive_p050"].append((b2_sc, 0.50, Y_v, REC_v, r_aro4, r_lve4, sust_v))
            per_fold_pack["B2_cal70"].append((b2_sc, float(fb["thr_b2_cal70"]), Y_v, REC_v, r_aro4, r_lve4, sust_v))
            per_fold_pack["B4_ScalarLR_cal70"].append((b4_sc, float(fb["thr_b4_cal70"]), Y_v, REC_v, r_aro4, r_lve4, sust_v))
            per_fold_pack["T3_Bal32_Safe_cal70"].append((t3s_sc, float(pa_meta["thr_safe"]), Y_v, REC_v, r_aro4, r_lve4, sust_v))
            per_fold_pack["T3_Bal32_Sust_cal70"].append((t3u_sc, float(pa_meta["thr_sust"]), Y_v, REC_v, r_aro4, r_lve4, sust_v))

            # ---- Part B: M5 Recompute F2B from frozen Route-2 model for Causal T3A / LAME ----
            saved = torch.load(ckpt_dir / f"fold{f}_best.pt", map_location="cpu", weights_only=False)
            bb = cls_fn().to(device).eval()
            bb.load_state_dict(saved["model"], strict=True)
            cls_layer = bb.head if kind == "tinysleepnet" else bb.classifier
            W = cls_layer.weight.detach().cpu().numpy().astype(np.float64)
            b_vec = cls_layer.bias.detach().cpu().numpy().astype(np.float64)

            H_st = st_d[f"{st_pfx}_f{f}_H"]
            Z2B_cached = st_d[f"{st_pfx}_f{f}_Z2B"]
            feat_dim = 128 if kind == "tinysleepnet" else 256
            F2B = np.zeros((len(H_st), feat_dim), dtype=np.float32)
            Z2B_new = np.zeros((len(H_st), 5), dtype=np.float32)
            with torch.no_grad():
                for a, b, breaks in spans_breaks:
                    H_r = H_st[a:b]
                    for s, e in zip(breaks[:-1], breaks[1:]):
                        z_seg, f_seg = _run_2b_with_feat(H_r[s:e], bb, kind, device, use_amp=True)
                        Z2B_new[a + s : a + e] = z_seg
                        F2B[a + s : a + e] = f_seg
            max_z2b_diff = max(max_z2b_diff, float(np.max(np.abs(Z2B_new - Z2B_cached))))
            del bb
            if device.type == "cuda":
                torch.cuda.empty_cache()

            p2b_l.append(st_b["P_2b"].astype(np.float64))
            pclc_l.append(st_b["P_clc"].astype(np.float64))
            pcal_l.append(st_b["P_cal"].astype(np.float64))
            pt3a_l.append(run_causal_t3a(F2B, Z2B_cached, REC_all, W=W, b_vec=b_vec, M_f=20))
            plame_l.append(run_causal_lame(F2B, Z2B_cached, REC_all, win_len=20, knn_k=5, lam=1.0, n_iters=5))

        ens_pack = {
            "B2_naive_p050": [(np.mean(b2_scores_f, axis=0), 0.50, Y_v, REC_v, r_aro4, r_lve4, sust_v)],
            "B2_cal70": [(np.mean(b2_scores_f, axis=0), float(np.mean(thr_b2_l)), Y_v, REC_v, r_aro4, r_lve4, sust_v)],
            "B4_ScalarLR_cal70": [(np.mean(b4_scores_f, axis=0), float(np.mean(thr_b4_l)), Y_v, REC_v, r_aro4, r_lve4, sust_v)],
            "T3_Bal32_Safe_cal70": [(np.mean(t3_safe_f, axis=0), float(np.mean(thr_t3s_l)), Y_v, REC_v, r_aro4, r_lve4, sust_v)],
            "T3_Bal32_Sust_cal70": [(np.mean(t3_sust_f, axis=0), float(np.mean(thr_t3u_l)), Y_v, REC_v, r_aro4, r_lve4, sust_v)],
        }
        m4_st_out[st_key] = {
            "sc_train_thresholds_mean": {
                "b2_cal70": float(np.mean(thr_b2_l)),
                "b4_cal70": float(np.mean(thr_b4_l)),
                "t3_safe_cal70": float(np.mean(thr_t3s_l)),
                "t3_sust_cal70": float(np.mean(thr_t3u_l)),
            },
            "B40_cd1_ensemble": {k: eval_budget_nightly(v, 40, 1) for k, v in ens_pack.items()},
            "B40_cd1_per_fold_pooled": {k: eval_budget_nightly(v, 40, 1) for k, v in per_fold_pack.items()},
        }

        ens_probs = {
            "Probe2B": np.mean(p2b_l, axis=0),
            "FixedCLC": np.mean(pclc_l, axis=0),
            "V1_StaticAlign_Guard50": np.mean(pcal_l, axis=0),
            "CausalT3A": np.mean(pt3a_l, axis=0),
            "CausalLAME": np.mean(plame_l, axis=0),
        }
        st_m5 = {"max_z2b_cache_diff": round(max_z2b_diff, 6), "methods": {}}
        for mname, pr in ens_probs.items():
            ev = eval_probs(pr, Y_all)
            low5_fp = int(np.sum((pr[m_low5].argmax(-1) == 3) & (Y_all[m_low5] != 3))) if m_low5.any() else 0
            st_m5["methods"][mname] = {
                **ev,
                "low5_n3_fp": low5_fp,
                "low5_n_recs": len(set(REC_all[m_low5].tolist())),
                "low5_n_epochs": int(m_low5.sum()),
            }
        st_m5["boot_v1_vs_2b"] = boot_diff_fast(ens_probs["Probe2B"], ens_probs["V1_StaticAlign_Guard50"], Y_all, SUB_all)
        st_m5["boot_v1_vs_t3a"] = boot_diff_fast(ens_probs["CausalT3A"], ens_probs["V1_StaticAlign_Guard50"], Y_all, SUB_all)
        st_m5["boot_v1_vs_lame"] = boot_diff_fast(ens_probs["CausalLAME"], ens_probs["V1_StaticAlign_Guard50"], Y_all, SUB_all)
        m5_st_tta_out[st_key] = st_m5

    return m4_st_out, m5_st_tta_out


def run_m5_subgroups_and_r2e() -> dict:
    """Exact subgroup sample sizes (n_nights, n_epochs_full, n_epochs_h4, n_safe_n3_h4) for SC, ISRUC, ST
    + extract r2e 5-fold mean TTA summary for ST.
    """
    counts = {}
    for tk in ("sc_tiny", "isruc_tiny"):
        Y_l, SUB_l, REC_l, v4_l, j0_l = [], [], [], [], []
        for f in range(5):
            dp = np.load(PREP_DIR / f"{tk}_f{f}_prep.npz", allow_pickle=False)
            Y_l.append(dp["test_Y"])
            SUB_l.append(dp["test_SUB"])
            REC_l.append(dp["test_REC"])
            v4_l.append(dp["test_valid_h4"])
            j0_l.append(dp["test_joint_y"][:, 0].astype(np.int64))
        Y_all = np.concatenate(Y_l)
        SUB_all = np.concatenate(SUB_l)
        REC_all = np.concatenate(REC_l)
        v4 = np.concatenate(v4_l)
        safe_v = np.concatenate(j0_l)[v4]
        phen_full = compute_phenotypes(Y_all, REC_all, SUB_all)
        phen_v4 = compute_phenotypes(Y_all[v4], REC_all[v4], SUB_all[v4])

        tk_cnt = {
            "all": {
                "n_subs": len(set(SUB_all.tolist())),
                "n_nights": len(set(REC_all.tolist())),
                "n_epochs_all": int(len(Y_all)),
                "n_epochs_h4": int(v4.sum()),
                "n_safe_n3_h4": int(safe_v.sum()),
            },
            "median_frag_full_per_h": round(float(phen_full["median_frag_per_h"]), 3),
            "median_frag_h4_per_h": round(float(phen_v4["median_frag_per_h"]), 3),
        }
        for sg in ("low_se_lt70", "low_n3_lt5", "high_frag_ge_med"):
            mf, mv = phen_full[sg], phen_v4[sg]
            tk_cnt[sg] = {
                "n_nights_full": len(set(REC_all[mf].tolist())) if mf.any() else 0,
                "n_epochs_full": int(mf.sum()),
                "n_nights_h4": len(set(REC_all[v4][mv].tolist())) if mv.any() else 0,
                "n_epochs_h4": int(mv.sum()),
                "n_safe_n3_h4": int(safe_v[mv].sum()) if mv.any() else 0,
            }
        counts[tk] = tk_cnt

    # ST
    st_d = np.load(CACHE_DIR / "sleepedf_st_zeroshot.npz", allow_pickle=False)
    st_tgt = compute_multihorizon_targets(st_d["Y"], st_d["SWA_REL"], st_d["REC"], st_d["ORIG_IDX"])
    Y_st, SUB_st, REC_st, v4_st = st_d["Y"], st_d["SUB"], st_d["REC"], st_tgt["valid_h4"]
    safe_st = st_tgt["joint_y"][v4_st, 0].astype(np.int64)
    phen_full_st = compute_phenotypes(Y_st, REC_st, SUB_st)
    phen_v4_st = compute_phenotypes(Y_st[v4_st], REC_st[v4_st], SUB_st[v4_st])
    st_cnt = {
        "all": {
            "n_subs": len(set(SUB_st.tolist())),
            "n_nights": len(set(REC_st.tolist())),
            "n_epochs_all": int(len(Y_st)),
            "n_epochs_h4": int(v4_st.sum()),
            "n_safe_n3_h4": int(safe_st.sum()),
        },
        "median_frag_full_per_h": round(float(phen_full_st["median_frag_per_h"]), 3),
        "median_frag_h4_per_h": round(float(phen_v4_st["median_frag_per_h"]), 3),
    }
    for sg in ("low_se_lt70", "low_n3_lt5", "high_frag_ge_med"):
        mf, mv = phen_full_st[sg], phen_v4_st[sg]
        st_cnt[sg] = {
            "n_nights_full": len(set(REC_st[mf].tolist())) if mf.any() else 0,
            "n_epochs_full": int(mf.sum()),
            "n_nights_h4": len(set(REC_st[v4_st][mv].tolist())) if mv.any() else 0,
            "n_epochs_h4": int(mv.sum()),
            "n_safe_n3_h4": int(safe_st[mv].sum()) if mv.any() else 0,
        }
    counts["sleepedf_st"] = st_cnt

    # Check exact parity with sealed phase4_sealed_results.json
    sealed = json.loads(P4_RES.read_text(encoding="utf-8"))
    for tk in ("sc_tiny", "isruc_tiny"):
        for sg in ("low_se_lt70", "low_n3_lt5", "high_frag_ge_med"):
            assert counts[tk][sg]["n_epochs_h4"] == sealed["tracks"][tk]["subgroups"][sg]["n_epochs"]
            assert counts[tk][sg]["n_safe_n3_h4"] == sealed["tracks"][tk]["subgroups"][sg]["n_safe_n3"]

    r2e = json.loads(R2E_RES.read_text(encoding="utf-8"))
    st_5fold_mean = {
        k: r2e["tta_benchmarks"][k]["five_fold_mean"]
        for k in ("r2d_tinysleepnet_st", "r2d_cbramod_st")
    }
    return {"subgroup_counts": counts, "r2e_st_five_fold_mean": st_5fold_mean}


def run_m2_diagnostic() -> dict:
    """Side-by-side MGH-994 Sustained-N3 failure diagnostic (ISRUC-Tiny vs ISRUC-CBraMod)."""
    c2 = json.loads(C2_RES.read_text(encoding="utf-8"))
    diag = {}
    for tk in ("isruc_tiny", "isruc_cbramod"):
        b = c2["backbones"][tk]
        diag[tk] = {
            "cur_staging_v1_mf1": b["cur_staging"]["V1_Guard50"]["macro_f1"],
            "risk_pred_n3_ge_050": b["risk"],
            "sust_curves": {
                m: {rk: b["sust_curves"][m][rk] for rk in ("rec_50", "rec_70", "rec_80")}
                for m in ("B2_ConfSweep", "B4_ScalarLR", "T3_Bal32_Gated_joint")
            },
            "bootstrap_rec70_safe": b["bootstrap_rec70"],
        }
    return diag


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Step 2 Local Revision] device={dev}", flush=True)

    m6_val = run_m6_val_sensitivity()
    print("[1/5] M6 val-only (test_calls=0) rho/beta sweep complete.", flush=True)

    m6_b4 = run_m6_b4_inventory()
    print("[2/5] M6 B4 31-d feature inventory verified.", flush=True)

    m5_sub = run_m5_subgroups_and_r2e()
    print("[3/5] M5 subgroup counts (verified against sealed JSON) + R2-E ST means extracted.", flush=True)

    m4_st, m5_st_tta = run_m4_st_and_m5_st_tta(dev)
    print("[4/5] M4 ST B=40 sim + M5 ST 5-fold ensemble Causal T3A/LAME complete.", flush=True)

    m2_diag = run_m2_diagnostic()
    print("[5/5] M2 ISRUC-Tiny vs CBraMod MGH-994 Sustained-N3 diagnostic extracted.", flush=True)

    res = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_calls_for_m6_sweep": 0,
        "m2_tiny_vs_cbramod_mgh_diagnostic": m2_diag,
        "m4_sleepedf_st_b40": m4_st,
        "m5_subgroups_and_r2e": m5_sub,
        "m5_st_ensemble_tta": m5_st_tta,
        "m6_val_rho_beta_sweep": m6_val,
        "m6_b4_31d_inventory": m6_b4,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {res['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
