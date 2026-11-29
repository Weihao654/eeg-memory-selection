"""Track R2-F: Validation-Only Component/Threshold Ablations & Clinical Extreme-Subgroup Stress Test.

Zero retraining, zero mutation of prior sealed evidence or checkpoints:
1. Item 1 (Validation-Only, test_calls=0, 12 converged NeurDuo-Small subjects, 28,680 epochs):
   Online Balanced-32 component ablation across Unsupervised (alpha=0.15 on CLC) & Oracle Gate 1 (alpha=0.30 on 2B):
   - Full Balanced-32 (centered keys, 5 class buckets q_c=6, max-cosine redundancy eviction, 2 entropy slots)
   - w/o Key Centering (raw l2-normalized H)
   - w/o Redundancy Eviction (within-bucket FIFO eviction)
   - w/o Entropy Slots (M=30, q_ent=0; and capacity-matched M=32 with 2 FIFO overflow slots)
   - w/o Class Buckets (plain FIFO-32)
2. Item 2 (Validation-Only, test_calls=0, 12 converged NeurDuo-Small subjects, 28,680 epochs):
   CLC sleep-onset protection skip duration ablation: skip first k in {0, 10, 20, 40} epochs (0, 5, 10, 20 min),
   evaluating Overall, First 10 min (t_idx < 20, 460 epochs), and Q1 (0-25% of each night).
3. Item 3 (Clinical Extreme Sleep-Architecture Stress Test, 0 retrain):
   ISRUC-S1 (82 clinical patients, 73,692 epochs) and Sleep-EDF-ST (22 subjects, 44 nights, 42,467 epochs)
   stratified strictly by ground-truth hypnogram phenotypes:
   - Low Sleep Efficiency (SE < 70%) vs Preserved SE (SE >= 70%)
   - N3 Deep-Sleep Deficiency (N3 < 5%) vs N3 >= 5%
   - High Sleep Fragmentation (transitions/h >= cohort median) vs < median
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch

from common_m2_eval import (
    causal_logit_center_logits,
    eval_probs,
    evict_most_redundant,
    recording_spans,
    sha256_file,
    softmax_np,
)
from eval_tta_and_cpu_bench import (
    boot_diff_fast,
    extract_isruc_fold,
    extract_st_fold,
)
from eval_zero_shot_sleepedf_st import load_sleepedf_st_recordings
from train_eval_cbramod_sleepedf import CausalCBraModSleepNet
from train_eval_isruc_s1 import ISRUCCache, build_isruc_s1_splits
from train_eval_tinysleepnet_sleepedf import CausalTinySleepNet


R2_ROOT = Path(r"D:\EEG\code\route2_generalization")
RES_ROOT = R2_ROOT / "results"
OUT_DIR = RES_ROOT / "r2f_ablations_and_subgroups"
M1_EV = Path(r"D:\EEG\code\m1_memory_development\experiments\m1\evidence")


def run_ablation_bank_unsup(
    H: np.ndarray,
    Z_clc: np.ndarray,
    REC: np.ndarray,
    *,
    use_key_centering: bool = True,
    use_class_buckets: bool = True,
    use_redundancy_eviction: bool = True,
    ent_mode: str = "entropy2",  # "entropy2", "none_m30", "fifo2_m32"
    M: int = 32,
    K: int = 16,
    tau: float = 0.1,
    alpha: float = 0.15,
) -> np.ndarray:
    P_clc = softmax_np(Z_clc)
    ent = -(P_clc * np.log(np.clip(P_clc, 1e-12, 1.0))).sum(axis=-1)
    Z_mem = Z_clc.astype(np.float64).copy()

    per_cls_q = 6
    ent_q = 2 if ent_mode in ("entropy2", "fifo2_m32") else 0

    for a, b in recording_spans(REC):
        L = b - a
        if L <= 20:
            continue
        H_seg = H[a:b].astype(np.float64)
        if use_key_centering:
            counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
            mu_h = np.cumsum(H_seg, axis=0) / counts
            Hk = H_seg - 0.5 * mu_h
        else:
            Hk = H_seg
        Hk = Hk / np.maximum(np.linalg.norm(Hk, axis=-1, keepdims=True), 1e-12)
        sim = Hk @ Hk.T
        Pr = P_clc[a:b]
        Zr = Z_clc[a:b]
        er = ent[a:b]

        bank: list[int] = []
        cls_banks: list[list[int]] = [[] for _ in range(5)]
        extra_bank: list[int] = []

        for t in range(20, L):
            new_s = t - 20
            if not use_class_buckets:
                bank.append(new_s)
                if len(bank) > M:
                    if use_redundancy_eviction:
                        evict_most_redundant(bank, sim)
                    else:
                        bank.pop(0)
            else:
                c = int(Pr[new_s].argmax())
                cls_banks[c].append(new_s)
                if len(cls_banks[c]) > per_cls_q:
                    if use_redundancy_eviction:
                        evict_most_redundant(cls_banks[c], sim)
                    else:
                        cls_banks[c].pop(0)
                if ent_q > 0:
                    extra_bank.append(new_s)
                    if len(extra_bank) > ent_q:
                        if ent_mode == "entropy2":
                            worst = int(np.argmin([er[idx] for idx in extra_bank]))
                            extra_bank.pop(worst)
                        else:
                            extra_bank.pop(0)
                bank = [idx for cb in cls_banks for idx in cb] + extra_bank

            if not bank:
                continue
            b_arr = np.array(bank, dtype=np.int64)
            s_vec = sim[t, b_arr]
            if len(b_arr) > K:
                top_l = np.argpartition(-s_vec, K - 1)[:K]
                sel_idx = b_arr[top_l]
                sel_sim = s_vec[top_l]
            else:
                sel_idx = b_arr
                sel_sim = s_vec

            w = softmax_np(sel_sim / tau)
            z_ret = w @ Zr[sel_idx]
            z_ret = z_ret - z_ret.mean()
            Z_mem[a + t] = z_ret

    return softmax_np((1.0 - alpha) * Z_clc + alpha * Z_mem)


def run_ablation_bank_oracle(
    H: np.ndarray,
    P_2b: np.ndarray,
    Y: np.ndarray,
    REC: np.ndarray,
    *,
    use_key_centering: bool = False,
    use_class_buckets: bool = True,
    use_redundancy_eviction: bool = True,
    extra_mode: str = "fifo2_m32",  # "fifo2_m32", "none_m30", "entropy2_m32"
    M: int = 32,
    K: int = 16,
    tau: float = 0.1,
    alpha: float = 0.30,
) -> np.ndarray:
    out = P_2b.astype(np.float64).copy()
    ent = -(P_2b * np.log(np.clip(P_2b, 1e-12, 1.0))).sum(axis=-1)
    eye5 = np.eye(5, dtype=np.float64)
    per_cls_q = 6
    extra_q = 2 if extra_mode in ("fifo2_m32", "entropy2_m32") else 0

    for a, b in recording_spans(REC):
        L = b - a
        if L <= 20:
            continue
        H_seg = H[a:b].astype(np.float64)
        if use_key_centering:
            counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
            mu_h = np.cumsum(H_seg, axis=0) / counts
            Hk = H_seg - 0.5 * mu_h
        else:
            Hk = H_seg
        Hk = Hk / np.maximum(np.linalg.norm(Hk, axis=-1, keepdims=True), 1e-12)
        sim = Hk @ Hk.T
        Yr = Y[a:b]
        Pr = P_2b[a:b]
        er = ent[a:b]

        bank: list[int] = []
        cls_banks: list[list[int]] = [[] for _ in range(5)]
        extra_bank: list[int] = []

        for t in range(20, L):
            new_s = t - 20
            if not use_class_buckets:
                bank.append(new_s)
                if len(bank) > M:
                    if use_redundancy_eviction:
                        evict_most_redundant(bank, sim)
                    else:
                        bank.pop(0)
            else:
                c_true = int(Yr[new_s])
                cls_banks[c_true].append(new_s)
                if len(cls_banks[c_true]) > per_cls_q:
                    if use_redundancy_eviction:
                        evict_most_redundant(cls_banks[c_true], sim)
                    else:
                        cls_banks[c_true].pop(0)
                if extra_q > 0:
                    extra_bank.append(new_s)
                    if len(extra_bank) > extra_q:
                        if extra_mode == "entropy2_m32":
                            worst = int(np.argmin([er[idx] for idx in extra_bank]))
                            extra_bank.pop(worst)
                        else:
                            extra_bank.pop(0)
                bank = [idx for cb in cls_banks for idx in cb] + extra_bank

            if not bank:
                continue
            b_arr = np.array(bank, dtype=np.int64)
            s_vec = sim[t, b_arr]
            if len(b_arr) > K:
                top_l = np.argpartition(-s_vec, K - 1)[:K]
                sel_idx = b_arr[top_l]
                sel_sim = s_vec[top_l]
            else:
                sel_idx = b_arr
                sel_sim = s_vec
            w = softmax_np(sel_sim / tau)
            p_ret = w @ eye5[Yr[sel_idx]]
            out[a + t] = (1.0 - alpha) * Pr[t] + alpha * p_ret
    return out


def eval_clc_onset_threshold(Z2B: np.ndarray, Y: np.ndarray, SUB: np.ndarray, REC: np.ndarray) -> dict:
    """Evaluate CLC sleep-onset protection skip length k_skip in {0, 10, 20, 40} epochs."""
    spans = recording_spans(REC)
    N = len(Y)
    first10_mask = np.zeros(N, dtype=bool)
    q1_mask = np.zeros(N, dtype=bool)
    for a, b in spans:
        L = b - a
        first10_mask[a : min(b, a + 20)] = True
        q1_end = a + max(1, L // 4)
        q1_mask[a:q1_end] = True

    def _wake_recall(probs: np.ndarray, y_sub: np.ndarray) -> float:
        yp = probs.argmax(axis=-1)
        w_mask = y_sub == 0
        return float((yp[w_mask] == 0).mean()) if w_mask.any() else float("nan")

    probs_by_k = {}
    out = dict(
        n_epochs_total=int(N),
        n_epochs_first10m=int(first10_mask.sum()),
        n_epochs_q1=int(q1_mask.sum()),
        first10m_wake_frac=float((Y[first10_mask] == 0).mean()),
        q1_wake_frac=float((Y[q1_mask] == 0).mean()),
        overall_wake_frac=float((Y == 0).mean()),
        variants={},
    )

    # Probe 2B reference (no CLC)
    P_2b = softmax_np(Z2B)
    probs_by_k["no_clc"] = P_2b

    for k_skip in (0, 10, 20, 40):
        Z_cal = Z2B.astype(np.float64).copy()
        for a, b in spans:
            L = b - a
            if L <= k_skip:
                continue
            counts = np.arange(1, L + 1, dtype=np.float64)[:, None]
            rm = np.cumsum(Z_cal[a:b], axis=0) / counts
            Z_cal[a + k_skip : b] = Z_cal[a + k_skip : b] - 0.20 * (rm[k_skip:] - rm[k_skip:].mean(axis=1, keepdims=True))
        P_cal = softmax_np(Z_cal)
        probs_by_k[f"skip_{k_skip}"] = P_cal

        ov = eval_probs(P_cal, Y)
        f10 = eval_probs(P_cal[first10_mask], Y[first10_mask])
        q1 = eval_probs(P_cal[q1_mask], Y[q1_mask])
        out["variants"][f"skip_{k_skip}"] = dict(
            skip_epochs=k_skip,
            skip_minutes=k_skip * 0.5,
            overall=ov,
            first10m=dict(
                macro_f1=f10["macro_f1"],
                ce=f10["ce"],
                kappa=f10["kappa"],
                wake_f1=f10["per_class"]["W"],
                wake_recall=_wake_recall(P_cal[first10_mask], Y[first10_mask]),
            ),
            q1=dict(
                macro_f1=q1["macro_f1"],
                ce=q1["ce"],
                kappa=q1["kappa"],
                wake_f1=q1["per_class"]["W"],
                wake_recall=_wake_recall(P_cal[q1_mask], Y[q1_mask]),
            ),
        )

    # Also store Probe 2B ref slices
    f10_2b = eval_probs(P_2b[first10_mask], Y[first10_mask])
    q1_2b = eval_probs(P_2b[q1_mask], Y[q1_mask])
    out["variants"]["no_clc"] = dict(
        skip_epochs=None,
        overall=eval_probs(P_2b, Y),
        first10m=dict(
            macro_f1=f10_2b["macro_f1"],
            ce=f10_2b["ce"],
            kappa=f10_2b["kappa"],
            wake_f1=f10_2b["per_class"]["W"],
            wake_recall=_wake_recall(P_2b[first10_mask], Y[first10_mask]),
        ),
        q1=dict(
            macro_f1=q1_2b["macro_f1"],
            ce=q1_2b["ce"],
            kappa=q1_2b["kappa"],
            wake_f1=q1_2b["per_class"]["W"],
            wake_recall=_wake_recall(P_2b[q1_mask], Y[q1_mask]),
        ),
    )

    out["boot_skip20_vs_skip0_overall"] = boot_diff_fast(probs_by_k["skip_0"], probs_by_k["skip_20"], Y, SUB)
    out["boot_skip20_vs_skip0_q1"] = boot_diff_fast(probs_by_k["skip_0"][q1_mask], probs_by_k["skip_20"][q1_mask], Y[q1_mask], SUB[q1_mask])
    out["boot_skip20_vs_skip0_first10m"] = boot_diff_fast(
        probs_by_k["skip_0"][first10_mask], probs_by_k["skip_20"][first10_mask], Y[first10_mask], SUB[first10_mask]
    )
    return out


def compute_recording_phenotypes(Y: np.ndarray, REC: np.ndarray) -> dict[str, dict]:
    pheno = {}
    for a, b in recording_spans(REC):
        yr = Y[a:b]
        n = len(yr)
        se = float((yr != 0).mean())
        n3 = float((yr == 3).mean())
        n1 = float((yr == 1).mean())
        rem = float((yr == 4).mean())
        trans_hr = float((yr[1:] != yr[:-1]).sum() / (n / 120.0)) if n > 1 else 0.0
        pheno[str(REC[a])] = dict(n_epochs=n, se=se, n3_frac=n3, n1_frac=n1, rem_frac=rem, trans_per_hr=trans_hr)
    return pheno


def eval_m2_probs_only(H: np.ndarray, ZB: np.ndarray, Z2B: np.ndarray, REC: np.ndarray) -> dict[str, np.ndarray]:
    from common_m2_eval import run_online_self_cal_retrieval

    P_base = softmax_np(ZB)
    P_2b = softmax_np(Z2B)
    Z_clc = causal_logit_center_logits(Z2B, REC, beta=0.20)
    P_clc = softmax_np(Z_clc)
    Z_ufifo = run_online_self_cal_retrieval(H, Z_clc, REC, policy="fifo", M=32, K=16, tau=0.1)
    Z_ubal = run_online_self_cal_retrieval(H, Z_clc, REC, policy="balanced", M=32, K=16, tau=0.1)
    P_ufifo = softmax_np(0.85 * Z_clc + 0.15 * Z_ufifo)
    P_ubal = softmax_np(0.85 * Z_clc + 0.15 * Z_ubal)
    return dict(
        baseline=P_base,
        probe_2b=P_2b,
        clc_b02=P_clc,
        clc02_unsup_fifo32=P_ufifo,
        clc02_unsup_bal32=P_ubal,
    )


def summarize_subgroup(probs: dict[str, np.ndarray], Y: np.ndarray, unit_ids: np.ndarray, mask: np.ndarray) -> dict:
    """Summarize pooled metrics and per-unit win rates on a subgroup mask."""
    Ym = Y[mask]
    Um = unit_ids[mask]
    uniq = sorted(set(Um.tolist()))
    res = dict(
        n_units=len(uniq),
        n_epochs=int(mask.sum()),
        metrics={k: eval_probs(p[mask], Ym) for k, p in probs.items()},
    )
    # Exact unit-level win rates (no bootstrap resampling needed if small n_units, or quick win counts + boot)
    for tag, ka, kb in (
        ("wins_2b_vs_base", "baseline", "probe_2b"),
        ("wins_clc_vs_base", "baseline", "clc_b02"),
        ("wins_clc_vs_2b", "probe_2b", "clc_b02"),
        ("wins_ubal_vs_base", "baseline", "clc02_unsup_bal32"),
        ("wins_ubal_vs_ufifo", "clc02_unsup_fifo32", "clc02_unsup_bal32"),
    ):
        w = 0
        for u in uniq:
            idx = Um == u
            fa = eval_probs(probs[ka][mask][idx], Ym[idx])["macro_f1"]
            fb = eval_probs(probs[kb][mask][idx], Ym[idx])["macro_f1"]
            if fb > fa:
                w += 1
        res[tag] = f"{w}/{len(uniq)}"
    if len(uniq) >= 8:
        res["boot_clc_vs_base"] = boot_diff_fast(probs["baseline"][mask], probs["clc_b02"][mask], Ym, Um)
        res["boot_ubal_vs_base"] = boot_diff_fast(probs["baseline"][mask], probs["clc02_unsup_bal32"][mask], Ym, Um)
        res["boot_ubal_vs_ufifo"] = boot_diff_fast(probs["clc02_unsup_fifo32"][mask], probs["clc02_unsup_bal32"][mask], Ym, Um)
    return res


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[R2-F] Device={device}", flush=True)

    # =========================================================================
    # ITEM 1 & ITEM 2: 12-Subject Converged Val Cohort (NeurDuo-Small, test_calls=0)
    # =========================================================================
    print("\n=== [ITEM 1] Online Balanced-32 Component Ablation (12 Val Subjects, 28,680 ep) ===", flush=True)
    d0 = np.load(M1_EV / "m2-track1-r1" / "fold0_val_cache.npz", allow_pickle=False)
    d1 = np.load(M1_EV / "m2-fold1-e10-verify-r1" / "fold1_e10_val_cache.npz", allow_pickle=False)
    H_nd = np.concatenate([d0["H"], d1["H"]], axis=0)
    Z2B_nd = np.concatenate([d0["Z2B"], d1["Z2B"]], axis=0)
    Y_nd = np.concatenate([d0["Y"], d1["Y"]], axis=0)
    SUB_nd = np.concatenate([d0["SUB"], d1["SUB"]], axis=0)
    REC_nd = np.concatenate([d0["REC"], d1["REC"]], axis=0)

    Z_clc_nd = causal_logit_center_logits(Z2B_nd, REC_nd, beta=0.20)
    P_clc_nd = softmax_np(Z_clc_nd)
    P_2b_nd = softmax_np(Z2B_nd)

    unsup_specs = dict(
        no_bank_clc=P_clc_nd,
        full_balanced32=run_ablation_bank_unsup(H_nd, Z_clc_nd, REC_nd, use_key_centering=True, use_class_buckets=True, use_redundancy_eviction=True, ent_mode="entropy2"),
        wo_key_centering=run_ablation_bank_unsup(H_nd, Z_clc_nd, REC_nd, use_key_centering=False, use_class_buckets=True, use_redundancy_eviction=True, ent_mode="entropy2"),
        wo_redundancy_eviction=run_ablation_bank_unsup(H_nd, Z_clc_nd, REC_nd, use_key_centering=True, use_class_buckets=True, use_redundancy_eviction=False, ent_mode="entropy2"),
        wo_entropy_slots_m30=run_ablation_bank_unsup(H_nd, Z_clc_nd, REC_nd, use_key_centering=True, use_class_buckets=True, use_redundancy_eviction=True, ent_mode="none_m30"),
        wo_entropy_slots_m32_fifo2=run_ablation_bank_unsup(H_nd, Z_clc_nd, REC_nd, use_key_centering=True, use_class_buckets=True, use_redundancy_eviction=True, ent_mode="fifo2_m32"),
        wo_class_buckets_fifo32=run_ablation_bank_unsup(H_nd, Z_clc_nd, REC_nd, use_key_centering=True, use_class_buckets=False, use_redundancy_eviction=False, ent_mode="none_m30"),
    )
    unsup_metrics = {k: eval_probs(p, Y_nd) for k, p in unsup_specs.items()}

    # Parity check against r2e
    assert abs(unsup_metrics["no_bank_clc"]["macro_f1"] * 100 - 72.635) < 0.002
    assert abs(unsup_metrics["full_balanced32"]["macro_f1"] * 100 - 72.720) < 0.002

    oracle_specs = dict(
        no_bank_2b=P_2b_nd,
        oracle_full_balanced32=run_ablation_bank_oracle(H_nd, P_2b_nd, Y_nd, REC_nd, use_key_centering=False, use_class_buckets=True, use_redundancy_eviction=True, extra_mode="fifo2_m32"),
        oracle_w_key_centering=run_ablation_bank_oracle(H_nd, P_2b_nd, Y_nd, REC_nd, use_key_centering=True, use_class_buckets=True, use_redundancy_eviction=True, extra_mode="fifo2_m32"),
        oracle_wo_redundancy_eviction=run_ablation_bank_oracle(H_nd, P_2b_nd, Y_nd, REC_nd, use_key_centering=False, use_class_buckets=True, use_redundancy_eviction=False, extra_mode="fifo2_m32"),
        oracle_wo_extra_m30=run_ablation_bank_oracle(H_nd, P_2b_nd, Y_nd, REC_nd, use_key_centering=False, use_class_buckets=True, use_redundancy_eviction=True, extra_mode="none_m30"),
        oracle_w_entropy2_m32=run_ablation_bank_oracle(H_nd, P_2b_nd, Y_nd, REC_nd, use_key_centering=False, use_class_buckets=True, use_redundancy_eviction=True, extra_mode="entropy2_m32"),
        oracle_wo_class_buckets_fifo32=run_ablation_bank_oracle(H_nd, P_2b_nd, Y_nd, REC_nd, use_key_centering=False, use_class_buckets=False, use_redundancy_eviction=False, extra_mode="none_m30"),
    )
    oracle_metrics = {k: eval_probs(p, Y_nd) for k, p in oracle_specs.items()}

    unsup_boots = {
        f"full_vs_{k}": boot_diff_fast(unsup_specs[k], unsup_specs["full_balanced32"], Y_nd, SUB_nd)
        for k in ("wo_key_centering", "wo_redundancy_eviction", "wo_entropy_slots_m30", "wo_entropy_slots_m32_fifo2", "wo_class_buckets_fifo32")
    }
    oracle_boots = {
        f"oracle_full_vs_{k}": boot_diff_fast(oracle_specs[k], oracle_specs["oracle_full_balanced32"], Y_nd, SUB_nd)
        for k in ("oracle_w_key_centering", "oracle_wo_redundancy_eviction", "oracle_wo_extra_m30", "oracle_wo_class_buckets_fifo32")
    }

    for k, m in unsup_metrics.items():
        print(f"  [Unsup]  {k:28s} | MF1={m['macro_f1']*100:6.3f}% | CE={m['ce']:.4f} | k={m['kappa']:.4f} | N1={m['per_class']['N1']*100:5.2f}% | N1AP={m['n1_ap']:.4f}", flush=True)
    for k, m in oracle_metrics.items():
        print(f"  [Oracle] {k:28s} | MF1={m['macro_f1']*100:6.3f}% | CE={m['ce']:.4f} | k={m['kappa']:.4f} | N1={m['per_class']['N1']*100:5.2f}% | N1AP={m['n1_ap']:.4f}", flush=True)

    print("\n=== [ITEM 2] CLC Onset Protection Threshold Ablation (12 Val Subjects, 28,680 ep) ===", flush=True)
    clc_onset = eval_clc_onset_threshold(Z2B_nd, Y_nd, SUB_nd, REC_nd)
    for k in ("no_clc", "skip_0", "skip_10", "skip_20", "skip_40"):
        v = clc_onset["variants"][k]
        print(
            f"  {k:8s} | Overall MF1={v['overall']['macro_f1']*100:6.3f}% CE={v['overall']['ce']:.4f} | "
            f"First10m(t<20) WakeRec={v['first10m']['wake_recall']*100:5.2f}% WakeF1={v['first10m']['wake_f1']*100:5.2f}% MF1={v['first10m']['macro_f1']*100:5.2f}% | "
            f"Q1 MF1={v['q1']['macro_f1']*100:5.2f}% WakeF1={v['q1']['wake_f1']*100:5.2f}%",
            flush=True,
        )
    print("  skip20 vs skip0 Q1 boot:", clc_onset["boot_skip20_vs_skip0_q1"], flush=True)
    print("  skip20 vs skip0 t<20 boot:", clc_onset["boot_skip20_vs_skip0_first10m"], flush=True)

    # =========================================================================
    # ITEM 3: Clinical Extreme Sleep-Architecture Subgroup Stress Test
    # =========================================================================
    print("\n=== [ITEM 3A] ISRUC-S1 Clinical Extreme Subgroups (82 Patients, 73,692 ep) ===", flush=True)
    _, isruc_folds = build_isruc_s1_splits()
    isruc_cache = ISRUCCache()
    isruc_out = {}

    for tag, folder, kind, cls_fn in (
        ("isruc_tinysleepnet", "r2c_isruc_s1_tinysleepnet", "tinysleepnet", lambda: CausalTinySleepNet(in_ch=6)),
        ("isruc_cbramod", "r2c_isruc_s1_cbramod", "cbramod", lambda: CausalCBraModSleepNet(in_ch=6)),
    ):
        sealed = json.loads((RES_ROOT / folder / "results.json").read_text(encoding="utf-8"))["pooled_patients"]
        all_probs = defaultdict(list)
        all_Y, all_SUB, all_REC = [], [], []
        for fold in range(5):
            saved = torch.load(RES_ROOT / folder / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            model = cls_fn().to(device)
            model.load_state_dict(saved["model"], strict=True)
            arr = extract_isruc_fold(model, isruc_cache, isruc_folds[fold]["test"], kind, device)
            fp = eval_m2_probs_only(arr["H"], arr["ZB"], arr["Z2B"], arr["REC"])
            for k, v in fp.items():
                all_probs[k].append(v)
            all_Y.append(arr["Y"])
            all_SUB.append(arr["SUB"])
            all_REC.append(arr["REC"])

        Y_is = np.concatenate(all_Y)
        SUB_is = np.concatenate(all_SUB)
        REC_is = np.concatenate(all_REC)
        P_is = {k: np.concatenate(v) for k, v in all_probs.items()}
        for mk in ("baseline", "probe_2b", "clc_b02", "clc02_unsup_fifo32", "clc02_unsup_bal32"):
            assert abs(eval_probs(P_is[mk], Y_is)["macro_f1"] - sealed[mk]["macro_f1"]) * 100.0 <= 0.02

        pheno = compute_recording_phenotypes(Y_is, REC_is)
        med_frag = float(np.median([v["trans_per_hr"] for v in pheno.values()]))
        subgroups = {}
        masks = {
            "low_se_lt70": np.array([pheno[r]["se"] < 0.70 for r in REC_is]),
            "preserved_se_ge70": np.array([pheno[r]["se"] >= 0.70 for r in REC_is]),
            "n3_deficient_lt5pct": np.array([pheno[r]["n3_frac"] < 0.05 for r in REC_is]),
            "n3_preserved_ge5pct": np.array([pheno[r]["n3_frac"] >= 0.05 for r in REC_is]),
            "high_frag_ge_median": np.array([pheno[r]["trans_per_hr"] >= med_frag for r in REC_is]),
            "lower_frag_lt_median": np.array([pheno[r]["trans_per_hr"] < med_frag for r in REC_is]),
        }
        for sname, m in masks.items():
            subgroups[sname] = summarize_subgroup(P_is, Y_is, SUB_is, m)
            sm = subgroups[sname]["metrics"]
            print(
                f"  [{tag}] {sname:20s} (n={subgroups[sname]['n_units']:2d}, ep={subgroups[sname]['n_epochs']:5d}) | "
                f"Base={sm['baseline']['macro_f1']*100:.2f}% -> 2B={sm['probe_2b']['macro_f1']*100:.2f}% -> "
                f"CLC={sm['clc_b02']['macro_f1']*100:.2f}% | uFIFO={sm['clc02_unsup_fifo32']['macro_f1']*100:.2f}% | "
                f"uBal={sm['clc02_unsup_bal32']['macro_f1']*100:.2f}% (uBal>uFIFO: {subgroups[sname]['wins_ubal_vs_ufifo']}, CLC>Base: {subgroups[sname]['wins_clc_vs_base']})",
                flush=True,
            )
        isruc_out[tag] = dict(frag_median_trans_per_hr=round(med_frag, 2), subgroups=subgroups)
    del isruc_cache

    print("\n=== [ITEM 3B] Sleep-EDF-ST Clinical Zero-Shot Subgroups (22 Subjects, 44 Nights, 5-Fold Mean) ===", flush=True)
    st_recs = load_sleepedf_st_recordings()
    st_sealed = json.loads((RES_ROOT / "r2d_zeroshot_sleepedf_st" / "results.json").read_text(encoding="utf-8"))["models"]
    st_out = {}

    for tag, folder, kind, cls_fn, skey in (
        ("st_tinysleepnet", "r2a_tinysleepnet_sleepedf", "tinysleepnet", lambda: CausalTinySleepNet(in_ch=2), "CausalTinySleepNet"),
        ("st_cbramod", "r2b_cbramod_pretrained_sleepedf", "cbramod", lambda: CausalCBraModSleepNet(in_ch=2), "PretrainedCBraMod"),
    ):
        fold_subgroups = defaultdict(list)
        pheno_ref = None
        med_frag_st = None
        for fold in range(5):
            saved = torch.load(RES_ROOT / folder / f"fold{fold}_best.pt", map_location="cpu", weights_only=False)
            model = cls_fn().to(device)
            model.load_state_dict(saved["model"], strict=True)
            arr = extract_st_fold(model, st_recs, kind, device)
            fp = eval_m2_probs_only(arr["H"], arr["ZB"], arr["Z2B"], arr["REC"])
            ref_f = st_sealed[skey]["per_fold"][f"fold{fold}"]
            for mk in ("baseline", "probe_2b", "clc_b02", "clc02_unsup_fifo32", "clc02_unsup_bal32"):
                assert abs(eval_probs(fp[mk], arr["Y"])["macro_f1"] - ref_f[mk]["macro_f1"]) * 100.0 <= 0.02

            if pheno_ref is None:
                pheno_ref = compute_recording_phenotypes(arr["Y"], arr["REC"])
                med_frag_st = float(np.median([v["trans_per_hr"] for v in pheno_ref.values()]))

            masks_st = {
                "low_se_lt75": np.array([pheno_ref[r]["se"] < 0.75 for r in arr["REC"]]),
                "low_se_lt70": np.array([pheno_ref[r]["se"] < 0.70 for r in arr["REC"]]),
                "n3_deficient_lt5pct": np.array([pheno_ref[r]["n3_frac"] < 0.05 for r in arr["REC"]]),
                "n3_deficient_lt10pct": np.array([pheno_ref[r]["n3_frac"] < 0.10 for r in arr["REC"]]),
                "high_frag_ge_median": np.array([pheno_ref[r]["trans_per_hr"] >= med_frag_st for r in arr["REC"]]),
            }
            for sname, m in masks_st.items():
                if int(m.sum()) > 0:
                    fold_subgroups[sname].append(summarize_subgroup(fp, arr["Y"], arr["REC"], m))

        agg_st = {}
        for sname, flist in fold_subgroups.items():
            methods = ("baseline", "probe_2b", "clc_b02", "clc02_unsup_fifo32", "clc02_unsup_bal32")
            five_fold_mean = {}
            for mk in methods:
                mf1s = [f["metrics"][mk]["macro_f1"] * 100.0 for f in flist]
                ces = [f["metrics"][mk]["ce"] for f in flist]
                ks = [f["metrics"][mk]["kappa"] for f in flist]
                five_fold_mean[mk] = dict(
                    mf1_mean=float(np.mean(mf1s)),
                    mf1_sd=float(np.std(mf1s, ddof=1)),
                    ce_mean=float(np.mean(ces)),
                    kappa_mean=float(np.mean(ks)),
                )
            ubal_gt_ufifo_folds = sum(
                int(f["metrics"]["clc02_unsup_bal32"]["macro_f1"] > f["metrics"]["clc02_unsup_fifo32"]["macro_f1"])
                for f in flist
            )
            clc_gt_base_folds = sum(
                int(f["metrics"]["clc_b02"]["macro_f1"] > f["metrics"]["baseline"]["macro_f1"])
                for f in flist
            )
            agg_st[sname] = dict(
                n_nights=flist[0]["n_units"],
                n_epochs=flist[0]["n_epochs"],
                five_fold_mean=five_fold_mean,
                ubal_gt_ufifo_folds=f"{ubal_gt_ufifo_folds}/5",
                clc_gt_base_folds=f"{clc_gt_base_folds}/5",
            )
            m5 = five_fold_mean
            print(
                f"  [{tag}] {sname:20s} (nights={flist[0]['n_units']:2d}, ep={flist[0]['n_epochs']:5d}) | "
                f"Base={m5['baseline']['mf1_mean']:.2f}% -> 2B={m5['probe_2b']['mf1_mean']:.2f}% -> "
                f"CLC={m5['clc_b02']['mf1_mean']:.2f}% | uFIFO={m5['clc02_unsup_fifo32']['mf1_mean']:.2f}% | "
                f"uBal={m5['clc02_unsup_bal32']['mf1_mean']:.2f}% (uBal>uFIFO: {ubal_gt_ufifo_folds}/5, CLC>Base: {clc_gt_base_folds}/5)",
                flush=True,
            )
        st_out[tag] = dict(frag_median_trans_per_hr=round(med_frag_st, 2), subgroups=agg_st)

    out_payload = dict(
        track="R2-F_Ablations_and_Clinical_Subgroup_Stress_Test",
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(time.monotonic() - t0, 1),
        item1_balanced32_ablation=dict(
            n_subjects=12,
            n_epochs=int(len(Y_nd)),
            unsupervised=unsup_metrics,
            oracle_gate1=oracle_metrics,
            unsupervised_boots=unsup_boots,
            oracle_boots=oracle_boots,
        ),
        item2_clc_onset_threshold=clc_onset,
        item3_clinical_subgroups=dict(isruc_s1=isruc_out, sleepedf_st=st_out),
    )
    res_path = OUT_DIR / "results.json"
    res_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    receipt = dict(
        status="SEALED_R2F_ABLATIONS_AND_SUBGROUPS",
        sealed_at_utc=out_payload["sealed_at_utc"],
        results_sha256=sha256_file(res_path),
    )
    (OUT_DIR / "seal_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[SEALED] {res_path} (sha256={receipt['results_sha256']})", flush=True)


if __name__ == "__main__":
    main()
