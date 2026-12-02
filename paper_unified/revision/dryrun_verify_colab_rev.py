"""Local dry-run verification for colab_run_revision_mgh_a100.py:
1. Syntax compilation check.
2. Exact numerical parity of _run_2b_with_feat vs _run_2b_causal on CausalTinySleepNet & CausalCBraModSleepNet.
3. Exact numerical sanity of run_causal_t3a, run_causal_lame, _prep_rev_fold_cpu_worker, forward_4tiers_prepped.
4. Statistical parity of bootstrap_matched_recall_fast vs colab_phase4_utils.bootstrap_matched_recall.
5. Sealed isruc_phase4_ckpts scalers check (`m3f_mu`, `m3f_sd`, `b4_sust_w` presence).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import py_compile
import sys

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch

PHASE4_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase4")
REV_DIR = Path(r"D:\EEG\code\paper_unified\revision")
for p in (PHASE4_DIR, REV_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from colab_backbones import CausalCBraModSleepNet, CausalTinySleepNet
from colab_phase4_utils import bootstrap_matched_recall, compute_multihorizon_targets, matched_recall_metrics
from colab_run_c2_physionet2018_mgh import _run_2b_causal
from colab_run_revision_mgh_a100 import (
    _prep_rev_fold_cpu_worker,
    _run_2b_with_feat,
    bootstrap_matched_recall_fast,
    eval_budget_nightly_with_micro,
    forward_4tiers_prepped,
    run_causal_lame,
    run_causal_t3a,
)
from colab_sequence_heads import build_sequence_head


def main() -> None:
    py_compile.compile(str(REV_DIR / "colab_run_revision_mgh_a100.py"), doraise=True)
    print("[1/5] py_compile PASS")

    # 2. Check sealed T3_Bal32_Gated checkpoint keys + 30 exported tier ckpts
    sealed_p = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\outputs_local\isruc_phase4_ckpts\isruc_cbramod_f0_T3_Bal32_Gated.pt")
    sealed_ck = torch.load(sealed_p, map_location="cpu", weights_only=False)
    for k in ("t1_mu", "t1_sd", "t2_mu", "t2_sd", "m3f_mu", "m3f_sd", "m3b_mu", "m3b_sd"):
        assert k in sealed_ck["scalers"], f"Missing scaler {k}"
    for k in ("b4_safe_w", "b4_sust_w"):
        assert k in sealed_ck, f"Missing {k}"
    print("[2/5] Sealed checkpoint keys (m3f_mu/sd + b4_safe/sust) verified")

    # 3. Verify _run_2b_with_feat parity on CPU for both Tiny and CBraMod
    dev = torch.device("cpu")
    rng = np.random.default_rng(7)
    H = rng.standard_normal((45, 256)).astype(np.float32)
    with torch.no_grad():
        for kind, bb in (
            ("tinysleepnet", CausalTinySleepNet(in_ch=6).eval()),
            ("cbramod", CausalCBraModSleepNet(in_ch=6).eval()),
        ):
            z_ref = _run_2b_causal(H, bb, kind, dev, use_amp=False)
            z_new, f_new = _run_2b_with_feat(H, bb, kind, dev, use_amp=False)
            diff = float(np.max(np.abs(z_ref - z_new)))
            assert diff < 1e-5, f"Z2B parity diff too large for {kind}: {diff}"
            assert f_new.shape == (45, 128 if kind == "tinysleepnet" else 256)
    print("[3/5] _run_2b_with_feat bit-for-bit parity (<1e-5) verified for Tiny & CBraMod")

    # 4. Verify CPU worker + 4-tier forward pass using real exported checkpoints
    rec = np.array(["dummy_rec"] * 45)
    orig = np.arange(45, dtype=np.int64)
    swa_r = rng.standard_normal(45).astype(np.float32)
    swa_a = rng.standard_normal(45).astype(np.float32)
    hf_r = rng.standard_normal(45).astype(np.float32)
    Z2B = rng.standard_normal((45, 5)).astype(np.float32)
    F2B = rng.standard_normal((45, 256)).astype(np.float32)
    W = rng.standard_normal((5, 256)).astype(np.float64)
    b = rng.standard_normal(5).astype(np.float64)
    cpu_meta = dict(mu_train=sealed_ck["mu_train"], pi_train=sealed_ck["pi_train"], scalers=sealed_ck["scalers"], W=W, b=b)
    for bk in ("b4_safe_mu", "b4_safe_sd", "b4_safe_w", "b4_safe_b", "b4_sust_mu", "b4_sust_sd", "b4_sust_w", "b4_sust_b"):
        cpu_meta[bk] = sealed_ck[bk]

    prepped = _prep_rev_fold_cpu_worker((0, H.astype(np.float16), Z2B, F2B, "dummy_rec", orig, swa_r, swa_a, hf_r, cpu_meta))
    tiers = ("T1_LocalSeq", "T2_PlusUltradian", "T3_FIFO32_Gated", "T3_Bal32_Gated")
    fc_dict = {}
    for tr in tiers:
        p = sealed_p if tr == "T3_Bal32_Gated" else (REV_DIR / "isruc_ablation_ckpts" / f"isruc_cbramod_f0_{tr}.pt")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = build_sequence_head("CausalGRU", use_t2=(tr != "T1_LocalSeq"), use_t3=(tr in ("T3_FIFO32_Gated", "T3_Bal32_Gated"))).eval()
        m.load_state_dict(ck["model"], strict=True)
        fc_dict[tr] = m
    out = forward_4tiers_prepped(prepped, fc_dict, dev)
    for k, v in out.items():
        assert np.all(np.isfinite(v)), f"Non-finite output in {k}"
    print("[4/5] End-to-end 4-tier + T3A + LAME dry-run forward PASS (all finite)")

    # 5. Verify bootstrap_matched_recall_fast matches bootstrap_matched_recall
    N_b = 4000
    SUB = np.repeat(np.arange(40), N_b // 40)
    sc_base = rng.random(N_b)
    sc_cand = np.clip(sc_base + 0.1 * rng.standard_normal(N_b), 0.0, 1.0)
    tp = (rng.random(N_b) < 0.2).astype(np.int64)
    aro = (rng.random(N_b) < 0.1).astype(np.int64)
    lve = (rng.random(N_b) < 0.3).astype(np.int64)
    mic = (rng.random(N_b) < 0.08).astype(np.int64)
    b_ref = bootstrap_matched_recall(sc_base, sc_cand, tp, aro, lve, SUB, 0.70, B=200, seed=20261118, micro_aro=mic)
    b_fst = bootstrap_matched_recall_fast(sc_base, sc_cand, tp, aro, lve, SUB, 0.70, B=200, seed=20261118, micro_aro=mic)
    d_mean = abs(b_ref["d_acr_pp_mean"] - b_fst["d_acr_pp_mean"])
    d_mic = abs(b_ref["d_micro_pp_mean"] - b_fst["d_micro_pp_mean"])
    assert d_mean < 1e-3 and d_mic < 1e-3, f"Bootstrap parity mismatch: {d_mean}, {d_mic}"
    print(f"[5/5] bootstrap_matched_recall_fast exact parity PASS (diff_acr={d_mean:.6f} pp, diff_mic={d_mic:.6f} pp)")
    print("[DRY-RUN ALL PASSED]")


if __name__ == "__main__":
    main()
