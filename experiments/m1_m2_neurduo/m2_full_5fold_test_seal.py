"""Complete 5-Fold (78 Disjoint Subjects, 100% Sleep-EDF) Held-Out Test Seal for Locked NeurDuo-Small FIFO16 + M2 Causal Stack.

Strictly uses the frozen checkpoints and locked hyperparameters (0 tuning, 0 optimizer updates):
  - fold0: e08 best.pt (previously sealed; verified bit-for-bit against final-test-seal-r1)
  - fold1: e10 best.pt (previously sealed; verified bit-for-bit against final-test-seal-r1)
  - fold2: e08 best.pt (first & only test evaluation)
  - fold3: e06 best.pt (first & only test evaluation)
  - fold4: e09 best.pt (first & only test evaluation)
"""

import hashlib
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

from m2_final_test_seal import evaluate_locked_stack, extract_test_split, file_sha256, print_block
from m2_step1_finalize_probe import boot_diff, eval_probs


BASE = Path("/var/lib/nd055-vss-20261118-r1")
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/final-5fold-78sub-seal-r1")
PRIOR_2FOLD_JSON = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/final-test-seal-r1/results.json")

TARGETS_5FOLD = {
    "fold0_fifo16_e08": dict(
        fold=0,
        release=BASE / "release-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4",
        ckpt=BASE / "control-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4/runs/m1-5-fold0-resume-seed1-fifo16-headlr2e4-e17-e20-r4/fold0/best.pt",
        expected_epoch=8,
        memory_bank_size=16,
    ),
    "fold1_fifo16_e10": dict(
        fold=1,
        release=BASE / "release-m1-5-fold1-seed1-fifo16-headlr2e4-e10-r2",
        ckpt=BASE / "control-m1-5-fold1-seed1-fifo16-headlr2e4-e10-r2/runs/m1-5-fold1-resume-seed1-fifo16-headlr2e4-e06-e10-r2/fold1/best.pt",
        expected_epoch=10,
        memory_bank_size=16,
    ),
    "fold2_fifo16_e08": dict(
        fold=2,
        release=BASE / "release-m1-5-fold2-seed1-fifo16-headlr2e4-e10-r1",
        ckpt=BASE / "control-m1-5-fold2-seed1-fifo16-headlr2e4-e10-r1/runs/m1-5-fold2-fresh-seed1-fifo16-headlr2e4-e10-r1/fold2/best.pt",
        expected_epoch=8,
        memory_bank_size=16,
    ),
    "fold3_fifo16_e06": dict(
        fold=3,
        release=BASE / "release-m1-5-fold3-seed1-fifo16-headlr2e4-e10-r1",
        ckpt=BASE / "control-m1-5-fold3-seed1-fifo16-headlr2e4-e10-r1/runs/m1-5-fold3-fresh-seed1-fifo16-headlr2e4-e10-r1/fold3/best.pt",
        expected_epoch=6,
        memory_bank_size=16,
    ),
    "fold4_fifo16_e09": dict(
        fold=4,
        release=BASE / "release-m1-5-fold4-seed1-fifo16-headlr2e4-e10-r1",
        ckpt=BASE / "control-m1-5-fold4-seed1-fifo16-headlr2e4-e10-r1/runs/m1-5-fold4-fresh-seed1-fifo16-headlr2e4-e10-r1/fold4/best.pt",
        expected_epoch=9,
        memory_bank_size=16,
    ),
}


def main():
    assert not (OUT_DIR / "seal_receipt.json").exists(), "5-FOLD TEST SEAL ALREADY EXISTS!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    extracted, metas, per_fold, probs_all = {}, {}, {}, {}
    for name, spec in TARGETS_5FOLD.items():
        data, meta = extract_test_split(name, spec, device)
        metrics, probs = evaluate_locked_stack(data)
        extracted[name] = data
        metas[name] = meta
        per_fold[name] = metrics
        probs_all[name] = probs

    # Verify exact bit-for-bit parity with prior 2-fold seal for fold0 and fold1
    prior = json.loads(PRIOR_2FOLD_JSON.read_text(encoding="utf-8"))
    for k in ("fold0_fifo16_e08", "fold1_fifo16_e10"):
        diff = abs(per_fold[k]["clc_b02"]["macro_f1"] - prior[k]["clc_b02"]["macro_f1"])
        assert diff < 1e-12, f"Parity drift on {k}: {diff}"
    print("[PARITY] fold0 & fold1 match final-test-seal-r1 bit-for-bit (<1e-12).", flush=True)

    # Verify 78 completely disjoint subjects across all 5 folds (100% Sleep-EDF coverage)
    all_subs_list = [s for m in metas.values() for s in m["test_subjects"]]
    assert len(all_subs_list) == len(set(all_subs_list)) == 78, f"Expected 78 disjoint subjects, got {len(set(all_subs_list))}/{len(all_subs_list)}"

    names = list(TARGETS_5FOLD.keys())
    Y78 = np.concatenate([extracted[n]["Y"] for n in names])
    SUB78 = np.concatenate([extracted[n]["SUB"] for n in names])
    stage_keys = list(probs_all[names[0]].keys())
    P78 = {k: np.concatenate([probs_all[n][k] for n in names]) for k in stage_keys}

    pooled78 = {k: eval_probs(P78[k], Y78) for k in stage_keys}
    pooled78.update(
        n_folds=5,
        n_subjects=78,
        n_recordings=sum(metas[n]["n_recordings"] for n in names),
        n_windows=sum(metas[n]["n_windows"] for n in names),
        n_epochs=int(len(Y78)),
        boot_2b_vs_base=boot_diff(P78["baseline"], P78["probe_2b"], Y78, SUB78),
        boot_clc02_vs_2b=boot_diff(P78["probe_2b"], P78["clc_b02"], Y78, SUB78),
        boot_clc02_vs_base=boot_diff(P78["baseline"], P78["clc_b02"], Y78, SUB78),
        boot_ubal_vs_base=boot_diff(P78["baseline"], P78["clc02_unsup_bal32"], Y78, SUB78),
        boot_ubal_vs_ufifo=boot_diff(P78["clc02_unsup_fifo32"], P78["clc02_unsup_bal32"], Y78, SUB78),
        boot_oracle_bal_vs_fifo=boot_diff(P78["oracle_fifo32"], P78["oracle_balanced32"], Y78, SUB78),
    )

    # Fold-level Mean ± SD across the 5 folds
    fold_summary = {}
    for k in stage_keys:
        mf1s = [per_fold[n][k]["macro_f1"] * 100.0 for n in names]
        kaps = [per_fold[n][k]["kappa"] for n in names]
        accs = [per_fold[n][k]["accuracy"] * 100.0 for n in names]
        n1s = [per_fold[n][k]["per_class"]["N1"] * 100.0 for n in names]
        n3s = [per_fold[n][k]["per_class"]["N3"] * 100.0 for n in names]
        rems = [per_fold[n][k]["per_class"]["REM"] * 100.0 for n in names]
        n1aps = [per_fold[n][k]["n1_ap"] for n in names]
        fold_summary[k] = dict(
            mf1_mean=float(np.mean(mf1s)), mf1_sd=float(np.std(mf1s, ddof=1)),
            kappa_mean=float(np.mean(kaps)), kappa_sd=float(np.std(kaps, ddof=1)),
            acc_mean=float(np.mean(accs)), acc_sd=float(np.std(accs, ddof=1)),
            n1_mean=float(np.mean(n1s)), n3_mean=float(np.mean(n3s)), rem_mean=float(np.mean(rems)),
            n1ap_mean=float(np.mean(n1aps)),
            per_fold_mf1={n: round(v, 3) for n, v in zip(names, mf1s)},
        )

    boot_keys = ("boot_2b_vs_base", "boot_clc02_vs_2b", "boot_clc02_vs_base", "boot_ubal_vs_base", "boot_ubal_vs_ufifo", "boot_oracle_bal_vs_fifo")
    for n in ("fold2_fifo16_e08", "fold3_fifo16_e06", "fold4_fifo16_e09"):
        m = metas[n]
        print_block(f"{n.upper()} HELD-OUT TEST ({m['n_recordings']} nights, {m['n_subjects']} subjects, {m['n_epochs']} epochs)", per_fold[n], boot_keys)
    print_block(f"COMPLETE 5-FOLD POOLED HELD-OUT TEST (78 DISJOINT SUBJECTS, {pooled78['n_recordings']} NIGHTS, {pooled78['n_epochs']} EPOCHS)", pooled78, boot_keys)

    print("\n=== 5-FOLD MEAN ± SD ACROSS FOLDS (N = 5 FOLDS, 78 SUBJECTS) ===")
    for k in stage_keys:
        fs = fold_summary[k]
        print(f"  {k:20s} | MF1={fs['mf1_mean']:6.3f}% ± {fs['mf1_sd']:4.2f}% | k={fs['kappa_mean']:.4f} ± {fs['kappa_sd']:.4f} | Acc={fs['acc_mean']:5.2f}% ± {fs['acc_sd']:4.2f}% | N1={fs['n1_mean']:5.2f}% | N3={fs['n3_mean']:5.2f}% | REM={fs['rem_mean']:5.2f}% | N1AP={fs['n1ap_mean']:.4f}")

    full_out = dict(
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(time.monotonic() - t0, 1),
        metas=metas,
        per_fold=per_fold,
        five_fold_mean_sd=fold_summary,
        pooled_78_subjects=pooled78,
    )
    res_path = OUT_DIR / "results.json"
    res_path.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    receipt = dict(
        status="SEALED_5FOLD_78SUBJECTS",
        sealed_at_utc=full_out["sealed_at_utc"],
        n_folds=5,
        n_disjoint_subjects=78,
        n_recordings=pooled78["n_recordings"],
        n_epochs=pooled78["n_epochs"],
        results_sha256=file_sha256(res_path),
        checkpoints={k: dict(sha256=v["ckpt_sha256"], epoch=v["epoch"], fold=v["fold"]) for k, v in metas.items()},
    )
    (OUT_DIR / "seal_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSEALED 5-FOLD (78 SUBJECTS) -> {res_path} (sha256={receipt['results_sha256'][:12]})", flush=True)


if __name__ == "__main__":
    main()
