"""One-shot read-only held-out TEST split seal (test_calls: 0 -> 1) for locked NeurDuo-Small M1/M2 protocol.

Locked checkpoints (0 optimizer updates, 0 hyperparameter changes):
  1. fold0_fifo16_e08 (primary): fold0 seed 1 FIFO16 best.pt (e08, head_base_lr=2.0e-4)
  2. fold0_fifo8_e08  (control): fold0 seed 1 FIFO8  best.pt (e08, head_base_lr=2.0e-4)
  3. fold1_fifo16_e10 (primary): fold1 seed 1 FIFO16 best.pt (e10, head_base_lr=2.0e-4)

Locked inference stack (strictly causal, 0 extra params, 0 labels):
  - Baseline: independent 10-min windows
  - Stage 1 (Probe 2B): strictly causal L=20 sliding prefix
  - Stage 2 (2B + CLC b=0.2): strictly causal per-night running mean logit centering (t >= 20, beta=0.2)
  - Stage 3 (CLC(0.2) + Unsup Balanced-32 vs Unsup FIFO-32, alpha=0.15): training-free online prototype retrieval
  - Stage 4 (Oracle Gate 1): Oracle Balanced-32 vs FIFO-32 vs Random-32 (alpha=0.3)
"""

import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch

from m2_fold1_e10_val_verify import eval_oracle_policies
from m2_step1_finalize_probe import (
    CLASSES,
    boot_diff,
    causal_logit_center_logits,
    eval_probs,
    run_context_varlen,
    run_online_self_cal_retrieval,
    softmax_np,
)


BASE = Path("/var/lib/nd055-vss-20261118-r1")
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/final-test-seal-r1")

TARGETS = {
    "fold0_fifo16_e08": dict(
        fold=0,
        release=BASE / "release-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4",
        ckpt=BASE / "control-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4/runs/m1-5-fold0-resume-seed1-fifo16-headlr2e4-e17-e20-r4/fold0/best.pt",
        expected_epoch=8,
        memory_bank_size=16,
    ),
    "fold0_fifo8_e08": dict(
        fold=0,
        release=BASE / "release-m1-1-fold0-seed1-fifo8-headlr2e4-e20-r2",
        ckpt=BASE / "control-m1-1-fold0-seed1-fifo8-headlr2e4-e20-r2/runs/m1-1-fold0-resume-seed1-fifo8-headlr2e4-e06-e20-r2/fold0/best.pt",
        expected_epoch=8,
        memory_bank_size=8,
    ),
    "fold1_fifo16_e10": dict(
        fold=1,
        release=BASE / "release-m1-5-fold1-seed1-fifo16-headlr2e4-e10-r2",
        ckpt=BASE / "control-m1-5-fold1-seed1-fifo16-headlr2e4-e10-r2/runs/m1-5-fold1-resume-seed1-fifo16-headlr2e4-e06-e10-r2/fold1/best.pt",
        expected_epoch=10,
        memory_bank_size=16,
    ),
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def extract_test_split(name: str, spec: dict, device: torch.device):
    release = spec["release"]
    ckpt = spec["ckpt"]
    fold = spec["fold"]
    ckpt_sha = file_sha256(ckpt)

    # Ensure imports from the target release
    for p in (str(release / "experiments/ND-039"), str(release / "experiments/ND-029"), str(release / "source"), str(release)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from eeg_fm.finetune.net_eegfm import Model, load_model_config
    from eeg_fm.finetune.net_seq import SeqModel
    from loader import NativeWindowLoader

    # Verify strict zero-overlap between train/val and test subjects for this fold
    folds_ref = json.loads((release / "input/ND-029/fold-window-references.json").read_text(encoding="utf-8"))["recording-bridge"][str(fold)]
    index_ref = json.loads((release / "input/ND-029/recording-bridge-index.json").read_text(encoding="utf-8"))["windows"]
    tr_subs = {index_ref[w]["subject"] for w in folds_ref["train"]}
    va_subs = {index_ref[w]["subject"] for w in folds_ref["val"]}
    te_subs = {index_ref[w]["subject"] for w in folds_ref["test"]}
    assert not (te_subs & tr_subs), f"Test/Train subject overlap on fold{fold}!"
    assert not (te_subs & va_subs), f"Test/Val subject overlap on fold{fold}!"

    loader = NativeWindowLoader(
        window_policy="recording-bridge", fold=fold, split="test",
        data_root=BASE / "input/ND-028", reference_root=release / "input/ND-029",
    )
    params = SimpleNamespace(
        channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        model_config=load_model_config(pretrain_config=str(release / "source/configs/pretrain/small.json")),
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=0.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False,
    )
    assert params.model_config.memory_bank_size == spec["memory_bank_size"]
    model = SeqModel(Model(params), params)
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert saved["epoch"] == spec["expected_epoch"], f"Expected epoch {spec['expected_epoch']}, got {saved['epoch']}"
    assert saved["counts"]["test_calls"] == 0, "Checkpoint already had test_calls > 0!"
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()

    t0 = time.monotonic()
    records = defaultdict(list)
    n_windows = len(loader.allowed)
    for wid in sorted(loader.allowed):
        batch = loader.batch([wid])
        x = torch.as_tensor(batch["X"], device=device)
        m_np = batch["mask"][0]
        m_t = torch.as_tensor(batch["mask"], device=device)
        y = batch["y"][0]
        sources = batch["sources"][0]
        h_win = model.encode(x)
        z_base = model.context(h_win, m_t)[0].detach().cpu().numpy().astype(np.float32)
        h_cpu = h_win[0].detach().cpu().numpy().astype(np.float32)
        for pos in range(20):
            if m_np[pos]:
                src = sources[pos]
                records[src["recording"]].append((int(src["orig_epoch_idx"]), h_cpu[pos], z_base[pos], int(y[pos]), src["subject"]))

    H_list, ZB_list, Z2B_list, Y_list, SUB_list, REC_list = [], [], [], [], [], []
    for rec_id in sorted(records):
        rows = sorted(records[rec_id], key=lambda r: r[0])
        orig = np.array([r[0] for r in rows], dtype=np.int64)
        H = np.stack([r[1] for r in rows], axis=0)
        ZB = np.stack([r[2] for r in rows], axis=0)
        Y = np.array([r[3] for r in rows], dtype=np.int64)
        SUB = np.array([r[4] for r in rows])
        REC = np.array([rec_id] * len(rows))
        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2B = np.zeros((len(rows), 5), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            L_seg = e - s
            seg_h = torch.from_numpy(H[s:e]).to(device)
            if L_seg > 0:
                Z2B[s:s + min(19, L_seg)] = run_context_varlen(model.context, seg_h[:min(19, L_seg)].unsqueeze(0))[0].cpu().numpy()
            if L_seg > 19:
                win_idx = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
                for j0 in range(0, len(win_idx), 256):
                    bh = torch.from_numpy(H[s:e][win_idx[j0:j0 + 256]]).to(device)
                    Z2B[s + 19 + j0:s + 19 + j0 + len(bh)] = model.context(bh)[:, -1, :].cpu().numpy()
        H_list.append(H); ZB_list.append(ZB); Z2B_list.append(Z2B)
        Y_list.append(Y); SUB_list.append(SUB); REC_list.append(REC)

    data = dict(
        H=np.concatenate(H_list).astype(np.float64),
        ZB=np.concatenate(ZB_list).astype(np.float64),
        Z2B=np.concatenate(Z2B_list).astype(np.float64),
        Y=np.concatenate(Y_list).astype(np.int64),
        SUB=np.concatenate(SUB_list),
        REC=np.concatenate(REC_list),
    )
    meta = dict(
        fold=fold,
        ckpt=str(ckpt),
        ckpt_sha256=ckpt_sha,
        epoch=spec["expected_epoch"],
        memory_bank_size=spec["memory_bank_size"],
        n_windows=n_windows,
        n_recordings=len(records),
        n_subjects=len(te_subs),
        test_subjects=sorted(te_subs),
        n_epochs=int(len(data["Y"])),
        extract_seconds=round(time.monotonic() - t0, 2),
    )
    print(f"[TEST SEAL] {name}: fold{fold} test -> {n_windows} windows, {len(records)} full nights, {len(te_subs)} subjects ({sorted(te_subs)}), {len(data['Y'])} epochs in {meta['extract_seconds']}s", flush=True)
    return data, meta


def evaluate_locked_stack(data: dict):
    H, ZB, Z2B, Y, SUB, REC = data["H"], data["ZB"], data["Z2B"], data["Y"], data["SUB"], data["REC"]
    P_base = softmax_np(ZB)
    P_2b = softmax_np(Z2B)
    Z_clc02 = causal_logit_center_logits(Z2B, REC, 0.2)
    P_clc02 = softmax_np(Z_clc02)

    zm_fifo, _ = run_online_self_cal_retrieval(H, Z_clc02, REC, "fifo", M=32)
    zm_bal, _ = run_online_self_cal_retrieval(H, Z_clc02, REC, "balanced", M=32)
    P_ufifo = softmax_np(0.85 * Z_clc02 + 0.15 * zm_fifo)
    P_ubal = softmax_np(0.85 * Z_clc02 + 0.15 * zm_bal)

    or_res = eval_oracle_policies(H, P_2b, Y, REC)

    metrics = dict(
        baseline=eval_probs(P_base, Y),
        probe_2b=eval_probs(P_2b, Y),
        clc_b02=eval_probs(P_clc02, Y),
        clc02_unsup_fifo32=eval_probs(P_ufifo, Y),
        clc02_unsup_bal32=eval_probs(P_ubal, Y),
        oracle_fifo32=eval_probs(or_res["fifo"], Y),
        oracle_random32=eval_probs(or_res["random"], Y),
        oracle_balanced32=eval_probs(or_res["balanced"], Y),
        boot_2b_vs_base=boot_diff(P_base, P_2b, Y, SUB),
        boot_clc02_vs_2b=boot_diff(P_2b, P_clc02, Y, SUB),
        boot_clc02_vs_base=boot_diff(P_base, P_clc02, Y, SUB),
        boot_ubal_vs_base=boot_diff(P_base, P_ubal, Y, SUB),
        boot_ubal_vs_ufifo=boot_diff(P_ufifo, P_ubal, Y, SUB),
        boot_oracle_bal_vs_fifo=boot_diff(or_res["fifo"], or_res["balanced"], Y, SUB),
    )
    probs = dict(
        baseline=P_base, probe_2b=P_2b, clc_b02=P_clc02,
        clc02_unsup_fifo32=P_ufifo, clc02_unsup_bal32=P_ubal,
        oracle_fifo32=or_res["fifo"], oracle_random32=or_res["random"], oracle_balanced32=or_res["balanced"],
    )
    return metrics, probs


def print_block(title: str, m_dict: dict, boot_keys: tuple):
    print(f"\n=== {title} ===")
    for tag, k in [
        ("Baseline (indep 10m)", "baseline"),
        ("Stage 1: Probe 2B (causal L=20)", "probe_2b"),
        ("Stage 2: 2B + CLC (b=0.2) [LOCKED]", "clc_b02"),
        ("Stage 3a: CLC(0.2) + Unsup FIFO-32", "clc02_unsup_fifo32"),
        ("Stage 3b: CLC(0.2) + Unsup Bal-32", "clc02_unsup_bal32"),
        ("Stage 4a: Oracle FIFO-32 (a=0.3)", "oracle_fifo32"),
        ("Stage 4b: Oracle Random-32 (a=0.3)", "oracle_random32"),
        ("Stage 4c: Oracle Bal-32 (a=0.3)", "oracle_balanced32"),
    ]:
        m = m_dict[k]
        pc = m["per_class"]
        print(f"  {tag:36s} | MF1={m['macro_f1']*100:6.3f}% | k={m['kappa']:.4f} | Acc={m['accuracy']*100:5.2f}% | CE={m['ce']:.4f} | N1={pc['N1']*100:5.2f}% | N3={pc['N3']*100:5.2f}% | REM={pc['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}")
    for bk in boot_keys:
        b = m_dict[bk]
        print(f"  {bk:28s}: wins={b['wins']} | dMF1 CI=[{b['dmf1_ci'][0]:+.3f}, {b['dmf1_ci'][1]:+.3f}]pp (P>0: {b['dmf1_p_pos']*100:.1f}%) | dk CI=[{b['dk_ci'][0]:+.4f}, {b['dk_ci'][1]:+.4f}]")


def main():
    assert not (OUT_DIR / "seal_receipt.json").exists(), "TEST SEAL ALREADY EXISTS! Refusing to run test split twice."
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    extracted, metas, results_all, probs_all = {}, {}, {}, {}
    for name, spec in TARGETS.items():
        data, meta = extract_test_split(name, spec, device)
        metrics, probs = evaluate_locked_stack(data)
        extracted[name] = data
        metas[name] = meta
        results_all[name] = metrics
        probs_all[name] = probs

    # Fold0 FIFO16 vs FIFO8 paired test comparison
    f0_y = extracted["fold0_fifo16_e08"]["Y"]
    f0_sub = extracted["fold0_fifo16_e08"]["SUB"]
    assert np.array_equal(f0_y, extracted["fold0_fifo8_e08"]["Y"])
    f0_fifo_cmp = dict(
        baseline_f16_vs_f8=boot_diff(probs_all["fold0_fifo8_e08"]["baseline"], probs_all["fold0_fifo16_e08"]["baseline"], f0_y, f0_sub),
        probe2b_f16_vs_f8=boot_diff(probs_all["fold0_fifo8_e08"]["probe_2b"], probs_all["fold0_fifo16_e08"]["probe_2b"], f0_y, f0_sub),
        clc02_f16_vs_f8=boot_diff(probs_all["fold0_fifo8_e08"]["clc_b02"], probs_all["fold0_fifo16_e08"]["clc_b02"], f0_y, f0_sub),
    )

    # Cross-Fold Pooled TEST (fold0_fifo16_e08 + fold1_fifo16_e10)
    d0, d1 = extracted["fold0_fifo16_e08"], extracted["fold1_fifo16_e10"]
    p0, p1 = probs_all["fold0_fifo16_e08"], probs_all["fold1_fifo16_e10"]
    Y_pool = np.concatenate([d0["Y"], d1["Y"]])
    # Prefix fold id to subject block so bootstrap handles fold0+fold1 blocks cleanly even if any subject overlaps
    SUB_pool = np.concatenate([np.array([f"f0:{s}" for s in d0["SUB"]]), np.array([f"f1:{s}" for s in d1["SUB"]])])
    overlap_subs = sorted(set(metas["fold0_fifo16_e08"]["test_subjects"]) & set(metas["fold1_fifo16_e10"]["test_subjects"]))

    pool_probs = {k: np.concatenate([p0[k], p1[k]]) for k in p0}
    pooled = {k: eval_probs(pool_probs[k], Y_pool) for k in pool_probs}
    pooled.update(
        n_epochs=int(len(Y_pool)),
        n_recordings=metas["fold0_fifo16_e08"]["n_recordings"] + metas["fold1_fifo16_e10"]["n_recordings"],
        n_subject_blocks=len(set(SUB_pool.tolist())),
        cross_fold_subject_overlap=overlap_subs,
        boot_2b_vs_base=boot_diff(pool_probs["baseline"], pool_probs["probe_2b"], Y_pool, SUB_pool),
        boot_clc02_vs_2b=boot_diff(pool_probs["probe_2b"], pool_probs["clc_b02"], Y_pool, SUB_pool),
        boot_clc02_vs_base=boot_diff(pool_probs["baseline"], pool_probs["clc_b02"], Y_pool, SUB_pool),
        boot_ubal_vs_base=boot_diff(pool_probs["baseline"], pool_probs["clc02_unsup_bal32"], Y_pool, SUB_pool),
        boot_ubal_vs_ufifo=boot_diff(pool_probs["clc02_unsup_fifo32"], pool_probs["clc02_unsup_bal32"], Y_pool, SUB_pool),
        boot_oracle_bal_vs_fifo=boot_diff(pool_probs["oracle_fifo32"], pool_probs["oracle_balanced32"], Y_pool, SUB_pool),
    )

    boot_keys = ("boot_2b_vs_base", "boot_clc02_vs_2b", "boot_clc02_vs_base", "boot_ubal_vs_base", "boot_ubal_vs_ufifo", "boot_oracle_bal_vs_fifo")
    print_block(f"FOLD0 FIFO16 E08 HELD-OUT TEST ({metas['fold0_fifo16_e08']['n_recordings']} nights, {metas['fold0_fifo16_e08']['n_subjects']} subjects, {metas['fold0_fifo16_e08']['n_epochs']} epochs)", results_all["fold0_fifo16_e08"], boot_keys)
    print_block(f"FOLD0 FIFO8  E08 HELD-OUT TEST ({metas['fold0_fifo8_e08']['n_recordings']} nights, {metas['fold0_fifo8_e08']['n_subjects']} subjects, {metas['fold0_fifo8_e08']['n_epochs']} epochs)", results_all["fold0_fifo8_e08"], boot_keys)
    print("\n--- FOLD0 TEST PAIRED: FIFO16 vs FIFO8 (BOTH E08) ---")
    for k, b in f0_fifo_cmp.items():
        print(f"  {k:24s}: wins={b['wins']} | dMF1 CI=[{b['dmf1_ci'][0]:+.3f}, {b['dmf1_ci'][1]:+.3f}]pp (P>0: {b['dmf1_p_pos']*100:.1f}%)")

    print_block(f"FOLD1 FIFO16 E10 HELD-OUT TEST ({metas['fold1_fifo16_e10']['n_recordings']} nights, {metas['fold1_fifo16_e10']['n_subjects']} subjects, {metas['fold1_fifo16_e10']['n_epochs']} epochs)", results_all["fold1_fifo16_e10"], boot_keys)
    print_block(f"CROSS-FOLD POOLED HELD-OUT TEST ({pooled['n_recordings']} nights, {pooled['n_subject_blocks']} subject-blocks, {pooled['n_epochs']} epochs, overlap={overlap_subs})", pooled, boot_keys)

    full_out = dict(
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=1,
        metas=metas,
        fold0_fifo16_e08=results_all["fold0_fifo16_e08"],
        fold0_fifo8_e08=results_all["fold0_fifo8_e08"],
        fold0_fifo16_vs_fifo8=f0_fifo_cmp,
        fold1_fifo16_e10=results_all["fold1_fifo16_e10"],
        cross_fold_pooled_test=pooled,
    )
    res_path = OUT_DIR / "results.json"
    res_path.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    receipt = dict(
        status="SEALED_ONCE",
        sealed_at_utc=full_out["sealed_at_utc"],
        test_calls=1,
        results_sha256=file_sha256(res_path),
        checkpoints={k: dict(sha256=v["ckpt_sha256"], epoch=v["epoch"], fold=v["fold"]) for k, v in metas.items()},
    )
    (OUT_DIR / "seal_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSEALED ONCE -> {res_path} (sha256={receipt['results_sha256'][:12]})", flush=True)


if __name__ == "__main__":
    main()
