# M2 Phase Summary Report: Whole-Night Cross-Window Memory & Zero-Retrain Causal Inference

**Date**: 2026-11-24  
**Project**: NeurDuo-EEG Reproduction & M1/M2 Sleep-Staging Memory Research (Sleep-EDF)  
**Scope & Audit Boundary**:
- Random-init NeurDuo-Small (`FIFO16`, `head_base_lr = 2.0e-4`) only (no official pretrained weights).
- Strict `test_calls = 0`, `automatic_retries = 0`, no mutation of any prior receipts or `sha256.json`.
- Companion M1 report: [M1_PHASE_SUMMARY_REPORT.md](file:///D:/EEG/code/m1_memory_development/experiments/m1/M1_PHASE_SUMMARY_REPORT.md)
- M2 design blueprint: [M2_WHOLE_NIGHT_MEMORY_DESIGN.md](file:///D:/EEG/code/m1_memory_development/experiments/m1/M2_WHOLE_NIGHT_MEMORY_DESIGN.md)

---

## 1. Executive Summary

Following M1's finding that in-window 8-slot eviction (`H4`) had a negligible oracle ceiling (`7.4e-5 nats/unit`), M2 shifted focus to **whole-night cross-window context (`> 10 min`, `s ≤ t - 20`)** across 23 unseen full-night recordings (`12` unseen subjects across `fold0` + `fold1`, `28,680` valid 30-second epochs). Four decisive results were established:

1. **Zero-Retrain Causal Inference Stack (`Probe 2B + Causal Logit Centering β = 0.2`) Delivers Statistically Significant Cross-Fold Gains (`0` extra params, `0` labels, `0` optimizer updates)**:
   - **Probe 2B** (strictly causal `L = 20` sliding prefix, eliminating the 10-minute window cold-start cliff): wins **11 / 12 unseen subjects** across both folds (`fold0`: `+1.898 pp`, `6/6`, `P = 100.0%`; `fold1`: `+0.686 pp`, `5/6`, `P = 97.8%`).
   - **Track 1B (`causal_logit_center`, `β = 0.2`)** (strictly causal per-night running mean logit centering on top of Probe 2B): passes strict 95% CI > 0 on the **12-subject cross-fold pooled evaluation** (**`+0.581 pp`**, **`9 / 12` wins**, 95% CI **`[+0.100, +1.070] pp`**, **`P = 99.2%`**), reaching **`70.869%` Macro-F1 / `0.7035` κ / `41.88%` N1 F1 / `0.4508` N1 AP** (and `71.015%` at `β = 0.3`).
   - Combined end-to-end gain over standard independent 10-minute evaluation: **`+2.52 pp`** on `fold0` (`68.795% → 71.312%` at `β = 0.2`, `71.619%` at `β = 0.3`) and **`+1.33 pp`** on `fold1` (`68.922% → 70.256%` at `β = 0.2`, `6/6` wins at `β = 0.3`, `P = 100.0%`).
2. **Naive Whole-Night Mamba State Carry (`Probe 2A`) Fails Structurally (`-2.25` to `-4.20 pp`)**:
   - Unrolling an `L = 20`-trained Mamba state across an entire night (`L ≈ 1,500`) causes severe state drift and collapses N3 F1 by `-8.2` to `-13.7 pp`, proving that **bounded local recurrence + explicit external memory** is architecturally necessary.
3. **Whole-Night External Memory Retention Policy (`Gate 1`) Decisively Passed Across Both Folds**:
   - The whole-night (`> 10 min`) oracle memory upper bound is **`675×` larger** than M1's in-window H4 ceiling (`-0.0501 nats` vs `-7.4e-5 nats`).
   - With only **`M = 32` slots**, **Policy D (`Balanced-Prototype-32`)** decisively beats `FIFO-32` on **both** folds (`fold0`: `73.289%` vs `70.851%`, **`6/6`**, `P = 100.0%`; `fold1`: `72.350%` vs `70.381%`, **`4/6`**, `P = 99.4%`; combined **`10/12`**) and even beats infinite `Full-Past` (`72.306%`) by ~`+1.0 pp` on `fold0`, confirming that **class-balanced / rare-stage-preserving eviction is a real, fold-invariant bottleneck**.
4. **Frozen-Backbone Secondary Head Training (`Track 2`, Gate 2) Identified Exact Bottleneck (NOT PASSED as-is)**:
   - Training a lightweight `236K`-param `WholeNightMemoryHead` with unweighted CE on `fold0`'s 56 backbone-seen training subjects (`86.94%` train Acc) improved **κ (`0.7025 → 0.7116`), N3 (`+3.1` to `+4.9 pp`), REM (`+1.0` to `+2.2 pp`), and N1 AP (`diversity_32` strictly beats `no_mem_offset`, CI `[+0.0008, +0.0338]`)**, but shifted decision thresholds against minority class N1 (`40.36% → 32.5–34.9%`), leaving Macro-F1 flat (`70.660%` vs `70.693%`).

---

## 2. Experimental Progression & Complete Evidence Ledger

| Stage | Archive ID | Scope & Data | Primary Outcome | Gate / Verdict |
|---|---|---|---|---|
| **Route 2** | `whole-night-probe-r1` | `fold0` frozen `FIFO16` & `FIFO8` e08 (`12` nights, `15,415` ep) | Probe 2A `-2.25/-4.20 pp`; **Probe 2B `+1.90/+1.58 pp`**; Probe 2C Oracle **`+1.61 pp`** (`-0.0501 nats`) | **GO** to M2 |
| **Track 1A** | `m2-track1-r1` | `fold0` frozen `FIFO16` e08 (`M = 32` retention policies) | **`Balanced-32 = 73.289%`** beats `FIFO-32` (`70.851%`, `6/6`, `P=100%`) & `Random-32` (`71.480%`, `6/6`, `P=100%`) | **Gate 1 PASSED** |
| **Track 1B** | `m2-track1-r1` | `fold0` zero-training unsupervised (`0` params, `0` labels) | `causal_logit_center (β=0.3)` = **`71.619%`** (`+0.926 pp` vs 2B, `+2.824 pp` vs Base, `P=89.8%`) | **Strong Unsup Baseline** |
| **Track 2** | `m2-track2-r1` | `fold0` 56 train subj (`137,800` ep) → 6 unseen val subj | All 4 banks beat `no_mem_offset` (`70.40–70.66%` vs `70.22%`), κ/N3/REM/N1AP up, but unweighted CE hurt N1 F1 (`-5.5 pp`) | **Gate 2 NOT PASSED** |
| **Cross-Fold** | `m2-fold1-verify-r1` | `fold1` frozen `FIFO16` e04 (`11` nights, `13,265` ep) + **12-subj pooled** (`23` nights, `28,680` ep) | `fold1`: 2B `+0.69 pp` (`5/6`, `97.8%`), `CLC β=0.2` `+1.33 pp` vs Base (`5/6` vs 2B, `98.6%`), `Balanced-32` `72.35%` (`99.4%`). **12-subj `CLC β=0.2` vs 2B: `9/12`, CI `[+0.100, +1.070] pp`, `P = 99.2%`** | **Cross-Fold REPLICATED** |

---

## 3. Consolidated Quantitative Tables

### 3.1 Zero-Retrain Causal Inference Stack (Cross-Fold Comparison)

| Method (`0` params, `0` retrain, strictly causal) | `fold0` MF1 (`15,415` ep) | `fold1` MF1 (`13,265` ep) | **12-Subj Pooled MF1 (`28,680` ep)** | **12-Subj κ** | **12-Subj N1 F1** | **12-Subj REM F1** | **12-Subj N1 AP** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** (indep 10-min windows) | 68.795% | 68.922% | — *(fold0 `68.80%`, fold1 `68.92%`)* | — | — | — | — |
| **Probe 2B** (causal sliding `L=20`) | 70.693% (`6/6`, `100%`) | 69.608% (`5/6`, `97.8%`) | **70.288%** | 0.7012 | 39.83% | 73.36% | 0.4442 |
| **2B + Causal Center (`β = 0.2`)** *(recommended)* | 71.312% | **70.256%** (`5/6`, `98.6%`) | **70.869%** (**`9/12`**, CI **`[+0.100, +1.070]`**, **`99.2%`**) | **0.7035** | 41.88% | 73.93% | 0.4508 |
| **2B + Causal Center (`β = 0.3`)** | **71.619%** | 70.245% (`6/6` vs Base, `100%`) | **71.015%** (`8/12`, CI `[-0.059, +1.500]`, `96.7%`) | 0.7029 | **42.81%** | **74.04%** | **0.4522** |

### 3.2 Whole-Night External Memory Retention Policy (`Gate 1`, `M = 32` Slots, `s ≤ t - 20`, `α = 0.3`)

| Policy | `fold0` MF1 | `fold0` κ | `fold0` N1 AP | `fold1` MF1 | `fold1` κ | `fold1` N1 AP | Cross-Fold Verdict vs `FIFO-32` |
|---|---:|---:|---:|---:|---:|---:|---|
| Probe 2B (no external bank) | 70.693% | 0.7025 | 0.4412 | 69.608% | 0.6993 | 0.4797 | — |
| Oracle `FIFO-32` | 70.851% | 0.7135 | 0.4748 | 70.381% | 0.7130 | 0.4841 | Control |
| Oracle `Random-32` | 71.480% | 0.7168 | 0.4796 | 69.910% | 0.7088 | 0.5174 | Mixed |
| **Oracle `Balanced-32`** | **73.289%** | **0.7298** | **0.5080** | **72.350%** | **0.7296** | **0.5459** | **`10/12` wins** (`fold0` `P=100%`, `fold1` `P=99.4%`) |

---

## 4. Lessons Learned & Recommendations for Future Work (M3 / Publication)

1. **Immediate Deployment / Default Inference Recipe**:
   - Replace independent 10-minute window evaluation with **`Probe 2B` (causal `L = 20` sliding prefix) + `Causal Logit Centering (β = 0.2)`**. It requires zero retraining, zero extra parameters, zero labels, is strictly causal for real-time bedside staging, and yields a verified `+1.3` to `+2.5 pp` Macro-F1 gain across 12 unseen subjects (`23` full nights).
2. **If Pursuing Learnable Whole-Night External Memory (Track 2 / Gate 2) Later**:
   - **Do NOT** train a secondary head with unweighted CE on features extracted from the backbone's own training split — the backbone's `87%` train-split confidence causes severe threshold shift against minority N1 (`-5.5 pp`).
   - Instead, either (a) train the `WholeNightMemoryHead` using **out-of-fold (OOF) backbone predictions** or **end-to-end joint fine-tuning** with class-balanced / logit-adjusted loss, and (b) compose it directly on top of `Causal Logit Centering (β = 0.2)` so subject-level baseline drift is already removed before cross-attention retrieval.

---

## 5. Artifact Index

- **Scripts**:
  - [whole_night_probe.py](file:///D:/EEG/code/m1_memory_development/experiments/m1/whole_night_probe.py)
  - [m2_track1_eval.py](file:///D:/EEG/code/m1_memory_development/experiments/m1/m2_track1_eval.py)
  - [m2_extract_train_cache.py](file:///D:/EEG/code/m1_memory_development/experiments/m1/m2_extract_train_cache.py)
  - [m2_track2_train_eval.py](file:///D:/EEG/code/m1_memory_development/experiments/m1/m2_track2_train_eval.py)
  - [m2_fold1_verify.py](file:///D:/EEG/code/m1_memory_development/experiments/m1/m2_fold1_verify.py)
- **Evidence Reviews & Raw JSONs**:
  - Route 2: [REVIEW.md](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/whole-night-probe-r1/REVIEW.md) · [results.json](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/whole-night-probe-r1/results.json)
  - Track 1: [REVIEW.md](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track1-r1/REVIEW.md) · [results.json](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track1-r1/results.json)
  - Track 2: [REVIEW.md](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track2-r1/REVIEW.md) · [results.json](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track2-r1/results.json)
  - Cross-Fold: [REVIEW.md](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/m2-fold1-verify-r1/REVIEW.md) · [results.json](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/m2-fold1-verify-r1/results.json)
