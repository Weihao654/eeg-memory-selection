# Complete 5-Fold Cross-Validation Held-Out Test Seal Report (`final-5fold-78sub-seal-r1`)

**Seal Status**: `SEALED_5FOLD_78SUBJECTS` (`sealed_at_utc = 2026-11-25T06:33:05Z`)  
**Benchmark Coverage**: **100% of Sleep-EDF (`recording-bridge` 5-Fold CV)** — **5 folds**, **78 completely disjoint held-out test subjects (`0` overlap)**, **153 full-night PSG recordings**, **`195,469` valid 30-second epochs**.  
**Model & Protocol**: Random-init `NeurDuo-Small` (`seed 1`, `head_base_lr = 2.0e-4`, `memory_bank_size = 16` (`FIFO16`), 20-epoch cosine schedule, early-stopped by `val_kappa` within `e01–e10`, `0` test calls during training). `fold0` and `fold1` verified bit-for-bit (`< 1e-12`) against `final-test-seal-r1`.  
**Audit Artifacts**:
- Script: [m2_full_5fold_test_seal.py](file:///D:/EEG/code/m1_memory_development/experiments/m1/m2_full_5fold_test_seal.py)
- Raw JSON: [results.json](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/final-5fold-78sub-seal-r1/results.json) (`sha256: 90dbb169c04f...`)
- Seal Receipt: [seal_receipt.json](file:///D:/EEG/code/m1_memory_development/experiments/m1/evidence/final-5fold-78sub-seal-r1/seal_receipt.json)

---

## 1. Main Table: Complete 5-Fold Pooled Held-Out Test Results (78 Disjoint Subjects, 153 Nights, 195,469 Epochs)

All M2 inference methods require **`0` extra trainable parameters**, **`0` optimizer updates**, **`< 0.03 ms`** CPU overhead per 30-second epoch, and operate **strictly causally** (`s ≤ t` for Stages 1–3; `s ≤ t - 20` for external memory banks).

| Method | Pooled MF1 (78 Subj) | 5-Fold Mean ± SD | Pooled κ | Pooled Acc | CE ↓ | N1 F1 | N3 F1 | REM F1 | N1 AP | 78-Subject Paired Bootstrap (`B = 2000`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline** (indep 10m windows) | 70.937% | 70.71% ± 1.81% | 0.7000 | 78.50% | 0.6194 | 41.51% | 71.62% | 69.42% | 0.4068 | — |
| **Stage 1: Probe 2B** (`L=20` causal slide) | **72.390%** | **72.11% ± 1.90%** | 0.7137 | 79.43% | 0.5981 | 43.45% | 72.19% | 73.52% | 0.4253 | **vs Base: `64/78`, `[+1.097, +1.781] pp` (`100.0%`)** |
| **Stage 2: `2B + CLC (β=0.2)` [LOCKED]** | **72.803%** | **72.60% ± 1.95%** | 0.7150 | 79.42% | 0.6056 | **44.73%** | **72.69%** | **73.83%** | 0.4287 | **vs 2B: `64/78`, `[+0.260, +0.570] pp` (`100.0%`)**<br>**vs Base: `69/78`, `[+1.558, +2.162] pp` (`100.0%`)** |
| Stage 3a: `CLC(0.2) + Unsup FIFO-32` | 72.385% | 72.10% ± 1.96% | 0.7133 | 79.37% | 0.6017 | 43.83% | 71.59% | 73.69% | 0.4266 | Control (unsupervised FIFO-32) |
| **Stage 3b: `CLC(0.2) + Unsup Bal-32`** | **72.787%** | **72.56% ± 1.95%** | **0.7154** | **79.47%** | **0.5973** | 44.64% | 72.57% | **73.83%** | **0.4313** | **vs `Unsup FIFO-32`: `60/78`, `[+0.245, +0.569] pp` (`100.0%`)**<br>**vs Base: `67/78`, `[+1.541, +2.139] pp` (`100.0%`)** |
| Stage 4a: Oracle `FIFO-32` (`α=0.3`) | 72.352% | 72.01% ± 1.92% | 0.7201 | 80.04% | 0.5659 | 42.24% | 71.60% | 74.17% | 0.4509 | Gate 1 FIFO control |
| Stage 4b: Oracle `Random-32` (`α=0.3`) | 72.466% | 72.17% ± 1.68% | 0.7206 | 80.09% | 0.5550 | 41.38% | 73.50% | 73.79% | 0.4483 | Gate 1 Random control |
| **Stage 4c: Oracle `Balanced-32` (`α=0.3`)** | **73.768%** | **73.55% ± 1.94%** | **0.7297** | **80.63%** | **0.5434** | **45.13%** | **74.52%** | **74.66%** | **0.4750** | **vs `Oracle FIFO-32`: `71/78`, `[+1.152, +1.700] pp` (`100.0%`)** |

---

## 2. Per-Fold Held-Out Test Breakdown (`5 / 5` Folds Consistent on Every Claim)

| Fold | Best Ep | Test Subj | Nights | Valid Epochs | Baseline | Stage 1 (`2B`) | Stage 2 (`2B+CLC`) | Stage 3a (`Unsup FIFO-32`) | Stage 3b (`Unsup Bal-32`) | Oracle `FIFO-32` | Oracle `Bal-32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fold 0** | e08 | 16 | 32 | 42,254 | 71.170% | 71.457% | **72.280%** | 71.148% | **72.142%** | 71.179% | **73.469%** |
| **Fold 1** | e10 | 16 | 32 | 45,000 | 67.747% | 69.377% | **69.744%** | 69.365% | **69.718%** | 69.139% | **70.547%** |
| **Fold 2** | e08 | 16 | 30 | 34,474 | 70.472% | 72.084% | **72.412%** | 72.284% | **72.366%** | 72.487% | **73.527%** |
| **Fold 3** | e06 | 15 | 29 | 36,970 | 72.451% | 74.433% | **75.087%** | 74.513% | **74.979%** | 74.034% | **75.907%** |
| **Fold 4** | e09 | 15 | 30 | 36,771 | 71.712% | 73.201% | **73.463%** | 73.169% | **73.590%** | 73.214% | **74.294%** |
| **Mean ± SD** | — | **78** | **153** | **195,469** | **70.71 ± 1.81%** | **72.11 ± 1.90%** | **72.60 ± 1.95%** | **72.10 ± 1.96%** | **72.56 ± 1.95%** | **72.01 ± 1.92%** | **73.55 ± 1.94%** |

---

## 3. Final Publication Conclusions (100% Sleep-EDF, 78 Disjoint Subjects)

1. **`5 / 5` Fold Unanimous Consistency (`P = 100.0%` on All 4 Core Claims)**:
   - **Stage 1 (`Probe 2B` > `Baseline`)**: Wins on `5 / 5` folds and **`64 / 78` subjects** (**`+1.453 pp`** MF1, **`+0.0137`** κ, REM **`+4.10 pp`**, 95% CI `[+1.097, +1.781] pp`, `P = 100.0%`).
   - **Stage 2 (`2B + CLC β = 0.2` > `Probe 2B` and `Baseline`)**: Wins on `5 / 5` folds (`64 / 78` vs 2B, **`69 / 78` (`88.5%`) vs Baseline**), lifting pooled performance from `70.937% →` **`72.803%` Macro-F1 (`+1.866 pp`, 95% CI `[+1.558, +2.162] pp`, `P = 100.0%`)** and **`0.7000 → 0.7150` κ (`+0.0150`)**, with N1 F1 `+3.22 pp`, N3 F1 `+1.07 pp`, REM F1 `+4.41 pp`.
   - **Stage 3 (`CLC + Unsup Balanced-32` > `CLC + Unsup FIFO-32`)**: Wins on **`5 / 5` folds** and **`60 / 78` subjects** (**`+0.402 pp`**, 95% CI `[+0.245, +0.569] pp`, **`P = 100.0%`**), achieving the best unsupervised κ (**`0.7154`**), Accuracy (**`79.47%`**), CE (**`0.5973`**), and N1 AP (**`0.4313`**) at `6.48 ms` per 30-second epoch (`4,626×` faster than real-time).
   - **Stage 4 (`Oracle Balanced-32` > `Oracle FIFO-32`)**: Wins on **`5 / 5` folds** and **`71 / 78` subjects (`91.0%`)** (**`+1.416 pp`**, 95% CI `[+1.152, +1.700] pp`, **`P = 100.0%`**), reaching **`73.768%` Macro-F1 / `0.7297` κ / `0.4750` N1 AP** (`+2.831 pp` over Baseline), establishing the remaining `+0.97 pp` upper bound for future end-to-end whole-night memory training (M3).
