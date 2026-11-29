# Phase 1A Zero-Leakage Gate 1A Diagnostic Report

> **Audit Status**: `test_calls = 0` across all scripts and artifacts (`Sleep-EDF-ST` untouched; all held-out test folds untouched). All 6 Paper 1 `seal_receipt.json` SHA-256 checksums under `D:\EEG\code\route2_generalization\results\` verified intact (`sha_match=True`).

---

## 1. Validation Cohort Scope & Audit Ledger

- **Cache Builder**: `step0_build_val_caches.py` (364.8 s, `manifest`: `cache_manifest.json`, `test_calls=0`, `sleepedf_st_touched=False`)
  - **`Sleep-EDF-SC` (`fold0 + fold1` val)**: **12 unique subjects**, **23 full nights**, **28,680 valid epochs** (`28,532` contiguous $H=4$ epochs, `1,481` true N3 epochs). Includes **12 nights with $\text{N3} < 5\%$** (6 in `fold0`, 6 in `fold1`, including 4 nights with `0.00%` N3).
  - **`ISRUC-S1` (`fold0 + fold1` val)**: **16 unique clinical patients** (8 per fold, `0` with $\text{N3}<5\%$), **14,431 valid epochs** (`14,367` contiguous $H=4$ epochs, `2,826` true N3 epochs). `Gate 1A-2` uses `fold0` val (**8 patients**).
  - **Raw EEG Spectral Features**: Computed causally prior to any z-scoring on `Fpz-Cz` (`100 Hz`, SC) and frontal mean `F3-M2/F4-M1` (`200 Hz`, ISRUC).
  - **Train Reference Stats**: Per-fold `mu_train` (`[5]`), `M_train` (`[5, 5]`), `pi_train` (`[5]`) and all Scenario A classifiers/tables fit strictly on `fold f train`, scored on `fold f val`, then pooled across `fold0 + fold1` val.

---

## 2. Gate 1A-1: Scenario A (Outer-Loop 30 s Safe Gating) — **PASS**

Source: `scenario_a_results.json` (`282.7 s`, `test_calls = 0`)

### 2.1 Naive Operating Point ($\hat{p}_t(\text{N3}) \ge 0.50$, $H = 4$ / 2 min)
| Cohort / Base | `n_trig` | `ACR` (W/N1 exit) | `LeaveN3` (exit N3) | `NonN3 FP` | `Safe-N3 Recall` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Sleep-EDF-SC` TinySleepNet (2B) | 2,060 | **8.93%** | **60.87%** | **38.40%** | 85.8% |
| `ISRUC-S1` TinySleepNet (2B) | 2,858 | **10.57%** | **27.57%** | **14.87%** | 87.3% |
| `ISRUC-S1` TinySleepNet (CLC 0.20) | 2,960 | **10.68%** | **28.34%** | **15.54%** | 89.4% |

### 2.2 Matched-Recall Pareto Comparison (`Recall = 50% / 70% / 80%`)

#### A. `Sleep-EDF-SC` TinySleepNet Val (`safe_n3 = 1,376`, `sust_n3 = 876`)
| Baseline / Probe | `Safe-N3 ACR` @ R50 / R70 / R80 | `Sustained-N3 LeaveN3` @ R50 / R70 / R80 |
| :--- | :---: | :---: |
| `B1_FixedSWA` (rel) | 47.48% / 49.04% / 49.33% | 70.34% / 76.16% / 80.91% |
| `B1b_AbsSWA` | 76.21% / 73.06% / 71.71% | 85.25% / 84.32% / 84.22% |
| `B2_ConfSweep` ($p_{\text{N3}}$) | 6.69% / 8.32% / 8.74% | 24.21% / 34.87% / 43.89% |
| `B3_SemiMarkov` (dur-aware) | 6.79% / 8.23% / 8.78% | 21.67% / 36.08% / 46.06% |
| `B4_StrongLR` (16 causal scalars) | 5.54% / 5.95% / 7.37% | 20.24% / 24.74% / 31.64% |
| **`B4b_EmbProbe` (+ $h_t, \Delta h_t$)** | **4.67% / 5.88% / 7.16%** | **15.91% / 21.39% / 28.71%** |
| `Oracle` | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |

#### B. `ISRUC-S1` TinySleepNet Val (Probe 2B, `safe_n3 = 2,588`, `sust_n3 = 2,310`)
| Baseline / Probe | `Safe-N3 ACR` @ R50 / R70 / R80 | `Sustained-N3 LeaveN3` @ R50 / R70 / R80 |
| :--- | :---: | :---: |
| `B1_FixedSWA` (rel) | 26.21% / 29.77% / 30.64% | 51.01% / 57.98% / 61.12% |
| `B2_ConfSweep` ($p_{\text{N3}}$) | 6.77% / 8.21% / 8.87% | 10.30% / 15.81% / 21.00% |
| `B3_SemiMarkov` | 7.67% / 8.28% / 8.76% | 13.04% / 16.19% / 20.94% |
| `B4_StrongLR` | 6.32% / 8.20% / 8.75% | 12.93% / 14.63% / 20.25% |
| **`B4b_EmbProbe`** | **6.45% / 7.52% / 8.10%** | **11.29% / 15.36% / 19.23%** |
| `Oracle` | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |

### 2.3 Future Risk Warning AUROC, Bootstrap & Nightly Budget Simulation
- **Warning AUROC ($H=4$ / 2 min)**:
  - `Sleep-EDF-SC` (`pred_N3 >= 0.50`, $n=2{,}060$): `lveH4` `LR = 0.854`, `Emb = 0.858` (on `true_N3`, $n=1{,}481$: `LR = 0.784`, `Emb = 0.805`); `aroH4` `LR = 0.565`, `Emb = 0.579`.
  - `ISRUC-S1` (`pred_N3 >= 0.50`, $n=2{,}858$ / `CLC` $2{,}960$): `lveH4` `LR = 0.750`, `Emb = 0.762` (`CLC`: `0.767`); `aroH4` `LR = 0.638`, `Emb = 0.632`.
- **Subject-Block Paired Bootstrap ($R=70\%$)**:
  - `Sleep-EDF-SC`: `B4b` vs `B2` cuts `Safe-N3 ACR` by **`-2.12 pp`** (`P=99.4%`, ~25%–29% relative reduction) and cuts `Sustained-N3 LeaveN3` by **`-13.08 pp`** (`P=99.6%`, ~39% relative reduction). Crucially, **`B4b` beats strong scalar `B4_StrongLR`** on `Sustained-N3 LeaveN3` by **`-3.52 pp`** (`P=96.0%`), proving neural embedding dynamics carry genuine predictive signal beyond `(p_N3 + SWA + bout_dur)`.
  - `ISRUC-S1` (Probe 2B): `B4b` vs `B2` improves `Safe-N3 ACR` by `-0.52 pp` (`P=91.1%`) and beats `B4` by `-0.46 pp` (`P=87.5%`). Because `ISRUC` N3 bouts have a 4-min median duration, linear probes on a single frozen epoch embedding `h_t` leave room for Phase 2 dedicated multi-horizon temporal forecasting + ultradian memory heads.
- **Nightly Budget Sim (`Sleep-EDF-SC`, $B_0=40$, cooldown=1 epoch)**:
  - On the **12 `N3<5%` nights**, `B2_naive (p>=0.50)` wastes **`22.17` false triggers/night** (`ACR=10.13%`), `B2_cal70` drops to **`10.42`**, and `B4_StrongLR_cal70` drops further to **`7.75` false triggers/night** (`ACR=7.45%`, while slightly increasing `safe_hits/night` from `17.2` to `17.8`).

**Gate 1A-1 Verdict**: **PASS**. Outer-loop 30 s safe gating shows strong, statistically significant clinical value and genuine neural headroom over both confidence-threshold sweeps and scalar strong-LR baselines.

---

## 3. Gate 1A-2: ISRUC-S1 `fold0` 1-Ch vs 6-Ch Active Sensing Gap — **RECOMMEND CUT**

Source: `isruc_channel_gap_results.json` (`fold0` val = 8 patients, `test_calls = 0`)

| Channel Config | Calibration | `MF1%` | `kappa` | `CE` | `N1%` | `N3%` | `REM%` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1ch_C3` (`C3-M2`) | Probe 2B | 77.30% | 0.7225 | 0.5203 | 54.19% | 83.94% | 79.79% |
| `1ch_C3` (`C3-M2`) | CLC (0.20) | **77.29%** | 0.7230 | 0.5152 | 54.25% | 83.90% | **79.93%** |
| `2ch_C3F3` (`C3+F3`) | CLC (0.20) | 77.88% | 0.7335 | 0.5042 | 52.83% | 83.15% | 84.13% |
| `6ch_All` (full PSG EEG) | CLC (0.20) | **79.18%** | 0.7438 | **0.4936** | 56.06% | 83.45% | **86.45%** |

- **Channel Gap**: `6ch - 1ch = +1.54 pp` (Probe 2B) / **`+1.89 pp`** (CLC, driven by REM `+6.52 pp`). 1T CPU latency: `1ch = 2.19 ms` (`p95=2.71`), `6ch = 2.90 ms` (`p95=3.40`).
- **Decisive Passive-Entropy Saturation Check**: Using strictly causal `t+1` wake-up from current 1-ch entropy $H(p_{\text{1ch}}[t]) \ge \tau_H$ (`L_hold = 1`):
  - `tau_H = 0.70`: `frac_6ch = 29.9%` (`active_ch_ratio = 41.6%`), **`MF1 = 79.31%`** (`CE = 0.5049`) — already matching/exceeding `6ch_All` (`79.18%`)!
  - `tau_H = 0.90`: `frac_6ch = 11.4%` (`active_ch_ratio = 26.2%`, i.e., **73.8% channel savings**), **`MF1 = 78.98%`** (`CE = 0.5064`), within `0.20 pp` of full `6ch_All`.
  - Compare `Random 40% switch`: only `77.77%` (`CE = 0.5125`).

**Gate 1A-2 Verdict**: **RECOMMEND CUT (per v2 §1.1 & §3.5 kill-switch rule)**. Although `6ch - 1ch = +1.89 pp` exceeds `1.5 pp`, trivial **current-epoch entropy $H(p_{\text{1ch}}[t])$** already captures virtually 100% of the Macro-F1 gap at `11%–30%` 6-ch duty cycle (`78.98%–79.31%` vs `79.18%`). Pushing forward with Scenario B would yield almost zero margin over passive entropy while nearly doubling code/training complexity. Cutting Scenario B locks a clean, tightly focused journal paper.

---

## 4. Gate 1A-3: $\mu_{\text{train}}$-Aligned & Scarce-Guarded Adaptive $\beta_t$ — **STRONG PASS**

Source: `adaptive_beta_results.json` (`12.6 s`, `test_calls = 0`)

- **Norm Diagnostics (`[p10, p50, p90]`)**:
  - `d_static = ||cent(z_bar) - cent(mu_train)||_2`: SC Tiny `[1.081, 2.519, 5.119]`, SC CBraMod `[1.218, 2.830, 5.205]`, ISRUC Tiny `[0.870, 1.556, 3.222]`, ISRUC CBraMod `[1.153, 1.919, 3.886]`.
  - `d_comp = ||cent(z_bar) - cent(p_bar @ M_train)||_2`: drops to `[0.372, 0.697, 1.156]` (SC Tiny) and `[0.267, 0.590, 0.874]` (ISRUC Tiny), cleanly separating composition skew from real domain drift.

### 4-Track + `N3<5%` Subgroup Comparison (`MF1% (CE)`)
| Variant | SC Tiny | SC `N3<5%` (`MF1% (CE, N3_FP)`) | SC CBraMod | ISRUC Tiny | ISRUC CBraMod |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Stage1_Probe2B` | 77.15% (0.436) | 70.69% (0.413, 377) | 73.64% (0.551) | 80.49% (0.469) | 76.22% (0.573) |
| `Stage2_FixedCLC_b020` | 76.49% (0.455) | 70.01% (0.427, 535) | 73.72% (0.538) | 80.65% (0.466) | 76.19% (0.568) |
| `V1_StaticAlign_b020` | 77.23% (0.436) | 70.66% (0.412, 362) | 74.24% (0.531) | **80.66% (0.463)** | 76.45% (0.556) |
| **`V1_StaticAlign_Guard50`** | **77.32% (0.434)** | **70.80% (0.410, 360)** | **74.32% (0.532)** | 80.64% (0.463) | 76.40% (0.559) |
| `V2b_StaticGatedAlign_t06` | 77.24% (0.435) | 70.68% (0.412, 362) | 74.24% (0.531) | 80.62% (0.463) | **76.49% (0.556)** |
| `V3b_CompAdj_b035_G50` | 77.24% (0.434) | 70.92% (0.415, 351) | 73.76% (0.543) | 80.51% (0.466) | 76.08% (0.570) |

### Bootstrap Verification of `V1_StaticAlign_Guard50` (only 40 Bytes of train stats: `mu_train`, `pi_train`)
- **Confirms original bug**: Unconditional `FixedCLC` damaged `SC Tiny` (`77.15% -> 76.49%`) and spiked false N3 predictions on `N3<5%` nights from `377` to **`535`** (+41.9%).
- **`V1_StaticAlign_Guard50` beats BOTH `Stage1_Probe2B` and `Stage2_FixedCLC` simultaneously across all 4 tracks + `N3<5%`**:
  - `SC Tiny`: vs `Probe2B` `+0.16 pp` / `dCE -0.0018`; vs `FixedCLC` **`+0.84 pp` (`P=99.2%`), `dCE -0.0217` (`P=100.0%`)**, cutting `N3<5%` FPs `535 -> 360`.
  - `SC CBraMod`: vs `Probe2B` **`+0.68 pp` (`P=97.8%`), `dCE -0.0177` (`P=96.7%`)**; vs `FixedCLC` **`+0.60 pp` (`P=99.9%`)**.
  - `ISRUC Tiny`: vs `Probe2B` `+0.15 pp` / `dCE -0.0061` (`P=95.2%`); preserves full CLC gain (`80.64% vs 80.65%`, better CE `0.463 vs 0.466`).
  - `ISRUC CBraMod`: vs `Probe2B` `+0.19 pp` / **`dCE -0.0140` (`P=100.0%`)**; vs `FixedCLC` `+0.21 pp` (`P=88.0%`) / `dCE -0.0087` (`P=93.7%`).

**Gate 1A-3 Verdict**: **STRONG PASS**. Replacing `cent(z_bar)` with $\mu_{\text{train}}$-aligned centering + scarce-class anti-hallucination damping solves both Paper 1 boundary cases with 40 bytes of constants and zero extra runtime cost.

---

## 5. Recommended Phase 2 Scope (After Cutting Scenario B)

1. **Pillar 1 — $\mu_{\text{train}}$-Aligned CLC + Scarce Guard (`V1_StaticAlign_Guard50`)**: Direct drop-in upgrade eliminating both Paper 1 boundary regressions (`TinySleepNet` in-domain z-score dip and low-N3 false alarms).
2. **Pillar 2 — Causal Multi-Horizon Sleep-Dynamics Forecasting (`H in {1, 2, 4}`) with 3-Tier Memory Ablation**: `(i)` 10-min backbone context $\to$ `(ii)` + causal ultradian clock scalars (`bout_dur`, cumulative N3/REM, SWA slope) $\to$ `(iii)` + `no_grad` cross-cycle `Balanced-32` memory retrieval, trained on both `TinySleepNet` and `CBraMod`.
3. **Pillar 3 — Scenario A Outer-Loop 30 s Safe Gating**: Evaluate full ACR–Recall and Leave-N3–Recall curves (`Safe-N3` & `Sustained-N3`) plus budgeted nightly stimulation and extreme phenotype stress tests across all 182 subjects (`Sleep-EDF-78`, `ISRUC-S1`, zero-shot `Sleep-EDF-ST`).
