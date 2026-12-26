# Causal Online Calibration and Sleep-Dynamics Forecasting for Safe Closed-Loop Deep-Sleep Gating

**English** | [中文](README_CN.md)

[![Release](https://img.shields.io/badge/release-v0.2--unified--revision-blue)](https://github.com/Weihao654/eeg-memory-selection/releases/tag/v0.2-unified-revision)
[![Cohorts](https://img.shields.io/badge/evaluation-4%20cohorts%20%7C%201%2C176%20subjects-009E73)](#headline-sealed-results)
[![Causality](https://img.shields.io/badge/protocol-strictly%20causal%20%7C%20SHA--256%20sealed-0072B2)](#quick-verification-cpu-only-no-raw-eeg-required)

Research codebase for **strictly causal online calibration, explicit whole-night memory management, and predictive safety gating** for closed-loop slow-wave sleep (N3) neuromodulation on continuous full-night EEG.

> **Project Evolution:** This repository evolved from an isolated NeurDuo-EEG memory-selection baseline ([`v0.1-early-baseline`](https://github.com/Weihao654/eeg-memory-selection/tree/v0.1-early-baseline)) into a unified, dual-backbone, multi-center closed-loop sleep-dynamics framework evaluated across **4 cohorts, 1,176 unique subjects, 1,273 full-night PSGs, and 1,199,249 test 30 s epochs** (`v0.2-unified-revision`).

---

## Quick Navigation for Reviewers

| Resource | Description |
| :--- | :--- |
| [Master Evaluation Report](experiments/dynamics_gating/results/phase4/PHASE4_FINAL_MASTER_REPORT.md) | Sealed 4-cohort, 1,176-subject evaluation (including zero-shot PhysioNet 2018 MGH-994 & 4-architecture benchmarks) |
| [Cross-Backbone & Cross-Cohort Report](experiments/route2_generalization/ROUTE2_SUMMARY_REPORT.md) | Causal `TinySleepNet` & pretrained `CBraMod` generalization across Sleep-EDF-78, ISRUC-S1, and Sleep-EDF-ST |
| [Whole-Night Memory Report (5-Fold)](docs/reports/FINAL_5FOLD_78SUB_REPORT.md) | Complete 5-fold disjoint held-out test seal (78 subjects) for NeurDuo causal sliding context & external memory |
| [Manuscript Overview & Structure](paper_unified/UNIFIED_PAPER_OUTLINE.md) | Unified narrative, methodology blueprint, and tables/figures inventory |
| [Tables & Figures Generator](paper_unified/generate_tables_and_figures.py) | Regenerates all 6 LaTeX tables and 6 300-DPI figures directly from SHA-256-verified sealed JSONs |

---

## Overview & Three-Pillar Causal Architecture

Closed-loop acoustic or electrical slow-wave sleep (N3) neuromodulation requires strictly causal, per-epoch (30 s) control on low-power edge hardware. Standard real-time sleep stagers fail closed-loop deployment in **two coupled ways**: (1) calibration collapse or N3 false-positive surges under inter-subject and cross-hospital shift, and (2) myopic gating that stimulates immediately before macro-arousals (`W/N1`), sleep lightening, or transient 3–15 s cortical micro-arousals.

This repository implements and validates three strictly causal pillars:

1. **Pillar 1 — Guarded Anchored Causal Calibration (`V1_StaticAlign_Guard50`)**
   - Anchors causal running logit centering ($\beta = 0.20, t \ge 20$) to source training references $(\mu_{\text{train}}, \pi_{\text{train}})$ (40 bytes) with one-sided low-prevalence damping ($\rho = 0.50$).
   - Eliminates `Fixed CLC`'s false-N3 surge on low-deep-sleep nights (`N3 < 5%`: `SC Tiny` `2,382 → 1,462`, `ST Tiny` `187 → 74`, `-60.4%`) while achieving statistically significant cross-hospital staging gains on zero-shot **PhysioNet 2018 MGH-994** (`Tiny`: `68.37% → 69.07%`, `+0.70 pp`; `CBraMod`: `62.58% → 63.36%`, `+0.78 pp`, $P = 1.0000$, best CE `0.882 / 1.023`).
2. **Pillar 2 — Frozen-Backbone Modular Causal Dynamics Forecaster (`CausalDynamicsForecasterV2 / T3_Bal32_Gated`)**
   - Freezes causal staging backbones (zero current-stage regression; outperforms joint unfrozen fine-tuning on validation pilots) and attaches a lightweight `77.6K`-parameter causal sequence forecaster (`CausalGRU` + 14-d causal ultradian/homeostatic clocks + confidence-modulated LayerScale gated residual `Online Balanced-32` self-observed transition-outcome bank, **zero ground-truth labels**).
   - Validated across 4 parameter-matched sequence heads (`CausalGRU` 77.6K, `CausalTCN` 108.5K, `CausalTransformer` 101.8K, `CausalSSM` 75.6K; head latency `0.685–1.110 ms`) and 3 random seeds.
   - **Full 1-thread desktop CPU end-to-end latency & exact MACs**: `TinySleepNet` 2-ch/6-ch **`6.26 / 7.88 ms`** (`42.50M / 58.24M` MACs, `4,791× / 3,807×` real-time, `4.86 / 5.33 MB` fp32 weights); `CBraMod` 2-ch/6-ch **`25.71 / 51.72 ms`** (`326.94M / 913.56M` MACs, `1,167× / 580×` real-time, `25.76 / 26.54 MB` fp32 weights); dynamic persistent runtime RAM **`79,824 B` (`77.95 KB < 100 KB`)**.
3. **Pillar 3 — Safe Outer-Loop Gating & Real Micro-Arousal Verification**
   - Gates stimulation via calibrated `_joint` probabilities (`Safe-N3` and `Sustained-N3`).
   - Across **Portugal (`ISRUC-S1`, $N=82$) → Boston MGH (`PhysioNet 2018`, $N=994$, `887,621` epochs, `0` skipped)** zero-shot cross-hospital transfer—with zero micro-arousal labels seen during training—the locked system significantly reduces **macro-arousal collisions (`Macro-ACR`)**, **real 3–15 s AASM cortical micro-arousal collisions (`Micro-ACR`)**, and **deep-sleep destabilization (`Sustained-N3 Leave-N3`)** (all bootstrap $P = 1.0000$ on `CBraMod`).

---

## Visual Highlights

| Zero-Shot Cross-Hospital MGH-994 (`N = 994`, Real 3–15 s Micro-Arousal) |
| :---: |
| ![Cross-Hospital MGH-994 Zero-Shot Micro-Arousal Safety](paper_unified/figures/fig3_mgh994_zeroshot_micro_acr.png) |

| Pillar 1 Online Calibration & Low-N3 Safety | Sensitivity & Domain-Shift Calibration Diagnostic |
| :---: | :---: |
| ![Online Calibration and Low-N3 Safety](paper_unified/figures/fig1_v1_calibration_and_low_n3_safety.png) | ![Validation Sensitivity and Domain-Shift Calibration Diagnostic](paper_unified/figures/fig6_m6_val_sensitivity_and_m2_shift.png) |

Additional generated figures (`paper_unified/figures/`): [`fig2_scenario_a_matched_recall_curves.png`](paper_unified/figures/fig2_scenario_a_matched_recall_curves.png), [`fig4_subgroups_and_budgeted_nightly.png`](paper_unified/figures/fig4_subgroups_and_budgeted_nightly.png), and [`fig5_4arch_latency_pareto_and_3seed.png`](paper_unified/figures/fig5_4arch_latency_pareto_and_3seed.png).

---

## Headline Sealed Results

All primary evaluations operate under strict subject-disjoint splits, locked hyperparameters (`test_calls = 0` during model selection), and SHA-256-verified sealed JSON outputs.

| Cohort / Evaluation Track | Scale (Subj / Nights / Epochs) | `B2 Conf-Sweep` → `T3_Bal32_Gated_joint` (`R = 70%`) |
| :--- | :---: | :--- |
| **Sleep-EDF-78 (SC, 5-Fold)** | 78 / 153 / 195,469 | `Tiny`: Safe-ACR `7.78% → 5.85%` ($P=1.0000$); Sust-LeaveN3 `34.59% → 24.94%` (`-9.65 pp`) |
| **ISRUC-S1 (6-Ch, 5-Fold)** | 82 / 82 / 73,692 | `CBraMod`: Safe-ACR `7.24% → 6.10%` ($P=1.0000$); Sust-LeaveN3 `16.21% → 12.74%` |
| **Sleep-EDF-ST (0-Shot)** | 22 / 44 / 42,467 | `Tiny`: Safe-ACR `4.74% → 4.16%`; Sust-LeaveN3 `23.01% → 19.08%` |
| **PhysioNet 2018 MGH (0-Shot)** | 994 / 994 / 887,621 | `CBraMod`: Macro-ACR `4.82% → 4.43%`; **Real Micro-ACR `7.00% → 6.51%`**; Sust-LeaveN3 `31.42% → 27.99%` |

### Key Ablations & Robustness Findings

- **4-Tier Cross-Hospital Attribution (`Table 3` Panel B)**: On MGH-994 zero-shot transfer, `T1_LocalSeq` drives the core safety gain over `B2/B4` (`CBraMod`: Macro-ACR `4.38%`, Real Micro-ACR `6.46%`, Sust-LeaveN3 `27.08%`); `T2` cumulative night-fraction clocks introduce mild Leave-N3 drift (`+1.16 pp` Tiny / `+1.68 pp` CBraMod), which `T3_Bal32_Gated` significantly rescues on both backbones ($P = 1.0000$) while outperforming `T3_FIFO32` on `CBraMod` ($P = 0.9885$).
- **Backbone Calibration Diagnostic (`Table 3` & `Fig. 6`)**: Under `ISRUC-Tiny → MGH-994` shift, higher Leave-N3 calibration error ($ECE_{10} = 0.270$, $AUROC = 0.7787$ vs. `CBraMod` `0.8137`) inflates `T3` Sustained-N3 boundary non-N3 false positives (`17.92%` vs. `B2` `16.56%`), explaining the `+0.23 pp` Sustained Leave-N3 gap while still significantly reducing Safe Macro/Micro-ACR ($P \ge 0.9995$).
- **Unseen Nightly Budgeted Simulation (`B = 40, cd = 1`, `Table 4`)**: With all gate thresholds strictly frozen on source training folds, `T3_Bal32_Sust` cuts low-N3 (`N3 < 5%`) false triggers by **`88.1%`** on `SC Tiny` (`16.48 → 1.96/night`) and **`53.7%`** on `MGH-994 CBraMod` (`31.61 → 14.62/night`), reducing real MGH Micro-ACR from `12.86%` (Naive) / `8.40%` (B2-Cal) to **`7.25%`**.
- **Edge Deployment Projections (`Table 6`)**: Exact MAC profiling (`42.50M / 58.24M` TinySleepNet; `326.94M / 913.56M` CBraMod) yields analytical ARM estimates of `242.9 / 332.8 ms` on Cortex-M55 int8 (TinySleepNet, `1.22–1.33 MB` est.) and `136.2 / 380.6 ms` on Cortex-A76 fp32 (CBraMod, `6.44–6.64 MB` int8 est.), well inside a 30 s sleep epoch.
- **TTA Baselines & Low-N3 Safety (`Table 1`)**: `V1_Guard50` attains the best cross-entropy on MGH-994 for both backbones (`0.882` Tiny / `1.023` CBraMod), avoiding `Causal T3A`'s NLL degradation (`1.245`) and low-N3 false-positive surge (`25,071` vs. `V1` `22,628`).
- **Validation Sensitivity (`Fig. 6`)**: Hyperparameter sensitivity sweeps for $(\rho, \beta)$ were run strictly on validation splits (`test_calls = 0`).

---

## Quick Verification (CPU-Only, No Raw EEG Required)

Verified on Python 3.11 (compatible with Python ≥ 3.10). No CUDA extensions, raw EEG files, or pretrained checkpoints are needed to run the self-contained tests or regenerate all manuscript tables and figures:

```bash
python -m pip install -e ".[test,plotting]"

# 1. Run baseline contract tests and self-contained memory-module unit tests
python -m pytest -q tests/ experiments/m1_m2_neurduo/

# 2. Verify all SHA-256 receipts and regenerate all 6 IEEE LaTeX tables & 6 300-DPI figures
python paper_unified/generate_tables_and_figures.py
```

---

## Repository Structure

```text
eeg_memory_selection/
├── README.md / README_CN.md               # Bilingual showcase (English & Chinese)
├── .gitattributes                         # Preserves exact bytes for SHA-256 sealed JSONs (*.json -text)
├── pyproject.toml                         # Package metadata & optional dependency groups
├── configs/                               # Model, baseline, and locked Phase 3 hyperparameter configs
├── src/
│   ├── eeg_fm/                            # Upstream NeurDuo-EEG backbone + local M1/M2 memory extensions
│   └── eeg_memory_selection/              # Package entry point
├── experiments/
│   ├── sleepedf_random_small/             # Early Sleep-EDF fold-0 random-init baseline
│   ├── m1_m2_neurduo/                     # Whole-night memory selection scripts, unit tests & 5-fold seal
│   ├── route2_generalization/             # Cross-backbone/cross-cohort training, TTA & subgroup pipelines + sealed JSONs
│   └── dynamics_gating/                   # Causal dynamics forecaster, Scenario A gating & MGH-994 verification + sealed JSONs
├── paper_unified/
│   ├── UNIFIED_PAPER_OUTLINE.md           # Unified manuscript architecture & asset inventory
│   ├── generate_tables_and_figures.py     # Repo-relative generator with SHA-256 verification
│   ├── revision/                          # Revision ablations (M1–M6), CPU/MAC profiling & sealed JSONs
│   ├── tables/                            # 6 generated IEEE LaTeX tables
│   └── figures/                           # 6 generated 300-DPI figures (PDF & PNG)
├── docs/
│   ├── upstream-and-license.md            # Detailed provenance & modification ledger
│   ├── upstream-manifest.sha256           # Original v0.1 upstream NeurDuo file digests
│   └── reports/                           # M1, M2, and 5-fold 78-subject summary reports
└── tests/                                 # Baseline contract unit tests
```

---

## Original Contributions vs. Third-Party Attribution

- **Project-authored work (Weihao Chen)**: Guarded anchored causal calibration (`V1_StaticAlign_Guard50`), local memory-management extensions in `src/eeg_fm/` (`memory_manager.py`, `four_plus_four.py`, `forecast_auxiliary.py`), `CausalTinySleepNet` reimplementation, `CausalDynamicsForecasterV2` (4 sequence heads + `Online Balanced-32` self-observed outcome bank), the 4-cohort / 1,176-subject sealed evaluation & MGH-994 zero-shot micro-arousal pipeline, SHA-256 verification receipts, and the automated LaTeX/figure generation suite.
- **Third-party code**:
  - Unmodified NeurDuo-EEG files in [`src/eeg_fm/`](src/eeg_fm/) and `configs/neurduo_small.json` originate from NeurDuo-EEG under the MIT License ([LICENSE-UPSTREAM-MIT](LICENSE-UPSTREAM-MIT)).
  - Adapted CBraMod architecture and trainer/evaluator portions (including [`experiments/dynamics_gating/phase4/cbramod/`](experiments/dynamics_gating/phase4/cbramod/)) are under the MIT License ([LICENSE-THIRD-PARTY](LICENSE-THIRD-PARTY)).
- **Data boundary**: Raw PSG/EDF recordings, preprocessed feature caches (`.npy`/`.npz`), model weights (`.pt`/`.pth`), and run logs are intentionally excluded. Full provenance details are documented in [docs/upstream-and-license.md](docs/upstream-and-license.md) and [LICENSE-STATUS.md](LICENSE-STATUS.md).
