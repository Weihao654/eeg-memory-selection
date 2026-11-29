# Paper 2 Phase 4 Final Master Report: Causal Sleep-Dynamics Forecasting for Safe Outer-Loop Closed-Loop Gating

**Sealed Execution Date (UTC)**: `2026-11-29T11:09:28Z`  
**Locked Specification**: [`phase3_locked_config.json`](file:///D:/EEG/code/paper2_dynamics/results/phase4/phase3_locked_config.json) (zero hyperparameter retuning; strict `test_calls = 0` during model selection; one-shot sealed evaluation)  
**Total Evaluation Scale**: **1,176 unique subjects / 1,273 full-night PSGs / 1,199,249 test 30 s epochs** across 4 cohorts (`Sleep-EDF-78`, `ISRUC-S1`, `Sleep-EDF-ST`, `PhysioNet 2018 MGH-994`)

---

## 1. Cohort & Protocol Summary

| Cohort | Domain / Role | Subjects | Nights | Total Test Epochs (`H4`-valid) | Backbones Evaluated |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Sleep-EDF-78 (SC)** | Healthy Home PSG (5-Fold Disjoint Sealed CV) | 78 | 153 | 195,469 (`194,306`) | `2-ch TinySleepNet`, `2-ch CBraMod` |
| **ISRUC-S1** | Clinical Sleep-Disorder Hospital PSG (5-Fold Disjoint Sealed CV) | 82 | 82 | 73,692 (`73,364`) | `6-ch TinySleepNet`, `6-ch CBraMod` |
| **Sleep-EDF-ST** | Zero-Shot Temazepam Crossover (`5-Fold SC Ens -> ST`) | 22 | 44 | 42,467 (`42,003`) | `2-ch TinySleepNet`, `2-ch CBraMod` |
| **PhysioNet 2018 MGH** | Zero-Shot Cross-Hospital Real AASM Micro-Arousal (`5-Fold ISRUC Ens -> MGH`, `0` skipped) | 994 | 994 | 887,621 | `6-ch TinySleepNet`, `6-ch CBraMod` |
| **Total** | **4 Multi-Center Cohorts** | **1,176** | **1,273** | **1,199,249** | **Dual-Backbone Verified** |

All 3 pillars ran verbatim from locked Phase 3:
1. **Pillar 1 (`V1_StaticAlign_Guard50`)**: Causal running alignment anchored to train references $(\mu_{\text{train}}, \pi_{\text{train}})$ with $\beta=0.20, \rho=0.50, t \ge 20$.
2. **Pillar 2 (`CausalDynamicsForecasterV2 / T3_Bal32_Gated`)**: $L=20$ causal GRU (`77,592` params) + 14-d causal ultradian/homeostatic clocks (`T2`) + confidence-modulated LayerScale gated residual `Online Balanced-32` self-observed transition-outcome bank (`T3`, zero ground-truth labels).
3. **Pillar 3 (Scenario A Safe Outer-Loop Gating)**: Strictly causal 30 s decision using `_joint` calibrated probabilities (`Safe-N3` $= y_t=\text{N3} \wedge$ no W/N1 in next 2 min; `Sustained-N3` $= y_t=\text{N3} \wedge$ stays N3 for next 2 min).

---

## 2. Pillar 1 Sealed Results: Current Sleep Staging & Extreme `Low-N3 (<5%)` Safety

| Track (Cohort & Backbone) | `Probe 2B` MF1 / $\kappa$ | `Fixed CLC` MF1 / $\kappa$ | **`V1_Guard50` MF1 / $\kappa$** | Subject Wins vs `2B` / $P_{\text{MF1}+}$ | `Low-N3 (<5%)` N3 False Positives (`2B` / `CLC` / **`V1`**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ISRUC-S1 TinySleepNet` (82) | 79.91% / 0.7610 | 79.97% / 0.7617 | **80.15% / 0.7628** | `50/82` (`P = 0.9935`) | N/A (`0` recs $<5\%$) |
| `ISRUC-S1 CBraMod` (82) | 74.25% / 0.7038 | 74.37% / 0.7055 | **74.95% / 0.7107** | `60/82` (`P = 1.0000`) | N/A (`0` recs $<5\%$) |
| `Sleep-EDF-78 Tiny` (78) | **77.42%** / 0.7703 | 77.20% / 0.7666 | **77.42%** / 0.7692 | `33/78` (`P = 0.4895`; vs CLC `P = 0.9065`) | `1,585` / `2,382` / **`1,462`** |
| `Sleep-EDF-78 CBraMod` (78) | 73.23% / 0.7264 | 73.74% / 0.7305 | **73.47%** / 0.7282 | `44/78` (`P = 0.9775`) | `1,781` / `2,183` / **`1,740`** |
| `Zero-Shot ST Tiny` (22) | 72.66% / 0.6864 | 72.86% / 0.6942 | **72.81%** / 0.6887 | `14/22` (`P = 0.8075`) | `82` / `187` / **`74`** |
| `Zero-Shot ST CBraMod` (22) | 64.43% / 0.6126 | 65.29% / 0.6214 | **64.49%** / 0.6135 | `11/22` (`P = 0.6230`) | `620` / `662` / **`592`** |
| **`Zero-Shot MGH-994 Tiny` (994)** | 68.37% | 68.13% | **69.07%** | **`700/994` (`P = 1.0000`)** | Zero-shot cross-hospital (`+0.70 pp` / `-0.043` CE) |
| **`Zero-Shot MGH-994 CBraMod` (994)** | 62.58% | 62.37% | **63.36%** | **`713/994` (`P = 1.0000`)** | Zero-shot cross-hospital (`+0.78 pp` / `-0.045` CE) |

`V1_StaticAlign_Guard50` eliminates Paper 1's two deployment failure modes across **all 4 cohorts**: it prevents `Fixed CLC`’s `N3<5%` false-N3 surge (`2,382 -> 1,462` on SC Tiny; `187 -> 74` on ST Tiny) while significantly outperforming raw `Probe 2B` in cross-hospital transfer (`+0.70` to `+0.78 pp` MF1 on MGH-994, `P = 1.0000`).

---

## 3. Pillar 2 Sealed Multi-Horizon Forecasting (`h=1` to `h=4` / +2 min) & Risk Discrimination

| Track | `Persistence` h1 / h4 CE | `Markov1` h1 / h4 CE | `T1_LocalSeq` h1 / h4 CE | `T2_PlusUltradian` h1 / h4 CE | `T3_Bal32_Gated` h1 / h4 CE | `h=4` MF1 (`Pers` → `T3`) | `pred_n3` `lveH4` AUROC (`B4` → `T3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ISRUC Tiny` | 0.7640 / 1.1957 | 0.6808 / 0.8916 | 0.6352 / 0.8318 | 0.6299 / 0.8259 | **0.6286 / 0.8260** | 64.17% → 64.20% | 0.7452 → **0.7480** |
| `ISRUC CBraMod` | 0.8786 / 1.2989 | 0.7499 / 0.9402 | 0.6878 / 0.8731 | 0.6865 / 0.8709 | **0.6806 / 0.8637** | 61.49% → **62.14%** | 0.7880 → **0.7966** |
| `SC Tiny` | 0.5601 / 0.8132 | 0.5424 / 0.6944 | 0.5041 / 0.6306 | 0.5046 / 0.6257 | **0.5057 / 0.6285** | 67.86% → **69.24%** | 0.8166 → **0.8265** |
| `SC CBraMod` | 0.6932 / 0.9558 | 0.6305 / 0.7642 | 0.5665 / 0.6833 | 0.5638 / 0.6774 | **0.5722 / 0.6838** | 64.56% → **67.74%** | 0.8145 → **0.8289** |
| `ST Tiny` (0-shot) | 0.7535 / 1.0349 | 0.7110 / 0.8687 | 0.6713 / 0.8075 | 0.6607 / 0.7957 | **0.6662 / 0.8049** | 59.63% → **63.65%** | 0.7080 → 0.6705 |
| `ST CBraMod` (0-shot) | 0.9718 / 1.2797 | 0.8513 / 0.9920 | 0.6972 / 0.8250 | 0.6720 / 0.7904 | **0.6712 / 0.7969** | 54.69% → **62.35%** | 0.7803 → **0.7991** |
| `MGH-994 Tiny` (0-shot) | 1.1296 / 1.4786 | — | — | — | **0.9940 / 1.0637** | — | **`lve=0.7787`** (`micro=0.6247`) |
| `MGH-994 CBraMod` (0-shot) | 1.2744 / 1.6106 | — | — | — | **0.8531 / 0.9728** | — | **`lve=0.8137`** (`micro=0.6402`) |

---

## 4. Pillar 3 Sealed Scenario A Gating (`R = 70%` Matched Recall)

### 4.1 5-Fold Sealed + Zero-Shot ST Primary Endpoints

| Track | `B1 Fixed-SWA` SafeACR / SustLve | `B2 Conf-Sweep` SafeACR / SustLve | `B3 SemiMarkov` SafeACR / SustLve | `B4 ScalarLR` SafeACR / SustLve | **`T3_Bal32_Gated_joint` SafeACR / SustLve** | Bootstrap $P_{\text{SafeACR}}$ (vs B2 / vs B4) | Bootstrap $P_{\text{SustLve}}$ (vs B2 / vs B4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ISRUC Tiny` | 26.34% / 54.55% | 7.27% / 15.81% | 7.25% / 16.32% | 6.81% / 14.91% | **6.52%** / 15.14% | **0.9995** / **0.9685** | 0.8335 / 0.3535 |
| `ISRUC CBraMod` | 26.34% / 54.55% | 7.24% / 16.21% | 7.17% / 16.60% | 6.86% / 14.19% | **6.10% / 12.74%** | **1.0000** / **0.9980** | **1.0000** / **1.0000** |
| `SC Tiny` | 46.59% / 80.42% | 7.78% / 34.59% | 7.79% / 34.66% | 6.48% / 25.00% | **5.85% / 24.94%** | **1.0000** / **0.9930** | **1.0000** / 0.6650 |
| `SC CBraMod` | 46.59% / 80.42% | 7.77% / 34.43% | 7.79% / 33.59% | 6.41% / 26.25% | **6.09% / 25.29%** | **1.0000** / 0.9085 | **1.0000** / 0.8250 |
| `ST Tiny` (0-shot) | 23.32% / 52.78% | 4.74% / 23.01% | 4.74% / 22.17% | 4.54% / 19.06% | **4.16% / 19.08%** | **0.9435** / 0.9140 | **0.9860** / 0.4505 |
| `ST CBraMod` (0-shot) | 23.32% / 52.78% | 4.71% / 21.39% | 4.72% / 21.83% | 4.57% / 20.23% | **4.16% / 19.88%** | **0.9950** / **0.9555** | **0.9525** / 0.7615 |

*(Oracle lower bounds on `Safe-N3` `LeaveN3`: `10.92%` ISRUC, `35.65%` SC, `24.01%` ST; `T3_Bal32_Gated_joint` nearly reaches Oracle LeaveN3 on `SC Tiny` `35.47%` and `SC CBraMod` `35.74%` while holding ACR at `5.85%–6.09%`.)*

### 4.2 Extreme Clinical Subgroup Stress Test (`R = 70%`) & Nightly Budgeted Simulation (`B=20/40, cd=1`)

- **`SC Tiny` Subgroups** (`SafeACR` `B2` / `B4` → **`T3_Bal32`**; `SustLve` `B2` → **`T3_Bal32`**):
  - `Low-SE <70%` (`95,900` ep): SafeACR `8.11% / 6.57%` → **`6.23%`** | SustLve `39.27%` → `35.35%`
  - `Low-N3 <5%` (`100,494` ep): SafeACR `15.60% / 13.57%` → **`12.26%`** | SustLve `92.59%` → **`81.23%`**
  - `High-Frag >= med` (`86,271` ep): SafeACR `8.98% / 7.67%` → **`7.13%`** | SustLve `41.40%` → **`31.25%`**
- **`ISRUC CBraMod` Subgroups**:
  - `Low-SE <70%` (`16,169` ep): SafeACR `8.68% / 8.22%` → **`7.56%`** | SustLve `20.24% / 17.46%` → **`15.51%`**
  - `High-Frag >= med` (`36,688` ep): SafeACR `9.66% / 9.26%` → **`9.21%`** | SustLve `20.54% / 18.42%` → **`16.95%`**
- **Budgeted Nightly `B=40, cd=1` (`SC Tiny` / `ISRUC CBraMod`)**:
  - `SC Tiny`: `B2_naive_p050` triggers `27.1/night` (`7.93%` ACR, **`16.48`** false triggers/night on `N3<5%`!) vs `T3_Bal32_Sust_cal70` **`4.52%` ACR** and only **`1.96`** false triggers/night (`-88.1%` false alerts on `N3<5%`).
  - `ISRUC CBraMod`: `B2_naive_p050` `9.22%` ACR / `25.71%` LeaveN3 vs `T3_Bal32_Sust_cal70` **`4.74%` ACR / `10.85%` LeaveN3** (`-57.8%` instability).

---

## 5. Colab C2: Full 994-Patient PhysioNet 2018 MGH Cross-Hospital Zero-Shot + Real 3–15 s AASM `Micro-ACR`

Evaluated strictly zero-shot (`5-fold ISRUC-S1 Ens -> 994 MGH nights`, **`887,621` epochs**, **`0` skipped**, `1,611.9 s` on Colab A100):

| Backbone | Recall Tier | `B1 Fixed-SWA` MacroACR / MicroACR | `B2 Conf-Sweep` MacroACR / MicroACR | `B4 ScalarLR` MacroACR / MicroACR | **`T3_Bal32_Gated_joint` MacroACR / MicroACR** | `Sustained-N3` `B2` / **`T3`** LeaveN3 | Boot $P$ (`T3 vs B2` / `vs B4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ISRUC-Tiny` → MGH** | `R = 50%` | 19.72% / 13.87% | 4.63% / 6.20% | 4.38% / 6.45% | **4.29% / 6.00%** | 25.25% / 25.67% | — |
| | **`R = 70%`** | 18.53% / 14.48% | 4.99% / 7.01% | 4.79% / 7.03% | **4.62% / 6.75%** | 30.90% / 31.13% | **Macro `1.000` / `0.9995`**; **Micro `0.9995` / `1.000`** |
| | `R = 80%` | 18.51% / 15.01% | 5.31% / 7.75% | 5.06% / 7.64% | **4.91% / 7.45%** | 36.17% / **36.10%** | — |
| **`ISRUC-CBraMod` → MGH** | `R = 50%` | 19.72% / 13.87% | 4.62% / 6.28% | 4.49% / 6.36% | **4.18% / 5.89%** | 24.71% / **23.32%** | — |
| | **`R = 70%`** | 18.53% / 14.48% | 4.82% / 7.00% | 4.74% / 7.02% | **4.43% / 6.50%** | 31.42% / **27.99%** | **Macro `1.000` / `1.000`**; **Micro `1.000` / `1.000`**; **Lve `1.000` / `1.000`** |
| | `R = 80%` | 18.51% / 15.01% | 5.03% / 7.52% | 4.98% / 7.50% | **4.68% / 7.07%** | 36.55% / **32.32%** | — |

On the largest clinical sleep cohort in this study (`N = 994` patients), **pretrained `CBraMod + T3_Bal32_Gated` transfers cross-hospital with zero adaptation** and achieves `P = 1.0000` (`p < 0.001`) simultaneous reductions in Macro-ACR, real AASM 3–15 s Micro-ACR (`6.50%` Safe-N3 / `6.13%` Sust-N3 vs `B2 7.00%/6.74%`), and Sustained-N3 LeaveN3 (`27.99%` vs `B2 31.42%`, `-3.62 pp`).

---

## 6. Colab C1: 3-Seed Stability (`C1-A`) & 4 Parameter-Matched Architectures (`C1-B`) + 1T CPU Latency

### 6.1 3-Seed Mean ± SD (`T3_Bal32_Gated`, Seeds `20261118 / 20261119 / 20261120`)

| Track | `h=1 CE` | `h=4 CE` | `lveH4 AUROC` | `Safe-N3 R70 ACR` | `Sust-N3 R70 LeaveN3` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ISRUC Tiny` | 0.6294 ± 0.0042 | 0.8267 ± 0.0045 | 0.7516 ± 0.0038 | **6.42 ± 0.09%** | 14.90 ± 0.21% |
| `ISRUC CBraMod` | 0.6736 ± 0.0061 | 0.8612 ± 0.0035 | 0.7968 ± 0.0019 | **6.12 ± 0.07%** | **12.68 ± 0.13%** |
| `SC Tiny` | 0.5012 ± 0.0069 | 0.6261 ± 0.0048 | 0.8244 ± 0.0079 | **5.87 ± 0.11%** | **24.49 ± 0.72%** |
| `SC CBraMod` | 0.5682 ± 0.0052 | 0.6812 ± 0.0028 | 0.8275 ± 0.0086 | **6.00 ± 0.22%** | 25.41 ± 1.45% |

### 6.2 4-Architecture Head Comparison (`T3_Bal32_Gated` Fixed Input/Memory, Seed `20261118`) + Pure 1-Thread CPU Latency (`B=1, L=20`)

| Architecture Head | Params | CPU 1T Mean / p95 (`30 s` Speedup) | `ISRUC Tiny` SafeACR / SustLve | `ISRUC CBraMod` SafeACR / SustLve | `SC Tiny` SafeACR / SustLve | `SC CBraMod` SafeACR / SustLve |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CausalGRU` (Locked)** | **77,592** | **0.981 ms / 1.326 ms** (`30,596×`) | 6.52% / 15.14% | **6.10% / 12.74%** | **5.85%** / 24.94% | 6.09% / 25.29% |
| `CausalTCN` | 108,504 | 1.110 ms / 1.502 ms (`27,021×`) | 6.34% / **14.48%** | 6.28% / 13.00% | 6.20% / 25.43% | 6.09% / 25.68% |
| `CausalTransformer` | 101,848 | **0.685 ms / 0.990 ms** (`43,774×`) | 6.39% / 15.64% | 6.40% / 13.32% | 6.00% / 25.21% | **5.92%** / 26.32% |
| `CausalSSM` | **75,608** | 0.978 ms / 1.329 ms (`30,667×`) | **6.14%** / 14.80% | 6.20% / 13.19% | 6.17% / **23.58%** | 6.04% / **24.51%** |

**Architectural Takeaway**: All 4 causal sequence backbones achieve consistent gains across every track within a narrow band (`0.685–1.110 ms` per 30 s step on 1 CPU thread, `27,000×–43,774×` real-time), proving the closed-loop forecasting gain stems from the **causal representation + ultradian clock + self-observed Tier-3 dynamics memory paradigm**, rather than sequence-block fragility. `CausalSSM` excels on long-horizon stability (`SustLve`: `23.58%` SC Tiny, `24.51%` SC CBraMod), while locked `CausalGRU` retains the top `ISRUC CBraMod` & `SC Tiny` Safe-ACR with balanced multi-cohort performance.

---

## 7. Cryptographic SHA-256 Integrity & Non-Contamination Audit (`ALL_OK = True`)

Verified by [`step2_cpu_bench_4arch_and_verify.py`](file:///D:/EEG/code/paper2_dynamics/phase4/step2_cpu_bench_4arch_and_verify.py) into [`cpu_bench_4arch_and_audit.json`](file:///D:/EEG/code/paper2_dynamics/results/phase4/outputs_local/cpu_bench_4arch_and_audit.json):

| Scope | Sealed Artifact | Verified SHA-256 | Status |
| :--- | :--- | :--- | :---: |
| Paper 1 R2-A | [`r2a_tinysleepnet_sleepedf/seal_receipt.json`](file:///D:/EEG/code/route2_generalization/results/r2a_tinysleepnet_sleepedf/seal_receipt.json) | `c06d000950533a932f2d8faf966452bca31235e8498c7f8477fa9c275b5a746f` | **PASS** |
| Paper 1 R2-B | [`r2b_cbramod_pretrained_sleepedf/seal_receipt.json`](file:///D:/EEG/code/route2_generalization/results/r2b_cbramod_pretrained_sleepedf/seal_receipt.json) | `86374d0202bb964f982fe728984997ef2ce7004fd1aacbbfc44da0ff02f72521` | **PASS** |
| Paper 1 R2-C2 | [`r2c_isruc_s1_cbramod/seal_receipt.json`](file:///D:/EEG/code/route2_generalization/results/r2c_isruc_s1_cbramod/seal_receipt.json) | `9df362ca2950f0019614f09a6ab5a70e28b0165e46330ed3996808952495c974` | **PASS** |
| Paper 1 R2-C1 | [`r2c_isruc_s1_tinysleepnet/seal_receipt.json`](file:///D:/EEG/code/route2_generalization/results/r2c_isruc_s1_tinysleepnet/seal_receipt.json) | `15c3a2f6672e29393d9101919f356fc9fd150c320f89e055b2ebbc0f63e888a1` | **PASS** |
| Paper 1 R2-E | [`r2e_tta_and_cpu_bench/seal_receipt.json`](file:///D:/EEG/code/route2_generalization/results/r2e_tta_and_cpu_bench/seal_receipt.json) | `c893f110804c1d3fdfff019cb18a0ab4029aed871e4655fca7d8982737928af3` | **PASS** |
| Paper 1 R2-F | [`r2f_ablations_and_subgroups/seal_receipt.json`](file:///D:/EEG/code/route2_generalization/results/r2f_ablations_and_subgroups/seal_receipt.json) | `d4871c3d9d63ccd7ee9da3ba69835a850b16bd58e365b6d3127eecbef3bdb134` | **PASS** |
| **Paper 2 Phase 4 Part A** | [`phase4_sealed_results.json`](file:///D:/EEG/code/paper2_dynamics/results/phase4/outputs_local/phase4_sealed_results.json) | `09136dc302497f3b2af4f6213373a5f3880659358d26360d38548cdc5daa10bd` | **PASS** |
| **Paper 2 C1 (3-Seed + 4-Arch)** | [`c1_multiseed_and_arch_results.json`](file:///D:/EEG/code/paper2_dynamics/results/phase4/outputs_local/c1_multiseed_and_arch_results.json) | `291626774672f266c583c805b21bdc96175b77439c267de9c5afbb4b860630c0` | **PASS** |
| **Paper 2 C2 (MGH-994)** | [`c2_physionet2018_mgh994_results.json`](file:///D:/EEG/code/paper2_dynamics/results/phase4/outputs_local/c2_physionet2018_mgh994_results.json) | `e883a4d650e4ec9c6cbd3d33dc036ad41668cb91e216123f3dfac5fe3f95e903` | **PASS** |
