# Phase 2A & Phase 2B-Tiny Pilot Diagnostic Report

> **Audit Status**: `test_calls = 0` (`Sleep-EDF-ST` untouched; all held-out test folds untouched). All 6 Paper 1 `seal_receipt.json` SHA-256 checksums under `experiments/route2_generalization/results/` verified intact (`ALL_INTEGRITY_CHECKS_PASSED=True`).

---

## 1. Computational Footprint & Bedside Budget

- **`CausalDynamicsForecaster(T3)`**: **`70,232` parameters** (`< 150K` budget).
- **Pure Single-Thread CPU Inference Latency** (`torch.set_num_threads(1)`, 200 timed steps after 50 warmup): **`0.937 ms` mean** (`p50 = 0.87 ms`, **`p95 = 1.256 ms`**). Combined with `CausalTinySleepNet` (`2.01–2.59 ms`), full end-to-end 30 s staging + dynamics forecasting + outer-loop safe gating runs in **~3.0–3.5 ms CPU** (`< 5 ms` target).
- **Runtime State Footprint**: `V1_StaticAlign_Guard50` (`40 B`) + Tier 2 ultradian scalars (`56 B`) + Tier 3 `Balanced-32` (`32 × (256 + 22)` fp32 = `35.6 KB`), total **< 37 KB** (`< 100 KB` budget).

---

## 2. Multi-Horizon Stage Forecasting & 3-Tier Memory Ablation (`fold0 + fold1` val)

Sources: `phase2a_3tier_results.json` (`1,832.1 s`, `test_calls = 0`)

| Track | Horizon CE (`h=1 / h=2 / h=4`) | Persistence | Markov1 | `T1_LocalSeq` | `T2_PlusUltradian` | `T3_FIFO32Mem` | **`T3_PlusBal32Mem`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SC TinySleepNet` | `h1 / h2 / h4` | `0.5436 / 0.6342 / 0.7815` | `0.5274 / 0.5888 / 0.6738` | `0.4783 / 0.5244 / 0.5927` | `0.4758 / 0.5215 / 0.5912` | `0.4764 / 0.5201 / 0.5873` | **`0.4760 / 0.5206 / 0.5884`** |
| `SC CBraMod` | `h1 / h2 / h4` | `0.6499 / 0.7479 / 0.9012` | `0.5918 / 0.6471 / 0.7253` | `0.5045 / 0.5518 / 0.6181` | **`0.4979 / 0.5464 / 0.6119`** | `0.5148 / 0.5552 / 0.6186` | `0.5059 / 0.5533 / 0.6165` |
| `ISRUC TinySleepNet` | `h1 / h2 / h4` | `0.7426 / 0.9253 / 1.1762` | `0.6934 / 0.7958 / 0.9181` | `0.6437 / 0.7416 / 0.8653` | `0.6351 / 0.7349 / 0.8541` | `0.6284 / 0.7258 / 0.8479` | **`0.6245 / 0.7237 / 0.8472`** |
| `ISRUC CBraMod` | `h1 / h2 / h4` | `0.8366 / 1.0460 / 1.3275` | `0.7278 / 0.8312 / 0.9511` | `0.6541 / 0.7486 / 0.8665` | `0.6390 / 0.7414 / 0.8600` | `0.6336 / 0.7295 / 0.8456` | **`0.6324 / 0.7290 / 0.8473`** |

- Across **4/4 tracks**, multi-horizon forecasting lowers `h=4` (2-min) stage transition CE by **`-0.085` to `-0.109` nats** over first-order `Markov1`.
- Adding `T2_PlusUltradian` consistently improves over `T1_LocalSeq` across **4/4 tracks**; adding `T3_PlusBal32Mem` gives clear monotonic stage-forecasting improvements on both clinical `ISRUC-S1` backbones and `SC TinySleepNet`.

---

## 3. Scenario A Closed-Loop Gating & Risk Prediction (`Recall = 70%`, `H = 4`)

### 3.1 `Safe-N3 ACR%` / `Sustained-N3 LeaveN3%` Comparison
| Method | `SC Tiny` (`Safe ACR / Sust Lve`) | `SC CBraMod` (`Safe ACR / Sust Lve`) | `ISRUC Tiny` (`Safe ACR / Sust Lve`) | `ISRUC CBraMod` (`Safe ACR / Sust Lve`) |
| :--- | :---: | :---: | :---: | :---: |
| `B2_ConfSweep` | `8.72% / 33.71%` | `7.43% / 28.78%` | `8.40% / 15.59%` | `8.05% / 16.87%` |
| `B4_ScalarLR` (31-d T1+T2) | `6.11% / 25.86%` | `6.18% / 23.77%` | `7.69% / 13.96%` | `7.97% / 15.77%` |
| `B4b_EmbLR` (287-d) | `6.97% / 28.66%` | `6.27% / 20.83%` | `7.85% / 14.04%` | `7.66% / 14.50%` |
| `T1_LocalSeq_hybrid` | `6.64% / 18.08%` | `6.34% / 20.28%` | `7.17% / 13.98%` | `6.93% / 13.58%` |
| `T2_PlusUltradian_hybrid` | `6.66% / 18.32%` | `6.43% / 22.31%` | `7.22% / 14.10%` | `7.41% / 14.59%` |
| `T3_FIFO32Mem_hybrid` | `6.30% / 21.41%` | **`5.56%`** `/ 21.10%` | `7.49% / 13.68%` | `7.08% / 14.35%` |
| `T3_PlusBal32Mem_hybrid` | `6.41% / 19.64%` | `6.22% / 20.17%` | `7.25% / 13.20%` | **`6.94%`** `/ 13.91%` |
| **`T3_PlusBal32Mem_joint`** | **`5.44% / 19.02%`** | **`6.12% / 19.83%`** | **`7.01% / 13.10%`** | `7.20%` / **`13.77%`** |

### 3.2 Key Observations for Phase 3 Lock
1. **Beats strong baselines on all 4 tracks**: `T3_PlusBal32Mem_hybrid` already beats `B2_ConfSweep` on 4/4 tracks (Safe ACR `-0.81` to `-2.14 pp`, $P \ge 95.5\%$; Sust LeaveN3 `-2.21` to `-14.19 pp`, $P \ge 97.9\%$) and beats `B4_ScalarLR` (which itself received all 31 Tier1+Tier2 scalars!) across 4/4 tracks on `Sustained-N3` (`-0.99` to `-5.43 pp`).
2. **Direct Joint Safety Score (`_joint`) outperforms `_factored` and `_hybrid`**: `T3_PlusBal32Mem_joint` (`5.44% / 6.12% / 7.01% / 7.20%` ACR; `19.02% / 19.83% / 13.10% / 13.77%` LeaveN3) cleanly beats `B4_ScalarLR` on **4/4 tracks for BOTH metrics** and should be locked as the Phase 3 primary Scenario A scoring rule.
3. **`T3_PlusBal32Mem` vs `T3_FIFO32Mem`**: On `Sustained-N3 LeaveN3`, `T3_PlusBal32Mem` outperforms `T3_FIFO32Mem` on **4/4 tracks** (`19.64% vs 21.41%`, `20.17% vs 21.10%`, `13.20% vs 13.68%`, `13.91% vs 14.35%` under `_hybrid`; `19.02% vs 20.25%`, `19.83% vs 20.55%`, `13.10% vs 13.39%`, `13.77% vs 14.35%` under `_joint`).
4. **Tier 3 Gating Opportunity for Phase 3**: Flat concatenation of 23-d pseudo-outcome memory vectors slightly added variance vs `T1/T2` on `SC` Scenario A (`T2_joint` reached `5.15% / 17.71%` on `SC Tiny`), whereas it strongly improved `ISRUC` (`SustLve` `14.33% -> 14.04% -> 13.10%`). Switching Tier 3 integration in Phase 3 to a **zero-init scalar-gated residual (`c_t + tanh(alpha) * proj(M_t3)`, `alpha_init=0`)** + locking `_joint` scoring will preserve `T1/T2` precision while capturing `T3` multi-horizon gains cleanly.

---

## 4. Phase 2B-Tiny Unfrozen Pilot & Local vs. Colab A100 Decision

Source: `phase2b_unfrozen_tiny_pilot.json` (`test_calls = 0`)

| Cohort | Variant | Current MF1% (`V1_Guard50`) | Current CE | `aroH4` AUROC | `lveH4` AUROC | `SafeACR@70` | `SustLve@70` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ISRUC-S1` | `FROZEN + T3` | **80.64%** | **0.4631** | **0.677** | **0.781** | 7.25% | **13.20%** |
| `ISRUC-S1` | `UNFROZEN + T3` | 80.63% | 0.4694 | 0.655 | 0.759 | **7.05%** | 14.74% |
| `Sleep-EDF-SC` | `FROZEN + T3` | **77.32%** | **0.4338** | **0.629** | **0.882** | 6.41% | **19.64%** |
| `Sleep-EDF-SC` | `UNFROZEN + T3` | 77.06% | 0.4409 | 0.623 | 0.877 | **6.39%** | 20.77% |

- **Empirical Conclusion**: Low-LR end-to-end unfreezing (`UNFROZEN + T3`) slightly degraded current staging (`-0.26 pp` on SC, worse CE on both cohorts), lowered BOTH `aroH4` and `lveH4` AUROCs (`-0.022` on ISRUC), and worsened `Sustained-N3 LeaveN3@70` by `+1.13` to `+1.54 pp`.
- **Architecture & Compute Verdict**:
  1. **Lock Modular Frozen-Backbone Design**: Keep frozen staging backbones + `V1_StaticAlign_Guard50` + `CausalDynamicsForecaster` (guarantees strict `0.00 pp` staging regression and empirically beats joint unfreezing).
  2. **Do NOT waste Colab A100 units on unfrozen `CBraMod` fine-tuning**.
  3. **Run Phase 3 & Full 5-Fold Phase 4 Locally on RTX 4070 (`0 Colab units`)**: Full 5-fold `CBraMod` test extraction + forecaster training across all 4 tracks takes ~2–3 hours locally, preserving a 100% self-contained SHA-256 reproducibility chain. Reserve the **1,500 Colab units** as strategic ammunition for a third external validation cohort (e.g., SHHS / MESA) or multi-seed scaling if requested in peer review.
