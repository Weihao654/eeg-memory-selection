# Phase 3 Architecture Refinement, Policy Lock & CPU Audit Report

> **Audit Status**: `test_calls = 0` (`Sleep-EDF-ST` untouched; all held-out test folds untouched). All 6 Paper 1 `seal_receipt.json` SHA-256 hashes verified intact (`True`). Locked configuration exported to `phase3_locked_config.json`.

---

## 1. Locked Architecture (`CausalDynamicsForecasterV2`) & Pure 1T CPU Audit

Source: `phase3_cpu_bench.json`, `phase3_locked_config.json`, `dynamics_core_v2.py`

- **Parameters**: **`77,592`** (`CausalDynamicsForecasterV2(T3)` with pre-activation residual `base_norm` + binary `bank_ready` mask + confidence-modulated LayerScale gated Tier 3 fusion).
- **Persistent Runtime State**: **`79,824 B` (`77.95 KB` < `100 KB`)** (`V1` 40 B train refs + 88 B running accum + `L=20` ring buffer 21.9 KB + `T2` clocks 128 B + `T3 Balanced-32` keys/values 36.6 KB + `T3` 20-epoch causal lag buffer 21.0 KB).

### Component-Wise Pure Single-Thread CPU Latency (`torch.set_num_threads(1)`, 200 epochs after 50 warmup)
| Configuration | Welch SWA/HF | Z-Score + TinySleepNet + 2B | `V1` + `T2` Update | `T3 Bal-32` Update | `V2` + Safe Gate | **Total Mean (`p95`)** | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `TinySleepNet 2-ch (100 Hz)` | 0.23 ms | 2.20 ms | 0.09 ms | 0.05 ms | 1.10 ms | **3.67 ms (`4.28 ms`)** | **8,169× RT** |
| `TinySleepNet 6-ch (200 Hz)` | 0.37 ms | 2.80 ms | 0.09 ms | 0.06 ms | 1.13 ms | **4.44 ms (`4.94 ms`)** | **6,759× RT** |

Both 2-channel and 6-channel full end-to-end loops stay strictly below `5.0 ms` even at `p95`.

---

## 2. 4-Track V2 Gated 3-Tier Ablation & Calibration (`fold0 + fold1` val)

Source: `phase3_ablation_and_policy_results.json` (`1,150.2 s`, `test_calls = 0`)

| Track | Tier | `h1 / h4` Stage CE | `h1 / h4` Acc% | `lveH4` AUROC (`ECE10`) | `Joint ECE10` (`Safe/Sust`) | `R70_joint` `SafeACR / SustLve` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SC Tiny` | `T1_LocalSeq` | `0.4844 / 0.5941` | — | `0.891 (0.045)` | — | `5.45% / 18.79%` |
| `SC Tiny` | `T2_PlusUltradian` | `0.4789 / 0.5888` | — | `0.882 (0.059)` | — | `5.48% / 21.22%` |
| `SC Tiny` | `T3_FIFO32_Gated` | `0.4766 / 0.5874` | — | `0.877 (0.087)` | — | `6.24% / 21.17%` |
| **`SC Tiny`** | **`T3_Bal32_Gated`** ($\alpha=0.116$) | **`0.4758 / 0.5883`** | **`82.98% / 79.14%`** | `0.881 (0.092)` | **`0.0098 / 0.0066`** | **`6.08% / 19.44%`** |
| `SC CBraMod` | `T1_LocalSeq` | `0.5047 / 0.6246` | — | `0.868 (0.140)` | — | `6.21% / 20.80%` |
| `SC CBraMod` | `T2_PlusUltradian` | `0.5108 / 0.6236` | — | `0.874 (0.104)` | — | `5.94% / 20.30%` |
| **`SC CBraMod`** | **`T3_Bal32_Gated`** ($\alpha=0.141$) | `0.5179` / **`0.6229`** | **`81.26% / 77.91%`** | `0.865` (**`0.095`**) | **`0.0099 / 0.0091`** | **`5.78%` / `20.36%`** |
| `ISRUC Tiny` | `T1_LocalSeq` | `0.6429 / 0.8591` | — | `0.761 (0.041)` | — | `6.84% / 14.55%` |
| `ISRUC Tiny` | `T2_PlusUltradian` | `0.6375 / 0.8581` | — | `0.777 (0.038)` | — | `7.17% / 13.48%` |
| **`ISRUC Tiny`** | **`T3_Bal32_Gated`** ($\alpha=0.095$) | **`0.6261 / 0.8469`** | **`75.90% / 68.30%`** | **`0.783 (0.031)`** | **`0.0188 / 0.0182`** | `7.12% / 13.93%` |
| `ISRUC CBraMod` | `T1_LocalSeq` | `0.6512 / 0.8669` | — | `0.762 (0.047)` | — | `7.34% / 14.99%` |
| `ISRUC CBraMod` | `T2_PlusUltradian` | `0.6381 / 0.8571` | — | `0.776 (0.028)` | — | `7.21% / 14.87%` |
| **`ISRUC CBraMod`** | **`T3_Bal32_Gated`** ($\alpha=0.139$) | **`0.6318 / 0.8531`** | **`76.08% / 68.07%`** | `0.764 (0.039)` | **`0.0123 / 0.0153`** | `7.30% / 14.53%` |

---

## 3. Scenario A Paired Bootstrap (`R=70%`, `_joint`) & Nightly Budget Simulation (`B40, cd=1`)

| Track | `T3Bal vs B2_Conf` (`Safe ACR / Sust Lve`) | `T3Bal vs B4_ScalarLR` (`Safe ACR / Sust Lve`) | Nightly `B40, cd=1`: `B2_p50 -> B4 -> T3_Safe` (`ACR%`, `N3<5%` FP/night) |
| :--- | :---: | :---: | :---: |
| `SC Tiny` | `-2.56 pp (99.9%) / -14.73 pp (99.9%)` | `-0.17 pp (63.4%) / -5.98 pp (96.8%)` | `low5FP: 21.33 -> 6.92 -> 6.17` (`T3_Safe ACR = 5.57%`) |
| `SC CBraMod` | `-1.66 pp (99.2%) / -8.21 pp (97.9%)` | `-0.62 pp (91.4%) / -3.36 pp (94.1%)` | `low5FP: 19.67 -> 8.58 -> 7.08` (`T3_Safe ACR = 5.05%`) |
| `ISRUC Tiny` | `-0.99 pp (94.0%) / -1.93 pp (92.7%)` | `-0.57 pp (88.0%) / -0.71 pp (68.9%)` | `T3_Safe`: `33.8 trig/n`, `31.8 safe/n`, `ACR = 5.19%` |
| `ISRUC CBraMod` | `-0.75 pp (92.5%) / -1.99 pp (86.9%)` | `-0.53 pp (85.7%) / -0.33 pp (65.3%)` | `T3_Safe`: `32.8 trig/n`, `31.1 safe/n`, `ACR = 4.58%` |

---

## 4. Phase 4 & Colab RTX PRO 6000 Readiness

- Every hyperparameter, loss weight, `V1_StaticAlign_Guard50` spec, `_joint` gating rule, and SHA-256 of `dynamics_core.py` + `dynamics_core_v2.py` is locked inside `phase3_locked_config.json`.
- Ready for:
  1. **Local / Colab RTX PRO 6000 Phase 4 + C1** (full 5-fold sealed eval on 182 subjects + 3-seed & `GRU/TCN/Transformer/SSM` baseline sweep);
  2. **Colab RTX PRO 6000 C2** (streaming zero-shot evaluation on all **994 clinical PSG recordings** of PhysioNet 2018 MGH with true 3–15 s AASM cortical arousal `Micro-ACR` validation).
