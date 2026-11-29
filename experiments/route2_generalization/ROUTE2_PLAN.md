# Route 2 Generalization & Pretraining Expansion Plan

**Objective**: Elevate the paper from single-architecture random-init Sleep-EDF diagnostics to a **cross-architecture, pretrained-foundation-model, and cross-cohort clinical verification** of our strictly causal training-free whole-night stack (`Probe 2B + CLC (β=0.20) + Online Balanced-32`).

## Pre-Registered Audit & Zero-Retuning Rules
1. **Zero Mutation of Prior Evidence**: All Route 2 scripts, data, checkpoints, and sealed JSONs live strictly inside `D:\EEG\code\route2_generalization\`. Prior `m1_memory_development/experiments/m1/evidence/` directories remain untouched.
2. **Zero Hyperparameter Retuning**: All M2 inference hyperparameters remain **100% locked** to the values previously fixed on NeurDuo Sleep-EDF `fold0+fold1` validation:
   - `Probe 2B`: bounded causal sliding prefix $L = 20$
   - `CLC`: $\beta = 0.20$, applied for $t \ge 20$
   - `Online Balanced-32`: $M = 32$ ($q_c = 6$ per stage + $q_{\text{ent}} = 2$ high-entropy), $K = 16$, $\tau = 0.1$, $\alpha = 0.15$, causally centered keys $\hat{h}_\tau = \mathrm{norm}(h_\tau - 0.5\bar{h}_{1:\tau})$
   - `Oracle Gate 1`: $M = 32$, $\alpha = 0.30$
3. **Strict `test_calls = 0` During Training**: Every fold model is early-stopped solely by `val_kappa` on its unseen validation subjects; held-out test splits are evaluated in a single SHA-256-sealed pass with paired subject-block bootstrap ($B = 2{,}000$, `seed = 20261118`).

## Four Verification Tracks
| Track | Backbone | Pretraining | Dataset & Split | Scientific Question Answered |
|---|---|---|---|---|
| **R2-A** | **Causal `TinySleepNet`** (~1.4M dual-scale CNN + causal 2L LSTM, $L=20$) | Supervised from scratch (~77–79% strong baseline) | **Sleep-EDF-78** (exact `ND-028/ND-029` 5-fold 78 disjoint subjects, `195,469` ep) | Architecture-agnosticism (CNN-RNN vs SSM) + works on top of a strong ~78% baseline |
| **R2-B** | **Pretrained `CBraMod`** (ICLR 2025, 9,000+ h TUEG pretrained + causal 2L Mamba/GRU head, $L=20$) | **9,000+ h TUEG Foundation Model** (`weighting666/CBraMod`) | **Sleep-EDF-78** (exact 5-fold 78 disjoint subjects, `195,469` ep @ 200 Hz) | Works on top of a large-scale pretrained EEG Foundation Model |
| **R2-C** | **Pretrained `CBraMod` & Causal `TinySleepNet`** | Pretrained + Supervised | **ISRUC-S1** (100 clinical sleep-disorder patients, 6 EEG ch @ 200 Hz, 5-fold 100-patient CV) | Cross-cohort clinical generalization on fragmented pathological sleep |
| **R2-D** | Sleep-EDF-trained 5-fold models (0 target retrain) | Zero-shot target transfer | **Sleep-EDF Telemetry (`ST`)** (22 insomnia/medication subjects, 44 nights) | Zero-shot cross-population bedside adaptation |
