# Unified Flagship Manuscript Blueprint (Single Paper)

**Working Title**:  
*Causal Online Calibration and Sleep-Dynamics Forecasting for Safe Closed-Loop Deep-Sleep Gating: A Multi-Center Evaluation Across 1,176 Subjects*

**Target Venues (Ranked)**:
1. **IEEE Transactions on Biomedical Engineering (TBME)** / **IEEE Journal of Biomedical and Health Informatics (JBHI)** (Primary sweet spot: clinical + algorithmic + embedded real-time engineering)
2. **IEEE Transactions on Neural Systems and Rehabilitation Engineering (TNSRE)** (Closed-loop neuromodulation / neuroengineering focus)
3. **npj Digital Medicine** / **Medical Image Analysis** (Stretch tier, emphasizing the 4-cohort 1,176-subject & 994-patient cross-hospital MGH real AASM micro-arousal validation)

---

## 1. Unified Narrative Arc (One Cohesive Story — Not Two Papers Stitched Together)

> **Core Clinical Problem**: Acoustic or electrical closed-loop slow-wave sleep (N3) neuromodulation requires strictly causal, per-epoch (30 s) real-time control on low-power edge hardware. Standard real-time sleep stagers fail closed-loop deployment in **two coupled ways**:
> 1. **Current-state calibration failure under inter-subject & cross-hospital shift**: Naive unsupervised test-time adaptation (TTA) methods (`Running Z-Score`, `T3A`, `LAME`) catastrophically degrade probability calibration or staging accuracy, whereas naive running logit centering (`Fixed CLC`) causes severe N3 false-positive surges on clinical nights with little or no deep sleep (`N3 < 5%`).
> 2. **Myopic gating failure (current state $\ne$ future safety)**: Even a well-calibrated current-epoch classifier (`P(N3)`) triggers stimulation right before imminent sleep lightening, macro-arousals (`W/N1`), or transient 3–15 s cortical micro-arousals.
>
> **Unified Solution (Three Strictly Causal Pillars)**:
> 1. **Pillar 1 (`V1_StaticAlign_Guard50`, 40 B train refs)**: Anchor causal running logit centering ($\beta=0.20, t \ge 20$) to source training references $(\mu_{\text{train}}, \pi_{\text{train}})$ with one-sided low-prevalence damping ($\rho=0.50$). Eliminates `N3 < 5%` false-N3 hallucinations (`2,382 → 1,462` FPs on `SC Tiny`; `187 → 74` on `ST Tiny`) while achieving statistically significant cross-hospital staging gains (`ISRUC-S1`, `MGH-994` `+0.70` to `+0.78 pp` MF1, $P = 1.0000$).
> 2. **Pillar 2 (Frozen-Backbone Modular Causal Dynamics Forecaster, 77.6K params)**: Freeze causal staging backbones (preserving `0.00 pp` current-stage regression; empirically outperforming joint end-to-end unfreezing) and attach a strictly causal $L=20$ sequence forecaster (`CausalGRU` + 14-d causal ultradian/homeostatic clocks + confidence-modulated LayerScale gated residual `Online Balanced-32` self-observed transition-outcome bank, zero ground-truth labels) predicting +30 s/+60 s/+120 s stage distributions, SWA trajectories, and joint stability risks.
> 3. **Pillar 3 (Scenario A Safe Outer-Loop Gating & Real Micro-Arousal Verification)**: Gate stimulation via calibrated `_joint` probabilities (`Safe-N3` & `Sustained-N3`). Across **4 cohorts, 1,176 subjects, 1,273 full-night PSGs (1,199,249 test epochs)** and two heterogeneous backbones (`TinySleepNet` & pretrained `CBraMod`), predictive gating dramatically lowers macro-arousal collision rate (`Macro-ACR`), deep-sleep destabilization (`Sustained-N3 Leave-N3`, up to `-9.65 pp`), low-N3 false nightly triggers (`-88.1%`), and—crucially—transfers **zero-shot cross-hospital** from Portugal (`ISRUC-S1`, $N=82$) to Massachusetts General Hospital (`PhysioNet 2018`, $N=994$, $0$ skipped) to significantly reduce **real 3–15 s AASM cortical micro-arousal collisions (`Micro-ACR`, $P = 1.0000$)** despite never seeing micro-arousal labels during training. End-to-end single-thread desktop CPU latency is `6.26–7.88 ms` (`TinySleepNet`, `42.50M–58.24M` MACs, `3,807×–4,791×` real-time) and `25.71–51.72 ms` (`CBraMod`, `326.94M–913.56M` MACs, `580×–1,167×` real-time), with forecaster head latency `0.685–1.110 ms` and `77.95 KB` (`79,824 B`) dynamic persistent state.

---

## 2. Manuscript Section Blueprint (IEEE Double-Column, 11–12 Pages + Supplementary)

### Abstract (~250 words)
- Problem → 3-pillar unified causal architecture → 4-cohort 1,176-subject dual-backbone protocol → key quantitative results (`V1_Guard50` `N3<5%` FP cut & MGH `+0.78 pp`; Scenario A `Safe-N3`/`Sustained-N3` reductions up to `-9.65 pp`; MGH-994 zero-shot `Micro-ACR` & `Macro-ACR` $P=1.0000$; 1T CPU E2E `6.26–7.88 ms` Tiny / `25.71–51.72 ms` CBraMod, `77.95 KB` dynamic state).

### Section I. Introduction (~1.2 pages)
- Closed-loop N3 neuromodulation & why offline bidirectional stagers / heuristic SWA thresholds fail.
- Two coupled gaps: (a) clinical fragility of causal online TTA / memory / fixed logit centering; (b) myopic current-stage gating vs predictive stability gating.
- Explicit statement of **4 Contributions** (mirroring Pillars 1–3 + 1,176-subject multi-center / 994-patient real micro-arousal / 4-arch 1T CPU edge validation).

### Section II. Unified Methodology (~2.5 pages)
- **II-A. Strictly Causal Dual-Backbone Representation (`Probe 2B`)**: 2-ch/6-ch `CausalTinySleepNet` (dual-scale CNN + causal 2L LSTM, `1.20M–1.32M` params) & pretrained `CausalCBraModSleepNet` (ICLR 2025 EEG foundation model + causal 2L Transformer, `6.88M` params); exact causal $L=20$ sliding context with zero future lookahead.
- **II-B. Pillar 1 — Guarded Anchored Causal Calibration (`V1_StaticAlign_Guard50`)**: Mathematical derivation explaining why online pseudo-label memory collapses to logit bias correction (`Fixed CLC`) and why unguarded CLC hallucinates N3 when empirical night prevalence $\bar{p}_c(t) \ll \pi_{\text{train},c}$; exact formula for one-sided damping ($\beta=0.20, \rho=0.50, t \ge 20$, 40 B train refs).
- **II-C. Pillar 2 — Frozen Modular Causal Dynamics Forecaster (`CausalDynamicsForecasterV2`)**:
  - Formal proof of strict causality across `T1` ($L=20$ embeddings + calibrated probabilities + Welch SWA/HF), `T2` (14-d causal ultradian & homeostatic clocks), and `T3` (`Online Balanced-32` self-observed transition-outcome bank storing only resolved events $s \le t-20$, outcomes $s+4 \le t-16 < t$, zero ground-truth labels).
  - Pre-activation confidence-modulated LayerScale gated residual fusion (`77,592` params) & multi-task proper scoring loss + unweighted val NLL early stopping.
  - Parameter-matched architectural variants (`CausalGRU`, `CausalTCN`, `CausalTransformer`, `CausalSSM`, `75.6K–108.5K` params).
- **II-D. Pillar 3 — Scenario A Safe Outer-Loop Gating Policy**: Matched-recall operating curve evaluation (`R = 50% / 70% / 80%`) on `Safe-N3` and `Sustained-N3`, plus train-calibrated nightly budgeted closed-loop simulation (`B ∈ {20, 40}`, `cooldown = 1`).

### Section III. Multi-Center Cohorts & Sealed Evaluation Protocol (~1.5 pages)
- **Table I**: Complete 4-cohort, 1,176-subject, 1,273-night, 1,199,249-epoch overview (`Sleep-EDF-78`, `ISRUC-S1`, `Sleep-EDF-ST`, `PhysioNet 2018 MGH-994`).
- Strict subject-disjoint 5-fold CV, zero-leakage development lock (`test_calls = 0` throughout Phases 1A–3; immutable `phase3_locked_config.json`), one-shot sealed test evaluation, and SHA-256 cryptographic receipts.
- Complete baseline suite:
  - *Online Calibration / TTA*: `Probe 2B`, `Causal Running Z-Score`, `Causal EMA Prior`, `Causal T3A`, `Causal LAME`, `Fixed CLC`, `CLC + Unsup FIFO/Bal32`, `V1_Guard50`.
  - *Forecasting & Gating*: `Persistence`, `Markov1`, `B1 Fixed-SWA`, `B2 Conf-Sweep`, `B3 Semi-Markov`, `B4 31-d ScalarLR`, `T1`, `T2`, `T3_FIFO32`, `T3_Bal32_Gated`, `Oracle`.

### Section IV. Experimental Results (~3.5 pages)
- **IV-A. Online Calibration, TTA Comparison & Clinical Boundary Safety** → **Table II** + **Fig. 1**.
- **IV-B. Multi-Horizon Forecasting & Scenario A Safe Gating (`Sleep-EDF-78`, `ISRUC-S1`, Zero-Shot `ST`)** → **Table III** + **Fig. 2**.
- **IV-C. Cross-Hospital Zero-Shot Generalization & Real 3–15 s AASM Micro-Arousal Verification (`PhysioNet 2018 MGH-994`)** → **Table IV** + **Fig. 3**.
- **IV-D. Extreme Clinical Subgroups & Nightly Budgeted Closed-Loop Simulation** → **Table V** + **Fig. 4**.
- **IV-E. Paradigm Ablations (Frozen vs Unfrozen, 3-Seed, 4-Arch) & Pure 1-Thread CPU Edge Benchmark** → **Table VI** + **Fig. 5**.

### Section V. Discussion, Honest Boundaries & Negative Finding (~1.2 pages)
- **Why Modular Frozen Dynamics Outperforms Joint Unfreezing**: Preserves current-stage calibration (`0.00 pp` drift) while avoiding gradient interference between current staging and multi-horizon transition uncertainty.
- **Why Active Multi-Channel Sensing (Scenario B) Was Pruned (Constructive Negative Finding)**: On `ISRUC-S1`, passive current-epoch entropy gating (`1ch → 6ch`) already reaches `78.98%–79.31%` MF1 at `11.4%–29.9%` duty cycle vs `78.84%` full 6-ch (`Probe 2B`), showing predictive lookahead is unnecessary when instantaneous uncertainty already saturates channel headroom—justifying engineering focus on Scenario A.
- **Marginal Tier Dynamics (`T1 → T2 → T3`) & Architecture Trade-offs**: Honest analysis that the dominant gain comes from the causal sequence + ultradian + joint-risk paradigm over `B1–B4`, with `T3_Bal32` adding calibration stability and cross-hospital robustness on `CBraMod`, and `CausalSSM` excelling on long-horizon `SC Sustained-N3` while `CausalGRU` provides the most balanced cross-cohort Safe-ACR.
- **Limitations & Future Clinical Translation**: Offline open-loop replay on real PSGs (including real scored AASM micro-arousals) does not model stimulus-evoked phase-reset feedback; prospective hardware-in-the-loop acoustic closed-loop trials remain the next step.

### Section VI. Conclusion (~0.4 pages)
- Concise synthesis of the unified causal state + dynamics paradigm and verified edge readiness.

---

## 3. Main-Text Tables & Figures Inventory (All Auto-Generated from Sealed JSONs)

| Asset | File Path | Content |
| :--- | :--- | :--- |
| **Table I** | `tables/table1_pillar1_staging_and_tta.tex` | 4-cohort scale + Pillar 1 online staging (`Probe 2B`, `Causal T3A`, `Causal LAME`, `Fixed CLC`, `V1_Guard50`) + `N3<5%` FP cut |
| **Table II** | `tables/table2_forecast_and_gating_main.tex` | Multi-horizon CE + Scenario A `R=70%` (`B2`, `B4`, `T1`, `T2`, `T3_FIFO`, `T3_Bal32`) + Bootstrap $P$ on `SC`, `ISRUC`, `ST` |
| **Table III** | `tables/table3_mgh994_zeroshot_micro_acr.tex` | Full 994-patient MGH zero-shot (`R=50/70/80%`): `Macro-ACR`, **Real 3–15 s `Micro-ACR`**, `Sustained-N3 LeaveN3`, 4-tier attribution & $P$ |
| **Table IV** | `tables/table4_subgroups_and_budget.tex` | Extreme subgroups (`SE<70%`, `N3<5%`, `High-Frag`) + Unseen Fixed-Threshold Nightly Budgeted Simulation (`B=40, cd=1`) across all 4 cohorts |
| **Table V** | `tables/table5_c1_arch_and_3seed.tex` | C1 4-Arch (`GRU/TCN/Transformer/SSM`) 1T CPU latency & accuracy + 3-Seed Mean±SD |
| **Table VI** | `tables/table6_edge_cpu_and_frozen_pilot.tex` | Complete 4-config 1T CPU E2E breakdown (`6.26–51.72 ms`), exact MACs (`42.50M–913.56M`), `77.95 KB` state, & Frozen vs Unfrozen pilot |
| **Fig. 1** | `figures/fig1_v1_calibration_and_low_n3_safety.{pdf,png}` | Online TTA vs `V1_Guard50` MF1/CE + `N3<5%` false-positive suppression across cohorts |
| **Fig. 2** | `figures/fig2_scenario_a_matched_recall_curves.{pdf,png}` | `R=50/70/80%` `Safe-N3 Macro-ACR` & `Sustained-N3 Leave-N3` curves (`SC`, `ISRUC`, `ST`) |
| **Fig. 3** | `figures/fig3_mgh994_zeroshot_micro_acr.{pdf,png}` | **Flagship MGH-994 Zero-Shot**: `Macro-ACR`, Real 3–15 s `Micro-ACR`, and `Sustained-N3` across recall tiers |
| **Fig. 4** | `figures/fig4_subgroups_and_budgeted_nightly.{pdf,png}` | Extreme clinical subgroups + Nightly Budgeted `N3<5%` false-trigger suppression across cohorts |
| **Fig. 5** | `figures/fig5_4arch_latency_pareto_and_3seed.{pdf,png}` | 4-Arch 1T CPU Latency vs Accuracy Pareto + 3-Seed stability + Scenario B passive-entropy saturation inset |
| **Fig. 6** | `figures/fig6_m6_val_sensitivity_and_m2_shift.{pdf,png}` | Major Revision M6 validation $(\rho, \beta)$ sensitivity & M2 `Tiny` vs `CBraMod` domain-shift calibration diagnostic |

### Supplementary Material (Appendix A–D)
- **Appendix A**: Complete per-fold breakdowns (`Sleep-EDF-78`, `ISRUC-S1`, `Sleep-EDF-ST`), full `R=50/70/80%` curves across all 9 methods.
- **Appendix B**: Complete Paper 1 `R2-E` TTA benchmark table (`Running Z-Score`, `EMA Prior`, `T3A`, `LAME`, `CLC+FIFO32`, `CLC+Bal32`) and `R2-F` CLC onset $t_0$ ablation.
- **Appendix C**: Phase 1A Gate 1A-2 full passive-entropy switching curve (`tau_H ∈ {0.5..1.25}`, `l_hold ∈ {1, 2}`) + Phase 2B Frozen vs Unfrozen pilot details.
- **Appendix D**: Complete SHA-256 cryptographic reproducibility audit receipt table (12 verified sealed JSONs across Route 2, Phase 4 / C1 / C2, Revision `seal_receipt_revision_mgh.json` Stage 1 & 2, and M1/M2 `selection.json`, byte-exact via `.gitattributes`).
