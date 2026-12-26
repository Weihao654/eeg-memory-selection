# Provenance & Licensing Notice

- **Upstream NeurDuo-EEG (`LICENSE-UPSTREAM-MIT`)**: Unmodified official NeurDuo-EEG files copied into `src/eeg_fm/` and `configs/neurduo_small.json` remain covered by the upstream MIT License.
- **Adapted CBraMod Portions (`LICENSE-THIRD-PARTY`)**: CBraMod-adapted trainer/evaluator code in `src/eeg_fm/` and architecture definitions in `experiments/dynamics_gating/phase4/cbramod/` are covered by the CBraMod MIT License (Copyright (c) 2025 Jiquan Wang).
- **Project-Authored Research Code**: All project-owned causal calibration algorithms, local memory extensions (`memory_manager.py`, `four_plus_four.py`, `forecast_auxiliary.py`), `CausalTinySleepNet` reimplementation, `CausalDynamicsForecasterV2` modules, multi-cohort sealed evaluation pipelines (`experiments/`), and reproducible manuscript table/figure generators (`paper_unified/`) were authored by **Weihao Chen** and are shared here for academic review and reproducibility pending formal publication.

See [docs/upstream-and-license.md](docs/upstream-and-license.md) for the complete file-level provenance ledger.
