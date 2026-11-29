# Upstream, provenance, and licenses

## Official source snapshot

The model package and Small pretraining architecture config are copied from NeurDuo-EEG official source subrepository neurduo_reproduction/source, branch reproduction/ND-001, commit 8a3fa839c62d77f06bfd1c81d428b844174eb06d (source tree was clean at inspection). The new repository does not include that source repository's .git history. It contains the tracked eeg_fm/**/*.py package and configs/pretrain/small.json renamed to configs/neurduo_small.json; no pretraining scripts, build outputs, figures, or weights were copied.

Those copied files remain upstream originals. Their upstream MIT notice is retained in LICENSE. The upstream LICENSE-THIRD-PARTY notice is also retained because eeg_fm/finetune/trainer.py and eeg_fm/finetune/evaluator.py include CBraMod-adapted code under its MIT license.

## Project-owned baseline port

The baseline runner is derived from the original project's local engineering work, not an official upstream NeurDuo feature:

- experiments/ND-036/{worker.py,support.py,supervise.py,launch.py}: copied as the random-init Small fold-0 full-epoch baseline; launcher, path binding, and reporting were adapted for this isolated repository.
- experiments/ND-029/loader.py: adapted to use a caller-supplied external data root, index/reference files, and ND-028-format cache; it does not bundle those artifacts.
- experiments/ND-035/math_contract.py: copied as the validity-weighted micro-sequence loss multiplier.
- experiments/ND-036 run evidence and reports/ND-039.md: summarized with original task IDs and timestamps only; no checkpoints, predictions, logs, source artifacts, or caches are copied.

The project-owned portions above were authored in the existing local research project. Their exact upstream licensing status is not independently asserted here; the new repository records provenance and preserves local attribution, but does not claim those scripts are part of the official source license. If redistribution permission for these local scripts is not established by the owner, keep them private until clarified.

## Source versus modifications

### v0.1 Baseline (`v0.1-early-baseline`, commit `295e1d4`)
In the initial baseline tag, `src/eeg_fm` and `configs/neurduo_small.json` matched the upstream commit byte-for-byte (`docs/upstream-manifest.sha256` records those original SHA-256 digests).

### M1/M2 Memory Extensions (`src/eeg_fm/`)
To support M1/M2 external memory selection and whole-night memory experiments without touching the original `neurduo_reproduction/source` main branch, the following changes were synced from the `m1_memory_development` worktree:
- **Locally extended upstream files**: `src/eeg_fm/config.py`, `src/eeg_fm/model.py`, `src/eeg_fm/streaming.py`, `src/eeg_fm/trainer.py`, `src/eeg_fm/modules/memory_context.py`, `src/eeg_fm/finetune/net_eegfm.py`, `src/eeg_fm/finetune/net_seq.py`.
- **Project-authored new modules**: `src/eeg_fm/modules/memory_manager.py`, `src/eeg_fm/modules/four_plus_four.py`, `src/eeg_fm/finetune/forecast_auxiliary.py`.

### Route 2, Dynamics Gating, and Third-Party Attributions
- **Adapted CBraMod architecture**: `experiments/dynamics_gating/phase4/cbramod/` contains CBraMod model definitions adapted from CBraMod (https://github.com/wjq-learning/CBraMod), MIT License, Copyright (c) 2025 Jiquan Wang (see `LICENSE-THIRD-PARTY`).
- **CausalTinySleepNet reimplementation & project-owned research pipelines**: `experiments/m1_m2_neurduo/`, `experiments/route2_generalization/`, `experiments/dynamics_gating/`, and `paper_unified/` contain project-authored experiment scripts, causal sleep-staging backbones (`CausalTinySleepNet` reimplementation and causal `CBraMod` wrapper), causal dynamics forecasters, sealed evaluation receipts, and table/figure generators.

No changes were made to the original upstream or local research source directories during repository organization.
