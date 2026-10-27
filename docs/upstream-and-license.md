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

The upstream eeg_fm package and model configuration are byte-for-byte copied from the identified commit. Local changes are isolated to the experiment runner and external-data path adaptation; the official source package is not patched. No changes were made to the original repository, its remote, environments, caches, run directories, or active training processes during this organization.
