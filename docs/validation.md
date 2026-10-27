# Local validation record

Run during initial repository assembly on Windows, 2026-10-27 (Asia/Shanghai).

## Completed

- `python -m pytest -q tests`: 4 passed. Tests use synthetic inputs and temporary directories; no Sleep-EDF files or model weights were read.
- `python experiments/sleepedf_random_small/launch.py --help`: exited successfully; the training launcher was not invoked.
- `PYTHONPATH=src python -c "import eeg_fm"`: package import succeeded.
- Parsed `configs/neurduo_small.json`, `configs/sleepedf_random_small_fold0.json`, and `configs/memory_data.example.json` with Python's JSON parser.
- `python -m compileall -q src experiments tests`: completed successfully.
- Compared the 42 migrated upstream files with the official source snapshot; all matched byte-for-byte. SHA-256 values are recorded in `upstream-manifest.sha256`.

## Not performed / limitations

- No full training, GPU use, test-set evaluation, external API, or real EEG data access.
- No checkpoint loading or recovery test. No assertion is made that the local machine can reproduce the recorded scientific results.
- Importing the model definition `eeg_fm.finetune.net_eegfm.Net` did not finish within 20 seconds after PyTorch import in this environment; it was interrupted. This does not establish whether the cause is an optional dependency, import-time work, or environment mismatch.
- Available environment versions were Python 3.11.7, PyTorch 2.6.0+cu126, NumPy 1.26.4, SciPy 1.11.4, and scikit-learn 1.2.2. They differ from the repository's experiment pins (Python 3.10 recommended; PyTorch 2.4.1, NumPy 1.26.4, SciPy 1.15.3, scikit-learn 1.7.2). The environment was not modified to install or pin dependencies.
- Real-data access authorization and the required external data bundle were not available for validation.

These checks establish only local packaging and lightweight engineering behavior, not scientific reproduction or model correctness.
