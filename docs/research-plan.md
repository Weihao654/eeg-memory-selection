# Research plan: memory selection for EEG history

## Baseline

The implemented reference point is random-init NeurDuo-Small supervised sleep staging on Sleep-EDF, recording-bridge fold 0, with full validation after each epoch. This is a downstream engineering baseline, not a pretrained-model reproduction. Author pretrained weights have not been confirmed received. Existing historical outputs are clearly marked in results/legacy-summary.md and are not new-repository results.

## Planned A–E comparisons

These are design labels only. No history store, scorer, compression implementation, front-end change, run configuration, or result is currently supplied for them.

| ID | Planned history policy | Status |
| --- | --- | --- |
| A | FIFO 8 | Planned |
| B | FIFO 16 | Planned |
| C | 4 + 4, no external library | Planned |
| D | 4 + 4, external-library content selection | Planned |
| E | Same library, age-stratified random selection | Planned |

Before implementing these comparisons, freeze the task question, history input/output contract, capacity accounting, selection timing, data boundaries, and evaluation protocol. Keep the existing baseline unchanged as a reference. Do not interpret a missing configuration or metric as a completed experiment.
