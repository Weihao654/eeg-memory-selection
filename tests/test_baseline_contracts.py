import json
from pathlib import Path

import numpy as np

from experiments.sleepedf_random_small.data_loader import NativeWindowLoader
from experiments.sleepedf_random_small.math_contract import micro_weight
from experiments.sleepedf_random_small.support import publish, select


def test_weighting_uses_actual_valid_positions():
    assert micro_weight(3, 10) + micro_weight(7, 10) == 1.0


def test_selection_requires_strict_improvement_and_finite_score():
    assert select(0.5, 1, None)
    assert not select(0.5, 2, {"val_kappa": 0.5, "epoch": 1})
    assert select(0.5001, 2, {"val_kappa": 0.5, "epoch": 1})
    try:
        select(float("nan"), 3, {"val_kappa": 0.5, "epoch": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite score was accepted")


def test_atomic_publish_preserves_old_file_on_failure(tmp_path):
    target = tmp_path / "latest.json"
    target.write_text("old", encoding="utf-8")

    def broken_writer(temp_path):
        temp_path.write_text("partial", encoding="utf-8")
        raise OSError("synthetic writer failure")

    try:
        publish(target, broken_writer)
    except OSError:
        pass
    else:
        raise AssertionError("writer failure was not surfaced")
    assert target.read_text(encoding="utf-8") == "old"


def test_external_synthetic_window_adapter(tmp_path):
    root = tmp_path / "external_data"
    cache = root / "processed" / "rec-a"
    cache.mkdir(parents=True)
    np.save(cache / "X.npy", np.zeros((2, 2, 3000), dtype=np.float32), allow_pickle=False)
    np.save(cache / "y.npy", np.array([0, 4], dtype=np.int64), allow_pickle=False)
    (cache / "sidecar.json").write_text(json.dumps({
        "base_fs": 100, "unit": "uV", "pre_resampled": False,
        "pre_normalized": False, "raw_order": ["EEG Fpz-Cz", "EEG Pz-Oz"],
    }), encoding="utf-8")
    (root / "memory_data.json").write_text(json.dumps({
        "index_file": "metadata/index.json",
        "fold_references_file": "metadata/folds.json",
        "cache_root": "processed",
    }), encoding="utf-8")
    metadata = root / "metadata"
    metadata.mkdir()
    (metadata / "index.json").write_text(json.dumps({"windows": [{
        "n_valid": 2, "cache_row_start": 0, "recording": "rec-a",
        "cache_directory": "rec-a", "subject": "synthetic", "night": 1,
        "orig_epoch_idx": [0, 1], "onset_seconds": [0, 30],
    }]}), encoding="utf-8")
    folds = {"recording-bridge": {"0": {"train": [0], "val": [], "test": []}}}
    (metadata / "folds.json").write_text(json.dumps(folds), encoding="utf-8")

    loader = NativeWindowLoader(fold=0, split="train", data_root=root)
    batch = loader.batch([0])
    assert batch["X"].shape == (1, 20, 2, 7680)
    assert batch["y"].shape == (1, 20)
    assert int(batch["mask"].sum()) == 2
    assert batch["y"][0, :2].tolist() == [0, 4]
    assert batch["y"][0, 2:].tolist() == [-100] * 18
