"""Sleep-EDF recording-bridge window adapter.

Metadata and preprocessed arrays are external inputs; this module never writes them.
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.signal import resample

try:
    from .support import DATA_ROOT, load
except ImportError:
    from support import DATA_ROOT, load


class NativeWindowLoader:
    def __init__(self, *, fold, split, window_policy="recording-bridge", data_root=None, data_config=None):
        if window_policy != "recording-bridge":
            raise ValueError("only the validated recording-bridge window policy is implemented")
        if fold not in range(5):
            raise ValueError("fold must be one of 0..4")
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if data_root is None and not os.environ.get("EEG_MEMORY_DATA_ROOT"):
            raise ValueError("Set EEG_MEMORY_DATA_ROOT to the external data bundle")
        self.root = Path(data_root or DATA_ROOT).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError("Set EEG_MEMORY_DATA_ROOT to the external data bundle")
        self.data_config = data_config or load(self.root / "memory_data.json")
        self.index_path = self.root / self.data_config["index_file"]
        self.references_path = self.root / self.data_config["fold_references_file"]
        self.cache_root = self.root / self.data_config["cache_root"]
        self.fold = fold
        self.split = split
        self.index = load(self.index_path)
        self.windows = self.index["windows"]
        references = load(self.references_path)
        self.allowed = set(references["recording-bridge"][str(fold)][split])
        self.arrays = {}
        self.resample_calls = 0

    def batch(self, window_indices):
        X = np.zeros((len(window_indices), 20, 2, 7680), dtype=np.float32)
        y = np.full((len(window_indices), 20), -100, dtype=np.int64)
        mask = np.zeros((len(window_indices), 20), dtype=bool)
        sources = []
        for batch_index, window_index in enumerate(window_indices):
            if window_index not in self.allowed:
                raise ValueError("Window is outside the selected fold/split")
            window = self.windows[window_index]
            count = int(window["n_valid"])
            start = int(window["cache_row_start"])
            recording = window["recording"]
            if recording not in self.arrays:
                cache_relative = Path(window["cache_directory"])
                if cache_relative.is_absolute():
                    raise ValueError("Cache directory in the external index must be relative")
                candidates = [
                    (self.root / cache_relative).resolve(),
                    (self.cache_root / cache_relative).resolve(),
                ]
                folder = next(
                    (candidate for candidate in candidates
                     if candidate.is_relative_to(self.root) and (candidate / "sidecar.json").is_file()),
                    None,
                )
                if folder is None:
                    raise FileNotFoundError(
                        f"No cache sidecar found for {recording} under the configured external data root"
                    )
                sidecar = load(folder / "sidecar.json")
                if not (
                    sidecar["base_fs"] == 100
                    and sidecar["unit"] == "uV"
                    and not sidecar["pre_resampled"]
                    and not sidecar["pre_normalized"]
                    and sidecar["raw_order"] == ["EEG Fpz-Cz", "EEG Pz-Oz"]
                ):
                    raise ValueError(f"Unexpected cache sidecar for {recording}")
                self.arrays[recording] = (
                    np.load(folder / "X.npy", mmap_mode="r", allow_pickle=False),
                    np.load(folder / "y.npy", mmap_mode="r", allow_pickle=False),
                )
            native, labels = self.arrays[recording]
            real = np.array(native[start:start + count], copy=True)
            if real.shape != (count, 2, 3000) or real.dtype != np.float32:
                raise ValueError(f"Unexpected native cache geometry for {recording}")
            X[batch_index, :count] = resample(real, 7680, axis=-1).astype(np.float32)
            self.resample_calls += 1
            y[batch_index, :count] = labels[start:start + count]
            mask[batch_index, :count] = True
            if not np.all((y[batch_index, :count] >= 0) & (y[batch_index, :count] <= 4)):
                raise ValueError(f"Unexpected label in {recording}")
            sources.append([
                {
                    "subject": window["subject"],
                    "recording": recording,
                    "night": window["night"],
                    "cache_row": start + offset,
                    "orig_epoch_idx": window["orig_epoch_idx"][offset],
                    "onset_seconds": window["onset_seconds"][offset],
                }
                for offset in range(count)
            ] + [None] * (20 - count))
        if not np.isfinite(X).all():
            raise ValueError("Nonfinite values in data batch")
        return {
            "X": X,
            "y": y,
            "mask": mask,
            "sources": sources,
            "window_indices": list(window_indices),
            "fold": self.fold,
            "split": self.split,
            "unit": "uV",
            "sampling_hz": 256,
            "normalization": "NOT_APPLIED",
        }
