"""Select training-only matched windows and measure frozen epoch-five N1 gradients."""

import json
import os
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace


STAGES = {"W": 0, "N2": 2, "REM": 4}
DATA = Path("data/processed/sleepedf-full-v1.0/ND-028")
CONDITIONS = ("n1", "matched_without_n1")
REM_CONDITIONS = ("rem_adjacent_n1", "control_n1")


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def context(labels):
    # Each count is the number of N1 positions with at least one named neighbor.
    return {name: sum(label == 1 and (i > 0 and labels[i-1] == code
                                     or i+1 < len(labels) and labels[i+1] == code)
                      for i, label in enumerate(labels)) for name, code in STAGES.items()}


def select(root, output):
    import numpy as np

    candidates = read(root/"candidates.json")
    if len(candidates) > 256 or len({w["index"] for w in candidates}) != len(candidates):
        raise RuntimeError("Invalid label scan cap")
    by_person = {}
    arrays = {}
    readings = []
    for row in candidates:
        record = row["recording"]
        if record not in arrays:
            arrays[record] = np.load(root/DATA/"records"/record/"y.npy", mmap_mode="r", allow_pickle=False)
        start = row["cache_row_start"]
        labels = arrays[record][start:start+20].tolist()
        if len(labels) != 20 or not all(type(x) is int and 0 <= x <= 4 for x in labels):
            raise RuntimeError("Invalid training label slice")
        counts = Counter(labels)
        summary = dict(row, n1_count=counts[1], wake_count=counts[0], n1_context=context(labels))
        readings.append(summary)
        by_person.setdefault(row["subject"], []).append(summary)
    pairs = []
    for rows in by_person.values():
        non_n1 = [row for row in rows if row["n1_count"] == 0]
        positives = [row for row in rows if row["n1_count"] >= 4]
        if not non_n1 or not positives:
            continue
        signal = min(positives, key=lambda row: (-row["n1_context"]["W"], row["priority"]))
        control = min(non_n1, key=lambda row: (
            row["recording"] != signal["recording"],
            abs(row["wake_count"] - signal["wake_count"]),
            abs(row["cache_row_start"] - signal["cache_row_start"]),
            row["priority"]))
        pairs.append(dict(n1=signal, matched_without_n1=control))
    pairs.sort(key=lambda pair: (-pair["n1"]["n1_context"]["W"], pair["n1"]["priority"]))
    write(output/"selection.json", dict(status="PASS" if len(pairs) >= 8 else "INSUFFICIENT_PAIRS",
          label_windows_scanned=len(readings), valid_pair_candidates=len(pairs),
          selected=pairs[:8] if len(pairs) >= 8 else [], label_summary=readings))


def neighbor_flags(labels, i):
    before = labels[i-1] if i > 0 else None
    after = labels[i+1] if i+1 < len(labels) else None
    return (0 in (before, after), 2 in (before, after), before == 4, after == 4)


def rem_targets(signal, control):
    first = {i: neighbor_flags(signal, i) for i, stage in enumerate(signal) if stage == 1}
    second = {i: neighbor_flags(control, i) for i, stage in enumerate(control) if stage == 1}
    targets = [i for i, flags in first.items() if flags[2] or flags[3]]
    if not targets or any(before or after for _, _, before, after in second.values()):
        raise RuntimeError("Invalid REM-adjacent N1 pairing")

    def rank(assignment):
        pairs = list(zip(targets, assignment, strict=True))
        return (sum(first[i][0] != second[j][0] for i, j in pairs),
                sum(first[i][1] != second[j][1] for i, j in pairs),
                sum(abs(i-j) for i, j in pairs), assignment)

    matched = min(permutations(second, len(targets)), key=rank)

    def summary(flags, positions):
        wake, n2, prev, aft = zip(*(flags[i] for i in positions), strict=True)
        return dict(W=sum(wake), N2=sum(n2), preceding_REM=sum(prev), following_REM=sum(aft),
                    both_REM=sum(a and b for a, b in zip(prev, aft, strict=True)))

    return (targets, matched), (summary(first, targets), summary(second, matched))


def measure(root, output, *, rem=False):
    sys.path[:0] = [str(root), str(root/"source"), str(root/"experiments/ND-029"),
                   str(root/"experiments/ND-039")]
    import numpy as np
    import torch
    from eeg_fm.finetune.net_eegfm import Model, load_model_config
    from eeg_fm.finetune.net_seq import SeqModel
    from gradient_probe import gradient_geometry
    from loader import NativeWindowLoader
    from training_objective import epoch_indices, parameter_digest, tensors

    pairs = read(root/"selection.json")["selected"]
    contract = read(root/"checkpoint-contract.json")
    loader = NativeWindowLoader(window_policy="recording-bridge", fold=0, split="train",
                                data_root=root/DATA, reference_root=root/"input/ND-029")
    conditions = REM_CONDITIONS if rem else CONDITIONS
    pair_count = 6 if rem else 8
    windows = [pair[condition]["index"] for pair in pairs for condition in conditions]
    if len(pairs) != pair_count or len(set(windows)) != pair_count*2 or not set(windows) <= loader.allowed:
        raise RuntimeError("Expected the frozen matched training windows")
    batches = []
    for pair in pairs:
        paired_batches = []
        for condition in conditions:
            row = pair[condition]
            batch = loader.batch([row["index"]])
            labels = batch["y"][0].tolist()
            if (not np.isfinite(batch["X"]).all() or not batch["mask"].all() or
                    labels.count(1) != row["n1_count"] or context(labels) != row["n1_context"]):
                raise RuntimeError("Selection label or waveform mismatch")
            paired_batches.append(batch)
        signal, control = paired_batches
        first, second = (pair[key] for key in conditions)
        if (first["subject"] != second["subject"] or first["n1_count"] < 4
                or (second["n1_count"] < 4 if rem else second["n1_count"] != 0)):
            raise RuntimeError("Invalid paired label support")
        if rem:
            positions, neighbors = rem_targets(signal["y"][0].tolist(), control["y"][0].tolist())
            if len(positions[0]) != first["n1_context"]["REM"]:
                raise RuntimeError("REM target count differs from the frozen plan")
        else:
            selection = np.flatnonzero(signal["y"][0] == 1).tolist()
            positions, neighbors = (selection, selection), ({}, {})
        batches.append(((signal, control), positions, neighbors))

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    scores = {}
    forwards = gradients = 0
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=.1)
    for group, pin in contract.items():
        params = SimpleNamespace(channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
            model_config=load_model_config(pretrain_config=str(root/"source/configs/pretrain/small.json")),
            cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
            num_of_classes=5, dropout=.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
            ckpt_path=None, resume=False)
        torch.manual_seed(1)
        model = SeqModel(Model(params), params)
        model.attach_forecast_auxiliary()
        # Full checkpoints include NumPy RNG objects. The supervisor pins these exact local files.
        saved = torch.load(root/f"{group}.pt", map_location="cpu", weights_only=False)
        if (saved["identity"] != "ND039_RANDOM_SMALL_FOLD0_BRIDGE" or saved["config"] != pin["config"]
                or (saved["epoch"], saved["global_step"], saved["phase"], saved["counts"]["test_calls"])
                != (5, 4345, "epoch_complete", 0)):
            raise RuntimeError("Checkpoint boundary or config differs")
        model.load_state_dict(saved["model"], strict=True)
        del saved
        model.to(device).train()
        weight = float(model.forecast_auxiliary.weight)
        if weight != pin["config"]["m1_auxiliary_weight"]:
            raise RuntimeError("Frozen auxiliary weight differs")
        before = parameter_digest(model)
        buffers = {key: value.detach().clone() for key, value in model.named_buffers()}
        frontend = tuple(parameter for module in (model.base.backbone.signal_patch_encoder,
                                                  model.base.backbone.metadata_encoder)
                         for parameter in module.parameters() if parameter.requires_grad)
        rows = []
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(0)
            for pair, (windows_batch, positions, neighbors) in zip(pairs, batches, strict=True):
                entry = {}
                for condition, batch, indices, adjacency in zip(
                    conditions, windows_batch, positions, neighbors, strict=True
                ):
                    selected = torch.as_tensor(indices, device=device, dtype=torch.long)
                    x, y, valid = tensors(batch, device)
                    logits, auxiliary, counts = model.forward_with_forecast(x, valid, epoch_indices(batch, device))
                    forwards += 1
                    task = criterion(logits[0, selected], y[0, selected])
                    first = torch.autograd.grad(task, frontend, retain_graph=True, allow_unused=True)
                    second = torch.autograd.grad(auxiliary, frontend, allow_unused=True)
                    gradients += 2
                    a, b, cosine = gradient_geometry(first, second)
                    if counts.tolist() != [38, 38, 36] or not bool(torch.isfinite(task) & torch.isfinite(auxiliary)):
                        raise RuntimeError("Invalid objective or target counts")
                    entry[condition] = dict(window_index=pair[condition]["index"], task_targets=len(indices),
                        task_loss=float(task.detach()), forecast_loss=float(auxiliary.detach()), task_grad_norm=a,
                        forecast_grad_norm=b, unweighted_ratio=b/a, weighted_ratio=weight*b/a,
                        cosine=cosine, relative_projection=weight*b/a*cosine, forecast_target_counts=counts.tolist())
                    if rem:
                        entry[condition]["target_context"] = adjacency
                    del x, y, valid, logits, auxiliary, task, first, second, counts
                rows.append(entry)
        if (parameter_digest(model) != before or any(p.grad is not None for p in model.parameters())
                or any(not torch.equal(value, buffers[key]) for key, value in model.named_buffers())):
            raise RuntimeError("Frozen tensors changed during the probe")
        scores[group] = dict(checkpoint_sha256=pin["sha256"], parameter_sha256=before, weight=weight, rows=rows)
        del model, frontend, buffers
    if (loader.resample_calls, forwards, gradients) != (2*pair_count, 4*pair_count, 8*pair_count):
        raise RuntimeError("Probe budget differs")
    write(output/"result.json", dict(status="PASS", fold=0, seed=1, epoch=5, model_forwards=forwards,
          gradient_evaluations=gradients, signal_windows_read=loader.resample_calls,
          label_windows_read=loader.resample_calls, optimizer_updates=0,
          validation_calls=0, test_calls=0, matched_forward_rng_seed=0,
          peak_allocated_bytes=torch.cuda.max_memory_allocated(), groups=scores))


if __name__ == "__main__":
    action, base, out = sys.argv[1:]
    root = Path(base)
    if os.getuid() == 0 or not (os.statvfs(root).f_flag & os.ST_RDONLY):
        raise RuntimeError("Expected a read-only release and an isolated runner")
    if action == "measure-rem":
        measure(root, Path(out), rem=True)
    else:
        {"select-n1": select, "measure-n1": measure}[action](root, Path(out))
