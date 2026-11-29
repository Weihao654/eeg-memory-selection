"""Compare task and auxiliary frontend gradients on the eight frozen training windows."""

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def gradient_geometry(task, forecast):
    """Measure the flattened frontend vectors, treating unused entries as zero."""
    task_norm_sq = forecast_norm_sq = dot = 0.0
    for first, second in zip(task, forecast, strict=True):
        a = first.detach().flatten().double() if first is not None else None
        b = second.detach().flatten().double() if second is not None else None
        if a is not None:
            task_norm_sq += float(a.dot(a))
        if b is not None:
            forecast_norm_sq += float(b.dot(b))
        if a is not None and b is not None:
            dot += float(a.dot(b))
    if min(task_norm_sq, forecast_norm_sq) <= 0 or not all(
        math.isfinite(x) for x in (task_norm_sq, forecast_norm_sq, dot)
    ):
        raise RuntimeError("Nonfinite or zero frontend gradient")
    a, b = math.sqrt(task_norm_sq), math.sqrt(forecast_norm_sq)
    cosine = dot / a / b
    if abs(cosine) > 1 + 1e-12:
        raise RuntimeError("Invalid cosine")
    return a, b, max(-1., min(1., cosine))


def compare(root, output):
    if os.getuid() == 0 or not os.statvfs(root).f_flag & os.ST_RDONLY:
        raise RuntimeError("Expected the isolated read-only release")
    sys.path[:0] = [str(root/"source"), str(root/"experiments/ND-029"), str(root/"experiments/ND-039")]
    import numpy as np
    import torch
    from eeg_fm.finetune.net_eegfm import Model, load_model_config
    from eeg_fm.finetune.net_seq import SeqModel
    from loader import NativeWindowLoader
    from training_objective import components, parameter_digest, tensors

    contract = json.loads((root/"probe-contract.json").read_bytes())
    ids = contract["window_ids"]
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    loader = NativeWindowLoader(window_policy="recording-bridge", fold=0, split="train",
                                data_root=root/"data/processed/sleepedf-full-v1.0/ND-028",
                                reference_root=root/"input/ND-029")
    if len(ids) != 8 or len(set(ids)) != 8 or not set(ids) <= loader.allowed:
        raise RuntimeError("Unexpected probe allowlist")
    batches = []
    for index in ids:
        data = loader.batch([index])
        if (data["split"] != "train" or not np.isfinite(data["X"]).all() or not data["mask"].all()
                or not np.array_equal(data["mask"], data["y"] != -100)):
            raise RuntimeError("Invalid frozen training window")
        batches.append(data)
    params = SimpleNamespace(channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False, label_smoothing=.1)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=params.label_smoothing).to(device)
    result = {}
    for seed in (0, 1):
        params.model_config = load_model_config(pretrain_config=str(root/"source/configs/pretrain/small.json"))
        torch.manual_seed(seed)
        model = SeqModel(Model(params), params)
        initial = parameter_digest(model)
        calibration = json.loads((root/f"calibration-seed{seed}.json").read_bytes())
        if initial != contract["initial_sha256"][str(seed)] or initial != calibration["shared_parameter_sha256"]:
            raise RuntimeError(f"Fresh initialization mismatch for seed {seed}")
        model.attach_forecast_auxiliary()
        model.to(device).train()
        weight = calibration["weight"]
        if weight != contract["frozen_weight"]:
            raise RuntimeError("Auxiliary weight differs from the frozen recipe")
        model.forecast_auxiliary.set_calibration(calibration["target_mean"], calibration["target_std"], weight)
        before = parameter_digest(model)
        frontend = tuple(parameter for module in (model.base.backbone.signal_patch_encoder,
                                                 model.base.backbone.metadata_encoder)
                         for parameter in module.parameters() if parameter.requires_grad)
        rows = []
        with torch.random.fork_rng(devices=[0]):
            # Match the stochastic forward stream across the two initializations.
            torch.manual_seed(contract["matched_forward_rng_seed"])
            for index, data in zip(ids, batches, strict=True):
                x, y, valid = tensors(data, device)
                task, forecast, counts = components(model, criterion, x, y, valid, data)
                first = torch.autograd.grad(task, frontend, retain_graph=True, allow_unused=True)
                second = torch.autograd.grad(forecast, frontend, allow_unused=True)
                task_norm, forecast_norm, cosine = gradient_geometry(first, second)
                row = dict(window_index=index, task_loss=float(task.detach()), forecast_loss=float(forecast.detach()),
                           task_grad_norm=task_norm, forecast_grad_norm=forecast_norm,
                           weighted_ratio=weight*forecast_norm/task_norm, cosine=cosine,
                           n1_support=int((data["y"] == 1).sum()), target_counts=counts.tolist())
                if row["target_counts"] != [38, 38, 36]:
                    raise RuntimeError("Unexpected eligible targets in calibration window")
                rows.append(row)
                del x, y, valid, task, forecast, counts, first, second
        if parameter_digest(model) != before or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Probe changed parameters or accumulated gradients")
        result[str(seed)] = dict(initial_sha256=initial, parameter_sha256=before, rows=rows)
        del model, frontend
    if loader.resample_calls != 8:
        raise RuntimeError("Probe did not read exactly eight windows")
    with (output/"result.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(status="PASS", unique_training_windows=8, training_window_reads=8,
                       model_forwards=16, gradient_evaluations=32, optimizer_updates=0,
                       validation_calls=0, test_calls=0, frozen_weight=contract["frozen_weight"],
                       matched_forward_rng_seed=contract["matched_forward_rng_seed"],
                       torch_version=torch.__version__, gpu=torch.cuda.get_device_name(0),
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(), seeds=result),
                  stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    action, base, dest = sys.argv[1:]
    if action != "gradient":
        raise SystemExit(64)
    compare(Path(base), Path(dest))
