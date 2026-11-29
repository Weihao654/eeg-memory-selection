"""Shared M1-2 objective for calibration, single-step and the ND-039 worker."""

import hashlib
import json

import numpy as np
import torch

from eeg_fm.finetune.forecast_auxiliary import future_targets


def parameter_digest(model, *, shared_only=False):
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if shared_only and name.startswith("forecast_auxiliary."):
            continue
        tensor = parameter.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode("utf-8") + b"\n")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def epoch_indices(data, device):
    return torch.as_tensor([[source["orig_epoch_idx"] if source is not None else -1
                             for source in row] for row in data["sources"]], device=device)


def components(model, criterion, x, y, valid, data):
    logits, auxiliary, counts = model.forward_with_forecast(x, valid, epoch_indices(data, x.device))
    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError("Nonfinite sleep-stage logits")
    task = criterion(logits.reshape(-1, 5), y.reshape(-1))
    return task, auxiliary, counts


def training_loss(model, criterion, x, y, valid, data):
    task, auxiliary, counts = components(model, criterion, x, y, valid, data)
    loss = task + model.forecast_auxiliary.weight.to(dtype=task.dtype) * auxiliary
    return loss, {"task": task.detach().item(), "forecast": auxiliary.detach().item(),
                  "forecast_counts": counts.tolist()}


def tensors(data, device):
    return tuple(torch.as_tensor(data[key], device=device) for key in ("X", "y", "mask"))


def calibrate(model, criterion, load_window, plan, device):
    """Use the fixed 512 rows and eight gradient windows, without optimizer state."""
    selected = set(plan["extra_subjects"])
    windows = plan["train_windows"]
    rows = plan["ordered_train_row_ids"]
    if len(windows) != 28 or len(rows) != 512 or len(set(rows)) != 512 or len(selected) != 8:
        raise ValueError("Calibration whitelist geometry")
    digest = parameter_digest(model)
    pooled, gradient_inputs = [], []
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        model.train()
        for i, window in enumerate(windows):
            data = load_window(window["index"])
            x, y, valid = tensors(data, device)
            indices = epoch_indices(data, device)
            with torch.no_grad():
                targets, masks = future_targets(model.base.frontend_continuous(x), valid, indices,
                                                ~model.base._missing.bool())
                local = [row % 38 for row in rows if row // 38 == i]
                masks = masks[:, :19].reshape(38, 3)[local]
                if not bool(masks.all()):
                    raise RuntimeError("Calibration selected a masked row")
                pooled.append(targets[:, :19].reshape(38, 3, -1)[local].cpu().to(torch.float64))
            if window["subject"] in selected:
                gradient_inputs.append((window["index"], data))
        values = torch.cat(pooled).flatten(0, 1)
        if values.shape != (1536, model.base.cfg.token_dim) or len(gradient_inputs) != 8:
            raise RuntimeError("Calibration row count mismatch")
        mean, std = values.mean(0), values.std(0, correction=0).clamp_min(1e-6)
        model.forecast_auxiliary.set_calibration(mean, std, 1.0)
        frontend = tuple(model.base.backbone.signal_patch_encoder.parameters()) + tuple(
            model.base.backbone.metadata_encoder.parameters())
        frontend = tuple(parameter for parameter in frontend if parameter.requires_grad)
        norms = []
        for window_index, data in gradient_inputs:
            x, y, valid = tensors(data, device)
            task, auxiliary, _ = components(model, criterion, x, y, valid, data)
            values = []
            for loss, retain in ((task, True), (auxiliary, False)):
                grads = torch.autograd.grad(loss, frontend, retain_graph=retain, allow_unused=True)
                values.append(float(torch.stack([g.detach().norm() for g in grads if g is not None]).norm()))
            norms.append(dict(window_index=window_index, task=values[0], forecast=values[1]))
        task, forecast = (float(np.median([row[key] for row in norms])) for key in ("task", "forecast"))
        if not np.isfinite([task, forecast]).all() or min(task, forecast) <= 0:
            raise RuntimeError("Calibration requires finite positive task and auxiliary gradients")
        weight = 0.1 * task / forecast
        model.forecast_auxiliary.set_calibration(mean, std, weight)
    if parameter_digest(model) != digest or any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Calibration changed model parameters or left accumulated gradients")
    return dict(target_mean=mean.tolist(), target_std=std.tolist(), weight=weight, target_vectors=1536,
                gradient_norms=norms, task_median=task, forecast_median=forecast,
                shared_parameter_sha256=parameter_digest(model, shared_only=True), optimizer_updates=0)
