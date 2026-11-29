"""Bounded fresh calibration and exactly one real M1-2 update."""

import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace


def main(root, out):
    started = time.monotonic()
    evidence = dict(test_calls=0, automatic_retries=0, validation_calls=0, optimizer_updates=0)
    try:
        run(root, out, evidence)
        evidence["status"] = "PASS"
    except BaseException:
        evidence.update(status="FAIL", error=traceback.format_exc())
        raise
    finally:
        evidence["elapsed_seconds"] = time.monotonic() - started
        with (out / "result.json").open("x") as f:
            json.dump(evidence, f, indent=2, allow_nan=False)


def run(root, out, evidence):
    from hashlib import sha256

    if os.getuid() == 0 or not os.statvfs(root).f_flag & os.ST_RDONLY:
        raise RuntimeError("Expected isolated read-only release")
    sys.path[:0] = [str(root), str(root / "source"), str(root / "experiments/ND-029")]
    import numpy as np
    import torch
    from eeg_fm.finetune.net_eegfm import Model, load_model_config
    from eeg_fm.finetune.net_seq import SeqModel
    from eeg_fm.finetune.trainer import Trainer
    from loader import NativeWindowLoader
    from training_objective import calibrate, parameter_digest, tensors, training_loss

    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    contract = json.loads((root / "selection.json").read_bytes())
    loader = NativeWindowLoader(window_policy="recording-bridge", fold=0, split="train",
                                data_root=root/"data/processed/sleepedf-full-v1.0/ND-028",
                                reference_root=root/"reference")
    if len(loader.allowed) != 6947:
        raise RuntimeError("Unexpected train split size")
    first_group = np.random.RandomState(0).permutation(sorted(loader.allowed))[:8].tolist()
    if first_group != contract["first_group"]:
        raise RuntimeError("First group differs from ND-055 archive")
    params = SimpleNamespace(
        channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        model_config=load_model_config(pretrain_config=str(root/"source/configs/pretrain/small.json")),
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False, label_smoothing=.1, batch_size=160, lr=1e-4, weight_decay=.05,
        grad_accum=8, epochs=20, warmup_epochs=3, clip_value=1.)
    model = SeqModel(Model(params), params)
    if parameter_digest(model) != contract["initial_parameter_sha256"]:
        raise RuntimeError("Initial parameters differ from the FIFO8 baseline")
    model.attach_forecast_auxiliary()
    trainer = Trainer(params, {"train": loader.allowed, "val": None, "test": None}, model)
    if trainer.scheduler.state_dict()["_milestones"] != [2607]:
        raise RuntimeError("Unexpected warmup")
    calibration_order = [w["index"] for w in contract["h3"]["train_windows"]]
    allowed_order = calibration_order + first_group
    reads = evidence.setdefault("read_windows", [])

    def load(index):
        if len(reads) >= len(allowed_order) or allowed_order[len(reads)] != index:
            raise RuntimeError("Window is outside the admitted sequence")
        reads.append(index)
        data = loader.batch([index])
        if (not np.isfinite(data["X"]).all() or not np.array_equal(data["mask"], data["y"] != -100)
                or np.any(data["X"][~data["mask"]])):
            raise RuntimeError("Invalid waveform, labels or mask")
        return data

    rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
    calibration = calibrate(model, trainer.criterion, load, contract["h3"], device)
    if not (torch.equal(rng[0], torch.get_rng_state()) and torch.equal(rng[1], torch.cuda.get_rng_state())):
        raise RuntimeError("Calibration changed the training random streams")
    if trainer.optimizer.state:
        raise RuntimeError("Calibration allocated optimizer state")
    path = out / "m1-calibration.json"
    with path.open("x") as f:
        json.dump(calibration, f, indent=2, allow_nan=False)
    evidence.update(calibration_sha256=sha256(path.read_bytes()).hexdigest(),
                    shared_parameter_sha256=calibration["shared_parameter_sha256"], weight=calibration["weight"])
    denom = sum(loader.windows[i]["n_valid"] for i in first_group)
    evidence["group_valid"] = denom
    micro = evidence.setdefault("microbatches", [])
    for index in first_group:
        data = load(index)
        x, y, valid = tensors(data, device)
        loss, metrics = training_loss(model, trainer.criterion, x, y, valid, data)
        if not bool(loss.isfinite()):
            raise RuntimeError("Nonfinite combined objective")
        (loss * (int(valid.sum()) / denom)).backward()
        micro.append(dict(index=index, valid=int(valid.sum()), **metrics))
    named = dict(model.named_parameters())
    sentinels = [next(k for k, p in named.items() if "signal_patch_encoder" in k and p.ndim > 1),
                 "context.out.weight", "forecast_auxiliary.out.weight"]
    before = {k: named[k].detach().clone() for k in sentinels}
    gradients = {k: float(named[k].grad.norm()) for k in sentinels}
    if not all(np.isfinite(v) and v > 0 for v in gradients.values()):
        raise RuntimeError("Expected finite nonzero gradients at all three sentinels")
    evidence["gradient_norms"] = gradients
    evidence["used_lr"] = trainer.scheduler.get_last_lr()

    def before_step(*_):
        if evidence["optimizer_updates"] != 0:
            raise RuntimeError("Single update cap reached")

    def after_step(*_):
        evidence["optimizer_updates"] += 1

    with trainer.optimizer.register_step_pre_hook(before_step), trainer.optimizer.register_step_post_hook(after_step):
        trainer._optimizer_step()
    deltas = {k: float((named[k].detach() - before[k]).abs().max()) for k in sentinels}
    if evidence["optimizer_updates"] != 1 or not all(np.isfinite(v) and v > 0 for v in deltas.values()):
        raise RuntimeError("Single update did not change each expected parameter")
    evidence["sentinel_deltas"] = deltas
    evidence["optimizer_steps"] = {k: float(trainer.optimizer.state[named[k]]["step"]) for k in sentinels}
    evidence["next_lr"] = trainer.scheduler.get_last_lr()
    checkpoint = out / "single-step-diagnostic.pt"
    torch.save(dict(model=model.state_dict(), optimizer=trainer.optimizer.state_dict(),
                    scheduler=trainer.scheduler.state_dict(), calibration_sha256=evidence["calibration_sha256"],
                    consumed_windows=first_group, updates=1), checkpoint)
    restored = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (restored["updates"] != 1 or restored["consumed_windows"] != first_group
            or any(not torch.equal(value.detach().cpu(), restored["model"][key])
                   for key, value in model.state_dict().items())):
        raise RuntimeError("Diagnostic checkpoint readback failed")
    del restored
    with checkpoint.open("rb") as stream:
        evidence["checkpoint_sha256"] = sha256_file(stream)
    torch.cuda.synchronize()
    evidence.update(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                    uid=os.getuid(), gpu=torch.cuda.get_device_name(), torch=torch.__version__)


def sha256_file(stream):
    from hashlib import sha256
    digest = sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    main(Path(sys.argv[2]), Path(sys.argv[3]))
