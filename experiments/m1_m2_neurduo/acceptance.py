"""One claimed, read-only-input GPU engineering trial. Invoked by run_trial.py."""

import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


PINS = {
    "core.py": "c87ca17efd2104c0085c55a686d5761b4046cc3bfef9df052e5577c31a59a629",
    "adapter.py": "ad035c02d499931c3449cae7d22e1db08c9454f4ae4d772d813692d6cfec1563",
    "config.json": "b0cdf267b8efaad6d47981d094b50290080455ff6c1024dff385588a33417e74",
    "windows.json": "eff6a3cc4fc0357e2e21de763cbee4b07dd53c019bd6910e821757083f83caf3",
    "split.json": "885156cd416cf075e380ae93643e3079f60e5a3778b09cdc9189ef368aab5126",
    "source/configs/pretrain/small.json": "0510c2a5801a7d3b56b21c21dfafc96f7e5f954dcf03a2b59f931cf0df923e40",
}
HEAD_LENGTHS = [40, 20, 20, 20, 20, 8, 4, 5] + [20] * 6
HEAD_CAPS = dict(real_window_read=6, real_window_frontend=6, head_backward_update=8,
                 train_head_trunk=8, backward=8, optimizer_step=8, val_pass=2,
                 val_head_batch=20, head_span=84)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def trial(phase, root, out, evidence, record):
    for name, pin in PINS.items():
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == pin, name)
    check(os.getuid() != 0 and os.statvfs(root).f_flag & os.ST_RDONLY, "release is writable or UID is root")
    check(all(not os.access(p, os.X_OK) for p in ["/mnt/d", "/mnt/c", "/init", "/run/WSL"]),
          "unexpected host access")
    sys.path.insert(0, str(root / "source"))
    import numpy as np
    import torch
    from importlib.metadata import version

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    evidence["runtime"] = dict(uid=os.getuid(), torch=torch.__version__, cuda=torch.version.cuda,
                               gpu=torch.cuda.get_device_name(), numpy=np.__version__,
                               python=sys.version, mamba=version("mamba-ssm"),
                               causal_conv1d=version("causal-conv1d"), tf32=False, amp=False)
    core = module("m1_frozen_probe", root / "core.py")
    adapter = module("m1_frozen_adapter", root / "adapter.py")
    config = json.loads((root / "config.json").read_bytes())
    sample = json.loads((root / "windows.json").read_bytes())
    windows = sample["windows"] if phase == "head" else sample["windows"][:1]
    check(windows[0]["side"] == "train", "wiring window must be a development-train window")
    data = root / "data/processed/sleepedf-full-v1.0/ND-028"
    files = {"X.npy", "sidecar.json", "channels.txt", "epoch_idx.npy", "contiguous_run.npy", "gap_before_seconds.npy"}
    check({p.name for p in (data / "records").iterdir()} == {w["recording"] for w in windows},
          "unexpected recording exposure")
    for w in windows:
        directory = data / "records" / w["recording"]
        check({p.name for p in directory.iterdir()} == files, "recording file whitelist")
        check(all(os.statvfs(p).f_flag & os.ST_RDONLY for p in directory.iterdir()), "writable input")
    core.STATE.update(root=str(root), args=SimpleNamespace(seed=0, device="cuda", state_mode="cached"),
                      checks=[], notes=[])
    core.step_load_model()
    model = core.STATE["model"]
    evidence["checkpoint_sha256"] = core.CKPT_SHA256
    evidence["release_inputs"] = PINS
    evidence["windows"] = [w["window_id"] for w in windows]
    wave_reads = []
    load = core.SegStore.load_units

    def bounded_load(store, recording, start, count):
        i = len(wave_reads)
        check(i < len(windows), "waveform reads exhausted")
        w = windows[i]
        check((recording, start, count) == (w["recording"], w["cache_row_start"], 20), "waveform bounds")
        wave_reads.append(w["window_id"])
        record("waveform_read", dict(window=w["window_id"], start=start, count=count))
        return load(store, recording, start, count)

    with patch.object(core.SegStore, "load_units", bounded_load):
        if phase == "head":
            counts = Counter()
            units_seen = []
            frontend = core._run_frontend

            def bounded_frontend(torch, model, units, device):
                i = len(units_seen)
                length = int(units.shape[0])
                check(i < len(HEAD_LENGTHS) and length == HEAD_LENGTHS[i], "physical frontend call budget")
                units_seen.append(length)
                record("frontend_admitted", dict(number=i+1, units=length))
                return frontend(torch, model, units, device)

            def admit(name, **detail):
                check(name in HEAD_CAPS and counts[name] < HEAD_CAPS[name], name + " budget exhausted")
                counts[name] += 1
                if name in ("backward", "optimizer_step"):
                    record(name + "_admitted", detail)

            with patch.object(core, "_run_frontend", bounded_frontend):
                evidence["target_checks"] = core.run_equivalence_checks(torch, model, "cuda")
                check(len(units_seen) == 8, "synthetic check count")
                features = adapter.extract_locked_windows(core, torch, np, model, "cuda", root, sample, admit, record)
                head_run = adapter.head_closed_loop(core, torch, np, model, "cuda", features, config, admit, record)
            check(counts == HEAD_CAPS and units_seen == HEAD_LENGTHS, "closed-loop budget mismatch")
            names = ["trunk.weight", "trunk.bias", "span", "out.weight", "out.bias"]
            head_path = out / "head-update8.pt"
            torch.save(dict(zip(names, [p.cpu() for p in head_run["head"].snapshot()])), head_path)
            saved = torch.load(head_path, map_location="cpu", weights_only=True)
            check(all(torch.equal(saved[n], p.detach().cpu()) for n,p in zip(names,head_run["head"].parameters())),
                  "head archive round-trip")
            evidence.update(operations=dict(counts), frontend_units=units_seen, optimizer_updates=counts["optimizer_step"],
                            head_sha256=hashlib.sha256(head_path.read_bytes()).hexdigest())
        else:
            wiring = module("m1_wiring_probe", root / "wiring_probe.py")
            evidence["wiring"] = wiring.run(core, torch, np, model, data, windows[0], record)
            evidence["optimizer_updates"] = 0
    check(wave_reads == evidence["windows"], "exactly one read per approved window required")
    torch.cuda.synchronize()
    evidence["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    evidence["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20


def main():
    phase, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    check(phase in ("head", "wiring"), "unknown phase")
    started = time.monotonic()
    evidence = dict(phase=phase, test_calls=0, automatic_retries=0, scientific_efficacy_evaluated=False)
    with (out / "events.jsonl").open("x", buffering=1) as log:
        def record(kind, data):
            log.write(json.dumps(dict(kind=kind, elapsed_seconds=round(time.monotonic()-started, 3), data=data),
                                 allow_nan=False) + "\n")
        try:
            trial(phase, root, out, evidence, record)
            evidence["status"] = "PASS"
        except BaseException:
            evidence.update(status="FAIL", error=traceback.format_exc())
            raise
        finally:
            evidence["elapsed_seconds"] = round(time.monotonic()-started, 3)
            with (out / "result.json").open("x") as handle:
                json.dump(evidence, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
