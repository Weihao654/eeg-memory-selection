"""Stage and settle the approved H3 and H4 runs on the isolated WSL account."""

import fcntl
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import run_trial as runtime
from acceptance import PINS, check


CAMPAIGN = Path("/var/lib/m1-screening-20261118-r2")
MANIFEST_HASH = "678692f6196c9b8c2755f5bcb85797f919a8a42a47cde8fbf4cea177089f8390"


def select(harness, project, phase):
    manifest = harness / "comparison-sampling-plan.json"
    check(runtime.sha(manifest) == MANIFEST_HASH, "sample manifest identity")
    plan = json.loads(manifest.read_bytes())
    sources = {}
    for key, source in plan["sources"].items():
        path = project / source["path"]
        check(runtime.sha(path) == source["sha256"], f"{key} identity")
        sources[key] = json.loads(path.read_bytes())
    windows = []
    h3, h4 = (plan[k] for k in ("h3", "h4_pilot"))
    allow = set(sources["reference"]["train_ids"])
    indexed = {w["index"]: w for w in sources["index"]["windows"]}
    for side, key in (("train", "train_windows"), ("val", "validation_windows")):
        pilot = set(h4["train_subjects" if side == "train" else "validation_subjects"])
        for item in h3[key]:
            w = indexed[item["index"]]
            check(w["index"] in allow and all(w[k] == v for k, v in item.items())
                  and (w["n_valid"], w["pad"], w["cross_gap"]) == (20, 0, False),
                  "window is not the frozen fold0 train window")
            if phase == "h3" or w["subject"] in pilot:
                windows.append(dict(w, side=side, pilot=w["subject"] in pilot))
    check(len(windows) == (56 if phase == "h3" else 8)
          and sum(w["pilot"] for w in windows) == 8, "window count")
    check(h4["write_ordinals"] == [60, 180] and h4["total_branch_evaluations"] == 160, "replay budget")
    return dict(manifest_sha256=MANIFEST_HASH, h3=h3, h4_pilot=h4, windows=windows)


def leaves_for(selection, phase):
    records = {Path("records") / w["recording"] for w in selection["windows"]}
    leaves = runtime.LEAVES if phase == "h3" else ("y.npy",)
    paths = sorted(rec / leaf for rec in records for leaf in leaves)
    return [Path("config.json"), *paths] if phase == "h3" else paths


def secure_regular(path):
    info = path.lstat()
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path.resolve(strict=True) == path


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def stage(phase, base):
    root = base / "release"
    root.mkdir(parents=True)
    shutil.copyfile(Path(__file__), base / "run_screening.py")
    shutil.copyfile(runtime.HARNESS / "run_trial.py", base / "run_trial.py")
    shutil.copyfile(runtime.HARNESS / "acceptance.py", base / "acceptance.py")
    project, harness = runtime.PROJECT, runtime.HARNESS
    selection = select(harness, project, phase)
    write(root / "selection.json", selection)
    files = {
        "screening.py": harness / "screening.py",
        "acceptance.py": harness / "acceptance.py",
        "core.py": project / "experiments/ND-052/probe_future_predictor_v2.py",
        "adapter.py": project / "experiments/ND-053/integration_adapter.py",
        "source/configs/pretrain/small.json": project / "source/configs/pretrain/small.json",
        runtime.CHECKPOINT: project / runtime.CHECKPOINT,
    }
    for f in (runtime.WORK / "eeg_fm").rglob("*.py"):
        files[str(Path("source") / f.relative_to(runtime.WORK))] = f
    if phase == "h4":
        prior = CAMPAIGN / "h3"
        receipt = json.loads((prior / "host-exit.json").read_bytes())
        check(receipt["status"] == "PASS", "H3 attempt did not pass")
        result = prior / "output/result.json"
        check(runtime.sha(result) == receipt["result_sha256"], "H3 result identity")
        cache = json.loads(result.read_bytes())["pilot_cache"]
        for window in selection["windows"]:
            name = f"frontend-{window['index']}.npy"
            source = prior / "output" / name
            check(secure_regular(source) and runtime.sha(source) == cache[name], "H3 frontend provenance")
            files[name] = source
    for name, source in files.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        dest.chmod(0o444)
    pins = {str(f.relative_to(root)): runtime.sha(f) for f in sorted(root.rglob("*")) if f.is_file()}
    for name in ("core.py", "adapter.py", "source/configs/pretrain/small.json"):
        check(pins[name] == PINS[name], f"{name} hash")
    check(pins[runtime.CHECKPOINT] == runtime.CHECKPOINT_HASH, "checkpoint hash")
    write(base / "release-pins.json", pins)
    for rel in leaves_for(selection, phase):
        orig = runtime.DATA / rel
        check(secure_regular(orig) and orig.stat().st_uid == 0 and not orig.stat().st_mode & 0o222,
              f"unsealed source leaf {rel}")
        target = root / runtime.REL_DATA / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(mode=0o444)
    identity = runtime.pwd.getpwnam(runtime.ACCOUNT)
    for name in ("scratch", "output"):
        path = base / name
        path.mkdir(mode=0o700)
        os.chown(path, identity.pw_uid, identity.pw_gid)


PROBE = """
import json, os, sys
from pathlib import Path
root, data, previous, scratch, out = map(Path, sys.argv[1:6])
assert os.getuid() != 0 and set(os.getgroups()) <= {os.getgid()}
assert not any(os.access(p, os.X_OK) for p in (previous, '/mnt/d', '/mnt/c', '/init', '/run/WSL'))
assert os.statvfs(root).f_flag & os.ST_RDONLY and os.access(scratch, os.W_OK) and os.access(out, os.W_OK)
files = [p for p in data.rglob('*') if p.is_file()]
assert all(os.statvfs(p).f_flag & os.ST_RDONLY and p.stat().st_size for p in files)
print(json.dumps({'uid':os.getuid(), 'leaves':sorted(str(p.relative_to(data)) for p in files)}))
"""


def launch(phase, base):
    root = base / "release"
    pins = json.loads((base / "release-pins.json").read_bytes())
    check(all(runtime.sha(root / name) == digest for name, digest in pins.items()), "release digest drift")
    selection = json.loads((root / "selection.json").read_bytes())
    leaves = leaves_for(selection, phase)
    args = dict(leaves=leaves, worker="screening.py", unit_prefix="m1-screening-", probe_source=PROBE)
    probe = subprocess.run(runtime.command(phase, base, True, **args), capture_output=True, text=True)
    check(probe.returncode == 0, probe.stdout + probe.stderr)
    observed = json.loads(probe.stdout)
    check(sorted(str(path) for path in leaves) == observed["leaves"], "mounted leaf whitelist")
    gpu = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid,process_name",
                          "--format=csv,noheader"], capture_output=True, text=True, check=True)
    units = subprocess.check_output(["systemctl", "list-units", "--type=service", "--state=running",
                                     "--no-pager", "--no-legend"], text=True)
    check(not gpu.stdout.strip() and not any("baseline" in s or "nd055" in s
          for s in units.splitlines()), "GPU or baseline busy")
    write(base / "claim.json", dict(phase=phase, attempt=1, automatic_retries=0, test_calls=0,
                                  mount_check=observed, gpu_compute_processes=[],
                                  release_pins_sha256=runtime.sha(base / "release-pins.json")))
    started = time.monotonic()
    with (base / "console.log").open("xb") as log:
        proc = subprocess.run(runtime.command(phase, base, False, **args), stdout=log, stderr=subprocess.STDOUT)
    result = base / "output/result.json"
    valid = result.exists() and secure_regular(result)
    passed = proc.returncode == 0 and valid and json.loads(result.read_bytes())["status"] == "PASS"
    host = dict(status="PASS" if passed else "FAIL", systemd_exit=proc.returncode,
                elapsed_seconds=time.monotonic()-started,
                result_sha256=runtime.sha(result) if valid else None)
    write(base / "host-exit.json", host)
    export = runtime.HARNESS / "evidence" / phase
    export.mkdir(exist_ok=False)
    for f in [base / n for n in ("host-exit.json", "claim.json", "release-pins.json", "console.log")]:
        shutil.copyfile(f, export / f.name)
    for f in [base / "output" / n for n in ("result.json", "events.jsonl")]:
        if f.exists() and secure_regular(f):
            shutil.copyfile(f, export / f.name)
    write(export / "sha256.json", {f.name: runtime.sha(f) for f in export.iterdir() if f.is_file()})
    print(json.dumps(host), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    phase, action = sys.argv[1:]
    check(os.getuid() == 0 and phase in ("h3", "h4") and action in ("stage", "run"), "invalid launch")
    CAMPAIGN.mkdir(exist_ok=True)
    base = CAMPAIGN / phase
    if action == "stage":
        stage(phase, base)
    else:
        check(Path(__file__).resolve() == base / "run_screening.py", "launch sealed supervisor")
        with (CAMPAIGN / "gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise SystemExit(launch(phase, base))
