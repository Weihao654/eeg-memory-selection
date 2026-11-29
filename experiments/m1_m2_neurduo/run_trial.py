"""WSL supervisor for the two individually approved M1 engineering trials."""

import datetime
import hashlib
import json
import os
import pwd
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path


WORK = Path("/mnt/d/EEG/code/m1_memory_development")
PROJECT = WORK.parent / "neurduo_reproduction"
HARNESS = WORK / "experiments/m1"
CAMPAIGN = Path("/var/lib/m1-minimal-20261118-r1")
PRIOR = Path("/var/lib/nd055-vss-20261118-r1")
DATA = PRIOR / "input/ND-028"
REL_DATA = Path("data/processed/sleepedf-full-v1.0/ND-028")
VENV = "/home/weihao_chen/neurduo_reproduction/environments/nd001-py310-cu121"
PYTREE = "/home/weihao_chen/neurduo_reproduction/python/cpython-3.10.19-linux-x86_64-gnu"
ACCOUNT = "nd055-runner-r3"
LEAVES = ("X.npy", "epoch_idx.npy", "contiguous_run.npy", "gap_before_seconds.npy", "sidecar.json", "channels.txt")
CHECKPOINT = "results/ND-036/best.pt"
CHECKPOINT_HASH = "dfc856bed0f7d63fcc0af94b5b8d8d6cf45d97b83725cb6424511a1eebdcaa31"
WINDOWS_HASH = "eff6a3cc4fc0357e2e21de763cbee4b07dd53c019bd6910e821757083f83caf3"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def inputs(phase, root):
    sample = root / "windows.json"
    if sha(sample) != WINDOWS_HASH:
        raise ValueError("window whitelist digest mismatch")
    windows = json.loads(sample.read_bytes())["windows"]
    selected = windows if phase == "head" else windows[:1]
    return [Path("config.json")] + [Path("records") / w["recording"] / leaf for w in selected for leaf in LEAVES]


def prepare(phase, base):
    base.mkdir(mode=0o755)
    root = base / "release"
    root.mkdir()
    hist = PROJECT / "experiments"
    prep = PROJECT / "results/ND-053/preparation"
    files = {
        "acceptance.py": HARNESS / "acceptance.py",
        "core.py": hist / "ND-052/probe_future_predictor_v2.py",
        "adapter.py": hist / "ND-053/integration_adapter.py",
        "config.json": hist / "ND-053/config-proposal.json",
        "windows.json": prep / "sample-windows.json",
        "split.json": prep / "probe-split.json",
        "source/configs/pretrain/small.json": PROJECT / "source/configs/pretrain/small.json",
        CHECKPOINT: PROJECT / CHECKPOINT,
    }
    source = PROJECT / "source" if phase == "head" else WORK
    if phase == "wiring":
        files["wiring_probe.py"] = HARNESS / "wiring_probe.py"
    for f in (source / "eeg_fm").rglob("*.py"):
        files[str(Path("source") / f.relative_to(source))] = f
    pins = {}
    for name, origin in files.items():
        target = root / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(origin, target)
        target.chmod(0o444)
        pins[name] = sha(target)
    if pins[CHECKPOINT] != CHECKPOINT_HASH:
        raise ValueError("checkpoint digest mismatch")
    (base / "release-pins.json").write_text(json.dumps(pins, indent=2))
    shutil.copyfile(Path(__file__), base / "supervisor.py")
    (base / "supervisor.py").chmod(0o444)
    for rel in inputs(phase, root):
        orig = DATA / rel
        if orig.resolve(strict=True) != orig or orig.stat().st_uid or orig.stat().st_mode & 0o222:
            raise ValueError(f"unsealed input: {rel}")
        target = root / REL_DATA / rel
        target.parent.mkdir(exist_ok=True, parents=True)
        target.touch(mode=0o444)
    identity = pwd.getpwnam(ACCOUNT)
    for name in ("scratch", "output"):
        dst = base / name
        dst.mkdir(mode=0o700)
        os.chown(dst, identity.pw_uid, identity.pw_gid)


def command(phase, base, probe, *, leaves=None, worker="acceptance.py",
            unit_prefix="m1-minimal-", probe_source=None):
    root = base / "release"
    scratch = base / "scratch"
    output = base / "output"
    mounts = [str(root), f"{PRIOR}/runtime-r3/venv:{VENV}", f"{PRIOR}/runtime-r3/python:{PYTREE}"]
    for rel in inputs(phase, root) if leaves is None else leaves:
        mounts.append(f"{DATA / rel}:{root / REL_DATA / rel}")
    properties = [
        "User=" + ACCOUNT, "Group=" + ACCOUNT, "CapabilityBoundingSet=", "NoNewPrivileges=yes",
        "PrivateNetwork=yes", "ProtectProc=invisible", "ProtectHome=tmpfs", "ProtectSystem=strict",
        "PrivateTmp=yes", "RestrictNamespaces=yes", "InaccessiblePaths=/mnt /init -/run/WSL " + str(PRIOR),
        "BindReadOnlyPaths=" + " ".join(mounts), f"NoExecPaths={root} {output}",
        f"ReadWritePaths={scratch} {output}", "KillMode=control-group", "RuntimeMaxSec=900",
        "TimeoutStopSec=1s", "KillSignal=SIGKILL", "Restart=no", "UnsetEnvironment=WSL_INTEROP WSLENV",
    ]
    args = ["systemd-run", "--wait", "--pipe", "--collect", "--quiet",
            "--unit=" + unit_prefix + phase + ("-check" if probe else "-trial")]
    for item in properties:
        args.extend(["-p", item])
    for key, val in dict(HOME=scratch, TMPDIR=scratch, TRITON_CACHE_DIR=scratch/"triton",
                         XDG_CACHE_HOME=scratch/"cache", LD_LIBRARY_PATH="/usr/lib/wsl/lib",
                         TRITON_LIBCUDA_PATH="/usr/lib/wsl/lib", CUDA_VISIBLE_DEVICES="0",
                         CUBLAS_WORKSPACE_CONFIG=":4096:8", LANG="C.UTF-8").items():
        args.append(f"--setenv={key}={val}")
    args.extend([VENV + "/bin/python", "-I", "-B", "-u"])
    if probe:
        # Metadata only. Check mounts before consuming an attempt or reading EEG.
        script = """
import json, os, sys
from pathlib import Path
root, data, previous, scratch, out = map(Path, sys.argv[1:6])
assert os.getuid() != 0 and set(os.getgroups()) <= {os.getgid()}
assert not any(os.access(p, os.X_OK) for p in (previous, '/mnt/d', '/mnt/c', '/init', '/run/WSL'))
assert os.statvfs(root).f_flag & os.ST_RDONLY and os.access(scratch, os.W_OK) and os.access(out, os.W_OK)
files = list(data.rglob('*'))
inputs = [p for p in files if p.is_file()]
assert all(os.statvfs(p).f_flag & os.ST_RDONLY and p.stat().st_size for p in inputs)
assert not any(p.name == 'y.npy' for p in files)
print(json.dumps({'uid':os.getuid(),'input_files':len(inputs),'data_read_only':True,'test_files':0}))
"""
        args.extend(["-c", probe_source or script, str(root), str(root / REL_DATA), str(PRIOR), str(scratch), str(output)])
    else:
        args.extend([str(root / worker), phase, str(root), str(output)])
    return args


def launch(phase, base):
    root = base / "release"
    if (base / "claim.json").exists():
        raise RuntimeError("approved single attempt already claimed")
    pins = json.loads((base / "release-pins.json").read_bytes())
    if any(sha(root / name) != digest for name, digest in pins.items()):
        raise ValueError("release changed after staging")
    probe = subprocess.run(command(phase, base, True), capture_output=True, text=True)
    if probe.returncode:
        raise RuntimeError("preclaim mount check failed: " + probe.stdout + probe.stderr)
    claim = dict(phase=phase, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), max_seconds=900,
                 attempts=1, automatic_retries=0, test_calls=0, mount_check=json.loads(probe.stdout),
                 supervisor_sha256=sha(base/"supervisor.py"), release_manifest_sha256=sha(base/"release-pins.json"))
    with (base / "claim.json").open("x") as f:
        json.dump(claim, f, indent=2)
    started = time.monotonic()
    with (base/"console.log").open("xb") as log:
        proc = subprocess.run(command(phase, base, False), stdout=log, stderr=subprocess.STDOUT)
    output = base / "output"
    result = output / "result.json"
    def regular(path):
        return path.exists() and stat.S_ISREG(path.lstat().st_mode) and path.stat().st_nlink == 1
    actual = json.loads(result.read_bytes()) if regular(result) else {}
    host = dict(status="PASS" if proc.returncode == 0 and actual.get("status") == "PASS" else "FAIL",
                systemd_exit=proc.returncode, elapsed_seconds=round(time.monotonic()-started, 3), attempt=1)
    (base / "host-exit.json").write_text(json.dumps(host, indent=2))
    export = HARNESS / "evidence" / phase
    export.mkdir(exist_ok=False, parents=True)
    artifacts = [base / n for n in ("host-exit.json","claim.json","release-pins.json","console.log")]
    artifacts += [output / n for n in ("events.jsonl","result.json","head-update8.pt") if regular(output / n)]
    for f in artifacts:
        shutil.copyfile(f, export / f.name)
    (export / "sha256.json").write_text(json.dumps({f.name:sha(f) for f in artifacts}, indent=2))
    print(json.dumps(host), flush=True)
    return 0 if host["status"] == "PASS" else 1


if __name__ == "__main__":
    phase, action = sys.argv[1:]
    if os.getuid() != 0 or phase not in ("head","wiring") or action not in ("stage","check","run"):
        raise SystemExit(64)
    CAMPAIGN.mkdir(mode=0o755, exist_ok=True)
    base = CAMPAIGN / phase
    if action == "stage":
        prepare(phase, base)
    elif action == "check":
        raise SystemExit(subprocess.run(command(phase, base, True)).returncode)
    else:
        if Path(__file__).resolve() != base / "supervisor.py":
            raise RuntimeError("launch the sealed copy")
        raise SystemExit(launch(phase, base))
