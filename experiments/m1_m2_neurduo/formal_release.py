"""Prepare the approved fresh M1-2 epoch using the protected ND-055 broker."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


BASE = Path("/var/lib/nd055-vss-20261118-r1")
RELEASE = BASE/"release-m1-2-fold0-e01"
STATE = BASE/"control-m1-2-fold0-e01"
REQUEST = "m1-2-fold0-e01-20261118-01"
WORK = Path("/mnt/d/EEG/code/m1_memory_development")
EXP = WORK/"experiments/m1"
SMOKE = Path("/var/lib/m1-training-smoke-20261118-r1")
DRAFT = EXP/"formal-epoch1-draft"
WORKER = "experiments/ND-039/worker.py"
BROKER = "experiments/ND-055/release_broker.py"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")
    path.chmod(0o444)


def replace(source, old, new):
    check(source.count(old) == 1, "Historical template anchor drift")
    return source.replace(old, new)


def stage():
    old = BASE/"release-r3-v2"
    old_state = BASE/"control-r3"
    old_pins = old/"review-release-pins.json"
    check(sha(old_pins) == "8db6da638e93b9372beda45916fa370b3feaf4515f27be068cb5b8b953cf81bc",
          "Historical review pins drift")
    check(sha(old_state/"r3_unit.sh") == "70df1df01634894588253321ae1172f4431d95f06fa779f7c24d301e5c30558c",
          "Historical isolation unit drift")
    for name, meta in read(old_pins)["files"].items():
        path = old/name
        check(path.resolve() == path and path.stat().st_size == meta["bytes"] and sha(path) == meta["sha256"],
              f"Historical release drift: {name}")
    draft = read(DRAFT/"review-index.json")
    config = read(DRAFT/"training-config.json")
    for path, wanted in draft["source_sha256"].items():
        local = WORK.parent/path.replace("\\","/")
        check(sha(local) == wanted, f"M1 draft drift: {local}")
    check(config["execution_authorized"] is False and
          (config["fold"], config["init_seed"], config["max_epochs"], config["max_updates"],
           config["val_windows"], config["test_calls"]) == (0,0,1,869,778,0), "User scope mismatch")
    smoke_result = SMOKE/"output/result.json"
    smoke_calibration = SMOKE/"output/m1-calibration.json"
    smoke = read(smoke_result)
    check(read(SMOKE/"host-exit.json")["status"] == smoke["status"] == "PASS"
          and smoke["optimizer_updates"] == 1 and smoke["test_calls"] == smoke["validation_calls"] == 0
          and smoke["shared_parameter_sha256"] == draft["shared_step0_sha256"]
          and sha(smoke_calibration) == smoke["calibration_sha256"] == config["m1_calibration_sha256"]
          and sha(smoke_result) == sha(EXP/"evidence/training-smoke/result.json"), "Smoke provenance")
    smoke_pins = read(SMOKE/"release-pins.json")
    inputs = ("source/eeg_fm/", "source/configs/pretrain/", "experiments/ND-029/")
    check(not RELEASE.exists() and not STATE.exists(), "Use a new release and state directory")
    (STATE/"claims").mkdir(mode=0o700, parents=True)
    STATE.chmod(0o711)
    (STATE/"runs").mkdir(mode=0o711)
    shutil.copytree(old, RELEASE)
    for name, pin in smoke_pins.items():
        if name.startswith(inputs):
            src = SMOKE/"release"/name
            check(sha(src) == pin, f"Smoked source drift: {name}")
            dest = RELEASE/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    check(sha(RELEASE/"source/configs/pretrain/small.json") == smoke_pins["source/configs/pretrain/small.json"],
          "Fresh model config drift")
    copies = {
        WORKER: DRAFT/"worker.py",
        "experiments/ND-039/training_objective.py": EXP/"training_objective.py",
        "input/ND-029/m1-training-config.json": DRAFT/"training-config.json",
        "input/ND-029/m1-calibration.json": smoke_calibration,
        "identity/m1-smoke.json": smoke_result,
        "identity/m1-smoke-pins.json": SMOKE/"release-pins.json",
    }
    for name, src in copies.items():
        shutil.copyfile(src, RELEASE/name)
    broker = RELEASE/BROKER
    source = broker.read_text()
    source = replace(source, 'config = json_file(REF / "training-config.json")',
                     'config = json_file(REF / "m1-training-config.json")')
    start = source.index('    if phase == "epoch":\n        prior_id')
    end = source.index('    runs = protected(state / "runs"', start)
    source = source[:start]+'''    require(phase == "epoch" and authority["scope"] == {
        "fold": 0, "init_seed": 0, "completed_epochs": 1, "optimizer_steps": 869,
        "validation_calls": 1, "validation_windows": 778, "test_calls": 0,
        "automatic_retries": 0
    }, "Unexpected M1-2 user scope")
    prior = protected(IDENTITY / "m1-smoke.json")
    require(file_sha(prior) == authority["prior_smoke_receipt_sha256"], "M1-2 smoke receipt drift")
    previous = json_file(prior)
    calibration = file_sha(protected(REF / "m1-calibration.json"))
    require(previous["status"] == "PASS" and previous["optimizer_updates"] == 1
            and previous["validation_calls"] == previous["test_calls"] == 0
            and previous["shared_parameter_sha256"] == identity["initial_parameter_sha256"]
            and previous["calibration_sha256"] == calibration == config["m1_calibration_sha256"],
            "M1-2 epoch needs its validated diagnostic and calibration")
    prior_sources = json_file(protected(IDENTITY / "m1-smoke-pins.json"))
    require(all(file_sha(ROOT/name) == pin for name, pin in prior_sources.items()
                if name.startswith(("source/", "experiments/ND-029/")))
            and file_sha(WORKER.with_name("training_objective.py")) == prior_sources["training_objective.py"],
            "M1-2 source differs from single-step diagnostic")
'''+source[end:]
    source = replace(source, 'config.update(task_id="ND-055",', 'config.update(task_id="M1-2",')
    compile(source, str(broker), "exec")
    broker.write_text(source)
    manifest = RELEASE/"review-release-pins.json"
    manifest.unlink()
    pins = {}
    for f in sorted(RELEASE.rglob("*")):
        if f.is_file():
            check(not f.is_symlink(), f"Unexpected link {f}")
            f.chmod(0o444)
            pins[str(f.relative_to(RELEASE))] = {"bytes": f.stat().st_size, "sha256": sha(f)}
    write(manifest, {"files": pins})
    unit = (old_state/"r3_unit.sh").read_text()
    unit = replace(unit, "release=$base/release-r3-v2", f"release={RELEASE}")
    unit = replace(unit, "state=$base/control-r3", f"state={STATE}")
    unit = replace(unit, "--unit=nd055-r3-staged-check", "--unit=m1-2-e01-staged-check")
    unit = replace(unit, "--unit=nd055-r3-production", "--unit=m1-2-e01-production")
    (STATE/"r3_unit.sh").write_text(unit)
    (STATE/"r3_unit.sh").chmod(0o444)
    (STATE/"expected-release.sha256").write_text(sha(manifest)+"\n")
    (STATE/"expected-release.sha256").chmod(0o444)
    shutil.copyfile(Path(__file__), STATE/"formal_release.py")
    (STATE/"formal_release.py").chmod(0o444)
    print(json.dumps(dict(files=len(pins), release=sha(manifest), unit=sha(STATE/"r3_unit.sh"))),flush=True)


def preflight():
    proc = subprocess.run(["/bin/bash", str(STATE/"r3_unit.sh"), "--check"], capture_output=True, text=True)
    check(proc.returncode == 0, proc.stdout+proc.stderr)
    receipt = json.loads(proc.stdout)
    check(receipt["status"] == "PASS" and receipt["gpu_updates"] == 0, "Preflight did not pass")
    write(STATE/"preflight.json", receipt)
    print(json.dumps(receipt), flush=True)


def start():
    p = read(STATE/"preflight.json")
    check(p["release_sha256"] == sha(RELEASE/"review-release-pins.json")
          and p["unit_sha256"] == sha(STATE/"r3_unit.sh"), "Release changed after preflight")
    processes = subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi","--query-compute-apps=pid,process_name",
                                          "--format=csv,noheader"], text=True)
    check(not processes.strip(), "GPU is already running a compute workload")
    now = datetime.now(timezone.utc)
    authority = dict(status="APPROVED_ND055_RELEASE", request_id=REQUEST, phase="epoch",
        state_root=str(STATE), approved_at=now.isoformat(), expires_utc=(now+timedelta(hours=2)).isoformat(),
        recorded_confirmation="批准 M1-2 按草案跑首个完整 epoch，fresh fold0、seed 0，869 次更新、一次 778 窗验证，test_calls=0。",
        scope=dict(fold=0,init_seed=0,completed_epochs=1,optimizer_steps=869,
                   validation_calls=1,validation_windows=778,test_calls=0,automatic_retries=0),
        supervisor_seconds=5700, worker_seconds=5400, verify_seconds=180, save_reserve_seconds=120,
        minimum_free_bytes=1073741824, runner_uid=999, runner_gid=986, platform=p["platform"],
        unit_sha256=p["unit_sha256"], release_pins_sha256=p["release_sha256"],
        prior_smoke_receipt_sha256=sha(RELEASE/"identity/m1-smoke.json"),
        runtime_pins_sha256=sha(RELEASE/"identity/runtime-pins.json"),
        split_signoff_sha256=sha(RELEASE/"identity/split-approval.json"),
        manifest_sha256=sha(RELEASE/"identity/dataset-manifest.json"),
        initial_parameter_sha256=read(RELEASE/"identity/m1-smoke.json")["shared_parameter_sha256"])
    write(RELEASE/"release-authority.json", authority)
    subprocess.run(["/bin/bash", str(STATE/"r3_unit.sh"), "--launch"], check=True)


def observe():
    base = STATE/"claims"/REQUEST
    run = STATE/"runs"/REQUEST/"fold0"
    if (base/"final.json").exists():
        print(json.dumps(read(base/"final.json")),flush=True)
    elif (run/"progress.json").exists():
        print(json.dumps(read(run/"progress.json")),flush=True)
    else:
        print(json.dumps({"claim_exists": (base/"claim.json").exists(),
                          "data_verified": (run/"target-verification.json").exists()}),flush=True)


def export():
    claim = STATE/"claims"/REQUEST
    final = read(claim/"final.json")
    run = Path(final["run_dir"])/"fold0"
    check(run == STATE/"runs"/REQUEST/"fold0", "Unexpected run root")
    dest = EXP/"evidence/formal-epoch1"
    dest.mkdir(exist_ok=False)
    artifacts = [claim/n for n in ("final.json","claim.json","child.json","worker.log","verified-worker-window.json")]
    artifacts += [STATE/"preflight.json", RELEASE/"release-authority.json", RELEASE/"review-release-pins.json"]
    names=("config.json","summary.json","progress.json","model-identity.json","initial-parameters.json",
           "source-reference.json","updates.jsonl","target-verification.json","val-source-map.json",
           "metrics-e01.json","val-e01.npz","order-e01.npy","best.json","latest.json","history.json",
           "selection-chain.json","failure-or-stop.json","failure-save-error.json")
    artifacts += [run/n for n in names]
    for f in artifacts:
        if f.exists():
            meta=f.lstat()
            check(stat.S_ISREG(meta.st_mode) and meta.st_nlink==1 and f.resolve()==f, f"Invalid artifact {f}")
            shutil.copyfile(f,dest/f.name)
    write(dest/"sha256.json",{f.name:sha(f) for f in dest.iterdir()})


if __name__=="__main__":
    check(os.geteuid()==0 and len(sys.argv)==2, "Protected supervisor required")
    action=sys.argv[1]
    if action=="stage":
        stage()
    else:
        check(Path(__file__).resolve()==STATE/"formal_release.py","Use the protected supervisor copy")
        {"check":preflight,"start":start,"observe":observe,"export":export}[action]()
