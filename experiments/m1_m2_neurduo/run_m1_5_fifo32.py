"""Stage, preflight, launch, and settle M1-5 (FIFO32, head_base_lr=2.0e-4) on fold1 seed 1."""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fresh_seed1_e05 as fresh
import run_fold1_paired as fold1
from formal_release import BASE, BROKER, EXP, WORKER, check, read, replace, sha, write
from wandb_supervised import metrics_from_run


BASE_FIFO8_RELEASE = fold1.ARMS["fifo8"]["release"]
BASE_FIFO8_STATE = fold1.ARMS["fifo8"]["state"]
BASE_FIFO8_UNIT = fold1.ARMS["fifo8"]["unit"]
BASE_FIFO8_VIEW = fold1.ARMS["fifo8"]["view"]
BASE_FIFO8_REQUEST = fold1.ARMS["fifo8"]["request"]

SMALL_CFG = "source/configs/pretrain/small.json"
CONFIG = fold1.CONFIG
HEAD_LR = fold1.HEAD_LR
INIT_SHA = fold1.INIT_SHA
MEMORY_BANK_SIZE = 32

WORKER_SECONDS = fold1.WORKER_SECONDS
VERIFY_SECONDS = fold1.VERIFY_SECONDS
SUPERVISOR_SECONDS = fold1.SUPERVISOR_SECONDS
FOLD1_SCOPE = fold1.FOLD1_SCOPE

SPEC = dict(
    release=BASE / "release-m1-5-fold1-seed1-fifo32-headlr2e4-e05-r1",
    state=BASE / "control-m1-5-fold1-seed1-fifo32-headlr2e4-e05-r1",
    request="m1-5-fold1-fresh-seed1-fifo32-headlr2e4-e05-r1",
    dest=EXP / "evidence/formal-fold1-seed1-fifo32-headlr2e4-epoch5-r1",
    unit="m1-5-fold1-s1-fifo32-hlr-r1",
    view="/var/lib/neurduo-m1-5-fold1-s1-fifo32-hlr-live",
    task_id="M1-5-FIFO32-FOLD1",
)


def configure():
    run_dir = SPEC["state"] / "runs" / SPEC["request"] / "fold1"
    claim_dir = SPEC["state"] / "claims" / SPEC["request"]
    fresh.RELEASE, fresh.STATE, fresh.REQUEST, fresh.DEST = (
        SPEC["release"], SPEC["state"], SPEC["request"], SPEC["dest"]
    )
    fresh.RUN, fresh.CLAIM, fresh.UNIT = run_dir, claim_dir, SPEC["unit"]
    fresh.SUPERVISOR_SECONDS, fresh.WORKER_SECONDS, fresh.VERIFY_SECONDS = (
        SUPERVISOR_SECONDS, WORKER_SECONDS, VERIFY_SECONDS
    )
    fresh.formal.RELEASE, fresh.formal.STATE, fresh.formal.REQUEST = (
        SPEC["release"], SPEC["state"], SPEC["request"]
    )
    return run_dir, claim_dir


def stage():
    release, state, dest, view = SPEC["release"], SPEC["state"], SPEC["dest"], SPEC["view"]
    check(not any(p.exists() for p in (release, state, dest, Path(view))),
          "Use fresh M1-5 FIFO32 output paths")

    pins_path = BASE_FIFO8_RELEASE / "review-release-pins.json"
    pins = read(pins_path)["files"]
    for name, expected in pins.items():
        path = BASE_FIFO8_RELEASE / name
        fresh.safe_file(path)
        check(path.stat().st_size == expected["bytes"] and sha(path) == expected["sha256"],
              f"Base FIFO8 release drift: {name}")

    small_cfg = read(BASE_FIFO8_RELEASE / SMALL_CFG)
    check(small_cfg["model"]["memory_bank_size"] == 8, "Expected base small.json memory_bank_size == 8")
    small_cfg["model"]["memory_bank_size"] = MEMORY_BANK_SIZE

    config = read(BASE_FIFO8_RELEASE / CONFIG)
    config["memory_bank_size"] = MEMORY_BANK_SIZE

    worker_src = (BASE_FIFO8_RELEASE / WORKER).read_text()
    worker_src = replace(
        worker_src,
        " assert len(trainer.optimizer.param_groups)==2 and [g['initial_lr'] for g in trainer.optimizer.param_groups]==[CFG['backbone_base_lr'],CFG['head_base_lr']]",
        " assert len(trainer.optimizer.param_groups)==2 and [g['initial_lr'] for g in trainer.optimizer.param_groups]==[CFG['backbone_base_lr'],CFG['head_base_lr']] and params.model_config.memory_bank_size==32 and model.base.cfg.memory_bank_size==32\n print('[m1-5] memory_bank_size=32 verified', flush=True)",
    )
    compile(worker_src, WORKER, "exec")

    broker_src = (BASE_FIFO8_RELEASE / BROKER).read_text()
    broker_src = replace(broker_src, "config.update(task_id='M1-1-FOLD1',", f"config.update(task_id={SPEC['task_id']!r},")
    broker_src = replace(
        broker_src,
        f'and config["head_base_lr"] == authority["head_base_lr"] == {HEAD_LR!r},',
        f'and config["head_base_lr"] == authority["head_base_lr"] == {HEAD_LR!r}\n            and config["memory_bank_size"] == authority["memory_bank_size"] == {MEMORY_BANK_SIZE!r},',
    )
    compile(broker_src, BROKER, "exec")

    profile = (BASE_FIFO8_STATE / "r3_unit.sh").read_text()
    for before, after in (
        (str(BASE_FIFO8_RELEASE), str(release)),
        (str(BASE_FIFO8_STATE), str(state)),
        (f"--unit={BASE_FIFO8_UNIT}-staged-check", f"--unit={SPEC['unit']}-staged-check"),
        (f"--unit={BASE_FIFO8_UNIT}-production", f"--unit={SPEC['unit']}-production"),
    ):
        profile = replace(profile, before, after)

    live = (BASE_FIFO8_STATE / "live_wandb_fold1_fifo8.py").read_text()
    for before, after in (
        (BASE_FIFO8_VIEW, view),
        (str(BASE_FIFO8_STATE), str(state)),
        (BASE_FIFO8_REQUEST, SPEC["request"]),
        (f"--unit={BASE_FIFO8_UNIT}-live-wandb", f"--unit={SPEC['unit']}-live-wandb"),
        (f"--unit={BASE_FIFO8_UNIT}-live-feed", f"--unit={SPEC['unit']}-live-feed"),
    ):
        live = replace(live, before, after)
    compile(live, "live_wandb_m1_5_fifo32.py", "exec")

    (state / "claims").mkdir(mode=0o700, parents=True)
    state.chmod(0o711)
    (state / "runs").mkdir(mode=0o711)
    shutil.copytree(BASE_FIFO8_RELEASE, release,
                    ignore=shutil.ignore_patterns(pins_path.name, "release-authority.json"))
    (release / SMALL_CFG).unlink()
    write(release / SMALL_CFG, small_cfg)
    (release / CONFIG).unlink()
    write(release / CONFIG, config)
    (release / WORKER).write_text(worker_src)
    (release / BROKER).write_text(broker_src)

    new_pins = {}
    for path in sorted(release.rglob("*")):
        check(not path.is_symlink(), f"Unexpected link: {path}")
        if path.is_file():
            path.chmod(0o444)
            new_pins[path.relative_to(release).as_posix()] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    manifest = release / pins_path.name
    write(manifest, {"files": new_pins})

    (state / "r3_unit.sh").write_text(profile)
    (state / "expected-release.sha256").write_text(sha(manifest) + "\n")
    (state / "live_wandb_m1_5_fifo32.py").write_text(live)
    for src in (Path(__file__), EXP / "run_fold1_paired.py", EXP / "run_head_lr_ablation.py",
                BASE_FIFO8_STATE / "fresh_seed1_e05.py", BASE_FIFO8_STATE / "formal_release.py",
                EXP / "wandb_supervised.py"):
        shutil.copyfile(src, state / src.name)
    for path in state.iterdir():
        if path.is_file():
            path.chmod(0o444)
    print(f"Staged M1-5 FIFO32 fold1 seed 1 (memory_bank_size={MEMORY_BANK_SIZE}, head_base_lr={HEAD_LR}, steps=4325)", flush=True)


def check_wandb():
    configure()
    state = SPEC["state"]
    synthetic = state / "wandb-fixture-fifo32"
    synthetic.mkdir()
    (synthetic / "updates.jsonl").write_text("".join(json.dumps(dict(
        global_step=s, finite=True, weighted_loss=2 / s, used_lr=[s * 1e-6, s * 2e-6]
    )) + "\n" for s in (1, 2)))
    write(synthetic / "metrics-e01.json", dict(
        epoch=1, global_step=2, validation="COMPLETE", macro_f1=0.43, val_kappa=0.35, accuracy=0.67
    ))
    receipt, _ = fresh.log_offline(state / "wandb-preflight-fifo32", metrics_from_run(synthetic, 1, 2))
    check((receipt["steps"], receipt["validation_points"]) == (2, 1), "Synthetic W&B scope differs")
    write(state / "wandb-preflight.json", receipt)
    print(json.dumps(receipt), flush=True)


def start():
    configure()
    release, state = SPEC["release"], SPEC["state"]
    preflight, wb = (read(state / n) for n in ("preflight.json", "wandb-preflight.json"))
    check(preflight["status"] == wb["status"] == "PASS"
          and preflight["release_sha256"] == sha(release / "review-release-pins.json")
          and preflight["unit_sha256"] == sha(state / "r3_unit.sh"), "Preflight mismatch")
    gpu = subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid,process_name",
                                   "--format=csv,noheader"], text=True)
    check(not gpu.strip(), "GPU compute job is already active")
    now = datetime.now(timezone.utc)
    prior = read(BASE_FIFO8_RELEASE / "release-authority.json")
    authority = dict(
        prior,
        request_id=SPEC["request"],
        state_root=str(state),
        scope=FOLD1_SCOPE,
        split_signoff_sha256=sha(release / "identity/split-approval.json"),
        initial_parameter_sha256=INIT_SHA,
        approved_at=now.isoformat(),
        expires_utc=(now + timedelta(seconds=SUPERVISOR_SECONDS + 300)).isoformat(),
        supervisor_seconds=SUPERVISOR_SECONDS,
        worker_seconds=WORKER_SECONDS,
        verify_seconds=VERIFY_SECONDS,
        recorded_confirmation=(
            "批准 M1-5 FIFO32 fold1 seed 1 受控验证（memory_bank_size=32, head_base_lr=2.0e-4, 纯分期监督, 5 轮 / 4,325 步, 每轮验证 670 窗, test_calls=0, W&B 离线记录）。"
        ),
        unit_sha256=preflight["unit_sha256"],
        platform=preflight["platform"],
        release_pins_sha256=preflight["release_sha256"],
        head_base_lr=HEAD_LR,
        memory_bank_size=MEMORY_BANK_SIZE,
        wandb_preflight_sha256=sha(state / "wandb-preflight.json"),
    )
    write(release / "release-authority.json", authority)
    subprocess.run(["/usr/bin/systemd-run", "--quiet", f"--unit={SPEC['unit']}-supervisor",
                    "/usr/bin/python3", "-B", str(state / Path(__file__).name), "supervise"], check=True)


def supervise():
    run_dir, claim_dir = configure()
    state = SPEC["state"]
    proc = subprocess.run(["/bin/bash", str(state / "r3_unit.sh"), "--launch"])
    if proc.returncode == 0 and read(claim_dir / "final.json")["status"] == "PASS":
        try:
            check(not (run_dir / "wandb").exists(), "W&B output path already exists")
            receipt, log = fresh.log_offline(state / "wandb-recorded", metrics_from_run(run_dir, 5, 865))
            target = run_dir / receipt["file"]
            target.parent.mkdir(parents=True)
            shutil.copyfile(log, target)
            target.chmod(0o444)
            check(sha(target) == receipt["sha256"], "W&B publication digest differs")
            write(state / "wandb-final.json", receipt)
        except Exception as exc:
            write(state / "wandb-final.json", dict(status="FAIL", error=str(exc)))
    fresh.export()
    if proc.returncode:
        raise SystemExit(proc.returncode)


def run():
    import time

    run_dir, claim_dir = configure()
    start()
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and not (run_dir / "config.json").exists() and not (claim_dir / "final.json").exists():
        time.sleep(2)
    if (run_dir / "config.json").exists() and not (claim_dir / "final.json").exists():
        live = subprocess.run(["/usr/bin/python3", "-B", str(SPEC["state"] / "live_wandb_m1_5_fifo32.py"), "launch"])
        print(f"W&B live-view (fifo32) launch exit {live.returncode}", flush=True)
    fresh.monitor()


if __name__ == "__main__":
    check(os.geteuid() == 0 and len(sys.argv) == 2, "Usage: <stage|check|check-wandb|run|supervise|monitor>")
    action = sys.argv[1]
    if action == "stage":
        stage()
    else:
        configure()
        check(Path(__file__).resolve() == SPEC["state"] / Path(__file__).name, "Use the protected supervisor copy")
        {
            "check": lambda: fresh.formal.preflight(),
            "check-wandb": check_wandb,
            "run": run,
            "supervise": supervise,
            "monitor": lambda: fresh.monitor(),
        }[action]()
