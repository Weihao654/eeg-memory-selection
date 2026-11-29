"""Stage, preflight, launch, and settle paired fold0 seed 1 FIFO8 vs FIFO16 (head_base_lr=2.0e-4)."""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fresh_seed1_e05 as fresh
import run_fold1_paired as fold1
import run_head_lr_ablation as seed1_ablation
from formal_release import BASE, BROKER, EXP, WORKER, check, read, replace, sha, write
from wandb_supervised import metrics_from_run


CONTROL_RELEASE = seed1_ablation.RELEASE
CONTROL_STATE = seed1_ablation.STATE
SMALL_CFG = "source/configs/pretrain/small.json"
CONFIG = "input/ND-029/m1-training-config.json"
HEAD_LR = seed1_ablation.HEAD_LR
INIT_SHA = fresh.INIT_SHA

WORKER_SECONDS = 21600
VERIFY_SECONDS = 180
SUPERVISOR_SECONDS = 22020
FOLD0_SCOPE = fresh.SCOPE

ARMS = {
    "fifo8": dict(
        release=BASE / "release-m1-1-fold0-seed1-fifo8-headlr2e4-e05-r1",
        state=BASE / "control-m1-1-fold0-seed1-fifo8-headlr2e4-e05-r1",
        request="m1-1-fold0-fresh-seed1-fifo8-headlr2e4-e05-r1",
        dest=EXP / "evidence/formal-fold0-seed1-fifo8-headlr2e4-epoch5-r1",
        unit="m1-1-fold0-s1-fifo8-hlr-r1",
        view="/var/lib/neurduo-m1-1-fold0-s1-fifo8-hlr-live",
        task_id="M1-1-FOLD0-HLR",
        memory_bank_size=8,
    ),
    "fifo16": dict(
        release=BASE / "release-m1-5-fold0-seed1-fifo16-headlr2e4-e05-r1",
        state=BASE / "control-m1-5-fold0-seed1-fifo16-headlr2e4-e05-r1",
        request="m1-5-fold0-fresh-seed1-fifo16-headlr2e4-e05-r1",
        dest=EXP / "evidence/formal-fold0-seed1-fifo16-headlr2e4-epoch5-r1",
        unit="m1-5-fold0-s1-fifo16-hlr-r1",
        view="/var/lib/neurduo-m1-5-fold0-s1-fifo16-hlr-live",
        task_id="M1-5-FOLD0-HLR",
        memory_bank_size=16,
    ),
}


def arm_paths(arm):
    spec = ARMS[arm]
    run_dir = spec["state"] / "runs" / spec["request"] / "fold0"
    claim_dir = spec["state"] / "claims" / spec["request"]
    return spec, run_dir, claim_dir


def configure(arm):
    spec, run_dir, claim_dir = arm_paths(arm)
    fresh.RELEASE, fresh.STATE, fresh.REQUEST, fresh.DEST = (
        spec["release"], spec["state"], spec["request"], spec["dest"]
    )
    fresh.RUN, fresh.CLAIM, fresh.UNIT = run_dir, claim_dir, spec["unit"]
    fresh.SUPERVISOR_SECONDS, fresh.WORKER_SECONDS, fresh.VERIFY_SECONDS = (
        SUPERVISOR_SECONDS, WORKER_SECONDS, VERIFY_SECONDS
    )
    fresh.formal.RELEASE, fresh.formal.STATE, fresh.formal.REQUEST = (
        spec["release"], spec["state"], spec["request"]
    )
    return spec, run_dir, claim_dir


def render_broker_fold0_fifo(source, *, task_id, mem_size):
    source = replace(source, 'config.update(task_id="M1-2",', f'config.update(task_id={task_id!r},')
    source = replace(
        source,
        '"latest.json", "latest.pt", "m1-calibration.json"):',
        '"latest.json", "latest.pt"):',
    )
    cal_chk_start = source.index('        calibration = inspected["m1-calibration.json"]')
    cal_chk_end = source.index('        require([row["epoch"] for row in inspected["updates.jsonl"]]', cal_chk_start)
    source = source[:cal_chk_start] + source[cal_chk_end:]

    auth_start = source.index('    require(authority["initial_parameter_sha256"]')
    auth_end = source.index('            "Initialization, calibration plan or frozen weight differs")', auth_start)
    auth_end = source.index("\n", auth_end) + 1
    source = source[:auth_start] + f"""    require(authority["initial_parameter_sha256"] == {INIT_SHA!r}
            and config["head_base_lr"] == authority["head_base_lr"] == {HEAD_LR!r}
            and config["memory_bank_size"] == authority["memory_bank_size"] == {mem_size!r},
            "Fold0 FIFO initialization, head_base_lr or memory_bank_size differs")
""" + source[auth_end:]
    compile(source, BROKER, "exec")
    return source


def stage(arm):
    spec, _, _ = arm_paths(arm)
    release, state, dest, view = spec["release"], spec["state"], spec["dest"], spec["view"]
    mem_size = spec["memory_bank_size"]
    check(not any(p.exists() for p in (release, state, dest, Path(view))),
          f"Use fresh fold0 output paths for {arm}")

    pins_path = CONTROL_RELEASE / "review-release-pins.json"
    pins = read(pins_path)["files"]
    for name, expected in pins.items():
        path = CONTROL_RELEASE / name
        fresh.safe_file(path)
        check(path.stat().st_size == expected["bytes"] and sha(path) == expected["sha256"],
              f"Control release drift: {name}")

    small_cfg = read(CONTROL_RELEASE / SMALL_CFG)
    check(small_cfg["model"]["memory_bank_size"] == 8, "Expected control small.json memory_bank_size == 8")
    small_cfg["model"]["memory_bank_size"] = mem_size

    config = read(CONTROL_RELEASE / CONFIG)
    config["head_base_lr"] = HEAD_LR
    config["memory_bank_size"] = mem_size
    for key in ("m1_calibration_plan_sha256", "m1_auxiliary_weight", "aux_head_base_lr"):
        config.pop(key, None)

    worker_src = fold1.render_worker_fifo8((CONTROL_RELEASE / WORKER).read_text())
    worker_src = replace(
        worker_src,
        " assert len(trainer.optimizer.param_groups)==2 and [g['initial_lr'] for g in trainer.optimizer.param_groups]==[CFG['backbone_base_lr'],CFG['head_base_lr']]",
        f" assert len(trainer.optimizer.param_groups)==2 and [g['initial_lr'] for g in trainer.optimizer.param_groups]==[CFG['backbone_base_lr'],CFG['head_base_lr']] and params.model_config.memory_bank_size=={mem_size} and model.base.cfg.memory_bank_size=={mem_size}\n print('[fold0-fifo] memory_bank_size={mem_size} verified', flush=True)",
    )
    compile(worker_src, WORKER, "exec")

    broker_src = render_broker_fold0_fifo(
        (CONTROL_RELEASE / BROKER).read_text(),
        task_id=spec["task_id"],
        mem_size=mem_size,
    )

    profile = (CONTROL_STATE / "r3_unit.sh").read_text()
    for before, after in (
        (str(CONTROL_RELEASE), str(release)),
        (str(CONTROL_STATE), str(state)),
        (f"--unit={seed1_ablation.UNIT}-staged-check", f"--unit={spec['unit']}-staged-check"),
        (f"--unit={seed1_ablation.UNIT}-production", f"--unit={spec['unit']}-production"),
    ):
        profile = replace(profile, before, after)

    live = (CONTROL_STATE / "live_wandb_headlr.py").read_text()
    for before, after in (
        (seed1_ablation.VIEW, view),
        (str(CONTROL_STATE), str(state)),
        (seed1_ablation.REQUEST, spec["request"]),
        (f"--unit={seed1_ablation.UNIT}-live-wandb", f"--unit={spec['unit']}-live-wandb"),
        (f"--unit={seed1_ablation.UNIT}-live-feed", f"--unit={spec['unit']}-live-feed"),
        ("RuntimeMaxSec=14900", "RuntimeMaxSec=22200"),
        ("time.monotonic() + 14850", "time.monotonic() + 22100"),
    ):
        live = replace(live, before, after)
    compile(live, f"live_wandb_fold0_{arm}.py", "exec")

    (state / "claims").mkdir(mode=0o700, parents=True)
    state.chmod(0o711)
    (state / "runs").mkdir(mode=0o711)
    shutil.copytree(CONTROL_RELEASE, release,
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
    (state / f"live_wandb_fold0_{arm}.py").write_text(live)
    for src in (Path(__file__), EXP / "run_fold1_paired.py", EXP / "run_head_lr_ablation.py",
                CONTROL_STATE / "fresh_seed1_e05.py", CONTROL_STATE / "formal_release.py",
                EXP / "wandb_supervised.py"):
        shutil.copyfile(src, state / src.name)
    for path in state.iterdir():
        if path.is_file():
            path.chmod(0o444)
    print(f"Staged fold0 seed 1 arm={arm} (memory_bank_size={mem_size}, head_base_lr={HEAD_LR}, steps=4345)", flush=True)


def check_wandb(arm):
    spec, _, _ = configure(arm)
    state = spec["state"]
    synthetic = state / f"wandb-fixture-{arm}"
    synthetic.mkdir()
    (synthetic / "updates.jsonl").write_text("".join(json.dumps(dict(
        global_step=s, finite=True, weighted_loss=2 / s, used_lr=[s * 1e-6, s * 2e-6]
    )) + "\n" for s in (1, 2)))
    write(synthetic / "metrics-e01.json", dict(
        epoch=1, global_step=2, validation="COMPLETE", macro_f1=0.43, val_kappa=0.35, accuracy=0.67
    ))
    receipt, _ = fresh.log_offline(state / f"wandb-preflight-{arm}", metrics_from_run(synthetic, 1, 2))
    check((receipt["steps"], receipt["validation_points"]) == (2, 1), "Synthetic W&B scope differs")
    write(state / "wandb-preflight.json", receipt)
    print(json.dumps(receipt), flush=True)


def start(arm):
    spec, _, _ = configure(arm)
    release, state = spec["release"], spec["state"]
    preflight, wb = (read(state / n) for n in ("preflight.json", "wandb-preflight.json"))
    check(preflight["status"] == wb["status"] == "PASS"
          and preflight["release_sha256"] == sha(release / "review-release-pins.json")
          and preflight["unit_sha256"] == sha(state / "r3_unit.sh"), "Preflight mismatch")
    gpu = subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid,process_name",
                                   "--format=csv,noheader"], text=True)
    check(not gpu.strip(), "GPU compute job is already active")
    now = datetime.now(timezone.utc)
    prior = read(CONTROL_RELEASE / "release-authority.json")
    authority = dict(
        prior,
        request_id=spec["request"],
        state_root=str(state),
        scope=FOLD0_SCOPE,
        split_signoff_sha256=sha(release / "identity/split-approval.json"),
        initial_parameter_sha256=INIT_SHA,
        approved_at=now.isoformat(),
        expires_utc=(now + timedelta(seconds=SUPERVISOR_SECONDS + 300)).isoformat(),
        supervisor_seconds=SUPERVISOR_SECONDS,
        worker_seconds=WORKER_SECONDS,
        verify_seconds=VERIFY_SECONDS,
        recorded_confirmation=(
            f"批准 fold0 seed 1 跨折配对复验（arm={arm}, memory_bank_size={spec['memory_bank_size']}, head_base_lr=2.0e-4, 纯分期监督, 5 轮 / 4,345 步, 每轮验证 778 窗, test_calls=0, W&B 离线记录）。"
        ),
        unit_sha256=preflight["unit_sha256"],
        platform=preflight["platform"],
        release_pins_sha256=preflight["release_sha256"],
        head_base_lr=HEAD_LR,
        memory_bank_size=spec["memory_bank_size"],
        wandb_preflight_sha256=sha(state / "wandb-preflight.json"),
    )
    authority.pop("aux_head_base_lr", None)
    write(release / "release-authority.json", authority)
    subprocess.run(["/usr/bin/systemd-run", "--quiet", f"--unit={spec['unit']}-supervisor",
                    "/usr/bin/python3", "-B", str(state / Path(__file__).name), "supervise", arm], check=True)


def supervise(arm):
    spec, run_dir, claim_dir = configure(arm)
    state = spec["state"]
    proc = subprocess.run(["/bin/bash", str(state / "r3_unit.sh"), "--launch"])
    if proc.returncode == 0 and read(claim_dir / "final.json")["status"] == "PASS":
        try:
            check(not (run_dir / "wandb").exists(), "W&B output path already exists")
            receipt, log = fresh.log_offline(state / "wandb-recorded", metrics_from_run(run_dir, 5, 869))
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


def run(arm):
    import time

    spec, run_dir, claim_dir = configure(arm)
    start(arm)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and not (run_dir / "config.json").exists() and not (claim_dir / "final.json").exists():
        time.sleep(2)
    if (run_dir / "config.json").exists() and not (claim_dir / "final.json").exists():
        live = subprocess.run(["/usr/bin/python3", "-B", str(spec["state"] / f"live_wandb_fold0_{arm}.py"), "launch"])
        print(f"W&B live-view (fold0 {arm}) launch exit {live.returncode}", flush=True)
    fresh.monitor()


if __name__ == "__main__":
    check(os.geteuid() == 0 and len(sys.argv) == 3 and sys.argv[2] in ARMS, "Usage: <action> <fifo8|fifo16>")
    action, arm = sys.argv[1], sys.argv[2]
    if action == "stage":
        stage(arm)
    else:
        spec, _, _ = configure(arm)
        check(Path(__file__).resolve() == spec["state"] / Path(__file__).name, "Use the protected supervisor copy")
        {
            "check": lambda: fresh.formal.preflight(),
            "check-wandb": lambda: check_wandb(arm),
            "run": lambda: run(arm),
            "supervise": lambda: supervise(arm),
            "monitor": lambda: fresh.monitor(),
        }[action]()
