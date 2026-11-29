"""Stage, preflight, launch, and settle fresh 10-epoch FIFO16 (head_base_lr=2.0e-4, seed 1) on Sleep-EDF fold2, fold3, and fold4."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fresh_seed1_e05 as fresh
import run_m1_5_fifo16 as base_fifo16
from formal_release import BASE, BROKER, EXP, WORKER, check, read, replace, sha, write
from wandb_supervised import metrics_from_run


PRIOR_SPEC = base_fifo16.SPEC
BASE_RELEASE = PRIOR_SPEC["release"]
BASE_STATE = PRIOR_SPEC["state"]
CONFIG = base_fifo16.CONFIG
HEAD_LR = base_fifo16.HEAD_LR
INIT_SHA = base_fifo16.INIT_SHA
MEMORY_BANK_SIZE = 16

WORKER_SECONDS = 32400       # 9.0 hours max per 10-epoch fold
VERIFY_SECONDS = 240
SUPERVISOR_SECONDS = 33000   # 9.17 hours

FOLD_GEOMS = {
    2: dict(
        fold=2, init_seed=1, shuffle_seed=1, split_seed=20261023, val_seed=20262024,
        train_windows=7371, train_valid=146202, train_pad=1218, updates_per_epoch=922, tail_sequences=3,
        val_windows=745, val_valid=14793, val_pad=107,
        total_updates=18440, warmup_updates=2766, cosine_updates=15674, eta_min=1e-6,
        max_epochs=10, max_updates=9220,
    ),
    3: dict(
        fold=3, init_seed=1, shuffle_seed=1, split_seed=20261023, val_seed=20262024,
        train_windows=7241, train_valid=143633, train_pad=1187, updates_per_epoch=906, tail_sequences=1,
        val_windows=750, val_valid=14866, val_pad=134,
        total_updates=18120, warmup_updates=2718, cosine_updates=15402, eta_min=1e-6,
        max_epochs=10, max_updates=9060,
    ),
    4: dict(
        fold=4, init_seed=1, shuffle_seed=1, split_seed=20261023, val_seed=20262024,
        train_windows=7314, train_valid=145070, train_pad=1210, updates_per_epoch=915, tail_sequences=2,
        val_windows=688, val_valid=13628, val_pad=132,
        total_updates=18300, warmup_updates=2745, cosine_updates=15555, eta_min=1e-6,
        max_epochs=10, max_updates=9150,
    ),
}


def fold_spec(fold: int) -> dict:
    geom = FOLD_GEOMS[fold]
    scope = dict(
        fold=fold, init_seed=1, completed_epochs=10, optimizer_steps=geom["max_updates"],
        validation_calls=10, validation_windows=geom["val_windows"],
        test_calls=0, automatic_retries=0,
    )
    return dict(
        fold=fold,
        geom=geom,
        scope=scope,
        release=BASE / f"release-m1-5-fold{fold}-seed1-fifo16-headlr2e4-e10-r1",
        state=BASE / f"control-m1-5-fold{fold}-seed1-fifo16-headlr2e4-e10-r1",
        request=f"m1-5-fold{fold}-fresh-seed1-fifo16-headlr2e4-e10-r1",
        dest=EXP / f"evidence/formal-fold{fold}-seed1-fifo16-headlr2e4-epoch10-r1",
        unit=f"m1-5-fold{fold}-s1-fifo16-hlr-e10-r1",
        view=f"/var/lib/neurduo-m1-5-fold{fold}-s1-fifo16-hlr-e10-r1-live",
        task_id=f"M1-5-FOLD{fold}-E10",
    )


def configure(fold: int):
    spec = fold_spec(fold)
    run_dir = spec["state"] / "runs" / spec["request"] / f"fold{fold}"
    claim_dir = spec["state"] / "claims" / spec["request"]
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


def build_fold_signoff(base_draft, fold: int, now_iso: str):
    proposed = {"fold": fold, "window_policy": "recording-bridge",
                "train_and_validation_only": True, "test_calls": 0, "fresh_seed": 1}
    draft = dict(base_draft, status=f"PROPOSED_ND029_FOLD{fold}", proposed_scope=proposed)
    draft_bytes = (json.dumps(draft, indent=2, sort_keys=True) + "\n").encode("utf-8")
    draft_sha = hashlib.sha256(draft_bytes).hexdigest()
    approval = dict(
        status=f"APPROVED_ND029_FOLD{fold}",
        approver="ND-055 project user (current conversation)",
        signature_reference=f"User approval completing remaining 5-fold CV (fold{fold} FIFO16 seed 1 e01-e10)",
        recorded_confirmation="补跑完整 5 折剩余三折",
        draft_sha256=draft_sha,
        scope=proposed,
        approved_at=now_iso,
    )
    return draft, approval


def render_broker(source: str, spec: dict) -> str:
    fold = spec["fold"]
    geom = spec["geom"]
    scope = spec["scope"]
    upe = geom["updates_per_epoch"]
    val_w = geom["val_windows"]
    tr_w = geom["train_windows"]
    max_u = geom["max_updates"]

    edits = (
        ('signoff["status"] == "APPROVED_ND029_FOLD1"', f'signoff["status"] == "APPROVED_ND029_FOLD{fold}"'),
        ('require(signoff["scope"] == {"fold": 1, "window_policy": "recording-bridge",',
         f'require(signoff["scope"] == {{"fold": {fold}, "window_policy": "recording-bridge",'),
        ("goal = 5", "goal = 10"),
        ('committed["counts"]["val_forward"] == goal * 670', f'committed["counts"]["val_forward"] == goal * {val_w}'),
        ('os.open("fold1",', f'os.open("fold{fold}",'),
        ("[e for e in range(1, 6) for _ in range(865)]", f"[e for e in range(1, 11) for _ in range({upe})]"),
        ('("metrics-e06", "val-e06", "order-e06")', '("metrics-e11", "val-e11", "order-e11")'),
        ("for e in range(1,6)", "for e in range(1,11)"),
        ('fold = run / "fold1"', f'fold = run / "fold{fold}"'),
        ('ND055_MAX_EPOCHS="5",', 'ND055_MAX_EPOCHS="10",'),
        ('ND039_FOLD="1",', f'ND039_FOLD="{fold}",'),
        ('"fold": 1, "worker_module": str(WORKER)', f'"fold": {fold}, "worker_module": str(WORKER)'),
        ('config["fold"] == 1 and config["test_calls"] == 0', f'config["fold"] == {fold} and config["test_calls"] == 0'),
        ('config["train_windows"] == 6920 and config["val_windows"] == 670',
         f'config["train_windows"] == {tr_w} and config["val_windows"] == {val_w}'),
        ('config["updates_per_epoch"] == 865', f'config["updates_per_epoch"] == {upe}'),
        ("count = 4325", f"count = {max_u}"),
        ("config.update(task_id='M1-5-FOLD1', execution_authorized=True, max_epochs=5, max_updates=count,",
         f"config.update(task_id={spec['task_id']!r}, execution_authorized=True, max_epochs=10, max_updates=count,"),
    )
    for before, after in edits:
        source = replace(source, before, after)

    start = source.index('    require(phase == "epoch" and authority["scope"]')
    end = source.index('    runs = protected(state / "runs"', start)
    source = source[:start] + f"""    require(phase == "epoch" and authority["scope"] == {scope!r}, "Unexpected fold{fold} e10 scope")
    require(authority["initial_parameter_sha256"] == {INIT_SHA!r}
            and config["head_base_lr"] == authority["head_base_lr"] == {HEAD_LR!r}
            and config["memory_bank_size"] == authority["memory_bank_size"] == {MEMORY_BANK_SIZE!r},
            "Fold{fold} e10 FIFO16 contract differs")
""" + source[end:]

    compile(source, BROKER, "exec")
    return source


def stage(fold: int):
    spec = fold_spec(fold)
    geom = spec["geom"]
    release, state, dest, view = spec["release"], spec["state"], spec["dest"], spec["view"]
    check(not any(p.exists() for p in (release, state, dest, Path(view))),
          f"Use fresh fold{fold} e10 output paths")

    pins_path = BASE_RELEASE / "review-release-pins.json"
    pins = read(pins_path)["files"]
    for name, expected in pins.items():
        path = BASE_RELEASE / name
        fresh.safe_file(path)
        check(path.stat().st_size == expected["bytes"] and sha(path) == expected["sha256"],
              f"Base fold1 FIFO16 release drift: {name}")

    now_iso = datetime.now(timezone.utc).isoformat()
    draft, approval = build_fold_signoff(read(BASE_RELEASE / "identity/split-draft.json"), fold, now_iso)

    config = read(BASE_RELEASE / CONFIG)
    config.update(geom)
    config["head_base_lr"] = HEAD_LR
    config["memory_bank_size"] = MEMORY_BANK_SIZE

    broker_src = render_broker((BASE_RELEASE / BROKER).read_text(), spec)

    profile = (BASE_STATE / "r3_unit.sh").read_text()
    for before, after in (
        (str(BASE_RELEASE), str(release)),
        (str(BASE_STATE), str(state)),
        (f"--unit={PRIOR_SPEC['unit']}-staged-check", f"--unit={spec['unit']}-staged-check"),
        (f"--unit={PRIOR_SPEC['unit']}-production", f"--unit={spec['unit']}-production"),
    ):
        profile = replace(profile, before, after)

    live = (BASE_STATE / "live_wandb_m1_5_fifo16.py").read_text()
    for before, after in (
        (PRIOR_SPEC["view"], view),
        (str(BASE_STATE), str(state)),
        (PRIOR_SPEC["request"], spec["request"]),
        ('RUN = STATE/"runs"/REQUEST/"fold1"', f'RUN = STATE/"runs"/REQUEST/"fold{fold}"'),
        ("PER_EPOCH = 865", f"PER_EPOCH = {geom['updates_per_epoch']}"),
        ("MAX_STEPS = 4325", f"MAX_STEPS = {geom['max_updates']}"),
        ("(1, 1, MAX_STEPS)", f"({fold}, 1, MAX_STEPS)"),
        (f"--unit={PRIOR_SPEC['unit']}-live-wandb", f"--unit={spec['unit']}-live-wandb"),
        (f"--unit={PRIOR_SPEC['unit']}-live-feed", f"--unit={spec['unit']}-live-feed"),
        ("RuntimeMaxSec=22200", "RuntimeMaxSec=33200"),
        ("time.monotonic() + 22100", "time.monotonic() + 33100"),
    ):
        live = replace(live, before, after)
    compile(live, f"live_wandb_fold{fold}_fifo16_e10.py", "exec")

    (state / "claims").mkdir(mode=0o700, parents=True)
    state.chmod(0o711)
    (state / "runs").mkdir(mode=0o711)
    shutil.copytree(BASE_RELEASE, release,
                    ignore=shutil.ignore_patterns(pins_path.name, "release-authority.json"))

    (release / CONFIG).unlink()
    write(release / CONFIG, config)
    (release / BROKER).write_text(broker_src)

    p_draft = release / "identity/split-draft.json"
    p_draft.unlink()
    write(p_draft, draft)
    approval["draft_sha256"] = sha(p_draft)
    p_app = release / "identity/split-approval.json"
    p_app.unlink()
    write(p_app, approval)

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
    (state / f"live_wandb_fold{fold}_fifo16_e10.py").write_text(live)
    for src in (Path(__file__), EXP / "run_m1_5_fifo16.py", EXP / "run_fold1_paired.py",
                EXP / "run_head_lr_ablation.py", BASE_STATE / "fresh_seed1_e05.py",
                BASE_STATE / "formal_release.py", EXP / "wandb_supervised.py"):
        shutil.copyfile(src, state / src.name)
    for path in state.iterdir():
        if path.is_file():
            path.chmod(0o444)
    print(f"Staged fold{fold} FIFO16 seed 1 e01-e10 (tr={geom['train_windows']}, upe={geom['updates_per_epoch']}, steps={geom['max_updates']}, val={geom['val_windows']})", flush=True)


def check_wandb(fold: int):
    spec, _, _ = configure(fold)
    state = spec["state"]
    synthetic = state / f"wandb-fixture-fold{fold}-e10"
    synthetic.mkdir()
    (synthetic / "updates.jsonl").write_text("".join(json.dumps(dict(
        global_step=s, finite=True, weighted_loss=2 / s, used_lr=[s * 1e-6, s * 2e-6]
    )) + "\n" for s in (1, 2)))
    write(synthetic / "metrics-e01.json", dict(
        epoch=1, global_step=2, validation="COMPLETE", macro_f1=0.43, val_kappa=0.35, accuracy=0.67
    ))
    receipt, _ = fresh.log_offline(state / f"wandb-preflight-fold{fold}-e10", metrics_from_run(synthetic, 1, 2))
    check((receipt["steps"], receipt["validation_points"]) == (2, 1), "Synthetic W&B scope differs")
    write(state / "wandb-preflight.json", receipt)
    print(json.dumps(receipt), flush=True)


def export_e10(spec: dict, run_dir: Path, claim_dir: Path):
    dest, state, release = spec["dest"], spec["state"], spec["release"]
    dest.mkdir(exist_ok=False)
    sources = [claim_dir / n for n in ("final.json", "claim.json", "child.json", "worker.log", "verified-worker-window.json")]
    sources += [state / n for n in ("preflight.json", "wandb-preflight.json", "wandb-final.json")]
    sources += [release / n for n in ("release-authority.json", "review-release-pins.json")]
    sources += [run_dir / n for n in ("config.json", "summary.json", "progress.json", "model-identity.json",
                                      "initial-parameters.json", "source-reference.json",
                                      "updates.jsonl", "target-verification.json", "val-source-map.json",
                                      "best.json", "latest.json", "history.json", "selection-chain.json",
                                      "failure-or-stop.json", "failure-save-error.json")]
    sources += [run_dir / f"{stem}-e{epoch:02d}.{ext}" for epoch in range(1, 11)
                for stem, ext in (("metrics", "json"), ("val", "npz"), ("order", "npy"))]
    for source in sources:
        if source.exists():
            fresh.safe_file(source)
            shutil.copyfile(source, dest / source.name)
    for source in run_dir.glob("wandb/offline-run-*/*.wandb"):
        fresh.safe_file(source)
        target = dest / source.relative_to(run_dir)
        target.parent.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source, target)
    write(dest / "sha256.json", {path.relative_to(dest).as_posix(): sha(path)
                                 for path in dest.rglob("*") if path.is_file()})


def start(fold: int):
    spec, _, _ = configure(fold)
    release, state = spec["release"], spec["state"]
    preflight, wb = (read(state / n) for n in ("preflight.json", "wandb-preflight.json"))
    check(preflight["status"] == wb["status"] == "PASS"
          and preflight["release_sha256"] == sha(release / "review-release-pins.json")
          and preflight["unit_sha256"] == sha(state / "r3_unit.sh"), "Preflight mismatch")
    gpu = subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid,process_name",
                                   "--format=csv,noheader"], text=True)
    check(not gpu.strip(), "GPU compute job is already active")
    now = datetime.now(timezone.utc)
    prior = read(BASE_RELEASE / "release-authority.json")
    authority = dict(
        prior,
        request_id=spec["request"],
        state_root=str(state),
        scope=spec["scope"],
        split_signoff_sha256=sha(release / "identity/split-approval.json"),
        initial_parameter_sha256=INIT_SHA,
        approved_at=now.isoformat(),
        expires_utc=(now + timedelta(seconds=SUPERVISOR_SECONDS + 300)).isoformat(),
        supervisor_seconds=SUPERVISOR_SECONDS,
        worker_seconds=WORKER_SECONDS,
        verify_seconds=VERIFY_SECONDS,
        recorded_confirmation=(
            f"批准完整 5 折交叉验证补跑 fold{fold} seed 1 FIFO16（memory_bank_size=16, head_base_lr=2.0e-4, 10 轮 / {spec['geom']['max_updates']} 步, 每轮验证 {spec['geom']['val_windows']} 窗, test_calls=0, W&B 离线记录）。"
        ),
        unit_sha256=preflight["unit_sha256"],
        platform=preflight["platform"],
        release_pins_sha256=preflight["release_sha256"],
        head_base_lr=HEAD_LR,
        memory_bank_size=MEMORY_BANK_SIZE,
        wandb_preflight_sha256=sha(state / "wandb-preflight.json"),
    )
    write(release / "release-authority.json", authority)
    subprocess.run(["/usr/bin/systemd-run", "--quiet", f"--unit={spec['unit']}-supervisor",
                    "/usr/bin/python3", "-B", str(state / Path(__file__).name), "supervise", str(fold)], check=True)


def supervise(fold: int):
    spec, run_dir, claim_dir = configure(fold)
    state = spec["state"]
    proc = subprocess.run(["/bin/bash", str(state / "r3_unit.sh"), "--launch"])
    if proc.returncode == 0 and read(claim_dir / "final.json")["status"] == "PASS":
        try:
            check(not (run_dir / "wandb").exists(), "W&B output path already exists")
            receipt, log = fresh.log_offline(state / "wandb-recorded",
                                             metrics_from_run(run_dir, 10, spec["geom"]["updates_per_epoch"]))
            target = run_dir / receipt["file"]
            target.parent.mkdir(parents=True)
            shutil.copyfile(log, target)
            target.chmod(0o444)
            check(sha(target) == receipt["sha256"], "W&B publication digest differs")
            write(state / "wandb-final.json", receipt)
        except Exception as exc:
            write(state / "wandb-final.json", dict(status="FAIL", error=str(exc)))
    export_e10(spec, run_dir, claim_dir)
    if proc.returncode:
        raise SystemExit(proc.returncode)


def run(fold: int):
    import time

    spec, run_dir, claim_dir = configure(fold)
    start(fold)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and not (run_dir / "config.json").exists() and not (claim_dir / "final.json").exists():
        time.sleep(2)
    if (run_dir / "config.json").exists() and not (claim_dir / "final.json").exists():
        live = subprocess.run(["/usr/bin/python3", "-B", str(spec["state"] / f"live_wandb_fold{fold}_fifo16_e10.py"), "launch"])
        print(f"W&B live-view (fold{fold} fifo16 e10) launch exit {live.returncode}", flush=True)
    fresh.monitor()


if __name__ == "__main__":
    check(os.geteuid() == 0 and len(sys.argv) == 3 and sys.argv[2] in ("2", "3", "4"),
          "Usage: <stage|check|check-wandb|run|supervise|monitor> <2|3|4>")
    action, fold = sys.argv[1], int(sys.argv[2])
    if action == "stage":
        stage(fold)
    else:
        spec, _, _ = configure(fold)
        check(Path(__file__).resolve() == spec["state"] / Path(__file__).name, "Use the protected supervisor copy")
        {
            "check": lambda: fresh.formal.preflight(),
            "check-wandb": lambda: check_wandb(fold),
            "run": lambda: run(fold),
            "supervise": lambda: supervise(fold),
            "monitor": lambda: fresh.monitor(),
        }[action]()
