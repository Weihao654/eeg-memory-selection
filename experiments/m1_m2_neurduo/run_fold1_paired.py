"""Stage, preflight, launch, and settle the paired fold1 seed 1 head_base_lr=2.0e-4 comparison (FIFO8 vs M1-2)."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fresh_seed1_e05 as fresh
import run_head_lr_ablation as seed1_ablation
from formal_release import BASE, BROKER, EXP, WORKER, check, read, replace, sha, write
from wandb_supervised import metrics_from_run


CONTROL_RELEASE = seed1_ablation.RELEASE
CONTROL_STATE = seed1_ablation.STATE
CONTROL_WEIGHT = seed1_ablation.CONTROL_WEIGHT
HEAD_LR = seed1_ablation.HEAD_LR
AUX_HEAD_LR = seed1_ablation.AUX_HEAD_LR
INIT_SHA = fresh.INIT_SHA
CONFIG = "input/ND-029/m1-training-config.json"

WORKER_SECONDS = 21600
VERIFY_SECONDS = 180
SUPERVISOR_SECONDS = 22020

FOLD1_GEOM = dict(
    fold=1, init_seed=1, shuffle_seed=1, split_seed=20261023, val_seed=20262024,
    train_windows=6920, train_valid=137204, train_pad=1196, updates_per_epoch=865, tail_sequences=8,
    val_windows=670, val_valid=13265, val_pad=135,
    total_updates=17300, warmup_updates=2595, cosine_updates=14705, eta_min=1e-6,
    max_epochs=5, max_updates=4325,
)
FOLD1_SCOPE = dict(
    fold=1, init_seed=1, completed_epochs=5, optimizer_steps=4325,
    validation_calls=5, validation_windows=670, test_calls=0, automatic_retries=0,
)

ARMS = {
    "fifo8": dict(
        release=BASE / "release-m1-1-fold1-seed1-fifo8-headlr2e4-e05-r3",
        state=BASE / "control-m1-1-fold1-seed1-fifo8-headlr2e4-e05-r3",
        request="m1-1-fold1-fresh-seed1-fifo8-headlr2e4-e05-r3",
        dest=EXP / "evidence/formal-fold1-seed1-fifo8-headlr2e4-epoch5-r3",
        unit="m1-1-fold1-s1-fifo8-hlr-r3",
        view="/var/lib/neurduo-m1-1-fold1-s1-fifo8-hlr-live",
        task_id="M1-1-FOLD1",
        with_aux=False,
    ),
    "m1_2": dict(
        release=BASE / "release-m1-2-fold1-seed1-headlr2e4-e05-r5",
        state=BASE / "control-m1-2-fold1-seed1-headlr2e4-e05-r5",
        request="m1-2-fold1-fresh-seed1-headlr2e4-e05-r5",
        dest=EXP / "evidence/formal-fold1-seed1-m1-2-headlr2e4-epoch5-r5",
        unit="m1-2-fold1-s1-hlr-r5",
        view="/var/lib/neurduo-m1-2-fold1-s1-hlr-r5-live",
        task_id="M1-2-FOLD1",
        with_aux=True,
    ),
}


def arm_paths(arm):
    spec = ARMS[arm]
    run = spec["state"] / "runs" / spec["request"] / "fold1"
    claim = spec["state"] / "claims" / spec["request"]
    return spec, run, claim


def configure(arm):
    spec, run, claim = arm_paths(arm)
    fresh.RELEASE, fresh.STATE, fresh.REQUEST, fresh.DEST = (
        spec["release"], spec["state"], spec["request"], spec["dest"]
    )
    fresh.RUN, fresh.CLAIM, fresh.UNIT = run, claim, spec["unit"]
    fresh.SUPERVISOR_SECONDS, fresh.WORKER_SECONDS, fresh.VERIFY_SECONDS = (
        SUPERVISOR_SECONDS, WORKER_SECONDS, VERIFY_SECONDS
    )
    fresh.formal.RELEASE, fresh.formal.STATE, fresh.formal.REQUEST = (
        spec["release"], spec["state"], spec["request"]
    )
    return spec, run, claim


def build_fold1_calibration_plan(index, folds):
    """Deterministically select 28 fold1 train subjects x 1 full window and 512 balanced rows (0 val/test)."""
    salt = "m1-fold1-cal-v1"
    h = lambda v: hashlib.sha256(f"{salt}|{v}".encode()).hexdigest()
    by_sub = defaultdict(list)
    for wid in folds["train"]:
        w = index[wid]
        if w["n_valid"] == 20 and not w["cross_gap"]:
            by_sub[w["subject"]].append(w)
    check(len(by_sub) == 56, f"Expected 56 fold1 train subjects, got {len(by_sub)}")
    chosen_subs = sorted(by_sub, key=h)[:28]
    train_windows = []
    for sub in chosen_subs:
        w = min(by_sub[sub], key=lambda row: h(row["window_id"]))
        train_windows.append({k: w[k] for k in ("index", "window_id", "subject", "recording", "night", "cache_row_start")})
    # 20 subjects x 18 rows + 8 subjects x 19 rows = 512 rows, matching fold0 H3 geometry
    ordered_rows = []
    for i, _ in enumerate(train_windows):
        quota = 19 if i < 8 else 18
        local = sorted(range(36), key=lambda r: h(f"{i}:{r}"))[:quota]
        ordered_rows.extend(i * 38 + r for r in sorted(local))
    check(len(ordered_rows) == 512 and len(set(ordered_rows)) == 512
          and all(r % 38 < 36 for r in ordered_rows), "Expected 512 unique unmasked calibration rows")
    ids = {w["index"] for w in train_windows}
    check(ids <= set(folds["train"]) and not ids.intersection(folds["val"] + folds["test"]),
          "Calibration windows escaped fold1 train split")
    return dict(h3=dict(train_windows=train_windows, ordered_train_row_ids=ordered_rows,
                        extra_subjects=chosen_subs[:8]))


def build_fold1_signoff(base_draft, now_iso):
    proposed = {"fold": 1, "window_policy": "recording-bridge",
                "train_and_validation_only": True, "test_calls": 0, "fresh_seed": 1}
    draft = dict(base_draft, status="PROPOSED_ND029_FOLD1", proposed_scope=proposed)
    draft_bytes = (json.dumps(draft, indent=2, sort_keys=True) + "\n").encode("utf-8")
    draft_sha = hashlib.sha256(draft_bytes).hexdigest()
    approval = dict(
        status="APPROVED_ND029_FOLD1",
        approver="ND-055 project user (current conversation)",
        signature_reference="User reply '1' approving fold1 paired FIFO8 vs M1-2 (head_base_lr=2.0e-4) verification",
        recorded_confirmation="1",
        draft_sha256=draft_sha,
        scope=proposed,
        approved_at=now_iso,
    )
    return draft, approval, draft_sha


def render_worker_fifo8(source):
    source = replace(
        source,
        "aux_head_lr=CFG['aux_head_base_lr'],",
        "aux_head_lr=None,",
    )
    source = replace(source, " model.attach_forecast_auxiliary()\n", "")
    source = replace(
        source,
        " assert len(trainer.optimizer.param_groups)==3 and [g['initial_lr'] for g in trainer.optimizer.param_groups]==[CFG['backbone_base_lr'],CFG['head_base_lr'],CFG['aux_head_base_lr']] and sum(p.numel() for p in trainer.optimizer.param_groups[2]['params'])==132352",
        " assert len(trainer.optimizer.param_groups)==2 and [g['initial_lr'] for g in trainer.optimizer.param_groups]==[CFG['backbone_base_lr'],CFG['head_base_lr']]",
    )
    cal_start = source.index(" plan_path=reference_root/'m1-calibration-plan.json'")
    cal_end = source.index(" if RESUME_PATH:", cal_start)
    source = source[:cal_start] + source[cal_end:]
    source = replace(source, ",'forecast_auxiliary.out.weight'", "")
    old_loss = "loss, components=training_loss(model,trainer.criterion,x,y,mask,data)"
    new_loss = "logits=model(x,mask);assert bool(torch.isfinite(logits).all());loss=trainer.criterion(logits.reshape(-1,5),y.reshape(-1))"
    check(source.count(old_loss) == 2, f"Expected 2 training_loss sites, got {source.count(old_loss)}")
    source = source.replace(old_loss, new_loss)
    compile(source, WORKER, "exec")
    return source


def render_broker(source, *, with_aux, task_id, cal_plan_sha=None):
    source = replace(source, 'signoff["status"] == "APPROVED_ND029_FOLD0"',
                     'signoff["status"] == "APPROVED_ND029_FOLD1"')
    source = replace(source, 'require(signoff["scope"] == {"fold": 0, "window_policy": "recording-bridge",',
                     'require(signoff["scope"] == {"fold": 1, "window_policy": "recording-bridge",')
    source = replace(source, '"fresh_seed": 0}', '"fresh_seed": 1}')
    source = replace(source, 'committed["counts"]["val_forward"] == goal * 778',
                     'committed["counts"]["val_forward"] == goal * 670')
    source = replace(source, 'os.open("fold0",', 'os.open("fold1",')
    source = replace(source, 'fold = run / "fold0"', 'fold = run / "fold1"')
    source = replace(source, 'ND039_FOLD="0",', 'ND039_FOLD="1",')
    source = replace(source, '[e for e in range(1, 6) for _ in range(869)]',
                     '[e for e in range(1, 6) for _ in range(865)]')
    source = replace(source, 'config["fold"] == config["test_calls"] == 0',
                     'config["fold"] == 1 and config["test_calls"] == 0')
    source = replace(source, 'config["train_windows"] == 6947 and config["val_windows"] == 778',
                     'config["train_windows"] == 6920 and config["val_windows"] == 670')
    source = replace(source, 'config["updates_per_epoch"] == 869',
                     'config["updates_per_epoch"] == 865')
    source = replace(source, f'authority["scope"] == {fresh.SCOPE!r}',
                     f'authority["scope"] == {FOLD1_SCOPE!r}')
    source = replace(source, 'count = 4345', 'count = 4325')
    source = replace(source, 'config.update(task_id="M1-2",', f'config.update(task_id={task_id!r},')
    source = replace(
        source,
        '"fold": 0, "worker_module": str(WORKER)',
        '"fold": 1, "worker_module": str(WORKER)',
    )

    if with_aux:
        source = replace(
            source,
            f"config[\"m1_calibration_plan_sha256\"] == {fresh.PLAN_SHA!r}",
            f"config[\"m1_calibration_plan_sha256\"] == {cal_plan_sha!r}",
        )
    else:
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
            and config["head_base_lr"] == authority["head_base_lr"] == {HEAD_LR!r},
            "FIFO8 fold1 initialization or head_base_lr differs")
""" + source[auth_end:]

    compile(source, BROKER, "exec")
    return source


def stage(arm):
    spec, _, _ = arm_paths(arm)
    release, state, dest, view = spec["release"], spec["state"], spec["dest"], spec["view"]
    check(not any(p.exists() for p in (release, state, dest, Path(view))),
          f"Use fresh fold1 output paths for {arm}")

    pins_path = CONTROL_RELEASE / "review-release-pins.json"
    pins = read(pins_path)["files"]
    for name, expected in pins.items():
        path = CONTROL_RELEASE / name
        fresh.safe_file(path)
        check(path.stat().st_size == expected["bytes"] and sha(path) == expected["sha256"],
              f"Control release drift: {name}")

    folds = read(CONTROL_RELEASE / "input/ND-029/fold-window-references.json")["recording-bridge"]["1"]
    index = read(CONTROL_RELEASE / "input/ND-029/recording-bridge-index.json")["windows"]

    now_iso = datetime.now(timezone.utc).isoformat()
    base_draft = read(CONTROL_RELEASE / "identity/split-draft.json")
    draft, approval, _ = build_fold1_signoff(base_draft, now_iso)

    config = read(CONTROL_RELEASE / CONFIG)
    config.update(FOLD1_GEOM)
    config["head_base_lr"] = HEAD_LR

    cal_plan_obj = None
    cal_plan_sha = None
    if spec["with_aux"]:
        cal_plan_obj = build_fold1_calibration_plan(index, folds)
        cal_plan_bytes = (json.dumps(cal_plan_obj, indent=2, allow_nan=False) + "\n").encode("utf-8")
        cal_plan_sha = hashlib.sha256(cal_plan_bytes).hexdigest()
        config["m1_calibration_plan_sha256"] = cal_plan_sha
        config["aux_head_base_lr"] = AUX_HEAD_LR
        config["m1_auxiliary_weight"] = CONTROL_WEIGHT
    else:
        config.pop("m1_calibration_plan_sha256", None)
        config.pop("m1_auxiliary_weight", None)
        config.pop("aux_head_base_lr", None)

    worker_src = (CONTROL_RELEASE / WORKER).read_text()
    if not spec["with_aux"]:
        worker_src = render_worker_fifo8(worker_src)
    broker_src = render_broker(
        (CONTROL_RELEASE / BROKER).read_text(),
        with_aux=spec["with_aux"],
        task_id=spec["task_id"],
        cal_plan_sha=cal_plan_sha,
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
        ('RUN = STATE/"runs"/REQUEST/"fold0"', 'RUN = STATE/"runs"/REQUEST/"fold1"'),
        ("PER_EPOCH = 869", "PER_EPOCH = 865"),
        ("MAX_STEPS = 4345", "MAX_STEPS = 4325"),
        ("(0, 1, MAX_STEPS)", "(1, 1, MAX_STEPS)"),
        (f"--unit={seed1_ablation.UNIT}-live-wandb", f"--unit={spec['unit']}-live-wandb"),
        (f"--unit={seed1_ablation.UNIT}-live-feed", f"--unit={spec['unit']}-live-feed"),
        ("RuntimeMaxSec=14900", "RuntimeMaxSec=22200"),
        ("time.monotonic() + 14850", "time.monotonic() + 22100"),
    ):
        live = replace(live, before, after)
    compile(live, f"live_wandb_fold1_{arm}.py", "exec")

    (state / "claims").mkdir(mode=0o700, parents=True)
    state.chmod(0o711)
    (state / "runs").mkdir(mode=0o711)
    shutil.copytree(CONTROL_RELEASE, release,
                    ignore=shutil.ignore_patterns(pins_path.name, "release-authority.json"))
    (release / CONFIG).unlink()
    write(release / CONFIG, config)
    (release / WORKER).write_text(worker_src)
    (release / BROKER).write_text(broker_src)
    p_draft = release / "identity/split-draft.json"
    if p_draft.exists():
        p_draft.unlink()
    write(p_draft, draft)
    approval["draft_sha256"] = sha(p_draft)
    p_app = release / "identity/split-approval.json"
    if p_app.exists():
        p_app.unlink()
    write(p_app, approval)
    if spec["with_aux"]:
        p = release / "input/ND-029/m1-calibration-plan.json"
        if p.exists():
            p.unlink()
        write(p, cal_plan_obj)
        check(sha(p) == cal_plan_sha, "Calibration plan sha256 mismatch after write")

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
    (state / f"live_wandb_fold1_{arm}.py").write_text(live)
    for src in (Path(__file__), EXP / "run_head_lr_ablation.py", CONTROL_STATE / "fresh_seed1_e05.py",
                CONTROL_STATE / "formal_release.py", EXP / "wandb_supervised.py"):
        shutil.copyfile(src, state / src.name)
    for path in state.iterdir():
        if path.is_file():
            path.chmod(0o444)
    print(f"Staged fold1 seed 1 arm={arm} (head_base_lr={HEAD_LR}, with_aux={spec['with_aux']}, steps=4325)", flush=True)


def check_wandb(arm):
    spec, _, _ = configure(arm)
    state = spec["state"]
    synthetic = state / f"wandb-fixture-{arm}"
    synthetic.mkdir()
    used_lr = (lambda s: [s * 1e-6, s * 2e-6, s * 7.9e-6]) if spec["with_aux"] else (lambda s: [s * 1e-6, s * 2e-6])
    (synthetic / "updates.jsonl").write_text("".join(json.dumps(dict(
        global_step=s, finite=True, weighted_loss=2 / s, used_lr=used_lr(s)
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
        scope=FOLD1_SCOPE,
        split_signoff_sha256=sha(release / "identity/split-approval.json"),
        initial_parameter_sha256=INIT_SHA,
        approved_at=now.isoformat(),
        expires_utc=(now + timedelta(seconds=SUPERVISOR_SECONDS + 300)).isoformat(),
        supervisor_seconds=SUPERVISOR_SECONDS,
        worker_seconds=WORKER_SECONDS,
        verify_seconds=VERIFY_SECONDS,
        recorded_confirmation=(
            f"批准 fold1 seed 1 同起跑线配对验证（arm={arm}, head_base_lr=2.0e-4, 5 轮 / 4,325 步, 每轮验证 670 窗, test_calls=0, W&B 离线记录）。"
        ),
        unit_sha256=preflight["unit_sha256"],
        platform=preflight["platform"],
        release_pins_sha256=preflight["release_sha256"],
        head_base_lr=HEAD_LR,
        wandb_preflight_sha256=sha(state / "wandb-preflight.json"),
    )
    if spec["with_aux"]:
        authority["aux_head_base_lr"] = AUX_HEAD_LR
    else:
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


def run(arm):
    import time

    spec, run_dir, claim_dir = configure(arm)
    start(arm)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and not (run_dir / "config.json").exists() and not (claim_dir / "final.json").exists():
        time.sleep(2)
    if (run_dir / "config.json").exists() and not (claim_dir / "final.json").exists():
        live = subprocess.run(["/usr/bin/python3", "-B", str(spec["state"] / f"live_wandb_fold1_{arm}.py"), "launch"])
        print(f"W&B live-view ({arm}) launch exit {live.returncode}", flush=True)
    fresh.monitor()


if __name__ == "__main__":
    check(os.geteuid() == 0 and len(sys.argv) == 3 and sys.argv[2] in ARMS, "Usage: <action> <fifo8|m1_2>")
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
