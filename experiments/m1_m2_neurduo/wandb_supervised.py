"""Write existing supervised training scalars to a local W&B transaction log."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


TRAIN = ("train/loss", "train/lr_backbone", "train/lr_head")
TRAIN_WITH_AUX = ("train/loss", "train/lr_backbone", "train/lr_head", "train/lr_aux")
VALIDATION = ("val/macro_f1", "val/kappa", "val/accuracy")
BOOKKEEPING = {"_step", "_runtime", "_timestamp"}


def train_keys(used_lr):
    if len(used_lr) == 2:
        return TRAIN
    if len(used_lr) == 3:
        return TRAIN_WITH_AUX
    raise ValueError(f"Unsupported used_lr length: {len(used_lr)}")


def metrics_from_run(root, epochs, updates_per_epoch):
    """Give the SDK only the approved scalar metrics and their step numbers."""
    rows = []
    with (root / "updates.jsonl").open(encoding="utf-8") as source:
        for step, line in enumerate(source, 1):
            update = json.loads(line)
            if update["global_step"] != step or update["finite"] is not True:
                raise ValueError(f"Invalid update journal at step {step}")
            keys = train_keys(update["used_lr"])
            rows.append(dict(zip(keys, [update["weighted_loss"], *update["used_lr"]], strict=True)))
    if len(rows) != epochs * updates_per_epoch:
        raise ValueError("Update journal does not match the requested epoch range")
    for epoch in range(1, epochs + 1):
        path = root / f"metrics-e{epoch:02d}.json"
        validation = json.loads(path.read_bytes())
        step = epoch * updates_per_epoch
        if (validation["epoch"], validation["global_step"], validation["validation"]) != (epoch, step, "COMPLETE"):
            raise ValueError(f"Validation is incomplete for epoch {epoch}")
        rows[step - 1].update(zip(VALIDATION, [validation[k] for k in ("macro_f1", "val_kappa", "accuracy")]))
    return rows


def open_offline(output):
    import os
    import wandb

    if os.environ.get("WANDB_MODE") != "offline" or os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("An offline W&B environment without API credentials is required")
    if (output / "wandb").exists():
        raise FileExistsError(output / "wandb")
    return wandb.init(project="neurduo-eeg-supervised", mode="offline", dir=str(output),
                      settings=wandb.Settings(console="off", disable_git=True, disable_code=True,
                                              x_disable_meta=True, x_disable_stats=True,
                                              x_save_requirements=False, save_code=False))


def validate_rows(rows):
    permitted = (set(TRAIN), set(TRAIN + VALIDATION), set(TRAIN_WITH_AUX), set(TRAIN_WITH_AUX + VALIDATION))
    if not all(set(row) in permitted and all(
        type(value) in (int, float) and math.isfinite(value) for value in row.values()
    ) for row in rows):
        raise ValueError("Unexpected fields or nonfinite scalars in W&B input")


def record(output, rows):
    import wandb

    if not rows:
        raise ValueError("No metrics to record")
    validate_rows(rows)
    with open_offline(output) as run:
        if run.settings.mode != "offline":
            raise RuntimeError("W&B did not initialize offline")
        for step, row in enumerate(rows, 1):
            run.log(row, step=step)
    log, = (output / "wandb").glob("offline-run-*/*.wandb")
    inspect = subprocess.run([sys.executable, "-m", "wandb", "leet", "inspect", "--json", str(log)],
                             cwd=output, text=True, capture_output=True, check=True, timeout=120)
    records = [json.loads(line) for line in inspect.stdout.splitlines() if line.strip()]
    history = [entry["history"]["item"] for entry in records if entry["type"] == "history"]
    if len(history) != len(rows):
        raise RuntimeError("W&B readback history length differs")
    for step, (expected, actual) in enumerate(zip(rows, history), 1):
        if actual["_step"] != step or {k: v for k, v in actual.items() if k not in BOOKKEEPING} != expected:
            raise RuntimeError(f"W&B metric readback differs at step {step}")
    metadata, = [entry["run"] for entry in records if entry["type"] == "run"]
    if (metadata["telemetry"]["feature"]["offline"] is not True
            or metadata["config"]["update"] != {"_wandb": {}}
            or any(entry["type"] in {"config", "stats", "files", "artifact"} for entry in records)
            or [entry["exit"]["exit_code"] for entry in records if entry["type"] == "exit"] != [0]):
        raise RuntimeError("W&B readback violates the offline metrics contract")
    train_cols = TRAIN_WITH_AUX if "train/lr_aux" in rows[0] else TRAIN
    return dict(status="PASS", file=str(log.relative_to(output)), steps=len(rows),
                validation_points=sum(VALIDATION[0] in row for row in rows),
                metrics=list(train_cols + VALIDATION), wandb_version=wandb.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Sanitized JSON scalar rows")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(record(args.output.resolve(), json.loads(args.input.read_bytes()))))
