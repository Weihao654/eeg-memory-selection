"""Recompute the seed 1 M1-2 comparison from the five paired validation exports."""

import json
import math

import numpy as np

from review_epoch1 import EXP, METRICS, WORKSPACE, check, read, sha, updates
from review_epoch5 import EPOCHS, load_predictions, paired
from wandb_supervised import metrics_from_run


RUN = EXP / "evidence/formal-seed1-epoch5"
BASELINE = WORKSPACE / "m1_fifo8_baseline_fold0_seed1/results/ND-036"
SEED0 = EXP / "evidence/formal-epoch5"


def verify_run(run=RUN, *, expected_weight=None):
    check(all(sha(run/name) == digest for name, digest in read(run/"sha256.json").items()), "Evidence digest mismatch")
    authority, final, summary, target, initial, calibration, latest, config = (
        read(run/name) for name in ("release-authority.json", "final.json", "summary.json",
                                    "target-verification.json", "initial-parameters.json",
                                    "m1-calibration.json", "latest.json", "config.json"))
    check(final["status"] == target["status"] == "PASS" and final["automatic_retries"] == 0
          and final["approval_sha256"] == sha(run/"release-authority.json")
          and final["identity"]["release_pins_sha256"] == sha(run/"review-release-pins.json"),
          "Protected settlement differs")
    check(target["profile"] == "target-read-only" and target["bad"] == 0
          and target["manifest_sha256"] == authority["manifest_sha256"], "Dataset verification differs")
    check((config["fold"], config["init_seed"], config["shuffle_seed"], initial["seed"],
           initial["global_step"], summary["checkpoint_loads"]) == (0, 1, 1, 1, 0, 0),
          "Run is not the approved fresh initialization")
    check(initial["sha256"] == authority["initial_parameter_sha256"]
          == read(BASELINE/"initial-parameters.json")["sha256"]
          == calibration["shared_parameter_sha256"], "Shared initialization differs")
    if expected_weight is None:
        expected_weight = read(EXP/"evidence/training-smoke/m1-calibration.json")["weight"]
    check(calibration["target_vectors"] == 1536 and calibration["optimizer_updates"] == 0
          and calibration["mode"] == "train_only_moments_frozen_weight"
          and calibration["weight"] == config["m1_auxiliary_weight"] == expected_weight,
          "Calibration differs")
    check(summary["completed_epochs"] == summary["current_epoch"] == 5 and summary["phase"] == "epoch_complete"
          and summary["actual_optimizer_steps"] == summary["global_step"] == latest["global_step"] == 4345
          and summary["test_calls"] == 0 and summary["counts"] == dict(
              train_forward=34735, train_backward=34735, val_forward=3890, val_attempts=5, test_calls=0)
          and latest["sha256"] == final["worker_receipt"]["checkpoint"]["sha256"], "Run budget or checkpoint differs")
    check((config["total_updates"], config["warmup_updates"], config["cosine_updates"]) == (17380, 2607, 14773),
          "Original twenty-epoch schedule differs")
    reference = [row for row in updates(BASELINE) if row["epoch"] <= 5]
    candidate = updates(run)
    check(len(reference) == len(candidate) == 4345, "Update journal length differs")
    keys = ("epoch", "cursor", "sequences", "valid", "used_lr", "next_lr", "scheduler_last_epoch")
    for step, (before, after) in enumerate(zip(reference, candidate), 1):
        check(before["global_step"] == after["global_step"] == step and after["finite"]
              and all(math.isfinite(after[key]) for key in ("weighted_loss", "grad_norm"))
              and all(before[key] == after[key] for key in keys), f"Paired training contract differs at step {step}")
    for epoch in EPOCHS:
        step = 869 * epoch
        name = f"order-e{epoch:02d}.npy"
        check(sha(run/name) == sha(BASELINE/name), f"Epoch {epoch} window order differs")
        check(candidate[step-1]["optimizer_steps"]["forecast_auxiliary.out.weight"] == step,
              f"Epoch {epoch} auxiliary optimizer state differs")
    check(not any(run.glob("*-e06.*")), "Unexpected sixth epoch artifact")
    receipt = read(run/"wandb-final.json") if (run/"wandb-final.json").exists() else {"status": "MISSING"}
    if receipt["status"] == "PASS":
        check(sha(run/receipt["file"]) == receipt["sha256"]
              and receipt["steps"] == len(metrics_from_run(run, 5, 869)) == 4345
              and receipt["validation_points"] == 5, "W&B evidence differs")
    return dict(checkpoint_sha256=latest["sha256"], completed_epochs=5, updates=4345,
                validation_calls=5, validation_windows=778, test_calls=0,
                wall_seconds=summary["scope_wall_seconds"], peak_allocated_bytes=summary["peak_allocated_bytes"],
                wandb=receipt)


def compare():
    metadata = read(RUN/"val-source-map.json")
    check(metadata == read(BASELINE/"val-source-map.json"), "Validation source map differs")
    subjects = np.array([row["subject"] for row in metadata])
    anchor = load_predictions(BASELINE, 1)
    epochs = {}
    for epoch in EPOCHS:
        arrays = [load_predictions(root, epoch) for root in (BASELINE, RUN)]
        for array in arrays:
            check(all(np.array_equal(array[key], anchor[key]) for key in ("window_indices", "valid", "y_true")),
                  f"Epoch {epoch} validation positions differ")
        epoch_result = paired(*arrays, subjects)
        for group, root in (("fifo8", BASELINE), ("m1_2", RUN)):
            saved = read(root/f"metrics-e{epoch:02d}.json")
            check(all(math.isclose(epoch_result[group][name], saved[name], abs_tol=1e-12)
                      for name in METRICS), f"Epoch {epoch} saved metric differs for {group}")
        epochs[epoch] = epoch_result
    chosen = {group: max(EPOCHS, key=lambda epoch: epochs[epoch][group]["val_kappa"])
              for group in ("fifo8", "m1_2")}
    check(read(RUN/"best.json")["best"]["epoch"] == chosen["m1_2"], "Checkpoint selection differs")
    selected = paired(load_predictions(BASELINE, chosen["fifo8"]), load_predictions(RUN, chosen["m1_2"]), subjects)
    seed0 = read(SEED0/"epoch5-review.json")
    check(seed0["status"] == "PASS", "Prior seed 0 comparison has not settled")
    prior, current = seed0["epochs"]["5"]["delta"]["macro_f1"], epochs[5]["delta"]["macro_f1"]
    average = (prior + current) / 2
    return dict(epochs=epochs, best_epochs=chosen, best_within_five=selected,
                fixed_epoch5_macro_f1_delta_by_seed={"0": prior, "1": current},
                both_seed_deltas_positive=prior > 0 and current > 0, mean_delta=average,
                advancement_gate=prior > 0 and current > 0 and average >= 0.005,
                bootstrap_samples=2000, bootstrap_seed=20261118, validation_positions=15415)


if __name__ == "__main__":
    result = dict(status="PASS", training=verify_run(), **compare())
    with (RUN/"epoch5-review.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print(json.dumps({key: result[key] for key in ("fixed_epoch5_macro_f1_delta_by_seed", "mean_delta", "advancement_gate")}))
