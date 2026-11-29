"""Verify the authorized continuation and compare the same five epochs."""

import json
import math

import numpy as np

from review_epoch1 import EXP, HISTORICAL, METRICS, check, pooled_f1, read, score, sha, updates


RUN = EXP / "evidence/formal-epoch5"
E01 = EXP / "evidence/formal-epoch1"
EPOCHS = tuple(range(1, 6))
STAGES = ("W", "N1", "N2", "N3", "REM")


def load_predictions(root, epoch):
    with np.load(root / f"val-e{epoch:02d}.npz", allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in ("window_indices", "valid", "y_true", "y_pred", "prob", "written")}
    mask = arrays["valid"]
    prob = arrays["prob"][mask]
    check(mask.shape == (778, 20) and mask.dtype == bool and int(mask.sum()) == 15415
          and arrays["written"].all() and np.array_equal(mask, arrays["y_true"] != -100), "Validation mask")
    check(np.isfinite(prob).all() and np.allclose(prob.sum(-1), 1, atol=1e-6)
          and np.array_equal(prob.argmax(-1), arrays["y_pred"][mask]), "Invalid saved prediction")
    return arrays


def training_contract():
    check(all(sha(RUN/name) == digest for name, digest in read(RUN/"sha256.json").items()), "Evidence hash mismatch")
    final, scope, summary, resume, config, latest, prior, target = (
        read(path) for path in (RUN/"final.json", RUN/"release-authority.json", RUN/"summary.json",
                               RUN/"resume-validation.json", RUN/"config.json", RUN/"latest.json",
                               E01/"latest.json", RUN/"target-verification.json"))
    check(final["status"] == target["status"] == "PASS" and final["automatic_retries"] == 0
          and final["approval_sha256"] == sha(RUN/"release-authority.json"), "Broker did not settle PASS")
    check(target["profile"] == "target-read-only" and target["bad"] == 0
          and target["manifest_sha256"] == scope["manifest_sha256"], "Target identity")
    check((resume["restored_epoch"], resume["next_epoch"], resume["global_step"], resume["replayed_updates"],
           resume["checkpoint_loads"], resume["sha256"]) == (1, 2, 869, 0, 1, prior["sha256"]), "Resume boundary")
    check(resume["rng_restored"] == ["python", "numpy", "torch_cpu", "torch_cuda", "shuffle"], "Missing RNG state")
    check(summary["completed_epochs"] == summary["current_epoch"] == 5 and summary["phase"] == "epoch_complete"
          and summary["actual_optimizer_steps"] == summary["global_step"] == 4345
          and summary["test_calls"] == 0 and summary["checkpoint_loads"] == 1, "Unexpected scope")
    check(summary["counts"] == dict(train_forward=34735, train_backward=34735, val_forward=3890,
                                   val_attempts=5, test_calls=0), "Cumulative counters")
    check(latest["global_step"] == 4345 and latest["phase"] == "epoch_complete"
          and latest["sha256"] == final["worker_receipt"]["checkpoint"]["sha256"], "Final checkpoint boundary")
    check(config == dict(read(E01/"config.json"), max_epochs=5, max_updates=4345), "Training settings changed")
    for name in ("metrics-e01.json", "val-e01.npz", "order-e01.npy", "initial-parameters.json"):
        check(sha(RUN/name) == sha(E01/name), f"Epoch 1 artifact changed: {name}")
    check((RUN/"updates.jsonl").read_bytes().startswith((E01/"updates.jsonl").read_bytes()), "Epoch 1 journal")
    historic = [row for row in updates(HISTORICAL) if int(row["epoch"]) <= 5]
    rows = updates(RUN)
    check(len(rows) == len(historic) == 4345, "Unexpected number of journal rows")
    for number, (a, b) in enumerate(zip(historic, rows), 1):
        check(b["global_step"] == number and b["finite"]
              and math.isfinite(b["weighted_loss"]) and math.isfinite(b["grad_norm"])
              and all(a[k] == b[k] for k in ("epoch", "cursor", "sequences", "valid", "used_lr",
                                            "next_lr", "scheduler_last_epoch")), f"Step {number} differs")
        check(b["execution_segment"] == (1 if number <= 869 else 2), "Unexpected execution segment")
    for epoch in EPOCHS:
        check(sha(RUN/f"order-e{epoch:02d}.npy") == sha(HISTORICAL/f"order-e{epoch:02d}.npy"), "Shuffle differs")
        check(rows[869*epoch-1]["optimizer_steps"]["forecast_auxiliary.out.weight"] == 869*epoch,
              "Forecast optimizer state did not follow the schedule")
    check(not any(RUN.glob("*-e06.*")), "Unexpected sixth epoch output")
    return {"checkpoint_in": resume["sha256"], "checkpoint_out": latest["sha256"], "start_step": 869,
            "end_step": 4345, "new_updates": 3476, "new_validation_calls": 4,
            "test_calls": 0, "wall_seconds": summary["scope_wall_seconds"]}


def paired(reference, candidate, subjects):
    individuals, matrices = {}, [[], []]
    for name in sorted(set(subjects)):
        s0, s1 = (score(data, subjects != name) for data in (reference, candidate))
        individuals[name] = s1["macro_f1"] - s0["macro_f1"]
        for collection, value in zip(matrices, (s0, s1)):
            collection.append(value["confusion"])
    count = len(individuals)
    check(count == 6, "Validation cohort size changed")
    draws = np.random.default_rng(20261118).integers(0, count, (2000, count))
    before, after = (pooled_f1(np.asarray(array)[draws].sum(axis=1)) for array in matrices)
    s0, s1 = score(reference), score(candidate)
    return dict(fifo8=s0, m1_2=s1, delta={key: s1[key]-s0[key] for key in METRICS},
                paired_subject_macro_f1=individuals, ci95=np.quantile(after-before, [.025, .975]).tolist())


def comparison():
    metadata = read(RUN/"val-source-map.json")
    check(metadata == read(HISTORICAL/"val-source-map.json"), "Fold validation source map")
    subjects = np.array([row["subject"] for row in metadata])
    anchor = load_predictions(HISTORICAL, 1)
    epoch_rows = {}
    for epoch in EPOCHS:
        arrays = [load_predictions(root, epoch) for root in (HISTORICAL, RUN)]
        for array in arrays:
            check(all(np.array_equal(array[key], anchor[key]) for key in ("window_indices", "valid", "y_true")),
                  f"Epoch {epoch} validation positions differ")
        resources = {}
        row = paired(*arrays, subjects)
        for name, root in (("fifo8", HISTORICAL), ("m1_2", RUN)):
            saved = read(root/f"metrics-e{epoch:02d}.json")
            check(all(math.isclose(row[name][k], saved[k], abs_tol=1e-12) for k in METRICS), "Metric mismatch")
            resources[name] = {k: saved[k] for k in ("epoch_wall_seconds", "peak_allocated_bytes", "peak_reserved_bytes")}
        epoch_rows[epoch] = dict(row, resources=resources)
    chosen = {name: max(EPOCHS, key=lambda epoch: epoch_rows[epoch][name]["val_kappa"])
              for name in ("fifo8", "m1_2")}
    check(read(RUN/"best.json")["best"]["epoch"] == chosen["m1_2"], "Stored selection differs")
    selected = paired(load_predictions(HISTORICAL, chosen["fifo8"]),
                      load_predictions(RUN, chosen["m1_2"]), subjects)
    return dict(epochs=epoch_rows, best_epochs=chosen, best_within_five=selected,
                bootstrap_samples=2000, bootstrap_seed=20261118, validation_positions=15415)


if __name__ == "__main__":
    result = dict(status="PASS", training=training_contract(), **comparison())
    with (RUN/"epoch5-review.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    for epoch, row in result["epochs"].items():
        print(epoch, row["fifo8"]["macro_f1"], row["m1_2"]["macro_f1"],
              row["fifo8"]["val_kappa"], row["m1_2"]["val_kappa"], row["ci95"])
    print("selected", json.dumps(dict(epochs=result["best_epochs"], delta=result["best_within_five"]["delta"],
                                     ci95=result["best_within_five"]["ci95"])))
