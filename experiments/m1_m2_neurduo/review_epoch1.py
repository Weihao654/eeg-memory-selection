"""Verify and compare the settled M1-2 epoch with the historical FIFO8 epoch."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score


EXP = Path(__file__).resolve().parent
WORKSPACE = EXP.parents[2]
HISTORICAL = WORKSPACE / "neurduo_reproduction/results/ND-036"
REPEAT = WORKSPACE / "nd055_candidate_20261118_r3/r3-fold0-epoch1-20261118-01"
RUN = EXP / "evidence/formal-epoch1"
LABELS = list(range(5))
METRICS = ("macro_f1", "val_kappa", "accuracy")


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predictions(root):
    with np.load(root / "val-e01.npz", allow_pickle=False) as data:
        expected = {"window_indices": (778,), "y_true": (778, 20), "y_pred": (778, 20),
                    "prob": (778, 20, 5), "valid": (778, 20), "written": (778,)}
        check(all(data[k].shape == shape for k, shape in expected.items()), "Validation shape")
        arrays = {k: data[k] for k in expected}
    keep = arrays["valid"]
    prob = arrays["prob"][keep]
    check(keep.dtype == bool and int(keep.sum()) == 15415 and arrays["written"].all(), "Incomplete validation")
    check(np.isfinite(prob).all() and np.allclose(prob.sum(-1), 1., atol=1e-6)
          and np.array_equal(prob.argmax(-1), arrays["y_pred"][keep])
          and np.array_equal(keep, arrays["y_true"] != -100), "Invalid validation probabilities or mask")
    return arrays


def score(data, excluded=None):
    keep = data["valid"]
    if excluded is not None:
        keep = keep & ~excluded[:, None]
    truth, guess = (data[k][keep] for k in ("y_true", "y_pred"))
    return dict(accuracy=float((truth == guess).mean()),
                macro_f1=float(f1_score(truth, guess, labels=LABELS, average="macro", zero_division=0)),
                val_kappa=float(cohen_kappa_score(truth, guess, labels=LABELS)),
                class_f1=f1_score(truth, guess, labels=LABELS, average=None, zero_division=0).tolist(),
                confusion=confusion_matrix(truth, guess, labels=LABELS).tolist(),
                predicted=np.bincount(guess, minlength=5).tolist(), valid=len(truth))


def pooled_f1(cms):
    denominator = cms.sum(-1) + cms.sum(-2)
    numerator = 2 * np.diagonal(cms, axis1=-2, axis2=-1)
    return np.divide(numerator, denominator, out=np.zeros(denominator.shape, dtype=np.float64),
                     where=denominator != 0).mean(-1)


def updates(root):
    return [json.loads(line) for line in (root / "updates.jsonl").read_text().splitlines()]


def verify_training():
    check(all(sha(RUN / name) == expected for name, expected in read(RUN / "sha256.json").items()),
          "Evidence hashes")
    authority, final, summary, cfg, target, initial = (
        read(RUN / name) for name in ("release-authority.json", "final.json", "summary.json", "config.json",
                                     "target-verification.json", "initial-parameters.json"))
    check(final["status"] == "PASS" and final["phase"] == "epoch" and final["automatic_retries"] == 0
          and final["approval_sha256"] == sha(RUN / "release-authority.json"), "Broker settlement")
    check(final["worker_receipt"]["global_step"] == 869 and final["worker_receipt"]["test_calls"] == 0,
          "Broker update count")
    check(summary["status"] == "COMPLETED_EPOCH_CAP_PENDING_WORK_REVIEW" and summary["current_epoch"] == 1
          and summary["completed_epochs"] == 1 and summary["global_step"] == summary["actual_optimizer_steps"] == 869
          and summary["cursor"] == 6947 and summary["checkpoint_loads"] == summary["test_calls"] == 0
          and summary["counts"]["val_attempts"] == 1 and summary["counts"]["val_forward"] == 778,
          "Unexpected scope")
    check(target["status"] == "PASS" and target["profile"] == "target-read-only"
          and target["manifest_sha256"] == authority["manifest_sha256"] and target["bad"] == 0,
          "Data verification")
    check((initial["global_step"], initial["seed"], cfg["fold"], cfg["init_seed"]) == (0, 0, 0, 0)
          and initial["sha256"] == read(REPEAT / "initial-parameters.json")["sha256"]
          and cfg["m1_calibration_sha256"] == sha(EXP / "evidence/training-smoke/m1-calibration.json"),
          "Fresh shared initialization or calibration mismatch")

    current, baseline, repeated = (np.load(root / "order-e01.npy", allow_pickle=False)
                                   for root in (RUN, HISTORICAL, REPEAT))
    check(current.shape == (6947,) and len(set(current.tolist())) == 6947 and np.array_equal(current, baseline)
          and np.array_equal(current, repeated), "Training order differs")
    history = [row for row in updates(HISTORICAL) if row["epoch"] == 1]
    rows = updates(RUN)
    check(len(rows) == len(history) == 869 and sum(x["valid"] for x in rows) == 137800
          and rows[-1]["sequences"] == 3, "Training counts")
    for step, (left, right) in enumerate(zip(history, rows), 1):
        check(right["global_step"] == step and right["finite"] and math.isfinite(right["weighted_loss"])
              and math.isfinite(right["grad_norm"]) and all(left[k] == right[k] for k in
                  ("cursor", "valid", "sequences", "used_lr", "next_lr", "scheduler_last_epoch")),
              f"Training step mismatch at {step}")
    check(rows[0]["optimizer_steps"]["forecast_auxiliary.out.weight"] == 1
          and rows[-1]["optimizer_steps"]["forecast_auxiliary.out.weight"] == 869,
          "Forecast optimizer counter")
    return authority["release_pins_sha256"]


def compare():
    historical, repeat, candidate = (predictions(root) for root in (HISTORICAL, REPEAT, RUN))
    metadata = read(RUN / "val-source-map.json")
    check(metadata == read(HISTORICAL / "val-source-map.json"), "Validation source map")
    for key in ("window_indices", "valid", "y_true"):
        check(np.array_equal(historical[key], repeat[key]) and np.array_equal(historical[key], candidate[key]),
              f"Validation pairing differs on {key}")
    check(np.array_equal(historical["y_pred"], repeat["y_pred"]), "Historical rerun category mismatch")
    scores = {name: score(data) for name, data in (("fifo8", historical), ("m1_2", candidate))}
    for name, root in (("fifo8", HISTORICAL), ("m1_2", RUN)):
        expected = read(root / "metrics-e01.json")
        check(all(math.isclose(scores[name][key], expected[key], abs_tol=1e-12) for key in METRICS),
              "Stored metrics differ from predictions")
    subjects = np.array([w["subject"] for w in metadata])
    check([w["index"] for w in metadata] == candidate["window_indices"].tolist(), "Window metadata order")
    unique = sorted(set(subjects))
    check(len(unique) == 6, "Validation subject count")
    paired, matrices = {}, [[], []]
    for name in unique:
        a, b = (score(data, subjects != name) for data in (historical, candidate))
        paired[name] = dict(fifo8=a, m1_2=b, f1_delta=b["macro_f1"] - a["macro_f1"])
        matrices[0].append(a["confusion"])
        matrices[1].append(b["confusion"])
    draws = np.random.default_rng(20261118).integers(0, len(unique), (2000, len(unique)))
    before, after = (pooled_f1(np.asarray(arr)[draws].sum(1)) for arr in matrices)
    return dict(scores=scores, delta={key: scores["m1_2"][key] - scores["fifo8"][key] for key in METRICS},
                subject_paired_macro_f1_ci95=np.quantile(after-before, [.025, .975]).tolist(),
                bootstrap_samples=2000, bootstrap_seed=20261118, subjects=paired)


if __name__ == "__main__":
    release = verify_training()
    review = compare()
    resources = {}
    for name, root in (("fifo8_historical", HISTORICAL), ("fifo8_same_host", REPEAT), ("m1_2", RUN)):
        metrics = read(root / "metrics-e01.json")
        resources[name] = {key: metrics[key] for key in ("epoch_wall_seconds", "train_seconds", "validation_seconds",
                                                       "peak_allocated_bytes", "peak_reserved_bytes")}
    review.update(status="PASS", optimizer_updates=869, train_windows=6947, paired_positions=15415,
                  validation_calls=1, validation_windows=778, test_calls=0, automatic_retries=0,
                  release_sha256=release, resources=resources, same_order_init_and_lr=True)
    with (RUN / "epoch1-review.json").open("x", encoding="utf-8") as file:
        json.dump(review, file, indent=2, allow_nan=False)
    print(json.dumps({key: review[key] for key in ("scores", "delta", "subject_paired_macro_f1_ci95", "resources")}))
