"""Review reduced-weight seed 1 against both frozen seed-matched controls."""

import json
import math

import numpy as np
from sklearn.metrics import average_precision_score

from review_epoch1 import EXP, METRICS, check, read, score, sha
from review_epoch5 import EPOCHS, load_predictions, paired
from review_seed1_e05 import BASELINE, RUN as CONTROL, verify_run


RUN = EXP/"evidence/formal-seed1-lowweight-epoch5"
WEIGHT = 0.0006560112
GROUPS = {"fifo8": BASELINE, "original_weight": CONTROL, "reduced_weight": RUN}
N1, REM = 1, 4


def n1_metrics(data, window_mask):
    keep = data["valid"] & window_mask[:, None]
    truth = data["y_true"][keep] == N1
    predicted_stage = data["y_pred"][keep]
    predicted = predicted_stage == N1
    tp, fp = int(np.sum(truth & predicted)), int(np.sum(~truth & predicted))
    support = int(truth.sum())
    check(support > 0, "Missing N1 support")
    return dict(support=support, true_positive=tp, false_positive=fp, false_negative=support-tp,
                recall=tp/support, precision=tp/(tp+fp) if tp+fp else 0.,
                f1=2*tp/(support+tp+fp),
                average_precision=float(average_precision_score(truth, data["prob"][keep, N1])),
                to_rem=int(np.sum(truth & (predicted_stage == REM))))


def n1_delta(reference, result):
    return {key: result[key]-reference[key] for key in
            ("recall", "precision", "f1", "average_precision", "to_rem", "true_positive", "false_positive")}


def verify_isolation():
    training = verify_run(RUN, expected_weight=WEIGHT)
    original = verify_run()
    before, after = (read(root/"config.json") for root in (CONTROL, RUN))
    check(dict(before, m1_auxiliary_weight=WEIGHT) == after, "More than the auxiliary weight changed")
    calibration_before, calibration_after = (read(root/"m1-calibration.json") for root in (CONTROL, RUN))
    check(dict(calibration_before, weight=WEIGHT) == calibration_after,
          "Calibration statistics changed")
    first, second = (read(root/"review-release-pins.json")["files"] for root in (CONTROL, RUN))
    changed = {name for name, pin in second.items() if first.get(name) != pin}
    check(set(first) <= set(second) and changed == {
        "experiments/ND-055/release_broker.py", "input/ND-029/m1-training-config.json",
        "identity/m1-gradient-probe.json"}, "Unexpected release change")
    authority = read(RUN/"release-authority.json")
    probe = EXP/"evidence/gradient-probe/result.json"
    check(authority["m1_auxiliary_weight"] == WEIGHT
          and authority["gradient_probe_sha256"] == second["identity/m1-gradient-probe.json"]["sha256"] == sha(probe),
          "Ablation authority drift")
    check(training["wandb"]["status"] == "PASS", "W&B archive readback did not pass")
    return dict(reduced_weight=training, original_weight=original, weight_before=before["m1_auxiliary_weight"],
                weight_after=WEIGHT, calibration_statistics_equal=True)


def compare():
    metadata = read(BASELINE/"val-source-map.json")
    check(all(read(root/"val-source-map.json") == metadata for root in GROUPS.values()),
          "Validation source map differs")
    subjects = np.array([window["subject"] for window in metadata])
    cohort = sorted(set(subjects))
    all_windows = np.ones(len(subjects), dtype=bool)
    epochs = {}
    for epoch in EPOCHS:
        arrays = {group: load_predictions(root, epoch) for group, root in GROUPS.items()}
        anchor = arrays["fifo8"]
        check(anchor["window_indices"].tolist() == [row["index"] for row in metadata], "Source map order")
        result = {}
        for group, data in arrays.items():
            check(all(np.array_equal(anchor[k], data[k]) for k in ("window_indices", "valid", "y_true")),
                  f"Epoch {epoch} validation positions differ")
            values = score(data)
            saved = read(GROUPS[group]/f"metrics-e{epoch:02d}.json")
            check(all(math.isclose(values[key], saved[key], abs_tol=1e-12) for key in METRICS),
                  f"Epoch {epoch} saved metric differs for {group}")
            result[group] = dict(scores=values, n1=n1_metrics(data, all_windows))
        comparisons = {}
        for group in ("fifo8", "original_weight"):
            ref, current = arrays[group], arrays["reduced_weight"]
            match = paired(ref, current, subjects)
            row = dict(scores_delta=match["delta"], macro_f1_ci95=match["ci95"],
                       n1_delta=n1_delta(result[group]["n1"], result["reduced_weight"]["n1"]))
            if epoch == 5:
                row["subjects"] = {
                    name: dict(macro_f1_delta=match["paired_subject_macro_f1"][name],
                               n1=n1_delta(n1_metrics(ref, subjects == name),
                                           n1_metrics(current, subjects == name)))
                    for name in cohort}
                row["leave_one_subject_out_macro_f1_delta"] = {
                    name: score(current, subjects == name)["macro_f1"] - score(ref, subjects == name)["macro_f1"]
                    for name in cohort}
            comparisons[group] = row
        epochs[epoch] = dict(groups=result, reduced_vs=comparisons)
    selected = {group: max(EPOCHS, key=lambda e: epochs[e]["groups"][group]["scores"]["val_kappa"])
                for group in GROUPS}
    check(all(read(GROUPS[group]/"best.json")["best"]["epoch"] == selected[group]
              for group in ("original_weight", "reduced_weight")), "Stored M1-2 selection differs")
    return dict(epochs=epochs, best_epochs_within_five=selected, bootstrap_samples=2000,
                bootstrap_seed=20261118, validation_positions=15415, validation_subjects=cohort)


if __name__ == "__main__":
    result = dict(status="PASS", training=verify_isolation(), **compare())
    with (RUN/"epoch5-review.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result["epochs"][5]))
