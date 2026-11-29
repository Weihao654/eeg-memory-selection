"""Compare N1 ranking from the three archived fold0 seed 1 epoch-five predictions."""

import json
from itertools import combinations

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

from review_epoch1 import check, read, sha
from review_weight_ablation import GROUPS, N1, RUN, load_predictions


EPOCH = 5
STAGES = {"W": 0, "N2": 2, "REM": 4}
FPR_CAPS = {"2pct": .02, "5pct": .05}
FILES = ("val-e05.npz", "val-source-map.json")
OUTPUT = RUN/"n1-subject-diagnostic.json"


def metrics(labels, probabilities):
    positive = labels == N1
    n1_count, non_n1_count = int(positive.sum()), int((~positive).sum())
    check(n1_count > 0 and non_n1_count > 0, "Both binary classes are required")
    ap = {}
    for stage, code in STAGES.items():
        eligible = positive | (labels == code)
        check(np.any(labels == code), f"Missing {stage} support")
        p_n1, p_other = probabilities[eligible][:, [N1, code]].T
        denominator = p_n1 + p_other
        margin = np.divide(p_n1, denominator, out=np.full_like(p_n1, .5), where=denominator > 0)
        ap[stage] = float(average_precision_score(positive[eligible], margin))
    fpr, recall, _ = roc_curve(positive, probabilities[:, N1], drop_intermediate=False)
    fp = np.rint(fpr * non_n1_count).astype(int)
    tp = np.rint(recall * n1_count).astype(int)
    matched = {}
    for name, cap in FPR_CAPS.items():
        allowed = np.flatnonzero(fp <= int(cap * non_n1_count))
        # On a tie in true positives, retain the operating point with fewer false positives.
        point = allowed[np.argmax(tp[allowed])]
        matched[name] = dict(recall=float(recall[point]), achieved_fpr=float(fpr[point]),
                             true_positive=int(tp[point]), false_positive=int(fp[point]),
                             max_false_positive=int(cap * non_n1_count))
    return dict(pairwise_ap=ap, matched_fpr=matched)


def diagnostic():
    anchor = load_predictions(GROUPS["fifo8"], EPOCH)
    mask = anchor["valid"]
    labels = anchor["y_true"][mask]
    metadata = read(GROUPS["fifo8"]/FILES[1])
    check([row["index"] for row in metadata] == anchor["window_indices"].tolist(), "Source map order")
    people = np.broadcast_to(np.array([row["subject"] for row in metadata])[:, None], mask.shape)[mask]
    roster = sorted(set(people))
    check((len(labels), int((labels == N1).sum()), len(roster)) == (15415, 1905, 6), "Cohort mismatch")
    archive_hashes, scores = {}, {}
    for group, root in GROUPS.items():
        digests = {name: sha(root/name) for name in FILES}
        archive_hashes[group] = digests
        if group != "fifo8":
            historical = read(root/"sha256.json")
            check(all(historical[name] == digest for name, digest in digests.items()), f"Archive drift for {group}")
        check(read(root/FILES[1]) == metadata, f"Source map differs for {group}")
        arrays = anchor if group == "fifo8" else load_predictions(root, EPOCH)
        check(all(np.array_equal(arrays[k], anchor[k]) for k in ("window_indices", "valid", "y_true")),
              f"Prediction positions differ for {group}")
        scores[group] = arrays["prob"][mask].astype(np.float64)

    def evaluate(keep):
        selected = labels[keep]
        return dict(support={stage: int((selected == code).sum())
                             for stage, code in {**STAGES, "N1": N1}.items()},
                    non_n1=int((selected != N1).sum()),
                    groups={group: metrics(selected, probability[keep]) for group, probability in scores.items()})

    return dict(status="PASS", fold=0, seed=1, epoch=EPOCH, prediction_rows_read=3*len(labels),
                model_forwards=0, optimizer_updates=0, validation_calls=0, test_calls=0,
                inputs_sha256=archive_hashes, fpr_caps=FPR_CAPS, subjects=roster,
                pooled=evaluate(np.ones(len(labels), dtype=bool)),
                by_subject={person: evaluate(people == person) for person in roster},
                leave_one_out={person: evaluate(people != person) for person in roster},
                leave_two_out={"+".join(pair): evaluate(~np.isin(people, pair))
                               for pair in combinations(roster, 2)})


if __name__ == "__main__":
    result = diagnostic()
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"PASS: {result['prediction_rows_read']} prediction rows, six participants and three paired groups")
