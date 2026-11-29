"""Frozen epoch-five layerwise N1 linear readout diagnostic (P0..P3 + OrigOut)."""

import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"


DATA = Path("data/processed/sleepedf-full-v1.0/ND-028")
STAGES = {"W": 0, "N2": 2, "REM": 4}
STAGE_NAMES = ("W", "N1", "N2", "N3", "REM")
N1 = 1
FPR_CAPS = {"2pct": 0.02, "5pct": 0.05}
LAYERS = ("P0", "P1", "P2", "P3")
ALL_POSITIONS = ("P0", "P1", "P2", "P3", "OrigOut")
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
SALT = "m1-frozen-readout-v1"
PRIOR_SELECTION_SHA256 = "da293f1e50c558dcc249699c86a636d0e18a22b5789ddbad758b14a1d5dbd62d"


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def context(labels):
    return {name: sum(label == N1 and (i > 0 and labels[i - 1] == code
                                       or i + 1 < len(labels) and labels[i + 1] == code)
                      for i, label in enumerate(labels)) for name, code in STAGES.items()}


def split_hash(subject):
    return hashlib.sha256(f"{SALT}|{subject}".encode()).hexdigest()


def build_selection(prior_selection):
    """Deterministically build the 16x4=64 window list and 8-FIT/8-EVAL split."""
    by_sub = defaultdict(list)
    for row in prior_selection["label_summary"]:
        by_sub[row["subject"]].append(row)
    if len(by_sub) != 16:
        raise RuntimeError(f"Expected 16 screened subjects, got {len(by_sub)}")
    per_subject = {}
    for sub, rows in sorted(by_sub.items()):
        rem = list(rows)
        picked = []
        w1 = min([r for r in rem if r["n1_count"] > 0],
                 key=lambda r: (-r["n1_count"], -r["n1_context"]["W"], r["priority"]))
        picked.append(("n1_primary", w1))
        rem.remove(w1)
        w2 = min([r for r in rem if r["n1_count"] > 0],
                 key=lambda r: (-(r["n1_context"]["REM"] > 0), -r["n1_count"], r["priority"]))
        picked.append(("n1_secondary", w2))
        rem.remove(w2)
        w3 = min([r for r in rem if r["n1_count"] == 0],
                 key=lambda r: (0 if 0 < r["wake_count"] < 20 else (1 if r["wake_count"] == 20 else 2),
                                r["priority"]))
        picked.append(("non_n1_wake", w3))
        rem.remove(w3)
        w4 = min([r for r in rem if r["n1_count"] == 0],
                 key=lambda r: (0 if r["wake_count"] == 0 else 1, r["priority"]))
        picked.append(("non_n1_sleep", w4))
        rem.remove(w4)
        per_subject[sub] = [dict(row, slot=slot) for slot, row in picked]
    ordered = sorted(per_subject, key=split_hash)
    fit_subs = sorted(ordered[:8])
    eval_subs = sorted(ordered[8:])
    windows = []
    for role, subjects in (("fit", fit_subs), ("eval", eval_subs)):
        for sub in subjects:
            for row in per_subject[sub]:
                windows.append(dict(row, role=role))
    if len(windows) != 64 or len({w["index"] for w in windows}) != 64:
        raise RuntimeError("Expected 64 distinct windows")
    return dict(salt=SALT, fit_subjects=fit_subs, eval_subjects=eval_subs, windows=windows)


def head_geometry(model):
    """Extract classification head weight norms, biases, pairwise cosines, and margin norms."""
    import numpy as np

    weight = model.context.out.weight.detach().cpu().to(dtype=model.context.out.weight.dtype).numpy().astype(np.float64)
    bias = model.context.out.bias.detach().cpu().numpy().astype(np.float64)
    if weight.shape != (5, 256) or bias.shape != (5,):
        raise RuntimeError(f"Unexpected context.out shape: {weight.shape}, {bias.shape}")
    norms = np.linalg.norm(weight, axis=1)
    unit = weight / np.maximum(norms[:, None], 1e-12)
    cos = unit @ unit.T
    n1_vs = {}
    for idx, name in enumerate(STAGE_NAMES):
        if idx == N1:
            continue
        n1_vs[name] = dict(
            cosine=float(cos[N1, idx]),
            diff_norm=float(np.linalg.norm(weight[N1] - weight[idx])),
            bias_diff=float(bias[N1] - bias[idx]),
        )
    return dict(
        class_weight_norms={name: float(norms[i]) for i, name in enumerate(STAGE_NAMES)},
        class_biases={name: float(bias[i]) for i, name in enumerate(STAGE_NAMES)},
        n1_vs_other=n1_vs,
        cosine_matrix=[[float(v) for v in row] for row in cos],
    )


def extract_window_features(model, x, valid):
    """Single no_grad forward returning unit-level P0, P1, P2, P3 and OrigOut logits."""
    import numpy as np
    import torch

    with torch.no_grad():
        tokens, frontend = model.base.tokens_continuous(x, return_frontend=True)
        b, l = x.shape[:2]
        n_steps = model.base.n_steps
        c = model.base.C
        # frontend: [B, L*n_steps, C, token_dim] -> mean over n_steps, concat C
        p0 = frontend.view(b, l, n_steps, c, -1).mean(dim=2).reshape(b, l, -1)
        # tokens: [B*L, C*n_steps, readout_dim] -> [B, L, C, n_steps, readout_dim] -> mean over n_steps, concat C
        p1 = tokens.view(b, l, c, n_steps, -1).mean(dim=3).reshape(b, l, -1)
        # STHead readout -> [B, L, 256]
        encoded = model.st_head.readout(tokens).view(b, l, -1)
        p2 = encoded
        # StreamContextHead up to pre-classifier LayerNorm (exact match to heads.py:68-71)
        h = encoded if valid is None else encoded * valid.unsqueeze(-1).to(encoded.dtype)
        for layer, ln in zip(model.context.layers, model.context.lns):
            h = h + model.context.drop(layer(ln(h)))
        p3 = model.context.norm(h)
        logits = model.context.out(p3)
    return {
        "P0": p0[0].detach().cpu().numpy().astype(np.float32),
        "P1": p1[0].detach().cpu().numpy().astype(np.float32),
        "P2": p2[0].detach().cpu().numpy().astype(np.float32),
        "P3": p3[0].detach().cpu().numpy().astype(np.float32),
        "logits": logits[0].detach().cpu().numpy().astype(np.float64),
    }


def softmax_np(logits):
    import numpy as np

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def compute_metrics(labels, scores, *, binary=False):
    """Compute N1 AP, pairwise AP/AUROC, matched-FPR recall, and 5-class macro-F1 (when 5-class)."""
    import numpy as np
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

    labels = np.asarray(labels, dtype=np.int64)
    positive = labels == N1
    n1_count, non_n1_count = int(positive.sum()), int((~positive).sum())
    if n1_count == 0 or non_n1_count == 0:
        raise RuntimeError("Both N1 and non-N1 samples are required")

    if binary:
        p_n1_all = np.asarray(scores, dtype=np.float64)
    else:
        probs = np.asarray(scores, dtype=np.float64)
        p_n1_all = probs[:, N1]

    pairwise_ap = {}
    pairwise_auroc = {}
    for stage, code in STAGES.items():
        eligible = positive | (labels == code)
        if not np.any(labels == code):
            pairwise_ap[stage] = None
            pairwise_auroc[stage] = None
            continue
        if binary:
            margin = p_n1_all[eligible]
        else:
            p_n1, p_other = probs[eligible][:, [N1, code]].T
            denom = p_n1 + p_other
            margin = np.divide(p_n1, denom, out=np.full_like(p_n1, 0.5), where=denom > 0)
        pairwise_ap[stage] = float(average_precision_score(positive[eligible], margin))
        pairwise_auroc[stage] = float(roc_auc_score(positive[eligible], margin))

    overall_n1_ap = float(average_precision_score(positive, p_n1_all))
    overall_n1_auroc = float(roc_auc_score(positive, p_n1_all))

    fpr, recall, _ = roc_curve(positive, p_n1_all, drop_intermediate=False)
    fp = np.rint(fpr * non_n1_count).astype(int)
    tp = np.rint(recall * n1_count).astype(int)
    matched = {}
    for name, cap in FPR_CAPS.items():
        max_fp = int(cap * non_n1_count)
        allowed = np.flatnonzero(fp <= max_fp)
        point = allowed[np.argmax(tp[allowed])]
        matched[name] = dict(
            recall=float(recall[point]),
            achieved_fpr=float(fpr[point]),
            true_positive=int(tp[point]),
            false_positive=int(fp[point]),
            max_false_positive=max_fp,
        )

    out = dict(
        overall_n1_ap=overall_n1_ap,
        overall_n1_auroc=overall_n1_auroc,
        pairwise_ap=pairwise_ap,
        pairwise_auroc=pairwise_auroc,
        matched_fpr=matched,
        support={name: int((labels == i).sum()) for i, name in enumerate(STAGE_NAMES)},
        non_n1=non_n1_count,
    )
    if not binary:
        pred = np.argmax(probs, axis=-1)
        per_class = f1_score(labels, pred, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
        out["macro_f1"] = float(np.mean(per_class))
        out["class_f1"] = {name: float(per_class[i]) for i, name in enumerate(STAGE_NAMES)}
        out["n1_f1"] = float(per_class[N1])
        tp_n1 = int(np.sum((pred == N1) & (labels == N1)))
        fp_n1 = int(np.sum((pred == N1) & (labels != N1)))
        out["n1_recall"] = float(tp_n1 / n1_count)
        out["n1_precision"] = float(tp_n1 / (tp_n1 + fp_n1)) if (tp_n1 + fp_n1) > 0 else 0.0
    return out


def standardize_fit_apply(x_fit, x_eval):
    """FP64 z-score strictly using FIT split statistics (ddof=0, std floor 1e-6)."""
    import numpy as np

    xf = np.asarray(x_fit, dtype=np.float64)
    xe = np.asarray(x_eval, dtype=np.float64)
    mean = xf.mean(axis=0)
    std = np.maximum(xf.std(axis=0, ddof=0), 1e-6)
    return (xf - mean) / std, (xe - mean) / std


def _fit_logreg(x_train, y_train, c_value, *, binary=False):
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(
        C=float(c_value),
        penalty="l2",
        solver="lbfgs",
        max_iter=2000,
        class_weight=None,
        random_state=0,
    )
    y_target = (y_train == N1).astype(np.int64) if binary else y_train
    clf.fit(x_train, y_target)
    return clf


def _predict_scores(clf, x_eval, *, binary=False):
    import numpy as np

    probs = clf.predict_proba(x_eval).astype(np.float64)
    if binary:
        idx = int(np.flatnonzero(clf.classes_ == 1)[0])
        return probs[:, idx]
    full = np.zeros((len(x_eval), 5), dtype=np.float64)
    for col, cls in enumerate(clf.classes_):
        full[:, int(cls)] = probs[:, col]
    return full


def fit_and_eval_probe(x_fit, y_fit, s_fit, x_eval, y_eval, s_eval, *, binary=False):
    """Select C by subject-grouped 4-fold CV strictly inside FIT, then fit on FIT and score EVAL."""
    import numpy as np
    from sklearn.metrics import average_precision_score, f1_score

    fit_subs = sorted(set(s_fit.tolist()))
    if len(fit_subs) != 8:
        raise RuntimeError(f"Expected 8 fit subjects for 4-fold grouped CV, got {len(fit_subs)}")
    folds = [set(fit_subs[2 * i:2 * i + 2]) for i in range(4)]

    cv_scores = {}
    for c_val in C_GRID:
        oof = np.zeros(len(y_fit), dtype=np.float64) if binary else np.zeros((len(y_fit), 5), dtype=np.float64)
        for held in folds:
            val_mask = np.isin(s_fit, list(held))
            tr_mask = ~val_mask
            x_tr_z, x_va_z = standardize_fit_apply(x_fit[tr_mask], x_fit[val_mask])
            clf = _fit_logreg(x_tr_z, y_fit[tr_mask], c_val, binary=binary)
            oof[val_mask] = _predict_scores(clf, x_va_z, binary=binary)
        if binary:
            score = float(average_precision_score(y_fit == N1, oof))
        else:
            pred = np.argmax(oof, axis=-1)
            score = float(f1_score(y_fit, pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
        cv_scores[str(c_val)] = score

    # Tie-break toward smaller C (stronger regularization).
    best_c = max(C_GRID, key=lambda c: (cv_scores[str(c)], -c))
    x_fit_z, x_eval_z = standardize_fit_apply(x_fit, x_eval)
    final_clf = _fit_logreg(x_fit_z, y_fit, best_c, binary=binary)
    eval_scores = _predict_scores(final_clf, x_eval_z, binary=binary)
    return dict(
        best_c=float(best_c),
        cv_scores=cv_scores,
        eval_scores=eval_scores,
        eval_metrics=evaluate_cohort(y_eval, s_eval, eval_scores, binary=binary),
    )


def evaluate_cohort(labels, subjects, scores, *, binary=False):
    roster = sorted(set(subjects.tolist()))
    by_subject = {}
    for sub in roster:
        mask = subjects == sub
        by_subject[sub] = compute_metrics(labels[mask], scores[mask], binary=binary)
    return dict(
        pooled=compute_metrics(labels, scores, binary=binary),
        by_subject=by_subject,
    )


def evaluate_all_probes(features_by_group, labels, subjects, roles):
    """Run primary (FIT->EVAL) and symmetric cross-fit (16-subject) evaluation for all groups & layers."""
    import numpy as np

    fit_mask = roles == "fit"
    eval_mask = roles == "eval"
    out = {}
    for group, feats in features_by_group.items():
        orig_probs = softmax_np(feats["logits"])
        group_out = {
            "OrigOut": {
                "primary_eval": evaluate_cohort(labels[eval_mask], subjects[eval_mask], orig_probs[eval_mask], binary=False),
                "crossfit_16": evaluate_cohort(labels, subjects, orig_probs, binary=False),
            },
            "layers": {},
        }
        for layer in LAYERS:
            x = feats[layer]
            layer_res = {}
            for probe_name, is_bin in (("Probe5", False), ("ProbeBin", True)):
                fwd = fit_and_eval_probe(
                    x[fit_mask], labels[fit_mask], subjects[fit_mask],
                    x[eval_mask], labels[eval_mask], subjects[eval_mask],
                    binary=is_bin,
                )
                rev = fit_and_eval_probe(
                    x[eval_mask], labels[eval_mask], subjects[eval_mask],
                    x[fit_mask], labels[fit_mask], subjects[fit_mask],
                    binary=is_bin,
                )
                cf_scores = np.zeros(len(labels), dtype=np.float64) if is_bin else np.zeros((len(labels), 5), dtype=np.float64)
                cf_scores[eval_mask] = fwd["eval_scores"]
                cf_scores[fit_mask] = rev["eval_scores"]
                layer_res[probe_name] = dict(
                    primary_best_c=fwd["best_c"],
                    primary_cv_scores=fwd["cv_scores"],
                    reverse_best_c=rev["best_c"],
                    reverse_cv_scores=rev["cv_scores"],
                    primary_eval=fwd["eval_metrics"],
                    crossfit_16=evaluate_cohort(labels, subjects, cf_scores, binary=is_bin),
                )
            group_out["layers"][layer] = layer_res
        out[group] = group_out
    return out


def _get_metric(entry, metric_key):
    if metric_key == "n1_ap":
        return entry["overall_n1_ap"]
    if metric_key == "n1_vs_wake_ap":
        return entry["pairwise_ap"]["W"]
    if metric_key == "n1_vs_rem_ap":
        return entry["pairwise_ap"]["REM"]
    if metric_key == "n1_vs_n2_ap":
        return entry["pairwise_ap"]["N2"]
    if metric_key == "n1_auroc":
        return entry["overall_n1_auroc"]
    if metric_key == "recall_fpr2":
        return entry["matched_fpr"]["2pct"]["recall"]
    if metric_key == "recall_fpr5":
        return entry["matched_fpr"]["5pct"]["recall"]
    if metric_key == "macro_f1":
        return entry.get("macro_f1")
    raise KeyError(metric_key)


def _pos_entry(probe_results, group, position, split_key, probe_name="Probe5"):
    if position == "OrigOut":
        return probe_results[group]["OrigOut"][split_key]
    return probe_results[group]["layers"][position][probe_name][split_key]


def summarize_comparisons(probe_results):
    """Compute pre-registered Section 5 delta_head, delta_step, and gap_vs_anchor comparisons."""
    metrics_list = ("n1_ap", "n1_vs_wake_ap", "n1_vs_rem_ap", "n1_vs_n2_ap",
                    "n1_auroc", "recall_fpr2", "recall_fpr5", "macro_f1")

    def pair_diff(entry_a, entry_b, metric_key):
        va = _get_metric(entry_a["pooled"], metric_key)
        vb = _get_metric(entry_b["pooled"], metric_key)
        if va is None or vb is None:
            return None
        per_sub = {}
        pos = neg = zero = valid = 0
        for sub in sorted(entry_a["by_subject"]):
            sa = _get_metric(entry_a["by_subject"][sub], metric_key)
            sb = _get_metric(entry_b["by_subject"][sub], metric_key)
            if sa is None or sb is None:
                continue
            d = float(sa - sb)
            per_sub[sub] = d
            valid += 1
            if d > 0:
                pos += 1
            elif d < 0:
                neg += 1
            else:
                zero += 1
        return dict(pooled_diff=float(va - vb), a=float(va), b=float(vb),
                    pos=pos, neg=neg, zero=zero, valid_subjects=valid, by_subject=per_sub)

    summary = {}
    for split_key in ("primary_eval", "crossfit_16"):
        delta_head = {}
        delta_step = {}
        for group in probe_results:
            p3 = _pos_entry(probe_results, group, "P3", split_key, "Probe5")
            orig = _pos_entry(probe_results, group, "OrigOut", split_key)
            delta_head[group] = {m: pair_diff(p3, orig, m) for m in metrics_list}
            steps = {}
            for a, b in (("P0", "P1"), ("P1", "P2"), ("P2", "P3")):
                ea = _pos_entry(probe_results, group, a, split_key, "Probe5")
                eb = _pos_entry(probe_results, group, b, split_key, "Probe5")
                steps[f"{a}_to_{b}"] = {m: pair_diff(eb, ea, m) for m in metrics_list}
            delta_step[group] = steps

        gap_vs_anchor = {}
        if "seed0_anchor" in probe_results:
            for group in probe_results:
                if group == "seed0_anchor":
                    continue
                gap_vs_anchor[group] = {}
                for pos in ALL_POSITIONS:
                    ea = _pos_entry(probe_results, "seed0_anchor", pos, split_key, "Probe5")
                    eb = _pos_entry(probe_results, group, pos, split_key, "Probe5")
                    gap_vs_anchor[group][pos] = {m: pair_diff(ea, eb, m) for m in metrics_list}
        summary[split_key] = dict(delta_head=delta_head, delta_step=delta_step, gap_vs_anchor=gap_vs_anchor)
    return summary


def evaluate_decision_tree(comparisons):
    """Evaluate Scenarios A-E deterministically from pre-registered Section 5 thresholds."""
    prim = comparisons["primary_eval"]
    cf = comparisons["crossfit_16"]
    seed1_groups = tuple(g for g in prim["gap_vs_anchor"])

    def both_groups(fn):
        return all(fn(g) for g in seed1_groups)

    # Scenario A: Head calibration / context.out
    def cond_a(g):
        dh_w = prim["delta_head"][g]["n1_vs_wake_ap"]
        dh_n1 = prim["delta_head"][g]["n1_ap"]
        dh_r5 = prim["delta_head"][g]["recall_fpr5"]
        dh_anc_w = prim["delta_head"]["seed0_anchor"]["n1_vs_wake_ap"]["pooled_diff"]
        dh_anc_n1 = prim["delta_head"]["seed0_anchor"]["n1_ap"]["pooled_diff"]
        cf_w = cf["delta_head"][g]["n1_vs_wake_ap"]["pooled_diff"]
        cf_n1 = cf["delta_head"][g]["n1_ap"]["pooled_diff"]
        return (dh_w["pooled_diff"] >= 0.03 and dh_w["pos"] >= 6
                and dh_n1["pooled_diff"] >= 0.03 and dh_n1["pos"] >= 6
                and dh_r5["pooled_diff"] >= 0.03
                and (dh_w["pooled_diff"] - dh_anc_w >= 0.02 or dh_n1["pooled_diff"] - dh_anc_n1 >= 0.02)
                and cf_w > 0 and cf_n1 > 0)

    # Scenario B: StreamContextHead (P2 -> P3)
    def cond_b(g):
        s_w = prim["delta_step"][g]["P2_to_P3"]["n1_vs_wake_ap"]
        s_n1 = prim["delta_step"][g]["P2_to_P3"]["n1_ap"]
        g_p2_w = prim["gap_vs_anchor"][g]["P2"]["n1_vs_wake_ap"]["pooled_diff"]
        g_p3_w = prim["gap_vs_anchor"][g]["P3"]["n1_vs_wake_ap"]["pooled_diff"]
        g_p2_n1 = prim["gap_vs_anchor"][g]["P2"]["n1_ap"]["pooled_diff"]
        g_p3_n1 = prim["gap_vs_anchor"][g]["P3"]["n1_ap"]["pooled_diff"]
        drop_self = ((s_w["pooled_diff"] <= -0.03 and s_w["neg"] >= 6 and cf["delta_step"][g]["P2_to_P3"]["n1_vs_wake_ap"]["pooled_diff"] < 0)
                     or (s_n1["pooled_diff"] <= -0.03 and s_n1["neg"] >= 6 and cf["delta_step"][g]["P2_to_P3"]["n1_ap"]["pooled_diff"] < 0))
        gap_jump = (g_p3_w - g_p2_w >= 0.03) or (g_p3_n1 - g_p2_n1 >= 0.03)
        return drop_self or gap_jump

    # Scenario C: Backbone (P0->P1) or STHead (P1->P2)
    def cond_c(g):
        p0_small = (abs(prim["gap_vs_anchor"][g]["P0"]["n1_ap"]["pooled_diff"]) < 0.02
                    and abs(prim["gap_vs_anchor"][g]["P0"]["n1_vs_wake_ap"]["pooled_diff"]) < 0.02)
        if not p0_small:
            return False
        for a, b in (("P0", "P1"), ("P1", "P2")):
            for m in ("n1_ap", "n1_vs_wake_ap"):
                if prim["gap_vs_anchor"][g][b][m]["pooled_diff"] - prim["gap_vs_anchor"][g][a][m]["pooled_diff"] >= 0.03:
                    return True
        return False

    # Scenario D: Shared frontend P0 already degraded
    def cond_d(g):
        gw = prim["gap_vs_anchor"][g]["P0"]["n1_vs_wake_ap"]
        gn = prim["gap_vs_anchor"][g]["P0"]["n1_ap"]
        cf_w = cf["gap_vs_anchor"][g]["P0"]["n1_vs_wake_ap"]["pooled_diff"]
        cf_n = cf["gap_vs_anchor"][g]["P0"]["n1_ap"]["pooled_diff"]
        return ((gw["pooled_diff"] >= 0.03 and gw["pos"] >= 6 and cf_w > 0)
                or (gn["pooled_diff"] >= 0.03 and gn["pos"] >= 6 and cf_n > 0))

    # Scenario E: No clear training-pool gap across OrigOut and P0..P3
    def cond_e(g):
        return all(abs(prim["gap_vs_anchor"][g][pos][m]["pooled_diff"]) < 0.02
                   for pos in ALL_POSITIONS for m in ("n1_ap", "n1_vs_wake_ap"))

    flags = {
        "A_head_calibration": both_groups(cond_a),
        "B_stream_context_head": (not both_groups(cond_a)) and both_groups(cond_b),
        "C_backbone_or_sthead": (not both_groups(cond_a)) and (not both_groups(cond_b)) and both_groups(cond_c),
        "D_shared_frontend": both_groups(cond_d),
        "E_no_train_pool_collapse": both_groups(cond_e),
    }
    triggered = [k for k, v in flags.items() if v]
    return dict(flags=flags, triggered=triggered)


def build_wandb_rows(probe_metrics):
    """Build 5 scalar steps (P0, P1, P2, P3, OrigOut) logging all checkpoints and both probes."""
    rows = []
    groups = probe_metrics["groups"]
    for pos in ALL_POSITIONS:
        row = {}
        for group in groups:
            if pos == "OrigOut":
                p5_eval = groups[group]["OrigOut"]["primary_eval"]["pooled"]
                p5_cf = groups[group]["OrigOut"]["crossfit_16"]["pooled"]
                pairs = (("primary", p5_eval), ("crossfit16", p5_cf))
            else:
                p5_eval = groups[group]["layers"][pos]["Probe5"]["primary_eval"]["pooled"]
                p5_cf = groups[group]["layers"][pos]["Probe5"]["crossfit_16"]["pooled"]
                pb_eval = groups[group]["layers"][pos]["ProbeBin"]["primary_eval"]["pooled"]
                pairs = (("primary", p5_eval), ("crossfit16", p5_cf), ("primary_bin", pb_eval))
            for tag, m in pairs:
                prefix = f"{group}/{tag}"
                row[f"{prefix}/n1_ap"] = m["overall_n1_ap"]
                row[f"{prefix}/n1_auroc"] = m["overall_n1_auroc"]
                row[f"{prefix}/n1_vs_wake_ap"] = m["pairwise_ap"]["W"]
                row[f"{prefix}/n1_vs_rem_ap"] = m["pairwise_ap"]["REM"]
                row[f"{prefix}/n1_vs_n2_ap"] = m["pairwise_ap"]["N2"]
                row[f"{prefix}/recall_fpr2"] = m["matched_fpr"]["2pct"]["recall"]
                row[f"{prefix}/recall_fpr5"] = m["matched_fpr"]["5pct"]["recall"]
                if "macro_f1" in m:
                    row[f"{prefix}/macro_f1"] = m["macro_f1"]
                    row[f"{prefix}/n1_f1"] = m["n1_f1"]
        rows.append(row)
    return rows


def measure(root, output):
    sys.path[:0] = [str(root), str(root / "source"), str(root / "experiments/ND-029"),
                   str(root / "experiments/ND-039")]
    import numpy as np
    import torch
    from eeg_fm.finetune.net_eegfm import Model, load_model_config
    from eeg_fm.finetune.net_seq import SeqModel
    from loader import NativeWindowLoader
    from training_objective import parameter_digest, tensors

    selection = read(root / "selection.json")
    contract = read(root / "checkpoint-contract.json")
    windows = selection["windows"]
    if len(windows) != 64 or len({w["index"] for w in windows}) != 64:
        raise RuntimeError("Expected 64 distinct frozen windows")

    loader = NativeWindowLoader(window_policy="recording-bridge", fold=0, split="train",
                                data_root=root / DATA, reference_root=root / "input/ND-029")
    if not {w["index"] for w in windows} <= loader.allowed:
        raise RuntimeError("Frozen window escaped fold0 train split")

    batches = []
    all_labels = []
    all_subjects = []
    all_roles = []
    for row in windows:
        batch = loader.batch([row["index"]])
        labels = batch["y"][0].tolist()
        if (not np.isfinite(batch["X"]).all() or not batch["mask"].all()
                or len(labels) != 20 or labels.count(N1) != row["n1_count"]
                or labels.count(0) != row["wake_count"] or context(labels) != row["n1_context"]):
            raise RuntimeError(f"Window verification mismatch for index {row['index']}")
        batches.append(batch)
        all_labels.extend(labels)
        all_subjects.extend([row["subject"]] * 20)
        all_roles.extend([row["role"]] * 20)

    labels_arr = np.asarray(all_labels, dtype=np.int64)
    subjects_arr = np.asarray(all_subjects)
    roles_arr = np.asarray(all_roles)
    t_start = time.monotonic()
    print(f"[readout] loaded 64 windows ({len(labels_arr)} units)", flush=True)

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()

    features_by_group = {}
    geometries = {}
    group_meta = {}
    forwards = 0

    for group, pin in contract.items():
        params = SimpleNamespace(
            channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
            model_config=load_model_config(pretrain_config=str(root / "source/configs/pretrain/small.json")),
            cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
            num_of_classes=5, dropout=0.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
            ckpt_path=None, resume=False,
        )
        torch.manual_seed(pin["init_seed"])
        model = SeqModel(Model(params), params)
        model.attach_forecast_auxiliary()
        saved = torch.load(root / f"{group}.pt", map_location="cpu", weights_only=False)
        if (saved["identity"] != "ND039_RANDOM_SMALL_FOLD0_BRIDGE"
                or saved["config"] != pin["config"]
                or (saved["epoch"], saved["global_step"], saved["phase"], saved["counts"]["test_calls"])
                != (5, 4345, "epoch_complete", 0)):
            raise RuntimeError(f"Checkpoint boundary or config differs for {group}")
        model.load_state_dict(saved["model"], strict=True)
        del saved
        model.to(device).eval()

        weight = float(model.forecast_auxiliary.weight)
        if not np.isclose(weight, pin["expected_weight"], rtol=0.0, atol=1e-15):
            raise RuntimeError(f"Frozen auxiliary weight differs for {group}: {weight} vs {pin['expected_weight']}")
        before = parameter_digest(model)
        buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
        geometries[group] = head_geometry(model)

        bufs = {k: [] for k in (*LAYERS, "logits")}
        for batch in batches:
            x, _, valid = tensors(batch, device)
            feats = extract_window_features(model, x, valid)
            forwards += 1
            for k, arr in feats.items():
                if not np.isfinite(arr).all():
                    raise RuntimeError(f"Non-finite feature at {group}/{k}")
                bufs[k].append(arr)
            del x, valid
        if (parameter_digest(model) != before
                or any(p.grad is not None for p in model.parameters())
                or any(not torch.equal(v, buffers[k]) for k, v in model.named_buffers())):
            raise RuntimeError(f"Frozen tensors mutated during forward for {group}")

        features_by_group[group] = {k: np.concatenate(v, axis=0) for k, v in bufs.items()}
        group_meta[group] = dict(
            checkpoint_sha256=pin["sha256"],
            parameter_sha256=before,
            init_seed=pin["init_seed"],
            auxiliary_weight=weight,
            feature_shapes={k: list(v.shape) for k, v in features_by_group[group].items()},
        )
        print(f"[readout] finished 64 forwards for {group} at {time.monotonic() - t_start:.2f}s", flush=True)
        del model, buffers

    if (loader.resample_calls, forwards) != (64, 192):
        raise RuntimeError(f"Budget mismatch: windows={loader.resample_calls}, forwards={forwards}")

    t_probe = time.monotonic()
    probe_results = evaluate_all_probes(features_by_group, labels_arr, subjects_arr, roles_arr)
    comparisons = summarize_comparisons(probe_results)
    decision = evaluate_decision_tree(comparisons)
    print(f"[readout] finished CPU probes in {time.monotonic() - t_probe:.2f}s (total {time.monotonic() - t_start:.2f}s)", flush=True)

    write(output / "head-geometry.json", dict(status="PASS", groups=geometries))
    write(output / "probe-metrics.json", dict(
        status="PASS",
        c_grid=list(C_GRID),
        fpr_caps=FPR_CAPS,
        fit_subjects=selection["fit_subjects"],
        eval_subjects=selection["eval_subjects"],
        fit_support={name: int((labels_arr[roles_arr == "fit"] == i).sum()) for i, name in enumerate(STAGE_NAMES)},
        eval_support={name: int((labels_arr[roles_arr == "eval"] == i).sum()) for i, name in enumerate(STAGE_NAMES)},
        groups=probe_results,
        comparisons=comparisons,
        decision=decision,
    ))
    write(output / "result.json", dict(
        status="PASS",
        fold=0,
        epoch=5,
        global_step=4345,
        signal_windows_read=loader.resample_calls,
        label_windows_read=loader.resample_calls,
        total_units=int(len(labels_arr)),
        model_forwards=forwards,
        gradient_evaluations=0,
        optimizer_updates=0,
        validation_calls=0,
        test_calls=0,
        cpu_probe_fits_primary=24,
        cpu_probe_fits_symmetric=24,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        groups=group_meta,
        decision=decision,
    ))


if __name__ == "__main__":
    action, base, out = sys.argv[1:]
    root = Path(base)
    if os.getuid() == 0 or not (os.statvfs(root).f_flag & os.ST_RDONLY):
        raise RuntimeError("Expected a read-only release and an isolated runner")
    if action != "measure-readout":
        raise RuntimeError(f"Unknown action: {action}")
    measure(root, Path(out))
