"""Run the frozen H3 prediction screen and H4 one-action replay."""

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acceptance import check, module


def prediction_scores(core, np, torch, features, plan, device):
    x, y, mask = core._flatten_features(np, features["train"])
    val_x, val_y, val_mask = core._flatten_features(np, features["val"])
    rows = plan["ordered_train_row_ids"]
    check(len(rows) == len(set(rows)) == 512 and mask[rows].all(), "512 common valid rows")
    check(val_mask.sum(axis=0).tolist() == plan["validation_rows_by_span"], "validation count")
    x, y, mask = x[rows], y[rows], mask[rows]
    values = y[mask]
    mean = values.mean(axis=0, dtype=np.float64)
    std = values.std(axis=0, dtype=np.float64).clip(min=1e-6)
    x, y, val_x, val_y = [(a - mean) / std for a in (x, y, val_x, val_y)]
    estimates = {"mean": {}, "persistence": {}, "ridge": {}}
    for i, span in enumerate(core.SPANS):
        estimates["mean"][span] = y[:, i].mean(axis=0)
        estimates["persistence"][span] = val_x
        fit = core.b_linear_fit(np, x, y, mask, span, ridge_lambda=1e-6)
        estimates["ridge"][span] = core.b_linear_predict(np, val_x, fit)

    torch.manual_seed(0)
    head = core.build_probe_head(torch).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    x, y = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, y))
    losses = []
    for start in range(0, 512, 8):
        opt.zero_grad(set_to_none=True)
        hidden = head.trunk_hidden(x[start:start + 8])
        pred = torch.stack([head.span_out(hidden, i) for i in range(3)], dim=1)
        loss = torch.nn.functional.huber_loss(pred, y[start:start + 8], reduction="sum") / 24
        check(bool(loss.isfinite()), "nonfinite prediction training loss")
        loss.backward()
        check(all(p.grad is not None and bool(p.grad.isfinite().all()) for p in head.parameters()),
              "nonfinite prediction gradient")
        opt.step()
        losses.append(loss.item())
    estimates["mlp"] = core._predict_head(np, torch, head, val_x)
    subjects = [w["subject"] for w in plan["validation_windows"]]
    scores = {}
    for method, predictions in estimates.items():
        spans = []
        for i, span in enumerate(core.SPANS):
            error = ((predictions[span] - val_y[:, i]) ** 2).mean(axis=1)
            error = np.where(val_mask[:, i], error, 0).reshape(len(subjects), 38)
            spans.append(error.sum(axis=1) / val_mask[:, i].reshape(len(subjects), 38).sum(axis=1))
        scores[method] = np.stack(spans, axis=1)
    draws = np.random.default_rng(20261118).integers(0, len(subjects), (2000, len(subjects)))
    contrasts = {}
    for method, baseline in (("ridge", "mean"), ("ridge", "persistence"), ("mlp", "mean"),
                             ("mlp", "persistence"), ("mlp", "ridge")):
        diff = scores[method] - scores[baseline]
        resampled = diff[draws].mean(axis=1)
        contrasts[f"{method}_minus_{baseline}"] = {
            "mean": diff.mean(axis=0).tolist(),
            "ci95": np.quantile(resampled, [0.025, 0.975], axis=0).tolist(),
            "equal_span_mean": float(diff.mean()),
            "equal_span_ci95": np.quantile(resampled.mean(axis=1), [0.025, 0.975]).tolist(),
        }
    eligible = []
    for name in ("ridge", "mlp"):
        a, b = (contrasts[f"{name}_minus_{other}"] for other in ("mean", "persistence"))
        if sum(x < 0 and y < 0 for x, y in zip(a["mean"], b["mean"])) >= 2 and all(
                c["equal_span_mean"] < 0 for c in (a, b)):
            eligible.append(name)
    chosen = None
    if "ridge" in eligible:
        chosen = "mlp" if "mlp" in eligible and contrasts["mlp_minus_ridge"]["equal_span_ci95"][1] < 0 else "ridge"
    elif "mlp" in eligible:
        chosen = "mlp"
    return dict(subjects=subjects, validation_rows=plan["validation_rows_by_span"],
                per_subject={k: v.tolist() for k, v in scores.items()},
                mean_mse={k: v.mean(axis=0).tolist() for k, v in scores.items()}, contrasts=contrasts,
                eligible=eligible, chosen=chosen, optimizer_updates=len(losses), losses=losses)


def branch_masks(torch, config, writer, point, available=None):
    """Fork immutable slots after the shared FIFO prefix. Return masks in action order."""
    from eeg_fm.modules.four_plus_four import FourPlusFour

    channels, count, _ = writer.shape
    check(8 < point <= count, "replay point must have a full FIFO prefix")
    writer = writer.cpu()
    policy = FourPlusFour()
    arena = policy.empty(config, 1, channels, "cpu", writer.dtype)
    fifo = [arena.gen_write]
    for write, summary in enumerate(writer.unbind(1), 1):
        arena = policy.advance(arena, write, summary, available)
        fifo.append(arena.gen_write)
        if write == point - 1:
            snapshot = arena
    slot_period = config.write_every_n_steps
    for action in range(4 * channels + 1):
        chosen = FourPlusFour({point: action})
        branch = snapshot
        orders = fifo.copy()
        for write in range(point, count + 1):
            branch = chosen.advance(branch, write, writer[:, write - 1], available)
            orders[write] = branch.gen_write
            if torch.equal(orders[write], fifo[write]):
                break
        ids = torch.stack(orders, dim=1)
        mask = torch.zeros(channels, count + 1, count + 1, dtype=torch.bool)
        mask.scatter_(2, ids, True)
        chunk_to_row = (torch.arange(count * slot_period) + 1) // slot_period
        yield mask[:, chunk_to_row, 1:], ids[:, point - 1:point + 1].transpose(0, 1).tolist()


def action_replay(torch, model, front, labels, window, points, record):
    with torch.inference_mode():
        chunks, channels, _ = front.shape
        base = model.base
        bb = base.backbone
        fast = bb.fast_backbone.forward_sequence(
            bb.spatial_mixer.norm(front).transpose(0, 1).contiguous(),
            num_channels=channels, missing=base._metadata(1, front.device).missing_mask)
        writer = bb._write_memory(fast)
        slots = bb._memory_slot_index(chunks, front.device)
        slow = bb._scan_slow_sequence(fast, writer, slots)
        check(channels == 2 and writer.shape == (2, 300, 192), "one trace, 300 writes per channel")

        def logits_for(mask):
            fused = bb.readout(fast, bb._add_memory_context(fast, slow, writer, slots, mask.to(front.device)))
            tokens = fused.reshape(channels, 20, 60, -1).permute(1, 0, 2, 3).reshape(20, channels * 60, -1)
            return model.context(model.st_head.readout(tokens).reshape(1, 20, -1),
                                 torch.ones(1, 20, dtype=torch.bool, device=front.device))[0]

        results = []
        for point in points:
            first = point // 15
            branches = []
            for action, (mask, ids) in enumerate(branch_masks(torch, bb.config, writer, point)):
                if action == 0:
                    reference_ids, reference_mask = ids, mask
                if action:
                    boundary = 4 * point - 1
                    check(torch.equal(mask[:, :boundary], reference_mask[:, :boundary])
                          and not torch.equal(mask[:, boundary], reference_mask[:, boundary]), "action mask timing")
                record("branch_admitted", dict(window=window["window_id"], write=point, action=action))
                logits = logits_for(mask)
                if action == 0:
                    reference_logits = logits
                else:
                    torch.testing.assert_close(logits[:first-1], reference_logits[:first-1], atol=2e-5, rtol=1e-4)
                loss = torch.nn.functional.cross_entropy(logits[first:first + 4], labels[first:first + 4],
                                                        reduction="none")
                branches.append(dict(action=action, prewrite_ids=ids[0],
                                     candidate_ids=[row[:5] for row in ids[0]], retained_ids=ids[1],
                                     ce=loss.tolist(), prefix_logits_max=float(
                                         (logits[:first-1] - reference_logits[:first-1]).abs().max())))
            record("branch_admitted", dict(window=window["window_id"], write=point, action="repeat_fifo"))
            repeat_ce = torch.nn.functional.cross_entropy(logits_for(reference_mask)[first:first + 4],
                                                           labels[first:first + 4], reduction="none").tolist()
            record("point_complete", dict(window=window["window_id"], write=point))
            results.append(dict(window=window["window_id"], subject=window["subject"], side=window["side"],
                                write=point, branches=branches, repeat_fifo_ce=repeat_ce))
        return results


def summarize_replay(np, results):
    gains = {}
    for point in results:
        losses = np.array([row["ce"] for row in point["branches"]])
        by_action = losses[0].mean() - losses.mean(axis=1)
        point.update(gains=by_action.tolist(), best_action=int(by_action.argmax()), oracle_gain=float(by_action.max()),
                     repeat_fifo_abs_delta=float(abs(losses[0].mean() - np.mean(point["repeat_fifo_ce"]))))
        gains.setdefault(point["subject"], []).append(point["oracle_gain"])
    epsilon = max(1e-4, 10 * max(p["repeat_fifo_abs_delta"] for p in results if p["side"] == "train"))
    subject_gains = {s: float(np.mean(v)) for s, v in gains.items()}
    validation = {p["subject"]: subject_gains[p["subject"]] for p in results if p["side"] == "val"}
    passed = sum(value > epsilon for value in validation.values())
    return dict(points=results, subject_oracle_gains=subject_gains, validation_oracle_gains=validation,
                epsilon=epsilon, validation_subjects_above_epsilon=passed, expand=passed >= 3,
                optimizer_updates=0, branch_evaluations=len(results) * 10)


def run(phase, root, out, evidence, record):
    import numpy as np
    import torch

    check(os.getuid() != 0 and os.statvfs(root).f_flag & os.ST_RDONLY, "release is writable or UID is root")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    sys.path.insert(0, str(root / "source"))
    core = module("m1_screening_core", root / "core.py")
    adapter = module("m1_screening_adapter", root / "adapter.py")
    config = json.loads((root / "selection.json").read_bytes())
    core.STATE.update(root=str(root), args=SimpleNamespace(seed=0, device="cuda", state_mode="cached"),
                      checks=[], notes=[])
    core.step_load_model()
    model = core.STATE["model"]
    frozen = adapter.model_fingerprint(model)
    data = root / "data/processed/sleepedf-full-v1.0/ND-028"
    evidence.update(runtime=dict(uid=os.getuid(), torch=torch.__version__, cuda=torch.version.cuda,
                                 gpu=torch.cuda.get_device_name(), tf32=False, amp=False),
                    checkpoint_sha256=core.CKPT_SHA256, sample_sha256=config["manifest_sha256"])
    if phase == "h3":
        store = core.SegStore(str(data))
        features = {"train": [], "val": []}
        frontend = core._run_frontend
        cache = {}
        for window in config["windows"]:
            identity, rec, start = (window[k] for k in ("window_id", "recording", "cache_row_start"))
            record("window_admitted", dict(window=identity, start=start, count=20))
            meta = store.meta(rec)
            check(meta["epoch_idx"][start:start+20].tolist() == window["orig_epoch_idx"]
                  and meta["contiguous_run"][start:start+20].tolist() == window["run_ids"]
                  and not np.any(meta["gap_before_seconds"][start+1:start+20]), "live chronology")
            units = store.load_units(rec, start, 20)
            check(units.shape == (20, 2, 7680) and np.isfinite(units).all(), "waveform geometry")

            def capture(*args):
                tokens = frontend(*args)
                if window["pilot"]:
                    path = out / f"frontend-{window['index']}.npy"
                    with path.open("xb") as f:
                        np.save(f, tokens.cpu().numpy(), allow_pickle=False)
                    cache[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                return tokens

            with patch.object(core, "_run_frontend", capture):
                feature = core.frontend_states_and_targets(
                    torch, model, units, "cuda", epochs=window["orig_epoch_idx"], window=window,
                    units_available=store.unit_count(rec))
            check(tuple(feature["counts"].values()) == (19, 19, 18) and feature["forwards"] == 1
                  and bool(feature["states"].isfinite().all() and feature["targets"].isfinite().all()),
                  "unexpected extracted feature geometry")
            features[window["side"]].append(feature)
            record("window_complete", dict(window=identity))
        check(len(cache) == 8, "eight pilot traces")
        evidence.update(prediction_scores(core, np, torch, features, config["h3"], "cpu"))
        evidence.update(waveform_windows=56, frontend_calls=56, label_windows=0, pilot_cache=cache)
    else:
        results = []
        for window in config["windows"]:
            identity, rec, start = (window[k] for k in ("window_id", "recording", "cache_row_start"))
            tokens = np.load(root / f"frontend-{window['index']}.npy", allow_pickle=False)
            check(tokens.shape == (1200, 2, 256) and tokens.dtype == np.float32 and np.isfinite(tokens).all(),
                  "cached frontend geometry")
            record("label_window_admitted", dict(window=identity, start=start, count=20))
            y = np.load(data / "records" / rec / "y.npy", mmap_mode="r", allow_pickle=False)
            labels = y[start:start + 20].copy()
            check(labels.shape == (20,) and labels.dtype.kind in "iu" and np.all((labels >= 0) & (labels < 5)),
                  "label geometry")
            points = config["h4_pilot"]["write_ordinals"]
            results.extend(action_replay(torch, model, torch.as_tensor(tokens, device="cuda"),
                                         torch.as_tensor(labels, device="cuda", dtype=torch.long),
                                         window, points, record))
        check(len(results) == 16, "exactly sixteen decisions")
        evidence.update(summarize_replay(np, results), waveform_windows=0, frontend_calls=0, label_windows=8)
    check(adapter.model_fingerprint(model) == frozen, "frozen checkpoint mutated")
    torch.cuda.synchronize()
    evidence.update(model_state_sha256=frozen, peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)


def main():
    phase, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    check(phase in ("h3", "h4"), "invalid screening phase")
    start = time.monotonic()
    evidence = dict(phase=phase, test_calls=0, automatic_retries=0, task_training_updates=0)
    with (out / "events.jsonl").open("x", buffering=1) as log:
        def record(kind, details):
            log.write(json.dumps(dict(kind=kind, elapsed=time.monotonic()-start, details=details),
                                 allow_nan=False) + "\n")
        try:
            run(phase, root, out, evidence, record)
            evidence["status"] = "PASS"
        except BaseException:
            evidence.update(status="FAIL", error=traceback.format_exc())
            raise
        finally:
            evidence["elapsed_seconds"] = time.monotonic() - start
            with (out / "result.json").open("x") as f:
                json.dump(evidence, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
