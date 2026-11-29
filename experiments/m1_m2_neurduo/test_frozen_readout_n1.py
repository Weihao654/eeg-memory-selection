"""CPU synthetic regression tests for the frozen epoch-five N1 readout diagnostic."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import frozen_readout_n1 as diag


class DummyBase(nn.Module):
    def __init__(self, n_steps=60, c=2, token_dim=256, readout_dim=448):
        super().__init__()
        self.n_steps = n_steps
        self.C = c
        self.token_dim = token_dim
        self.readout_dim = readout_dim
        self.f_proj = nn.Linear(4, token_dim)
        self.t_proj = nn.Linear(token_dim, readout_dim)

    def tokens_continuous(self, x, *, return_frontend=False):
        b, l, c, t = x.shape
        # Fold time into 60 chunks of 4 features for fast CPU synthetic parity check
        chunks = x.view(b, l, c, self.n_steps, 4).permute(0, 1, 3, 2, 4).reshape(b, l * self.n_steps, c, 4)
        frontend = self.f_proj(chunks)
        fused = self.t_proj(frontend).view(b, l, self.n_steps, c, self.readout_dim)
        tokens = fused.permute(0, 1, 3, 2, 4).reshape(b * l, c * self.n_steps, self.readout_dim)
        return (tokens, frontend) if return_frontend else tokens


class DummySTHead(nn.Module):
    def __init__(self, n_tokens=120, d_model=448, d_hidden=256):
        super().__init__()
        self.proj = nn.Linear(d_model, 4)
        self.fc = nn.Linear(n_tokens * 4, d_hidden)

    def readout(self, tokens):
        return torch.nn.functional.leaky_relu(self.fc(self.proj(tokens).flatten(1)), 0.01)


class DummyContext(nn.Module):
    def __init__(self, d_model=256, n_outputs=5):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)])
        self.lns = nn.ModuleList([nn.LayerNorm(d_model), nn.LayerNorm(d_model)])
        self.drop = nn.Dropout(0.1)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_outputs)

    def forward(self, h, valid_mask=None):
        x = h if valid_mask is None else h * valid_mask.unsqueeze(-1).to(h.dtype)
        for layer, ln in zip(self.layers, self.lns):
            x = x + self.drop(layer(ln(x)))
        return self.out(self.norm(x))


class DummySeqModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = DummyBase()
        self.st_head = DummySTHead()
        self.context = DummyContext()

    def forward(self, x, valid_mask=None):
        b, l = x.shape[:2]
        encoded = self.st_head.readout(self.base.tokens_continuous(x)).view(b, l, -1)
        return self.context(encoded, valid_mask)


def test_deterministic_selection_matches_frozen_plan():
    prior_path = HERE / "evidence/n1-gradient-probe/selection.json"
    raw = prior_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == diag.PRIOR_SELECTION_SHA256
    sel = diag.build_selection(json.loads(raw))
    assert len(sel["fit_subjects"]) == 8 and len(sel["eval_subjects"]) == 8
    assert not set(sel["fit_subjects"]).intersection(sel["eval_subjects"])
    assert len(sel["windows"]) == 64
    assert len({w["index"] for w in sel["windows"]}) == 64
    assert len({w["recording"] for w in sel["windows"]}) == 31

    fit_rows = [w for w in sel["windows"] if w["role"] == "fit"]
    eval_rows = [w for w in sel["windows"] if w["role"] == "eval"]
    assert len(fit_rows) == 32 and len(eval_rows) == 32
    assert sum(w["n1_count"] for w in fit_rows) == 130
    assert sum(w["n1_count"] for w in eval_rows) == 92
    for sub in sel["eval_subjects"]:
        srows = [w for w in eval_rows if w["subject"] == sub]
        n1 = sum(w["n1_count"] for w in srows)
        wk = sum(w["wake_count"] for w in srows)
        assert n1 >= 5 and wk >= 7 and (80 - n1) >= 60

    plan_text = (HERE / "FROZEN_READOUT_N1_DIAGNOSTIC_PLAN.md").read_text(encoding="utf-8")
    for w in sel["windows"]:
        assert f"{w['index']}({w['recording']})" in plan_text


def test_single_forward_feature_extraction_parity_and_geometry():
    torch.manual_seed(42)
    model = DummySeqModel().eval()
    x = torch.randn(1, 20, 2, 240)
    valid = torch.ones(1, 20, dtype=torch.bool)

    before_params = [p.detach().clone() for p in model.parameters()]
    feats = diag.extract_window_features(model, x, valid)
    with torch.no_grad():
        ref_logits = model(x, valid)[0].numpy().astype(np.float64)

    assert feats["P0"].shape == (20, 512)
    assert feats["P1"].shape == (20, 896)
    assert feats["P2"].shape == (20, 256)
    assert feats["P3"].shape == (20, 256)
    assert feats["logits"].shape == (20, 5)
    assert np.allclose(feats["logits"], ref_logits, rtol=0.0, atol=1e-6)
    for before, after in zip(before_params, model.parameters(), strict=True):
        assert torch.equal(before, after)
        assert after.grad is None

    geom = diag.head_geometry(model)
    assert set(geom["class_weight_norms"]) == set(diag.STAGE_NAMES)
    assert set(geom["n1_vs_other"]) == {"W", "N2", "N3", "REM"}
    assert len(geom["cosine_matrix"]) == 5


def test_standardization_zero_leakage_and_metrics_parity():
    rng = np.random.default_rng(7)
    x_fit = rng.normal(loc=5.0, scale=2.0, size=(100, 8))
    x_eval_a = rng.normal(loc=-100.0, scale=50.0, size=(40, 8))
    x_eval_b = x_eval_a.copy()
    x_eval_b[0] += 1e6
    zf_a, ze_a = diag.standardize_fit_apply(x_fit, x_eval_a)
    zf_b, ze_b = diag.standardize_fit_apply(x_fit, x_eval_b)
    assert np.array_equal(zf_a, zf_b)
    assert np.array_equal(ze_a[1:], ze_b[1:])

    # Verify exact parity with review_n1_subjects.metrics
    import review_n1_subjects as rns
    labels = rng.integers(0, 5, size=500)
    logits = rng.normal(size=(500, 5))
    probs = diag.softmax_np(logits)
    m_new = diag.compute_metrics(labels, probs, binary=False)
    m_ref = rns.metrics(labels, probs)
    assert m_new["pairwise_ap"] == m_ref["pairwise_ap"]
    assert m_new["matched_fpr"] == m_ref["matched_fpr"]


def test_probe_pipeline_and_decision_tree_scenario_a():
    rng = np.random.default_rng(2026)
    fit_subs = [f"F{i}" for i in range(8)]
    eval_subs = [f"E{i}" for i in range(8)]
    subjects = np.array([s for s in fit_subs + eval_subs for _ in range(80)])
    roles = np.array(["fit"] * 640 + ["eval"] * 640)
    # 5 balanced-ish sleep stages with ~15% N1 per subject
    base_y = np.array([0] * 16 + [1] * 12 + [2] * 24 + [3] * 12 + [4] * 16)
    labels = np.concatenate([rng.permutation(base_y) for _ in range(16)])

    # Create linearly separable 5-class latent signal
    centers = rng.normal(scale=2.5, size=(5, 16))
    latent = centers[labels] + rng.normal(scale=1.0, size=(1280, 16))

    def embed(dim):
        proj = rng.normal(scale=0.5, size=(16, dim))
        return (latent @ proj + rng.normal(scale=0.2, size=(1280, dim))).astype(np.float32)

    # Healthy anchor: strong logits aligned with centers
    good_logits = np.zeros((1280, 5), dtype=np.float64)
    for c in range(5):
        good_logits[:, c] = latent @ centers[c] * 0.5
    # Corrupted head: P0..P3 remain intact, but OrigOut blurs N1 with Wake/REM
    bad_logits = good_logits.copy()
    bad_logits[:, 1] = good_logits[:, 0] + rng.normal(scale=1.5, size=1280)
    bad_logits[:, 0] = good_logits[:, 0] * 0.1 + rng.normal(scale=1.5, size=1280)

    shared = {"P0": embed(32), "P1": embed(40), "P2": embed(24), "P3": embed(24)}
    feats_by_group = {
        "seed0_anchor": {**shared, "logits": good_logits},
        "seed1_orig": {**shared, "logits": bad_logits},
        "seed1_low": {**shared, "logits": bad_logits},
    }
    res = diag.evaluate_all_probes(feats_by_group, labels, subjects, roles)
    comps = diag.summarize_comparisons(res)
    dec = diag.evaluate_decision_tree(comps)
    assert dec["flags"]["A_head_calibration"] is True
    assert dec["flags"]["B_stream_context_head"] is False
    assert dec["flags"]["D_shared_frontend"] is False

    # Also verify W&B scalar row builder produces finite floats with no None values
    rows = diag.build_wandb_rows(dict(groups=res))
    assert len(rows) == 5
    for row in rows:
        assert row and all(isinstance(v, float) and np.isfinite(v) for v in row.values())
