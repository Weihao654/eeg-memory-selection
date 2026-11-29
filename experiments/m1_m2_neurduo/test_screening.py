"""Synthetic CPU regressions for the same H3 scorer and H4 mask executor."""

import ast
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
for _p in (str(HERE), str(WORK / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from acceptance import module
from screening import branch_masks, prediction_scores, summarize_replay
from eeg_fm.modules.four_plus_four import FourPlusFour

# Load the exact normalization function without importing electrode/MNE caches.
source = WORK / "src/eeg_fm/finetune/net_eegfm.py"
normalize = next(node for node in ast.parse(source.read_text(encoding="utf-8")).body
                 if isinstance(node, ast.FunctionDef) and node.name == "_normalize_window")
exec(compile(ast.Module(body=[normalize], type_ignores=[]), str(source), "exec"))

_CORE_PATH = WORK.parent / "neurduo_reproduction/experiments/ND-052/probe_future_predictor_v2.py"
CORE = module("screening_fixture_core", _CORE_PATH) if _CORE_PATH.exists() else None
PLAN = json.loads((Path(__file__).parent / "comparison-sampling-plan.json").read_bytes())


class ScreeningTests(unittest.TestCase):
    def synthetic_feature(self, units, epochs=None):
        def frontend(_, __, wave, ___):
            chunks = wave.reshape(len(wave), 2, 60, 128).permute(0, 2, 1, 3)
            values = _normalize_window(chunks).reshape(-1, 2, 128)
            return torch.cat((values, -values), dim=-1)

        with patch.object(CORE, "_run_frontend", frontend):
            return CORE.frontend_states_and_targets(torch, None, units, "cpu", epochs=epochs)

    @unittest.skipUnless(CORE is not None, "requires external neurduo_reproduction ND-052 fixture")
    def test_future_normalization_gap_and_padding(self):
        generator = torch.Generator().manual_seed(42)
        x = torch.randn(20, 2, 7680, generator=generator)
        a = self.synthetic_feature(x)
        y = x.clone()
        y[5:, 0, :1024] += 3.
        b = self.synthetic_feature(y)
        self.assertTrue(torch.equal(a["states"][:5], b["states"][:5]))
        self.assertFalse(torch.equal(a["targets"][0, 4], b["targets"][0, 4]))
        shifted = list(range(5)) + list(range(6, 21))
        g = self.synthetic_feature(x, epochs=shifted)
        for start, _ in CORE.SPAN_SLICES.values():
            self.assertFalse(g["target_mask"][:, start + 4].any())
        tail = self.synthetic_feature(x[:6])
        self.assertEqual(list(tail["counts"].values()), [5, 5, 4])
        self.assertFalse(tail["state_mask"][5:].any())
        c = self.synthetic_feature(x)
        self.assertTrue(torch.equal(a["states"], c["states"]))

    @unittest.skipUnless(CORE is not None, "requires external neurduo_reproduction ND-052 fixture")
    def test_h3_scoring_full_geometry(self):
        rng = torch.Generator().manual_seed(17)
        mask = torch.ones(2,56,dtype=torch.bool)
        features = {side: [
            dict(states=torch.randn(20,2,256,generator=rng), state_mask=torch.arange(20)<19,
                 targets=torch.randn(2,56,256,generator=rng), target_mask=mask)
            for _ in range(28)] for side in ("train","val")}
        out = prediction_scores(CORE, np, torch, features, PLAN["h3"], "cpu")
        self.assertEqual(out["optimizer_updates"], 64)
        self.assertEqual(out["validation_rows"], [1064,1064,1008])
        self.assertEqual(set(out["mean_mse"]), {"mean","persistence","ridge","mlp"})
        self.assertTrue(np.isfinite(np.array(list(out["mean_mse"].values()))).all())
        self.assertTrue(all(len(values) == 28 for values in out["per_subject"].values()))

    def test_all_mask_branches_vs_oracle_and_sequence(self):
        cfg = SimpleNamespace(memory_bank_size=8, write_every_n_steps=4, slow_dim=3)
        writer = torch.arange(2*27*3, dtype=torch.float32).reshape(2,27,3)
        slots = (torch.arange(108) + 1) // 4 - 1
        masks = list(branch_masks(torch, cfg, writer, 16))
        for action, (mask, ids) in enumerate(masks):
            expected = torch.zeros_like(mask)
            arena = [[], []]
            for t in range(108):
                if (t+1)%4 == 0:
                    write = (t+1)//4
                    for channel in (0,1):
                        targeted = action > 0 and (action-1)//4 == channel and write == 16
                        if len(arena[channel]) == 8:
                            arena[channel].pop((action-1)%4 + 1 if targeted else 0)
                        arena[channel].append(write)
                for channel in (0,1):
                    for write in arena[channel]:
                        expected[channel,t,write-1] = True
            self.assertTrue(torch.equal(mask, expected))
            sequence = FourPlusFour({16:action}).sequence_mask(cfg, writer, slots, 1, 2, None)
            self.assertTrue(torch.equal(sequence, mask))
            self.assertEqual(ids[0], [list(range(8,16))]*2)
        self.assertTrue(torch.equal(masks[0][0], list(branch_masks(torch,cfg,writer,16))[0][0]))
        with self.assertRaises(ValueError):
            list(branch_masks(torch, cfg, writer, 16, torch.tensor([False, True])))

    def test_replay_scoring_and_fifo_noise(self):
        rows = []
        for person in range(8):
            for k in (60,180):
                branches = [dict(ce=[1.]*4) for _ in range(9)]
                branches[1]["ce"] = [.998 if person != 7 else .99999]*4
                rows.append(dict(subject=str(person), side="train" if person < 4 else "val", write=k,
                                 branches=branches, repeat_fifo_ce=[1.00001]*4))
        out = summarize_replay(np, rows)
        self.assertEqual(out["branch_evaluations"],160)
        self.assertTrue(out["expand"])
        self.assertEqual(out["validation_subjects_above_epsilon"],3)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
