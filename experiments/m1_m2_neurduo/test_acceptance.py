"""CPU-only regression checks for the real reader and frozen head leaf."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

WORK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORK / "src"))
from eeg_fm.modules.four_plus_four import FourPlusFour
from eeg_fm.config import EEGFMConfig
from eeg_fm.modules.memory_context import MemoryContext
from eeg_fm.state import SequenceBuffer


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class RetentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.cfg = SimpleNamespace(memory_bank_size=8, write_every_n_steps=4, fast_dim=11, slow_dim=7)
        self.reader = MemoryContext(self.cfg)
        self.tokens = torch.randn(4, 12, 7, requires_grad=True)
        self.fast = torch.randn(4, 49, 11, requires_grad=True)
        self.index = (torch.arange(49) + 1) // 4 - 1

    def mask(self, policy, available=None):
        return policy.sequence_mask(self.cfg, self.tokens, self.index, 2, 2, available)

    def test_model_config(self):
        self.assertIsNone(FourPlusFour.from_config(EEGFMConfig()))
        cfg = EEGFMConfig(memory_retention="r4h4", retention_actions=[[9,4]])
        self.assertEqual(FourPlusFour.from_config(cfg).actions, {9:4})
        for invalid in ({"memory_retention":"unknown"}, {"retention_actions":[[9,4]]},
                        {"memory_retention":"r4h4","retention_actions":[[9,2],[9,4]]},
                        {"memory_retention":"r4h4","memory_bank_size":16}):
            with self.assertRaises(ValueError):
                EEGFMConfig(**invalid)

    def test_fifo_outputs_loss_gradients(self):
        keep = self.mask(FourPlusFour())
        j = torch.arange(12)
        expected = (j <= self.index[:, None]) & (j > self.index[:, None] - 8)
        self.assertTrue(torch.equal(keep, expected.expand_as(keep)))
        grads = []
        for mask in (None, keep):
            result = self.reader.forward_sequence(self.fast, self.tokens, self.index, 8, mask)
            self.assertTrue(torch.isfinite(result).all() and not torch.count_nonzero(result[:, :3]))
            loss = result.square().mean()
            grad = torch.autograd.grad(loss, (self.fast, self.tokens, *self.reader.parameters()))
            grads.append((result.detach(), loss.detach(), *grad))
        for a,b in zip(*grads):
            self.assertTrue(torch.equal(a,b))

    def test_live_ids_mask_values_and_missing(self):
        active = torch.tensor([True, False, True, True])
        policy = FourPlusFour({9: 4})
        mask = self.mask(policy, active)
        self.assertFalse(mask[1].any())
        slots = policy.empty(self.cfg, 2, 2, "cpu", torch.float32)
        for j, value in enumerate(self.tokens.detach().unbind(1), start=1):
            slots = policy.advance(slots, j, value, active)
            for row in range(4):
                ids = slots.gen_write[row][slots.valid()[row]]
                expected = mask[row, j*4-1].nonzero().flatten() + 1
                self.assertTrue(torch.equal(ids, expected))
                self.assertTrue(torch.equal(slots.values[row][slots.valid()[row]], self.tokens[row,ids-1]))
                self.assertTrue(torch.equal(slots.gen_chunk[row][slots.valid()[row]], 4*ids-1))
            if j == 9:
                self.assertEqual(slots.gen_write[0].tolist(), [1,2,3,4,6,7,8,9])
            fast = self.fast[:,j*4-1]
            live = self.reader(fast, SequenceBuffer(slots.values, min(j,8))) * active[:,None]
            seq = self.reader.forward_sequence(fast[:,None], self.tokens, self.index[j*4-1:j*4], 8,
                                               mask[:,j*4-1:j*4])[:,0]
            torch.testing.assert_close(live, seq)
        self.assertFalse(policy.empty(self.cfg, 2, 2, "cpu", torch.float32).gen_write.any())

    def test_reader_rejects_future_over_capacity_and_cold_action(self):
        for t, ids in [(0,[0]), (45,list(range(9)))]:
            mask = self.mask(FourPlusFour())
            mask[0,t,ids] = True
            with self.assertRaises(ValueError):
                self.reader.forward_sequence(self.fast, self.tokens, self.index, 8, mask)
        with self.assertRaises(ValueError):
            self.mask(FourPlusFour({1:4}))
        with self.assertRaises(ValueError):
            self.mask(FourPlusFour({9:8}), torch.tensor([True,False,True,False]))


class PredictorTests(unittest.TestCase):
    @unittest.skipUnless(
        (WORK.parent / "neurduo_reproduction/experiments/ND-052/probe_future_predictor_v2.py").exists(),
        "requires external neurduo_reproduction ND-052/ND-053 fixtures",
    )
    def test_frozen_head_loop_on_generated_features(self):
        exp = WORK.parent / "neurduo_reproduction/experiments"
        core = load("m1_test_core", exp / "ND-052/probe_future_predictor_v2.py")
        leaf = load("m1_test_leaf", exp / "ND-053/integration_adapter.py")
        cfg = json.loads((exp / "ND-053/config-proposal.json").read_bytes())
        model = torch.nn.Linear(1,1).requires_grad_(False).eval()
        torch.manual_seed(17)
        data = {"train": [], "val": []}
        for side, count in (("train",4), ("val",2)):
            for _ in range(count):
                data[side].append(dict(states=torch.randn(20,2,256), state_mask=torch.arange(20)<19,
                                       targets=torch.randn(2,56,256), target_mask=torch.ones(2,56,dtype=torch.bool)))
        result = leaf.head_closed_loop(core, torch, np, model, "cpu", data, cfg,
                                       lambda *args, **kwargs: None, lambda *args: None)
        self.assertEqual(len(result["steps"]), 8)
        self.assertEqual(result["standardizer"]["count"], 448)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
