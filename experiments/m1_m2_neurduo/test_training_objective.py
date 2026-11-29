"""CPU fixtures for the real M1-2 head, objective, and worker wiring."""

import copy
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
for _p in (str(HERE), str(WORK / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# This fixture uses the actual leaf modules and supplies its own data and context head.
finetune = ModuleType("eeg_fm.finetune")
finetune.__path__ = [str(WORK / "src/eeg_fm/finetune")]
sys.modules[finetune.__name__] = finetune
from build_training_worker import render
from eeg_fm.finetune.forecast_auxiliary import ForecastAuxiliary, future_targets
from eeg_fm.finetune.net_seq import SeqModel
from training_objective import calibrate, components, parameter_digest, tensors, training_loss


class Context(nn.Sequential):
    def __init__(self, classes, context_len, dropout):
        super().__init__(nn.Dropout(dropout), nn.Linear(4, classes))

    def forward(self, x, mask):
        return super().forward(x)


class Head(nn.Linear):
    def readout(self, tokens):
        return super().forward(tokens.mean(1))


class FakeBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.signal_patch_encoder = nn.Linear(1, 4)
        self.backbone.metadata_encoder = nn.Linear(1, 4)
        self.classifier = Head(4,4)
        self.cfg = SimpleNamespace(token_dim=4)
        self.register_buffer("_missing", torch.zeros(2))

    def frontend_continuous(self, x):
        chunks = x.transpose(2, 3).reshape(1,1200,2,1)
        return self.backbone.signal_patch_encoder(chunks) + self.backbone.metadata_encoder(chunks)

    def tokens_continuous(self, x, *, return_frontend=False):
        frontend = self.frontend_continuous(x)
        tokens = frontend.reshape(-1,120,4)
        return (tokens, frontend) if return_frontend else tokens


def build():
    with patch("eeg_fm.finetune.net_seq.StreamContextHead", Context):
        return SeqModel(FakeBase(), SimpleNamespace(context_len=20,num_of_classes=5,dropout=.1))


def fixture(index, *, valid_count=20):
    x = np.random.default_rng(index).normal(size=(1,20,2,60)).astype(np.float32)
    y = np.full((1,20),index % 5,dtype=np.int64)
    y[:,valid_count:] = -100
    return dict(X=x,y=y,mask=y!=-100,
                sources=[[{"orig_epoch_idx":j} if j<valid_count else None for j in range(20)]])


class TrainingTests(unittest.TestCase):
    def test_targets_respect_time_channels_and_stop_gradient(self):
        x = torch.arange(4*60*2.).view(1,240,2,1).requires_grad_()
        valid = torch.tensor([[True,True,True,False]])
        epochs = torch.tensor([[3,4,6,-1]])
        target, mask = future_targets(x,valid,epochs,torch.tensor([True,False]))
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(target[0,0,0,0], x[0,60:64,0].mean(0))
        self.assertEqual(mask.sum((0,1,2)).tolist(), [1,1,0])
        loss,_ = ForecastAuxiliary(1)(x,valid,epochs,torch.tensor([True,False]))
        loss.backward()
        self.assertGreater(float(x.grad[0,59,0].abs().sum()), 0.)
        self.assertEqual(int(torch.count_nonzero(x.grad)),1)

    def test_same_logits_rng_and_shared_init(self):
        model = build().eval()
        initial = parameter_digest(model)
        rng = torch.get_rng_state()
        model.attach_forecast_auxiliary()
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        self.assertEqual(parameter_digest(model,shared_only=True),initial)
        data = fixture(24)
        x,y,valid = tensors(data,"cpu")
        plain = model(x,valid)
        task,aux,counts = components(model,nn.CrossEntropyLoss(),x,y,valid,data)
        torch.testing.assert_close(task,nn.CrossEntropyLoss()(plain.reshape(-1,5),y.flatten()))
        self.assertTrue(torch.isfinite(aux))
        self.assertEqual(counts.tolist(),[38,38,36])

    def test_train_only_calibration_no_updates(self):
        model = build()
        model.attach_forecast_auxiliary()
        plan = json.loads((Path(__file__).parent/"comparison-sampling-plan.json").read_bytes())["h3"]
        seen = []
        rng = torch.get_rng_state()
        def load(index):
            seen.append(index)
            return fixture(index)
        result = calibrate(model,nn.CrossEntropyLoss(),load,plan,torch.device("cpu"))
        self.assertEqual(seen,[w["index"] for w in plan["train_windows"]])
        self.assertEqual(result["target_vectors"],1536)
        self.assertEqual(len(result["gradient_norms"]),8)
        self.assertEqual(result["optimizer_updates"],0)
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        self.assertGreater(result["weight"],0.)

    def test_tail_weight_and_resume_continuity(self):
        model = build()
        model.attach_forecast_auxiliary()
        model.forecast_auxiliary.set_calibration([0.]*4,[1.]*4,.01)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer,total_iters=3)
        shuffle = np.random.RandomState(0)
        indices = shuffle.permutation(11).tolist()
        def update(group):
            valid_counts = [20-i%4 for i in group]
            observations = []
            for index,n in zip(group,valid_counts):
                data = fixture(index,valid_count=n)
                loss,_ = training_loss(model,nn.CrossEntropyLoss(ignore_index=-100),
                                       *tensors(data,"cpu"),data)
                observations.append(loss.item())
                (loss*(n/sum(valid_counts))).backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            return observations, scheduler.get_last_lr()
        update(indices[:8])
        saved = copy.deepcopy((model.state_dict(),optimizer.state_dict(),scheduler.state_dict()))
        rng, order_state = torch.get_rng_state(), shuffle.get_state()
        reference = update(indices[8:])
        next_indices = shuffle.permutation(11).tolist()
        expected = parameter_digest(model)
        model.load_state_dict(saved[0])
        optimizer.load_state_dict(saved[1])
        scheduler.load_state_dict(saved[2])
        torch.set_rng_state(rng)
        shuffle.set_state(order_state)
        self.assertEqual(len(indices[8:]),3)
        self.assertEqual(update(indices[8:]),reference)
        self.assertEqual(parameter_digest(model),expected)
        self.assertEqual(shuffle.permutation(11).tolist(),next_indices)

    @unittest.skipUnless(
        (WORK.parent / "nd055_candidate_20261118_r3/experiments/ND-039/worker.py").exists(),
        "requires external ND-039 worker fixture",
    )
    def test_materialized_worker_uses_objective_in_both_train_paths(self):
        base=WORK.parent/"nd055_candidate_20261118_r3/experiments/ND-039/worker.py"
        worker=render(base.read_bytes()).decode()
        self.assertEqual(worker.count("training_loss(model,trainer.criterion"),2)
        self.assertIn("M1-2 resume calibration mismatch",worker)
        self.assertIn("logits=model(torch.from_numpy(data['X'])",worker)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
