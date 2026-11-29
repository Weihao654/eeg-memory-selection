"""Causal boundary prediction on shared pre-normalization frontend tokens."""

import torch
from torch import nn


SPANS = (4, 16, 64)
CHUNKS_PER_UNIT = 60


@torch.no_grad()
def future_targets(frontend, valid, epochs, available):
    batch, units = valid.shape
    _, chunks, channels, _ = frontend.shape
    if chunks != units * CHUNKS_PER_UNIT or epochs.shape != valid.shape or available.shape != (channels,):
        raise ValueError("Forecast inputs do not match the 30-second unit geometry")
    boundary = (torch.arange(units, device=frontend.device) + 1) * CHUNKS_PER_UNIT
    uninterrupted = valid[:, :-1] & valid[:, 1:] & (epochs[:, 1:] == epochs[:, :-1] + 1)
    one_unit = torch.nn.functional.pad(uninterrupted, (0, 1))
    two_units = torch.nn.functional.pad(uninterrupted[:, :-1] & uninterrupted[:, 1:], (0, 2))[:, :units]
    targets, masks = [], []
    for span in SPANS:
        offsets = boundary[:, None] + torch.arange(span, device=frontend.device)
        targets.append(frontend[:, offsets.clamp(max=chunks - 1)].mean(dim=2))
        contiguous = one_unit if span <= CHUNKS_PER_UNIT else two_units
        masks.append(contiguous[:, :, None] & available[None, None, :])
    return torch.stack(targets, dim=3), torch.stack(masks, dim=3)


class ForecastAuxiliary(nn.Module):
    def __init__(self, width):
        super().__init__()
        # Match the H3 architecture with its own initialization stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            self.trunk = nn.Linear(width, width)
            self.out = nn.Linear(width, width)
            self.span = nn.Parameter(torch.empty(len(SPANS), width))
            nn.init.normal_(self.span, std=0.02)
        self.register_buffer("target_mean", torch.zeros(width, dtype=torch.float64))
        self.register_buffer("target_std", torch.ones(width, dtype=torch.float64))
        self.register_buffer("weight", torch.tensor(0., dtype=torch.float64))

    @torch.no_grad()
    def set_calibration(self, mean, std, weight):
        mean = torch.as_tensor(mean, dtype=torch.float64, device=self.target_mean.device)
        std = torch.as_tensor(std, dtype=torch.float64, device=self.target_std.device)
        if (mean.shape != self.target_mean.shape or std.shape != self.target_std.shape
                or not torch.isfinite(mean).all() or not torch.isfinite(std).all()
                or not (std >= 1e-6).all() or not 0 < float(weight) < float("inf")):
            raise ValueError("Invalid forecast calibration")
        self.target_mean.copy_(mean)
        self.target_std.copy_(std)
        self.weight.fill_(float(weight))

    def forward(self, frontend, valid, epochs, available):
        states = frontend[:, CHUNKS_PER_UNIT-1::CHUNKS_PER_UNIT]
        targets, mask = future_targets(frontend, valid, epochs, available)
        mean, std = self.target_mean.to(states.dtype), self.target_std.to(states.dtype)
        hidden = torch.nn.functional.gelu(self.trunk((states - mean) / std))
        prediction = self.out(hidden.unsqueeze(3) + self.span)
        losses = torch.nn.functional.huber_loss(prediction, (targets - mean) / std, reduction="none").sum(-1)
        counts = mask.sum(dim=(0, 1, 2))
        sums = losses.masked_fill(~mask, 0.).sum(dim=(0, 1, 2))
        return (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1), counts
