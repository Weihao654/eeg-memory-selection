"""Phase 3 Shared Module: Zero-Init Confidence-Modulated Gated Residual Tier 3
Forecaster (`CausalDynamicsForecasterV2`) and Calibration Metrics (`compute_ece`).

Reuses strictly causal V1_StaticAlign_Guard50, Tier 1, Tier 2, and Tier 3
builders from `phase2/dynamics_core.py` read-only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

P2_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase2")
if str(P2_DIR) not in sys.path:
    sys.path.insert(0, str(P2_DIR))

from dynamics_core import (  # noqa: F401
    apply_v1_static_align_guard50,
    build_sliding_window_indices,
    build_tier1_tier2_features,
    build_tier3_dynamics_memory,
    compute_multihorizon_targets,
)


def extract_bank_ready_flag(m3_raw: np.ndarray) -> np.ndarray:
    """Explicit binary [N, 1] float32 mask indicating whether Balanced-32/FIFO-32 bank is non-empty."""
    return (m3_raw[:, 22:23] != 0.0).astype(np.float32)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Standard equal-width 10-bin Expected Calibration Error for binary or multiclass (top-1) probs."""
    yt = np.asarray(y_true)
    pr = np.asarray(probs, dtype=np.float64)
    if len(yt) == 0:
        return float("nan")
    if pr.ndim == 2:
        conf = pr.max(axis=-1)
        acc = (pr.argmax(axis=-1) == yt).astype(np.float64)
    else:
        conf = pr
        acc = yt.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(conf))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            m = (conf >= lo) & (conf <= hi)
        else:
            m = (conf > lo) & (conf <= hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


class CausalDynamicsForecasterV2(nn.Module):
    """Lightweight causal multi-horizon sleep-dynamics predictor (~78K params) with
    confidence-modulated LayerScale gated residual Tier 3 memory fusion.
    """

    def __init__(
        self,
        use_t2: bool = True,
        use_t3: bool = True,
        emb_dim: int = 256,
        d_t1: int = 17,
        d_t2: int = 14,
        d_t3: int = 23,
    ) -> None:
        super().__init__()
        self.use_t2 = use_t2
        self.use_t3 = use_t3

        self.h_proj = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(emb_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        in_seq = 32 + d_t1 + 1  # 50
        self.gru = nn.GRU(in_seq, 64, num_layers=2, batch_first=True, dropout=0.25)
        self.res_proj = nn.Linear(in_seq, 64)
        self.ctx_norm = nn.LayerNorm(64)

        fuse_in = 64
        if use_t2:
            self.t2_net = nn.Sequential(
                nn.Linear(d_t2, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(0.20),
            )
            fuse_in += 32

        self.base_lin = nn.Linear(fuse_in, 64)
        self.base_norm = nn.LayerNorm(64)

        if use_t3:
            self.t3_proj = nn.Sequential(
                nn.Linear(d_t3, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(64, 64),
            )
            self.t3_gate_net = nn.Linear(64 + 1, 64)
            # Near-zero LayerScale vector so training starts from T2's clean solution while allowing smooth gate opening
            self.t3_alpha = nn.Parameter(torch.full((64,), 0.05))
            self.post_norm = nn.LayerNorm(64)

        self.out_drop = nn.Dropout(0.25)
        self.stage_head = nn.Linear(64, 3 * 5)
        self.risk_head = nn.Linear(64, 4)
        self.joint_head = nn.Linear(64, 2)
        self.swa_head = nn.Linear(64, 3)

    def forward(
        self,
        h_seq: torch.Tensor,
        x_seq: torch.Tensor,
        u_t2: torch.Tensor | None = None,
        m_t3: torch.Tensor | None = None,
        bank_ready: torch.Tensor | None = None,
        sim_conf: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hp = self.h_proj(h_seq.float())
        seq_in = torch.cat([hp, x_seq], dim=-1)
        out, _ = self.gru(seq_in)
        c_t = self.ctx_norm(out[:, -1, :] + self.res_proj(seq_in[:, -1, :]))

        parts = [c_t]
        if self.use_t2 and u_t2 is not None:
            parts.append(self.t2_net(u_t2))
        h_base = self.base_norm(self.base_lin(torch.cat(parts, dim=-1)))

        if self.use_t3 and m_t3 is not None:
            m_emb = self.t3_proj(m_t3)
            if sim_conf is None:
                sim_conf = m_t3[:, 22:23]
            if bank_ready is None:
                bank_ready = torch.ones((h_base.size(0), 1), dtype=h_base.dtype, device=h_base.device)
            g = torch.sigmoid(self.t3_gate_net(torch.cat([h_base, sim_conf], dim=-1)))
            delta = bank_ready * (torch.tanh(self.t3_alpha) * g * m_emb)
            h_fused = self.post_norm(h_base + delta)
        else:
            h_fused = h_base

        f = self.out_drop(F.gelu(h_fused))

        return dict(
            stage_logits=self.stage_head(f).view(-1, 3, 5),
            risk_logits=self.risk_head(f),
            joint_logits=self.joint_head(f),
            swa_pred=self.swa_head(f),
        )
