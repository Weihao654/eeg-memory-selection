"""Phase 4 + Colab C1 Sequence-Head Architectures (parameter-matched ~75K–95K params).

All 4 architectures share identical strictly causal inputs (L=20 sliding window,
Tier 1 + Tier 2 + confidence-modulated LayerScale gated residual Tier 3):
  1. CausalGRU         (exact locked Phase 3 CausalDynamicsForecasterV2)
  2. CausalTCN         (3-layer dilated causal Conv1d d=1,2,4, k=3)
  3. CausalTransformer (2-layer strictly causal TransformerEncoder, d=64, nhead=4)
  4. CausalSSM         (2-layer pure-PyTorch diagonal gated causal exponential-decay state-space recurrence)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _BaseGatedDynForecaster(nn.Module):
    """Shared input projection, T2 + LayerScale gated T3 fusion, and parallel output heads."""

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
        self.in_seq = 32 + d_t1 + 1  # 50
        self.res_proj = nn.Linear(self.in_seq, 64)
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
            self.t3_alpha = nn.Parameter(torch.full((64,), 0.05))
            self.post_norm = nn.LayerNorm(64)

        self.out_drop = nn.Dropout(0.25)
        self.stage_head = nn.Linear(64, 3 * 5)
        self.risk_head = nn.Linear(64, 4)
        self.joint_head = nn.Linear(64, 2)
        self.swa_head = nn.Linear(64, 3)

    def encode_sequence(self, seq_in: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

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
        seq_last = self.encode_sequence(seq_in)
        c_t = self.ctx_norm(seq_last + self.res_proj(seq_in[:, -1, :]))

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


class CausalGRU(_BaseGatedDynForecaster):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.gru = nn.GRU(self.in_seq, 64, num_layers=2, batch_first=True, dropout=0.25)

    def encode_sequence(self, seq_in: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(seq_in)
        return out[:, -1, :]


class _CausalTCNBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, k: int = 3, drop: float = 0.20) -> None:
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=k, dilation=dilation)
        self.norm1 = nn.LayerNorm(ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=k, dilation=dilation)
        self.norm2 = nn.LayerNorm(ch)
        self.drop = nn.Dropout(drop)

    def _causal_conv(self, conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        return conv(F.pad(x, (self.pad, 0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        h = self._causal_conv(self.conv1, x).transpose(1, 2)
        h = self.drop(F.gelu(self.norm1(h))).transpose(1, 2)
        h = self._causal_conv(self.conv2, h).transpose(1, 2)
        h = self.drop(F.gelu(self.norm2(h))).transpose(1, 2)
        return x + h


class CausalTCN(_BaseGatedDynForecaster):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.in_proj = nn.Linear(self.in_seq, 64)
        self.blocks = nn.ModuleList([_CausalTCNBlock(64, d) for d in (1, 2, 4)])

    def encode_sequence(self, seq_in: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(seq_in).transpose(1, 2)  # [B, 64, L]
        for blk in self.blocks:
            x = blk(x)
        return x[:, :, -1]


class CausalTransformer(_BaseGatedDynForecaster):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.in_proj = nn.Linear(self.in_seq, 64)
        self.pos_emb = nn.Parameter(torch.zeros(1, 20, 64))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.20,
            activation=F.gelu, batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)

    def encode_sequence(self, seq_in: torch.Tensor) -> torch.Tensor:
        L = seq_in.size(1)
        x = self.in_proj(seq_in) + self.pos_emb[:, :L, :]
        mask = nn.Transformer.generate_square_subsequent_mask(L, device=x.device, dtype=x.dtype)
        out = self.enc(x, mask=mask, is_causal=True)
        return out[:, -1, :]


class _DiagSSMLayer(nn.Module):
    """Pure-PyTorch diagonal causal selective/decay SSM block over short sequences (L=20)."""

    def __init__(self, d_model: int = 64, drop: float = 0.20) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.a_log = nn.Parameter(torch.linspace(-3.0, -0.2, d_model))
        self.dt_proj = nn.Linear(d_model, d_model)
        self.b_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        B, L, D = x.shape
        h_in = self.norm(x)
        u, z = self.in_proj(h_in).chunk(2, dim=-1)
        dt = F.softplus(self.dt_proj(h_in))              # [B, L, D]
        decay = torch.exp(-dt * torch.exp(self.a_log))   # (0, 1)
        drive = self.b_proj(u) * dt

        s = torch.zeros((B, D), dtype=x.dtype, device=x.device)
        ys = []
        for t in range(L):
            s = decay[:, t, :] * s + drive[:, t, :]
            ys.append(s)
        y = torch.stack(ys, dim=1) * F.silu(z)
        return x + self.drop(self.out_proj(y))


class CausalSSM(_BaseGatedDynForecaster):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.in_proj = nn.Linear(self.in_seq, 64)
        self.ssm1 = _DiagSSMLayer(64)
        self.ssm2 = _DiagSSMLayer(64)

    def encode_sequence(self, seq_in: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(seq_in)
        x = self.ssm1(x)
        x = self.ssm2(x)
        return x[:, -1, :]


def build_sequence_head(arch: str, **kw) -> _BaseGatedDynForecaster:
    table = {
        "CausalGRU": CausalGRU,
        "CausalTCN": CausalTCN,
        "CausalTransformer": CausalTransformer,
        "CausalSSM": CausalSSM,
    }
    return table[arch](**kw)
