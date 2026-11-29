"""OS-independent backbone definitions for Colab C2 (6-ch CausalTinySleepNet & 6-ch CausalCBraModSleepNet).

Matches `train_eval_tinysleepnet_sleepedf.py` and `train_eval_cbramod_sleepedf.py` bit-for-bit
so frozen Route 2 checkpoints load with `strict=True` on Linux/Colab without Windows paths.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CBRAMOD_DIR = Path(__file__).resolve().parent / "cbramod"
if str(CBRAMOD_DIR) not in sys.path:
    sys.path.insert(0, str(CBRAMOD_DIR))

from models.cbramod import CBraMod


class DualScaleTinyEncoder(nn.Module):
    def __init__(self, in_ch: int = 2, emb_dim: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.fine = nn.Sequential(
            nn.Conv1d(in_ch, 96, kernel_size=50, stride=6, padding=22, bias=False),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=8, stride=8),
            nn.Dropout(0.3),
            nn.Conv1d(96, 128, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(4),
        )
        self.coarse = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=400, stride=50, padding=175, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Dropout(0.3),
            nn.Conv1d(64, 128, kernel_size=6, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=6, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(4),
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear((128 + 128) * 4, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C, T = x.shape
        x_flat = x.reshape(B * L, C, T)
        f1 = self.fine(x_flat).flatten(1)
        f2 = self.coarse(x_flat).flatten(1)
        h = self.proj(torch.cat([f1, f2], dim=-1))
        return h.view(B, L, -1)


class CausalTinySleepNet(nn.Module):
    def __init__(self, in_ch: int = 2, emb_dim: int = 256, hidden_dim: int = 128, num_classes: int = 5) -> None:
        super().__init__()
        self.encoder = DualScaleTinyEncoder(in_ch=in_ch, emb_dim=emb_dim, dropout=0.35)
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
            dropout=0.3,
        )
        self.skip = nn.Linear(emb_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(0.35)
        self.head = nn.Linear(hidden_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def context(self, h: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(h)
        out = self.norm(out + self.skip(h))
        return self.head(self.drop(out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.context(self.encode(x))


class CausalCBraModSleepNet(nn.Module):
    def __init__(self, in_ch: int = 2, emb_dim: int = 256, num_classes: int = 5, pretrained_path: Path | None = None) -> None:
        super().__init__()
        self.backbone = CBraMod(
            in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8
        )
        if pretrained_path is not None:
            sd = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            self.backbone.load_state_dict(sd, strict=True)
        self.backbone.proj_out = nn.Identity()

        self.patch_attn = nn.Linear(200, 1)
        self.epoch_proj = nn.Sequential(
            nn.Linear(200 * 2 + in_ch * 200, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, 20, emb_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=4, dim_feedforward=emb_dim * 4, dropout=0.2, activation=F.gelu, batch_first=True, norm_first=True
        )
        self.context_encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.ctx_norm = nn.LayerNorm(emb_dim)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C, S, P = x.shape
        feats = self.backbone(x.reshape(B * L, C, S, P))
        ch_mean = feats.mean(dim=2).reshape(B * L, C * 200)
        flat = feats.reshape(B * L, C * S, 200)
        w = torch.softmax(self.patch_attn(flat), dim=1)
        attn_pool = (w * flat).sum(dim=1)
        max_pool = flat.max(dim=1).values
        h = self.epoch_proj(torch.cat([attn_pool, max_pool, ch_mean], dim=-1))
        return h.view(B, L, -1)

    def context(self, h: torch.Tensor, use_pos: bool = True) -> torch.Tensor:
        L = h.size(1)
        if use_pos:
            if L <= self.pos_emb.size(1):
                h_in = h + self.pos_emb[:, :L, :]
            else:
                pad_pos = self.pos_emb[:, -1:, :].expand(1, L - self.pos_emb.size(1), -1)
                h_in = h + torch.cat([self.pos_emb, pad_pos], dim=1)
        else:
            h_in = h
        causal_mask = nn.Transformer.generate_square_subsequent_mask(L, device=h.device, dtype=h.dtype)
        out = self.context_encoder(h_in, mask=causal_mask, is_causal=True)
        return self.classifier(self.ctx_norm(out + h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.context(self.encode(x))
