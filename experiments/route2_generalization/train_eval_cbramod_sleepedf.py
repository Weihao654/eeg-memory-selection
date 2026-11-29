"""Track R2-B: Pretrained CBraMod (ICLR 2025, 9,000+ h TUEG Foundation Model) + Strictly Causal Transformer
Context Head (L=20) on the EXACT 5-fold Sleep-EDF-78 'recording-bridge' split
(78 disjoint held-out subjects, 153 full nights, 195,469 valid 30-second epochs).

Audit discipline:
- Loads official TUEG pretrained checkpoint: assets/cbramod/pretrained_weights.pth
- Strict test_calls = 0 during training & model selection (early-stopped solely by val_kappa).
- Exact locked M2 inference hyperparameters (beta=0.20, M=32, K=16, tau=0.1, alpha=0.15) with ZERO retuning.
- Evaluates Baseline, Probe 2A (unbounded whole-night causal self-attention), Stage 1 (Probe 2B, L=20 slide),
  Stage 2 (2B + CLC beta=0.20), Stage 3a/3b (Unsup FIFO-32 vs Balanced-32), and Stage 4 (Oracle Gate 1).
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CBRAMOD_ROOT = Path(r"D:\EEG\code\route2_generalization\assets\cbramod")
if str(CBRAMOD_ROOT) not in sys.path:
    sys.path.insert(0, str(CBRAMOD_ROOT))

from models.cbramod import CBraMod
from common_m2_eval import (
    boot_diff,
    eval_probs,
    evaluate_full_m2_stack,
    sha256_file,
    softmax_np,
)


REPRO_ROOT = Path(r"D:\EEG\code\neurduo_reproduction")
ND029_DIR = REPRO_ROOT / "results" / "ND-029"
PRETRAIN_WEIGHTS = CBRAMOD_ROOT / "pretrained_weights.pth"
OUT_DIR = Path(r"D:\EEG\code\route2_generalization\results\r2b_cbramod_pretrained_sleepedf")


def seed_everything(seed: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SleepEDFCache200Hz:
    """Fast lazy cache of ND-028 Sleep-EDF recordings."""

    def __init__(self) -> None:
        self.index = json.loads((ND029_DIR / "recording-bridge-index.json").read_text(encoding="utf-8"))
        self.windows = self.index["windows"]
        self.fold_refs = json.loads((ND029_DIR / "fold-window-references.json").read_text(encoding="utf-8"))[
            "recording-bridge"
        ]
        self.arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get_rec(self, rec_name: str, cache_dir: str) -> tuple[np.ndarray, np.ndarray]:
        if rec_name not in self.arrays:
            folder = REPRO_ROOT / cache_dir
            x = np.load(folder / "X.npy", mmap_mode="r", allow_pickle=False)
            y = np.load(folder / "y.npy", allow_pickle=False)
            self.arrays[rec_name] = (x, y)
        return self.arrays[rec_name]


class CBraModWindowDataset(Dataset):
    """ND-029 10-minute windows upsampled 100 Hz -> 200 Hz (30 x 200 patches) and scaled by /100 uV (CBraMod convention)."""

    def __init__(self, cache: SleepEDFCache200Hz, fold: int, split: str, augment: bool = False) -> None:
        self.cache = cache
        self.win_ids = sorted(cache.fold_refs[str(fold)][split])
        self.augment = augment

    def __len__(self) -> int:
        return len(self.win_ids)

    def __getitem__(self, idx: int):
        w = self.cache.windows[self.win_ids[idx]]
        n = w["n_valid"]
        start = w["cache_row_start"]
        x_arr, y_arr = self.cache.get_rec(w["recording"], w["cache_directory"])

        X = np.zeros((20, 2, 30, 200), dtype=np.float32)
        y = np.full((20,), -100, dtype=np.int64)
        mask = np.zeros((20,), dtype=bool)

        real_100 = np.array(x_arr[start : start + n], dtype=np.float32, copy=True)  # [n, 2, 3000] in uV
        # Exact polyphase 2x bandlimited upsampling: 100 Hz -> 200 Hz ([n, 2, 6000])
        real_200 = resample_poly(real_100, up=2, down=1, axis=-1).astype(np.float32)
        # Official CBraMod scaling: divide uV by 100.0 (clip extreme electrode pops at +/-15)
        real_200 = np.clip(real_200 / 100.0, -15.0, 15.0)
        if self.augment:
            scale = np.random.uniform(0.9, 1.1, size=(n, 2, 1)).astype(np.float32)
            real_200 = real_200 * scale

        X[:n] = real_200.reshape(n, 2, 30, 200)
        y[:n] = y_arr[start : start + n]
        mask[:n] = True
        return X, y, mask, self.win_ids[idx]


class CausalCBraModSleepNet(nn.Module):
    """Pretrained CBraMod (ICLR 2025, 9,000+ h TUEG) + Attention-Pooled Epoch Readout + Strictly Causal Transformer Head (L=20)."""

    def __init__(self, in_ch: int = 2, emb_dim: int = 256, num_classes: int = 5, pretrained_path: Path | None = None) -> None:
        super().__init__()
        self.backbone = CBraMod(
            in_dim=200,
            out_dim=200,
            d_model=200,
            dim_feedforward=800,
            seq_len=30,
            n_layer=12,
            nhead=8,
        )
        if pretrained_path is not None:
            sd = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            missing, unexpected = self.backbone.load_state_dict(sd, strict=True)
            assert not missing and not unexpected, f"Pretrained mismatch: {missing} / {unexpected}"
        self.backbone.proj_out = nn.Identity()

        # Compact epoch readout: mean + max + learned attention pooling over (C * 30) patches -> 256d
        self.patch_attn = nn.Linear(200, 1)
        self.epoch_proj = nn.Sequential(
            nn.Linear(200 * 2 + in_ch * 200, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )

        # Strictly causal 2-layer Transformer sequence context head (with learned positional bias up to L=20)
        self.pos_emb = nn.Parameter(torch.zeros(1, 20, emb_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=4,
            dim_feedforward=emb_dim * 4,
            dropout=0.2,
            activation=F.gelu,
            batch_first=True,
            norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.ctx_norm = nn.LayerNorm(emb_dim)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C, 30, 200]
        B, L, C, S, P = x.shape
        feats = self.backbone(x.reshape(B * L, C, S, P))  # [B*L, C, 30, 200]
        # Per-channel mean across 30s patches -> [B*L, C*200]
        ch_mean = feats.mean(dim=2).reshape(B * L, C * 200)
        # Global attention pool + max pool across all C*30 patches -> [B*L, 400]
        flat = feats.reshape(B * L, C * S, 200)
        w = torch.softmax(self.patch_attn(flat), dim=1)
        attn_pool = (w * flat).sum(dim=1)
        max_pool = flat.max(dim=1).values
        h = self.epoch_proj(torch.cat([attn_pool, max_pool, ch_mean], dim=-1))
        return h.view(B, L, -1)

    def context(self, h: torch.Tensor, use_pos: bool = True) -> torch.Tensor:
        # h: [B, L, emb_dim] (strictly causal upper-triangular mask)
        L = h.size(1)
        if use_pos:
            if L <= self.pos_emb.size(1):
                h_in = h + self.pos_emb[:, :L, :]
            else:
                # For Probe 2A unbounded whole-night carry: clamp positional embedding beyond L=20
                pad_pos = self.pos_emb[:, -1:, :].expand(1, L - self.pos_emb.size(1), -1)
                h_in = h + torch.cat([self.pos_emb, pad_pos], dim=1)
        else:
            h_in = h
        causal_mask = nn.Transformer.generate_square_subsequent_mask(L, device=h.device, dtype=h.dtype)
        out = self.context_encoder(h_in, mask=causal_mask, is_causal=True)
        return self.classifier(self.ctx_norm(out + h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.context(self.encode(x))


@torch.no_grad()
def eval_val_windows(model: CausalCBraModSleepNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    probs_list, y_list = [], []
    for X, y, mask, _ in loader:
        X = X.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model(X)
        z_np = z.float().cpu().numpy()
        y_np = y.numpy()
        m_np = mask.numpy()
        probs_list.append(softmax_np(z_np[m_np]))
        y_list.append(y_np[m_np])
    return eval_probs(np.concatenate(probs_list, axis=0), np.concatenate(y_list, axis=0))


@torch.no_grad()
def extract_full_night_arrays(
    model: CausalCBraModSleepNet,
    cache: SleepEDFCache200Hz,
    fold: int,
    split: str,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    ds = CBraModWindowDataset(cache, fold, split, augment=False)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)

    records = defaultdict(list)
    for X, y, mask, wids in dl:
        X = X.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_win = model.encode(X)
            z_base = model.context(h_win)
        h_cpu = h_win.float().cpu().numpy().astype(np.float32)
        zb_cpu = z_base.float().cpu().numpy().astype(np.float32)
        y_np = y.numpy()
        m_np = mask.numpy()
        for b, wid in enumerate(wids.tolist()):
            w = cache.windows[wid]
            for pos in range(20):
                if m_np[b, pos]:
                    records[w["recording"]].append(
                        (int(w["orig_epoch_idx"][pos]), h_cpu[b, pos], zb_cpu[b, pos], int(y_np[b, pos]), w["subject"])
                    )

    H_list, ZB_list, Z2A_list, Z2B_list, Y_list, SUB_list, REC_list = [], [], [], [], [], [], []
    for rec_id in sorted(records):
        rows = sorted(records[rec_id], key=lambda r: r[0])
        orig = np.array([r[0] for r in rows], dtype=np.int64)
        H = np.stack([r[1] for r in rows], axis=0)
        ZB = np.stack([r[2] for r in rows], axis=0)
        Y = np.array([r[3] for r in rows], dtype=np.int64)
        SUB = np.array([r[4] for r in rows])
        REC = np.array([rec_id] * len(rows))

        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2A = np.zeros((len(rows), 5), dtype=np.float32)
        Z2B = np.zeros((len(rows), 5), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            L_seg = e - s
            seg_h = torch.from_numpy(H[s:e]).to(device)
            # Probe 2A: unbounded full-night causal attention
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                Z2A[s:e] = model.context(seg_h.unsqueeze(0))[0].float().cpu().numpy()
                if L_seg > 0:
                    p_len = min(19, L_seg)
                    Z2B[s : s + p_len] = model.context(seg_h[:p_len].unsqueeze(0))[0].float().cpu().numpy()
                if L_seg > 19:
                    win_idx = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
                    for j0 in range(0, len(win_idx), 256):
                        bh = torch.from_numpy(H[s:e][win_idx[j0 : j0 + 256]]).to(device)
                        Z2B[s + 19 + j0 : s + 19 + j0 + len(bh)] = model.context(bh)[:, -1, :].float().cpu().numpy()

        H_list.append(H)
        ZB_list.append(ZB)
        Z2A_list.append(Z2A)
        Z2B_list.append(Z2B)
        Y_list.append(Y)
        SUB_list.append(SUB)
        REC_list.append(REC)

    return dict(
        H=np.concatenate(H_list, axis=0),
        ZB=np.concatenate(ZB_list, axis=0),
        Z2A=np.concatenate(Z2A_list, axis=0),
        Z2B=np.concatenate(Z2B_list, axis=0),
        Y=np.concatenate(Y_list, axis=0),
        SUB=np.concatenate(SUB_list, axis=0),
        REC=np.concatenate(REC_list, axis=0),
    )


def train_one_fold(cache: SleepEDFCache200Hz, fold: int, device: torch.device, epochs: int = 10, seed: int = 1) -> Path:
    ckpt_path = OUT_DIR / f"fold{fold}_best.pt"
    if ckpt_path.exists():
        print(f"[fold{fold}] Found existing checkpoint {ckpt_path.name}; skipping retrain.", flush=True)
        return ckpt_path

    seed_everything(seed * 100 + fold)
    train_ds = CBraModWindowDataset(cache, fold, "train", augment=True)
    val_ds = CBraModWindowDataset(cache, fold, "val", augment=False)
    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    model = CausalCBraModSleepNet(in_ch=2, emb_dim=256, num_classes=5, pretrained_path=PRETRAIN_WEIGHTS).to(device)
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Calibrated 2-group LR (M1 lesson: keep head LR 3x backbone, never 8x!)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.0e-4, "weight_decay": 5e-2},
            {"params": head_params, "lr": 3.0e-4, "weight_decay": 1e-2},
        ]
    )
    total_steps = len(train_dl) * epochs
    warmup_steps = min(len(train_dl), 500)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_kappa = -1.0
    best_ep = 0
    best_state = None
    best_val_metrics = None
    t0 = time.monotonic()

    print(
        f"\n=== [R2-B Pretrained CBraMod (9,000h TUEG)] Fold {fold} ({n_params:,} params, {len(train_ds)} train win) ===",
        flush=True,
    )
    accum = 1  # batch = 16 windows (320 epochs/update, ~2.7 GB VRAM in bf16)
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, n_steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step_i, (X, y, mask, _) in enumerate(train_dl, start=1):
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(X)
                loss = F.cross_entropy(logits.reshape(-1, 5), y.reshape(-1), ignore_index=-100) / accum
            loss.backward()
            if step_i % accum == 0 or step_i == len(train_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            loss_sum += float(loss.item() * accum)
            n_steps += 1

        vm = eval_val_windows(model, val_dl, device)
        is_best = vm["kappa"] > best_kappa
        if is_best:
            best_kappa = vm["kappa"]
            best_ep = ep
            best_val_metrics = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        mark = " *BEST*" if is_best else ""
        print(
            f"  ep {ep:02d}/{epochs} | loss={loss_sum/max(n_steps,1):.4f} | "
            f"val MF1={vm['macro_f1']*100:6.2f}% | k={vm['kappa']:.4f} | "
            f"N1={vm['per_class']['N1']*100:5.2f}% | REM={vm['per_class']['REM']*100:5.2f}% | "
            f"t={time.monotonic()-t0:.0f}s{mark}",
            flush=True,
        )

    torch.save(
        dict(
            fold=fold,
            seed=seed,
            best_epoch=best_ep,
            best_val_metrics=best_val_metrics,
            n_params=n_params,
            pretrained_sha256=sha256_file(PRETRAIN_WEIGHTS),
            test_calls=0,
            model=best_state,
        ),
        ckpt_path,
    )
    print(
        f"[fold{fold}] Saved best e{best_ep:02d} (val MF1={best_val_metrics['macro_f1']*100:.2f}%, k={best_kappa:.4f}) -> {ckpt_path.name}",
        flush=True,
    )
    return ckpt_path


def main() -> None:
    assert PRETRAIN_WEIGHTS.exists() and PRETRAIN_WEIGHTS.stat().st_size > 1_000_000, f"Missing {PRETRAIN_WEIGHTS}"
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[R2-B] Device: {device} | Pretrained CBraMod SHA256={sha256_file(PRETRAIN_WEIGHTS)[:12]}...", flush=True)

    cache = SleepEDFCache200Hz()
    ckpts = {}
    for fold in range(5):
        ckpts[fold] = train_one_fold(cache, fold, device, epochs=10, seed=1)

    print("\n=== ONE-SHOT SEALED 5-FOLD HELD-OUT TEST EVALUATION (PRETRAINED CBRAMOD, 78 SUBJECTS) ===", flush=True)
    per_fold_results = {}
    metas = {}
    pooled_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    pooled_Y, pooled_SUB, pooled_REC = [], [], []
    seen_subjects: set[str] = set()

    for fold in range(5):
        saved = torch.load(ckpts[fold], map_location="cpu", weights_only=False)
        assert saved["test_calls"] == 0
        model = CausalCBraModSleepNet(in_ch=2, emb_dim=256, num_classes=5, pretrained_path=None).to(device)
        model.load_state_dict(saved["model"], strict=True)
        arr = extract_full_night_arrays(model, cache, fold, "test", device)

        subs_this = sorted(set(arr["SUB"].tolist()))
        assert not seen_subjects.intersection(subs_this)
        seen_subjects.update(subs_this)

        fres, fprobs = evaluate_full_m2_stack(
            arr["H"], arr["ZB"], arr["Z2B"], arr["Y"], arr["SUB"], arr["REC"], Z2A=arr["Z2A"]
        )
        fk = f"fold{fold}_e{saved['best_epoch']:02d}"
        per_fold_results[fk] = fres
        metas[fk] = dict(
            fold=fold,
            best_epoch=saved["best_epoch"],
            n_params=saved["n_params"],
            ckpt_sha256=sha256_file(ckpts[fold]),
            pretrained_sha256=saved["pretrained_sha256"],
            n_subjects=len(subs_this),
            n_recordings=len(set(arr["REC"].tolist())),
            n_epochs=int(len(arr["Y"])),
            test_subjects=subs_this,
        )
        for mk, mp in fprobs.items():
            pooled_probs[mk].append(mp)
        pooled_Y.append(arr["Y"])
        pooled_SUB.append(arr["SUB"])
        pooled_REC.append(arr["REC"])

        print(
            f"  {fk} | Base={fres['baseline']['macro_f1']*100:.2f}% | "
            f"2A={fres['probe_2a']['macro_f1']*100:.2f}% | "
            f"2B={fres['probe_2b']['macro_f1']*100:.2f}% | "
            f"CLC={fres['clc_b02']['macro_f1']*100:.2f}% | "
            f"uFIFO={fres['clc02_unsup_fifo32']['macro_f1']*100:.2f}% | "
            f"uBal={fres['clc02_unsup_bal32']['macro_f1']*100:.2f}% | "
            f"oBal={fres['oracle_balanced32']['macro_f1']*100:.2f}%",
            flush=True,
        )

    Y78 = np.concatenate(pooled_Y, axis=0)
    SUB78 = np.concatenate(pooled_SUB, axis=0)
    REC78 = np.concatenate(pooled_REC, axis=0)
    P78 = {k: np.concatenate(v, axis=0) for k, v in pooled_probs.items()}

    pooled_res = {k: eval_probs(p, Y78) for k, p in P78.items()}
    pooled_res["n_folds"] = 5
    pooled_res["n_subjects"] = len(seen_subjects)
    pooled_res["n_recordings"] = len(set(REC78.tolist()))
    pooled_res["n_epochs"] = int(len(Y78))
    pooled_res["boot_2a_vs_base"] = boot_diff(P78["baseline"], P78["probe_2a"], Y78, SUB78)
    pooled_res["boot_2b_vs_base"] = boot_diff(P78["baseline"], P78["probe_2b"], Y78, SUB78)
    pooled_res["boot_clc02_vs_2b"] = boot_diff(P78["probe_2b"], P78["clc_b02"], Y78, SUB78)
    pooled_res["boot_clc02_vs_base"] = boot_diff(P78["baseline"], P78["clc_b02"], Y78, SUB78)
    pooled_res["boot_ubal_vs_base"] = boot_diff(P78["baseline"], P78["clc02_unsup_bal32"], Y78, SUB78)
    pooled_res["boot_ubal_vs_ufifo"] = boot_diff(P78["clc02_unsup_fifo32"], P78["clc02_unsup_bal32"], Y78, SUB78)
    pooled_res["boot_oracle_bal_vs_fifo"] = boot_diff(P78["oracle_fifo32"], P78["oracle_balanced32"], Y78, SUB78)

    fold_keys = list(per_fold_results.keys())
    five_fold_mean_sd = {}
    for mk in P78.keys():
        mf1s = [per_fold_results[fk][mk]["macro_f1"] * 100.0 for fk in fold_keys]
        ks = [per_fold_results[fk][mk]["kappa"] for fk in fold_keys]
        five_fold_mean_sd[mk] = dict(
            mf1_mean=float(np.mean(mf1s)),
            mf1_sd=float(np.std(mf1s, ddof=1)),
            kappa_mean=float(np.mean(ks)),
            kappa_sd=float(np.std(ks, ddof=1)),
        )

    out_payload = dict(
        track="R2-B_Pretrained_CBraMod_SleepEDF_5Fold",
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(time.monotonic() - t_all, 1),
        metas=metas,
        per_fold=per_fold_results,
        five_fold_mean_sd=five_fold_mean_sd,
        pooled_78_subjects=pooled_res,
    )
    res_path = OUT_DIR / "results.json"
    res_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    receipt = dict(
        status="SEALED_R2B_CBRAMOD_5FOLD_78SUBJECTS",
        sealed_at_utc=out_payload["sealed_at_utc"],
        n_disjoint_subjects=pooled_res["n_subjects"],
        n_recordings=pooled_res["n_recordings"],
        n_epochs=pooled_res["n_epochs"],
        pretrained_sha256=sha256_file(PRETRAIN_WEIGHTS),
        results_sha256=sha256_file(res_path),
    )
    (OUT_DIR / "seal_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    print("\n=== [R2-B POOLED 78-SUBJECT SEALED SUMMARY (PRETRAINED CBRAMOD)] ===", flush=True)
    for mk in ("baseline", "probe_2a", "probe_2b", "clc_b02", "clc02_unsup_fifo32", "clc02_unsup_bal32", "oracle_fifo32", "oracle_balanced32"):
        m = pooled_res[mk]
        print(
            f"  {mk:20s} | MF1={m['macro_f1']*100:6.3f}% | k={m['kappa']:.4f} | Acc={m['accuracy']*100:5.2f}% | "
            f"CE={m['ce']:.4f} | N1={m['per_class']['N1']*100:5.2f}% | N3={m['per_class']['N3']*100:5.2f}% | "
            f"REM={m['per_class']['REM']*100:5.2f}% | N1AP={m['n1_ap']:.4f}",
            flush=True,
        )
    for bk in ("boot_2a_vs_base", "boot_2b_vs_base", "boot_clc02_vs_2b", "boot_clc02_vs_base", "boot_ubal_vs_ufifo", "boot_oracle_bal_vs_fifo"):
        b = pooled_res[bk]
        print(
            f"  {bk:25s} | wins={b['wins']:6s} | CI=[{b['dmf1_ci'][0]:+.3f}, {b['dmf1_ci'][1]:+.3f}] pp | P>0={b['dmf1_p_pos']*100:.1f}%",
            flush=True,
        )
    print(f"[SEALED] {res_path} (sha256={receipt['results_sha256'][:12]}...)", flush=True)


if __name__ == "__main__":
    main()
