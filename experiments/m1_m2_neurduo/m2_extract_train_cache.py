"""Extract and cache frozen fold0 FIFO16 e08 whole-night (H, Z_2B, Y) for all 56 fold0 train subjects (0 updates, test_calls=0)."""

import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch


BASE = Path("/var/lib/nd055-vss-20261118-r1")
RELEASE = BASE / "release-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4"
CKPT = BASE / "control-m1-5-fold0-seed1-fifo16-headlr2e4-e20-r4/runs/m1-5-fold0-resume-seed1-fifo16-headlr2e4-e17-e20-r4/fold0/best.pt"
OUT_DIR = Path("/mnt/d/EEG/code/m1_memory_development/experiments/m1/evidence/m2-track2-r1")
CACHE_PATH = OUT_DIR / "fold0_train_cache.npz"


@torch.no_grad()
def run_context_varlen(ctx, h_seq):
    x = h_seq
    for layer, ln in zip(ctx.layers, ctx.lns):
        x = x + ctx.drop(layer(ln(x)))
    return ctx.out(ctx.norm(x))


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists():
        d = np.load(CACHE_PATH, allow_pickle=False)
        print(f"Cache already exists: {CACHE_PATH} ({len(d['Y'])} epochs, {len(set(d['SUB'].tolist()))} subjects)")
        return

    sys.path[:0] = [str(RELEASE), str(RELEASE / "source"), str(RELEASE / "experiments/ND-029"),
                    str(RELEASE / "experiments/ND-039")]
    from eeg_fm.finetune.net_eegfm import Model, load_model_config
    from eeg_fm.finetune.net_seq import SeqModel
    from loader import NativeWindowLoader

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    loader = NativeWindowLoader(
        window_policy="recording-bridge", fold=0, split="train",
        data_root=BASE / "input/ND-028", reference_root=RELEASE / "input/ND-029",
    )
    train_ids = sorted(loader.allowed)
    assert len(train_ids) == 6947, f"Expected 6947 fold0 train windows, got {len(train_ids)}"

    params = SimpleNamespace(
        channels=["Fpz", "Pz"], seg_sec=30, context_len=20,
        model_config=load_model_config(pretrain_config=str(RELEASE / "source/configs/pretrain/small.json")),
        cont_normalize="window", use_pretrained_weights=False, foundation_dir="",
        num_of_classes=5, dropout=0.1, readout_budget=12000, dataset="sleepedf", task="seq2seq",
        ckpt_path=None, resume=False,
    )
    model = SeqModel(Model(params), params)
    saved = torch.load(CKPT, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 8 and saved["counts"]["test_calls"] == 0
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()

    t0 = time.monotonic()
    records = defaultdict(list)
    # Process in micro-batches of 4 windows on GPU for ~3x faster extraction
    bs = 4
    for b0 in range(0, len(train_ids), bs):
        wids = train_ids[b0:b0 + bs]
        batch = loader.batch(wids)
        x = torch.as_tensor(batch["X"], device=device)
        m_np = batch["mask"]
        y = batch["y"]
        sources = batch["sources"]
        h_cpu = model.encode(x).detach().cpu().numpy().astype(np.float32)  # [B, 20, 256]
        for bi in range(len(wids)):
            for pos in range(20):
                if m_np[bi, pos]:
                    src = sources[bi][pos]
                    records[src["recording"]].append((int(src["orig_epoch_idx"]), h_cpu[bi, pos], int(y[bi, pos]), src["subject"]))
        if (b0 // bs) % 300 == 0 and b0 > 0:
            print(f"[train-cache] {b0}/{len(train_ids)} windows ({time.monotonic()-t0:.1f}s)", flush=True)

    print(f"[train-cache] backbone done in {time.monotonic()-t0:.1f}s ({len(records)} recordings); computing Probe 2B Z2B...", flush=True)

    H_list, Z2B_list, Y_list, SUB_list, REC_list, IDX_list = [], [], [], [], [], []
    for rec_id in sorted(records):
        rows = sorted(records[rec_id], key=lambda r: r[0])
        orig = np.array([r[0] for r in rows], dtype=np.int64)
        H = np.stack([r[1] for r in rows], axis=0)
        Y = np.array([r[2] for r in rows], dtype=np.int64)
        SUB = np.array([r[3] for r in rows])
        REC = np.array([rec_id] * len(rows))

        breaks = [0] + [i for i in range(1, len(orig)) if orig[i] != orig[i - 1] + 1] + [len(orig)]
        Z2B = np.zeros((len(rows), 5), dtype=np.float32)
        for s, e in zip(breaks[:-1], breaks[1:]):
            L_seg = e - s
            seg_h = torch.from_numpy(H[s:e]).to(device)
            if L_seg > 0:
                pref = run_context_varlen(model.context, seg_h[:min(19, L_seg)].unsqueeze(0))[0]
                Z2B[s:s + min(19, L_seg)] = pref.cpu().numpy()
            if L_seg > 19:
                win_idx = np.arange(L_seg - 19)[:, None] + np.arange(20)[None, :]
                for j0 in range(0, len(win_idx), 256):
                    bh = torch.from_numpy(H[s:e][win_idx[j0:j0 + 256]]).to(device)
                    Z2B[s + 19 + j0:s + 19 + j0 + len(bh)] = model.context(bh)[:, -1, :].cpu().numpy()

        H_list.append(H); Z2B_list.append(Z2B); Y_list.append(Y)
        SUB_list.append(SUB); REC_list.append(REC); IDX_list.append(orig)

    cache = dict(
        H=np.concatenate(H_list, axis=0),
        Z2B=np.concatenate(Z2B_list, axis=0),
        Y=np.concatenate(Y_list, axis=0),
        SUB=np.concatenate(SUB_list, axis=0),
        REC=np.concatenate(REC_list, axis=0),
        ORIG_IDX=np.concatenate(IDX_list, axis=0),
    )
    np.savez_compressed(CACHE_PATH, **cache)
    z = cache["Z2B"].astype(np.float64)
    z -= z.max(axis=-1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
    ce = float(-np.log(np.clip(p[np.arange(len(cache["Y"])), cache["Y"]], 1e-12, 1.0)).mean())
    acc = float((p.argmax(-1) == cache["Y"]).mean())
    print(
        f"[train-cache] DONE in {time.monotonic()-t0:.1f}s: {len(cache['Y'])} epochs, "
        f"{len(set(cache['SUB'].tolist()))} subjects, {len(records)} recordings | train-2B Acc={acc*100:.2f}%, CE={ce:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
