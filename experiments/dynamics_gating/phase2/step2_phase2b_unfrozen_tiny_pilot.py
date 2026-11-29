"""Phase 2B-Tiny Pilot: Low-LR Unfrozen Fine-Tuning of CausalTinySleepNet
with Auxiliary Multi-Horizon Dynamics Supervision (fold0 + fold1 val, test_calls = 0).

Tests directly whether unfreezing the waveform encoder unlocks extra precursors
beyond Frozen-Backbone + T3_PlusBal32Mem on both Sleep-EDF-SC and ISRUC-S1,
guiding the Local RTX 4070 vs. Colab A100 decision for CBraMod.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

R2_DIR = Path(r"D:\EEG\code\route2_generalization")
P1A_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase1a")
P2_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase2")
for p in (str(R2_DIR), str(P1A_DIR), str(P2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_m2_eval import eval_probs, softmax_np
from dynamics_core import (
    apply_v1_static_align_guard50,
    build_sliding_window_indices,
    build_tier1_tier2_features,
    build_tier3_dynamics_memory,
    compute_multihorizon_targets,
)
from step0_build_val_caches import compute_train_ref_stats, extract_isruc_full_split, extract_sc_full_split
from step1_gate1a_scenario_a import bootstrap_matched_recall, matched_recall_metrics
from step1_train_eval_3tier_phase2a import (
    eval_risk_bin,
    fit_frozen_emb_lr_gpu,
    fit_scalar_lr_baseline,
    seed_everything,
    train_and_eval_tier,
)
from train_eval_isruc_s1 import ISRUCCache, ISRUCWindowDataset, build_isruc_s1_splits
from train_eval_tinysleepnet_sleepedf import CausalTinySleepNet, SleepEDFCache, WindowDataset


RES_ROOT = R2_DIR / "results"
P1A_CACHE = Path(r"D:\EEG\code\paper2_dynamics\results\phase1a\caches")
P2A_JSON = Path(r"D:\EEG\code\paper2_dynamics\results\phase2a\phase2a_3tier_results.json")
OUT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase2a")
OUT_JSON = OUT_DIR / "phase2b_unfrozen_tiny_pilot.json"


class AuxDynamicsHead(nn.Module):
    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.stage_head = nn.Linear(128, 3 * 5)
        self.risk_head = nn.Linear(128, 4)
        self.joint_head = nn.Linear(128, 2)
        self.swa_head = nn.Linear(128, 3)

    def forward(self, f_ctx: torch.Tensor):
        z = self.net(f_ctx)
        return dict(
            stage_logits=self.stage_head(z).view(f_ctx.size(0), f_ctx.size(1), 3, 5),
            risk_logits=self.risk_head(z),
            joint_logits=self.joint_head(z),
            swa_pred=self.swa_head(z),
        )


def build_target_lookup(d: dict, prefix: str) -> dict[tuple[str, int], int]:
    rec = d[f"{prefix}_REC"]
    orig = d[f"{prefix}_ORIG_IDX"]
    return {(str(rec[i]), int(orig[i])): i for i in range(len(rec))}


class SCDynWindowDataset(Dataset):
    def __init__(self, cache: SleepEDFCache, fold: int, split: str, lookup: dict, tgt: dict, augment: bool) -> None:
        self.base = WindowDataset(cache, fold, split, augment=augment)
        self.cache = cache
        self.lookup = lookup
        self.tgt = tgt

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        X, y, mask, wid = self.base[idx]
        w = self.cache.windows[wid]
        rec = str(w["recording"])
        y_fut = np.full((20, 3), -100, dtype=np.int64)
        risk_y = np.zeros((20, 4), dtype=np.float32)
        joint_y = np.zeros((20, 2), dtype=np.float32)
        swa_fut = np.zeros((20, 3), dtype=np.float32)
        vh2 = np.zeros((20,), dtype=bool)
        vh4 = np.zeros((20,), dtype=bool)
        for pos in range(int(w["n_valid"])):
            row = self.lookup.get((rec, int(w["orig_epoch_idx"][pos])))
            if row is not None:
                y_fut[pos] = self.tgt["y_fut"][row]
                risk_y[pos] = self.tgt["risk_y"][row]
                joint_y[pos] = self.tgt["joint_y"][row]
                swa_fut[pos] = self.tgt["swa_fut"][row]
                vh2[pos] = bool(self.tgt["valid_h2"][row])
                vh4[pos] = bool(self.tgt["valid_h4"][row])
        return X, y, mask, y_fut, risk_y, joint_y, swa_fut, vh2, vh4


class ISRUCDynWindowDataset(Dataset):
    def __init__(self, cache: ISRUCCache, recs: list[dict], lookup: dict, tgt: dict, augment: bool) -> None:
        self.base = ISRUCWindowDataset(cache, recs, "tinysleepnet", augment=augment)
        self.cache = cache
        self.lookup = lookup
        self.tgt = tgt
        # Cache valid epoch mapping per rec_name: orig_idx in full array = raw index
        self.rec_names = {r["rec_name"] for r in recs}

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        X, y, mask, _ = self.base[idx]
        rec, _, start, n = self.base.windows[idx]
        y_fut = np.full((20, 3), -100, dtype=np.int64)
        risk_y = np.zeros((20, 4), dtype=np.float32)
        joint_y = np.zeros((20, 2), dtype=np.float32)
        swa_fut = np.zeros((20, 3), dtype=np.float32)
        vh2 = np.zeros((20,), dtype=bool)
        vh4 = np.zeros((20,), dtype=bool)
        for pos in range(n):
            if mask[pos]:
                row = self.lookup.get((rec, int(start + pos)))
                if row is not None:
                    y_fut[pos] = self.tgt["y_fut"][row]
                    risk_y[pos] = self.tgt["risk_y"][row]
                    joint_y[pos] = self.tgt["joint_y"][row]
                    swa_fut[pos] = self.tgt["swa_fut"][row]
                    vh2[pos] = bool(self.tgt["valid_h2"][row])
                    vh4[pos] = bool(self.tgt["valid_h4"][row])
        return X, y, mask, y_fut, risk_y, joint_y, swa_fut, vh2, vh4


def finetune_unfrozen_tiny_fold(
    cohort: str,
    fold: int,
    sc_cache: SleepEDFCache | None,
    isruc_cache: ISRUCCache | None,
    isruc_folds: dict | None,
    device: torch.device,
    epochs: int = 10,
) -> tuple[CausalTinySleepNet, dict]:
    seed_everything(20261118 + fold * 31)
    p1a_npz = np.load(P1A_CACHE / f"{cohort}_tiny_f{fold}.npz", allow_pickle=False)
    d = {k: p1a_npz[k] for k in p1a_npz.files}

    tgt_tr = compute_multihorizon_targets(d["tr_Y"], d["tr_SWA_REL"], d["tr_REC"], d["tr_ORIG_IDX"])
    tgt_va = compute_multihorizon_targets(d["val_Y"], d["val_SWA_REL"], d["val_REC"], d["val_ORIG_IDX"])
    lk_tr = build_target_lookup(d, "tr")
    lk_va = build_target_lookup(d, "val")

    if cohort == "sc":
        ckpt_p = RES_ROOT / "r2a_tinysleepnet_sleepedf" / f"fold{fold}_best.pt"
        in_ch = 2
        tr_ds = SCDynWindowDataset(sc_cache, fold, "train", lk_tr, tgt_tr, augment=True)
        va_ds = SCDynWindowDataset(sc_cache, fold, "val", lk_va, tgt_va, augment=False)
    else:
        ckpt_p = RES_ROOT / "r2c_isruc_s1_tinysleepnet" / f"fold{fold}_best.pt"
        in_ch = 6
        f_sp = isruc_folds[fold]
        tr_ds = ISRUCDynWindowDataset(isruc_cache, f_sp["train"], lk_tr, tgt_tr, augment=True)
        va_ds = ISRUCDynWindowDataset(isruc_cache, f_sp["val"], lk_va, tgt_va, augment=False)

    saved = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert saved["test_calls"] == 0
    model = CausalTinySleepNet(in_ch=in_ch, emb_dim=256, hidden_dim=128, num_classes=5).to(device)
    model.load_state_dict(saved["model"], strict=True)
    aux = AuxDynamicsHead(hidden_dim=128).to(device)

    tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    opt = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": 1.5e-4, "weight_decay": 1e-3},
            {"params": aux.parameters(), "lr": 1.5e-3, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    def _eval_va():
        model.eval()
        aux.eval()
        p_cur, y_cur = [], []
        nll_sum, n4_cnt = 0.0, 0
        with torch.no_grad():
            for X, y, mask, yf, ry, jy, sf, vh2, vh4 in va_dl:
                X = X.to(device, non_blocking=True)
                yf, ry, jy, vh4_t = yf.to(device), ry.to(device), jy.to(device), vh4.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.encode(X)
                    out, _ = model.lstm(h)
                    f_ctx = model.norm(out + model.skip(h))
                    zc = model.head(f_ctx)
                    ao = aux(f_ctx)
                m_np = mask.numpy()
                if m_np.any():
                    p_cur.append(softmax_np(zc.float().cpu().numpy()[m_np]))
                    y_cur.append(y.numpy()[m_np])
                if vh4_t.any():
                    st_v = ao["stage_logits"][vh4_t]
                    yf_v = yf[vh4_t]
                    st_ce = sum(F.cross_entropy(st_v[:, hi, :], yf_v[:, hi]) for hi in range(3)) / 3.0
                    rk_bce = F.binary_cross_entropy_with_logits(ao["risk_logits"][vh4_t], ry[vh4_t])
                    jt_bce = F.binary_cross_entropy_with_logits(ao["joint_logits"][vh4_t], jy[vh4_t])
                    cnt = int(vh4_t.sum().item())
                    nll_sum += float((st_ce + rk_bce + jt_bce).item()) * cnt
                    n4_cnt += cnt
        ev = eval_probs(np.concatenate(p_cur), np.concatenate(y_cur))
        return ev, nll_sum / max(n4_cnt, 1)

    base_ev, base_nll = _eval_va()
    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ep = 0
    print(f"  [Unfrozen Pilot {cohort} f{fold}] Ep00 frozen val MF1={base_ev['macro_f1']*100:.2f}% k={base_ev['kappa']:.4f}", flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        aux.train()
        for X, y, mask, yf, ry, jy, sf, vh2, vh4 in tr_dl:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            yf = yf.to(device, non_blocking=True)
            ry = ry.to(device, non_blocking=True)
            jy = jy.to(device, non_blocking=True)
            sf = sf.to(device, non_blocking=True)
            vh2_t = vh2.to(device, non_blocking=True)
            vh4_t = vh4.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.encode(X)
                out, _ = model.lstm(h)
                f_ctx = model.norm(out + model.skip(h))
                zc = model.head(model.drop(f_ctx))
                ao = aux(f_ctx)

                loss_cur = F.cross_entropy(zc.reshape(-1, 5), y.reshape(-1), ignore_index=-100)
                st_l = [F.cross_entropy(ao["stage_logits"][..., hi, :].reshape(-1, 5), yf[..., hi].reshape(-1), ignore_index=-100) for hi in range(3)]
                loss_st = sum(st_l) / 3.0
                r_bce = F.binary_cross_entropy_with_logits(ao["risk_logits"], ry, reduction="none")
                r_msk = torch.stack([vh2_t, vh4_t, vh2_t, vh4_t], dim=-1).float()
                loss_rk = (r_bce * r_msk).sum() / torch.clamp(r_msk.sum(), min=1.0)
                j_bce = F.binary_cross_entropy_with_logits(ao["joint_logits"], jy, reduction="none")
                j_msk = vh4_t.float().unsqueeze(-1).expand_as(j_bce)
                loss_jt = (j_bce * j_msk).sum() / torch.clamp(j_msk.sum(), min=1.0)
                swa_ok = (yf >= 0).float()
                loss_sw = (F.smooth_l1_loss(ao["swa_pred"], sf, reduction="none") * swa_ok).sum() / torch.clamp(swa_ok.sum(), min=1.0)

                loss = loss_cur + 0.40 * (loss_st + 2.0 * loss_rk + 1.5 * loss_jt + 0.25 * loss_sw)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(aux.parameters()), 1.0)
            opt.step()
        sched.step()

        ev, dyn_nll = _eval_va()
        # Composite score protects current kappa while rewarding lower dynamics NLL
        score = ev["kappa"] - 0.10 * dyn_nll
        if score > best_score:
            best_score = score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"    ep {ep:02d}/{epochs} | val MF1={ev['macro_f1']*100:.2f}% | k={ev['kappa']:.4f} | dynNLL={dyn_nll:.4f} *BEST*",
                flush=True,
            )

    model.load_state_dict(best_state, strict=True)
    return model, dict(best_ep=best_ep, frozen_val_mf1=base_ev["macro_f1"], frozen_val_kappa=base_ev["kappa"])


def run_cohort_pilot(cohort: str, sc_cache, isruc_cache, isruc_folds, device: torch.device) -> dict:
    t0 = time.monotonic()
    folds = []
    ft_meta = {}
    for fold in (0, 1):
        model, meta = finetune_unfrozen_tiny_fold(cohort, fold, sc_cache, isruc_cache, isruc_folds, device)
        ft_meta[f"f{fold}"] = meta
        ref = np.load(P1A_CACHE / f"{cohort}_tiny_f{fold}.npz", allow_pickle=False)
        if cohort == "sc":
            tr_arr = extract_sc_full_split(model, sc_cache, fold, "train", "tinysleepnet", device, compute_spec=False)
            va_arr = extract_sc_full_split(model, sc_cache, fold, "val", "tinysleepnet", device, compute_spec=False)
        else:
            tr_arr = extract_isruc_full_split(model, isruc_cache, isruc_folds[fold]["train"], "tinysleepnet", device, compute_spec=False)
            va_arr = extract_isruc_full_split(model, isruc_cache, isruc_folds[fold]["val"], "tinysleepnet", device, compute_spec=False)
        del model
        torch.cuda.empty_cache()

        assert np.array_equal(tr_arr["Y"], ref["tr_Y"]) and np.array_equal(va_arr["Y"], ref["val_Y"])
        refs = compute_train_ref_stats(tr_arr["Z2B"], tr_arr["Y"])
        Z_tr, P_tr = apply_v1_static_align_guard50(tr_arr["Z2B"], tr_arr["REC"], refs["mu_train"], refs["pi_train"])
        Z_va, P_va = apply_v1_static_align_guard50(va_arr["Z2B"], va_arr["REC"], refs["mu_train"], refs["pi_train"])

        tgt_tr = compute_multihorizon_targets(tr_arr["Y"], ref["tr_SWA_REL"], tr_arr["REC"], tr_arr["ORIG_IDX"])
        tgt_va = compute_multihorizon_targets(va_arr["Y"], ref["val_SWA_REL"], va_arr["REC"], va_arr["ORIG_IDX"])
        t1_tr, t2_tr = build_tier1_tier2_features(Z_tr, P_tr, ref["tr_SWA_REL"], ref["tr_SWA_ABS"], ref["tr_HF_REL"], tr_arr["REC"], tr_arr["ORIG_IDX"])
        t1_va, t2_va = build_tier1_tier2_features(Z_va, P_va, ref["val_SWA_REL"], ref["val_SWA_ABS"], ref["val_HF_REL"], va_arr["REC"], va_arr["ORIG_IDX"])
        m3_bal_tr = build_tier3_dynamics_memory(tr_arr["H"], P_tr, ref["tr_SWA_REL"], tr_arr["REC"], tr_arr["ORIG_IDX"], policy="balanced")
        m3_bal_va = build_tier3_dynamics_memory(va_arr["H"], P_va, ref["val_SWA_REL"], va_arr["REC"], va_arr["ORIG_IDX"], policy="balanced")

        def _zs(a, b):
            mu = a.mean(axis=0, keepdims=True)
            sd = np.maximum(a.std(axis=0, keepdims=True), 1e-5)
            return np.clip((a - mu) / sd, -10.0, 10.0).astype(np.float32), np.clip((b - mu) / sd, -10.0, 10.0).astype(np.float32)

        t1_tr_s, t1_va_s = _zs(t1_tr, t1_va)
        t2_tr_s, t2_va_s = _zs(t2_tr, t2_va)
        m3b_tr_s, m3b_va_s = _zs(m3_bal_tr, m3_bal_va)
        widx_tr, wval_tr = build_sliding_window_indices(tr_arr["REC"], tr_arr["ORIG_IDX"], L=20)
        widx_va, wval_va = build_sliding_window_indices(va_arr["REC"], va_arr["ORIG_IDX"], L=20)
        w_risk_tr = np.where((tr_arr["Y"] == 2) | (tr_arr["Y"] == 3) | (P_tr[:, 3] >= 0.10), 3.0, 1.0).astype(np.float32)

        folds.append(
            dict(
                fold=fold,
                tr=dict(H=tr_arr["H"].astype(np.float16), Y=tr_arr["Y"], REC=tr_arr["REC"], P_cal=P_tr, t1_raw=t1_tr, t2_raw=t2_tr, t1=t1_tr_s, t2=t2_tr_s, m3_bal=m3b_tr_s, widx=widx_tr, wval=wval_tr, w_risk=w_risk_tr, tgt=tgt_tr),
                va=dict(H=va_arr["H"].astype(np.float16), Y=va_arr["Y"], SUB=va_arr["SUB"], REC=va_arr["REC"], P_cal=P_va, t1_raw=t1_va, t2_raw=t2_va, t1=t1_va_s, t2=t2_va_s, m3_bal=m3b_va_s, widx=widx_va, wval=wval_va, tgt=tgt_va),
            )
        )

    P_cur = np.concatenate([b["va"]["P_cal"] for b in folds], axis=0)
    Y_cur = np.concatenate([b["va"]["Y"] for b in folds], axis=0)
    cur_eval = eval_probs(P_cur, Y_cur)

    v4 = np.concatenate([b["va"]["tgt"]["valid_h4"] for b in folds], axis=0)
    Y = Y_cur[v4]
    SUB = np.concatenate([b["va"]["SUB"] for b in folds], axis=0)[v4]
    P_cal = P_cur[v4]
    risk_y = np.concatenate([b["va"]["tgt"]["risk_y"] for b in folds], axis=0)[v4]
    joint_y = np.concatenate([b["va"]["tgt"]["joint_y"] for b in folds], axis=0)[v4]
    r_aro4 = risk_y[:, 1].astype(np.int64)
    r_lve4 = risk_y[:, 3].astype(np.int64)
    safe_n3 = joint_y[:, 0].astype(np.int64)
    sust_n3 = joint_y[:, 1].astype(np.int64)

    p0 = train_and_eval_tier(folds[0], "T3_PlusBal32Mem", f"unfrozen_{cohort}_tiny", device)
    p1 = train_and_eval_tier(folds[1], "T3_PlusBal32Mem", f"unfrozen_{cohort}_tiny", device)
    preds = {k: np.concatenate([p0[k], p1[k]], axis=0)[v4] for k in p0}

    m_pn3 = P_cal[:, 3] >= 0.50
    rp = preds["risk_probs"]
    jp = preds["joint_probs"]
    risk_eval = dict(
        aroH4=eval_risk_bin(r_aro4[m_pn3], rp[m_pn3, 1]),
        lveH4=eval_risk_bin(r_lve4[m_pn3], rp[m_pn3, 3]),
    )
    sc_safe = (0.5 * P_cal[:, 3] * (1.0 - rp[:, 1]) + 0.5 * jp[:, 0]).astype(np.float64)
    sc_sust = (0.5 * P_cal[:, 3] * (1.0 - rp[:, 3]) + 0.5 * jp[:, 1]).astype(np.float64)
    safe_r70 = matched_recall_metrics(sc_safe, safe_n3, Y, r_aro4, r_lve4, 0.70)
    sust_r70 = matched_recall_metrics(sc_sust, sust_n3, Y, r_aro4, r_lve4, 0.70)
    safe_r70.pop("sel_indices", None)
    sust_r70.pop("sel_indices", None)

    return dict(
        cohort=cohort,
        finetune_meta=ft_meta,
        unfrozen_v1_eval=cur_eval,
        unfrozen_t3_risk_pred_n3=risk_eval,
        unfrozen_t3_safe_r70=safe_r70,
        unfrozen_t3_sust_r70=sust_r70,
        elapsed_seconds=round(time.monotonic() - t0, 1),
    )


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sc_cache = SleepEDFCache()
    _, isruc_folds = build_isruc_s1_splits()
    isruc_cache = ISRUCCache()

    p2a = json.loads(P2A_JSON.read_text(encoding="utf-8")) if P2A_JSON.exists() else None

    res_isruc = run_cohort_pilot("isruc", sc_cache, isruc_cache, isruc_folds, device)
    res_sc = run_cohort_pilot("sc", sc_cache, isruc_cache, isruc_folds, device)

    print("\n=== [Phase 2B-Tiny Unfrozen Pilot vs Frozen+T3 Summary] ===", flush=True)
    for tk, pr in (("isruc_tiny", res_isruc), ("sc_tiny", res_sc)):
        uf_cur = pr["unfrozen_v1_eval"]
        uf_rk = pr["unfrozen_t3_risk_pred_n3"]
        uf_sa = pr["unfrozen_t3_safe_r70"]["acr"] * 100.0
        uf_su = pr["unfrozen_t3_sust_r70"]["leave_n3_rate"] * 100.0
        print(
            f"  {tk:10s} UNFRZ : curMF1={uf_cur['macro_f1']*100:.2f}% CE={uf_cur['ce']:.4f} | "
            f"aroAUROC={uf_rk['aroH4']['auroc']:.3f} lveAUROC={uf_rk['lveH4']['auroc']:.3f} | "
            f"SafeACR@70={uf_sa:.2f}% SustLve@70={uf_su:.2f}%",
            flush=True,
        )
        if p2a and tk in p2a["tracks"]:
            fr = p2a["tracks"][tk]
            fc = fr["current_v1_eval"]
            frk = fr["risk_metrics"]["pred_n3_ge_050"]["T3_PlusBal32Mem"]
            fsa = fr["safe_curves"]["T3_PlusBal32Mem_hybrid"]["rec_70"]["acr"] * 100.0
            fsu = fr["sust_curves"]["T3_PlusBal32Mem_hybrid"]["rec_70"]["leave_n3_rate"] * 100.0
            print(
                f"  {tk:10s} FROZEN: curMF1={fc['macro_f1']*100:.2f}% CE={fc['ce']:.4f} | "
                f"aroAUROC={frk['aroH4']['auroc']:.3f} lveAUROC={frk['lveH4']['auroc']:.3f} | "
                f"SafeACR@70={fsa:.2f}% SustLve@70={fsu:.2f}%",
                flush=True,
            )

    payload = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        test_calls=0,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        isruc_tiny=res_isruc,
        sc_tiny=res_sc,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase 2B Pilot DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
