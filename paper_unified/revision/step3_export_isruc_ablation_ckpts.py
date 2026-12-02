"""Step 3 (M1 Revision Prep): Deterministically export locked-seed (20261118) T1_LocalSeq,
T2_PlusUltradian, and T3_FIFO32_Gated checkpoints for isruc_tiny and isruc_cbramod (30 .pt files),
audit test_preds & pooled R70 parity against sealed phase4_sealed_results.json, export exact
ISRUC-S1 train thresholds, and bundle into isruc_revision_ablation_ckpts.tar.gz.

Strictly ZERO writes to any sealed directory!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tarfile
import time

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

PHASE4_DIR = Path(r"D:\EEG\code\paper2_dynamics\phase4")
if str(PHASE4_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE4_DIR))

from colab_phase4_utils import matched_recall_metrics, sha256_file
from colab_run_phase4_and_c1 import _load_raw_fold, fit_fold_baselines, train_single_forecaster
from colab_sequence_heads import build_sequence_head


CACHE_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\caches")
PREP_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\prepped")
PA_DIR = PREP_DIR / "part_a_cache"
SEALED_CKPT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\outputs_local\isruc_phase4_ckpts")
SEALED_P4_JSON = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\outputs_local\phase4_sealed_results.json")

REV_DIR = Path(r"D:\EEG\code\paper_unified\revision")
OUT_CKPT_DIR = REV_DIR / "isruc_ablation_ckpts"
PARITY_JSON = REV_DIR / "isruc_ablation_parity.json"
THR_JSON = REV_DIR / "isruc_train_thresholds.json"
TAR_PATH = REV_DIR / "isruc_revision_ablation_ckpts.tar.gz"

EXPORT_TIERS = ("T1_LocalSeq", "T2_PlusUltradian", "T3_FIFO32_Gated")
TRACKS = ("isruc_tiny", "isruc_cbramod")
SEED = 20261118


@torch.no_grad()
def _eval_ckpt_on_split(ckpt_path: Path, dp: dict, d_raw: dict, tier: str, device: torch.device) -> np.ndarray:
    """Forward an exported checkpoint on test split and return joint_probs [N, 2]."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    use_t2 = tier != "T1_LocalSeq"
    use_t3 = tier in ("T3_FIFO32_Gated", "T3_Bal32_Gated")
    sfx = "fifo" if tier == "T3_FIFO32_Gated" else "bal"

    model = build_sequence_head("CausalGRU", use_t2=use_t2, use_t3=use_t3).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)

    def _pad(arr: np.ndarray, dtype) -> torch.Tensor:
        z = np.zeros((1,) + arr.shape[1:], dtype=dtype)
        return torch.from_numpy(np.concatenate([z, arr.astype(dtype, copy=False)], axis=0)).to(device)

    H_pad = _pad(d_raw["test_H"], np.float16)
    T1_pad = _pad(dp["test_t1"], np.float32)
    T2 = torch.from_numpy(dp["test_t2"]).to(device)
    M3 = torch.from_numpy(dp[f"test_m3_{sfx}"]).to(device)
    BR = torch.from_numpy(dp[f"test_br_{sfx}"]).to(device)
    SM = torch.from_numpy(dp[f"test_sim_{sfx}"]).to(device)
    widx = torch.from_numpy(dp["test_widx"]).to(device)
    wval = torch.from_numpy(dp["test_wval"]).unsqueeze(-1).to(device)

    n_tot = len(dp["test_Y"])
    jt_l = []
    for j0 in range(0, n_tot, 1024):
        idx = torch.arange(j0, min(n_tot, j0 + 1024), device=device)
        wi, wv = widx[idx], wval[idx]
        vo = model(
            H_pad[wi],
            torch.cat([T1_pad[wi], wv], dim=-1),
            T2[idx] if use_t2 else None,
            M3[idx] if use_t3 else None,
            BR[idx] if use_t3 else None,
            SM[idx] if use_t3 else None,
        )
        jt_l.append(torch.sigmoid(vo["joint_logits"]).cpu().numpy())
    return np.concatenate(jt_l, axis=0)


def main() -> None:
    t0 = time.monotonic()
    REV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Step 3 Export ISRUC Ablation Ckpts] device={device}", flush=True)

    sealed = json.loads(SEALED_P4_JSON.read_text(encoding="utf-8"))
    thresholds_out = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "tracks": {},
    }
    parity_out = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "per_ckpt": {},
        "pooled_r70_comparison": {},
    }

    for tk in TRACKS:
        thresholds_out["tracks"][tk] = {"folds": {}}
        parity_out["pooled_r70_comparison"][tk] = {}

        Y_l, v4_l, r_aro_l, r_lve_l, sn3_l, sun3_l = [], [], [], [], [], []
        tier_jp_l = {tr: [] for tr in EXPORT_TIERS}

        for fold in range(5):
            dp = np.load(PREP_DIR / f"{tk}_f{fold}_prep.npz", allow_pickle=False)
            d_raw = _load_raw_fold(CACHE_DIR, tk, fold)
            dp_dict = {k: dp[k] for k in dp.files}
            dp_dict["tr_ORIG_IDX"] = d_raw["tr_ORIG_IDX"]

            fb = fit_fold_baselines(dp_dict, st_bundle=None)
            m4_tr = dp["tr_valid_h4"]
            tr_Y = dp["tr_Y"]
            tr_r_aro = dp["tr_risk_y"][m4_tr, 1].astype(np.int64)
            tr_r_lve = dp["tr_risk_y"][m4_tr, 3].astype(np.int64)

            X_tr = np.hstack([dp["tr_t1_raw"], dp["tr_t2_raw"]]).astype(np.float64)
            clf_sust = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, solver="lbfgs"))
            clf_sust.fit(X_tr[m4_tr], dp["tr_joint_y"][m4_tr, 1].astype(np.int64))
            tr_b4_sust = clf_sust.predict_proba(X_tr)[:, 1]

            thr_b2_sust = matched_recall_metrics(
                dp["tr_Pcal"][m4_tr, 3].astype(np.float64),
                dp["tr_joint_y"][m4_tr, 1].astype(np.int64),
                tr_Y[m4_tr], tr_r_aro, tr_r_lve, 0.70,
            )["threshold"]
            thr_b4_sust = matched_recall_metrics(
                tr_b4_sust[m4_tr],
                dp["tr_joint_y"][m4_tr, 1].astype(np.int64),
                tr_Y[m4_tr], tr_r_aro, tr_r_lve, 0.70,
            )["threshold"]

            sealed_bal_ck = torch.load(
                SEALED_CKPT_DIR / f"{tk}_f{fold}_T3_Bal32_Gated.pt",
                map_location="cpu", weights_only=False,
            )

            fold_thrs = {
                "b2_cal70_safe": float(fb["thr_b2_cal70"]),
                "b2_cal70_sust": float(thr_b2_sust),
                "b4_cal70_safe": float(fb["thr_b4_cal70"]),
                "b4_cal70_sust": float(thr_b4_sust),
                "T3_Bal32_Gated": {
                    "thr_safe": float(sealed_bal_ck["cal70_thr_safe"]),
                    "thr_sust": float(sealed_bal_ck["cal70_thr_sust"]),
                },
            }

            Y_l.append(dp["test_Y"])
            v4_l.append(dp["test_valid_h4"])
            r_aro_l.append(dp["test_risk_y"][:, 1].astype(np.int64))
            r_lve_l.append(dp["test_risk_y"][:, 3].astype(np.int64))
            sn3_l.append(dp["test_joint_y"][:, 0].astype(np.int64))
            sun3_l.append(dp["test_joint_y"][:, 1].astype(np.int64))

            for tier in EXPORT_TIERS:
                ck_p = OUT_CKPT_DIR / f"{tk}_f{fold}_{tier}.pt"
                if ck_p.exists():
                    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                    thr_safe = float(ck["cal70_thr_safe"])
                    thr_sust = float(ck["cal70_thr_sust"])
                    jp_new = _eval_ckpt_on_split(ck_p, dp_dict, d_raw, tier, device)
                else:
                    res = train_single_forecaster(
                        CACHE_DIR, PREP_DIR, tk, fold, tier, "CausalGRU", SEED, device,
                        st_bundle=None, save_ckpt_path=ck_p,
                    )
                    thr_safe = float(res["thr_safe"])
                    thr_sust = float(res["thr_sust"])
                    jp_new = res["test_preds"]["joint_probs"]

                fold_thrs[tier] = {"thr_safe": thr_safe, "thr_sust": thr_sust}
                tier_jp_l[tier].append(jp_new)

                sealed_pa = np.load(PA_DIR / f"{tk}_f{fold}_{tier}.npz", allow_pickle=False)
                jp_sealed = sealed_pa["joint_probs"].astype(np.float64)
                abs_diff = np.abs(jp_new.astype(np.float64) - jp_sealed)
                key = f"{tk}_f{fold}_{tier}"
                parity_out["per_ckpt"][key] = {
                    "mean_abs_diff": round(float(abs_diff.mean()), 6),
                    "max_abs_diff": round(float(abs_diff.max()), 6),
                    "thr_safe": thr_safe,
                    "thr_sust": thr_sust,
                }
                print(
                    f"  [{key:34s}] mean_diff={abs_diff.mean():.5f} max_diff={abs_diff.max():.5f} "
                    f"thr=({thr_safe:.4f}, {thr_sust:.4f})",
                    flush=True,
                )

            thresholds_out["tracks"][tk]["folds"][f"fold{fold}"] = fold_thrs

        # Compute 5-fold mean thresholds for zero-shot MGH-994 B=40 transfer
        mean_thrs = {
            "b2_cal70_safe": float(np.mean([thresholds_out["tracks"][tk]["folds"][f"fold{f}"]["b2_cal70_safe"] for f in range(5)])),
            "b2_cal70_sust": float(np.mean([thresholds_out["tracks"][tk]["folds"][f"fold{f}"]["b2_cal70_sust"] for f in range(5)])),
            "b4_cal70_safe": float(np.mean([thresholds_out["tracks"][tk]["folds"][f"fold{f}"]["b4_cal70_safe"] for f in range(5)])),
            "b4_cal70_sust": float(np.mean([thresholds_out["tracks"][tk]["folds"][f"fold{f}"]["b4_cal70_sust"] for f in range(5)])),
        }
        for tier in (*EXPORT_TIERS, "T3_Bal32_Gated"):
            mean_thrs[tier] = {
                "thr_safe": float(np.mean([thresholds_out["tracks"][tk]["folds"][f"fold{f}"][tier]["thr_safe"] for f in range(5)])),
                "thr_sust": float(np.mean([thresholds_out["tracks"][tk]["folds"][f"fold{f}"][tier]["thr_sust"] for f in range(5)])),
            }
        thresholds_out["tracks"][tk]["five_fold_mean"] = mean_thrs

        # Pooled ISRUC R70 comparison vs sealed phase4_sealed_results.json
        v4 = np.concatenate(v4_l)
        Ym = np.concatenate(Y_l)[v4]
        arom = np.concatenate(r_aro_l)[v4]
        lvem = np.concatenate(r_lve_l)[v4]
        sn3m = np.concatenate(sn3_l)[v4]
        sun3m = np.concatenate(sun3_l)[v4]

        for tier in EXPORT_TIERS:
            jp_m = np.concatenate(tier_jp_l[tier], axis=0)[v4]
            m_safe = matched_recall_metrics(jp_m[:, 0].astype(np.float64), sn3m, Ym, arom, lvem, 0.70)
            m_sust = matched_recall_metrics(jp_m[:, 1].astype(np.float64), sun3m, Ym, arom, lvem, 0.70)

            ref_safe = sealed["tracks"][tk]["safe_curves"][f"{tier}_joint"]["rec_70"]
            ref_sust = sealed["tracks"][tk]["sust_curves"][f"{tier}_joint"]["rec_70"]

            diff_safe_pp = abs(m_safe["acr"] - ref_safe["acr"]) * 100.0
            diff_sust_pp = abs(m_sust["leave_n3_rate"] - ref_sust["leave_n3_rate"]) * 100.0
            parity_out["pooled_r70_comparison"][tk][tier] = {
                "exported_safe_acr_pct": round(m_safe["acr"] * 100.0, 4),
                "sealed_safe_acr_pct": round(ref_safe["acr"] * 100.0, 4),
                "diff_safe_acr_pp": round(diff_safe_pp, 4),
                "exported_sust_lve_pct": round(m_sust["leave_n3_rate"] * 100.0, 4),
                "sealed_sust_lve_pct": round(ref_sust["leave_n3_rate"] * 100.0, 4),
                "diff_sust_lve_pp": round(diff_sust_pp, 4),
            }
            print(
                f"  [PARITY {tk} {tier}] Safe ACR={m_safe['acr']*100:.2f}% (sealed {ref_safe['acr']*100:.2f}%, diff={diff_safe_pp:.3f}pp) | "
                f"Sust Lve={m_sust['leave_n3_rate']*100:.2f}% (sealed {ref_sust['leave_n3_rate']*100:.2f}%, diff={diff_sust_pp:.3f}pp)",
                flush=True,
            )
            assert diff_safe_pp <= 0.25 and diff_sust_pp <= 0.25, f"Parity diff > 0.25pp for {tk} {tier}"

    THR_JSON.write_text(json.dumps(thresholds_out, indent=2), encoding="utf-8")
    PARITY_JSON.write_text(json.dumps(parity_out, indent=2), encoding="utf-8")

    # Package 30 checkpoints + 2 metadata JSONs into a compact .tar.gz for Drive upload
    pt_files = sorted(OUT_CKPT_DIR.glob("*.pt"))
    assert len(pt_files) == 30, f"Expected 30 checkpoints, found {len(pt_files)}"
    with tarfile.open(TAR_PATH, "w:gz") as tf:
        tf.add(THR_JSON, arcname="isruc_train_thresholds.json")
        tf.add(PARITY_JSON, arcname="isruc_ablation_parity.json")
        for p in pt_files:
            tf.add(p, arcname=f"isruc_ablation_ckpts/{p.name}")

    mb = TAR_PATH.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[Step 3 DONE] Exported 30 ckpts + thresholds + parity in {time.monotonic()-t0:.1f}s | "
        f"Bundle={TAR_PATH} ({mb:.2f} MB, sha256={sha256_file(TAR_PATH)[:16]}...)",
        flush=True,
    )


if __name__ == "__main__":
    main()
