"""Print and archive a complete verified summary of all Route 2 sealed experiments."""

from __future__ import annotations

import json
from pathlib import Path


BASE = Path(r"D:\EEG\code\route2_generalization\results")
OUT_MD = Path(r"D:\EEG\code\route2_generalization\ROUTE2_SUMMARY_REPORT.md")


def main() -> None:
    lines: list[str] = [
        "# Route 2 Generalization & Pretraining Expansion — Sealed Summary Report",
        "",
        "All M2 inference hyperparameters remained **100% locked** (`beta=0.20`, `M=32`, `K=16`, `tau=0.1`, `alpha=0.15`; Oracle `alpha=0.30`) with **zero retuning** across all new backbones and clinical cohorts.",
        "",
    ]
    for name, pkey, title in (
        ("r2a_tinysleepnet_sleepedf", "pooled_78_subjects", "R2-A: Causal TinySleepNet on Sleep-EDF-78 (5-Fold, 78 Disjoint Subjects)"),
        ("r2b_cbramod_pretrained_sleepedf", "pooled_78_subjects", "R2-B: Pretrained CBraMod (9,000h TUEG) on Sleep-EDF-78 (5-Fold, 78 Disjoint Subjects)"),
        ("r2c_isruc_s1_tinysleepnet", "pooled_patients", "R2-C1: Causal TinySleepNet (6-Ch) on ISRUC-S1 Clinical Cohort (5-Fold, 82 Patients)"),
        ("r2c_isruc_s1_cbramod", "pooled_patients", "R2-C2: Pretrained CBraMod (9,000h TUEG, 6-Ch) on ISRUC-S1 Clinical Cohort (5-Fold, 82 Patients)"),
    ):
        d = json.loads((BASE / name / "results.json").read_text(encoding="utf-8"))
        rec = json.loads((BASE / name / "seal_receipt.json").read_text(encoding="utf-8"))
        p = d[pkey]
        pf = d["per_fold"]
        c_2b = sum(pf[f]["probe_2b"]["macro_f1"] > pf[f]["baseline"]["macro_f1"] for f in pf)
        c_clc2b = sum(pf[f]["clc_b02"]["macro_f1"] > pf[f]["probe_2b"]["macro_f1"] for f in pf)
        c_clc = sum(pf[f]["clc_b02"]["macro_f1"] > pf[f]["baseline"]["macro_f1"] for f in pf)
        c_ubal = sum(pf[f]["clc02_unsup_bal32"]["macro_f1"] > pf[f]["clc02_unsup_fifo32"]["macro_f1"] for f in pf)
        c_obal = sum(pf[f]["oracle_balanced32"]["macro_f1"] > pf[f]["oracle_fifo32"]["macro_f1"] for f in pf)

        hdr = f"## {title}\n- Subjects: `{p['n_subjects']}`, Epochs: `{p['n_epochs']:,}`, SHA-256: `{rec['results_sha256'][:16]}...`\n- Fold consistency (`/5`): `2B>Base={c_2b}/5`, `CLC>2B={c_clc2b}/5`, `CLC>Base={c_clc}/5`, `uBal>uFIFO={c_ubal}/5`, `oBal>oFIFO={c_obal}/5`\n"
        lines.append(hdr)
        lines.append("| Method | Pooled MF1 | k | Acc | CE | N1 F1 | N3 F1 | REM F1 | N1 AP |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mk in ("baseline", "probe_2a", "probe_2b", "clc_b02", "clc02_unsup_fifo32", "clc02_unsup_bal32", "oracle_fifo32", "oracle_random32", "oracle_balanced32"):
            m = p[mk]
            lines.append(
                f"| `{mk}` | {m['macro_f1']*100:.3f}% | {m['kappa']:.4f} | {m['accuracy']*100:.2f}% | "
                f"{m['ce']:.4f} | {m['per_class']['N1']*100:.2f}% | {m['per_class']['N3']*100:.2f}% | "
                f"{m['per_class']['REM']*100:.2f}% | {m['n1_ap']:.4f} |"
            )
        lines.append("")
        for bk in ("boot_2a_vs_base", "boot_2b_vs_base", "boot_clc02_vs_2b", "boot_clc02_vs_base", "boot_ubal_vs_base", "boot_ubal_vs_ufifo", "boot_oracle_bal_vs_fifo"):
            b = p[bk]
            lines.append(
                f"- `{bk}`: wins=`{b['wins']}`, 95% CI=`[{b['dmf1_ci'][0]:+.3f}, {b['dmf1_ci'][1]:+.3f}] pp`, `P>0={b['dmf1_p_pos']*100:.1f}%`"
            )
        lines.append("")

    st = json.loads((BASE / "r2d_zeroshot_sleepedf_st" / "results.json").read_text(encoding="utf-8"))
    lines.append(f"## R2-D: Zero-Shot Cross-Population Transfer to Sleep-EDF Telemetry (ST, {st['n_subjects']} Subjects, {st['n_recordings']} Nights, {st['n_epochs']:,} Epochs)")
    for mname, md in st["models"].items():
        pf = md["per_fold"]
        c_clc2b = sum(pf[f]["clc_b02"]["macro_f1"] > pf[f]["probe_2b"]["macro_f1"] for f in pf)
        c_ubal = sum(pf[f]["clc02_unsup_bal32"]["macro_f1"] > pf[f]["clc02_unsup_fifo32"]["macro_f1"] for f in pf)
        c_obal = sum(pf[f]["oracle_balanced32"]["macro_f1"] > pf[f]["oracle_fifo32"]["macro_f1"] for f in pf)
        lines.append(f"\n### {mname} (5-Fold Mean on ST; Fold wins: `CLC>2B={c_clc2b}/5`, `uBal>uFIFO={c_ubal}/5`, `oBal>oFIFO={c_obal}/5`)")
        lines.append("| Method | 5-Fold Mean +- SD MF1 | 5-Fold Mean k |")
        lines.append("|---|---:|---:|")
        for mk in ("baseline", "probe_2a", "probe_2b", "clc_b02", "clc02_unsup_fifo32", "clc02_unsup_bal32", "oracle_fifo32", "oracle_balanced32"):
            v = md["five_fold_mean"][mk]
            lines.append(f"| `{mk}` | {v['mf1_mean']:.3f}% +- {v['mf1_sd']:.2f}% | {v['kappa_mean']:.4f} |")

    report = "\n".join(lines) + "\n"
    OUT_MD.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
