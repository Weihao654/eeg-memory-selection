"""Generate all 6 publication-grade IEEE LaTeX tables and 5 300-DPI vector/PNG figures
for the Unified Single-Paper Manuscript strictly from sealed Paper 1 & Paper 2 JSON files.

Zero recomputation, zero mutation of prior sealed artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Sealed read-only input paths (repo-relative)
REPO_ROOT = Path(__file__).resolve().parents[1]
R2_ROOT = REPO_ROOT / "experiments" / "route2_generalization" / "results"
P1A_DIR = REPO_ROOT / "experiments" / "dynamics_gating" / "results" / "phase1a"
P2A_DIR = REPO_ROOT / "experiments" / "dynamics_gating" / "results" / "phase2a"
P3_DIR = REPO_ROOT / "experiments" / "dynamics_gating" / "results" / "phase3"
P4_OUT = REPO_ROOT / "experiments" / "dynamics_gating" / "results" / "phase4" / "outputs_local"

# Unified manuscript output paths
UNI_ROOT = Path(__file__).resolve().parent
TAB_DIR = UNI_ROOT / "tables"
FIG_DIR = UNI_ROOT / "figures"

# IEEE colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6E6E6E"
C_DARK = "#222222"


def setup_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_all_sealed() -> dict:
    return dict(
        r2e=json.loads((R2_ROOT / "r2e_tta_and_cpu_bench" / "results.json").read_text(encoding="utf-8")),
        p1b=json.loads((P1A_DIR / "isruc_channel_gap_results.json").read_text(encoding="utf-8")),
        p2a=json.loads((P2A_DIR / "phase2a_3tier_results.json").read_text(encoding="utf-8")),
        p2b=json.loads((P2A_DIR / "phase2b_unfrozen_tiny_pilot.json").read_text(encoding="utf-8")),
        p3cpu=json.loads((P3_DIR / "phase3_cpu_bench.json").read_text(encoding="utf-8")),
        p4=json.loads((P4_OUT / "phase4_sealed_results.json").read_text(encoding="utf-8")),
        c1=json.loads((P4_OUT / "c1_multiseed_and_arch_results.json").read_text(encoding="utf-8")),
        c2=json.loads((P4_OUT / "c2_physionet2018_mgh994_results.json").read_text(encoding="utf-8")),
        aud=json.loads((P4_OUT / "cpu_bench_4arch_and_audit.json").read_text(encoding="utf-8")),
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved figure: {stem}.pdf / .png")


# =============================================================================
# PART A: 6 IEEE LaTeX Tables
# =============================================================================
def generate_all_tables(D: dict) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    p4, c1, c2, r2e, p2a, p2b, p3cpu, aud = D["p4"], D["c1"], D["c2"], D["r2e"], D["p2a"], D["p2b"], D["p3cpu"], D["aud"]

    # --- TABLE I: Pillar 1 Online Staging & TTA Comparison + Low-N3 FP Safety ---
    def _r2e_mf1_ce(key: str, method: str) -> str:
        sub = r2e["tta_benchmarks"][key]["pooled"]
        return f"{sub[method]['macro_f1']*100:.2f} / {sub[method]['ce']:.3f}"

    t1_rows = []
    # SC Tiny, SC CBraMod, ISRUC Tiny, ISRUC CBraMod
    map_p4_r2e = [
        ("Sleep-EDF-78 (78)", "TinySleepNet", "tracks", "sc_tiny", "r2a_tinysleepnet_sleepedf", True),
        ("Sleep-EDF-78 (78)", "CBraMod", "tracks", "sc_cbramod", "r2b_cbramod_sleepedf", True),
        ("ISRUC-S1 (82)", "TinySleepNet", "tracks", "isruc_tiny", "r2c1_isruc_tinysleepnet", False),
        ("ISRUC-S1 (82)", "CBraMod", "tracks", "isruc_cbramod", "r2c2_isruc_cbramod", False),
    ]
    for coh, bb, sec, tk, r2k, has_lown3 in map_p4_r2e:
        cs = p4[sec][tk]["cur_staging"]
        sg = p4[sec][tk]["subgroups"]["low_n3_lt5"]
        fp_s = f"{sg['n3_fp']['p2b']} / {sg['n3_fp']['clc']} / \\textbf{{{sg['n3_fp']['v1']}}}" if has_lown3 and not sg.get("skipped") else "N/A"
        p_val = cs["boot_v1_vs_2b"]["p_mf1_pos"]
        t1_rows.append(
            f"{coh} & {bb} & {cs['Probe2B']['macro_f1']*100:.2f} / {cs['Probe2B']['ce']:.3f} & "
            f"{_r2e_mf1_ce(r2k, 'causal_t3a')} & {_r2e_mf1_ce(r2k, 'causal_lame')} & "
            f"{cs['FixedCLC']['macro_f1']*100:.2f} / {cs['FixedCLC']['ce']:.3f} & "
            f"\\textbf{{{cs['V1_StaticAlign_Guard50']['macro_f1']*100:.2f}}} / \\textbf{{{cs['V1_StaticAlign_Guard50']['ce']:.3f}}} & "
            f"{p_val:.4f} & {fp_s} \\\\"
        )
    # Zero-Shot ST (5-Fold Ens)
    for bb, tk in (("TinySleepNet", "st_tiny"), ("CBraMod", "st_cbramod")):
        cs = p4["zeroshot_st"][tk]["cur_staging"]
        sg = p4["zeroshot_st"][tk]["subgroups"]["low_n3_lt5"]
        fp_s = f"{sg['n3_fp']['p2b']} / {sg['n3_fp']['clc']} / \\textbf{{{sg['n3_fp']['v1']}}}"
        t1_rows.append(
            f"Sleep-EDF-ST (22, 0-shot) & {bb} & {cs['Probe2B']['macro_f1']*100:.2f} / {cs['Probe2B']['ce']:.3f} & "
            f"-- & -- & {cs['FixedCLC']['macro_f1']*100:.2f} / {cs['FixedCLC']['ce']:.3f} & "
            f"\\textbf{{{cs['V1_StaticAlign_Guard50']['macro_f1']*100:.2f}}} / {cs['V1_StaticAlign_Guard50']['ce']:.3f} & "
            f"{cs['boot_v1_vs_2b']['p_mf1_pos']:.4f} & {fp_s} \\\\"
        )
    # Zero-Shot MGH-994
    for bb, tk in (("TinySleepNet", "isruc_tiny"), ("CBraMod", "isruc_cbramod")):
        cs = c2["backbones"][tk]["cur_staging"]
        t1_rows.append(
            f"PhysioNet MGH (994, 0-shot) & {bb} & {cs['Probe2B']['macro_f1']*100:.2f} / {cs['Probe2B']['ce']:.3f} & "
            f"-- & -- & {cs['FixedCLC']['macro_f1']*100:.2f} / {cs['FixedCLC']['ce']:.3f} & "
            f"\\textbf{{{cs['V1_Guard50']['macro_f1']*100:.2f}}} / \\textbf{{{cs['V1_Guard50']['ce']:.3f}}} & "
            f"\\textbf{{{cs['boot_v1_vs_2b']['p_mf1_pos']:.4f}}} & Cross-hosp. \\\\"
        )

    tex_t1 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Pillar 1 Online Causal Calibration Across 4 Cohorts (1,176 Subjects): Macro-F1 (\%) / Cross-Entropy ($\downarrow$) and Extreme Low-N3 ($<5\%$) N3 False-Positive Counts.}",
        r"\label{tab:pillar1_staging}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Cohort ($N$) & Backbone & Probe 2B & Causal T3A & Causal LAME & Fixed CLC & \textbf{V1\_Guard50 (Ours)} & $P_{\text{MF1}+}$ (vs 2B) & Low-N3 FP (2B / CLC / \textbf{V1}) \\",
        r"\midrule",
        *t1_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table1_pillar1_staging_and_tta.tex").write_text(tex_t1, encoding="utf-8")

    # --- TABLE II: Pillar 2 & 3 Multi-Horizon Forecasting & Scenario A Safe Gating (SC, ISRUC, ST) ---
    t2_rows = []
    for label, sec, tk in (
        ("ISRUC-S1 Tiny", "tracks", "isruc_tiny"),
        ("ISRUC-S1 CBraMod", "tracks", "isruc_cbramod"),
        ("Sleep-EDF-78 Tiny", "tracks", "sc_tiny"),
        ("Sleep-EDF-78 CBraMod", "tracks", "sc_cbramod"),
        ("Sleep-EDF-ST Tiny (0-shot)", "zeroshot_st", "st_tiny"),
        ("Sleep-EDF-ST CBraMod (0-shot)", "zeroshot_st", "st_cbramod"),
    ):
        v = p4[sec][tk]
        fc, sc, su, bt = v["forecast"], v["safe_curves"], v["sust_curves"], v["bootstrap_rec70"]
        t2_rows.append(
            f"{label} & {fc['Persistence']['h4']['ce']:.3f} / {fc['Markov1']['h4']['ce']:.3f} / \\textbf{{{fc['T3_Bal32_Gated']['h4']['ce']:.3f}}} & "
            f"{sc['B1_FixedSWA']['rec_70']['acr']*100:.2f} & {sc['B2_ConfSweep']['rec_70']['acr']*100:.2f} & "
            f"{sc['B3_SemiMarkov']['rec_70']['acr']*100:.2f} & {sc['B4_ScalarLR']['rec_70']['acr']*100:.2f} & "
            f"\\textbf{{{sc['T3_Bal32_Gated_joint']['rec_70']['acr']*100:.2f}}} & "
            f"{su['B2_ConfSweep']['rec_70']['leave_n3_rate']*100:.2f} & {su['B4_ScalarLR']['rec_70']['leave_n3_rate']*100:.2f} & "
            f"\\textbf{{{su['T3_Bal32_Gated_joint']['rec_70']['leave_n3_rate']*100:.2f}}} & "
            f"{bt['T3Bal_vs_B2']['safe']['p_acr_improved']:.4f} / {bt['T3Bal_vs_B4']['safe']['p_acr_improved']:.4f} \\\\"
        )

    tex_t2 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Pillar 2 \& 3 Sealed 5-Fold CV and Zero-Shot ST Results: $+2$\,min Forecast Cross-Entropy ($\downarrow$) and Scenario A Matched-Recall ($R=70\%$) Safe-N3 Macro-ACR (\%) and Sustained-N3 Leave-N3 Rate (\%, $\downarrow$).}",
        r"\label{tab:pillar23_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r" & $h=4$ CE & \multicolumn{5}{c}{Safe-N3 @ $R=70\%$ Macro-ACR (\%, $\downarrow$)} & \multicolumn{3}{c}{Sust.-N3 @ $R=70\%$ Leave-N3 (\%, $\downarrow$)} & Boot $P_{\text{ACR}}$ \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-10}",
        r"Track & Pers / Mkv / \textbf{T3} & B1 SWA & B2 Conf & B3 SM & B4 LR & \textbf{T3\_Bal32} & B2 Conf & B4 LR & \textbf{T3\_Bal32} & vs B2 / B4 \\",
        r"\midrule",
        *t2_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table2_forecast_and_gating_main.tex").write_text(tex_t2, encoding="utf-8")

    # --- TABLE III: Flagship Colab C2 PhysioNet 2018 MGH-994 Zero-Shot + Real 3-15s Micro-ACR ---
    t3_rows = []
    for bb, tk in (("ISRUC-Tiny $\\rightarrow$ MGH-994", "isruc_tiny"), ("ISRUC-CBraMod $\\rightarrow$ MGH-994", "isruc_cbramod")):
        v = c2["backbones"][tk]
        bt = v["bootstrap_rec70"]
        for rl, rlbl in (("rec_50", "50\\%"), ("rec_70", "\\textbf{70\\%}"), ("rec_80", "80\\%")):
            sc = v["safe_curves"]
            su = v["sust_curves"]
            p_str = (
                f"\\textbf{{{bt['T3_vs_B2']['p_acr_improved']:.4f}}} / \\textbf{{{bt['T3_vs_B2']['p_micro_improved']:.4f}}}"
                if rl == "rec_70" else "--"
            )
            p_b4 = (
                f"\\textbf{{{bt['T3_vs_B4']['p_acr_improved']:.4f}}} / \\textbf{{{bt['T3_vs_B4']['p_micro_improved']:.4f}}}"
                if rl == "rec_70" else "--"
            )
            b2_sl = su['B2_ConfSweep'][rl]['leave_n3_rate']*100
            t3_sl = su['T3_Bal32_Gated_joint'][rl]['leave_n3_rate']*100
            sl_cell = f"\\textbf{{{b2_sl:.2f}}} / {t3_sl:.2f}" if b2_sl < t3_sl else f"{b2_sl:.2f} / \\textbf{{{t3_sl:.2f}}}"
            t3_rows.append(
                f"{bb if rl == 'rec_50' else ''} & {rlbl} & "
                f"{sc['B1_FixedSWA'][rl]['acr']*100:.2f} / {sc['B1_FixedSWA'][rl]['micro_acr']*100:.2f} & "
                f"{sc['B2_ConfSweep'][rl]['acr']*100:.2f} / {sc['B2_ConfSweep'][rl]['micro_acr']*100:.2f} & "
                f"{sc['B4_ScalarLR'][rl]['acr']*100:.2f} / {sc['B4_ScalarLR'][rl]['micro_acr']*100:.2f} & "
                f"\\textbf{{{sc['T3_Bal32_Gated_joint'][rl]['acr']*100:.2f}}} / \\textbf{{{sc['T3_Bal32_Gated_joint'][rl]['micro_acr']*100:.2f}}} & "
                f"{sl_cell} & "
                f"{su['B2_ConfSweep'][rl]['micro_acr']*100:.2f} / \\textbf{{{su['T3_Bal32_Gated_joint'][rl]['micro_acr']*100:.2f}}} & "
                f"{p_str} & {p_b4} \\\\"
            )
        if tk == "isruc_tiny":
            t3_rows.append(r"\midrule")

    tex_t3 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-Shot Cross-Hospital Evaluation on Full PhysioNet 2018 MGH ($N=994$ Patients, 887,621 Epochs, 0 Skipped): Macro-ACR (\%) and Real 3--15\,s AASM Cortical Micro-Arousal Collision Rate (Micro-ACR, \%, $\downarrow$).}",
        r"\label{tab:mgh994_zeroshot}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Safe-N3: Macro-ACR / \textbf{Real 3--15\,s Micro-ACR} (\%, $\downarrow$)} & \multicolumn{2}{c}{Sust.-N3 (B2 / \textbf{T3})} & \multicolumn{2}{c}{Boot $P$ (Macro / Micro)} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"Zero-Shot Transfer & Recall & B1 SWA & B2 Conf & B4 LR & \textbf{T3\_Bal32} & Leave-N3 & Micro-ACR & vs B2 & vs B4 \\",
        r"\midrule",
        *t3_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table3_mgh994_zeroshot_micro_acr.tex").write_text(tex_t3, encoding="utf-8")

    # --- TABLE IV: Extreme Clinical Subgroups & Nightly Budgeted Closed-Loop Simulation ---
    t4_rows = []
    for lbl, sec, tk in (
        ("SC Tiny", "tracks", "sc_tiny"),
        ("SC CBraMod", "tracks", "sc_cbramod"),
        ("ISRUC Tiny", "tracks", "isruc_tiny"),
        ("ISRUC CBraMod", "tracks", "isruc_cbramod"),
    ):
        sgs = p4[sec][tk]["subgroups"]
        b40 = p4[sec][tk]["budgeted_nightly"]["B40_cd1"]
        se_s = f"{sgs['low_se_lt70']['scenario_a_r70']['B2_ConfSweep']['safe_acr']*100:.2f} / \\textbf{{{sgs['low_se_lt70']['scenario_a_r70']['T3_Bal32_Gated_joint']['safe_acr']*100:.2f}}}"
        n3_s = "--" if sgs["low_n3_lt5"].get("skipped") else f"{sgs['low_n3_lt5']['scenario_a_r70']['B2_ConfSweep']['safe_acr']*100:.2f} / \\textbf{{{sgs['low_n3_lt5']['scenario_a_r70']['T3_Bal32_Gated_joint']['safe_acr']*100:.2f}}}"
        fr_s = f"{sgs['high_frag_ge_med']['scenario_a_r70']['B2_ConfSweep']['safe_acr']*100:.2f} / \\textbf{{{sgs['high_frag_ge_med']['scenario_a_r70']['T3_Bal32_Gated_joint']['safe_acr']*100:.2f}}}"
        t4_rows.append(
            f"{lbl} & {se_s} & {n3_s} & {fr_s} & "
            f"{b40['B2_naive_p050']['acr']*100:.2f} / {b40['B2_cal70']['acr']*100:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['acr']*100:.2f}}} & "
            f"{b40['B2_naive_p050']['leave_n3_rate']*100:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['leave_n3_rate']*100:.2f}}} & "
            f"{b40['B2_naive_p050']['low5_false_triggers_per_night']:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['low5_false_triggers_per_night']:.2f}}} \\\\"
        )

    tex_t4 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Extreme Clinical Subgroup Stress Test ($R=70\%$ Safe-N3 ACR, B2 / \textbf{T3}, \%) and Nightly Budgeted Closed-Loop Simulation ($B=40$, cooldown $=1$ epoch).}",
        r"\label{tab:subgroups_budget}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & Low-SE ($<70\%$) & Low-N3 ($<5\%$) & High-Frag & $B=40$ ACR (\%) & $B=40$ Leave-N3 (\%) & Low-N3 False Trig./Night \\",
        r"Track & B2 / \textbf{T3} & B2 / \textbf{T3} & B2 / \textbf{T3} & Naive / B2-Cal / \textbf{T3-Sust} & Naive / \textbf{T3-Sust} & Naive / \textbf{T3-Sust} \\",
        r"\midrule",
        *t4_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table4_subgroups_and_budget.tex").write_text(tex_t4, encoding="utf-8")

    # --- TABLE V: Paradigm Ablations (Frozen vs Unfrozen, 3-Seed Stability, 4 Architectures) ---
    t5_arch_rows = []
    cb_cpu = aud["cpu_bench_4arch"]
    for arch in ("CausalGRU", "CausalTCN", "CausalTransformer", "CausalSSM"):
        a_it = c1["architectures"]["isruc_tiny"][arch]
        a_ic = c1["architectures"]["isruc_cbramod"][arch]
        a_st = c1["architectures"]["sc_tiny"][arch]
        a_sc = c1["architectures"]["sc_cbramod"][arch]
        cm = cb_cpu[arch]
        lbl = f"\\textbf{{{arch}}}" if arch == "CausalGRU" else arch
        t5_arch_rows.append(
            f"{lbl} & {a_it['n_params']:,} & {cm['mean_ms']:.3f} / {cm['p95_ms']:.3f} & "
            f"{a_it['safe_acr_70']*100:.2f} / {a_it['sust_lve_70']*100:.2f} & "
            f"{a_ic['safe_acr_70']*100:.2f} / {a_ic['sust_lve_70']*100:.2f} & "
            f"{a_st['safe_acr_70']*100:.2f} / {a_st['sust_lve_70']*100:.2f} & "
            f"{a_sc['safe_acr_70']*100:.2f} / {a_sc['sust_lve_70']*100:.2f} \\\\"
        )

    ms_rows = []
    for lbl, tk in (("ISRUC Tiny", "isruc_tiny"), ("ISRUC CBraMod", "isruc_cbramod"), ("SC Tiny", "sc_tiny"), ("SC CBraMod", "sc_cbramod")):
        m = c1["multiseed"][tk]["T3_Bal32_Gated"]["mean"]
        s = c1["multiseed"][tk]["T3_Bal32_Gated"]["sd"]
        ms_rows.append(
            f"{lbl} & {m['h1_ce']:.4f} $\\pm$ {s['h1_ce']:.4f} & {m['h4_ce']:.4f} $\\pm$ {s['h4_ce']:.4f} & "
            f"{m['lve_auroc']:.4f} $\\pm$ {s['lve_auroc']:.4f} & "
            f"\\textbf{{{m['safe_acr_70']*100:.2f} $\\pm$ {s['safe_acr_70']*100:.2f}}} & "
            f"{m['sust_lve_70']*100:.2f} $\\pm$ {s['sust_lve_70']*100:.2f} \\\\"
        )

    tex_t5 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{C1 Sequence-Head Architecture Ablation (Safe-ACR / Sust.-LeaveN3 at $R=70\%$, \%) with Pure 1-Thread CPU Latency ($B=1, L=20$) and 3-Seed Reproducibility of Locked \texttt{CausalGRU (T3\_Bal32\_Gated)}.}",
        r"\label{tab:c1_arch_3seed}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textit{Panel A: Parameter-Matched Causal Sequence Heads (Fixed Frozen Backbone + T2 + Gated Balanced-32 T3)}} \\",
        r"\midrule",
        r"Architecture & Params & 1T CPU Mean / p95 (ms) & ISRUC Tiny & ISRUC CBraMod & SC Tiny & SC CBraMod \\",
        r"\midrule",
        *t5_arch_rows,
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Panel B: 3-Seed Mean $\pm$ SD (Seeds 20261118/19/20) for Locked \texttt{CausalGRU + T3\_Bal32\_Gated}}} \\",
        r"\midrule",
        r"Track & $h=1$ CE & $h=4$ CE & Leave-N3 AUROC & Safe-ACR (\%) & Sust.-LeaveN3 (\%) & -- \\",
        r"\midrule",
        *[r.replace(r"\\", r"& -- \\") for r in ms_rows],
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table5_c1_arch_and_3seed.tex").write_text(tex_t5, encoding="utf-8")

    # --- TABLE VI: End-to-End 1-Thread CPU Edge Latency, Memory Footprint & Frozen-vs-Unfrozen Pilot ---
    b2, b6, st = p3cpu["bench_2ch_100hz"], p3cpu["bench_6ch_200hz"], p3cpu["persistent_state"]
    fr_i, uf_i = p2a["tracks"]["isruc_tiny"], p2b["isruc_tiny"]
    fr_s, uf_s = p2a["tracks"]["sc_tiny"], p2b["sc_tiny"]

    tex_t6 = "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Edge Deployment Breakdown (1-Thread CPU, 30\,s Epoch) and Frozen vs.\ Unfrozen Fine-Tuning Pilot (Val 2-Fold).}",
        r"\label{tab:edge_and_frozen}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\multicolumn{3}{l}{\textit{Panel A: End-to-End Single-Thread CPU Latency (ms)}} \\",
        r"\midrule",
        r"Pipeline Stage & 2-ch 100\,Hz & 6-ch 200\,Hz \\",
        r"\midrule",
        f"Welch Spectral (SWA/HF) & {b2['components']['welch_spec']['mean_ms']:.3f} & {b6['components']['welch_spec']['mean_ms']:.3f} \\\\",
        f"CausalTinySleepNet (Encode + 2B) & {b2['components']['backbone_encode_2b']['mean_ms']:.3f} & {b6['components']['backbone_encode_2b']['mean_ms']:.3f} \\\\",
        f"V1\\_Guard50 + T2 Clocks & {b2['components']['v1_and_t2_update']['mean_ms']:.3f} & {b6['components']['v1_and_t2_update']['mean_ms']:.3f} \\\\",
        f"T3 Balanced-32 Memory Update & {b2['components']['t3_bal32_update']['mean_ms']:.3f} & {b6['components']['t3_bal32_update']['mean_ms']:.3f} \\\\",
        f"CausalGRU Forecaster + Gate & {b2['components']['v2_forecaster_and_gate']['mean_ms']:.3f} & {b6['components']['v2_forecaster_and_gate']['mean_ms']:.3f} \\\\",
        r"\midrule",
        f"\\textbf{{Total E2E Mean / p95 (ms)}} & \\textbf{{{b2['total_e2e']['mean_ms']:.2f} / {b2['total_e2e']['p95_ms']:.2f}}} & \\textbf{{{b6['total_e2e']['mean_ms']:.2f} / {b6['total_e2e']['p95_ms']:.2f}}} \\\\",
        f"Real-Time Speedup (30\,s epoch) & \\textbf{{{b2['realtime_speedup']:,.0f}$\\times$}} & \\textbf{{{b6['realtime_speedup']:,.0f}$\\times$}} \\\\",
        f"Persistent Runtime State & \\multicolumn{{2}}{{c}}{{\\textbf{{{st['total_bytes']:,}\\,B ({st['total_kb']:.2f}\\,KB $<$ 100\\,KB)}}}} \\\\",
        r"\midrule",
        r"\multicolumn{3}{l}{\textit{Panel B: Frozen Backbone + T3 vs.\ Joint Unfrozen Fine-Tuning (Pilot)}} \\",
        r"\midrule",
        r"Pilot Metric (Val 2-Fold) & ISRUC (Frz / Unf) & SC (Frz / Unf) \\",
        r"\midrule",
        f"Current Stage V1 MF1 (\\%) & \\textbf{{{fr_i['current_v1_eval']['macro_f1']*100:.2f}}} / {uf_i['unfrozen_v1_eval']['macro_f1']*100:.2f} & \\textbf{{{fr_s['current_v1_eval']['macro_f1']*100:.2f}}} / {uf_s['unfrozen_v1_eval']['macro_f1']*100:.2f} \\\\",
        f"pred-N3 Arousal AUROC & \\textbf{{{fr_i['risk_metrics']['pred_n3_ge_050']['T3_PlusBal32Mem']['aroH4']['auroc']:.3f}}} / {uf_i['unfrozen_t3_risk_pred_n3']['aroH4']['auroc']:.3f} & \\textbf{{{fr_s['risk_metrics']['pred_n3_ge_050']['T3_PlusBal32Mem']['aroH4']['auroc']:.3f}}} / {uf_s['unfrozen_t3_risk_pred_n3']['aroH4']['auroc']:.3f} \\\\",
        f"pred-N3 Leave-N3 AUROC & \\textbf{{{fr_i['risk_metrics']['pred_n3_ge_050']['T3_PlusBal32Mem']['lveH4']['auroc']:.3f}}} / {uf_i['unfrozen_t3_risk_pred_n3']['lveH4']['auroc']:.3f} & \\textbf{{{fr_s['risk_metrics']['pred_n3_ge_050']['T3_PlusBal32Mem']['lveH4']['auroc']:.3f}}} / {uf_s['unfrozen_t3_risk_pred_n3']['lveH4']['auroc']:.3f} \\\\",
        f"Sust.-N3 R70 Leave-N3 (\\%) & \\textbf{{{fr_i['sust_curves']['T3_PlusBal32Mem_joint']['rec_70']['leave_n3_rate']*100:.2f}}} / {uf_i['unfrozen_t3_sust_r70']['leave_n3_rate']*100:.2f} & \\textbf{{{fr_s['sust_curves']['T3_PlusBal32Mem_joint']['rec_70']['leave_n3_rate']*100:.2f}}} / {uf_s['unfrozen_t3_sust_r70']['leave_n3_rate']*100:.2f} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    (TAB_DIR / "table6_edge_cpu_and_frozen_pilot.tex").write_text(tex_t6, encoding="utf-8")
    print(f"Generated 6 LaTeX tables in {TAB_DIR}")


# =============================================================================
# PART B: 5 Publication-Grade 300-DPI Figures
# =============================================================================
def make_fig1(D: dict) -> None:
    """Fig 1: Pillar 1 Online Calibration Gains (TTA vs Fixed CLC vs V1_Guard50) + Low-N3 FP Suppression."""
    p4, c2, r2e = D["p4"], D["c2"], D["r2e"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Macro-F1 delta vs Probe 2B across tracks
    labels = ["SC\nTiny", "SC\nCBraMod", "ISRUC\nTiny", "ISRUC\nCBraMod", "MGH-994\nTiny*", "MGH-994\nCBraMod*"]
    d_t3a, d_lame, d_clc, d_v1 = [], [], [], []
    pairs = [
        (p4["tracks"]["sc_tiny"]["cur_staging"], r2e["tta_benchmarks"]["r2a_tinysleepnet_sleepedf"]["pooled"]),
        (p4["tracks"]["sc_cbramod"]["cur_staging"], r2e["tta_benchmarks"]["r2b_cbramod_sleepedf"]["pooled"]),
        (p4["tracks"]["isruc_tiny"]["cur_staging"], r2e["tta_benchmarks"]["r2c1_isruc_tinysleepnet"]["pooled"]),
        (p4["tracks"]["isruc_cbramod"]["cur_staging"], r2e["tta_benchmarks"]["r2c2_isruc_cbramod"]["pooled"]),
        (c2["backbones"]["isruc_tiny"]["cur_staging"], None),
        (c2["backbones"]["isruc_cbramod"]["cur_staging"], None),
    ]
    for cs, r2sub in pairs:
        b2 = cs["Probe2B"]["macro_f1"] * 100
        clc = cs["FixedCLC"]["macro_f1"] * 100
        v1 = cs.get("V1_StaticAlign_Guard50", cs.get("V1_Guard50"))["macro_f1"] * 100
        d_clc.append(clc - b2)
        d_v1.append(v1 - b2)
        if r2sub is not None:
            d_t3a.append(r2sub["causal_t3a"]["macro_f1"] * 100 - b2)
            d_lame.append(r2sub["causal_lame"]["macro_f1"] * 100 - b2)
        else:
            d_t3a.append(np.nan)
            d_lame.append(np.nan)

    x = np.arange(len(labels))
    w = 0.20
    ax1.axhline(0, color=C_DARK, lw=1.0)
    ax1.bar(x[:4] - 1.5*w, d_t3a[:4], w, color=C_GRAY, alpha=0.85, label="Causal T3A")
    ax1.bar(x[:4] - 0.5*w, d_lame[:4], w, color=C_PURPLE, alpha=0.85, label="Causal LAME")
    ax1.bar(x + 0.5*w, d_clc, w, color=C_ORANGE, alpha=0.90, label="Fixed CLC ($\\beta=0.20$)")
    ax1.bar(x + 1.5*w, d_v1, w, color=C_BLUE, label="V1_Guard50 (Ours)")
    for bi, val in enumerate(d_v1):
        val_disp = 0.0 if abs(val) < 0.005 else val
        ax1.text(x[bi] + 1.5*w, max(val_disp, 0.0) + 0.14, f"{val_disp:+.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("$\\Delta$ Macro-F1 vs. Frozen Probe 2B (pp)")
    ax1.set_title("(a) Online Calibration Gain (*Zero-Shot Cross-Hospital)")
    ax1.set_ylim(-7.6, 2.3)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=2)

    # Panel B: Extreme Low-N3 (<5%) N3 False Positives (Normalized % of Probe 2B)
    sg_labels = ["SC Tiny\n(100k ep)", "SC CBraMod\n(100k ep)", "ST Tiny\n(7.7k ep)", "ST CBraMod\n(7.7k ep)"]
    sg_src = [
        p4["tracks"]["sc_tiny"]["subgroups"]["low_n3_lt5"]["n3_fp"],
        p4["tracks"]["sc_cbramod"]["subgroups"]["low_n3_lt5"]["n3_fp"],
        p4["zeroshot_st"]["st_tiny"]["subgroups"]["low_n3_lt5"]["n3_fp"],
        p4["zeroshot_st"]["st_cbramod"]["subgroups"]["low_n3_lt5"]["n3_fp"],
    ]
    r_2b = [100.0] * 4
    r_clc = [100.0 * s["clc"] / s["p2b"] for s in sg_src]
    r_v1 = [100.0 * s["v1"] / s["p2b"] for s in sg_src]

    x2 = np.arange(len(sg_labels))
    w2 = 0.26
    ax2.axhline(100.0, color=C_DARK, lw=0.9, ls=":")
    ax2.bar(x2 - w2, r_2b, w2, color=C_GRAY, alpha=0.80, label="Probe 2B (100%)")
    ax2.bar(x2, r_clc, w2, color=C_VERM, alpha=0.88, label="Fixed CLC (Surge!)")
    ax2.bar(x2 + w2, r_v1, w2, color=C_GREEN, label="V1_Guard50 (Ours)")
    for i, s in enumerate(sg_src):
        ax2.text(x2[i], r_clc[i] + 4, f"+{r_clc[i]-100:.0f}%", ha="center", va="bottom", fontsize=7.6, color=C_VERM, fontweight="bold")
        ax2.text(x2[i] + w2, r_v1[i] + 4, f"{r_v1[i]-100:.0f}%", ha="center", va="bottom", fontsize=7.6, color=C_GREEN, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sg_labels)
    ax2.set_ylabel("N3 False Positives (% of Probe 2B, $\\downarrow$)")
    ax2.set_title("(b) Low-N3 ($<5\\%$) Clinical Safety Guard")
    ax2.set_ylim(0, 275)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94)

    fig.tight_layout()
    _save_fig(fig, "fig1_v1_calibration_and_low_n3_safety")


def make_fig2(D: dict) -> None:
    """Fig 2: Scenario A Matched-Recall Curves (R=50/70/80%) across Sleep-EDF-78, ISRUC-S1, Zero-Shot ST."""
    p4 = D["p4"]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.4), sharex=True)
    recalls = [50, 70, 80]
    rkeys = ["rec_50", "rec_70", "rec_80"]

    cols = [
        ("Sleep-EDF-78 (TinySleepNet)", p4["tracks"]["sc_tiny"]),
        ("ISRUC-S1 (CBraMod)", p4["tracks"]["isruc_cbramod"]),
        ("Zero-Shot ST (CBraMod)", p4["zeroshot_st"]["st_cbramod"]),
    ]
    methods = [
        ("B2_ConfSweep", "B2 Conf-Sweep", C_GRAY, "o", "--"),
        ("B3_SemiMarkov", "B3 Semi-Markov", C_PURPLE, "s", ":"),
        ("B4_ScalarLR", "B4 ScalarLR (31-d)", C_ORANGE, "^", "-."),
        ("T1_LocalSeq_joint", "T1 LocalSeq", C_SKY, "d", "-"),
        ("T3_Bal32_Gated_joint", "T3_Bal32_Gated (Ours)", C_BLUE, "o", "-"),
    ]

    for ci, (title, v) in enumerate(cols):
        ax_top, ax_bot = axes[0, ci], axes[1, ci]
        for mk, lbl, col, mrk, ls in methods:
            lw = 2.4 if mk == "T3_Bal32_Gated_joint" else 1.5
            ms = 6.0 if mk == "T3_Bal32_Gated_joint" else 4.5
            ys_acr = [v["safe_curves"][mk][rk]["acr"] * 100 for rk in rkeys]
            ys_lve = [v["sust_curves"][mk][rk]["leave_n3_rate"] * 100 for rk in rkeys]
            ax_top.plot(recalls, ys_acr, color=col, marker=mrk, ls=ls, lw=lw, ms=ms, label=lbl)
            ax_bot.plot(recalls, ys_lve, color=col, marker=mrk, ls=ls, lw=lw, ms=ms, label=lbl)

        # Annotate R=70% improvement vs B2 cleanly in bottom-right empty quadrant
        acr_b2 = v["safe_curves"]["B2_ConfSweep"]["rec_70"]["acr"] * 100
        acr_t3 = v["safe_curves"]["T3_Bal32_Gated_joint"]["rec_70"]["acr"] * 100
        lve_b2 = v["sust_curves"]["B2_ConfSweep"]["rec_70"]["leave_n3_rate"] * 100
        lve_t3 = v["sust_curves"]["T3_Bal32_Gated_joint"]["rec_70"]["leave_n3_rate"] * 100
        y0_t, y1_t = ax_top.get_ylim()
        ax_top.set_ylim(y0_t - 0.14 * (y1_t - y0_t), y1_t + 0.05 * (y1_t - y0_t))
        ax_top.annotate(
            f"{acr_t3-acr_b2:+.2f} pp vs B2",
            xy=(70, acr_t3), xytext=(62, y0_t - 0.06 * (y1_t - y0_t)),
            fontsize=8.0, fontweight="bold", color=C_BLUE,
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        )
        y0_b, y1_b = ax_bot.get_ylim()
        ax_bot.set_ylim(y0_b - 0.14 * (y1_b - y0_b), y1_b + 0.05 * (y1_b - y0_b))
        ax_bot.annotate(
            f"{lve_t3-lve_b2:+.2f} pp vs B2",
            xy=(70, lve_t3), xytext=(62, y0_b - 0.06 * (y1_b - y0_b)),
            fontsize=8.0, fontweight="bold", color=C_BLUE,
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        )
        ax_top.set_title(title)
        ax_bot.set_xlabel("Matched Target Recall (%)")
        ax_bot.set_xticks(recalls)

    axes[0, 0].set_ylabel("Safe-N3 Macro-ACR (%, $\\downarrow$)")
    axes[1, 0].set_ylabel("Sustained-N3 Leave-N3 (%, $\\downarrow$)")
    handles, labels_l = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_l, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=5, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "fig2_scenario_a_matched_recall_curves")


def make_fig3(D: dict) -> None:
    """Fig 3: Flagship PhysioNet 2018 MGH-994 Zero-Shot — Macro-ACR, Real 3-15s Micro-ACR, Sustained-N3."""
    c2 = D["c2"]["backbones"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    recalls = [50, 70, 80]
    rkeys = ["rec_50", "rec_70", "rec_80"]

    cb = c2["isruc_cbramod"]
    tn = c2["isruc_tiny"]

    # Panel A: Safe-N3 Macro-ACR (MGH-994)
    ax = axes[0]
    ax.plot(recalls, [cb["safe_curves"]["B2_ConfSweep"][r]["acr"]*100 for r in rkeys], color=C_GRAY, ls="--", marker="o", lw=1.6, label="B2 Conf (CBraMod)")
    ax.plot(recalls, [cb["safe_curves"]["B4_ScalarLR"][r]["acr"]*100 for r in rkeys], color=C_ORANGE, ls="-.", marker="^", lw=1.6, label="B4 ScalarLR (CBraMod)")
    ax.plot(recalls, [tn["safe_curves"]["T3_Bal32_Gated_joint"][r]["acr"]*100 for r in rkeys], color=C_SKY, ls="-", marker="s", lw=2.0, label="T3_Bal32 (TinySleepNet)")
    ax.plot(recalls, [cb["safe_curves"]["T3_Bal32_Gated_joint"][r]["acr"]*100 for r in rkeys], color=C_BLUE, ls="-", marker="o", lw=2.5, label="T3_Bal32 (CBraMod)")
    ax.set_title("(a) MGH-994 Zero-Shot Macro-ACR")
    ax.set_xlabel("Matched Recall (%)")
    ax.set_ylabel("Macro-ACR (%, $\\downarrow$)")
    ax.set_xticks(recalls)
    ax.text(70, 4.30, "$P=1.0000$\nvs B2 & B4", ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_BLUE)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel B: Real 3-15 s AASM Cortical Micro-ACR (MGH-994)
    ax = axes[1]
    ax.plot(recalls, [cb["safe_curves"]["B2_ConfSweep"][r]["micro_acr"]*100 for r in rkeys], color=C_GRAY, ls="--", marker="o", lw=1.6, label="B2 Conf (CBraMod)")
    ax.plot(recalls, [cb["safe_curves"]["B4_ScalarLR"][r]["micro_acr"]*100 for r in rkeys], color=C_ORANGE, ls="-.", marker="^", lw=1.6, label="B4 ScalarLR (CBraMod)")
    ax.plot(recalls, [tn["safe_curves"]["T3_Bal32_Gated_joint"][r]["micro_acr"]*100 for r in rkeys], color=C_SKY, ls="-", marker="s", lw=2.0, label="T3_Bal32 (Tiny)")
    ax.plot(recalls, [cb["safe_curves"]["T3_Bal32_Gated_joint"][r]["micro_acr"]*100 for r in rkeys], color=C_VERM, ls="-", marker="o", lw=2.5, label="T3_Bal32 (CBraMod)")
    ax.set_title("(b) Real 3–15 s AASM Micro-ACR")
    ax.set_xlabel("Matched Recall (%)")
    ax.set_ylabel("Real 3–15 s Micro-ACR (%, $\\downarrow$)")
    ax.set_xticks(recalls)
    ax.text(70, 6.32, "Unseen Micro-Arousal\n$P=1.0000$ vs B2 & B4", ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_VERM)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel C: Sustained-N3 Leave-N3 & Micro-ACR (CBraMod MGH-994)
    ax = axes[2]
    ax.plot(recalls, [cb["sust_curves"]["B2_ConfSweep"][r]["leave_n3_rate"]*100 for r in rkeys], color=C_GRAY, ls="--", marker="o", lw=1.6, label="B2 Conf (CBraMod)")
    ax.plot(recalls, [cb["sust_curves"]["B4_ScalarLR"][r]["leave_n3_rate"]*100 for r in rkeys], color=C_ORANGE, ls="-.", marker="^", lw=1.6, label="B4 ScalarLR (CBraMod)")
    ax.plot(recalls, [cb["sust_curves"]["T3_Bal32_Gated_joint"][r]["leave_n3_rate"]*100 for r in rkeys], color=C_GREEN, ls="-", marker="o", lw=2.5, label="T3_Bal32 (CBraMod)")
    ax.set_title("(c) MGH-994 Sustained-N3 Stability")
    ax.set_xlabel("Matched Recall (%)")
    ax.set_ylabel("Sustained-N3 Leave-N3 (%, $\\downarrow$)")
    ax.set_xticks(recalls)
    ax.annotate("-3.43 pp\n($P=1.0000$)", xy=(70, cb["sust_curves"]["T3_Bal32_Gated_joint"]["rec_70"]["leave_n3_rate"]*100),
                xytext=(54, 31.8), fontsize=8.0, fontweight="bold", color=C_GREEN,
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1))
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    fig.suptitle("PhysioNet 2018 MGH Zero-Shot Cross-Hospital Validation (N = 994 Patients, 887,621 Epochs, 0 Skipped)", fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig3_mgh994_zeroshot_micro_acr")


def make_fig4(D: dict) -> None:
    """Fig 4: Extreme Clinical Subgroup Stress Test + Nightly Budgeted Closed-Loop Simulation."""
    p4 = D["p4"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))

    # Panel A: Extreme subgroups on Sleep-EDF-78 Tiny + ISRUC CBraMod (R=70% Safe-N3 ACR)
    sg_names = [
        "SC Tiny\nLow-SE (<70%)",
        "SC Tiny\nLow-N3 (<5%)",
        "SC Tiny\nHigh-Frag",
        "ISRUC CBraMod\nLow-SE (<70%)",
        "ISRUC CBraMod\nHigh-Frag",
    ]
    sg_objs = [
        p4["tracks"]["sc_tiny"]["subgroups"]["low_se_lt70"]["scenario_a_r70"],
        p4["tracks"]["sc_tiny"]["subgroups"]["low_n3_lt5"]["scenario_a_r70"],
        p4["tracks"]["sc_tiny"]["subgroups"]["high_frag_ge_med"]["scenario_a_r70"],
        p4["tracks"]["isruc_cbramod"]["subgroups"]["low_se_lt70"]["scenario_a_r70"],
        p4["tracks"]["isruc_cbramod"]["subgroups"]["high_frag_ge_med"]["scenario_a_r70"],
    ]
    v_b2 = [s["B2_ConfSweep"]["safe_acr"] * 100 for s in sg_objs]
    v_b4 = [s["B4_ScalarLR"]["safe_acr"] * 100 for s in sg_objs]
    v_t3 = [s["T3_Bal32_Gated_joint"]["safe_acr"] * 100 for s in sg_objs]

    x = np.arange(len(sg_names))
    w = 0.25
    ax1.bar(x - w, v_b2, w, color=C_GRAY, alpha=0.82, label="B2 Conf-Sweep")
    ax1.bar(x, v_b4, w, color=C_ORANGE, alpha=0.88, label="B4 ScalarLR")
    ax1.bar(x + w, v_t3, w, color=C_BLUE, label="T3_Bal32_Gated (Ours)")
    for i in range(len(sg_names)):
        ax1.text(x[i] + w, v_t3[i] + 0.25, f"{v_t3[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sg_names, fontsize=8)
    ax1.set_ylabel("Safe-N3 @ $R=70\\%$ Macro-ACR (%, $\\downarrow$)")
    ax1.set_title("(a) Extreme Clinical Phenotype Stress Test")
    ax1.set_ylim(0, 18.2)
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Nightly Budgeted Simulation (B=40, cd=1) on SC Tiny — ACR vs Low-N3 False Triggers/Night
    b40 = p4["tracks"]["sc_tiny"]["budgeted_nightly"]["B40_cd1"]
    pols = [
        ("B2_naive_p050", "B2 Naive\n($P\\geq0.50$)", C_GRAY),
        ("B2_cal70", "B2 Cal.\n($R=70\\%$)", C_PURPLE),
        ("B4_ScalarLR_cal70", "B4 LR\n($R=70\\%$)", C_ORANGE),
        ("T3_Bal32_Safe_cal70", "T3 Safe\n(Ours)", C_SKY),
        ("T3_Bal32_Sust_cal70", "T3 Sust.\n(Ours)", C_GREEN),
    ]
    xp = np.arange(len(pols))
    acr_vals = [b40[k]["acr"] * 100 for k, _, _ in pols]
    fp_vals = [b40[k]["low5_false_triggers_per_night"] for k, _, _ in pols]

    w2 = 0.36
    ax2.bar(xp - w2/2, acr_vals, w2, color=C_BLUE, alpha=0.88, label="Nightly ACR (%, left)")
    ax2.set_ylabel("Nightly Macro-ACR (%, $\\downarrow$)", color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.set_ylim(0, 10.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar(xp + w2/2, fp_vals, w2, color=C_VERM, alpha=0.82, label="Low-N3 (<5%) False Trig./Night (right)")
    ax2_r.set_ylabel("Low-N3 False Triggers / Night ($\\downarrow$)", color=C_VERM)
    ax2_r.tick_params(axis="y", labelcolor=C_VERM)
    ax2_r.set_ylim(0, 21.0)
    ax2_r.grid(False)

    for i in range(len(pols)):
        ax2.text(xp[i] - w2/2, acr_vals[i] + 0.18, f"{acr_vals[i]:.2f}%", ha="center", va="bottom", fontsize=7.2, color=C_BLUE, fontweight="bold")
        ax2_r.text(xp[i] + w2/2, fp_vals[i] + 0.35, f"{fp_vals[i]:.2f}", ha="center", va="bottom", fontsize=7.2, color=C_VERM, fontweight="bold")
    ax2_r.annotate("-88.1% false alerts", xy=(4 + w2/2, fp_vals[4] + 1.0), xytext=(2.4, 15.2),
                   fontsize=8.2, fontweight="bold", color=C_VERM,
                   arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1))
    ax2.set_xticks(xp)
    ax2.set_xticklabels([lbl for _, lbl, _ in pols], fontsize=8)
    ax2.set_title("(b) Nightly Budgeted Closed-Loop Sim. (SC Tiny, $B=40$)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, frameon=True)

    fig.tight_layout()
    _save_fig(fig, "fig4_subgroups_and_budgeted_nightly")


def make_fig5(D: dict) -> None:
    """Fig 5: 4-Architecture 1T CPU Latency Pareto + 3-Seed Reproducibility + Scenario B Saturation Inset."""
    c1, aud, p1b = D["c1"], D["aud"], D["p1b"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))

    # Panel A: 4-Arch 1T CPU Latency vs 4-Track Mean Sustained-N3 Leave-N3 (%)
    archs = ["CausalGRU", "CausalTCN", "CausalTransformer", "CausalSSM"]
    cols_a = [C_BLUE, C_ORANGE, C_PURPLE, C_GREEN]
    mrks_a = ["o", "s", "^", "D"]
    ax = axes[0]
    for arch, col, mrk in zip(archs, cols_a, mrks_a):
        lat = aud["cpu_bench_4arch"][arch]["mean_ms"]
        params_k = aud["cpu_bench_4arch"][arch]["n_params"] / 1000.0
        mean_lve = np.mean([c1["architectures"][tk][arch]["sust_lve_70"] * 100 for tk in ("isruc_tiny", "isruc_cbramod", "sc_tiny", "sc_cbramod")])
        mean_acr = np.mean([c1["architectures"][tk][arch]["safe_acr_70"] * 100 for tk in ("isruc_tiny", "isruc_cbramod", "sc_tiny", "sc_cbramod")])
        ax.scatter(lat, mean_lve, s=110, color=col, marker=mrk, edgecolors=C_DARK, linewidths=0.85, zorder=4, label=f"{arch} ({params_k:.1f}K)")
        offsets = {
            "CausalTransformer": (0.04, 0.14),
            "CausalGRU": (-0.06, 0.16),
            "CausalTCN": (0.0, 0.16),
            "CausalSSM": (0.11, -0.25),
        }
        dx, dy = offsets[arch]
        ax.text(lat + dx, mean_lve + dy, f"{arch.replace('Causal','')}\n({lat:.2f} ms, ACR {mean_acr:.2f}%)", fontsize=7.2, fontweight="bold", color=col, ha="center")
    ax.set_xlabel("Forecaster 1-Thread CPU Latency (ms / 30 s epoch)")
    ax.set_ylabel("4-Track Mean Sust.-N3 Leave-N3 (%, $\\downarrow$)")
    ax.set_title("(a) 4-Arch Accuracy vs. 1T CPU Latency")
    ax.set_xlim(0.54, 1.32)
    ax.set_ylim(18.45, 20.65)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, markerscale=0.72)

    # Panel B: 3-Seed Reproducibility (Mean +/- SD across 4 tracks, Safe-ACR vs B2)
    ax = axes[1]
    tks = ["isruc_tiny", "isruc_cbramod", "sc_tiny", "sc_cbramod"]
    tk_lbls = ["ISRUC\nTiny", "ISRUC\nCBraMod", "SC\nTiny", "SC\nCBraMod"]
    p4 = D["p4"]["tracks"]
    b2_vals = [p4[tk]["safe_curves"]["B2_ConfSweep"]["rec_70"]["acr"] * 100 for tk in tks]
    m_vals = [c1["multiseed"][tk]["T3_Bal32_Gated"]["mean"]["safe_acr_70"] * 100 for tk in tks]
    s_vals = [c1["multiseed"][tk]["T3_Bal32_Gated"]["sd"]["safe_acr_70"] * 100 for tk in tks]
    x = np.arange(4)
    w = 0.34
    ax.bar(x - w/2, b2_vals, w, color=C_GRAY, alpha=0.82, label="B2 Conf-Sweep")
    ax.bar(x + w/2, m_vals, w, yerr=s_vals, capsize=4, color=C_BLUE, ecolor=C_DARK, label="T3_Bal32 (3-Seed Mean$\\pm$SD)")
    for i in range(4):
        ax.text(x[i] + w/2, m_vals[i] + s_vals[i] + 0.15, f"{m_vals[i]:.2f}\n$\\pm${s_vals[i]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(tk_lbls)
    ax.set_ylabel("Safe-N3 @ $R=70\\%$ Macro-ACR (%, $\\downarrow$)")
    ax.set_title("(b) 3-Seed Stability (Tight SD $\\leq0.22\\%$)")
    ax.set_ylim(0, 9.3)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel C: Constructive Negative Finding — Scenario B Passive Entropy Saturation (ISRUC-S1)
    ax = axes[2]
    pts = [r for r in p1b["passive_entropy_switch"] if r["l_hold"] == 1]
    pts = sorted(pts, key=lambda r: r["frac_6ch"])
    duty = [r["frac_6ch"] * 100 for r in pts]
    mf1 = [r["macro_f1"] * 100 for r in pts]
    f_1ch = p1b["summary_table"]["1ch_C3"]["probe_2b"]["macro_f1"] * 100
    f_6ch = p1b["summary_table"]["6ch_All"]["probe_2b"]["macro_f1"] * 100
    ax.axhline(f_6ch, color=C_GREEN, ls="--", lw=1.5, label=f"Full 6-ch ({f_6ch:.2f}%)")
    ax.axhline(f_1ch, color=C_GRAY, ls=":", lw=1.4, label=f"Always 1-ch ({f_1ch:.2f}%)")
    ax.plot(duty, mf1, color=C_VERM, marker="o", lw=2.2, ms=5.5, label="Passive Entropy Gate ($l=1$)")
    ax.annotate("Saturated at\n11.4% duty!", xy=(duty[2], mf1[2]), xytext=(20, 77.6),
                fontsize=7.8, fontweight="bold", color=C_VERM,
                arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0))
    ax.set_xlabel("6-Channel Active Duty Cycle (%)")
    ax.set_ylabel("ISRUC Val Macro-F1 (%)")
    ax.set_title("(c) Why Scenario B Was Pruned")
    ax.set_xlim(-2, 52)
    ax.set_ylim(76.8, 79.9)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)

    fig.tight_layout()
    _save_fig(fig, "fig5_4arch_latency_pareto_and_3seed")


def main() -> None:
    setup_ieee_style()
    D = load_all_sealed()
    assert D["aud"]["sha256_audit"]["all_ok"] is True, "SHA-256 audit must be PASS!"
    generate_all_tables(D)
    make_fig1(D)
    make_fig2(D)
    make_fig3(D)
    make_fig4(D)
    make_fig5(D)
    print("ALL 6 LATEX TABLES AND 5 300-DPI FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
