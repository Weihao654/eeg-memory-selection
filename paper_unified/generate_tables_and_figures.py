"""Generate all 6 publication-grade IEEE LaTeX tables and 6 300-DPI vector/PNG figures
for the Revised Unified Single-Paper Manuscript strictly from sealed Paper 1, Paper 2,
and verified Major Revision JSON artifacts (`revision/`).

Zero recomputation, zero mutation of prior sealed artifacts.
"""

from __future__ import annotations

import hashlib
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

# Unified manuscript & revision paths
UNI_ROOT = Path(__file__).resolve().parent
REV_DIR = UNI_ROOT / "revision"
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
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_all_sealed() -> dict:
    rev_rcp = json.loads((REV_DIR / "seal_receipt_revision_mgh.json").read_text(encoding="utf-8"))
    s1_p = REV_DIR / "revision_mgh_m4_m5_chunks.json"
    s2_p = REV_DIR / "revision_mgh_m1_m5_full.json"
    assert _sha256(s1_p) == rev_rcp["stage1_sha256"], "SHA-256 mismatch on stage1 revision JSON"
    assert _sha256(s2_p) == rev_rcp["stage2_sha256"], "SHA-256 mismatch on stage2 revision JSON"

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
        m3cpu=json.loads((REV_DIR / "m3_cbramod_cpu_macs.json").read_text(encoding="utf-8")),
        loc_rev=json.loads((REV_DIR / "local_m2_m4st_m5_m6_results.json").read_text(encoding="utf-8")),
        rev_m45=json.loads(s1_p.read_text(encoding="utf-8")),
        rev_m15=json.loads(s2_p.read_text(encoding="utf-8")),
        rev_rcp=rev_rcp,
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved figure: {stem}.pdf / .png")


# =============================================================================
# PART A: 6 Revised IEEE LaTeX Tables
# =============================================================================
def generate_all_tables(D: dict) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    p4, c1, c2 = D["p4"], D["c1"], D["c2"]
    r2e, p2a, p2b, aud = D["r2e"], D["p2a"], D["p2b"], D["aud"]
    m3cpu, loc_rev, rev_m45, rev_m15 = D["m3cpu"], D["loc_rev"], D["rev_m45"], D["rev_m15"]

    # -------------------------------------------------------------------------
    # TABLE I: Pillar 1 Online Staging & TTA Comparison + Low-N3 FP (ALL 4 Cohorts)
    # -------------------------------------------------------------------------
    def _fmt_mc(mf1: float, ce: float, bold_mf1: bool = False, bold_ce: bool = False) -> str:
        s_m = f"\\textbf{{{mf1*100:.2f}}}" if bold_mf1 else f"{mf1*100:.2f}"
        s_c = f"\\textbf{{{ce:.3f}}}" if bold_ce else f"{ce:.3f}"
        return f"{s_m} / {s_c}"

    t1_rows = []
    # 1. Sleep-EDF-78 & ISRUC-S1 (In-domain CV)
    for coh, bb, tk, r2k, has_lown3, n_low5 in (
        ("Sleep-EDF-78 (78)", "TinySleepNet", "sc_tiny", "r2a_tinysleepnet_sleepedf", True, 73),
        ("Sleep-EDF-78 (78)", "CBraMod", "sc_cbramod", "r2b_cbramod_sleepedf", True, 73),
        ("ISRUC-S1 (82)", "TinySleepNet", "isruc_tiny", "r2c1_isruc_tinysleepnet", False, 0),
        ("ISRUC-S1 (82)", "CBraMod", "isruc_cbramod", "r2c2_isruc_cbramod", False, 0),
    ):
        cs = p4["tracks"][tk]["cur_staging"]
        r2p = r2e["tta_benchmarks"][r2k]["pooled"]
        sg = p4["tracks"][tk]["subgroups"]["low_n3_lt5"]
        fp_s = f"{sg['n3_fp']['p2b']:,} / {sg['n3_fp']['clc']:,} / \\textbf{{{sg['n3_fp']['v1']:,}}} ($n={n_low5}$)" if has_lown3 else "None ($n=0$)"
        v1 = cs["V1_StaticAlign_Guard50"]
        clc = cs["FixedCLC"]
        best_mf1 = max(cs["Probe2B"]["macro_f1"], r2p["causal_t3a"]["macro_f1"], r2p["causal_lame"]["macro_f1"], clc["macro_f1"], v1["macro_f1"])
        best_ce = min(cs["Probe2B"]["ce"], r2p["causal_t3a"]["ce"], r2p["causal_lame"]["ce"], clc["ce"], v1["ce"])
        t1_rows.append(
            f"{coh} & {bb} & "
            f"{_fmt_mc(cs['Probe2B']['macro_f1'], cs['Probe2B']['ce'], abs(cs['Probe2B']['macro_f1']-best_mf1)<1e-4, abs(cs['Probe2B']['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(r2p['causal_t3a']['macro_f1'], r2p['causal_t3a']['ce'], abs(r2p['causal_t3a']['macro_f1']-best_mf1)<1e-4, abs(r2p['causal_t3a']['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(r2p['causal_lame']['macro_f1'], r2p['causal_lame']['ce'], abs(r2p['causal_lame']['macro_f1']-best_mf1)<1e-4, abs(r2p['causal_lame']['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(clc['macro_f1'], clc['ce'], abs(clc['macro_f1']-best_mf1)<1e-4, abs(clc['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(v1['macro_f1'], v1['ce'], abs(v1['macro_f1']-best_mf1)<1e-4, abs(v1['ce']-best_ce)<1e-4)} & "
            f"{cs['boot_v1_vs_2b']['p_mf1_pos']:.4f} & {fp_s} \\\\"
        )

    # 2. Zero-Shot Sleep-EDF-ST (5-Fold Ensemble, n=22 subjects, 44 nights, n_low5=8 nights)
    for bb, stk in (("TinySleepNet", "st_tiny"), ("CBraMod", "st_cbramod")):
        m = loc_rev["m5_st_ensemble_tta"][stk]["methods"]
        bt = loc_rev["m5_st_ensemble_tta"][stk]["boot_v1_vs_2b"]
        pr_2b, t3a, lame, clc, v1 = m["Probe2B"], m["CausalT3A"], m["CausalLAME"], m["FixedCLC"], m["V1_StaticAlign_Guard50"]
        best_mf1 = max(x["macro_f1"] for x in (pr_2b, t3a, lame, clc, v1))
        best_ce = min(x["ce"] for x in (pr_2b, t3a, lame, clc, v1))
        fp_s = f"{pr_2b['low5_n3_fp']} / {clc['low5_n3_fp']} / \\textbf{{{v1['low5_n3_fp']}}} ($n=8$, T3A={t3a['low5_n3_fp']})"
        t1_rows.append(
            f"Sleep-EDF-ST (22, 0-shot) & {bb} & "
            f"{_fmt_mc(pr_2b['macro_f1'], pr_2b['ce'], abs(pr_2b['macro_f1']-best_mf1)<1e-4, abs(pr_2b['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(t3a['macro_f1'], t3a['ce'], abs(t3a['macro_f1']-best_mf1)<1e-4, abs(t3a['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(lame['macro_f1'], lame['ce'], abs(lame['macro_f1']-best_mf1)<1e-4, abs(lame['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(clc['macro_f1'], clc['ce'], abs(clc['macro_f1']-best_mf1)<1e-4, abs(clc['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(v1['macro_f1'], v1['ce'], abs(v1['macro_f1']-best_mf1)<1e-4, abs(v1['ce']-best_ce)<1e-4)} & "
            f"{bt['p_mf1_pos']:.4f} & {fp_s} \\\\"
        )

    # 3. Zero-Shot PhysioNet 2018 MGH (994 patients, 247 Low-N3 nights)
    for bb, tk in (("TinySleepNet", "isruc_tiny"), ("CBraMod", "isruc_cbramod")):
        m = rev_m15["backbones"][tk]["cur_staging_and_tta"]
        pr_2b, t3a, lame, clc, v1 = m["Probe2B"], m["CausalT3A"], m["CausalLAME"], m["FixedCLC"], m["V1_StaticAlign_Guard50"]
        best_mf1 = max(x["macro_f1"] for x in (pr_2b, t3a, lame, clc, v1))
        best_ce = min(x["ce"] for x in (pr_2b, t3a, lame, clc, v1))
        fp_s = f"{pr_2b['low5_n3_fp']['count']:,} / {clc['low5_n3_fp']['count']:,} / {v1['low5_n3_fp']['count']:,} ($n=247$, T3A={t3a['low5_n3_fp']['count']:,})"
        t1_rows.append(
            f"PhysioNet MGH (994, 0-shot) & {bb} & "
            f"{_fmt_mc(pr_2b['macro_f1'], pr_2b['ce'], abs(pr_2b['macro_f1']-best_mf1)<1e-4, abs(pr_2b['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(t3a['macro_f1'], t3a['ce'], abs(t3a['macro_f1']-best_mf1)<1e-4, abs(t3a['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(lame['macro_f1'], lame['ce'], abs(lame['macro_f1']-best_mf1)<1e-4, abs(lame['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(clc['macro_f1'], clc['ce'], abs(clc['macro_f1']-best_mf1)<1e-4, abs(clc['ce']-best_ce)<1e-4)} & "
            f"{_fmt_mc(v1['macro_f1'], v1['ce'], abs(v1['macro_f1']-best_mf1)<1e-4, abs(v1['ce']-best_ce)<1e-4)} & "
            f"\\textbf{{{m['boot_v1_vs_2b']['p_mf1_pos']:.4f}}} & {fp_s} \\\\"
        )

    tex_t1 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Pillar 1 Online Causal Calibration Across All 4 Cohorts (1,176 Subjects): Macro-F1 (\%) / Cross-Entropy ($\downarrow$) and Extreme Low-N3 ($<5\%$) N3 False-Positive Counts.}",
        r"\label{tab:pillar1_staging}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Cohort ($N$) & Backbone & Probe 2B & Causal T3A & Causal LAME & Fixed CLC & \textbf{V1\_Guard50 (Ours)} & $P_{\text{MF1}+}$ (vs 2B) & Low-N3 FP (2B / CLC / V1, $n$ nights) \\",
        r"\midrule",
        *t1_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize \textit{Notes:} Boot $P_{\text{MF1}+}$ denotes the one-sided empirical probability $P(\Delta\text{Macro-F1}>0)$ from $B=2,000$ paired subject-block bootstrap resamples; on in-domain Sleep-EDF-78 Tiny, $P=0.4895$ reflects non-inferiority on healthy recordings while gains concentrate under domain shift and Low-N3 safety. On zero-shot Sleep-EDF-ST Tiny, V1\_Guard50 trades negligible CE ($0.618$ vs.\ $0.597$ Fixed CLC) to cut Low-N3 false positives by $60.4\%$ ($187 \to 74$). ISRUC-S1 has $n=0$ Low-N3 ($<5\%$) nights across all 82 patients. On MGH-994 ($n=247$ Low-N3 nights), T3A raises CBraMod Macro-F1 at the expense of severe NLL degradation ($1.245$) and the highest Low-N3 FP surge ($25,071$ vs.\ $22,628$ V1). Causal LAME reduces Low-N3 FP via local smoothing at a severe CE cost ($1.487$--$1.742$).\end{minipage}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table1_pillar1_staging_and_tta.tex").write_text(tex_t1, encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE II: Pillar 2 & 3 Main Results + Complete 4-Tier Ablation (T1->T2->T3_FIFO->T3_Bal)
    # -------------------------------------------------------------------------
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

        safe_keys = ("B2_ConfSweep", "B4_ScalarLR", "T1_LocalSeq_joint", "T2_PlusUltradian_joint", "T3_FIFO32_Gated_joint", "T3_Bal32_Gated_joint")
        sust_keys = ("B2_ConfSweep", "B4_ScalarLR", "T1_LocalSeq_joint", "T2_PlusUltradian_joint", "T3_FIFO32_Gated_joint", "T3_Bal32_Gated_joint")
        safe_vals = [sc[k]["rec_70"]["acr"] * 100 for k in safe_keys]
        sust_vals = [su[k]["rec_70"]["leave_n3_rate"] * 100 for k in sust_keys]
        min_safe = min(safe_vals)
        min_sust = min(sust_vals)
        safe_strs = [f"\\textbf{{{val:.2f}}}" if abs(val - min_safe) < 0.005 else f"{val:.2f}" for val in safe_vals]
        sust_strs = [f"\\textbf{{{val:.2f}}}" if abs(val - min_sust) < 0.005 else f"{val:.2f}" for val in sust_vals]

        p_b2 = bt["T3Bal_vs_B2"]["safe"]["p_acr_improved"]
        p_t2 = bt["T3Bal_vs_T2"]["safe"]["p_acr_improved"]
        t2_rows.append(
            f"{label} & {fc['Persistence']['h4']['ce']:.3f} / {fc['Markov1']['h4']['ce']:.3f} / \\textbf{{{fc['T3_Bal32_Gated']['h4']['ce']:.3f}}} & "
            + " & ".join(safe_strs) + " & "
            + " & ".join(sust_strs) + " & "
            + f"{p_b2:.4f} / {p_t2:.4f} \\\\"
        )

    tex_t2 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Pillar 2 \& 3 Sealed 5-Fold CV and Zero-Shot ST Results: $+2$\,min Forecast Cross-Entropy ($\downarrow$) and Full 4-Tier Ablation ($T1 \to T2 \to T3_{\text{FIFO32}} \to T3_{\text{Bal32}}$) at Matched Recall $R=70\%$.}",
        r"\label{tab:pillar23_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccccccccccccc}",
        r"\toprule",
        r" & $h=4$ CE & \multicolumn{6}{c}{Safe-N3 @ $R=70\%$ Macro-ACR (\%, $\downarrow$)} & \multicolumn{6}{c}{Sustained-N3 @ $R=70\%$ Leave-N3 Rate (\%, $\downarrow$)} & Boot $P_{\text{ACR}}$ \\",
        r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
        r"Track & Pers / Mkv / \textbf{T3} & B2 & B4 & T1 & T2 & T3$_{\text{FIFO}}$ & \textbf{T3$_{\text{Bal}}$} & B2 & B4 & T1 & T2 & T3$_{\text{FIFO}}$ & \textbf{T3$_{\text{Bal}}$} & T3$_{\text{Bal}}$ $>$ B2 / T2 \\",
        r"\midrule",
        *t2_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize \textit{Notes:} B4 uses the exact same 31-d instantaneous + ultradian clock input ($17$-d T1 + $14$-d T2) as T2. Boot $P_{\text{ACR}}$ is the paired subject-block bootstrap win probability $P(\Delta\text{ACR}<0)$ ($B=2,000$).\end{minipage}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table2_forecast_and_gating_main.tex").write_text(tex_t2, encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE III: Flagship MGH-994 (994 Patients) Panel A Curves + Panel B 4-Tier MGH Ablation
    # -------------------------------------------------------------------------
    t3_pa_rows = []
    for bb, tk in (("ISRUC-Tiny $\\rightarrow$ MGH-994", "isruc_tiny"), ("ISRUC-CBraMod $\\rightarrow$ MGH-994", "isruc_cbramod")):
        v_c2 = c2["backbones"][tk]
        v_rev = rev_m15["backbones"][tk]
        bt_b2 = v_rev["bootstrap_rec70_4tiers"]["T3Bal_vs_B2"]
        bt_b4 = v_rev["bootstrap_rec70_4tiers"]["T3Bal_vs_B4"]
        for rl, rlbl in (("rec_50", "50\\%"), ("rec_70", "\\textbf{70\\%}"), ("rec_80", "80\\%")):
            sc = v_rev["safe_curves"]
            su = v_rev["sust_curves"]
            b1_sc = v_c2["safe_curves"]["B1_FixedSWA"][rl]
            t1_sc = sc["T1_LocalSeq_joint"][rl]
            t3_sc = sc["T3_Bal32_Gated_joint"][rl]
            b2_sc = sc["B2_ConfSweep"][rl]
            b4_sc = sc["B4_ScalarLR"][rl]
            b2_su = su["B2_ConfSweep"][rl]
            t1_su = su["T1_LocalSeq_joint"][rl]
            t3_su = su["T3_Bal32_Gated_joint"][rl]

            best_mic = min(b1_sc["micro_acr"], b2_sc["micro_acr"], b4_sc["micro_acr"], t1_sc["micro_acr"], t3_sc["micro_acr"])
            best_sl = min(b2_su["leave_n3_rate"], t1_su["leave_n3_rate"], t3_su["leave_n3_rate"])
            best_sm = min(b2_su["micro_acr"], t1_su["micro_acr"], t3_su["micro_acr"])
            def _bm(x, b):
                return f"\\textbf{{{x*100:.2f}}}" if abs(x - b) < 5e-5 else f"{x*100:.2f}"

            p_b2_str = f"\\textbf{{{bt_b2['safe']['p_acr_improved']:.4f}}} / \\textbf{{{bt_b2['safe']['p_micro_improved']:.4f}}}" if rl == "rec_70" else "--"
            p_b4_str = f"\\textbf{{{bt_b4['safe']['p_acr_improved']:.4f}}} / \\textbf{{{bt_b4['safe']['p_micro_improved']:.4f}}}" if rl == "rec_70" else "--"

            t3_pa_rows.append(
                f"{bb if rl == 'rec_50' else ''} & {rlbl} & "
                f"{b1_sc['acr']*100:.2f} / {_bm(b1_sc['micro_acr'], best_mic)} & "
                f"{b2_sc['acr']*100:.2f} / {_bm(b2_sc['micro_acr'], best_mic)} & "
                f"{b4_sc['acr']*100:.2f} / {_bm(b4_sc['micro_acr'], best_mic)} & "
                f"{t1_sc['acr']*100:.2f} / {_bm(t1_sc['micro_acr'], best_mic)} & "
                f"\\textbf{{{t3_sc['acr']*100:.2f}}} / {_bm(t3_sc['micro_acr'], best_mic)} & "
                f"{_bm(b2_su['leave_n3_rate'], best_sl)} / {_bm(t1_su['leave_n3_rate'], best_sl)} / {_bm(t3_su['leave_n3_rate'], best_sl)} & "
                f"{_bm(b2_su['micro_acr'], best_sm)} / {_bm(t1_su['micro_acr'], best_sm)} / {_bm(t3_su['micro_acr'], best_sm)} & "
                f"{p_b2_str} & {p_b4_str} \\\\"
            )
        t3_pa_rows.append(r"\midrule")

    # Panel B: Complete 4-Tier MGH-994 Progressive Ablation at R=70% + Boot P(T3Bal > T2) & P(T3Bal > T3FIFO)
    t3_pb_rows = []
    tiers_pb = [
        ("B2\\_ConfSweep", "B2_ConfSweep"),
        ("B4\\_ScalarLR (31-d)", "B4_ScalarLR"),
        ("T1\\_LocalSeq", "T1_LocalSeq_joint"),
        ("T2\\_PlusUltradian", "T2_PlusUltradian_joint"),
        ("T3\\_FIFO32\\_Gated", "T3_FIFO32_Gated_joint"),
        ("\\textbf{T3\\_Bal32\\_Gated (Ours)}", "T3_Bal32_Gated_joint"),
    ]
    for bb_lbl, tk in (("ISRUC-Tiny $\\rightarrow$ MGH-994", "isruc_tiny"), ("ISRUC-CBraMod $\\rightarrow$ MGH-994", "isruc_cbramod")):
        v_rev = rev_m15["backbones"][tk]
        sc, su = v_rev["safe_curves"], v_rev["sust_curves"]
        rk = v_rev["risk_pred_n3_ge_050"]
        bt = v_rev["bootstrap_rec70_4tiers"]

        min_sa = min(sc[m]["rec_70"]["acr"] for _, m in tiers_pb)
        min_sm = min(sc[m]["rec_70"]["micro_acr"] for _, m in tiers_pb)
        min_ul = min(su[m]["rec_70"]["leave_n3_rate"] for _, m in tiers_pb)
        min_um = min(su[m]["rec_70"]["micro_acr"] for _, m in tiers_pb)
        min_fp = min(su[m]["rec_70"]["non_n3_fp"] for _, m in tiers_pb)

        for idx, (mlbl, mk) in enumerate(tiers_pb):
            s70, u70 = sc[mk]["rec_70"], su[mk]["rec_70"]
            tr_key = mk.replace("_joint", "")
            lve_auc = f"{rk[tr_key]['lveH4_predN3']['auroc']:.4f}" if tr_key in rk else "--"
            def _bf(val, best):
                return f"\\textbf{{{val*100:.2f}}}" if abs(val - best) < 5e-5 else f"{val*100:.2f}"
            boot_s = "--"
            if mk == "T3_Bal32_Gated_joint":
                p_vs_t2_l = bt["T3Bal_vs_T2"]["sust"]["p_leave_improved"]
                p_vs_f_m = bt["T3Bal_vs_T3FIFO"]["safe"]["p_micro_improved"]
                p_vs_f_l = bt["T3Bal_vs_T3FIFO"]["sust"]["p_leave_improved"]
                boot_s = f"Lve vs T2: \\textbf{{{p_vs_t2_l:.4f}}} / vs FIFO: {p_vs_f_l:.4f} (Mic {p_vs_f_m:.4f})"
            elif mk == "T2_PlusUltradian_joint":
                boot_s = f"vs T1 SustLve: {bt['T2_vs_T1']['sust']['p_leave_improved']:.4f}"
            t3_pb_rows.append(
                f"{bb_lbl if idx == 0 else ''} & {mlbl} & "
                f"{_bf(s70['acr'], min_sa)} & {_bf(s70['micro_acr'], min_sm)} & "
                f"{_bf(u70['leave_n3_rate'], min_ul)} & {_bf(u70['micro_acr'], min_um)} & "
                f"{_bf(u70['non_n3_fp'], min_fp)} & {lve_auc} & \\multicolumn{{3}}{{c}}{{{boot_s}}} \\\\"
            )
        if tk == "isruc_tiny":
            t3_pb_rows.append(r"\midrule")

    tex_t3 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-Shot Cross-Hospital Evaluation on Full PhysioNet 2018 MGH ($N=994$ Patients, 887,621 Epochs, 0 Skipped): Matched-Recall Safety Curves (Panel A) and Complete 4-Tier Marginal Attribution at $R=70\%$ (Panel B).}",
        r"\label{tab:mgh994_zeroshot}",
        r"\resizebox{\textwidth}{!}{%",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"\multicolumn{11}{l}{\textit{Panel A: Matched-Recall ($R=50/70/80\%$) Safe-N3 \& Sustained-N3 Metrics (Macro-ACR / Real 3--15\,s AASM Micro-ACR, \%, $\downarrow$)}} \\",
        r"\midrule",
        r" & & \multicolumn{5}{c}{Safe-N3: Macro / \textbf{Real Micro-ACR} (\%)} & \multicolumn{2}{c}{Sust.-N3 (B2 / T1 / T3$_{\text{Bal}}$)} & \multicolumn{2}{c}{Boot $P$ (T3$_{\text{Bal}}$, Macro/Micro)} \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"Zero-Shot Transfer & Recall & B1 SWA & B2 Conf & B4 LR & T1 & \textbf{T3\_Bal32} & Leave-N3 (\%) & Micro-ACR (\%) & vs B2 & vs B4 \\",
        r"\midrule",
        *t3_pa_rows,
        r"\multicolumn{11}{l}{\textit{Panel B: Complete Cross-Hospital Marginal Attribution ($B2 \to B4 \to T1 \to T2 \to T3_{\text{FIFO32}} \to T3_{\text{Bal32}}$) at $R=70\%$}} \\",
        r"\midrule",
        r"Zero-Shot Transfer & Model Variant & Safe Mac-ACR & Safe Mic-ACR & Sust Leave-N3 & Sust Mic-ACR & Sust Non-N3 FP & Leave AUROC & \multicolumn{3}{c}{Paired Bootstrap Win Probability $P$ ($B=2,000$)} \\",
        r"\midrule",
        *t3_pb_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize \textit{Notes:} On MGH-994 zero-shot transfer, \texttt{T1\_LocalSeq} drives the core cross-hospital safety reduction over B2/B4, whereas T2 cumulative night-fraction clocks incur mild Leave-N3 drift vs.\ T1 ($+1.16$\,pp Tiny, $+1.68$\,pp CBraMod). \texttt{T3\_Bal32\_Gated} significantly rescues T2 drift ($P=1.0000$ for Sust.-N3 Leave-N3 on both backbones) and outperforms FIFO eviction. On \texttt{ISRUC-Tiny $\rightarrow$ MGH-994}, higher Leave-N3 error calibration ($ECE_{10}=0.270$, $AUROC=0.7787$ vs.\ CBraMod $0.8137$) inflates T3 Sust.-N3 boundary Non-N3 FP ($17.92\%$ vs.\ B2 $16.56\%$), accounting for the $+0.23$\,pp Sustained Leave-N3 difference while still reducing Safe Macro/Micro-ACR ($P \geq 0.9995$).\end{minipage}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table3_mgh994_zeroshot_micro_acr.tex").write_text(tex_t3, encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE IV: Extreme Subgroups (with exact n) + Zero-Shot ST & MGH-994 B=40 Closed-Loop Sim
    # -------------------------------------------------------------------------
    def _sg_cell(val_b2: float, val_t3: float, n_nights: int, extra: str = "") -> str:
        if val_t3 <= val_b2:
            return f"{val_b2*100:.2f} / \\textbf{{{val_t3*100:.2f}}} ($n={n_nights}${extra})"
        return f"\\textbf{{{val_b2*100:.2f}}} / {val_t3*100:.2f} ($n={n_nights}${extra})"

    t4_rows = []
    # In-domain SC + ISRUC
    for lbl, tk in (("Sleep-EDF-78 Tiny", "sc_tiny"), ("Sleep-EDF-78 CBraMod", "sc_cbramod"), ("ISRUC-S1 Tiny", "isruc_tiny"), ("ISRUC-S1 CBraMod", "isruc_cbramod")):
        sgs = p4["tracks"][tk]["subgroups"]
        cnt_key = "sc_tiny" if tk.startswith("sc_") else "isruc_tiny"
        cnts = loc_rev["m5_subgroups_and_r2e"]["subgroup_counts"][cnt_key]
        b40 = p4["tracks"][tk]["budgeted_nightly"]["B40_cd1"]
        se_s = _sg_cell(sgs["low_se_lt70"]["scenario_a_r70"]["B2_ConfSweep"]["safe_acr"], sgs["low_se_lt70"]["scenario_a_r70"]["T3_Bal32_Gated_joint"]["safe_acr"], cnts["low_se_lt70"]["n_nights_h4"])
        n3_s = "None ($n=0$)" if sgs["low_n3_lt5"].get("skipped") else _sg_cell(sgs["low_n3_lt5"]["scenario_a_r70"]["B2_ConfSweep"]["safe_acr"], sgs["low_n3_lt5"]["scenario_a_r70"]["T3_Bal32_Gated_joint"]["safe_acr"], cnts["low_n3_lt5"]["n_nights_h4"])
        fr_s = _sg_cell(sgs["high_frag_ge_med"]["scenario_a_r70"]["B2_ConfSweep"]["safe_acr"], sgs["high_frag_ge_med"]["scenario_a_r70"]["T3_Bal32_Gated_joint"]["safe_acr"], cnts["high_frag_ge_med"]["n_nights_h4"])
        fp_n = "None ($n=0$)" if b40["B2_naive_p050"]["n_low5_recs"] == 0 else f"{b40['B2_naive_p050']['low5_false_triggers_per_night']:.2f} / {b40['B2_cal70']['low5_false_triggers_per_night']:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['low5_false_triggers_per_night']:.2f}}}"
        t4_rows.append(
            f"{lbl} & {se_s} & {n3_s} & {fr_s} & "
            f"{b40['B2_naive_p050']['acr']*100:.2f} / {b40['B2_cal70']['acr']*100:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['acr']*100:.2f}}} & "
            f"-- & "
            f"{b40['B2_naive_p050']['leave_n3_rate']*100:.2f} / {b40['B2_cal70']['leave_n3_rate']*100:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['leave_n3_rate']*100:.2f}}} & "
            f"{fp_n} \\\\"
        )

    t4_rows.append(r"\midrule")
    # Zero-Shot ST (22 subj, 44 nights; B=40 from SC train thresholds)
    st_cnts = loc_rev["m5_subgroups_and_r2e"]["subgroup_counts"]["sleepedf_st"]
    for lbl, stk in (("Sleep-EDF-ST Tiny (0-shot)", "st_tiny"), ("Sleep-EDF-ST CBraMod (0-shot)", "st_cbramod")):
        sgs = p4["zeroshot_st"][stk]["subgroups"]
        b40 = loc_rev["m4_sleepedf_st_b40"][stk]["B40_cd1_ensemble"]
        se_s = "Sparse ($n=1$)"
        n3_s = _sg_cell(sgs["low_n3_lt5"]["scenario_a_r70"]["B2_ConfSweep"]["safe_acr"], sgs["low_n3_lt5"]["scenario_a_r70"]["T3_Bal32_Gated_joint"]["safe_acr"], st_cnts["low_n3_lt5"]["n_nights_h4"])
        fr_s = _sg_cell(sgs["high_frag_ge_med"]["scenario_a_r70"]["B2_ConfSweep"]["safe_acr"], sgs["high_frag_ge_med"]["scenario_a_r70"]["T3_Bal32_Gated_joint"]["safe_acr"], st_cnts["high_frag_ge_med"]["n_nights_h4"])
        fp_n = f"{b40['B2_naive_p050']['low5_false_triggers_per_night']:.2f} / {b40['B2_cal70']['low5_false_triggers_per_night']:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['low5_false_triggers_per_night']:.2f}}}"
        t4_rows.append(
            f"{lbl} & {se_s} & {n3_s} & {fr_s} & "
            f"{b40['B2_naive_p050']['acr']*100:.2f} / {b40['B2_cal70']['acr']*100:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['acr']*100:.2f}}} & "
            f"-- & "
            f"{b40['B2_naive_p050']['leave_n3_rate']*100:.2f} / {b40['B2_cal70']['leave_n3_rate']*100:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['leave_n3_rate']*100:.2f}}} & "
            f"{fp_n} \\\\"
        )

    # Zero-Shot PhysioNet MGH-994 (994 patients; B=40 from ISRUC-S1 train thresholds)
    mgh_cnts = rev_m45["subgroup_counts"]["subgroups"]
    for lbl, tk in (("PhysioNet MGH Tiny (0-shot)", "isruc_tiny"), ("PhysioNet MGH CBraMod (0-shot)", "isruc_cbramod")):
        sgs = rev_m45["backbones"][tk]["subgroups_r70"]
        b40 = rev_m45["backbones"][tk]["budgeted_nightly_B40_cd1"]
        se_s = f"Sparse ($n={mgh_cnts['low_se_lt70']['n_nights_h4m']}$)"
        n3_s = _sg_cell(sgs["low_n3_lt5"]["B2_ConfSweep"]["safe_macro_acr"], sgs["low_n3_lt5"]["T3_Bal32_Gated_joint"]["safe_macro_acr"], mgh_cnts["low_n3_lt5"]["n_nights_h4m"])
        fr_s = _sg_cell(sgs["high_frag_ge_med"]["B2_ConfSweep"]["safe_macro_acr"], sgs["high_frag_ge_med"]["T3_Bal32_Gated_joint"]["safe_macro_acr"], mgh_cnts["high_frag_ge_med"]["n_nights_h4m"])
        fp_n = f"{b40['B2_naive_p050']['low5_false_triggers_per_night']:.2f} / {b40['B2_cal70']['low5_false_triggers_per_night']:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['low5_false_triggers_per_night']:.2f}}}"
        t4_rows.append(
            f"{lbl} & {se_s} & {n3_s} & {fr_s} & "
            f"{b40['B2_naive_p050']['macro_acr']*100:.2f} / {b40['B2_cal70']['macro_acr']*100:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['macro_acr']*100:.2f}}} & "
            f"{b40['B2_naive_p050']['micro_acr']*100:.2f} / {b40['B2_cal70']['micro_acr']*100:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['micro_acr']*100:.2f}}} & "
            f"{b40['B2_naive_p050']['leave_n3_rate']*100:.2f} / {b40['B2_cal70']['leave_n3_rate']*100:.2f} / \\textbf{{{b40['T3_Bal32_Sust_cal70']['leave_n3_rate']*100:.2f}}} & "
            f"{fp_n} \\\\"
        )

    tex_t4 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Extreme Clinical Subgroup Stress Test ($R=70\%$ Safe-N3 ACR, B2 / \textbf{T3}, \%) and Unseen Fixed-Threshold Nightly Budgeted Simulation ($B=40$, cooldown $=1$ epoch, Source-Train Calibrated) Across All 4 Cohorts.}",
        r"\label{tab:subgroups_budget}",
        r"\resizebox{\textwidth}{!}{%",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r" & Low-SE ($<70\%$) & Low-N3 ($<5\%$) & High-Frag & $B=40$ Macro-ACR (\%) & $B=40$ Real Micro-ACR (\%) & $B=40$ Leave-N3 (\%) & Low-N3 False Trig./Night \\",
        r"Track & B2 / T3 ($n$ nights) & B2 / T3 ($n$ nights) & B2 / T3 ($n$ nights) & Naive / B2-Cal / \textbf{T3-Sust} & Naive / B2-Cal / \textbf{T3-Sust} & Naive / B2-Cal / \textbf{T3-Sust} & Naive / B2-Cal / \textbf{T3-Sust} \\",
        r"\midrule",
        *t4_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize \textit{Notes:} Zero-shot Sleep-EDF-ST and PhysioNet MGH-994 $B=40$ simulations strictly freeze all gate thresholds $\theta_{\text{gate}}$ on the source cohort training folds (zero target peeking). On MGH-994 ($n=218$ Low-N3 nights), T3\_Bal32\_Sust cuts Real 3--15\,s Micro-ACR from $12.86\%$ (Naive) / $8.40\%$ (B2-Cal) to $\mathbf{7.25\%}$ (CBraMod) and slashes Low-N3 false triggers by $53.7\%$ ($31.61 \to \mathbf{14.62}$/night). Sparse subgroups denote $<10$ valid scored nights ($n=1$ ST Low-SE; $n=7$ / 124 Safe-N3 epochs MGH Low-SE).\end{minipage}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table4_subgroups_and_budget.tex").write_text(tex_t4, encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE V: C1 Sequence-Head Architecture Ablation & 3-Seed Reproducibility
    # -------------------------------------------------------------------------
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
    for lbl, tk in (("ISRUC-S1 Tiny", "isruc_tiny"), ("ISRUC-S1 CBraMod", "isruc_cbramod"), ("Sleep-EDF-78 Tiny", "sc_tiny"), ("Sleep-EDF-78 CBraMod", "sc_cbramod")):
        m = c1["multiseed"][tk]["T3_Bal32_Gated"]["mean"]
        s = c1["multiseed"][tk]["T3_Bal32_Gated"]["sd"]
        ms_rows.append(
            f"{lbl} & -- & {m['h1_ce']:.4f} $\\pm$ {s['h1_ce']:.4f} & {m['h4_ce']:.4f} $\\pm$ {s['h4_ce']:.4f} & "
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
        r"Track & -- & $h=1$ CE & $h=4$ CE & Leave-N3 AUROC & Safe-ACR (\%) & Sust.-LeaveN3 (\%) \\",
        r"\midrule",
        *ms_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table5_c1_arch_and_3seed.tex").write_text(tex_t5, encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE VI: Revised Full Edge Profiling (TinySleepNet 2/6ch + CBraMod 2/6ch) + Frozen Pilot
    # -------------------------------------------------------------------------
    m_keys = [
        ("Tiny 2-ch (100\\,Hz)", "sc_tiny"),
        ("Tiny 6-ch (200\\,Hz)", "isruc_tiny"),
        ("CBraMod 2-ch (100\\,Hz)", "sc_cbramod"),
        ("CBraMod 6-ch (200\\,Hz)", "isruc_cbramod"),
    ]
    md = {k: m3cpu["models"][k] for _, k in m_keys}
    st_bytes = m3cpu["persistent_runtime_state"]["total_bytes"]
    st_kb = m3cpu["persistent_runtime_state"]["total_kb"]

    fr_i, uf_i = p2a["tracks"]["isruc_tiny"], p2b["isruc_tiny"]
    fr_s, uf_s = p2a["tracks"]["sc_tiny"], p2b["sc_tiny"]

    def _row4(lbl: str, fn) -> str:
        return lbl + " & " + " & ".join(fn(md[k]) for _, k in m_keys) + r" \\"

    tex_t6 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete Edge Compute Profiling Across All 4 Backbone+Forecaster Configurations (Panel A) and Frozen vs.\ Unfrozen Fine-Tuning Pilot (Panel B).}",
        r"\label{tab:edge_and_frozen}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\multicolumn{5}{l}{\textit{Panel A: Single-Thread Desktop x86-64 CPU Latency (ms / 30\,s epoch), Exact MACs, Static Weights, and Dynamic Runtime RAM}} \\",
        r"\midrule",
        r"Metric & Tiny 2-ch (100\,Hz) & Tiny 6-ch (200\,Hz) & CBraMod 2-ch (100\,Hz) & CBraMod 6-ch (200\,Hz) \\",
        r"\midrule",
        _row4("Total Params (Backbone + 77.6K Head)", lambda v: f"{v['combined_params_total']:,}"),
        _row4("Static Read-Only Weights (fp32 / int8 est.)", lambda v: f"{v['static_weights_mb']['combined_fp32_mb']:.2f} / {v['static_weights_mb']['combined_int8_est_mb']:.2f}\\,MB"),
        f"Dynamic Persistent Runtime State (excl.\\ weights) & \\multicolumn{{4}}{{c}}{{\\textbf{{{st_bytes:,}\\,B ({st_kb:.2f}\\,KB $<$ 100\\,KB)}}}} \\\\",
        _row4("Exact Forward Compute (MACs / 30\,s epoch)", lambda v: f"{v['compute_cost']['total_mmacs']:.2f}\\,M"),
        _row4("Preproc.\\ (Welch/Resamp.) + 1-Epoch Encode (1T ms)", lambda v: f"{v['bench_1t']['components_ms']['prep_welch_encode']['mean_ms']:.2f}"),
        _row4("Context $L=20$ + V1 + T3 Bal-32 + CausalGRU (1T ms)", lambda v: f"{v['bench_1t']['components_ms']['context_l20']['mean_ms'] + v['bench_1t']['components_ms']['pillar1_v1_plus_t3_bank']['mean_ms'] + v['bench_1t']['components_ms']['pillar2_causal_gru_head']['mean_ms']:.2f}"),
        _row4("\\textbf{Total E2E 1T CPU Mean / p95 (ms)}", lambda v: f"\\textbf{{{v['bench_1t']['total_e2e']['mean_ms']:.2f} / {v['bench_1t']['total_e2e']['p95_ms']:.2f}}}"),
        _row4("Desktop 1T Real-Time Speedup (vs.\\ 30\,s epoch)", lambda v: f"\\textbf{{{v['bench_1t']['rt_speedup_30s']:,.0f}$\\times$}}"),
        _row4("Est.\\ ARM Cortex-A76 1T fp32 / Cortex-M55 int8 (ms)", lambda v: f"{v['embedded_projections']['cortex_a76_1t_fp32_rpi5']['est_epoch_ms']:.1f} / {v['embedded_projections']['cortex_m55_ethos_mcu_int8']['est_epoch_ms']:.1f}"),
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{Panel B: Frozen Backbone + T3 vs.\ Joint Unfrozen Fine-Tuning Pilot (2-Fold Validation Set, \texttt{test\_calls = 0})}} \\",
        r"\midrule",
        r"Pilot Metric (Val 2-Fold) & \multicolumn{2}{c}{ISRUC-S1 Tiny (Frozen / Unfrozen)} & \multicolumn{2}{c}{Sleep-EDF-78 Tiny (Frozen / Unfrozen)} \\",
        r"\midrule",
        f"Current Staging V1 Macro-F1 (\\%) & \\multicolumn{{2}}{{c}}{{\\textbf{{{fr_i['current_v1_eval']['macro_f1']*100:.2f}}} / {uf_i['unfrozen_v1_eval']['macro_f1']*100:.2f}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{fr_s['current_v1_eval']['macro_f1']*100:.2f}}} / {uf_s['unfrozen_v1_eval']['macro_f1']*100:.2f}}} \\\\",
        f"pred-N3 Arousal / Leave-N3 AUROC & \\multicolumn{{2}}{{c}}{{\\textbf{{{fr_i['risk_metrics']['pred_n3_ge_050']['T3_PlusBal32Mem']['aroH4']['auroc']:.3f}}} / {uf_i['unfrozen_t3_risk_pred_n3']['aroH4']['auroc']:.3f} \\& \\textbf{{{fr_i['risk_metrics']['pred_n3_ge_050']['T3_PlusBal32Mem']['lveH4']['auroc']:.3f}}} / {uf_i['unfrozen_t3_risk_pred_n3']['lveH4']['auroc']:.3f}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{fr_s['risk_metrics']['pred_n3_ge_050']['T3_PlusBal32Mem']['aroH4']['auroc']:.3f}}} / {uf_s['unfrozen_t3_risk_pred_n3']['aroH4']['auroc']:.3f} \\& \\textbf{{{fr_s['risk_metrics']['pred_n3_ge_050']['T3_PlusBal32Mem']['lveH4']['auroc']:.3f}}} / {uf_s['unfrozen_t3_risk_pred_n3']['lveH4']['auroc']:.3f}}} \\\\",
        f"Sustained-N3 $R=70\\%$ Leave-N3 Rate (\\%) & \\multicolumn{{2}}{{c}}{{\\textbf{{{fr_i['sust_curves']['T3_PlusBal32Mem_joint']['rec_70']['leave_n3_rate']*100:.2f}}} / {uf_i['unfrozen_t3_sust_r70']['leave_n3_rate']*100:.2f}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{fr_s['sust_curves']['T3_PlusBal32Mem_joint']['rec_70']['leave_n3_rate']*100:.2f}}} / {uf_s['unfrozen_t3_sust_r70']['leave_n3_rate']*100:.2f}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize \textit{Notes:} Desktop CPU benchmarks measured on Intel64 Family 6 Model 183 (1 thread, PyTorch 2.6.0). Embedded ARM projections derive analytically from exact MAC counts (25\% fp32 / 35\% int8 effective utilization): TinySleepNet targets ultra-low-power wearable MCUs ($<340$\,ms on Cortex-M55 int8, $1.22$--$1.33$\,MB), whereas 6-ch CBraMod targets bedside/edge ARM Cortex-A76/A55 SoCs ($<385$\,ms, $6.64$\,MB int8, $580\times$ desktop 1T RT).\end{minipage}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table6_edge_cpu_and_frozen_pilot.tex").write_text(tex_t6, encoding="utf-8")
    print(f"Generated 6 revised LaTeX tables in {TAB_DIR}")


# =============================================================================
# PART B: 6 Publication-Grade 300-DPI Figures
# =============================================================================
def make_fig1(D: dict) -> None:
    """Fig 1: Pillar 1 Online Calibration Gains (ALL 8 Track-Cohort Pairs incl. ST & MGH TTA) + Low-N3 FP Guard."""
    p4, r2e, loc_rev, rev_m15 = D["p4"], D["r2e"], D["loc_rev"], D["rev_m15"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    labels = [
        "SC\nTiny", "SC\nCBraMod", "ISRUC\nTiny", "ISRUC\nCBraMod",
        "ST*\nTiny", "ST*\nCBraMod", "MGH*\nTiny", "MGH*\nCBraMod",
    ]
    srcs = [
        (p4["tracks"]["sc_tiny"]["cur_staging"], r2e["tta_benchmarks"]["r2a_tinysleepnet_sleepedf"]["pooled"], False),
        (p4["tracks"]["sc_cbramod"]["cur_staging"], r2e["tta_benchmarks"]["r2b_cbramod_sleepedf"]["pooled"], False),
        (p4["tracks"]["isruc_tiny"]["cur_staging"], r2e["tta_benchmarks"]["r2c1_isruc_tinysleepnet"]["pooled"], False),
        (p4["tracks"]["isruc_cbramod"]["cur_staging"], r2e["tta_benchmarks"]["r2c2_isruc_cbramod"]["pooled"], False),
        (loc_rev["m5_st_ensemble_tta"]["st_tiny"]["methods"], None, True),
        (loc_rev["m5_st_ensemble_tta"]["st_cbramod"]["methods"], None, True),
        (rev_m15["backbones"]["isruc_tiny"]["cur_staging_and_tta"], None, True),
        (rev_m15["backbones"]["isruc_cbramod"]["cur_staging_and_tta"], None, True),
    ]
    d_t3a, d_lame, d_clc, d_v1 = [], [], [], []
    for cs, r2sub, is_m5 in srcs:
        b2 = cs["Probe2B"]["macro_f1"] * 100
        clc = cs["FixedCLC"]["macro_f1"] * 100
        v1 = cs["V1_StaticAlign_Guard50"]["macro_f1"] * 100
        d_clc.append(clc - b2)
        d_v1.append(v1 - b2)
        if not is_m5:
            d_t3a.append(r2sub["causal_t3a"]["macro_f1"] * 100 - b2)
            d_lame.append(r2sub["causal_lame"]["macro_f1"] * 100 - b2)
        else:
            d_t3a.append(cs["CausalT3A"]["macro_f1"] * 100 - b2)
            d_lame.append(cs["CausalLAME"]["macro_f1"] * 100 - b2)

    x = np.arange(len(labels))
    w = 0.20
    ax1.axhline(0, color=C_DARK, lw=1.0)
    ax1.bar(x - 1.5*w, d_t3a, w, color=C_GRAY, alpha=0.85, label="Causal T3A")
    ax1.bar(x - 0.5*w, d_lame, w, color=C_PURPLE, alpha=0.85, label="Causal LAME")
    ax1.bar(x + 0.5*w, d_clc, w, color=C_ORANGE, alpha=0.90, label="Fixed CLC ($\\beta=0.20$)")
    ax1.bar(x + 1.5*w, d_v1, w, color=C_BLUE, label="V1_Guard50 (Ours)")
    for bi, val in enumerate(d_v1):
        val_disp = 0.0 if abs(val) < 0.005 else val
        ax1.text(x[bi] + 1.5*w, max(val_disp, 0.0) + 0.18, f"{val_disp:+.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylabel("$\\Delta$ Macro-F1 vs. Frozen Probe 2B (pp)")
    ax1.set_title("(a) Online Calibration Across All 8 Tracks (*Zero-Shot)")
    ax1.set_ylim(-10.5, 6.2)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, ncol=2)

    # Panel B: Low-N3 (<5%) FP (% of Probe 2B) across SC, ST, MGH-994
    sg_labels = [
        "SC Tiny\n(n=73)", "SC CB\n(n=73)",
        "ST Tiny*\n(n=8)", "ST CB*\n(n=8)",
        "MGH Tiny*\n(n=247)", "MGH CB*\n(n=247)",
    ]
    st_t = loc_rev["m5_st_ensemble_tta"]["st_tiny"]["methods"]
    st_c = loc_rev["m5_st_ensemble_tta"]["st_cbramod"]["methods"]
    mg_t = rev_m15["backbones"]["isruc_tiny"]["cur_staging_and_tta"]
    mg_c = rev_m15["backbones"]["isruc_cbramod"]["cur_staging_and_tta"]

    sg_data = [
        (p4["tracks"]["sc_tiny"]["subgroups"]["low_n3_lt5"]["n3_fp"]["p2b"],
         p4["tracks"]["sc_tiny"]["subgroups"]["low_n3_lt5"]["n3_fp"]["clc"],
         p4["tracks"]["sc_tiny"]["subgroups"]["low_n3_lt5"]["n3_fp"]["v1"], np.nan),
        (p4["tracks"]["sc_cbramod"]["subgroups"]["low_n3_lt5"]["n3_fp"]["p2b"],
         p4["tracks"]["sc_cbramod"]["subgroups"]["low_n3_lt5"]["n3_fp"]["clc"],
         p4["tracks"]["sc_cbramod"]["subgroups"]["low_n3_lt5"]["n3_fp"]["v1"], np.nan),
        (st_t["Probe2B"]["low5_n3_fp"], st_t["FixedCLC"]["low5_n3_fp"], st_t["V1_StaticAlign_Guard50"]["low5_n3_fp"], st_t["CausalT3A"]["low5_n3_fp"]),
        (st_c["Probe2B"]["low5_n3_fp"], st_c["FixedCLC"]["low5_n3_fp"], st_c["V1_StaticAlign_Guard50"]["low5_n3_fp"], st_c["CausalT3A"]["low5_n3_fp"]),
        (mg_t["Probe2B"]["low5_n3_fp"]["count"], mg_t["FixedCLC"]["low5_n3_fp"]["count"], mg_t["V1_StaticAlign_Guard50"]["low5_n3_fp"]["count"], mg_t["CausalT3A"]["low5_n3_fp"]["count"]),
        (mg_c["Probe2B"]["low5_n3_fp"]["count"], mg_c["FixedCLC"]["low5_n3_fp"]["count"], mg_c["V1_StaticAlign_Guard50"]["low5_n3_fp"]["count"], mg_c["CausalT3A"]["low5_n3_fp"]["count"]),
    ]
    r_2b = [100.0] * 6
    r_clc = [100.0 * c / p for p, c, v, t in sg_data]
    r_v1 = [100.0 * v / p for p, c, v, t in sg_data]

    x2 = np.arange(len(sg_labels))
    w2 = 0.25
    ax2.axhline(100.0, color=C_DARK, lw=0.9, ls=":")
    ax2.bar(x2 - w2, r_2b, w2, color=C_GRAY, alpha=0.80, label="Probe 2B (100%)")
    ax2.bar(x2, r_clc, w2, color=C_VERM, alpha=0.88, label="Fixed CLC (Surge!)")
    ax2.bar(x2 + w2, r_v1, w2, color=C_GREEN, label="V1_Guard50 (Ours)")
    for i in range(6):
        ax2.text(x2[i], r_clc[i] + 4, f"+{r_clc[i]-100:.0f}%", ha="center", va="bottom", fontsize=6.9, color=C_VERM, fontweight="bold")
        d_v = r_v1[i] - 100.0
        lbl_v = f"{d_v:+.0f}%" if abs(d_v) >= 0.5 else "0%"
        ax2.text(x2[i] + w2, r_v1[i] + 4, lbl_v, ha="center", va="bottom", fontsize=6.9, color=C_GREEN, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sg_labels, fontsize=7.6)
    ax2.set_ylabel("N3 False Positives (% of Probe 2B, $\\downarrow$)")
    ax2.set_title("(b) Low-N3 ($<5\\%$) Clinical Safety Guard")
    ax2.set_ylim(0, 275)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, "fig1_v1_calibration_and_low_n3_safety")


def make_fig2(D: dict) -> None:
    """Fig 2: Scenario A Matched-Recall Curves (B2, B4, T1, T2, T3_Bal32) with consistent rounded delta annotations (m2)."""
    p4 = D["p4"]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.5), sharex=True)
    recalls = [50, 70, 80]
    rkeys = ["rec_50", "rec_70", "rec_80"]

    cols = [
        ("Sleep-EDF-78 (TinySleepNet)", p4["tracks"]["sc_tiny"]),
        ("ISRUC-S1 (CBraMod)", p4["tracks"]["isruc_cbramod"]),
        ("Zero-Shot ST (CBraMod)", p4["zeroshot_st"]["st_cbramod"]),
    ]
    methods = [
        ("B2_ConfSweep", "B2 Conf-Sweep", C_GRAY, "o", "--"),
        ("B4_ScalarLR", "B4 ScalarLR (31-d)", C_ORANGE, "^", "-."),
        ("T1_LocalSeq_joint", "T1 LocalSeq", C_SKY, "d", "-"),
        ("T2_PlusUltradian_joint", "T2 +Clocks", C_PURPLE, "s", ":"),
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

        # m2 fix: compute display delta strictly from 2-decimal rounded table values!
        acr_b2 = round(v["safe_curves"]["B2_ConfSweep"]["rec_70"]["acr"] * 100, 2)
        acr_t3 = round(v["safe_curves"]["T3_Bal32_Gated_joint"]["rec_70"]["acr"] * 100, 2)
        lve_b2 = round(v["sust_curves"]["B2_ConfSweep"]["rec_70"]["leave_n3_rate"] * 100, 2)
        lve_t3 = round(v["sust_curves"]["T3_Bal32_Gated_joint"]["rec_70"]["leave_n3_rate"] * 100, 2)

        y0_t, y1_t = ax_top.get_ylim()
        ax_top.set_ylim(y0_t - 0.16 * (y1_t - y0_t), y1_t + 0.06 * (y1_t - y0_t))
        ax_top.annotate(
            f"{acr_t3 - acr_b2:+.2f} pp vs B2",
            xy=(70, acr_t3), xytext=(61, y0_t - 0.08 * (y1_t - y0_t)),
            fontsize=8.0, fontweight="bold", color=C_BLUE,
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        )
        y0_b, y1_b = ax_bot.get_ylim()
        ax_bot.set_ylim(y0_b - 0.16 * (y1_b - y0_b), y1_b + 0.06 * (y1_b - y0_b))
        ax_bot.annotate(
            f"{lve_t3 - lve_b2:+.2f} pp vs B2",
            xy=(70, lve_t3), xytext=(61, y0_b - 0.08 * (y1_b - y0_b)),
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
    """Fig 3: Flagship MGH-994 (N=994): (a) Safe Micro-ACR, (b) M1 4-Tier Progressive Ablation (Tiny & CBraMod), (c) M4 B=40 Sim."""
    rev2 = D["rev_m15"]["backbones"]
    rev1 = D["rev_m45"]["backbones"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    recalls = [50, 70, 80]
    rkeys = ["rec_50", "rec_70", "rec_80"]

    cb = rev2["isruc_cbramod"]
    tn = rev2["isruc_tiny"]

    # Panel A: MGH-994 Safe-N3 Real 3-15s Micro-ACR across recalls
    ax = axes[0]
    ax.plot(recalls, [cb["safe_curves"]["B2_ConfSweep"][r]["micro_acr"]*100 for r in rkeys], color=C_GRAY, ls="--", marker="o", lw=1.6, label="B2 Conf (CBraMod)")
    ax.plot(recalls, [cb["safe_curves"]["B4_ScalarLR"][r]["micro_acr"]*100 for r in rkeys], color=C_ORANGE, ls="-.", marker="^", lw=1.6, label="B4 31-d LR (CBraMod)")
    ax.plot(recalls, [tn["safe_curves"]["T3_Bal32_Gated_joint"][r]["micro_acr"]*100 for r in rkeys], color=C_SKY, ls="-", marker="s", lw=1.9, label="T3_Bal32 (TinySleepNet)")
    ax.plot(recalls, [cb["safe_curves"]["T1_LocalSeq_joint"][r]["micro_acr"]*100 for r in rkeys], color=C_GREEN, ls=":", marker="d", lw=2.0, label="T1 LocalSeq (CBraMod)")
    ax.plot(recalls, [cb["safe_curves"]["T3_Bal32_Gated_joint"][r]["micro_acr"]*100 for r in rkeys], color=C_VERM, ls="-", marker="o", lw=2.4, label="T3_Bal32 (CBraMod)")
    ax.set_title("(a) MGH-994 Real 3–15 s Micro-ACR")
    ax.set_xlabel("Matched Safe-N3 Recall (%)")
    ax.set_ylabel("Real 3–15 s Micro-ACR (%, $\\downarrow$)")
    ax.set_xticks(recalls)
    ax.set_ylim(5.6, 8.2)
    ax.text(71, 6.22, "Unseen Micro-Arousal\n$P=1.0000$ vs B2 & B4", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_VERM)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True)

    # Panel B: M1 4-Tier Progressive Ablation on MGH-994 Sustained-N3 Leave-N3 @ R=70%
    ax = axes[1]
    tiers_k = ["B2_ConfSweep", "B4_ScalarLR", "T1_LocalSeq_joint", "T2_PlusUltradian_joint", "T3_FIFO32_Gated_joint", "T3_Bal32_Gated_joint"]
    tiers_l = ["B2", "B4\n31d", "T1", "T2\n+Clk", "T3\nFIFO", "T3\nBal32"]
    y_tn = [tn["sust_curves"][k]["rec_70"]["leave_n3_rate"] * 100 for k in tiers_k]
    y_cb = [cb["sust_curves"][k]["rec_70"]["leave_n3_rate"] * 100 for k in tiers_k]
    xt = np.arange(len(tiers_l))
    ax.plot(xt, y_tn, color=C_SKY, marker="s", lw=2.1, ms=6.0, label="ISRUC-Tiny $\\rightarrow$ MGH")
    ax.plot(xt, y_cb, color=C_BLUE, marker="o", lw=2.4, ms=6.0, label="ISRUC-CBraMod $\\rightarrow$ MGH")
    for i, (vt, vc) in enumerate(zip(y_tn, y_cb)):
        if vc >= vt:
            ax.text(i, vc + 0.35, f"{vc:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_BLUE)
            ax.text(i, vt - 0.45, f"{vt:.2f}", ha="center", va="top", fontsize=7.1, fontweight="bold", color=C_DARK)
        else:
            ax.text(i, vt + 0.35, f"{vt:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_DARK)
            if i == 2:
                ax.text(i + 0.14, vc - 0.15, f"{vc:.2f}", ha="left", va="center", fontsize=7.1, fontweight="bold", color=C_BLUE)
            else:
                ax.text(i, vc - 0.45, f"{vc:.2f}", ha="center", va="top", fontsize=7.1, fontweight="bold", color=C_BLUE)
    ax.annotate("T3 rescues T2 drift\n($P=1.0000$, both)", xy=(5, y_cb[5]), xytext=(3.15, 29.55),
                fontsize=7.3, fontweight="bold", color=C_GREEN,
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0))
    ax.set_xticks(xt)
    ax.set_xticklabels(tiers_l, fontsize=7.6)
    ax.set_ylabel("Sust.-N3 @ $R=70\\%$ Leave-N3 (%, $\\downarrow$)")
    ax.set_title("(b) MGH-994 4-Tier Ablation (M1)")
    ax.set_ylim(25.3, 34.2)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True)

    # Panel C: M4 Zero-Shot MGH-994 B=40 Fixed-Threshold Closed-Loop Sim (CBraMod)
    ax = axes[2]
    b40 = rev1["isruc_cbramod"]["budgeted_nightly_B40_cd1"]
    pols = [
        ("B2_naive_p050", "B2\nNaive"),
        ("B2_cal70", "B2\nCal70"),
        ("B4_ScalarLR_cal70", "B4\nLR"),
        ("T3_Bal32_Safe_cal70", "T3\nSafe"),
        ("T3_Bal32_Sust_cal70", "T3\nSust"),
    ]
    xp = np.arange(len(pols))
    mic_v = [b40[k]["micro_acr"] * 100 for k, _ in pols]
    lfp_v = [b40[k]["low5_false_triggers_per_night"] for k, _ in pols]
    w2 = 0.36
    ax.bar(xp - w2/2, mic_v, w2, color=C_BLUE, alpha=0.88, label="Real Micro-ACR (%, left)")
    ax.set_ylabel("Nightly Real Micro-ACR (%, $\\downarrow$)", color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(0, 15.8)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.bar(xp + w2/2, lfp_v, w2, color=C_VERM, alpha=0.82, label="Low-N3 (<5%, n=218) FP/Nt (right)")
    ax_r.set_ylabel("Low-N3 False Trig./Night ($\\downarrow$)", color=C_VERM)
    ax_r.tick_params(axis="y", labelcolor=C_VERM)
    ax_r.set_ylim(0, 38.0)
    ax_r.grid(False)

    for i in range(len(pols)):
        ax.text(xp[i] - w2/2, mic_v[i] + 0.25, f"{mic_v[i]:.2f}%", ha="center", va="bottom", fontsize=6.7, color=C_BLUE, fontweight="bold")
        ax_r.text(xp[i] + w2/2, lfp_v[i] + 0.6, f"{lfp_v[i]:.1f}", ha="center", va="bottom", fontsize=6.7, color=C_VERM, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in pols], fontsize=7.6)
    ax.set_title("(c) MGH-994 $B=40$ Fixed-Threshold (M4)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.9, frameon=True)

    fig.suptitle("PhysioNet 2018 MGH Zero-Shot Evaluation (N = 994 Patients, 887,621 Epochs, 0 Skipped)", fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig3_mgh994_zeroshot_micro_acr")


def make_fig4(D: dict) -> None:
    """Fig 4: Extreme Subgroups (with exact n nights incl. MGH) + Budgeted Closed-Loop Sim (SC Tiny & MGH Tiny)."""
    p4, loc_rev, rev1 = D["p4"], D["loc_rev"], D["rev_m45"]["backbones"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.18, 1.0]})

    sc_cnts = loc_rev["m5_subgroups_and_r2e"]["subgroup_counts"]["sc_tiny"]
    is_cnts = loc_rev["m5_subgroups_and_r2e"]["subgroup_counts"]["isruc_tiny"]
    mg_cnts = D["rev_m45"]["subgroup_counts"]["subgroups"]

    sg_names = [
        f"SC Tiny\nLow-SE\n(n={sc_cnts['low_se_lt70']['n_nights_h4']})",
        f"SC Tiny\nLow-N3\n(n={sc_cnts['low_n3_lt5']['n_nights_h4']})",
        f"SC Tiny\nHigh-Frag\n(n={sc_cnts['high_frag_ge_med']['n_nights_h4']})",
        f"ISRUC CB\nLow-SE\n(n={is_cnts['low_se_lt70']['n_nights_h4']})",
        f"MGH CB*\nLow-N3\n(n={mg_cnts['low_n3_lt5']['n_nights_h4m']})",
        f"MGH CB*\nHigh-Frag\n(n={mg_cnts['high_frag_ge_med']['n_nights_h4m']})",
    ]
    sc_sgs = p4["tracks"]["sc_tiny"]["subgroups"]
    is_sgs = p4["tracks"]["isruc_cbramod"]["subgroups"]
    mg_sgs = rev1["isruc_cbramod"]["subgroups_r70"]

    v_b2 = [
        sc_sgs["low_se_lt70"]["scenario_a_r70"]["B2_ConfSweep"]["safe_acr"] * 100,
        sc_sgs["low_n3_lt5"]["scenario_a_r70"]["B2_ConfSweep"]["safe_acr"] * 100,
        sc_sgs["high_frag_ge_med"]["scenario_a_r70"]["B2_ConfSweep"]["safe_acr"] * 100,
        is_sgs["low_se_lt70"]["scenario_a_r70"]["B2_ConfSweep"]["safe_acr"] * 100,
        mg_sgs["low_n3_lt5"]["B2_ConfSweep"]["safe_macro_acr"] * 100,
        mg_sgs["high_frag_ge_med"]["B2_ConfSweep"]["safe_macro_acr"] * 100,
    ]
    v_b4 = [
        sc_sgs["low_se_lt70"]["scenario_a_r70"]["B4_ScalarLR"]["safe_acr"] * 100,
        sc_sgs["low_n3_lt5"]["scenario_a_r70"]["B4_ScalarLR"]["safe_acr"] * 100,
        sc_sgs["high_frag_ge_med"]["scenario_a_r70"]["B4_ScalarLR"]["safe_acr"] * 100,
        is_sgs["low_se_lt70"]["scenario_a_r70"]["B4_ScalarLR"]["safe_acr"] * 100,
        mg_sgs["low_n3_lt5"]["B4_ScalarLR"]["safe_macro_acr"] * 100,
        mg_sgs["high_frag_ge_med"]["B4_ScalarLR"]["safe_macro_acr"] * 100,
    ]
    v_t3 = [
        sc_sgs["low_se_lt70"]["scenario_a_r70"]["T3_Bal32_Gated_joint"]["safe_acr"] * 100,
        sc_sgs["low_n3_lt5"]["scenario_a_r70"]["T3_Bal32_Gated_joint"]["safe_acr"] * 100,
        sc_sgs["high_frag_ge_med"]["scenario_a_r70"]["T3_Bal32_Gated_joint"]["safe_acr"] * 100,
        is_sgs["low_se_lt70"]["scenario_a_r70"]["T3_Bal32_Gated_joint"]["safe_acr"] * 100,
        mg_sgs["low_n3_lt5"]["T3_Bal32_Gated_joint"]["safe_macro_acr"] * 100,
        mg_sgs["high_frag_ge_med"]["T3_Bal32_Gated_joint"]["safe_macro_acr"] * 100,
    ]

    x = np.arange(len(sg_names))
    w = 0.25
    ax1.bar(x - w, v_b2, w, color=C_GRAY, alpha=0.82, label="B2 Conf-Sweep")
    ax1.bar(x, v_b4, w, color=C_ORANGE, alpha=0.88, label="B4 ScalarLR (31-d)")
    ax1.bar(x + w, v_t3, w, color=C_BLUE, label="T3_Bal32_Gated (Ours)")
    for i in range(len(sg_names)):
        ax1.text(x[i] + w, v_t3[i] + 0.25, f"{v_t3[i]:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sg_names, fontsize=7.6)
    ax1.set_ylabel("Safe-N3 @ $R=70\\%$ Macro-ACR (%, $\\downarrow$)")
    ax1.set_title("(a) Extreme Clinical Subgroups (*0-Shot MGH-994)")
    ax1.set_ylim(0, 18.2)
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Nightly Budgeted Simulation (B=40, cd=1) on SC Tiny
    b40 = p4["tracks"]["sc_tiny"]["budgeted_nightly"]["B40_cd1"]
    pols = [
        ("B2_naive_p050", "B2 Naive\n($P\\geq0.50$)"),
        ("B2_cal70", "B2 Cal.\n($R=70\\%$)"),
        ("B4_ScalarLR_cal70", "B4 LR\n($R=70\\%$)"),
        ("T3_Bal32_Safe_cal70", "T3 Safe\n(Ours)"),
        ("T3_Bal32_Sust_cal70", "T3 Sust.\n(Ours)"),
    ]
    xp = np.arange(len(pols))
    acr_vals = [b40[k]["acr"] * 100 for k, _ in pols]
    fp_vals = [b40[k]["low5_false_triggers_per_night"] for k, _ in pols]

    w2 = 0.36
    ax2.bar(xp - w2/2, acr_vals, w2, color=C_BLUE, alpha=0.88, label="Nightly ACR (%, left)")
    ax2.set_ylabel("Nightly Macro-ACR (%, $\\downarrow$)", color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.set_ylim(0, 10.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar(xp + w2/2, fp_vals, w2, color=C_VERM, alpha=0.82, label="Low-N3 (<5%, n=73) False Trig./Nt (right)")
    ax2_r.set_ylabel("Low-N3 False Triggers / Night ($\\downarrow$)", color=C_VERM)
    ax2_r.tick_params(axis="y", labelcolor=C_VERM)
    ax2_r.set_ylim(0, 21.0)
    ax2_r.grid(False)

    for i in range(len(pols)):
        ax2.text(xp[i] - w2/2, acr_vals[i] + 0.18, f"{acr_vals[i]:.2f}%", ha="center", va="bottom", fontsize=7.0, color=C_BLUE, fontweight="bold")
        ax2_r.text(xp[i] + w2/2, fp_vals[i] + 0.35, f"{fp_vals[i]:.2f}", ha="center", va="bottom", fontsize=7.0, color=C_VERM, fontweight="bold")
    ax2_r.annotate("-88.1% false alerts", xy=(4 + w2/2, fp_vals[4] + 1.0), xytext=(2.4, 15.2),
                   fontsize=8.0, fontweight="bold", color=C_VERM,
                   arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1))
    ax2.set_xticks(xp)
    ax2.set_xticklabels([lbl for _, lbl in pols], fontsize=7.8)
    ax2.set_title("(b) Nightly Budgeted Sim. (SC Tiny, $B=40$)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4, frameon=True)

    fig.tight_layout()
    _save_fig(fig, "fig4_subgroups_and_budgeted_nightly")


def make_fig5(D: dict) -> None:
    """Fig 5: 4-Architecture 1T CPU Latency Pareto + 3-Seed Reproducibility + Scenario B Saturation."""
    c1, aud, p1b = D["c1"], D["aud"], D["p1b"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))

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

    ax = axes[2]
    pts = sorted([r for r in p1b["passive_entropy_switch"] if r["l_hold"] == 1], key=lambda r: r["frac_6ch"])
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


def make_fig6(D: dict) -> None:
    """Fig 6 (Revision M6 + M2): (a) Val-only Pillar 1 rho/beta sensitivity (test_calls=0),
    (b) MGH-994 Tiny vs CBraMod Leave-N3 Calibration & Synergy Diagnostic (M2)."""
    loc = D["loc_rev"]
    sweep = loc["m6_val_rho_beta_sweep"]
    m2 = loc["m2_tiny_vs_cbramod_mgh_diagnostic"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Panel A: SC Tiny & SC CBraMod Val Fold0+1 sensitivity over rho (beta=0.10, 0.20, 0.30)
    rhos = [0.0, 0.25, 0.50, 0.75, 1.0]
    rkeys = [f"rho_{r:.2f}" for r in rhos]
    sc_t = sweep["sc_tiny"]
    clc_fp = sc_t["fixed_clc_b020"]["low5_n3_fp"]
    clc_mf1 = sc_t["fixed_clc_b020"]["macro_f1"]

    ax1.axhline(clc_mf1, color=C_GRAY, ls="--", lw=1.3, label=f"Fixed CLC MF1 ({clc_mf1:.2f}%)")
    for bk, blbl, col, ls in (
        ("beta_0.10", "$\\beta=0.10$ MF1", C_SKY, ":"),
        ("beta_0.20", "$\\beta=0.20$ (Locked) MF1", C_BLUE, "-"),
        ("beta_0.30", "$\\beta=0.30$ MF1", C_GREEN, "-."),
    ):
        ys = [sc_t["grid"][bk][rk]["macro_f1"] for rk in rkeys]
        ax1.plot(rhos, ys, color=col, ls=ls, marker="o", lw=2.1 if bk == "beta_0.20" else 1.5, ms=5.0, label=blbl)
    ax1.axvline(0.50, color=C_DARK, ls=":", lw=1.0, alpha=0.6)
    ax1.set_xlabel("Class-Floor Guard Parameter $\\rho$ (Fold0+1 Val, test_calls=0)")
    ax1.set_ylabel("SC Tiny Val Macro-F1 (%)", color=C_BLUE)
    ax1.tick_params(axis="y", labelcolor=C_BLUE)
    ax1.set_ylim(76.15, 77.65)
    ax1.set_xticks(rhos)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.axhline(clc_fp, color=C_VERM, ls="--", lw=1.2, alpha=0.75, label=f"Fixed CLC Low-N3 FP ({clc_fp})")
    fps_b20 = [sc_t["grid"]["beta_0.20"][rk]["low5_n3_fp"] for rk in rkeys]
    ax1_r.plot(rhos, fps_b20, color=C_VERM, marker="s", lw=2.0, ms=5.2, label="V1 ($\\beta=0.20$) Low-N3 FP")
    ax1_r.set_ylabel("Val Low-N3 ($<5\\%$) False Positives ($\\downarrow$)", color=C_VERM)
    ax1_r.tick_params(axis="y", labelcolor=C_VERM)
    ax1_r.set_ylim(325, 575)
    ax1_r.grid(False)
    ax1.set_title("(a) Pillar 1 Hyperparameter Plateau ($\\rho \\in [0, 1]$, $\\beta \\in [0.1, 0.3]$)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.01, 0.28), ncol=2, fontsize=6.7, frameon=True, framealpha=0.94)

    # Panel B: M2 ISRUC-Tiny vs CBraMod on MGH-994 lveH4 & Sustained-N3 Non-N3 FP
    tn_lve = m2["isruc_tiny"]["risk_pred_n3_ge_050"]["lveH4_predN3"]
    cb_lve = m2["isruc_cbramod"]["risk_pred_n3_ge_050"]["lveH4_predN3"]
    tn_su = m2["isruc_tiny"]["sust_curves"]
    cb_su = m2["isruc_cbramod"]["sust_curves"]

    cats = ["Leave-N3\nAUROC ($\\uparrow$)", "Leave-N3\nAUPRC ($\\uparrow$)", "Calib. Error\nECE$_{10}$ ($\\downarrow$)"]
    v_tn = [tn_lve["auroc"] * 100, tn_lve["auprc"] * 100, tn_lve["ece10"] * 100]
    v_cb = [cb_lve["auroc"] * 100, cb_lve["auprc"] * 100, cb_lve["ece10"] * 100]
    x2 = np.arange(3)
    w2 = 0.33
    ax2.bar(x2 - w2/2, v_tn, w2, color=C_SKY, edgecolor=C_DARK, lw=0.6, label="ISRUC-Tiny $\\rightarrow$ MGH")
    ax2.bar(x2 + w2/2, v_cb, w2, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="ISRUC-CBraMod $\\rightarrow$ MGH")
    for i in range(3):
        ax2.text(x2[i] - w2/2, v_tn[i] + 1.2, f"{v_tn[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK)
        ax2.text(x2[i] + w2/2, v_cb[i] + 1.2, f"{v_cb[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_BLUE)

    # Inset text summarizing Sust-N3 R70 Non-N3 FP shift (+1.37 pp Tiny vs -2.15 pp CBraMod)
    d_fp_tn = (tn_su["T3_Bal32_Gated_joint"]["rec_70"]["non_n3_fp"] - tn_su["B2_ConfSweep"]["rec_70"]["non_n3_fp"]) * 100
    d_fp_cb = (cb_su["T3_Bal32_Gated_joint"]["rec_70"]["non_n3_fp"] - cb_su["B2_ConfSweep"]["rec_70"]["non_n3_fp"]) * 100
    ax2.text(
        0.97, 0.94,
        f"Sust-N3 R70 $\\Delta$ Non-N3 FP vs B2:\nTiny: {d_fp_tn:+.2f} pp (Leave {tn_su['T3_Bal32_Gated_joint']['rec_70']['leave_n3_rate']*100:.2f}% vs B2 {tn_su['B2_ConfSweep']['rec_70']['leave_n3_rate']*100:.2f}%)\nCBraMod: {d_fp_cb:+.2f} pp (Leave {cb_su['T3_Bal32_Gated_joint']['rec_70']['leave_n3_rate']*100:.2f}% vs B2 {cb_su['B2_ConfSweep']['rec_70']['leave_n3_rate']*100:.2f}%)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor=C_GRAY, alpha=0.94),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylabel("Percentage / Score $\\times 100$")
    ax2.set_title("(b) Why Pretrained CBraMod Synergizes on MGH (M2)")
    ax2.set_ylim(0, 108)
    ax2.legend(loc="center right", fontsize=7.5, frameon=True)

    fig.tight_layout()
    _save_fig(fig, "fig6_m6_val_sensitivity_and_m2_shift")


def main() -> None:
    setup_ieee_style()
    D = load_all_sealed()
    assert D["aud"]["sha256_audit"]["all_ok"] is True, "Prior SHA-256 audit must be PASS!"
    generate_all_tables(D)
    make_fig1(D)
    make_fig2(D)
    make_fig3(D)
    make_fig4(D)
    make_fig5(D)
    make_fig6(D)
    print("ALL 6 REVISED LATEX TABLES AND 6 300-DPI FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
