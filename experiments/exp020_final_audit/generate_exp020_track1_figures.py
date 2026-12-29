#!/usr/bin/env python3
"""
Generate Track-1 Publication-Grade Vector PDF Figures for EXP-020 (Applied Intelligence, sn-jnl).
  - Fig 3 (`fig3_stability_4datasets.pdf`): 2x2 grid (4 datasets) with 95% CI shaded bands
    comparing pure Crypto-HSIC (Sobol) vs Sobol-Antithetic vs Random Bernoulli across m=64..1024,
    plus fair m=512 error-bar reference markers for Binary-Mask LIME (Sobol), KernelSHAP (Paired),
    and KernelSHAP (ShapleyW, Sobol).
  - Fig 4 (`fig_privacy_utility_tradeoff.pdf`): 1x2 grid from EXP-020D pure-Sobol epsilon sweep.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/antigravity/hsic-he-research")
EXP20 = ROOT / "experiments/exp020_final_audit"
FIG_DIR = ROOT / "latex_manuscript_vi/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.4,
    "axes.labelsize": 8.4,
    "axes.titlesize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.30,
})

C_BLUE = "#2B5B84"
C_TEAL = "#1E6F64"
C_AMBER = "#B87314"
C_CORAL = "#A63A3A"
C_SLATE = "#64748B"
C_PURPLE = "#6B4E71"


def make_fig3_stability_ci():
    d = json.loads((EXP20 / "exp020a_b1_sobol_fair_comparison.json").read_text())
    ms = [64, 128, 256, 512, 1024]
    x = np.arange(len(ms), dtype=float)
    x_bl, x_ksp, x_kss = 5.05, 5.75, 6.45

    ds_panels = [
        ("MIMIC-IV", "(a) MIMIC-IV ($d=42$)"),
        ("Leipzig ECG", "(b) Leipzig ECG ($d=18$)"),
        ("UCI Adult", "(c) UCI Adult ($d=41$)"),
        ("FICO HELOC", "(d) FICO HELOC ($d=23$)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(4.80, 4.25), sharey=True)
    for idx, (ds_key, title) in enumerate(ds_panels):
        ax = axes[idx // 2, idx % 2]
        hm = d["datasets"][ds_key]["hsic_by_m"]
        fm = d["datasets"][ds_key]["fair_m512_all_explainers"]

        # Curve 1: Pure Scrambled Sobol (primary)
        y_s = np.array([hm[str(m)]["Sobol"]["stab_rho"] for m in ms])
        lo_s = np.array([hm[str(m)]["Sobol"]["stab_rho_ci95"][0] for m in ms])
        hi_s = np.array([hm[str(m)]["Sobol"]["stab_rho_ci95"][1] for m in ms])
        ax.fill_between(x, lo_s, hi_s, color=C_BLUE, alpha=0.18, linewidth=0)
        ax.plot(x, y_s, color=C_BLUE, marker="o", linestyle="-", lw=1.6, ms=4.2,
                label="HSIC (Sobol)")

        # Curve 2: Sobol-Antithetic (ablation)
        y_a = np.array([hm[str(m)]["Sobol_Antithetic"]["stab_rho"] for m in ms])
        lo_a = np.array([hm[str(m)]["Sobol_Antithetic"]["stab_rho_ci95"][0] for m in ms])
        hi_a = np.array([hm[str(m)]["Sobol_Antithetic"]["stab_rho_ci95"][1] for m in ms])
        ax.fill_between(x, lo_a, hi_a, color=C_TEAL, alpha=0.13, linewidth=0)
        ax.plot(x, y_a, color=C_TEAL, marker="^", linestyle="-.", lw=1.25, ms=3.8,
                label="HSIC (Sobol+Anti)")

        # Curve 3: Random Bernoulli
        y_b = np.array([hm[str(m)]["Random_Bernoulli"]["stab_rho"] for m in ms])
        lo_b = np.array([hm[str(m)]["Random_Bernoulli"]["stab_rho_ci95"][0] for m in ms])
        hi_b = np.array([hm[str(m)]["Random_Bernoulli"]["stab_rho_ci95"][1] for m in ms])
        ax.fill_between(x, lo_b, hi_b, color=C_CORAL, alpha=0.14, linewidth=0)
        ax.plot(x, y_b, color=C_CORAL, marker="s", linestyle="--", lw=1.3, ms=3.6,
                label="HSIC (Bernoulli)")

        # Fair m=512 baselines with 95% CI error bars
        for bx, mask_k, exp_k, col, mk, lbl in [
            (x_bl, "Sobol", "Binary_Mask_LIME", C_AMBER, "D", "BL (Sobol, 512)"),
            (x_ksp, "KernelSHAP_Paired", "KernelSHAP_ShapleyW", C_PURPLE, "v", "KS (Paired, 512)"),
            (x_kss, "Sobol", "KernelSHAP_ShapleyW", C_SLATE, "P", "KS (Sobol, 512)"),
        ]:
            e = fm[mask_k][exp_k]
            ym = e["stab_rho"]
            yl, yh = e["stab_rho_ci95"]
            ax.errorbar(
                [bx], [ym], yerr=[[max(0.0, ym - yl)], [max(0.0, yh - ym)]],
                fmt=mk, color=col, markersize=4.6, markeredgecolor="black", markeredgewidth=0.45,
                elinewidth=1.0, capsize=2.2, label=lbl,
            )

        ax.axvline(3.0, color=C_SLATE, linestyle=":", lw=0.8, alpha=0.7)
        ax.axvline(4.52, color="#CBD5E1", linestyle="-", lw=0.85)
        ax.set_title(title, pad=4, fontweight="bold")
        ax.set_xticks([0, 1, 2, 3, 4, x_bl, x_ksp, x_kss])
        ax.set_xticklabels(["64", "128", "256", "512", "1k", "BL", "KSp", "KSs"], fontsize=7.0)
        ax.set_xlim(-0.35, 6.95)
        ax.set_ylim(0.18, 1.03)
        ax.grid(axis="y", linestyle=":")
        if idx % 2 == 0:
            ax.set_ylabel("Pairwise Spearman $\\rho$")
        if idx >= 2:
            ax.set_xlabel("Samples $m$ vs. baselines ($m{=}512$)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
        ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=0.85, handletextpad=0.45, fontsize=7.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.885], pad=0.45, h_pad=0.75, w_pad=0.55)
    out = FIG_DIR / "fig3_stability_4datasets.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_privacy_tradeoff():
    p = EXP20 / "exp020d_sobol_eps_sweep_and_e2e.json"
    if not p.exists():
        print(f"Skipping privacy tradeoff figure ({p} not ready yet)")
        return
    d = json.loads(p.read_text())
    sw = d["mc8_eps_sweep_sobol"]
    eps_keys = ["eps_0.5", "eps_1.0", "eps_2.0", "eps_4.0", "eps_8.0", "Non-DP"]
    x_lbls = ["0.5", "1", "2", "4", "8", "No DP"]
    x = np.arange(len(eps_keys), dtype=float)

    ds_styles = [
        ("MIMIC-IV",    C_BLUE,  "o", "-",  "MIMIC-IV"),
        ("Leipzig ECG", C_TEAL,  "s", "--", "ECG"),
        ("UCI Adult",   C_AMBER, "^", "-.", "Adult"),
        ("FICO HELOC",  C_CORAL, "D", ":",  "HELOC"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.80, 2.55))
    for ds_key, col, mk, ls, lbl in ds_styles:
        aucs = [sw[ds_key][k]["auroc"] for k in eps_keys]
        ov5 = [sw[ds_key][k]["top5_overlap_vs_nondp_pct"] for k in eps_keys]
        ax1.plot(x, aucs, color=col, marker=mk, linestyle=ls, lw=1.55, ms=4.5, label=lbl)
        ax2.plot(x[:-1], ov5[:-1], color=col, marker=mk, linestyle=ls, lw=1.55, ms=4.5, label=lbl)

    ax1.set_title("(a) Predictive utility", pad=4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_lbls)
    ax1.set_xlabel("Privacy budget $\\varepsilon$ (Rényi, $\\delta{=}10^{-5}$)")
    ax1.set_ylabel("Test AUROC")
    ax1.set_ylim(0.75, 0.94)
    ax1.grid(axis="y", linestyle=":")

    ax2.set_title("(b) Top-5 alignment vs. Non-DP", pad=4, fontweight="bold")
    ax2.set_xticks(x[:-1])
    ax2.set_xticklabels(x_lbls[:-1])
    ax2.set_xlabel("Privacy budget $\\varepsilon$ (Rényi, $\\delta{=}10^{-5}$)")
    ax2.set_ylabel("Top-5 overlap (%)")
    ax2.set_ylim(25, 100)
    ax2.grid(axis="y", linestyle=":")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
        ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=0.95, handletextpad=0.45, fontsize=7.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87], pad=0.45, w_pad=0.8)
    out = FIG_DIR / "fig_privacy_utility_tradeoff.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only in ("all", "fig3"):
        make_fig3_stability_ci()
    if only in ("all", "fig4"):
        make_fig_privacy_tradeoff()
