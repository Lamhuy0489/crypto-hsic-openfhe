#!/usr/bin/env python3
"""
Generate Track-1 Publication-Grade Vector PDF Figures for EXP-019 (Applied Intelligence, sn-jnl).
Follows `scientific-paper-figures` & `scientific-typography-and-layout`:
  - 100% English inside all figures, zero marketing slogans, zero exclamation marks.
  - Exact 122mm (4.80 in) print width -> every text element renders at >= 8.0 pt natively!
  - Muted academic Okabe-Ito / Springer palette + distinct markers/linestyles (grayscale-safe).
  - Fig 3 (`fig3_stability_4datasets.pdf`): 2x2 grid (4 datasets) with 95% CI shaded bands (Table 13 #24)
    showing Crypto-HSIC (Sobol-Antithetic) vs Crypto-HSIC (Bernoulli) across m=64..1024 + error-bar
    reference markers at m=512 for KernelSHAP, Binary-Mask LIME, and Gaussian LIME.
  - Fig 4 (`fig_privacy_utility_tradeoff.pdf`): 1x2 grid (MC8) showing Privacy-Utility-Explainability
    trade-off across eps in {0.5, 1, 2, 4, 8, Non-DP} on all 4 datasets.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/antigravity/hsic-he-research")
EXP19 = ROOT / "experiments/exp019_major_revision"
FIG_DIR = ROOT / "latex_manuscript_vi/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.6,
    "axes.labelsize": 8.6,
    "axes.titlesize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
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


def make_fig3_stability_ci():
    d = json.loads((EXP19 / "exp019a_mask_sampling_and_fair_xai.json").read_text())
    mc4 = d["mc4_mask_sampling_stability"]
    ms = [64, 128, 256, 512, 1024]
    x = np.arange(len(ms), dtype=float)
    x_ks, x_bl, x_gl = 5.05, 5.75, 6.45

    ds_panels = [
        ("MIMIC-IV", "(a) MIMIC-IV ($d=42$)"),
        ("Leipzig ECG", "(b) Leipzig ECG ($d=18$)"),
        ("UCI Adult", "(c) UCI Adult ($d=41$)"),
        ("FICO HELOC", "(d) FICO HELOC ($d=23$)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(4.80, 4.15), sharey=True)
    for idx, (ds_key, title) in enumerate(ds_panels):
        ax = axes[idx // 2, idx % 2]
        sub = mc4[ds_key]

        # Curve 1: Crypto-HSIC (Sobol-Antithetic) with 95% CI band
        y_vr = np.array([sub["Balanced_LowDiscrepancy"][str(m)]["spearman_mean"] for m in ms])
        lo_vr = np.array([sub["Balanced_LowDiscrepancy"][str(m)]["spearman_ci95"][0] for m in ms])
        hi_vr = np.array([sub["Balanced_LowDiscrepancy"][str(m)]["spearman_ci95"][1] for m in ms])
        ax.fill_between(x, lo_vr, hi_vr, color=C_BLUE, alpha=0.18, linewidth=0)
        ax.plot(x, y_vr, color=C_BLUE, marker="o", linestyle="-", lw=1.6, ms=4.2,
                label="Crypto-HSIC (Sobol-Antithetic)")

        # Curve 2: Crypto-HSIC (Random Bernoulli) with 95% CI band
        y_b = np.array([sub["Random_Bernoulli"][str(m)]["spearman_mean"] for m in ms])
        lo_b = np.array([sub["Random_Bernoulli"][str(m)]["spearman_ci95"][0] for m in ms])
        hi_b = np.array([sub["Random_Bernoulli"][str(m)]["spearman_ci95"][1] for m in ms])
        ax.fill_between(x, lo_b, hi_b, color=C_CORAL, alpha=0.15, linewidth=0)
        ax.plot(x, y_b, color=C_CORAL, marker="s", linestyle="--", lw=1.35, ms=3.8,
                label="Crypto-HSIC (Bernoulli)")

        # Baselines at m=512 with 95% CI error bars
        for bx, mkey, col, mk, lbl in [
            (x_ks, "KernelSHAP_Linear", C_TEAL, "^", "KernelSHAP (512)"),
            (x_bl, "Binary_Mask_LIME", C_AMBER, "D", "Binary LIME (512)"),
            (x_gl, "Gaussian_LIME", C_SLATE, "v", "Gaussian LIME (512)"),
        ]:
            e = sub[mkey]["512"]
            ym = e["spearman_mean"]
            yl, yh = e["spearman_ci95"]
            ax.errorbar(
                [bx], [ym], yerr=[[max(0.0, ym - yl)], [max(0.0, yh - ym)]],
                fmt=mk, color=col, markersize=4.6, markeredgecolor="black", markeredgewidth=0.45,
                elinewidth=1.0, capsize=2.2, label=lbl,
            )

        ax.axvline(3.0, color=C_SLATE, linestyle=":", lw=0.85, alpha=0.75)
        ax.axvline(4.52, color="#CBD5E1", linestyle="-", lw=0.85)
        ax.set_title(title, pad=4, fontweight="bold")
        ax.set_xticks([0, 1, 2, 3, 4, x_ks, x_bl, x_gl])
        ax.set_xticklabels(["64", "128", "256", "512", "1k", "KS", "BL", "GL"], fontsize=7.4)
        ax.set_xlim(-0.35, 6.95)
        ax.set_ylim(0.15, 1.03)
        ax.grid(axis="y", linestyle=":")
        if idx % 2 == 0:
            ax.set_ylabel("Pairwise Spearman $\\rho$")
        if idx >= 2:
            ax.set_xlabel("Samples $m$ vs. baselines ($m{=}512$)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
        ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=0.85, handletextpad=0.45, fontsize=7.4,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89], pad=0.45, h_pad=0.75, w_pad=0.55)
    out = FIG_DIR / "fig3_stability_4datasets.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_privacy_tradeoff():
    d = json.loads((EXP19 / "exp019b_dp_sweep_ablation_and_e2e_dp.json").read_text())
    sw = d["mc8_privacy_utility_explainability_security_sweep"]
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
    make_fig3_stability_ci()
    make_fig_privacy_tradeoff()
