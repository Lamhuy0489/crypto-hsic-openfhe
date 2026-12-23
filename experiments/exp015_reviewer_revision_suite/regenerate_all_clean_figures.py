#!/usr/bin/env python3
"""
Regenerate the 4 publication-grade Matplotlib PDF figures for the revised manuscript
(dropping redundant fig3 per reviewer feedback):
  - fig4_clinical_faithfulness.pdf  -> Figure 3: MIMIC-IV & Leipzig ECG (EXP-015 equal 512-eval + stability m=32..1024)
  - fig5_tabular_faithfulness.pdf   -> Figure 4: UCI Adult & FICO HELOC (EXP-015 equal 512-eval + stability m=32..1024)
  - fig6_security_audit.pdf         -> Figure 5: Fair Attribute Inversion (no 0% column!), Model Extraction (Q=50), Stage Latency
  - fig7_scaling_bootstrapping.pdf  -> Figure 6: Stage latency (C1 m=32..512, C3, C4, C5) & exact 4L level trajectory (37 drops / 38 mults)

Enforces reviewer visual requirements:
  - Neutral English labels only (no "Old", "Legacy", "Live", "Strictly", no internal API names)
  - Larger readable fonts, despined layout, TrueType pdf.fonttype=42
  - Distinct bar hatch patterns + colorblind-safe Okabe-Ito/muted academic palette
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/antigravity/hsic-he-research")
FIG_DIR = ROOT / "latex_manuscript_vi/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 200,
})

# Colorblind-safe restrained academic palette + hatches
C_BLUE  = "#2B5B84"
C_TEAL  = "#1E6F64"
C_AMBER = "#C27D1A"
C_SLATE = "#64748B"
C_CORAL = "#B84A39"
C_LIGHT = "#94A3B8"

with open(ROOT / "experiments/exp015_reviewer_revision_suite/exp015_reviewer_revision_results.json") as f:
    EXP15 = json.load(f)
with open(ROOT / "experiments/exp013_reviewer_audit_suite/exp013b_xai_n500_roar_security.json") as f:
    EXP13B = json.load(f)
with open(ROOT / "experiments/exp008_kaggle_cpu_benchmark/results/kaggle_exp008_results.json") as f:
    EXP008 = json.load(f)
with open(ROOT / "experiments/exp012_kaggle_all4_n10/results/kaggle_exp012a_ecg_heloc_n10.json") as f:
    EXP012A = json.load(f)
with open(ROOT / "experiments/exp012_kaggle_all4_n10/results/kaggle_exp012b_adult_n10.json") as f:
    EXP012B = json.load(f)
with open(ROOT / "experiments/exp014_kaggle_sparse_encapsulated_boot/results/exp014_sparse_encapsulated_results.json") as f:
    EXP014 = json.load(f)


def make_faithfulness_pair(ds1, ds2, out_pdf):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6))
    methods = ["Gauss_HSIC", "LIME", "KernelSHAP", "Crypto_HSIC"]
    mlbls = ["Gaussian\nHSIC", "LIME", "KernelSHAP", "Crypto-HSIC"]
    colors = [C_SLATE, C_AMBER, C_TEAL, C_BLUE]
    hatches = ["...", "///", "\\\\\\", ""]

    for row, ds in enumerate([ds1, ds2]):
        m_data = EXP15[ds]["xai_512_all_masked"]["metrics"]
        stab = EXP15[ds]["stability_all_masked_n50"]

        # Left panel: Comp@5 and Suff@5 (512 evals, n=500, with 95% CI error bars)
        ax = axes[row, 0]
        x = np.arange(len(methods))
        w = 0.36
        comp_mu = [m_data[mn]["comp"]["mean"] for mn in methods]
        comp_lo = [m_data[mn]["comp"]["mean"] - m_data[mn]["comp"]["ci95"][0] for mn in methods]
        comp_hi = [m_data[mn]["comp"]["ci95"][1] - m_data[mn]["comp"]["mean"] for mn in methods]
        suff_mu = [m_data[mn]["suff"]["mean"] for mn in methods]
        suff_lo = [m_data[mn]["suff"]["mean"] - m_data[mn]["suff"]["ci95"][0] for mn in methods]
        suff_hi = [m_data[mn]["suff"]["ci95"][1] - m_data[mn]["suff"]["mean"] for mn in methods]

        b1 = ax.bar(x - w / 2, comp_mu, w, yerr=[comp_lo, comp_hi], capsize=2.5,
                    color=C_BLUE, edgecolor="#1E293B", linewidth=0.7, hatch="///",
                    label="Comprehensiveness@5 (higher better)")
        b2 = ax.bar(x + w / 2, suff_mu, w, yerr=[suff_lo, suff_hi], capsize=2.5,
                    color=C_AMBER, edgecolor="#1E293B", linewidth=0.7, hatch="...",
                    label="Sufficiency@5 (lower better)")
        top_max = max(max(c + h for c, h in zip(comp_mu, comp_hi)), max(s + h for s, h in zip(suff_mu, suff_hi)))
        ymax = top_max * (1.44 if row == 0 else 1.24)
        for bar, val, err in zip(b1, comp_mu, comp_hi):
            ax.text(bar.get_x() + bar.get_width() / 2, val + err + ymax * 0.02,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E293B")
        for bar, val, err in zip(b2, suff_mu, suff_hi):
            ax.text(bar.get_x() + bar.get_width() / 2, val + err + ymax * 0.02,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, color="#78350F")

        ax.set_xticks(x)
        ax.set_xticklabels(mlbls)
        ax.set_ylabel("Score (512 evals, n = 500)")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_title(f"({'a' if row == 0 else 'c'}) {ds}: Faithfulness (equal 512 budget)", fontweight="bold")
        if row == 0:
            ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=7.8)

        # Right panel: Rank stability vs number of perturbed samples m
        ax2 = axes[row, 1]
        ms = [32, 64, 128, 256, 512, 1024]
        vals = [stab[str(m)] for m in ms]
        ax2.plot(range(len(ms)), vals, marker="o", linewidth=2.2, markersize=6.5,
                 color=C_TEAL, label="3-run Spearman stability (all features masked)")
        ax2.axvline(4, color=C_SLATE, linestyle=":", linewidth=1.1, label="Single-ciphertext limit (m = 512)")
        for xi, v in enumerate(vals):
            ax2.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=8.0, fontweight="bold", color="#134E4A")
        ax2.set_xticks(range(len(ms)))
        ax2.set_xticklabels([str(m) for m in ms])
        ax2.set_xlabel("Number of perturbed samples (m)")
        ax2.set_ylabel("Mean pairwise Spearman rank correlation")
        ax2.set_ylim(0.0, 0.92)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.set_title(f"({'b' if row == 0 else 'd'}) {ds}: Rank Stability Across Mask Samples", fontweight="bold")
        if row == 0:
            ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")

    fig.tight_layout(pad=1.2)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_security_audit_figure():
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # (a) Fair Attribute Inversion (Hidden Activations vs Decrypted Output; NO trivial 0% bar!)
    ax = axes[0]
    labels = [
        "MIMIC\nAge",
        "ECG\nAge", "ECG\nGender",
        "Adult\nSex", "Adult\nRace", "Adult\nAge",
        "HELOC\nRisk", "HELOC\nHistory",
    ]
    pairs = [
        ("MIMIC-IV", "age_gt_med"),
        ("Leipzig ECG", "age_gt_med"), ("Leipzig ECG", "gender_M"),
        ("UCI Adult", "sex_M"), ("UCI Adult", "race_W"), ("UCI Adult", "age_gt40"),
        ("FICO HELOC", "ext_risk_hi"), ("FICO HELOC", "oldest_hi"),
    ]
    hid_vals = [EXP15[ds]["fair_attribute_inversion"][k]["plaintext_hidden_h1_h2"]["norm_adv_pct"] for ds, k in pairs]
    out_vals = [EXP15[ds]["fair_attribute_inversion"][k]["decrypted_output_p0_hsic"]["norm_adv_pct"] for ds, k in pairs]

    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2, hid_vals, w, color=C_CORAL, edgecolor="#1E293B", linewidth=0.65,
           hatch="///", label="Plaintext hidden activations")
    ax.bar(x + w / 2, out_vals, w, color=C_BLUE, edgecolor="#1E293B", linewidth=0.65,
           hatch="...", label="Decrypted output (p0, HSIC)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.3)
    ax.set_ylabel("Normalized inference advantage (%)")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(a) Attribute Inference (n = 500)", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right", fontsize=7.6)

    # (b) Model Extraction at Q=50 queries (neutral labels!)
    ax = axes[1]
    ds_short = ["MIMIC-IV", "Leipzig ECG*", "UCI Adult", "FICO HELOC"]
    # Exact values from Table 12 (Q=50)
    exposed_64 = [98.7, 94.0, 99.1, 99.0]
    only_p0    = [87.6, 79.9, 91.9, 91.0]
    p0_noise   = [82.7, 78.7, 85.5, 74.1]

    x2 = np.arange(len(ds_short))
    w2 = 0.25
    ax.bar(x2 - w2, exposed_64, w2, color=C_CORAL, edgecolor="#1E293B", linewidth=0.65,
           hatch="///", label="64 predictions exposed")
    ax.bar(x2,      only_p0,    w2, color=C_BLUE,  edgecolor="#1E293B", linewidth=0.65,
           hatch="",    label="Only p0 returned")
    ax.bar(x2 + w2, p0_noise,   w2, color=C_TEAL,  edgecolor="#1E293B", linewidth=0.65,
           hatch="...", label="Only p0 + output noise")
    ax.set_xticks(x2)
    ax.set_xticklabels(ds_short, fontsize=8.0)
    ax.set_ylabel("Surrogate fidelity (%) / AUROC* (x100)")
    ax.set_ylim(60, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(b) Model Extraction at Q = 50 Queries", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower left", fontsize=7.6)

    # (c) Encrypted Latency Breakdown at m = 512 (C1, 4-core CPU)
    ax = axes[2]
    # Exact stage timings from EXP008 (MIMIC m=512) and EXP012 (ECG, Adult, HELOC m=512)
    def get_run(runs, ds, m):
        for r in runs:
            if r.get("dataset") == ds and r.get("m") == m and not r.get("ind_cpad"):
                return r["timings"]
        return None

    m_mim = [r for r in EXP008["multi_m_sweep_N1"] if r["m"] == 512][0]["timings"]
    m_ecg = get_run(EXP012A["runs"], "ecg", 512)
    m_adu = get_run(EXP012B["runs"], "adult", 512)
    m_hel = get_run(EXP012A["runs"], "heloc", 512)
    ds_lat = ["MIMIC-IV\n(n=1)", "ECG\n(n=10)", "Adult\n(n=10)", "HELOC\n(n=10)"]
    t_list = [m_mim, m_ecg, m_adu, m_hel]

    enc_exp = [t["enc"]["mean"] + t["exp"]["mean"] for t in t_list]
    nn_sig  = [t.get("nn", t.get("inf"))["mean"] for t in t_list]
    hsic_t  = [t["hsic"]["mean"] for t in t_list]
    pk_dec  = [t["pack"]["mean"] + t["dec"]["mean"] for t in t_list]
    totals  = [t["total"]["mean"] for t in t_list]

    x3 = np.arange(4)
    ax.bar(x3, enc_exp, 0.52, color=C_SLATE, edgecolor="#1E293B", lw=0.6, hatch="...", label="Encrypt + Replicate")
    ax.bar(x3, nn_sig,  0.52, bottom=enc_exp, color=C_BLUE, edgecolor="#1E293B", lw=0.6, label="Neural network")
    b_hs = np.array(enc_exp) + np.array(nn_sig)
    ax.bar(x3, hsic_t,  0.52, bottom=b_hs, color=C_TEAL, edgecolor="#1E293B", lw=0.6, hatch="///", label="Encrypted HSIC")
    b_pk = b_hs + np.array(hsic_t)
    ax.bar(x3, pk_dec,  0.52, bottom=b_pk, color=C_AMBER, edgecolor="#1E293B", lw=0.6, label="Pack + Decrypt")
    for xi, tot in enumerate(totals):
        ax.text(xi, tot + 1.2, f"{tot:.1f}s", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.set_xticks(x3)
    ax.set_xticklabels(ds_lat, fontsize=8.0)
    ax.set_ylabel("Latency per query (s)")
    ax.set_ylim(0, 86)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(c) Encrypted Runtime at m = 512 (C1)", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper center", ncol=2, fontsize=7.0)

    fig.tight_layout(pad=1.2)
    out_pdf = FIG_DIR / "fig6_security_audit.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_scaling_and_bootstrapping_figure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Left panel: Stage breakdown across C1 (m=32..512), C4 (m=64, 512), C3 (m=64), C5 (m=64)
    c1_runs = {r["m"]: r["timings"] for r in EXP008["multi_m_sweep_N1"] if r.get("m") in (32, 64, 128, 256, 512)}
    c3 = EXP008["ind_cpad_qff_ring131072"]["timings"]
    r1 = EXP014["runs"]["deep4L_sparse_encapsulated_m64"]["timings_sec"]
    r2 = EXP014["runs"]["deep4L_sparse_encapsulated_m512_fullpack"]["timings_sec"]
    r3 = EXP014["runs"]["deep4L_sparse_encapsulated_indcpad_unified_m64"]["timings_sec"]

    cfgs = [
        ("C1\nm=32",  c1_runs[32]["enc"]["mean"] + c1_runs[32]["exp"]["mean"],  c1_runs[32]["inf"]["mean"],  0.0, c1_runs[32]["hsic"]["mean"],  c1_runs[32]["pack"]["mean"] + c1_runs[32]["dec"]["mean"],  c1_runs[32]["total"]["mean"]),
        ("C1\nm=64",  c1_runs[64]["enc"]["mean"] + c1_runs[64]["exp"]["mean"],  c1_runs[64]["inf"]["mean"],  0.0, c1_runs[64]["hsic"]["mean"],  c1_runs[64]["pack"]["mean"] + c1_runs[64]["dec"]["mean"],  c1_runs[64]["total"]["mean"]),
        ("C1\nm=128", c1_runs[128]["enc"]["mean"] + c1_runs[128]["exp"]["mean"], c1_runs[128]["inf"]["mean"], 0.0, c1_runs[128]["hsic"]["mean"], c1_runs[128]["pack"]["mean"] + c1_runs[128]["dec"]["mean"], c1_runs[128]["total"]["mean"]),
        ("C1\nm=256", c1_runs[256]["enc"]["mean"] + c1_runs[256]["exp"]["mean"], c1_runs[256]["inf"]["mean"], 0.0, c1_runs[256]["hsic"]["mean"], c1_runs[256]["pack"]["mean"] + c1_runs[256]["dec"]["mean"], c1_runs[256]["total"]["mean"]),
        ("C1\nm=512", c1_runs[512]["enc"]["mean"] + c1_runs[512]["exp"]["mean"], c1_runs[512]["inf"]["mean"], 0.0, c1_runs[512]["hsic"]["mean"], c1_runs[512]["pack"]["mean"] + c1_runs[512]["dec"]["mean"], c1_runs[512]["total"]["mean"]),
        ("C4\nm=64",  r1["online_encrypt_1ct"] + r1["online_mask_expand"], r1["online_deep4L_nn"] + r1["online_sigmoid"], r1["online_boot1_y"] + r1["online_boot2_p"], r1["online_qff_hsic"], r1["online_pack"] + r1["online_decrypt"], r1["online_total"]),
        ("C4\nm=512", r2["online_encrypt_1ct"] + r2["online_mask_expand"], r2["online_deep4L_nn"] + r2["online_sigmoid"], r2["online_boot1_y"] + r2["online_boot2_p"], r2["online_qff_hsic"], r2["online_pack"] + r2["online_decrypt"], r2["online_total"]),
        ("C3\n(131K)", c3["enc"]["mean"] + c3["exp"]["mean"], c3["inf"]["mean"], 0.0, c3["hsic"]["mean"], c3["pack"]["mean"] + c3["dec"]["mean"], c3["total"]["mean"]),
        ("C5*\n(131K)", r3["online_encrypt_1ct"] + r3["online_mask_expand"], r3["online_deep4L_nn"] + r3["online_sigmoid"], r3["online_boot1_y"] + r3["online_boot2_p"], r3["online_qff_hsic"], r3["online_pack"] + r3["online_decrypt"], r3["online_total"]),
    ]
    xlbl = [c[0] for c in cfgs]
    enc  = np.array([c[1] for c in cfgs])
    nn_s = np.array([c[2] for c in cfgs])
    boot = np.array([c[3] for c in cfgs])
    hsic = np.array([c[4] for c in cfgs])
    pack = np.array([c[5] for c in cfgs])
    tots = np.array([c[6] for c in cfgs])

    x = np.arange(len(cfgs))
    w = 0.62
    ax1.bar(x, enc,  w, color=C_SLATE, edgecolor="#1E293B", lw=0.6, hatch="...", label="Encrypt + Filter/Replicate")
    ax1.bar(x, nn_s, w, bottom=enc, color=C_BLUE, edgecolor="#1E293B", lw=0.6, label="Neural network + Sigmoid")
    ax1.bar(x, boot, w, bottom=enc + nn_s, color=C_CORAL, edgecolor="#1E293B", lw=0.6, hatch="xxx", label="Bootstrapping (2x)")
    ax1.bar(x, hsic, w, bottom=enc + nn_s + boot, color=C_TEAL, edgecolor="#1E293B", lw=0.6, hatch="///", label="Encrypted HSIC")
    ax1.bar(x, pack, w, bottom=enc + nn_s + boot + hsic, color=C_AMBER, edgecolor="#1E293B", lw=0.6, label="Pack + Decrypt")
    for xi, t in enumerate(tots):
        ax1.text(xi, t + 4.5, f"{t:.1f}s", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax1.annotate("16x more masks:\n+8.2% total time\n(NN stays 45.0 s)",
                 xy=(4, 64), xytext=(2.1, 165),
                 arrowprops=dict(arrowstyle="->", color="#1E293B", lw=0.9),
                 fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=C_AMBER, lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlbl, fontsize=7.8)
    ax1.set_ylabel("Latency per query (s)")
    ax1.set_ylim(0, 298)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_title("(a) Runtime by Stage on MIMIC-IV (4-core CPU)", fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=7.4)

    # Right panel: Exact measured RNS level trajectory from OpenFHE (task-2251 verified!)
    stages = ["In/\nFilter", "L1", "L2", "L3", "L4", "Out", "Boot 1", "Sig", "Boot 2", "HSIC+\nPack"]
    actual_lvl = [0, 6, 12, 18, 24, 25, 15, 19, 15, 23]
    cum_drops  = [0, 6, 12, 18, 24, 25, 25, 29, 29, 37]
    xs = np.arange(len(stages))

    ax2.axhline(27, color=C_CORAL, linestyle="--", linewidth=1.3, label="Physical depth limit (L = 27)")
    ax2.plot(xs, cum_drops, marker="s", linestyle=":", linewidth=1.6, markersize=5.2,
             color=C_LIGHT, label="Cumulative level drops (37 total)")
    ax2.plot(xs, actual_lvl, marker="o", linestyle="-", linewidth=2.2, markersize=6.0,
             color=C_BLUE, label="Active ciphertext level")

    ax2.annotate("Boot #1\n25 -> 15", xy=(6, 15), xytext=(4.3, 6.2),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.9),
                 fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_CORAL, lw=0.7))
    ax2.annotate("Boot #2\n19 -> 15", xy=(8, 15), xytext=(6.6, 5.2),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.9),
                 fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_CORAL, lw=0.7))
    ax2.annotate("Final: lvl 23\n(37 drops / 38 mults)", xy=(9, 23), xytext=(4.6, 34.0),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
                 fontsize=7.4, bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_TEAL, lw=0.7))

    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=7.6)
    ax2.set_ylabel("Ciphertext level (RNS drops)")
    ax2.set_ylim(-1.5, 43)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_title("(b) Depth Trajectory of 4-Layer Network (C4)", fontweight="bold")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=7.4)

    fig.tight_layout(pad=1.2)
    out_pdf = FIG_DIR / "fig7_scaling_bootstrapping.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_faithfulness_pair("MIMIC-IV", "Leipzig ECG", FIG_DIR / "fig4_clinical_faithfulness.pdf")
    make_faithfulness_pair("UCI Adult", "FICO HELOC", FIG_DIR / "fig5_tabular_faithfulness.pdf")
    make_security_audit_figure()
    make_scaling_and_bootstrapping_figure()
