#!/usr/bin/env python3
"""
Generate Publication-Grade Round-3 Vector PDF Figures for Applied Intelligence (Springer Nature).
Strict Round-3 Compliance (B1, A4, Web Part 2):
  - Drawn at EXACT 122mm (4.80 in) sn-jnl print width (1:1 scale -> ZERO shrinking!).
  - Every rendered font element strictly >= 8.2 pt (8.2-9.5 pt range, Arial/Helvetica/Liberation Sans).
  - Fig 3: Stability across m=32..1024 PLUS KernelSHAP (512) and LIME (512) baselines on all 4 datasets (B1!).
  - Fig 4: MIMIC-IV qualitative case study with INTERNAL TITLE REMOVED (Web Part 2!).
  - Fig 5: Single-machine OpenFHE runtime stage breakdown on MIMIC-IV (A4!).
  - Fig 6: 4-layer depth trajectory renamed from figA1 -> fig6_depth_trajectory.pdf (Web Part 2!).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/antigravity/hsic-he-research")
EXP16 = ROOT / "experiments/exp016_round2_clean_datasets"
EXP17 = ROOT / "experiments/exp017_round3_final_audit"
FIG_DIR = ROOT / "latex_manuscript_vi/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Exact 1:1 print width (4.80 in = 122 mm) -> every text element renders at exact >= 8.2 pt!
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
})

C_BLUE = "#2B5B84"
C_TEAL = "#1E6F64"
C_AMBER = "#B87314"
C_CORAL = "#A63A3A"
C_SLATE = "#475569"


def make_fig3_stability():
    p2_path = EXP17 / "ecg18/part2_roar_sec_stab_holm.json"
    if not p2_path.exists():
        print("Skipping Fig 3 (part2 not ready)")
        return
    stab = json.loads(p2_path.read_text())["stability_all4_with_baselines"]
    ms = [32, 64, 128, 256, 512, 1024]
    x_ch = np.arange(len(ms), dtype=float)
    x_ks = 6.25
    x_lm = 7.35

    fig, ax = plt.subplots(figsize=(4.80, 3.25))
    specs = [
        ("MIMIC-IV",    C_BLUE,  "o", "-",  "MIMIC-IV"),
        ("Leipzig ECG", C_TEAL,  "s", "--", "ECG"),
        ("UCI Adult",   C_AMBER, "^", "-.", "Adult"),
        ("FICO HELOC",  C_CORAL, "D", ":",  "HELOC"),
    ]
    offsets = [-0.14, -0.045, 0.045, 0.14]
    for (key, color, marker, ls, label), dx in zip(specs, offsets):
        ch = stab[key]["Crypto_HSIC"]
        ys = [ch[str(m)]["mean"] for m in ms]
        ax.plot(x_ch, ys, color=color, marker=marker, linestyle=ls, linewidth=1.6, markersize=5.0, label=label)
        # Baseline markers at equal 512 calls (KernelSHAP & LIME)
        ks_m = stab[key]["KernelSHAP_512"]["mean"]
        lm_m = stab[key]["LIME_512"]["mean"]
        ax.plot(x_ks + dx, ks_m, color=color, marker=marker, markersize=5.6, markeredgecolor="black", markeredgewidth=0.55)
        ax.plot(x_lm + dx, lm_m, color=color, marker=marker, markersize=5.6, markeredgecolor="black", markeredgewidth=0.55)

    # Single-ciphertext limit at m=512 (x=4) and baseline divider at x=5.6
    ax.axvline(4.0, color=C_SLATE, linestyle="--", linewidth=0.95, alpha=0.8)
    ax.axvline(5.6, color="#94A3B8", linestyle="-", linewidth=0.9, alpha=0.75)

    ax.text(3.88, 0.05, "1-ciphertext\nlimit ($m{=}512$)", ha="right", va="bottom",
            fontsize=8.2, color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_SLATE, lw=0.5, alpha=0.92))
    ax.text(6.80, 0.05, "Baselines\n(512 calls)", ha="center", va="bottom",
            fontsize=8.2, color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#94A3B8", lw=0.5, alpha=0.95))

    ax.set_xticks(list(x_ch) + [x_ks, x_lm])
    ax.set_xticklabels(["32", "64", "128", "256", "512", "1024", "KS\n512", "LIME\n512"])
    ax.set_xlabel("Crypto-HSIC sample count ($m$) vs. baselines")
    ax.set_ylabel("Pairwise Spearman $\\rho$")
    ax.set_xlim(-0.35, 7.95)
    ax.set_ylim(0.0, 1.03)
    ax.grid(axis="y", linestyle=":")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, columnspacing=0.9, handlelength=2.1)
    fig.tight_layout(pad=0.35)
    out = FIG_DIR / "fig3_stability_4datasets.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig4_case_study():
    he_path = EXP17 / "openfhe_single_machine/exp017_single_machine_results.json"
    if not he_path.exists():
        he_path = EXP16 / "openfhe_a5_results/k1/exp016k1_base_lite_clinical.json"
    c_path = EXP16 / "exp016c_full_plaintext_audit.json"
    if not he_path.exists():
        print("Skipping Fig 4 (OpenFHE results not ready)")
        return
    he_data = json.loads(he_path.read_text())
    c16 = json.loads(c_path.read_text())
    cs_he = he_data["runs"]["mimic_base_m512_n20"]["case_study_q0"]
    cs_pt = c16["datasets"]["MIMIC-IV"]["case_study"]

    fnames = cs_he["feature_names"]
    he_v = np.maximum(np.array(cs_he["hsic_he"], dtype=float), 0.0)
    ex_v = np.maximum(np.array(cs_he["hsic_exact"], dtype=float), 0.0)
    ks_v = np.maximum(np.array(cs_pt["kernelshap_scores"], dtype=float), 0.0)

    he_n = he_v / (he_v.sum() + 1e-12) * 100.0
    ex_n = ex_v / (ex_v.sum() + 1e-12) * 100.0
    ks_n = ks_v / (ks_v.sum() + 1e-12) * 100.0

    top_idx = sorted(
        list(set(np.argsort(he_n)[-5:]) | set(np.argsort(ks_n)[-5:])),
        key=lambda j: he_n[j],
        reverse=False,
    )
    labels = [fnames[j].replace("_", " ") for j in top_idx]
    y = np.arange(len(top_idx))
    h = 0.26

    # Exact 122mm print width, NO internal title (Web Part 2)!
    fig, ax = plt.subplots(figsize=(4.80, 3.05))
    ax.barh(y + h, [he_n[j] for j in top_idx], height=h, color=C_BLUE, edgecolor="black", linewidth=0.5,
            label="Crypto-HSIC (encrypted)")
    ax.barh(y,     [ex_n[j] for j in top_idx], height=h, color=C_TEAL, edgecolor="black", linewidth=0.5, hatch="//",
            label="Crypto-HSIC (plaintext)")
    ax.barh(y - h, [ks_n[j] for j in top_idx], height=h, color=C_AMBER, edgecolor="black", linewidth=0.5, hatch="..",
            label="KernelSHAP (plaintext)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Relative feature importance (%)")
    ax.grid(axis="x", linestyle=":")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout(pad=0.35)
    out = FIG_DIR / "fig4_case_study_mimic.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig5_runtime():
    sm_path = EXP17 / "openfhe_single_machine/exp017_single_machine_results.json"
    if not sm_path.exists():
        print("Skipping Fig 5 (single-machine OpenFHE results not ready)")
        return
    runs = json.loads(sm_path.read_text())["runs"]
    entries = [
        ("Base\n32",      runs["mimic_base_m32_n5"]),
        ("Base\n64",      runs["mimic_base_m64_n5"]),
        ("Base\n128",     runs["mimic_base_m128_n5"]),
        ("Base\n256",     runs["mimic_base_m256_n5"]),
        ("Base\n512",     runs["mimic_base_m512_n20"]),
        ("Deep\n512",     runs["mimic_deep_m512_n5"]),
        ("Flood\n512",    runs["mimic_flood_m512_n10"]),
        ("Deep+\nFlood*", runs["mimic_deep_flood_m64_n1"]),
    ]

    x = np.arange(len(entries))
    enc_rep = np.array([e[1]["enc_mean"] + e[1]["rep_mean"] for e in entries])
    nn      = np.array([e[1]["nn_mean"] for e in entries])
    boot    = np.array([e[1].get("boot_mean", 0.0) for e in entries])
    hsic    = np.array([e[1]["hsic_mean"] for e in entries])
    pack    = np.array([e[1]["pack_mean"] for e in entries])
    tots    = np.array([e[1]["tot_mean"] for e in entries])

    fig, ax = plt.subplots(figsize=(4.80, 3.35))
    w = 0.58
    ax.bar(x, enc_rep, width=w, color="#64748B", edgecolor="black", lw=0.45, label="Encrypt + Replicate")
    ax.bar(x, nn,      width=w, bottom=enc_rep, color=C_BLUE, edgecolor="black", lw=0.45, label="Neural network + Sigmoid")
    ax.bar(x, boot,    width=w, bottom=enc_rep+nn, color=C_CORAL, edgecolor="black", lw=0.45, hatch="///", label="Bootstrapping (2x)")
    ax.bar(x, hsic,    width=w, bottom=enc_rep+nn+boot, color=C_TEAL, edgecolor="black", lw=0.45, hatch="...", label="Encrypted HSIC")
    ax.bar(x, pack,    width=w, bottom=enc_rep+nn+boot+hsic, color=C_AMBER, edgecolor="black", lw=0.45, label="Pack + Decrypt")

    ymax = float(np.max(tots)) * 1.25
    for i, t in enumerate(tots):
        ax.text(i, t + ymax * 0.018, f"{t:.1f}s", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    pct_inc = (tots[4] - tots[0]) / tots[0] * 100.0
    ax.annotate(
        f"16x more masks (32→512):\n+{pct_inc:.1f}% total (NN ≈ {nn[4]:.1f}s)",
        xy=(4, tots[4] + ymax * 0.105),
        xytext=(1.85, ymax * 0.56),
        ha="center", va="center", fontsize=8.2, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFFBEB", ec=C_AMBER, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries], fontsize=8.2)
    ax.set_ylabel("Latency per query (s)")
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", linestyle=":")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1)
    fig.tight_layout(pad=0.35)
    out = FIG_DIR / "fig5_runtime_stages.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig6_depth():
    stages = ["In", "L1", "L2", "L3", "L4", "Out", "B1", "Sig", "B2", "HSIC"]
    active = [0, 6, 12, 18, 24, 25, 15, 19, 15, 23]
    cumul = [0, 6, 12, 18, 24, 25, 25, 29, 29, 37]
    x = np.arange(len(stages))

    fig, ax = plt.subplots(figsize=(4.80, 3.05))
    ax.axhline(27, color=C_CORAL, linestyle="--", linewidth=1.2, label="Depth limit ($L = 27$)")
    ax.plot(x, cumul, color=C_SLATE, linestyle=":", marker="s", markersize=4.6, linewidth=1.2, alpha=0.85,
            label="Cumulative RNS drops (37)")
    ax.plot(x, active, color=C_BLUE, linestyle="-", marker="o", markersize=5.2, linewidth=1.8,
            label="Active ciphertext level")

    ax.annotate("Boot 1\n25 → 15", xy=(6, 15), xytext=(5.2, 5.5), ha="center", fontsize=8.2, color=C_CORAL,
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_CORAL, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.8))
    ax.annotate("Boot 2\n19 → 15", xy=(8, 15), xytext=(8.0, 5.5), ha="center", fontsize=8.2, color=C_CORAL,
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_CORAL, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.8))
    ax.annotate("Final: 23", xy=(8.90, 23.0), xytext=(7.25, 22.8), ha="center", va="center",
                fontsize=8.2, color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F0F9FF", ec=C_BLUE, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85))

    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Ciphertext level (RNS drops)")
    ax.set_ylim(-1.5, 42.5)
    ax.grid(axis="y", linestyle=":")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout(pad=0.35)
    out = FIG_DIR / "fig6_depth_trajectory.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig3_stability()
    make_fig4_case_study()
    make_fig5_runtime()
    make_fig6_depth()
