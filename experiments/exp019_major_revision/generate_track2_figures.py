#!/usr/bin/env python3
"""
Generate Track-2 Publication-Grade Vector PDF Figures from Kaggle EXP-019 K1 & K2 OpenFHE Results:
  - Fig 5 (`fig4_case_study_mimic.pdf`): 2x2 multi-case study (Table 13 #25-#26) covering:
      (a) MIMIC-IV High-risk (Q5), (b) MIMIC-IV Mid-risk (Q3/Q4),
      (c) MIMIC-IV Low-risk (Q1),  (d) UCI Adult Low-prob tail-flip case (Q1).
      Compares L1-normalized Encrypted Crypto-HSIC, Plaintext Crypto-HSIC, and |KernelSHAP|.
  - Fig 6 (`fig5_runtime_stages.pdf`): Single-machine MIMIC-IV latency stage breakdown comparing
      KS-CKKS (L=24), KS-CKKS (L=30), Crypto-HSIC Base (4*log2 m), HSIC Unfused (L=31),
      HSIC D=8 QFF, Deep (4L, boot), and Flood (N=131K).
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/antigravity/hsic-he-research")
EXP19 = ROOT / "experiments/exp019_major_revision"
FIG_DIR = ROOT / "latex_manuscript_vi/figures"
BUNDLE_DIR = EXP19 / "openfhe_v3_eval_bundle"

sys.path.insert(0, str(ROOT / "experiments/exp018_round5_kernelshap_audit"))
sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))

from ks_matrix import ks_masks, ks_matrix
import exp016c_full_plaintext_audit as e16

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.4,
    "axes.labelsize": 8.4,
    "axes.titlesize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.6,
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


def short_feat(name: str) -> str:
    rep = {
        "marital-status_Married-civ-spouse": "Married-civ",
        "relationship_Not-in-family": "Not-in-family",
        "relationship_Own-child": "Own-child",
        "occupation_Exec-managerial": "Exec-mgr",
        "occupation_Prof-specialty": "Prof-spec",
        "occupation_Machine-op-inspct": "Machine-op",
        "race_group_White": "Race: White",
        "anchor_age": "Age",
        "age": "Age",
        "education-num": "Education-num",
        "capital-gain": "Capital-gain",
        "capital-loss": "Capital-loss",
        "hours-per-week": "Hours/week",
        "HeartRate_Mean": "HeartRate Mean",
        "HeartRate_Min": "HeartRate Min",
        "HeartRate_Max": "HeartRate Max",
        "RespRate_Mean": "RespRate Mean",
        "RespRate_Max": "RespRate Max",
        "Creatinine_Max": "Creatinine Max",
        "Creatinine_Mean": "Creatinine Mean",
        "Hemoglobin_Mean": "Hemoglobin Mean",
        "Hemoglobin_Min": "Hemoglobin Min",
        "Potassium_Mean": "Potassium Mean",
        "Potassium_Max": "Potassium Max",
    }
    return rep.get(name, name.replace("_", " "))[:16]


def make_fig_multicase():
    k2_path = EXP19 / "openfhe_k2_results/exp019_k2_scale_flood_deep.json"
    if not k2_path.exists():
        print("Skipping multi-case fig (K2 results not yet downloaded)")
        return
    k2 = json.loads(k2_path.read_text())
    all_ds = e16.load_all_4_datasets()

    def get_ks_abs(ds_name: str, bkey: str, q_idx: int):
        arr = np.load(BUNDLE_DIR / f"{bkey}_bundle.npz")
        W0, b0, W1, b1, W2, b2 = arr["W0"], arr["b0"], arr["W1"], arr["b1"], arr["W2"], arr["b2"]
        x0 = arr["X_eval"][q_idx].astype(np.float64)
        base = arr["baseline"].astype(np.float64)
        d = int(W0.shape[1])
        Z = ks_masks(d, 512, seed=42, antithetic=True)
        M = ks_matrix(Z)
        Xp = Z * x0[None, :] + (1.0 - Z) * base[None, :]
        h1 = Xp @ W0.T + b0
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -50, 50)))
        h2 = h1 @ W1.T + b1
        h2 = h2 / (1.0 + np.exp(-np.clip(h2, -50, 50)))
        p = 1.0 / (1.0 + np.exp(-np.clip((h2 @ W2.T + b2).squeeze(-1), -50, 50)))
        return np.abs(M @ p), all_ds[ds_name]["feature_names"]

    m_cases = k2["base_n50_all4"]["mimic"]["saved_cases"]
    a_cases = k2["base_n50_all4"]["adult"]["saved_cases"]

    # Pick 4 distinct regimes from saved encrypted cases:
    c_high = max(m_cases, key=lambda c: c["p0_exact"])
    c_mid = min([c for c in m_cases if c["q"] != c_high["q"]], key=lambda c: abs(c["p0_exact"] - 0.10))
    c_low = min(m_cases, key=lambda c: c["p0_exact"])
    c_fail = min(a_cases, key=lambda c: c["rho"])

    panels = [
        ("MIMIC-IV", "mimic", c_high, f"(a) MIMIC-IV High\n($p_0{{=}}{c_high['p0_exact']:.3f}$, $\\rho{{=}}{c_high['rho']:.3f}$)"),
        ("MIMIC-IV", "mimic", c_mid,  f"(b) MIMIC-IV Mid\n($p_0{{=}}{c_mid['p0_exact']:.3f}$, $\\rho{{=}}{c_mid['rho']:.3f}$)"),
        ("MIMIC-IV", "mimic", c_low,  f"(c) MIMIC-IV Low\n($p_0{{=}}{c_low['p0_exact']:.3f}$, $\\rho{{=}}{c_low['rho']:.3f}$)"),
        ("UCI Adult", "adult", c_fail, f"(d) Adult Tail-Flip\n($p_0{{=}}{c_fail['p0_exact']:.3f}$, $\\rho{{=}}{c_fail['rho']:.3f}$)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(5.25, 4.65))
    for idx, (ds_name, bkey, cs, title) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        ks_abs, fnames = get_ks_abs(ds_name, bkey, cs["q"])
        he_v = np.maximum(np.array(cs["hsic_he"], dtype=float), 0.0)
        ex_v = np.maximum(np.array(cs["hsic_exact"], dtype=float), 0.0)

        he_n = he_v / (he_v.sum() + 1e-12) * 100.0
        ex_n = ex_v / (ex_v.sum() + 1e-12) * 100.0
        ks_n = ks_abs / (ks_abs.sum() + 1e-12) * 100.0

        top_idx = list(np.argsort(ex_n)[-5:])  # top 5 by exact HSIC, sorted ascending for barh
        labels = [short_feat(fnames[j]) for j in top_idx]
        y = np.arange(len(top_idx))
        h = 0.26

        ax.barh(y + h, [he_n[j] for j in top_idx], height=h, color=C_BLUE, edgecolor="black", lw=0.4, label="Crypto-HSIC (encrypted)")
        ax.barh(y,     [ex_n[j] for j in top_idx], height=h, color=C_TEAL, edgecolor="black", lw=0.4, hatch="//", label="Crypto-HSIC (plaintext)")
        ax.barh(y - h, [ks_n[j] for j in top_idx], height=h, color=C_AMBER, edgecolor="black", lw=0.4, hatch="..", label="|KernelSHAP| (norm.)")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_title(title, pad=4, fontweight="bold", fontsize=8.0)
        ax.grid(axis="x", linestyle=":")
        if idx >= 2:
            ax.set_xlabel("Normalized importance (%)", fontsize=8.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=0.8, handletextpad=0.4, fontsize=7.6,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92], pad=0.45, h_pad=0.95, w_pad=0.8)
    out = FIG_DIR / "fig4_case_study_mimic.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_runtime_comparison():
    k1_path = EXP19 / "openfhe_k1_results/exp019_k1_baselines_ablation.json"
    k2_path = EXP19 / "openfhe_k2_results/exp019_k2_scale_flood_deep.json"
    if not (k1_path.exists() and k2_path.exists()):
        print("Skipping runtime comparison fig (K1/K2 results not yet downloaded)")
        return
    k1 = json.loads(k1_path.read_text())
    k2 = json.loads(k2_path.read_text())

    p1 = k1["part1_mc2_encrypted_baselines"]
    p2 = k1["part2_mc7_encrypted_ablation"]

    entries = [
        ("KS-CKKS\nL=24",     p1["ks_L24_mimic"]),
        ("KS-CKKS\nL=30",     p1["ks_L30_mimic"]),
        ("HSIC Base\n(4log m)", p1["hsic_full_mimic"]),
        ("HSIC\nUnfused",     p2["abl_unfused_mask_L31"]),
        ("HSIC\nD=8 QFF",     p2["abl_d8_sym_qff"]),
        ("HSIC Deep\n(4L boot)", k2["deep_n20"]["mimic"]),
        ("HSIC Flood\n(N=131K)", k2["flood_n20"]["mimic"]),
    ]

    def _stage_mean(d: dict, key: str, pq_key: str) -> float:
        if key in d:
            return float(d[key])
        pq = d.get("per_query", [])
        if pq and pq_key in pq[0]:
            return float(np.mean([r[pq_key] for r in pq]))
        return 0.0

    x = np.arange(len(entries))
    enc_rep = np.array([e[1]["client_enc_s_mean"] + _stage_mean(e[1], "rep_s_mean", "rep") for e in entries])
    boot = np.array([e[1].get("boot_s_mean", 0.0) for e in entries])
    nn = np.array([e[1]["nn_s_mean"] - e[1].get("boot_s_mean", 0.0) for e in entries])
    score = np.array([e[1].get("score_s_mean", e[1].get("hsic_s_mean", 0.0)) for e in entries])
    pack_dec = np.array([_stage_mean(e[1], "pack_s_mean", "pack") + e[1]["client_dec_s_mean"] for e in entries])
    tots = np.array([e[1]["total_s_mean"] for e in entries])

    fig, ax = plt.subplots(figsize=(4.80, 3.25))
    w = 0.58
    ax.bar(x, enc_rep, width=w, color=C_SLATE, edgecolor="black", lw=0.45, label="Encrypt + Replicate")
    ax.bar(x, nn,      width=w, bottom=enc_rep, color=C_BLUE, edgecolor="black", lw=0.45, label="Neural network + Sigmoid")
    ax.bar(x, boot,    width=w, bottom=enc_rep+nn, color=C_CORAL, edgecolor="black", lw=0.45, hatch="///", label="Bootstrapping (2x)")
    ax.bar(x, score,   width=w, bottom=enc_rep+nn+boot, color=C_TEAL, edgecolor="black", lw=0.45, hatch="...", label="Attribution scoring")
    ax.bar(x, pack_dec, width=w, bottom=enc_rep+nn+boot+score, color=C_AMBER, edgecolor="black", lw=0.45, label="Pack + Decrypt")

    ymax = float(np.max(tots)) * 1.24
    for i, t in enumerate(tots):
        ax.text(i, t + ymax * 0.018, f"{t:.1f}s", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries], fontsize=7.6)
    ax.set_ylabel("Mean latency per query (s)")
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", linestyle=":")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5)
    fig.tight_layout(pad=0.35)
    out = FIG_DIR / "fig5_runtime_stages.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig_multicase()
    make_fig_runtime_comparison()
