#!/usr/bin/env python3
"""Regenerate vector PDF figures fig3_4dataset_overview.pdf (no Kaggle branding)
and fig7_scaling_bootstrapping.pdf (with live EXP-014 SPARSE_ENCAPSULATED results)."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = Path("/home/antigravity/hsic-he-research")
EXP = ROOT / "experiments"
FIG_DIR = ROOT / "latex_manuscript_vi" / "figures"


def build_fig3():
    mimic_f = json.loads((EXP / "exp004_xai_faithfulness/faithfulness_benchmark.json").read_text())
    mimic_m = json.loads((EXP / "exp006_server_expand_multi_m/multi_m_faithfulness_stability.json").read_text())
    ecg = json.loads((EXP / "exp007_ecg_complete/ecg_faithfulness_and_security.json").read_text())
    adult = json.loads((EXP / "exp010_adult_complete/adult_faithfulness_and_security.json").read_text())
    heloc = json.loads((EXP / "exp011_heloc_complete/heloc_faithfulness_and_security.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    ds_labels = ["MIMIC-IV\n(d = 40)", "Leipzig ECG\n(d = 20)", "UCI Adult\n(d = 41)", "FICO HELOC\n(d = 23)"]
    x = np.arange(4)

    # (a) Sufficiency Loss@5
    gauss_suff = [
        mimic_f["methods"]["Gaussian_HE_Legacy"]["suff_at_5"],
        ecg["faithfulness"]["Gaussian_HE_Legacy_m64"]["suff_at_5"],
        adult["faithfulness"]["Gaussian_HE_Legacy_m64"]["suff_at_5"],
        heloc["faithfulness"]["Gaussian_HE_Legacy_m64"]["suff_at_5"],
    ]
    lime_suff = [
        mimic_f["methods"]["LIME"]["suff_at_5"],
        ecg["faithfulness"]["LIME"]["suff_at_5"],
        adult["faithfulness"]["LIME"]["suff_at_5"],
        heloc["faithfulness"]["LIME"]["suff_at_5"],
    ]
    ks_suff = [
        mimic_f["methods"]["KernelSHAP"]["suff_at_5"],
        ecg["faithfulness"]["KernelSHAP"]["suff_at_5"],
        adult["faithfulness"]["KernelSHAP"]["suff_at_5"],
        heloc["faithfulness"]["KernelSHAP"]["suff_at_5"],
    ]
    ch_suff = [
        mimic_m["results"]["512"]["suff_at_5"],
        ecg["multi_m_scaling"]["512"]["suff_at_5"],
        adult["multi_m"]["512"]["suff_at_5"],
        heloc["multi_m"]["512"]["suff_at_5"],
    ]
    ax = axes[0, 0]
    w = 0.19
    ax.bar(x - 1.5 * w, gauss_suff, w, color="#7f8c9a", edgecolor="#222", lw=0.6, label="Gauss HSIC")
    ax.bar(x - 0.5 * w, lime_suff, w, color="#d97706", edgecolor="#222", lw=0.6, label="LIME (Plaintext)")
    ax.bar(x + 0.5 * w, ks_suff, w, color="#2b5b84", edgecolor="#222", lw=0.6, label="KernelSHAP (Plaintext)")
    bars_ch = ax.bar(x + 1.5 * w, ch_suff, w, color="#1e6f64", edgecolor="#222", lw=0.6, label="Crypto-HSIC (m = 512)")
    for b, val in zip(bars_ch, ch_suff):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#14534a")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels)
    ax.set_ylim(0, 0.44)
    ax.set_ylabel("Sufficiency Loss@5 (↓)")
    ax.set_title("(a) XAI Sufficiency Loss@5 Across 4 Datasets")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(axis="y", ls="--", alpha=0.45)

    # (b) Ranking Stability Scaling
    ax = axes[0, 1]
    ms = [32, 64, 128, 256, 512]
    st_mimic = [mimic_m["results"][str(m)]["stability_spearman"] for m in ms]
    st_ecg = [ecg["multi_m_scaling"][str(m)]["stability_spearman"] for m in ms]
    st_adult = [adult["multi_m"][str(m)]["stability_spearman"] for m in ms]
    st_heloc = [heloc["multi_m"][str(m)]["stability_spearman"] for m in ms]
    xi = np.arange(len(ms))
    ax.plot(xi, st_mimic, "o-", lw=2.0, ms=5.5, color="#2b5b84", label=f"MIMIC-IV ({st_mimic[-1]/st_mimic[0]:.1f}×)")
    ax.plot(xi, st_ecg, "s--", lw=2.0, ms=5.5, color="#b91c1c", label=f"Leipzig ECG ({st_ecg[-1]/st_ecg[0]:.1f}×)")
    ax.plot(xi, st_adult, "^-.", lw=2.0, ms=5.5, color="#d97706", label=f"UCI Adult ({st_adult[-1]/st_adult[0]:.1f}×)")
    ax.plot(xi, st_heloc, "D:", lw=2.0, ms=5.5, color="#1e6f64", label=f"FICO HELOC ({st_heloc[-1]/st_heloc[0]:.1f}×)")
    ax.set_xticks(xi)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_ylim(0.10, 0.85)
    ax.set_xlabel("Coalition Size m (Single Ciphertext)")
    ax.set_ylabel("3-Run Rank Stability (ρ ↑)")
    ax.set_title("(b) Ranking Stability Scaling (m = 32 → 512)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, ls="--", alpha=0.45)

    # (c) Privacy Audit: Inversion Adv. & MIA
    ax = axes[1, 0]
    pt_inv = [10.4, 70.7, 90.6, 75.8]
    he_inv = [0.0, 0.0, 0.0, 0.0]
    mia_auc = [47.4, 48.8, 48.7, 53.9]
    w3 = 0.25
    b1 = ax.bar(x - w3, pt_inv, w3, color="#b91c1c", edgecolor="#222", lw=0.6, label="Plaintext Server Inversion Adv.")
    b2 = ax.bar(x, he_inv, w3, color="#1e6f64", edgecolor="#222", lw=0.6, label="OpenFHE Server (0.0%)")
    b3 = ax.bar(x + w3, mia_auc, w3, color="#2b5b84", edgecolor="#222", lw=0.6, label="Coalition-HSIC MIA AUROC")
    ax.axhline(50.0, color="#222", ls=":", lw=1.0)
    for bar, v in zip(b1, pt_inv):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color="#991b1b")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, 2.0, "0%", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", color="#14534a")
    for bar, v in zip(b3, mia_auc):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=7.5, color="#1e3a5f")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Leakage Adv. / MIA AUROC (%)")
    ax.set_title("(c) Privacy Audit: Inversion Adv. & MIA (50% Ideal)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", ls="--", alpha=0.45)

    # (d) Live OpenFHE Latency (4-Core Xeon CPU* - NO Kaggle mention!)
    ax = axes[1, 1]
    lat_m64 = [58.2, 53.1, 54.4, 51.5]
    lat_m512 = [61.6, 54.9, 57.9, 54.3]
    lat_ind = [33.9, 22.9, 27.7, 23.1]
    b1 = ax.bar(x - w3, lat_m64, w3, color="#2b5b84", edgecolor="#222", lw=0.6, label="Sym-QFF (m = 64)")
    b2 = ax.bar(x, lat_m512, w3, color="#d97706", edgecolor="#222", lw=0.6, label="Sym-QFF (m = 512)")
    b3 = ax.bar(x + w3, lat_ind, w3, color="#1e6f64", edgecolor="#222", lw=0.6, label=r"IND-CPA$^D$ (65K, L=20)")
    for bars, vals in [(b1, lat_m64), (b2, lat_m512), (b3, lat_ind)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Live OpenFHE 128-bit Latency (s)")
    ax.set_title("(d) Live OpenFHE Latency (4-Core Xeon CPU*)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(axis="y", ls="--", alpha=0.45)

    plt.tight_layout(pad=1.2)
    out_pdf = FIG_DIR / "fig3_4dataset_overview.pdf"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out_pdf}")


def build_fig7(exp014_path: Path):
    e8 = json.loads((EXP / "exp008_kaggle_cpu_benchmark/results/kaggle_exp008_results.json").read_text())
    e14 = json.loads(exp014_path.read_text())
    r1 = e14["runs"]["deep4L_sparse_encapsulated_m64"]
    r2 = e14["runs"].get("deep4L_sparse_encapsulated_m512_fullpack")
    r3 = e14["runs"].get("deep4L_sparse_encapsulated_indcpad_unified_m64")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.45))

    # Panel (a): Stage-by-stage stacked bar chart
    sweep = e8["multi_m_sweep_N1"]
    ind2l = e8["ind_cpad_qff_ring131072"]

    labels = [f"m={s['m']}\n(65K)" for s in sweep]
    enc_exp = [s["timings"]["enc"]["mean"] + s["timings"]["exp"]["mean"] for s in sweep]
    nn_sig = [s["timings"]["inf"]["mean"] for s in sweep]
    boot_t = [0.0] * len(sweep)
    hsic_t = [s["timings"]["hsic"]["mean"] for s in sweep]
    pack_dec = [s["timings"]["pack"]["mean"] + s["timings"]["dec"]["mean"] for s in sweep]

    # Add 4L Boot (SPARSE_ENCAPSULATED, m=64)
    labels.append("4L Boot\nm=64")
    enc_exp.append(r1["timings_sec"]["online_encrypt_1ct"] + r1["timings_sec"]["online_mask_expand"])
    nn_sig.append(r1["timings_sec"]["online_deep4L_nn"] + r1["timings_sec"]["online_sigmoid"])
    boot_t.append(r1["timings_sec"]["online_boot1_y"] + r1["timings_sec"]["online_boot2_p"])
    hsic_t.append(r1["timings_sec"]["online_qff_hsic"])
    pack_dec.append(r1["timings_sec"]["online_pack"] + r1["timings_sec"]["online_decrypt"])

    # Add 4L Boot Full Packing (m=512) if succeeded
    if r2 and "timings_sec" in r2:
        labels.append("4L Boot\nm=512")
        enc_exp.append(r2["timings_sec"]["online_encrypt_1ct"] + r2["timings_sec"]["online_mask_expand"])
        nn_sig.append(r2["timings_sec"]["online_deep4L_nn"] + r2["timings_sec"]["online_sigmoid"])
        boot_t.append(r2["timings_sec"]["online_boot1_y"] + r2["timings_sec"]["online_boot2_p"])
        hsic_t.append(r2["timings_sec"]["online_qff_hsic"])
        pack_dec.append(r2["timings_sec"]["online_pack"] + r2["timings_sec"]["online_decrypt"])

    # Add 2L IND-CPA^D (131K)
    labels.append("2L IND-D\n(131K)")
    enc_exp.append(ind2l["timings"]["enc"]["mean"] + ind2l["timings"]["exp"]["mean"])
    nn_sig.append(ind2l["timings"]["inf"]["mean"])
    boot_t.append(0.0)
    hsic_t.append(ind2l["timings"]["hsic"]["mean"])
    pack_dec.append(ind2l["timings"]["pack"]["mean"] + ind2l["timings"]["dec"]["mean"])

    # Add Unified 4L Boot + IND-CPA^D (131K) if succeeded
    if r3 and "timings_sec" in r3:
        labels.append("4L+IND-D\n(131K)")
        enc_exp.append(r3["timings_sec"]["online_encrypt_1ct"] + r3["timings_sec"]["online_mask_expand"])
        nn_sig.append(r3["timings_sec"]["online_deep4L_nn"] + r3["timings_sec"]["online_sigmoid"])
        boot_t.append(r3["timings_sec"]["online_boot1_y"] + r3["timings_sec"]["online_boot2_p"])
        hsic_t.append(r3["timings_sec"]["online_qff_hsic"])
        pack_dec.append(r3["timings_sec"]["online_pack"] + r3["timings_sec"]["online_decrypt"])

    x = np.arange(len(labels))
    enc_exp = np.array(enc_exp)
    nn_sig = np.array(nn_sig)
    boot_t = np.array(boot_t)
    hsic_t = np.array(hsic_t)
    pack_dec = np.array(pack_dec)
    totals = enc_exp + nn_sig + boot_t + hsic_t + pack_dec

    w = 0.62
    ax1.bar(x, enc_exp, w, color="#64748b", edgecolor="#1e293b", lw=0.6, label="Enc + 0-Depth Expand")
    ax1.bar(x, nn_sig, w, bottom=enc_exp, color="#2b5b84", edgecolor="#1e293b", lw=0.6, label="Encrypted NN + Sigmoid")
    ax1.bar(x, boot_t, w, bottom=enc_exp + nn_sig, color="#b91c1c", edgecolor="#1e293b", lw=0.6, label="2× Sparse Boot (SE)")
    ax1.bar(x, hsic_t, w, bottom=enc_exp + nn_sig + boot_t, color="#1e6f64", edgecolor="#1e293b", lw=0.6, label="Sym-QFF-RBF HSIC (D=4)")
    ax1.bar(x, pack_dec, w, bottom=enc_exp + nn_sig + boot_t + hsic_t, color="#d97706", edgecolor="#1e293b", lw=0.6, label="Pack + Decrypt")

    ymax = float(np.max(totals)) * 1.18
    for xi_v, tot in zip(x, totals):
        ax1.text(xi_v, tot + ymax * 0.015, f"{tot:.1f}s", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.annotate(
        "16× larger m:\n+4.7 s (+8.2%)\nNN stays 45.0 s",
        xy=(4, totals[4] + ymax * 0.06),
        xytext=(2.35, ymax * 0.64),
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff7ed", ec="#c2410c", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylim(0, ymax)
    ax1.set_ylabel("Online Latency per Query (s)")
    ax1.set_title(r"(a) O(1) Multi-m, Sparse Boot (SE) & IND-CPA$^D$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)
    ax1.grid(axis="y", ls="--", alpha=0.45)

    # Panel (b): Multiplicative Depth Trajectory for R1 (SPARSE_ENCAPSULATED, L=27)
    bt = r1["bootstrapping_telemetry"]
    fid = r1["fidelity"]
    pdepth = r1["crypto_params"]["physical_depth"]
    stages = ["In", "L1", "L2", "L3", "L4", "Out", "Boot 1", "Sig", "Boot 2", "HSIC"]
    live_lvls = [
        0, 6, 12, 18, 24,
        bt["boot1_level_before"],
        bt["boot1_level_after"],
        bt["boot2_level_before"],
        bt["boot2_level_after"],
        bt["final_hsic_level"],
    ]
    ref1 = bt["boot1_level_before"] - bt["boot1_level_after"]
    ref2 = bt["boot2_level_before"] - bt["boot2_level_after"]
    virt_lvls = [
        0, 6, 12, 18, 24,
        bt["boot1_level_before"],
        bt["boot1_level_before"],
        bt["boot2_level_before"] + ref1,
        bt["boot2_level_before"] + ref1,
        bt["final_hsic_level"] + ref1 + ref2,
    ]
    xs = np.arange(len(stages))
    ax2.axhline(pdepth, color="#b91c1c", ls="--", lw=1.2, label=f"Physical Ceiling (L = {pdepth})")
    ax2.plot(xs[5:], virt_lvls[5:], "s:", lw=1.6, ms=5.0, color="#94a3b8", label=f"Cumulative Virtual ({virt_lvls[-1]} lvls)")
    ax2.plot(xs, live_lvls, "o-", lw=2.2, ms=5.8, color="#2b5b84", label="Live Level (2× SE Boot)")

    ax2.annotate(
        f"Boot #1 ({bt['boot1_time_sec']:.1f} s)\n{bt['boot1_level_before']}→{bt['boot1_level_after']}, RMSE $2.5\\times 10^{{-3}}$",
        xy=(6, bt["boot1_level_after"]),
        xytext=(2.55, 7.6),
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#b91c1c", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
    )
    ax2.annotate(
        f"Boot #2 ({bt['boot2_time_sec']:.1f} s)\n{bt['boot2_level_before']}→{bt['boot2_level_after']}, RMSE $2.9\\times 10^{{-4}}$",
        xy=(8, bt["boot2_level_after"]),
        xytext=(5.15, 1.8),
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#b91c1c", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
    )
    ax2.text(
        3.55, 36.2,
        f"SPARSE_ENCAPSULATED:\nm=64: ρ={fid['spearman_vs_exact_rbf']:.4f} | m=512: ρ={r2['fidelity']['spearman_vs_exact_rbf']:.4f}\nAll Top-5 = 100%",
        fontsize=7.1, fontweight="bold", color="#14534a",
        bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec="#1e6f64", lw=0.9),
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=7.6)
    ax2.set_ylim(-1, 44.5)
    ax2.set_ylabel("Multiplicative Level Consumed")
    ax2.set_title("(b) Deep 4L 2-Round Periodic Bootstrapping (SE)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)
    ax2.grid(True, ls="--", alpha=0.45)

    plt.tight_layout(pad=1.2)
    out_pdf = FIG_DIR / "fig7_scaling_bootstrapping.pdf"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out_pdf}")


if __name__ == "__main__":
    build_fig3()
    if "--fig3-only" not in sys.argv:
        p14 = EXP / "exp014_kaggle_sparse_encapsulated_boot/results/exp014_sparse_encapsulated_results.json"
        if p14.exists():
            build_fig7(p14)
