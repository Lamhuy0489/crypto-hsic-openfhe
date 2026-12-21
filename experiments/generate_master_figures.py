#!/usr/bin/env python3
"""Generate publication-ready cross-dataset comparison figures (MIMIC-IV vs Leipzig ECG)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments" / "master_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    mimic_m = json.loads((ROOT / "experiments/exp006_server_expand_multi_m/multi_m_faithfulness_stability.json").read_text())
    mimic_f = json.loads((ROOT / "experiments/exp004_xai_faithfulness/faithfulness_benchmark.json").read_text())
    mimic_sec = json.loads((ROOT / "experiments/exp005_unified_dp_openfhe/exp005d_security_reaudit_report.json").read_text())
    mimic_he = json.loads((ROOT / "experiments/exp006_server_expand_multi_m/openfhe_server_expand_multi_m.json").read_text())
    mimic_ind = json.loads((ROOT / "experiments/exp005_unified_dp_openfhe/exp005c_indcpad_report.json").read_text())

    ecg_fs = json.loads((ROOT / "experiments/exp007_ecg_complete/ecg_faithfulness_and_security.json").read_text())
    ecg_he = json.loads((ROOT / "experiments/exp007_ecg_complete/ecg_openfhe_live_reports.json").read_text())

    # -----------------------------------------------------------------------
    # Figure 1: Cross-Dataset Faithfulness & Multi-m Scaling (MIMIC-IV vs ECG)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # (a) MIMIC-IV Faithfulness Bar Comparison
    m_labels = ["Gaussian\nLegacy", "Coalition\nQFF (m=64)", "Coalition\nQFF (m=512)", "LIME\n(500)", "KernelSHAP\n(200)"]
    m_comp = [
        mimic_f["methods"]["Gaussian_HE_Legacy"]["comp_at_5"],
        mimic_m["results"]["64"]["comp_at_5"],
        mimic_m["results"]["512"]["comp_at_5"],
        mimic_f["methods"]["LIME"]["comp_at_5"],
        mimic_f["methods"]["KernelSHAP"]["comp_at_5"],
    ]
    m_suff = [
        mimic_f["methods"]["Gaussian_HE_Legacy"]["suff_at_5"],
        mimic_m["results"]["64"]["suff_at_5"],
        mimic_m["results"]["512"]["suff_at_5"],
        mimic_f["methods"]["LIME"]["suff_at_5"],
        mimic_f["methods"]["KernelSHAP"]["suff_at_5"],
    ]
    x = np.arange(len(m_labels))
    w = 0.36
    axes[0, 0].bar(x - w / 2, m_comp, w, label="Comp@5 (↑ better)", color="#1565c0")
    axes[0, 0].bar(x + w / 2, m_suff, w, label="Suff Loss@5 (↓ better)", color="#ef6c00")
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(m_labels, fontsize=9)
    axes[0, 0].set_title("(a) MIMIC-IV Faithfulness (DP-SGD ε=5.08)")
    axes[0, 0].legend(fontsize=8); axes[0, 0].grid(axis="y", ls="--", alpha=0.5)

    # (b) ECG Faithfulness Bar Comparison
    e_comp = [
        ecg_fs["faithfulness"]["Gaussian_HE_Legacy_m64"]["comp_at_5"],
        ecg_fs["multi_m_scaling"]["64"]["comp_at_5"],
        ecg_fs["multi_m_scaling"]["512"]["comp_at_5"],
        ecg_fs["faithfulness"]["LIME"]["comp_at_5"],
        ecg_fs["faithfulness"]["KernelSHAP"]["comp_at_5"],
    ]
    e_suff = [
        ecg_fs["faithfulness"]["Gaussian_HE_Legacy_m64"]["suff_at_5"],
        ecg_fs["multi_m_scaling"]["64"]["suff_at_5"],
        ecg_fs["multi_m_scaling"]["512"]["suff_at_5"],
        ecg_fs["faithfulness"]["LIME"]["suff_at_5"],
        ecg_fs["faithfulness"]["KernelSHAP"]["suff_at_5"],
    ]
    axes[0, 1].bar(x - w / 2, e_comp, w, label="Comp@5 (↑ better)", color="#00897b")
    axes[0, 1].bar(x + w / 2, e_suff, w, label="Suff Loss@5 (↓ better)", color="#ef6c00")
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(m_labels, fontsize=9)
    axes[0, 1].set_title("(b) Leipzig ECG Faithfulness (DP-SGD ε=5.25)")
    axes[0, 1].legend(fontsize=8); axes[0, 1].grid(axis="y", ls="--", alpha=0.5)

    # (c) Multi-m Stability Scaling (Both Datasets)
    ms = [32, 64, 128, 256, 512]
    axes[1, 0].plot(ms, [mimic_m["results"][str(m)]["stability_spearman"] for m in ms], "o-", lw=2.3, color="#1565c0", label="MIMIC-IV Stability (3 runs)")
    axes[1, 0].plot(ms, [ecg_fs["multi_m_scaling"][str(m)]["stability_spearman"] for m in ms], "s-", lw=2.3, color="#00897b", label="Leipzig ECG Stability (3 runs)")
    axes[1, 0].set_xscale("log", base=2); axes[1, 0].set_xticks(ms); axes[1, 0].set_xticklabels(ms)
    axes[1, 0].set_xlabel("Coalition Samples m (All fit in 1 Single Ciphertext!)")
    axes[1, 0].set_ylabel("Pairwise Spearman Stability (↑)")
    axes[1, 0].set_title("(c) Ranking Stability vs m (3.2x–3.4x Gain)")
    axes[1, 0].legend(fontsize=8); axes[1, 0].grid(True, ls="--", alpha=0.5)

    # (d) Multi-m Exact RBF Fidelity (Both Datasets)
    axes[1, 1].plot(ms, [mimic_m["results"][str(m)]["spearman_vs_rbf"] for m in ms], "o-", lw=2.3, color="#1565c0", label="MIMIC-IV Rho vs Exact RBF")
    axes[1, 1].plot(ms, [ecg_fs["multi_m_scaling"][str(m)]["spearman_vs_rbf"] for m in ms], "s-", lw=2.3, color="#00897b", label="Leipzig ECG Rho vs Exact RBF")
    axes[1, 1].set_xscale("log", base=2); axes[1, 1].set_xticks(ms); axes[1, 1].set_xticklabels(ms)
    axes[1, 1].set_xlabel("Coalition Samples m (All fit in 1 Single Ciphertext!)")
    axes[1, 1].set_ylabel("Spearman ρ vs Exact O(m²) RBF-HSIC (↑)")
    axes[1, 1].set_title("(d) Fidelity to Universal RBF-HSIC vs m")
    axes[1, 1].set_ylim(0.75, 1.01)
    axes[1, 1].legend(fontsize=8); axes[1, 1].grid(True, ls="--", alpha=0.5)

    plt.suptitle("Crypto-HSIC v2 Cross-Dataset Faithfulness & Multi-m Scaling (MIMIC-IV vs Leipzig ECG)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "master_cross_dataset_faithfulness.png", dpi=220, bbox_inches="tight")
    plt.close()

    # -----------------------------------------------------------------------
    # Figure 2: Cross-Dataset Security & Live OpenFHE 128-bit Latency
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # (a) Attribute Inversion Leakage (Plaintext Server vs Crypto-HSIC)
    attrs = ["MIMIC\nage", "MIMIC\ngender", "ECG\nage", "ECG\ngender"]
    pt_leak = [
        mimic_sec["attack3_attribute_inversion_leak_pct"]["anchor_age"]["plaintext_server_hidden"],
        mimic_sec["attack3_attribute_inversion_leak_pct"]["gender_M"]["plaintext_server_hidden"],
        ecg_fs["security_inversion_leak_pct"]["age"]["plaintext_server_hidden"],
        ecg_fs["security_inversion_leak_pct"]["gender_M"]["plaintext_server_hidden"],
    ]
    he_leak = [
        mimic_sec["attack3_attribute_inversion_leak_pct"]["anchor_age"]["returned_coalition_hsic_dp"],
        mimic_sec["attack3_attribute_inversion_leak_pct"]["gender_M"]["returned_coalition_hsic_dp"],
        ecg_fs["security_inversion_leak_pct"]["age"]["returned_coalition_hsic_dp"],
        ecg_fs["security_inversion_leak_pct"]["gender_M"]["returned_coalition_hsic_dp"],
    ]
    xa = np.arange(len(attrs))
    axes[0].bar(xa - 0.18, pt_leak, 0.35, color="#c62828", label="Plaintext Server Hidden")
    axes[0].bar(xa + 0.18, he_leak, 0.35, color="#2e7d32", label="Crypto-HSIC v2 (+DP) & OpenFHE")
    axes[0].set_xticks(xa); axes[0].set_xticklabels(attrs, fontsize=9)
    axes[0].set_ylabel("Attribute Leakage % (↓ lower = safer)")
    axes[0].set_title("(a) Attribute Inversion Defense (→ 0.0%)")
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", ls="--", alpha=0.5)

    # (b) Model Extraction Surrogate AUROC (Q=50 & Q=150)
    ex_labels = ["MIMIC\nQ=50", "MIMIC\nQ=150", "ECG\nQ=50", "ECG\nQ=150"]
    unprot_auc = [
        mimic_sec["attack1_model_extraction"]["50"]["unprotected_m64"]["auroc"],
        mimic_sec["attack1_model_extraction"]["150"]["unprotected_m64"]["auroc"],
        ecg_fs["security_extraction"]["50"]["unprotected_m64"]["auroc"],
        ecg_fs["security_extraction"]["150"]["unprotected_m64"]["auroc"],
    ]
    def_auc = [
        mimic_sec["attack1_model_extraction"]["50"]["coalition_masked_dp25"]["auroc"],
        mimic_sec["attack1_model_extraction"]["150"]["coalition_masked_dp25"]["auroc"],
        ecg_fs["security_extraction"]["50"]["masked_dp_0.25"]["auroc"],
        ecg_fs["security_extraction"]["150"]["masked_dp_0.25"]["auroc"],
    ]
    xb = np.arange(len(ex_labels))
    axes[1].bar(xb - 0.18, unprot_auc, 0.35, color="#c62828", label="Unprotected (m=64 Leaked)")
    axes[1].bar(xb + 0.18, def_auc, 0.35, color="#1565c0", label="Crypto-HSIC Masked + DP")
    axes[1].set_xticks(xb); axes[1].set_xticklabels(ex_labels, fontsize=9)
    axes[1].set_ylim(0.5, 1.02)
    axes[1].set_ylabel("Attacker Surrogate AUROC (↓ safer)")
    axes[1].set_title("(b) Model Extraction Defense")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", ls="--", alpha=0.5)

    # (c) Live OpenFHE 128-bit 1-Patient Latency (2 CPU cores, RingDim=65536)
    modes = ["MIMIC\nIND-CPA^D", "MIMIC\nQFF m=64", "MIMIC\nQFF m=512", "ECG\nIND-CPA^D", "ECG\nQFF m=64", "ECG\nQFF m=512"]
    nn_t = [
        mimic_ind["timings_sec"]["online_server_nn_sigmoid"],
        mimic_he["runs"][0]["timings_sec"]["server_nn_sigmoid"],
        mimic_he["runs"][1]["timings_sec"]["server_nn_sigmoid"],
        ecg_he["runs"][2]["timings_sec"]["server_nn_sigmoid"],
        ecg_he["runs"][0]["timings_sec"]["server_nn_sigmoid"],
        ecg_he["runs"][1]["timings_sec"]["server_nn_sigmoid"],
    ]
    hsic_t = [
        mimic_ind["timings_sec"]["online_server_hsic"],
        mimic_he["runs"][0]["timings_sec"]["server_qff_hsic"],
        mimic_he["runs"][1]["timings_sec"]["server_qff_hsic"],
        ecg_he["runs"][2]["timings_sec"]["server_hsic"],
        ecg_he["runs"][0]["timings_sec"]["server_hsic"],
        ecg_he["runs"][1]["timings_sec"]["server_hsic"],
    ]
    other_t = [
        mimic_ind["timings_sec"]["online_total_1_patient"] - nn_t[0] - hsic_t[0],
        mimic_he["runs"][0]["timings_sec"]["online_total_1_patient"] - nn_t[1] - hsic_t[1],
        mimic_he["runs"][1]["timings_sec"]["online_total_1_patient"] - nn_t[2] - hsic_t[2],
        ecg_he["runs"][2]["timings_sec"]["online_total_1_beat"] - nn_t[3] - hsic_t[3],
        ecg_he["runs"][0]["timings_sec"]["online_total_1_beat"] - nn_t[4] - hsic_t[4],
        ecg_he["runs"][1]["timings_sec"]["online_total_1_beat"] - nn_t[5] - hsic_t[5],
    ]
    xc = np.arange(len(modes))
    axes[2].bar(xc, nn_t, 0.55, label="Full SiLU NN + Sigmoid", color="#1565c0")
    axes[2].bar(xc, hsic_t, 0.55, bottom=nn_t, label="Server HSIC", color="#00897b")
    axes[2].bar(xc, other_t, 0.55, bottom=np.array(nn_t) + np.array(hsic_t), label="Enc + Expand + Pack + Dec", color="#ffb300")
    axes[2].set_xticks(xc); axes[2].set_xticklabels(modes, fontsize=8)
    axes[2].set_ylabel("Seconds / Query (2 CPU cores, 128-bit)")
    axes[2].set_title("(c) Live OpenFHE 128-bit Latency Breakdown")
    axes[2].legend(fontsize=7.5); axes[2].grid(axis="y", ls="--", alpha=0.5)

    plt.suptitle("Crypto-HSIC v2: 4-Layer Security & Live OpenFHE 128-bit Systems Performance", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "master_security_and_latency.png", dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Generated master figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
