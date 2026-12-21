#!/usr/bin/env python3
"""
EXP-006A: Multi-m Scaling Study (m = 32, 64, 128, 256, 512) for Server-Expanded Binary-Coalition HSIC.

Evaluates on 30 stratified MIMIC-IV test patients (DP-SGD eps=5.08 model):
  - Faithfulness (Comp@5, Suff@5, DelAUC@5, InsAUC@5) across m in {32, 64, 128, 256, 512}
  - Stability (mean Spearman across 3 independent random coalition draws per patient)
  - Rank fidelity vs Exact RBF-HSIC (Spearman rho, Top-5 overlap)
  - Side-by-side comparison vs KernelSHAP (200 evals) and LIME (500 evals)
"""

import json
import math
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp001_mimic_arch_search")
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp004_xai_faithfulness")
from train_and_search import load_and_split_mimic, np_act, run_chebyshev_twin, run_folded_and_profile
from run_faithfulness_benchmark import hsic_binary_coalition_sym_qff_norm, hsic_exact_rbf_norm, hsic_linear_norm

ROOT = Path("/home/antigravity/hsic-he-research")
CKPT_PATH = ROOT / "experiments" / "exp005_unified_dp_openfhe" / "checkpoints" / "DPSGD_Strict_2L_seed42.pt"
OUT_DIR = ROOT / "experiments" / "exp006_server_expand_multi_m"
OUT_DIR.mkdir(parents=True, exist_ok=True)

M_VALUES = [32, 64, 128, 256, 512]
N_PATIENTS = 30
QFF_D = 4


def main():
    t0 = time.time()
    ckpt = torch.load(CKPT_PATH, weights_only=False)
    folded, bounds, feature_names = ckpt["folded"], ckpt["bounds"], ckpt["feature_names"]
    d = len(feature_names)
    data = load_and_split_mimic(ckpt["seed"])
    baseline = np.mean(data["X_train"], axis=0)

    immutable = {
        i for i, f in enumerate(feature_names)
        if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"
    }
    mut = [i for i in range(d) if i not in immutable]

    X_test, y_test = data["X_test"], data["y_test"]
    eval_idx = np.concatenate([np.where(y_test == 1)[0][: N_PATIENTS // 2], np.where(y_test == 0)[0][: N_PATIENTS // 2]])
    X_eval, y_eval = X_test[eval_idx], y_test[eval_idx]

    def pred(X_np):
        lg, _ = run_folded_and_profile(folded, np.atleast_2d(X_np))
        return np_act("sigmoid", lg)

    orig_p = pred(X_eval)

    # Load KernelSHAP & LIME numbers from EXP-004 for direct table reference
    exp004 = json.loads((ROOT / "experiments" / "exp004_xai_faithfulness" / "faithfulness_benchmark.json").read_text())

    print(f"=== EXP-006A: Multi-m Coalition Scaling Study (m in {M_VALUES}, N={N_PATIENTS} MIMIC-IV DP-SGD eps=5.08) ===")
    print(f"{'m':>4s} | {'Slots Used':>12s} | {'Comp@5(↑)':>9s} | {'Suff@5(↓)':>9s} | {'DelAUC@5(↓)':>11s} | {'InsAUC@5(↑)':>11s} | {'Rho vs RBF':>10s} | {'Top5%':>6s} | {'Stability':>9s}")
    print("-" * 105)

    results = {}
    for m in M_VALUES:
        scores_qff = np.zeros((N_PATIENTS, d))
        scores_rbf = np.zeros((N_PATIENTS, d))
        stabilities = []

        for i, x0 in enumerate(X_eval):
            run_vecs = []
            for rep in range(3):
                rng = np.random.default_rng(1000 * rep + 42 + i)
                B = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
                B[0, :] = 1.0
                for imm in immutable:
                    B[:, imm] = 1.0
                B_pm1 = 2.0 * B - 1.0
                for imm in immutable:
                    B_pm1[:, imm] = 0.0

                Z = B * x0[None, :] + (1.0 - B) * baseline[None, :]
                _, p_ch = run_chebyshev_twin(folded, bounds, Z, act_deg=15, sigmoid_deg=15)
                sc = hsic_binary_coalition_sym_qff_norm(B_pm1, p_ch, D=QFF_D)
                run_vecs.append(sc[mut])
                if rep == 0:
                    scores_qff[i] = sc
                    scores_rbf[i] = hsic_exact_rbf_norm(B_pm1, pred(Z))

            # Pairwise Spearman stability across 3 independent server-side draws
            s_pairs = [
                spearmanr(run_vecs[0], run_vecs[1]).statistic,
                spearmanr(run_vecs[0], run_vecs[2]).statistic,
                spearmanr(run_vecs[1], run_vecs[2]).statistic,
            ]
            stabilities.append(float(np.mean(s_pairs)))

        X_del = X_eval.copy()
        X_ins = np.repeat(baseline[None, :], N_PATIENTS, axis=0)
        for imm in immutable:
            X_ins[:, imm] = X_eval[:, imm]
        for i in range(N_PATIENTS):
            topk = [mut[idx] for idx in np.argsort(scores_qff[i, mut])[::-1][:5]]
            X_del[i, topk] = baseline[topk]
            X_ins[i, topk] = X_eval[i, topk]

        p_del, p_ins = pred(X_del), pred(X_ins)
        comp5 = float(np.mean(np.abs(orig_p - p_del)))
        suff5 = float(np.mean(np.abs(orig_p - p_ins)))
        del_auc5 = float(roc_auc_score(y_eval, p_del))
        ins_auc5 = float(roc_auc_score(y_eval, p_ins))
        rhos = [float(spearmanr(scores_rbf[i, mut], scores_qff[i, mut]).statistic) for i in range(N_PATIENTS)]
        t5s = [len(set(np.argsort(scores_rbf[i, mut])[-5:]) & set(np.argsort(scores_qff[i, mut])[-5:])) / 5.0 for i in range(N_PATIENTS)]
        stab = float(np.mean(stabilities))

        slots = 64 * m
        results[str(m)] = {
            "m": m,
            "simd_slots": slots,
            "simd_util_pct_65536": round(100.0 * slots / 32768.0, 2),
            "comp_at_5": comp5,
            "suff_at_5": suff5,
            "del_auc_at_5": del_auc5,
            "ins_auc_at_5": ins_auc5,
            "spearman_vs_rbf": float(np.mean(rhos)),
            "top5_overlap_vs_rbf": float(np.mean(t5s)),
            "stability_spearman": stab,
        }
        print(
            f"{m:4d} | {slots:5d} ({100*slots/32768:4.1f}%) | {comp5:9.4f} | {suff5:9.4f} | "
            f"{del_auc5:11.4f} | {ins_auc5:11.4f} | {np.mean(rhos):10.4f} | {np.mean(t5s)*100:5.1f}% | {stab:9.4f}"
        )

    print("-" * 105)
    for bname in ["KernelSHAP", "LIME"]:
        bm = exp004["methods"][bname]
        print(
            f"{bname:19s} | {bm['comp_at_5']:9.4f} | {bm['suff_at_5']:9.4f} | "
            f"{bm['del_auc_at_5']:11.4f} | {bm['ins_auc_at_5']:11.4f} | {'(plaintext)':>10s} |"
        )

    out_json = OUT_DIR / "multi_m_faithfulness_stability.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"m_values": M_VALUES, "results": results, "baselines": {k: exp004["methods"][k] for k in ["KernelSHAP", "LIME"]}}, f, indent=2)

    # Plot scaling curves
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ms = M_VALUES
    axes[0].plot(ms, [results[str(m)]["comp_at_5"] for m in ms], "o-", lw=2.3, color="#1565c0", label="HE Coalition QFF-RBF")
    axes[0].axhline(exp004["methods"]["LIME"]["comp_at_5"], ls="--", color="#ef6c00", label="LIME (500 evals)")
    axes[0].axhline(exp004["methods"]["KernelSHAP"]["comp_at_5"], ls=":", color="#c62828", label="KernelSHAP (200 evals)")
    axes[0].set_title("Comprehensiveness@5 (↑)"); axes[0].set_xscale("log", base=2); axes[0].set_xticks(ms); axes[0].set_xticklabels(ms)

    axes[1].plot(ms, [results[str(m)]["suff_at_5"] for m in ms], "s-", lw=2.3, color="#00897b", label="HE Coalition QFF-RBF")
    axes[1].axhline(exp004["methods"]["LIME"]["suff_at_5"], ls="--", color="#ef6c00", label="LIME")
    axes[1].axhline(exp004["methods"]["KernelSHAP"]["suff_at_5"], ls=":", color="#c62828", label="KernelSHAP")
    axes[1].set_title("Sufficiency Loss@5 (↓)"); axes[1].set_xscale("log", base=2); axes[1].set_xticks(ms); axes[1].set_xticklabels(ms)

    axes[2].plot(ms, [results[str(m)]["stability_spearman"] for m in ms], "^-", lw=2.3, color="#6a1b9a", label="Ranking Stability (3 runs)")
    axes[2].plot(ms, [results[str(m)]["spearman_vs_rbf"] for m in ms], "D--", lw=2.0, color="#1565c0", label="Fidelity vs Exact RBF")
    axes[2].set_title("Stability & RBF Fidelity (↑)"); axes[2].set_xscale("log", base=2); axes[2].set_xticks(ms); axes[2].set_xticklabels(ms)

    for ax in axes:
        ax.set_xlabel("Number of Coalition Samples m (1 Single Ciphertext!)")
        ax.grid(True, ls="--", alpha=0.5)
        ax.legend(fontsize=8)
    plt.suptitle("Multi-m Scaling on MIMIC-IV (DP-SGD eps=5.08): All m <= 512 Fit in 1 Ciphertext!", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "multi_m_scaling_curves.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved -> {out_json} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
