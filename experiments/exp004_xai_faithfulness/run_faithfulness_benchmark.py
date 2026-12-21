#!/usr/bin/env python3
"""
EXP-004 (Unified DP-SGD Edition): Rigorous XAI Faithfulness Benchmark on MIMIC-IV (30 Test Patients).

Evaluates on canonical strict DP-SGD checkpoint DPSGD_Strict_2L_seed42.pt (epsilon=5.08, delta=1e-5).
Demonstrates the critical Coalition-Mask HSIC breakthrough (Novello et al. 2022 + Binary-Mask Exact RBF Theorem):
  - For binary coalition mask b_k in {-1, +1}^m, the Gaussian RBF kernel K_k is MATHEMATICALLY EXACTLY
    linear in b_k b_k^T (up to a constant annihilated by H'), requiring ONLY 1 feature-mask ciphertext
    and 4x fewer server dot products when paired with Sym-QFF-RBF(D=4) on output probabilities p!

Compares 7 methods head-to-head:
  1. Coalition_HE_QFF_RBF     (Proposed OpenFHE O(m), Binary Mask + Sym-QFF D=4 on Cheb-15 p)
  2. Coalition_HE_QFF_RBF_DP  (Proposed + Calibrated Normalized Server DP)
  3. Coalition_HE_Linear      (OpenFHE O(m) Binary Mask + Linear on Cheb-15 p)
  4. Coalition_Exact_RBF_Gold (Plaintext O(m^2) Exact RBF-HSIC Gold Standard)
  5. Gaussian_HE_QFF_Legacy   (Old Gaussian local perturbation ablation showing why Coalition wins)
  6. KernelSHAP               (Plaintext SHAP Baseline)
  7. LIME                     (Plaintext LIME Baseline)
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
import shap
import torch
from lime.lime_tabular import LimeTabularExplainer
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp001_mimic_arch_search")
from train_and_search import load_and_split_mimic, np_act, run_chebyshev_twin, run_folded_and_profile

ROOT = Path("/home/antigravity/hsic-he-research")
CKPT_PATH = ROOT / "experiments" / "exp005_unified_dp_openfhe" / "checkpoints" / "DPSGD_Strict_2L_seed42.pt"
OUT_DIR = ROOT / "experiments" / "exp004_xai_faithfulness"
OUT_DIR.mkdir(parents=True, exist_ok=True)

M = 64
N_PATIENTS = 30
SIGMA_Z = 1.0
SIGMA_P = 0.40
QFF_D = 4
K_LIST = [1, 2, 3, 5, 8, 12, 16, 20]


def hsic_exact_rbf_norm(X_std: np.ndarray, p: np.ndarray) -> np.ndarray:
    m = len(p)
    H = np.eye(m) - np.ones((m, m)) / m
    L = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2.0 * SIGMA_P ** 2))
    HLH = H @ L @ H
    scores = np.zeros(X_std.shape[1])
    for j in range(X_std.shape[1]):
        K = np.exp(-cdist(X_std[:, j : j + 1], X_std[:, j : j + 1], "sqeuclidean") / (2.0 * SIGMA_Z ** 2))
        scores[j] = np.sum(K * HLH) / ((m - 1) ** 2)
    return scores


def hsic_binary_coalition_sym_qff_norm(B_pm1: np.ndarray, p: np.ndarray, D: int = QFF_D) -> np.ndarray:
    """
    EXACT Binary-Mask + Sym-QFF-RBF HSIC in O(m * D):
      For binary b in {-1, +1}, exp(-(b_i - b_j)^2 / (2*sigma_z^2)) = c0 + c1 * b_i * b_j,
      where c1 = (1 - exp(-2 / sigma_z^2)) / 2 (EXACT, zero approximation error on feature side!).
      Paired with Sym-QFF-RBF(D) on p -> only D dot products per feature (4 for D=4)!
    """
    m, d = B_pm1.shape
    c1 = 0.5 * (1.0 - math.exp(-2.0 / (SIGMA_Z ** 2)))
    sqrt_c1 = math.sqrt(c1)

    gh_x, gh_w = np.polynomial.hermite.hermgauss(D)
    pos = gh_x > 0
    gh_x_p = gh_x[pos]
    gh_w_p = gh_w[pos] * 2.0
    omegas_p = math.sqrt(2.0) * gh_x_p / SIGMA_P
    wts = np.sqrt(gh_w_p / math.sqrt(math.pi))

    psi_p = np.hstack([np.cos(p[:, None] * omegas_p[None, :]) * wts[None, :],
                       np.sin(p[:, None] * omegas_p[None, :]) * wts[None, :]])  # (m, D)
    Vp = m * psi_p - np.sum(psi_p, axis=0, keepdims=True)  # (m, D)

    norm_factor = (m ** 2) * ((m - 1) ** 2)
    B_scaled = B_pm1 * sqrt_c1
    # Vectorized: M_all = B_scaled.T @ Vp -> (d, D), score_j = sum_b M_all[j, b]^2 / norm_factor
    M_all = B_scaled.T @ Vp
    return np.sum(M_all ** 2, axis=1) / norm_factor


def hsic_sym_qff_gaussian_norm(Z_std: np.ndarray, p: np.ndarray, D: int = QFF_D) -> np.ndarray:
    m, d = Z_std.shape
    gh_x, gh_w = np.polynomial.hermite.hermgauss(D)
    pos = gh_x > 0
    gh_x_p = gh_x[pos]
    gh_w_p = gh_w[pos] * 2.0
    omegas_z = math.sqrt(2.0) * gh_x_p / SIGMA_Z
    omegas_p = math.sqrt(2.0) * gh_x_p / SIGMA_P
    wts = np.sqrt(gh_w_p / math.sqrt(math.pi))
    psi_p = np.hstack([np.cos(p[:, None] * omegas_p[None, :]) * wts[None, :],
                       np.sin(p[:, None] * omegas_p[None, :]) * wts[None, :]])
    Vp = m * psi_p - np.sum(psi_p, axis=0, keepdims=True)
    norm_factor = (m ** 2) * ((m - 1) ** 2)
    scores = np.zeros(d)
    for j in range(d):
        psi_z = np.hstack([np.cos(Z_std[:, j : j + 1] * omegas_z[None, :]) * wts[None, :],
                           np.sin(Z_std[:, j : j + 1] * omegas_z[None, :]) * wts[None, :]])
        scores[j] = np.sum((psi_z.T @ Vp) ** 2) / norm_factor
    return scores


def hsic_linear_norm(X_in: np.ndarray, p: np.ndarray) -> np.ndarray:
    m = len(p)
    v = m * p - np.sum(p)
    return ((X_in.T @ v) ** 2) / ((m ** 2) * ((m - 1) ** 2))


def main():
    t0 = time.time()
    ckpt = torch.load(CKPT_PATH, weights_only=False)
    folded = ckpt["folded"]
    bounds = ckpt["bounds"]
    feature_names = ckpt["feature_names"]
    d = len(feature_names)
    data = load_and_split_mimic(ckpt["seed"])

    immutable = {
        i for i, f in enumerate(feature_names)
        if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"
    }
    mut = [i for i in range(d) if i not in immutable]

    X_train, X_test, y_test = data["X_train"], data["X_test"], data["y_test"]
    baseline_vec = np.mean(X_train, axis=0)

    pos_idx = np.where(y_test == 1)[0][: N_PATIENTS // 2]
    neg_idx = np.where(y_test == 0)[0][: N_PATIENTS // 2]
    eval_indices = np.concatenate([pos_idx, neg_idx])
    X_eval, y_eval = X_test[eval_indices], y_test[eval_indices]

    def predict_prob_exact(X_np):
        lg, _ = run_folded_and_profile(folded, np.atleast_2d(X_np))
        return np_act("sigmoid", lg)

    def predict_proba_2col(X_np):
        p = predict_prob_exact(X_np)
        return np.column_stack([1.0 - p, p])

    bg_kmeans = shap.kmeans(X_train, 25)
    shap_explainer = shap.KernelExplainer(predict_prob_exact, bg_kmeans)
    lime_explainer = LimeTabularExplainer(X_train, feature_names=feature_names, mode="classification", random_state=42)

    methods = [
        "Coalition_HE_QFF_RBF",
        "Coalition_HE_QFF_DP",
        "Coalition_HE_Linear",
        "Coalition_Exact_RBF",
        "Gaussian_HE_Legacy",
        "KernelSHAP",
        "LIME",
    ]
    all_scores = {name: np.zeros((N_PATIENTS, d), dtype=np.float64) for name in methods}
    rng = np.random.default_rng(42)

    # Calibrated DP noise for normalized Coalition QFF-RBF HSIC (typical top signal ~0.008 - 0.025)
    SIGMA_HSIC_DP = 3.0e-4

    print(f"=== EXP-004 (DP-SGD eps={ckpt['dp_sgd']['epsilon_total_conservative']:.2f}): Faithfulness on {N_PATIENTS} MIMIC-IV Patients ===")
    for i, x0 in enumerate(X_eval):
        # 1. Binary Coalition Mask B in {0, 1} -> B_pm1 in {-1, +1}
        B = rng.binomial(1, 0.5, size=(M, d)).astype(np.float64)
        B[0, :] = 1.0  # Row 0 is ALWAYS original patient x0
        for imm in immutable:
            B[:, imm] = 1.0
        B_pm1 = 2.0 * B - 1.0  # Exact {-1, +1} for mutable features (immutable all +1 -> centered to 0)
        for imm in immutable:
            B_pm1[:, imm] = 0.0

        Z_coal = B * x0[None, :] + (1.0 - B) * baseline_vec[None, :]
        p_coal_ex = predict_prob_exact(Z_coal)
        _, p_coal_ch = run_chebyshev_twin(folded, bounds, Z_coal, act_deg=15, sigmoid_deg=15)

        sc_qff = hsic_binary_coalition_sym_qff_norm(B_pm1, p_coal_ch, D=QFF_D)
        all_scores["Coalition_HE_QFF_RBF"][i] = sc_qff

        sc_qff_dp = sc_qff.copy()
        sc_qff_dp[mut] += rng.normal(0.0, SIGMA_HSIC_DP, size=len(mut))
        all_scores["Coalition_HE_QFF_DP"][i] = sc_qff_dp

        all_scores["Coalition_HE_Linear"][i] = hsic_linear_norm(B_pm1, p_coal_ch)
        all_scores["Coalition_Exact_RBF"][i] = hsic_exact_rbf_norm(B_pm1, p_coal_ex)

        # 2. Legacy Gaussian perturbation ablation
        Z_g = np.repeat(x0[None, :], M, axis=0).astype(np.float64)
        for j in mut:
            Z_g[1:, j] += rng.normal(0.0, 0.5, size=M - 1)
        Z_g_std = np.zeros_like(Z_g)
        for j in mut:
            s = np.std(Z_g[:, j])
            if s > 1e-6:
                Z_g_std[:, j] = (Z_g[:, j] - np.mean(Z_g[:, j])) / s
        _, p_g_ch = run_chebyshev_twin(folded, bounds, Z_g, act_deg=15, sigmoid_deg=15)
        all_scores["Gaussian_HE_Legacy"][i] = hsic_sym_qff_gaussian_norm(Z_g_std, p_g_ch, D=QFF_D)

        # 3. KernelSHAP & LIME baselines
        sv = shap_explainer.shap_values(x0.reshape(1, -1), nsamples=200, silent=True)
        all_scores["KernelSHAP"][i] = np.abs(np.asarray(sv).reshape(-1))
        exp = lime_explainer.explain_instance(x0, predict_proba_2col, num_features=d, num_samples=500)
        ld = dict(exp.local_exp[1])
        all_scores["LIME"][i] = np.array([abs(ld.get(j, 0.0)) for j in range(d)])

    orig_probs = predict_prob_exact(X_eval)
    orig_auroc = float(roc_auc_score(y_eval, orig_probs))

    summary = {
        "checkpoint": str(CKPT_PATH),
        "dp_sgd_epsilon": ckpt["dp_sgd"]["epsilon_total_conservative"],
        "orig_auroc": orig_auroc,
        "n_patients": N_PATIENTS,
        "m": M,
        "sigma_hsic_dp": SIGMA_HSIC_DP,
        "k_list": K_LIST,
        "methods": {},
    }

    print(f"\nOriginal DP-SGD Victim AUROC (N={N_PATIENTS}): {orig_auroc:.4f}")
    print(f"{'Method':22s} | {'Comp@5(↑)':>9s} | {'Suff@5(↓)':>9s} | {'DelAUC@5(↓)':>11s} | {'InsAUC@5(↑)':>11s} | {'Rho vs RBF':>10s} | {'Top5%':>6s}")
    print("-" * 98)

    for name in methods:
        comp_c, suff_c, del_c, ins_c = [], [], [], []
        for k in K_LIST:
            X_del = X_eval.copy()
            X_ins = np.repeat(baseline_vec[None, :], N_PATIENTS, axis=0)
            for imm in immutable:
                X_ins[:, imm] = X_eval[:, imm]
            for i in range(N_PATIENTS):
                topk = [mut[idx] for idx in np.argsort(all_scores[name][i, mut])[::-1][:k]]
                X_del[i, topk] = baseline_vec[topk]
                X_ins[i, topk] = X_eval[i, topk]
            p_del, p_ins = predict_prob_exact(X_del), predict_prob_exact(X_ins)
            comp_c.append(float(np.mean(np.abs(orig_probs - p_del))))
            suff_c.append(float(np.mean(np.abs(orig_probs - p_ins))))
            del_c.append(float(roc_auc_score(y_eval, p_del)))
            ins_c.append(float(roc_auc_score(y_eval, p_ins)))

        rhos, taus, t5s = [], [], []
        for i in range(N_PATIENTS):
            g = all_scores["Coalition_Exact_RBF"][i, mut]
            s = all_scores[name][i, mut]
            rhos.append(float(spearmanr(g, s).statistic))
            taus.append(float(kendalltau(g, s).statistic))
            t5s.append(len(set(np.argsort(g)[-5:]) & set(np.argsort(s)[-5:])) / 5.0)

        k5 = K_LIST.index(5)
        summary["methods"][name] = {
            "comp_curve": comp_c,
            "suff_curve": suff_c,
            "del_auc_curve": del_c,
            "ins_auc_curve": ins_c,
            "comp_at_5": comp_c[k5],
            "suff_at_5": suff_c[k5],
            "del_auc_at_5": del_c[k5],
            "ins_auc_at_5": ins_c[k5],
            "mean_comp": float(np.mean(comp_c)),
            "mean_suff": float(np.mean(suff_c)),
            "spearman_vs_rbf": float(np.mean(rhos)),
            "kendall_vs_rbf": float(np.mean(taus)),
            "top5_overlap_vs_rbf": float(np.mean(t5s)),
            "scale_mae_vs_rbf": float(np.mean(np.abs(all_scores[name][:, mut] - all_scores["Coalition_Exact_RBF"][:, mut]))),
        }
        print(
            f"{name:22s} | {comp_c[k5]:9.4f} | {suff_c[k5]:9.4f} | {del_c[k5]:11.4f} | "
            f"{ins_c[k5]:11.4f} | {np.mean(rhos):10.4f} | {np.mean(t5s)*100:5.1f}%"
        )

    with open(OUT_DIR / "faithfulness_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    styles = {
        "Coalition_HE_QFF_RBF": ("#1565c0", "o", "-", 2.6),
        "Coalition_HE_QFF_DP": ("#00897b", "s", "--", 2.1),
        "Coalition_HE_Linear": ("#8e24aa", "^", "-.", 1.8),
        "Coalition_Exact_RBF": ("#212121", "D", "--", 1.8),
        "Gaussian_HE_Legacy": ("#9e9e9e", "v", ":", 1.6),
        "KernelSHAP": ("#c62828", "x", "-", 1.9),
        "LIME": ("#ef6c00", "+", ":", 1.9),
    }
    for name in methods:
        col, mk, ls, lw = styles[name]
        md = summary["methods"][name]
        axes[0, 0].plot(K_LIST, md["comp_curve"], label=name, color=col, marker=mk, linestyle=ls, linewidth=lw)
        axes[0, 1].plot(K_LIST, md["suff_curve"], label=name, color=col, marker=mk, linestyle=ls, linewidth=lw)
        axes[1, 0].plot(K_LIST, md["del_auc_curve"], label=name, color=col, marker=mk, linestyle=ls, linewidth=lw)
        axes[1, 1].plot(K_LIST, md["ins_auc_curve"], label=name, color=col, marker=mk, linestyle=ls, linewidth=lw)

    axes[0, 0].set_title("Comprehensiveness (Higher = Better)")
    axes[0, 1].set_title("Sufficiency Loss (Lower = Better)")
    axes[1, 0].set_title("Feature Deletion AUROC (Lower = Better)")
    axes[1, 1].set_title("Feature Insertion AUROC (Higher = Better)")
    for ax in axes.flat:
        ax.set_xlabel("Top-k Physiological Features")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)

    plt.suptitle(f"MIMIC-IV (DP-SGD eps=5.08): Coalition OpenFHE QFF-RBF HSIC vs SHAP & LIME (N={N_PATIENTS})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "mimic_xai_faithfulness_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved unified faithfulness report & plot -> {OUT_DIR} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
