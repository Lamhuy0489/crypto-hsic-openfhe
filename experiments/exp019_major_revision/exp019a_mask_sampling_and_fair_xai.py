#!/usr/bin/env python3
"""
EXP-019A: Major Revision Suite — Part A
Covers:
  - MC4: Variance-Reduced Mask Sampling Study (5 masking strategies x 5 budgets m in {64..1024} x 4 datasets)
         Reports Spearman rho, Kendall tau, Top-5 overlap, HSIC score CI width, runtime, and faithfulness.
  - Table 13 #24: Stability curves with 95% CI bands for Crypto-HSIC (Bernoulli & VR), LIME (Gaussian & Binary), KernelSHAP.
  - MC6 + Table 13 #16, #17: Fair XAI Comparison (7 methods incl. Binary-mask LIME, Gaussian LIME,
         Binary-mask HSIC [Bernoulli & VR], Gaussian HSIC, KernelSHAP, Random) with exact Comp@5 & Suff@5,
         paired mean difference + 95% CI, rank-biserial r, Cohen's d_z, Holm-Bonferroni Wilcoxon P,
         and formal TOST Equivalence & Non-Inferiority tests vs KernelSHAP (margins 0.005, 0.010).
  - MC6 + Table 13 #18: Leak-free Val->Test Global Feature-Removal & Retraining (Global ROAR)
         including KernelSHAP, Binary-mask LIME, Gaussian LIME, Crypto-HSIC (Bernoulli & VR), Random-5.
"""

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, qmc, spearmanr, t as student_t, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp019_major_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/exp018_round5_kernelshap_audit"))
sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))
sys.path.insert(0, str(ROOT / "experiments/exp017_round3_final_audit"))

from ks_matrix import ks_masks, ks_matrix
import exp016c_full_plaintext_audit as e16
import exp017a_part1_ecg18_train_cv_xai as p1


# =============================================================================
# 1. MASK GENERATORS (5 STRATEGIES FOR MC4)
# =============================================================================

def gen_mask_bernoulli(d: int, m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    S = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
    S[0, :] = 1.0
    return S


def gen_mask_balanced_antithetic(d: int, m: int, seed: int) -> np.ndarray:
    """Exact antithetic pairs: s^(2t+1) = 1 - s^(2t). Every feature column sums to m/2."""
    rng = np.random.default_rng(seed)
    S = np.zeros((m, d), dtype=np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    n_pairs = (m - 2) // 2
    half = rng.binomial(1, 0.5, size=(n_pairs, d)).astype(np.float64)
    S[2 : 2 + 2 * n_pairs : 2] = half
    S[3 : 2 + 2 * n_pairs : 2] = 1.0 - half
    return S


def gen_mask_stratified_coalition(d: int, m: int, seed: int) -> np.ndarray:
    """Stratified coalition sizes k in {1..d-1} paired with antithetic complements 1 - s."""
    rng = np.random.default_rng(seed)
    S = np.zeros((m, d), dtype=np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    n_pairs = (m - 2) // 2
    # Cycle uniformly through sizes 1..d-1 (symmetric pairs cover k and d-k)
    sizes = np.array([(i % (d - 1)) + 1 for i in range(n_pairs)], dtype=int)
    rng.shuffle(sizes)
    row = 2
    for sz in sizes:
        cols = rng.choice(d, size=int(sz), replace=False)
        z = np.zeros(d, dtype=np.float64)
        z[cols] = 1.0
        S[row] = z
        S[row + 1] = 1.0 - z
        row += 2
    return S


def gen_mask_balanced_low_discrepancy(d: int, m: int, seed: int) -> np.ndarray:
    """
    Scrambled Sobol QMC sequence binarized at 0.5 + exact antithetic complement pairing.
    Guarantees:
      1. Exact column balance sum_i S[i, k] = m/2 (so ||s_bar_k||_1 = m/2 strictly, zero mean variance)
      2. Low pairwise feature-column discrepancy (Cov(s_bar_k, s_bar_l) ~ 0) -> drastically lower HSIC variance!
    """
    n_pairs = (m - 2) // 2
    # Sobol generates power-of-2 points cleanly; draw next power of 2 >= n_pairs
    pow2 = 1
    while pow2 < max(1, n_pairs):
        pow2 *= 2
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    pts = sampler.random(n=pow2)[:n_pairs]
    half = (pts >= 0.5).astype(np.float64)
    S = np.zeros((m, d), dtype=np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    S[2 : 2 + 2 * n_pairs : 2] = half
    S[3 : 2 + 2 * n_pairs : 2] = 1.0 - half
    return S


def gen_mask_kernelshap_paired(d: int, m: int, seed: int) -> np.ndarray:
    return ks_masks(d, m, seed=seed, antithetic=True)


MASK_GENERATORS = {
    "Random_Bernoulli": gen_mask_bernoulli,
    "Balanced_Antithetic": gen_mask_balanced_antithetic,
    "Stratified_Coalition": gen_mask_stratified_coalition,
    "Balanced_LowDiscrepancy": gen_mask_balanced_low_discrepancy,
    "KernelSHAP_Paired": gen_mask_kernelshap_paired,
}


# =============================================================================
# 2. EXPLAINERS (CRYPTO-HSIC, BINARY-MASK LIME, GAUSSIAN LIME, GAUSSIAN HSIC, KERNELSHAP, RANDOM)
# =============================================================================

def hsic_qff_scores(S01: np.ndarray, p: np.ndarray, sp: float = 0.40, d_qff: int = 4) -> np.ndarray:
    """Symmetric Gauss-Hermite QFF HSIC (matches encrypted CKKS formulation exactly)."""
    m = len(p)
    c_x = math.exp(-2.0)
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    xi, w_gh = np.polynomial.hermite.hermgauss(d_qff)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / sp
    a_j = w_gh[pos] / math.sqrt(math.pi)
    scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    scores = np.zeros(S01.shape[1], dtype=np.float64)
    for om, aj in zip(omegas, a_j):
        c_proj = S_bar.T @ np.cos(om * p)
        s_proj = S_bar.T @ np.sin(om * p)
        scores += 2.0 * float(aj) * (c_proj ** 2 + s_proj ** 2)
    return scale * scores


def explain_crypto_hsic_with_mask(x0: np.ndarray, predict_fn, baseline: np.ndarray, S01: np.ndarray) -> np.ndarray:
    X_pert = S01 * x0[None, :] + (1.0 - S01) * baseline[None, :]
    p = predict_fn(X_pert)
    return hsic_qff_scores(S01, p, sp=0.40, d_qff=4)


def explain_binary_mask_lime(
    x0: np.ndarray, predict_fn, baseline: np.ndarray, S01: np.ndarray, kernel_width: float | None = None
) -> np.ndarray:
    """
    Binary-mask LIME (MC6): uses the EXACT same binary baseline-replacement perturbation operator
    as Crypto-HSIC, weighted by standard LIME exponential Hamming-distance kernel, solved via Ridge.
    Decouples scoring mechanism (LIME linear surrogate vs HSIC) from perturbation operator!
    """
    m, d = S01.shape
    X_pert = S01 * x0[None, :] + (1.0 - S01) * baseline[None, :]
    p = predict_fn(X_pert)
    # Distance in interpretable binary space: sqrt(sum((1 - s)^2)) / sqrt(d)
    dist = np.sqrt(np.sum((1.0 - S01) ** 2, axis=1))
    kw = kernel_width if kernel_width is not None else 0.75 * math.sqrt(d)
    weights = np.exp(-(dist ** 2) / (kw ** 2))
    reg = Ridge(alpha=1.0, fit_intercept=True)
    reg.fit(S01, p, sample_weight=weights)
    return np.abs(reg.coef_)


def explain_ks_linear(x0: np.ndarray, predict_fn, baseline: np.ndarray, Z: np.ndarray, M: np.ndarray) -> np.ndarray:
    X_pert = Z * x0[None, :] + (1.0 - Z) * baseline[None, :]
    p = predict_fn(X_pert)
    return np.abs(M @ p)


# =============================================================================
# 3. STATISTICAL BATTERY (BOOTSTRAP CI, PAIRED DIFF CI, RANK-BISERIAL r, COHEN d_z, TOST, HOLM)
# =============================================================================

def bootstrap_ci_1d(vals: np.ndarray, n_boot: int = 2000, seed: int = 42):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_stats_full(a: np.ndarray, b: np.ndarray, higher_is_better: bool = True, margins=(0.005, 0.010)):
    """
    Computes complete paired statistical comparison of `a` (Crypto-HSIC) vs `b` (baseline):
      - diff = a - b: mean, 95% bootstrap CI
      - Wilcoxon two-sided p-value
      - Rank-biserial correlation r_rb (signed: >0 means a > b)
      - Paired Cohen's d_z
      - TOST equivalence p-value (two one-sided t-tests & Wilcoxon tests at |diff| < margin)
      - Non-inferiority p-value (a is not worse than b by more than margin)
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    d_mean, d_lo, d_hi = bootstrap_ci_1d(diff, n_boot=2000, seed=42)
    d_std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = d_std / math.sqrt(n) if n > 1 else 1e-12
    cohen_dz = float(d_mean / d_std) if d_std > 1e-12 else 0.0

    # Non-zero diffs for Wilcoxon and rank-biserial correlation
    nz = diff[np.abs(diff) > 1e-15]
    if len(nz) >= 2:
        w_res = wilcoxon(a, b, zero_method="wilcox")
        p_wilcox = float(w_res.pvalue)
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
        # Handle ties via scipy rankdata
        from scipy.stats import rankdata
        ranks = rankdata(np.abs(nz))
        w_plus = float(ranks[nz > 0].sum())
        w_minus = float(ranks[nz < 0].sum())
        r_rb = (w_plus - w_minus) / (w_plus + w_minus) if (w_plus + w_minus) > 0 else 0.0
    else:
        p_wilcox = 1.0
        r_rb = 0.0

    tost = {}
    for mg in margins:
        # Paired t-TOST: H01: mu <= -mg (test upper), H02: mu >= +mg (test lower)
        df = max(1, n - 1)
        if se > 1e-12:
            t_upper = (d_mean - (-mg)) / se   # want > 0 -> p = 1 - cdf(t_upper)
            t_lower = (d_mean - mg) / se      # want < 0 -> p = cdf(t_lower)
            p_u = float(1.0 - student_t.cdf(t_upper, df))
            p_l = float(student_t.cdf(t_lower, df))
        else:
            p_u = 0.0 if d_mean > -mg else 1.0
            p_l = 0.0 if d_mean < mg else 1.0
        p_tost_t = max(p_u, p_l)
        # Non-inferiority: if higher_is_better (Comp@5), non-inferior means mu > -mg (p_u);
        # if lower_is_better (Suff@5), non-inferior means mu < +mg (p_l).
        p_ni_t = p_u if higher_is_better else p_l

        # Nonparametric Wilcoxon TOST
        try:
            pw_u = float(wilcoxon(diff + mg, alternative="greater").pvalue)
            pw_l = float(wilcoxon(diff - mg, alternative="less").pvalue)
        except Exception:
            pw_u, pw_l = p_u, p_l
        p_tost_w = max(pw_u, pw_l)
        p_ni_w = pw_u if higher_is_better else pw_l

        tost[f"margin_{mg:.3f}"] = {
            "p_tost_t": p_tost_t,
            "p_tost_wilcox": p_tost_w,
            "equivalent_005": bool(p_tost_w < 0.05),
            "p_noninf_t": p_ni_t,
            "p_noninf_wilcox": p_ni_w,
            "noninferior_005": bool(p_ni_w < 0.05),
        }

    return {
        "n": int(n),
        "diff_mean": round(d_mean, 5),
        "diff_ci95": [round(d_lo, 5), round(d_hi, 5)],
        "cohen_dz": round(cohen_dz, 4),
        "rank_biserial_r": round(r_rb, 4),
        "p_wilcox": p_wilcox,
        "tost": tost,
    }


def holm_adjust(raw_p_dict: dict[str, float]) -> dict[str, float]:
    keys = list(raw_p_dict.keys())
    pvals = np.array([raw_p_dict[k] for k in keys], dtype=np.float64)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return {keys[i]: float(adj[i]) for i in range(m)}


# =============================================================================
# 4. LOAD DEPLOYED ECG-18F MODEL & DATA CLEANLY
# =============================================================================

def load_ecg18_holdout():
    df_ecg = pd.read_csv(p1.ECG_CSV)
    wave_cols = [c for c in df_ecg.columns if c not in p1.META_COLS]
    # Exact holdout split from part1_train_cv_xai.json
    p1_json = json.loads((ROOT / "experiments/exp017_round3_final_audit/ecg18/part1_train_cv_xai.json").read_text())
    cols18 = p1_json["outer_18waveform_features"]
    split_info = p1_json["outer_split"]
    tr_s = split_info["train_subjects"]
    va_s = split_info["val_subjects"]
    te_s = split_info["test_subjects"]
    df_tr = df_ecg[df_ecg["subject_id"].isin(tr_s)].reset_index(drop=True)
    df_va = df_ecg[df_ecg["subject_id"].isin(va_s)].reset_index(drop=True)
    df_te = df_ecg[df_ecg["subject_id"].isin(te_s)].reset_index(drop=True)
    fd = p1.fit_transform_18(df_tr, df_va, df_te, cols18)

    # Load deployed checkpoint weights directly from bundle
    arr = np.load(ROOT / "experiments/exp016_round2_clean_datasets/openfhe_a5_eval_bundle/ecg_bundle.npz")
    params_np = (arr["W0"], arr["b0"], arr["W1"], arr["b1"], arr["W2"], arr["b2"])
    pred_fn = lambda X, _p=params_np: np.atleast_1d(p1.forward_np(_p, np.atleast_2d(X).astype(np.float32), act="silu")[-1]).astype(np.float64)
    return fd, pred_fn, df_ecg, wave_cols


# =============================================================================
# MAIN
# =============================================================================

def main():
    t_all = time.time()
    print("=== EXP-019A: MC4 MASK SAMPLING + MC6 FAIR XAI + TOST + GLOBAL ROAR ===", flush=True)

    all_ds = e16.load_all_4_datasets()
    ecg_fd, ecg_pred_fn, df_ecg, wave_cols = load_ecg18_holdout()

    # Unified dataset specs for Part 1 (MC4 Stability across m in {64..1024})
    ds_specs = {}
    for name in ["MIMIC-IV", "UCI Adult", "FICO HELOC"]:
        ds = all_ds[name]
        pred_dp, _ = e16.make_mlp_predict(ds["layers_dp"])
        X_tr, y_tr = ds["X_train"], ds["y_train"]
        X_va, y_va = ds["X_val"], ds["y_val"]
        X_te, y_te = ds["X_test"], ds["y_test"]
        idx_eval, _ = train_test_split(np.arange(len(X_te)), train_size=500, random_state=42, stratify=y_te)
        ds_specs[name] = {
            "X_tr": X_tr, "y_tr": y_tr, "X_va": X_va, "y_va": y_va, "X_te": X_te, "y_te": y_te,
            "X_ev": X_te[idx_eval],
            "baseline": X_tr.mean(axis=0).astype(np.float64),
            "std": np.maximum(X_tr.std(axis=0).astype(np.float64), 1e-3),
            "fnames": ds["feature_names"],
            "d": len(ds["feature_names"]),
            "pred_fn": pred_dp,
        }
    # Add ECG-18f holdout for Part 1 stability
    idx_ecg_ev, _ = train_test_split(
        np.arange(len(ecg_fd["X_test"])), train_size=500, random_state=42, stratify=ecg_fd["y_test"]
    )
    ds_specs["Leipzig ECG"] = {
        "X_tr": ecg_fd["X_train"], "y_tr": ecg_fd["y_train"],
        "X_va": ecg_fd["X_val"], "y_va": ecg_fd["y_val"],
        "X_te": ecg_fd["X_test"], "y_te": ecg_fd["y_test"],
        "X_ev": ecg_fd["X_test"][idx_ecg_ev],
        "baseline": ecg_fd["X_train"].mean(axis=0).astype(np.float64),
        "std": np.maximum(ecg_fd["X_train"].std(axis=0).astype(np.float64), 1e-3),
        "fnames": ecg_fd["feature_names"],
        "d": len(ecg_fd["feature_names"]),
        "pred_fn": ecg_pred_fn,
    }

    # =========================================================================
    # PART 1: MC4 — VARIANCE-REDUCED MASK SAMPLING STUDY
    # =========================================================================
    print("\n--- PART 1: MC4 MASK SAMPLING STUDY (5 strategies + LIME/KS x m in {64..1024}) ---", flush=True)
    m_grid = [64, 128, 256, 512, 1024]
    draw_seeds = [101, 202, 303, 404, 505]  # 5 draws -> 10 pairs per query x 50 queries = 500 pair measurements!
    n_stab = 50

    mc4_results = {}
    for name in ["MIMIC-IV", "Leipzig ECG", "UCI Adult", "FICO HELOC"]:
        t0 = time.time()
        sp = ds_specs[name]
        d = sp["d"]
        X_sub = sp["X_ev"][:n_stab].astype(np.float64)
        base = sp["baseline"]
        std = sp["std"]
        pred_fn = sp["pred_fn"]
        ds_res = {}

        # 5 HSIC masking strategies + KernelSHAP (Linear) + Gaussian LIME + Binary-mask LIME
        all_stab_methods = list(MASK_GENERATORS.keys()) + ["KernelSHAP_Linear", "Gaussian_LIME", "Binary_Mask_LIME"]
        for mname in all_stab_methods:
            ds_res[mname] = {}
            for m in m_grid:
                t_m = time.time()
                # Pre-generate masks/matrices for the 5 draws
                if mname in MASK_GENERATORS:
                    gen = MASK_GENERATORS[mname]
                    S_draws = [gen(d, m, seed=sd + m) for sd in draw_seeds]
                elif mname == "KernelSHAP_Linear":
                    Z_draws = [ks_masks(d, m, seed=sd + m, antithetic=True) for sd in draw_seeds]
                    M_draws = [ks_matrix(zd) for zd in Z_draws]
                elif mname == "Binary_Mask_LIME":
                    S_draws = [gen_mask_balanced_antithetic(d, m, seed=sd + m) for sd in draw_seeds]

                q_rhos, q_taus, q_top5, q_ciw = [], [], [], []
                q_comp5, q_suff5 = [], []
                for qi in range(n_stab):
                    x0 = X_sub[qi]
                    scs = []
                    for di, sd in enumerate(draw_seeds):
                        if mname in MASK_GENERATORS:
                            sc = explain_crypto_hsic_with_mask(x0, pred_fn, base, S_draws[di])
                        elif mname == "KernelSHAP_Linear":
                            sc = explain_ks_linear(x0, pred_fn, base, Z_draws[di], M_draws[di])
                        elif mname == "Gaussian_LIME":
                            sc = e16.explain_lime_equal_budget(x0, pred_fn, std, n_samples=m, rng=np.random.default_rng(sd + qi * 31 + m))
                        elif mname == "Binary_Mask_LIME":
                            sc = explain_binary_mask_lime(x0, pred_fn, base, S_draws[di])
                        scs.append(sc)

                    # Pairwise stability across the 5 draws for this query (query-averaged for clean CIs!)
                    rhos_i, taus_i, t5_i = [], [], []
                    for a_i in range(len(draw_seeds)):
                        for b_i in range(a_i + 1, len(draw_seeds)):
                            rv = spearmanr(scs[a_i], scs[b_i]).statistic
                            tv = kendalltau(scs[a_i], scs[b_i]).statistic
                            if np.isfinite(rv):
                                rhos_i.append(float(rv))
                            if np.isfinite(tv):
                                taus_i.append(float(tv))
                            top_a = set(np.argsort(scs[a_i])[-5:])
                            top_b = set(np.argsort(scs[b_i])[-5:])
                            t5_i.append(len(top_a & top_b) / 5.0 * 100.0)
                    q_rhos.append(float(np.mean(rhos_i)) if rhos_i else 0.0)
                    q_taus.append(float(np.mean(taus_i)) if taus_i else 0.0)
                    q_top5.append(float(np.mean(t5_i)))

                    # Score 95% CI half-width across 5 draws (normalized & raw)
                    sc_mat = np.vstack(scs)  # (5, d)
                    se_feat = sc_mat.std(axis=0, ddof=1) / math.sqrt(len(draw_seeds))
                    ci_hw = 2.776 * se_feat  # t_{0.975, df=4} = 2.776
                    q_ciw.append(float(np.mean(ci_hw)))

                    if m == 512:
                        c5, s5 = e16.eval_comp_suff(x0, scs[0], pred_fn, base, k=5)
                        q_comp5.append(c5)
                        q_suff5.append(s5)

                elapsed_ms = (time.time() - t_m) * 1000.0 / (n_stab * len(draw_seeds))
                rm, rl, rh = bootstrap_ci_1d(q_rhos)
                tm, tl, th = bootstrap_ci_1d(q_taus)
                t5m, t5l, t5h = bootstrap_ci_1d(q_top5)
                entry = {
                    "spearman_mean": round(rm, 4), "spearman_std": round(float(np.std(q_rhos, ddof=1)), 4),
                    "spearman_ci95": [round(rl, 4), round(rh, 4)],
                    "kendall_mean": round(tm, 4), "kendall_std": round(float(np.std(q_taus, ddof=1)), 4),
                    "kendall_ci95": [round(tl, 4), round(th, 4)],
                    "top5_mean_pct": round(t5m, 1), "top5_std_pct": round(float(np.std(q_top5, ddof=1)), 1),
                    "top5_ci95_pct": [round(t5l, 1), round(t5h, 1)],
                    "score_ci95_hw_mean": float(f"{np.mean(q_ciw):.3e}"),
                    "runtime_ms_per_query": round(elapsed_ms, 3),
                }
                if m == 512:
                    entry["comp5_n50"] = round(float(np.mean(q_comp5)), 4)
                    entry["suff5_n50"] = round(float(np.mean(q_suff5)), 4)
                ds_res[mname][str(m)] = entry

        mc4_results[name] = ds_res
        print(f"  [{name}] MC4 done in {time.time()-t0:.1f}s | m=512 Spearman:", flush=True)
        for mname in all_stab_methods:
            e512 = ds_res[mname]["512"]
            print(f"    {mname:25s}: rho={e512['spearman_mean']:.4f} {e512['spearman_ci95']}, tau={e512['kendall_mean']:.4f}, top5={e512['top5_mean_pct']:.1f}%, suff={e512['suff5_n50']:.4f}", flush=True)

    # Identify winning variance-reduced HSIC masking strategy across all 4 datasets at m=512
    vr_candidates = ["Balanced_Antithetic", "Stratified_Coalition", "Balanced_LowDiscrepancy", "KernelSHAP_Paired"]
    avg_rho_512 = {
        c: float(np.mean([mc4_results[ds][c]["512"]["spearman_mean"] for ds in mc4_results]))
        for c in vr_candidates
    }
    best_vr_name = max(avg_rho_512, key=avg_rho_512.get)
    print(f"\n>>> WINNING VARIANCE-REDUCED MASK STRATEGY AT m=512: {best_vr_name} (4-dataset avg rho = {avg_rho_512[best_vr_name]:.4f} vs Random_Bernoulli = {np.mean([mc4_results[ds]['Random_Bernoulli']['512']['spearman_mean'] for ds in mc4_results]):.4f})", flush=True)
    print("    All candidates avg rho@512:", {k: round(v, 4) for k, v in avg_rho_512.items()}, flush=True)

    # =========================================================================
    # PART 2: MC6 — FAIR XAI COMPARISON (7 METHODS) + EFFECT SIZES + TOST
    # =========================================================================
    print("\n--- PART 2: MC6 FAIR XAI COMPARISON (7 METHODS) + EFFECT SIZES + TOST ---", flush=True)
    best_vr_gen = MASK_GENERATORS[best_vr_name]
    fair_methods = [
        "Crypto_HSIC_Bernoulli",
        "Crypto_HSIC_VR",
        "Gaussian_HSIC",
        "Binary_Mask_LIME",
        "Gaussian_LIME",
        "KernelSHAP",
        "Random_Attribution",
    ]

    mc6_results = {}
    raw_p_all = {"comp": {}, "suff": {}}
    raw_p_vr_all = {"comp": {}, "suff": {}}

    # 2A. MIMIC-IV, UCI Adult, FICO HELOC (exact n=500 stratified test queries)
    for name in ["MIMIC-IV", "UCI Adult", "FICO HELOC"]:
        t0 = time.time()
        sp = ds_specs[name]
        d = sp["d"]
        X_ev = sp["X_ev"].astype(np.float64)
        base = sp["baseline"]
        std = sp["std"]
        pred_fn = sp["pred_fn"]

        S_bern = gen_mask_bernoulli(d, 512, seed=42)
        S_vr = best_vr_gen(d, 512, seed=42)
        Z512 = ks_masks(d, 512, seed=42, antithetic=True)
        M512 = ks_matrix(Z512)
        rng = np.random.default_rng(42)

        comp_arr = {m: np.zeros(500) for m in fair_methods}
        suff_arr = {m: np.zeros(500) for m in fair_methods}
        for i in range(500):
            x0 = X_ev[i]
            scs = {
                "Crypto_HSIC_Bernoulli": explain_crypto_hsic_with_mask(x0, pred_fn, base, S_bern),
                "Crypto_HSIC_VR": explain_crypto_hsic_with_mask(x0, pred_fn, base, S_vr),
                "Gaussian_HSIC": e16.explain_gaussian_hsic(x0, pred_fn, m=512, rng=rng),
                "Binary_Mask_LIME": explain_binary_mask_lime(x0, pred_fn, base, S_vr),
                "Gaussian_LIME": e16.explain_lime_equal_budget(x0, pred_fn, std, n_samples=512, rng=rng),
                "KernelSHAP": explain_ks_linear(x0, pred_fn, base, Z512, M512),
                "Random_Attribution": rng.random(d),
            }
            for mname, sc in scs.items():
                c5, s5 = e16.eval_comp_suff(x0, sc, pred_fn, base, k=5)
                comp_arr[mname][i] = c5
                suff_arr[mname][i] = s5

        ds_out = {"n_eval": 500, "unit": "queries", "methods": {}, "paired_vs_hsic_bernoulli": {}, "paired_vs_hsic_vr": {}}
        for mname in fair_methods:
            cm, cl, ch = bootstrap_ci_1d(comp_arr[mname])
            sm, sl, sh = bootstrap_ci_1d(suff_arr[mname])
            ds_out["methods"][mname] = {
                "comp_mean": round(cm, 4), "comp_ci95": [round(cl, 4), round(ch, 4)],
                "suff_mean": round(sm, 4), "suff_ci95": [round(sl, 4), round(sh, 4)],
            }
        for base_m in ["Gaussian_HSIC", "Binary_Mask_LIME", "Gaussian_LIME", "KernelSHAP", "Random_Attribution"]:
            st_c = paired_stats_full(comp_arr["Crypto_HSIC_Bernoulli"], comp_arr[base_m], higher_is_better=True)
            st_s = paired_stats_full(suff_arr["Crypto_HSIC_Bernoulli"], suff_arr[base_m], higher_is_better=False)
            ds_out["paired_vs_hsic_bernoulli"][base_m] = {"comp": st_c, "suff": st_s}
            raw_p_all["comp"][f"{name}__{base_m}"] = st_c["p_wilcox"]
            raw_p_all["suff"][f"{name}__{base_m}"] = st_s["p_wilcox"]

            st_c_vr = paired_stats_full(comp_arr["Crypto_HSIC_VR"], comp_arr[base_m], higher_is_better=True)
            st_s_vr = paired_stats_full(suff_arr["Crypto_HSIC_VR"], suff_arr[base_m], higher_is_better=False)
            ds_out["paired_vs_hsic_vr"][base_m] = {"comp": st_c_vr, "suff": st_s_vr}
            raw_p_vr_all["comp"][f"{name}__{base_m}"] = st_c_vr["p_wilcox"]
            raw_p_vr_all["suff"][f"{name}__{base_m}"] = st_s_vr["p_wilcox"]

        # Also VR vs Bernoulli direct comparison
        ds_out["vr_vs_bernoulli"] = {
            "comp": paired_stats_full(comp_arr["Crypto_HSIC_VR"], comp_arr["Crypto_HSIC_Bernoulli"], higher_is_better=True),
            "suff": paired_stats_full(suff_arr["Crypto_HSIC_VR"], suff_arr["Crypto_HSIC_Bernoulli"], higher_is_better=False),
        }
        mc6_results[name] = ds_out
        print(f"  [{name}] MC6 done in {time.time()-t0:.1f}s", flush=True)
        for mname in fair_methods:
            mv = ds_out["methods"][mname]
            print(f"    {mname:22s}: Comp@5={mv['comp_mean']:.4f} {mv['comp_ci95']} | Suff@5={mv['suff_mean']:.4f} {mv['suff_ci95']}", flush=True)

    # 2B. Leipzig ECG (39 patients, 585 beats across 5 subject-disjoint folds; patient-level paired tests!)
    t_ecg = time.time()
    folds5 = p1.make_stratified_subject_folds(df_ecg, n_folds=5)
    S_bern_ecg = gen_mask_bernoulli(18, 512, seed=42)
    S_vr_ecg = best_vr_gen(18, 512, seed=42)
    Z_ecg = ks_masks(18, 512, seed=42, antithetic=True)
    M_ecg = ks_matrix(Z_ecg)

    pat_comp = {m: {} for m in fair_methods}
    pat_suff = {m: {} for m in fair_methods}
    for f in range(5):
        te_s = folds5[f]
        va_s = folds5[(f + 1) % 5]
        tr_s = [s for k in range(5) if k not in (f, (f + 1) % 5) for s in folds5[k]]
        df_f_tr = df_ecg[df_ecg["subject_id"].isin(tr_s)].reset_index(drop=True)
        df_f_va = df_ecg[df_ecg["subject_id"].isin(va_s)].reset_index(drop=True)
        df_f_te = df_ecg[df_ecg["subject_id"].isin(te_s)].reset_index(drop=True)
        f_cols18 = p1.select_top18_waveform(df_f_tr, wave_cols, seed=42 + f)
        fd = p1.fit_transform_18(df_f_tr, df_f_va, df_f_te, f_cols18)
        r_dp = p1.train_mlp_18(fd, act="silu", noise_mult=1.15, seed=42 + f, epochs=18, batch_size=512, lr=3.5e-3, use_proj=True)
        p_dp = r_dp["params_np"]
        xb = fd["X_train"].mean(axis=0).astype(np.float64)
        xstd = np.maximum(fd["X_train"].std(axis=0).astype(np.float64), 1e-3)
        pred_fn = lambda X, _p=p_dp: np.atleast_1d(p1.forward_np(_p, np.atleast_2d(X).astype(np.float32), act="silu")[-1]).astype(np.float64)

        for sid in sorted(te_s):
            s_mask = np.where(fd["subj_test"] == sid)[0]
            rng_s = np.random.default_rng(1000 + int(sid))
            ys = fd["y_test"][s_mask]
            if len(np.unique(ys)) == 2 and (ys == 0).sum() >= 3 and (ys == 1).sum() >= 3:
                i0, i1 = s_mask[ys == 0], s_mask[ys == 1]
                n0 = min(len(i0), max(3, int(round(15 * len(i0) / len(s_mask)))))
                n1 = min(len(i1), 15 - n0)
                pick = np.concatenate([rng_s.choice(i0, n0, replace=False), rng_s.choice(i1, n1, replace=False)])
            else:
                pick = rng_s.choice(s_mask, size=min(15, len(s_mask)), replace=False)

            c_acc = {m: [] for m in fair_methods}
            s_acc = {m: [] for m in fair_methods}
            for bi, idx_b in enumerate(pick):
                x0 = fd["X_test"][idx_b].astype(np.float64)
                rng_b = np.random.default_rng(2000 + int(sid) * 37 + bi)
                scs = {
                    "Crypto_HSIC_Bernoulli": explain_crypto_hsic_with_mask(x0, pred_fn, xb, S_bern_ecg),
                    "Crypto_HSIC_VR": explain_crypto_hsic_with_mask(x0, pred_fn, xb, S_vr_ecg),
                    "Gaussian_HSIC": e16.explain_gaussian_hsic(x0, pred_fn, m=512, rng=rng_b),
                    "Binary_Mask_LIME": explain_binary_mask_lime(x0, pred_fn, xb, S_vr_ecg),
                    "Gaussian_LIME": e16.explain_lime_equal_budget(x0, pred_fn, xstd, n_samples=512, rng=rng_b),
                    "KernelSHAP": explain_ks_linear(x0, pred_fn, xb, Z_ecg, M_ecg),
                    "Random_Attribution": rng_b.random(18),
                }
                for mname, sc in scs.items():
                    c5, s5 = e16.eval_comp_suff(x0, sc, pred_fn, xb, k=5)
                    c_acc[mname].append(c5)
                    s_acc[mname].append(s5)
            for mname in fair_methods:
                pat_comp[mname][int(sid)] = float(np.mean(c_acc[mname]))
                pat_suff[mname][int(sid)] = float(np.mean(s_acc[mname]))

    sids = sorted(pat_comp["Crypto_HSIC_Bernoulli"].keys())
    ecg_out = {"n_eval": len(sids), "n_beats": len(sids) * 15, "unit": "patients", "methods": {}, "paired_vs_hsic_bernoulli": {}, "paired_vs_hsic_vr": {}}
    for mname in fair_methods:
        ca = np.array([pat_comp[mname][s] for s in sids])
        sa = np.array([pat_suff[mname][s] for s in sids])
        cm, cl, ch = bootstrap_ci_1d(ca)
        sm, sl, sh = bootstrap_ci_1d(sa)
        ecg_out["methods"][mname] = {
            "comp_mean": round(cm, 4), "comp_ci95": [round(cl, 4), round(ch, 4)],
            "suff_mean": round(sm, 4), "suff_ci95": [round(sl, 4), round(sh, 4)],
        }
    ca_b = np.array([pat_comp["Crypto_HSIC_Bernoulli"][s] for s in sids])
    sa_b = np.array([pat_suff["Crypto_HSIC_Bernoulli"][s] for s in sids])
    ca_v = np.array([pat_comp["Crypto_HSIC_VR"][s] for s in sids])
    sa_v = np.array([pat_suff["Crypto_HSIC_VR"][s] for s in sids])
    for base_m in ["Gaussian_HSIC", "Binary_Mask_LIME", "Gaussian_LIME", "KernelSHAP", "Random_Attribution"]:
        cb = np.array([pat_comp[base_m][s] for s in sids])
        sb = np.array([pat_suff[base_m][s] for s in sids])
        st_c = paired_stats_full(ca_b, cb, higher_is_better=True)
        st_s = paired_stats_full(sa_b, sb, higher_is_better=False)
        ecg_out["paired_vs_hsic_bernoulli"][base_m] = {"comp": st_c, "suff": st_s}
        raw_p_all["comp"][f"Leipzig ECG__{base_m}"] = st_c["p_wilcox"]
        raw_p_all["suff"][f"Leipzig ECG__{base_m}"] = st_s["p_wilcox"]

        st_c_vr = paired_stats_full(ca_v, cb, higher_is_better=True)
        st_s_vr = paired_stats_full(sa_v, sb, higher_is_better=False)
        ecg_out["paired_vs_hsic_vr"][base_m] = {"comp": st_c_vr, "suff": st_s_vr}
        raw_p_vr_all["comp"][f"Leipzig ECG__{base_m}"] = st_c_vr["p_wilcox"]
        raw_p_vr_all["suff"][f"Leipzig ECG__{base_m}"] = st_s_vr["p_wilcox"]

    ecg_out["vr_vs_bernoulli"] = {
        "comp": paired_stats_full(ca_v, ca_b, higher_is_better=True),
        "suff": paired_stats_full(sa_v, sa_b, higher_is_better=False),
    }
    mc6_results["Leipzig ECG"] = ecg_out
    print(f"  [Leipzig ECG 39 patients] MC6 done in {time.time()-t_ecg:.1f}s", flush=True)
    for mname in fair_methods:
        mv = ecg_out["methods"][mname]
        print(f"    {mname:22s}: Comp@5={mv['comp_mean']:.4f} {mv['comp_ci95']} | Suff@5={mv['suff_mean']:.4f} {mv['suff_ci95']}", flush=True)

    holm_bern = {"comp": holm_adjust(raw_p_all["comp"]), "suff": holm_adjust(raw_p_all["suff"])}
    holm_vr = {"comp": holm_adjust(raw_p_vr_all["comp"]), "suff": holm_adjust(raw_p_vr_all["suff"])}

    # Incremental checkpoint after Part 1 + Part 2
    out_path = OUT_DIR / "exp019a_mask_sampling_and_fair_xai.json"
    out_path.write_text(json.dumps({
        "best_vr_mask_strategy": best_vr_name,
        "vr_candidates_avg_rho_512": {k: round(v, 4) for k, v in avg_rho_512.items()},
        "mc4_mask_sampling_stability": mc4_results,
        "mc6_fair_xai_comparison": mc6_results,
        "mc6_holm_20tests_vs_bernoulli": holm_bern,
        "mc6_holm_20tests_vs_vr": holm_vr,
    }, indent=2))
    print(f"  [Checkpoint] Saved Part 1+2 to {out_path}", flush=True)

    # =========================================================================
    # PART 3: LEAK-FREE VAL->TEST GLOBAL FEATURE-REMOVAL & RETRAINING (GLOBAL ROAR)
    # =========================================================================
    print("\n--- PART 3: GLOBAL FEATURE-REMOVAL & RETRAINING (VAL->TEST, ALL METHODS INCL. KERNELSHAP & BINARY LIME) ---", flush=True)
    roar_results = {}
    roar_methods = ["Crypto_HSIC_Bernoulli", "Crypto_HSIC_VR", "KernelSHAP", "Binary_Mask_LIME", "Gaussian_LIME"]

    for name in ["MIMIC-IV", "Leipzig ECG", "UCI Adult", "FICO HELOC"]:
        t0 = time.time()
        sp = ds_specs[name]
        d = sp["d"]
        X_tr, y_tr = sp["X_tr"], sp["y_tr"]
        X_va, y_va = sp["X_va"], sp["y_va"]
        X_te, y_te = sp["X_te"], sp["y_te"]
        base, std, pred_fn, fnames = sp["baseline"], sp["std"], sp["pred_fn"], sp["fnames"]

        n_val_r = min(500, len(X_va))
        if len(X_va) > n_val_r:
            idx_vr, _ = train_test_split(np.arange(len(X_va)), train_size=n_val_r, random_state=42, stratify=y_va)
        else:
            idx_vr = np.arange(len(X_va))
        X_va_r = X_va[idx_vr].astype(np.float64)

        S_bern = gen_mask_bernoulli(d, 512, seed=42)
        S_vr = best_vr_gen(d, 512, seed=42)
        Z512 = ks_masks(d, 512, seed=42, antithetic=True)
        M512 = ks_matrix(Z512)
        rng_v = np.random.default_rng(123)

        val_imp = {m: np.zeros(d, dtype=np.float64) for m in roar_methods}
        for i in range(len(X_va_r)):
            x0 = X_va_r[i]
            val_imp["Crypto_HSIC_Bernoulli"] += explain_crypto_hsic_with_mask(x0, pred_fn, base, S_bern)
            val_imp["Crypto_HSIC_VR"] += explain_crypto_hsic_with_mask(x0, pred_fn, base, S_vr)
            val_imp["KernelSHAP"] += explain_ks_linear(x0, pred_fn, base, Z512, M512)
            val_imp["Binary_Mask_LIME"] += explain_binary_mask_lime(x0, pred_fn, base, S_vr)
            val_imp["Gaussian_LIME"] += e16.explain_lime_equal_budget(x0, pred_fn, std, n_samples=512, rng=rng_v)

        top5 = {m: [int(j) for j in np.argsort(val_imp[m])[::-1][:5]] for m in roar_methods}

        # Retrain 5 seeds on train (subsampled to 20k for speed on large datasets) and evaluate on held-out test
        if len(X_tr) > 20000:
            sub_idx, _ = train_test_split(np.arange(len(X_tr)), train_size=20000, random_state=42, stratify=y_tr)
            X_rtr, y_rtr = X_tr[sub_idx], y_tr[sub_idx]
        else:
            X_rtr, y_rtr = X_tr, y_tr

        hidden = (32, 16) if name == "Leipzig ECG" else (48, 24)
        base_aucs = []
        for sd in [42, 43, 44, 45, 46]:
            clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", batch_size=512, max_iter=35, random_state=sd)
            clf.fit(X_rtr, y_rtr)
            base_aucs.append(float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])))

        drops_out, cache = {}, {}
        for m in roar_methods:
            key = tuple(sorted(top5[m]))
            if key not in cache:
                keep = [j for j in range(d) if j not in top5[m]]
                ds5 = []
                for si, sd in enumerate([42, 43, 44, 45, 46]):
                    clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", batch_size=512, max_iter=35, random_state=sd)
                    clf.fit(X_rtr[:, keep], y_rtr)
                    ds5.append(base_aucs[si] - float(roc_auc_score(y_te, clf.predict_proba(X_te[:, keep])[:, 1])))
                cache[key] = {"mean": round(float(np.mean(ds5)), 4), "std": round(float(np.std(ds5, ddof=1)), 4)}
            drops_out[m] = cache[key]

        rand_d = []
        rng_r = np.random.default_rng(777)
        for si, sd in enumerate([42, 43, 44, 45, 46]):
            rem = list(rng_r.choice(d, size=5, replace=False))
            keep = [j for j in range(d) if j not in rem]
            clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", batch_size=512, max_iter=35, random_state=sd)
            clf.fit(X_rtr[:, keep], y_rtr)
            rand_d.append(base_aucs[si] - float(roc_auc_score(y_te, clf.predict_proba(X_te[:, keep])[:, 1])))
        drops_out["Random_5"] = {"mean": round(float(np.mean(rand_d)), 4), "std": round(float(np.std(rand_d, ddof=1)), 4)}

        roar_results[name] = {
            "n_val_selected": int(len(X_va_r)),
            "base_auroc_mean": round(float(np.mean(base_aucs)), 4),
            "top5_names": {m: [fnames[j] for j in idx] for m, idx in top5.items()},
            "drops": drops_out,
        }
        print(f"  [{name}] Global ROAR done in {time.time()-t0:.1f}s | {drops_out}", flush=True)

    out = {
        "best_vr_mask_strategy": best_vr_name,
        "vr_candidates_avg_rho_512": {k: round(v, 4) for k, v in avg_rho_512.items()},
        "mc4_mask_sampling_stability": mc4_results,
        "mc6_fair_xai_comparison": mc6_results,
        "mc6_holm_20tests_vs_bernoulli": holm_bern,
        "mc6_holm_20tests_vs_vr": holm_vr,
        "mc6_global_roar_val_to_test": roar_results,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    out_path = OUT_DIR / "exp019a_mask_sampling_and_fair_xai.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== EXP-019A COMPLETE in {out['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
