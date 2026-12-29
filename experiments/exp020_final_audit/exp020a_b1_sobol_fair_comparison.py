#!/usr/bin/env python3
"""
EXP-020A (Part B1 — Mandatory Audit):
Fair Mask-Sampling & Reference-Fidelity Comparison on all 4 deployed DP-SGD models:
  1. Checks pure scrambled Sobol (NO antithetic) vs Sobol_Antithetic vs Random_Bernoulli vs KernelSHAP_Paired.
  2. Tests ALL THREE explainers (Crypto-HSIC, Binary-Mask LIME, KernelSHAP) under the SAME mask families.
  3. Measures BOTH pairwise rank stability (5 draws) AND reference fidelity vs high-budget ground truth (m_ref = 32,768)
     for m in {64, 128, 256, 512, 1024} on n=50 stratified queries per dataset.
  4. Audits exact column collisions (identical or exact-complement feature columns) at m=64..1024 and verifies
     scipy.stats.qmc.Sobol(scramble=True) binarization behavior across seeds.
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
from scipy.special import gammaln
from scipy.stats import kendalltau, qmc, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp020_final_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/exp018_round5_kernelshap_audit"))
sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))
sys.path.insert(0, str(ROOT / "experiments/exp017_round3_final_audit"))

from ks_matrix import ks_masks, ks_matrix
import exp016c_full_plaintext_audit as e16
import exp017a_part1_ecg18_train_cv_xai as p1


# =============================================================================
# 1. MASK GENERATORS
# =============================================================================

def gen_bernoulli(d: int, m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    S = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    return S


def gen_sobol_pure(d: int, m: int, seed: int) -> np.ndarray:
    """Pure scrambled Sobol binarized at >= 0.5 (NO antithetic pairing). S[0]=1, S[1]=0."""
    pow2 = 1
    while pow2 < m:
        pow2 *= 2
    pts = qmc.Sobol(d=d, scramble=True, seed=seed).random(n=pow2)[:m]
    S = (pts >= 0.5).astype(np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    return S


def gen_sobol_antithetic(d: int, m: int, seed: int) -> np.ndarray:
    """Scrambled Sobol (m/2-1 points) + exact antithetic complements. S[0]=1, S[1]=0."""
    n_pairs = (m - 2) // 2
    pow2 = 1
    while pow2 < max(1, n_pairs):
        pow2 *= 2
    pts = qmc.Sobol(d=d, scramble=True, seed=seed).random(n=pow2)[:n_pairs]
    half = (pts >= 0.5).astype(np.float64)
    S = np.zeros((m, d), dtype=np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    S[2 : 2 + 2 * n_pairs : 2] = half
    S[3 : 2 + 2 * n_pairs : 2] = 1.0 - half
    return S


def gen_ks_paired(d: int, m: int, seed: int) -> np.ndarray:
    return ks_masks(d, m, seed=seed, antithetic=True)


# =============================================================================
# 2. EXPLAINERS (HSIC, BINARY-MASK LIME, KERNELSHAP ON ARBITRARY BINARY MASKS)
# =============================================================================

def hsic_qff(S01: np.ndarray, p: np.ndarray, sp: float = 0.40, d_qff: int = 4) -> np.ndarray:
    m = len(p)
    c_x = math.exp(-2.0)
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    xi, w_gh = np.polynomial.hermite.hermgauss(d_qff)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / sp
    a_j = w_gh[pos] / math.sqrt(math.pi)
    scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    sc = np.zeros(S01.shape[1], dtype=np.float64)
    for om, aj in zip(omegas, a_j):
        c_p = S_bar.T @ np.cos(om * p)
        s_p = S_bar.T @ np.sin(om * p)
        sc += 2.0 * float(aj) * (c_p ** 2 + s_p ** 2)
    return scale * sc


def binary_lime_scores(S01: np.ndarray, p: np.ndarray) -> np.ndarray:
    d = S01.shape[1]
    dist = np.sqrt(np.sum((1.0 - S01) ** 2, axis=1))
    kw = 0.75 * math.sqrt(d)
    w = np.exp(-(dist ** 2) / (kw ** 2))
    reg = Ridge(alpha=1.0, fit_intercept=True)
    reg.fit(S01, p, sample_weight=w)
    return np.abs(reg.coef_)


def ks_matrix_shapley_weighted(Z: np.ndarray, lam: float = 1e-6) -> np.ndarray:
    """
    Efficiency-constrained Shapley-kernel WLS matrix M(Z) for an arbitrary binary mask Z (with Z[0]=1, Z[1]=0).
    Uses exact Shapley weights w(k) proportional to 1 / (C(d, k) * k * (d - k)) for 1 <= k <= d - 1.
    """
    m, d = Z.shape
    Z_sub = Z[2:, :]
    ks = np.round(Z_sub.sum(axis=1)).astype(int)
    valid = (ks >= 1) & (ks <= d - 1)
    log_w = np.full(len(ks), -1e9, dtype=np.float64)
    for i in range(len(ks)):
        k = int(ks[i])
        if 1 <= k <= d - 1:
            log_comb = gammaln(d + 1) - gammaln(k + 1) - gammaln(d - k + 1)
            log_w[i] = -(log_comb + math.log(k) + math.log(d - k))
    if np.any(valid):
        log_w[valid] -= np.max(log_w[valid])
        w = np.where(valid, np.exp(np.clip(log_w, -60, 0)), 0.0)
    else:
        w = np.ones(len(ks), dtype=np.float64)
    # Normalize mean weight to 1 for stable regularization
    if w.sum() > 0:
        w = w * (len(w) / w.sum())
    Zw = Z_sub * w[:, None]
    A = Z_sub.T @ Zw + lam * np.eye(d, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    B = A_inv @ Zw.T  # (d, m - 2)
    ones_d = np.ones(d, dtype=np.float64)
    u = A_inv @ ones_d
    denom = float(ones_d @ u)
    P = np.eye(d, dtype=np.float64) - np.outer(u, ones_d) / denom
    PB = P @ B
    M = np.zeros((d, m), dtype=np.float64)
    M[:, 2:] = PB
    M[:, 0] = u / denom
    M[:, 1] = -(u / denom) - PB.sum(axis=1)
    return M


# =============================================================================
# 3. COLUMN COLLISION & SCIPY SOBOL SCRAMBLE AUDIT
# =============================================================================

def audit_sobol_properties():
    out = {"collisions": {}, "scramble_bitflip_check": {}}
    for d in [18, 23, 41, 42]:
        out["collisions"][str(d)] = {}
        for m in [64, 128, 256, 512, 1024]:
            for name, gen in [("Sobol", gen_sobol_pure), ("Sobol_Antithetic", gen_sobol_antithetic)]:
                coll_counts = []
                for sd in [101, 202, 303, 404, 505]:
                    S = gen(d, m, sd)
                    S_sub = S[2:, :]  # exclude constant rows S[0]=1, S[1]=0
                    n_coll = 0
                    for i in range(d):
                        for j in range(i + 1, d):
                            if np.array_equal(S_sub[:, i], S_sub[:, j]) or np.array_equal(S_sub[:, i], 1.0 - S_sub[:, j]):
                                n_coll += 1
                    coll_counts.append(n_coll)
                out["collisions"][str(d)][f"{name}_m{m}"] = {
                    "min": int(min(coll_counts)),
                    "max": int(max(coll_counts)),
                    "mean": round(float(np.mean(coll_counts)), 2),
                }
        # Verify whether binarized Sobol across two seeds differs purely by column complement flips
        S1 = (qmc.Sobol(d=d, scramble=True, seed=101).random(512) >= 0.5).astype(int)
        S2 = (qmc.Sobol(d=d, scramble=True, seed=202).random(512) >= 0.5).astype(int)
        exact_or_comp = sum(
            int(np.array_equal(S1[:, j], S2[:, j]) or np.array_equal(S1[:, j], 1 - S2[:, j]))
            for j in range(d)
        )
        # Also verify whether S1 differs from unscrambled Sobol purely by column flips
        S0 = (qmc.Sobol(d=d, scramble=False).random(512) >= 0.5).astype(int)
        exact_or_comp_unscr = sum(
            int(np.array_equal(S1[:, j], S0[:, j]) or np.array_equal(S1[:, j], 1 - S0[:, j]))
            for j in range(d)
        )
        out["scramble_bitflip_check"][str(d)] = {
            "seed101_vs_seed202_exact_or_comp_cols": f"{exact_or_comp}/{d}",
            "seed101_vs_unscrambled_exact_or_comp_cols": f"{exact_or_comp_unscr}/{d}",
        }
    return out


# =============================================================================
# 4. LOAD DEPLOYED MODELS & RUN FULL B1 BENCHMARK
# =============================================================================

def load_4_models_and_queries(n_queries: int = 50):
    all_ds = e16.load_all_4_datasets()
    bundle_dir = ROOT / "experiments/exp019_major_revision/openfhe_v3_eval_bundle"
    specs = {}
    map_b = [
        ("MIMIC-IV", "mimic"),
        ("Leipzig ECG", "ecg"),
        ("UCI Adult", "adult"),
        ("FICO HELOC", "heloc"),
    ]
    for ds_name, bkey in map_b:
        arr = np.load(bundle_dir / f"{bkey}_bundle.npz")
        W0, b0 = arr["W0"].astype(np.float64), arr["b0"].astype(np.float64)
        W1, b1 = arr["W1"].astype(np.float64), arr["b1"].astype(np.float64)
        W2, b2 = arr["W2"].astype(np.float64), arr["b2"].astype(np.float64)
        base = arr["baseline"].astype(np.float64)
        X_ev = arr["X_eval"][:n_queries].astype(np.float64)
        d = int(W0.shape[1])

        def make_pred(w0, bb0, w1, bb1, w2, bb2):
            def pred(X):
                X2 = np.atleast_2d(X).astype(np.float64)
                h1 = X2 @ w0.T + bb0
                h1 = h1 / (1.0 + np.exp(-np.clip(h1, -50.0, 50.0)))
                h2 = h1 @ w1.T + bb1
                h2 = h2 / (1.0 + np.exp(-np.clip(h2, -50.0, 50.0)))
                lg = (h2 @ w2.T + bb2).squeeze(-1)
                return np.atleast_1d(1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0))))
            return pred

        specs[ds_name] = {
            "d": d,
            "baseline": base,
            "X_eval": X_ev,
            "pred_fn": make_pred(W0, b0, W1, b1, W2, b2),
        }
    return specs


def eval_stability_and_ref(scores_by_draw: list[np.ndarray], ref_scores: np.ndarray):
    """scores_by_draw: list of n_draws arrays each shape (n_q, d). ref_scores: (n_q, d)."""
    n_draws = len(scores_by_draw)
    n_q = ref_scores.shape[0]
    pair_rhos, pair_taus, pair_t5 = [], [], []
    ref_rhos, ref_t5 = [], []

    for q in range(n_q):
        q_pair_r, q_pair_t, q_pair_t5 = [], [], []
        for a in range(n_draws):
            sa = scores_by_draw[a][q]
            rv_ref = spearmanr(sa, ref_scores[q]).statistic
            if np.isfinite(rv_ref):
                ref_rhos.append(float(rv_ref))
            t5_ref = len(set(np.argsort(sa)[-5:]) & set(np.argsort(ref_scores[q])[-5:])) / 5.0 * 100.0
            ref_t5.append(t5_ref)
            for b in range(a + 1, n_draws):
                sb = scores_by_draw[b][q]
                rv = spearmanr(sa, sb).statistic
                tv = kendalltau(sa, sb).statistic
                if np.isfinite(rv):
                    q_pair_r.append(float(rv))
                if np.isfinite(tv):
                    q_pair_t.append(float(tv))
                q_pair_t5.append(len(set(np.argsort(sa)[-5:]) & set(np.argsort(sb)[-5:])) / 5.0 * 100.0)
        if q_pair_r:
            pair_rhos.append(float(np.mean(q_pair_r)))
        if q_pair_t:
            pair_taus.append(float(np.mean(q_pair_t)))
        if q_pair_t5:
            pair_t5.append(float(np.mean(q_pair_t5)))

    # Bootstrap CI across queries for stability
    rng = np.random.default_rng(42)
    pr_arr = np.array(pair_rhos)
    idx = rng.integers(0, len(pr_arr), size=(1000, len(pr_arr)))
    b_means = pr_arr[idx].mean(axis=1)
    return {
        "stab_rho": round(float(np.mean(pair_rhos)), 4),
        "stab_rho_ci95": [round(float(np.percentile(b_means, 2.5)), 4), round(float(np.percentile(b_means, 97.5)), 4)],
        "stab_tau": round(float(np.mean(pair_taus)), 4),
        "stab_top5_pct": round(float(np.mean(pair_t5)), 1),
        "ref_rho": round(float(np.mean(ref_rhos)), 4),
        "ref_top5_pct": round(float(np.mean(ref_t5)), 1),
    }


def main():
    t0 = time.time()
    print("=== EXP-020A: B1 FAIR MASK-SAMPLING & REFERENCE FIDELITY AUDIT ===", flush=True)

    sobol_audit = audit_sobol_properties()
    print("\n--- Sobol Scramble & Column Collision Audit ---")
    print("Scramble bitflip check:", json.dumps(sobol_audit["scramble_bitflip_check"]))
    for d in ["18", "23", "41", "42"]:
        row = {k: sobol_audit["collisions"][d][k]["max"] for k in sobol_audit["collisions"][d]}
        print(f"  d={d}: max collisions -> {row}")

    specs = load_4_models_and_queries(n_queries=50)
    seeds = [101, 202, 303, 404, 505]
    m_list = [64, 128, 256, 512, 1024]
    m_ref = 32768  # 2^15 high-budget reference

    results = {
        "sobol_properties_audit": sobol_audit,
        "m_ref": m_ref,
        "n_queries": 50,
        "n_draws": len(seeds),
        "datasets": {},
    }

    for ds_name, sp in specs.items():
        t_ds = time.time()
        d = sp["d"]
        base = sp["baseline"]
        X_ev = sp["X_eval"]
        pred_fn = sp["pred_fn"]
        n_q = len(X_ev)

        # Compute high-budget reference scores (m_ref = 32,768) for each explainer
        S_ref_bern = gen_bernoulli(d, m_ref, seed=9999)
        Z_ref_ks = gen_ks_paired(d, m_ref, seed=9999)
        M_ref_ks = ks_matrix(Z_ref_ks)

        ref_hsic = np.zeros((n_q, d))
        ref_blime = np.zeros((n_q, d))
        ref_ks = np.zeros((n_q, d))
        for q in range(n_q):
            x0 = X_ev[q]
            p_b = pred_fn(S_ref_bern * x0[None, :] + (1.0 - S_ref_bern) * base[None, :])
            ref_hsic[q] = hsic_qff(S_ref_bern, p_b)
            ref_blime[q] = binary_lime_scores(S_ref_bern, p_b)
            p_k = pred_fn(Z_ref_ks * x0[None, :] + (1.0 - Z_ref_ks) * base[None, :])
            ref_ks[q] = np.abs(M_ref_ks @ p_k)

        ds_res = {"hsic_by_m": {}, "fair_m512_all_explainers": {}}

        # 1. Sweep m in {64, 128, 256, 512, 1024} for HSIC across Bernoulli, Sobol, Sobol_Antithetic
        for m in m_list:
            ds_res["hsic_by_m"][str(m)] = {}
            for mtype, gen in [
                ("Random_Bernoulli", gen_bernoulli),
                ("Sobol", gen_sobol_pure),
                ("Sobol_Antithetic", gen_sobol_antithetic),
            ]:
                draws = []
                for sd in seeds:
                    S = gen(d, m, sd)
                    arr = np.zeros((n_q, d))
                    for q in range(n_q):
                        p = pred_fn(S * X_ev[q][None, :] + (1.0 - S) * base[None, :])
                        arr[q] = hsic_qff(S, p)
                    draws.append(arr)
                ds_res["hsic_by_m"][str(m)][mtype] = eval_stability_and_ref(draws, ref_hsic)

        # 2. Fair m=512 comparison: ALL 3 explainers x ALL 4 mask types!
        m = 512
        mask_gens = {
            "Random_Bernoulli": gen_bernoulli,
            "Sobol": gen_sobol_pure,
            "Sobol_Antithetic": gen_sobol_antithetic,
            "KernelSHAP_Paired": gen_ks_paired,
        }
        for mtype, gen in mask_gens.items():
            hsic_d, blime_d, ks_unw_d, ks_shp_d = [], [], [], []
            for sd in seeds:
                S = gen(d, m, sd)
                M_unw = ks_matrix(S)  # unweighted WLS (exact KS when S=KernelSHAP_Paired; Banzhaf/OLS on uniform)
                M_shp = M_unw if mtype == "KernelSHAP_Paired" else ks_matrix_shapley_weighted(S)
                a_h = np.zeros((n_q, d))
                a_l = np.zeros((n_q, d))
                a_ku = np.zeros((n_q, d))
                a_ks = np.zeros((n_q, d))
                for q in range(n_q):
                    p = pred_fn(S * X_ev[q][None, :] + (1.0 - S) * base[None, :])
                    a_h[q] = hsic_qff(S, p)
                    a_l[q] = binary_lime_scores(S, p)
                    a_ku[q] = np.abs(M_unw @ p)
                    a_ks[q] = np.abs(M_shp @ p)
                hsic_d.append(a_h)
                blime_d.append(a_l)
                ks_unw_d.append(a_ku)
                ks_shp_d.append(a_ks)

            ds_res["fair_m512_all_explainers"][mtype] = {
                "Crypto_HSIC": eval_stability_and_ref(hsic_d, ref_hsic),
                "Binary_Mask_LIME": eval_stability_and_ref(blime_d, ref_blime),
                "KernelSHAP_ShapleyW": eval_stability_and_ref(ks_shp_d, ref_ks),
                "KernelSHAP_OLS": eval_stability_and_ref(ks_unw_d, ref_ks),
            }

        results["datasets"][ds_name] = ds_res
        print(f"\n[{ds_name}] done in {time.time() - t_ds:.1f}s:")
        print("  HSIC m-sweep (stab_rho / ref_rho / ref_top5%):")
        for m in m_list:
            b = ds_res["hsic_by_m"][str(m)]["Random_Bernoulli"]
            s = ds_res["hsic_by_m"][str(m)]["Sobol"]
            sa = ds_res["hsic_by_m"][str(m)]["Sobol_Antithetic"]
            print(
                f"    m={m:4d} | Bern: {b['stab_rho']:.3f}/{b['ref_rho']:.3f}/{b['ref_top5_pct']:4.1f}% "
                f"| Sobol: {s['stab_rho']:.3f}/{s['ref_rho']:.3f}/{s['ref_top5_pct']:4.1f}% "
                f"| Sobol+Anti: {sa['stab_rho']:.3f}/{sa['ref_rho']:.3f}/{sa['ref_top5_pct']:4.1f}%"
            )
        print("  Fair m=512 across explainers (stab_rho / ref_rho / ref_top5%):")
        for mtype in mask_gens:
            f = ds_res["fair_m512_all_explainers"][mtype]
            print(
                f"    {mtype:18s} | HSIC: {f['Crypto_HSIC']['stab_rho']:.3f}/{f['Crypto_HSIC']['ref_rho']:.3f}/{f['Crypto_HSIC']['ref_top5_pct']:4.1f}% "
                f"| BLIME: {f['Binary_Mask_LIME']['stab_rho']:.3f}/{f['Binary_Mask_LIME']['ref_rho']:.3f}/{f['Binary_Mask_LIME']['ref_top5_pct']:4.1f}% "
                f"| KS(ShapW): {f['KernelSHAP_ShapleyW']['stab_rho']:.3f}/{f['KernelSHAP_ShapleyW']['ref_rho']:.3f}/{f['KernelSHAP_ShapleyW']['ref_top5_pct']:4.1f}%"
            )

    results["elapsed_s"] = round(time.time() - t0, 1)
    out_path = OUT_DIR / "exp020a_b1_sobol_fair_comparison.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n=== EXP-020A SAVED to {out_path} in {results['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
