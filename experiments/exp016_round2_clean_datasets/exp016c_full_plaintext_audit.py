#!/usr/bin/env python3
"""
EXP-016C: Complete Round-2 Plaintext Audit Suite Across ALL 4 Clean Datasets:
  1. MIMIC-IV v2.2 (official PhysioNet, adult first ICU stay >=24h, alive@24h, [intime, intime+24h], 39,521 unique patients)
  2. Leipzig Heart Center ECG v1.0.0 (all 39 patients, 113,846 beats, strict subject_id-disjoint split & train-only feature selection)
  3. UCI Adult Census (45,222 records, 41 features)
  4. FICO HELOC (9,871 records, 23 features)

Addresses Round-2 Audit items A1-A4, A6, A7, B1-B8 and Layout items 3.2, 4.1, 4.2:
  - Uses unified {0,1} mask S (sigma_x = 0.5, c_x = exp(-2)), ALL d features masked.
  - Equal 512-evaluation XAI Faithfulness (n=500 stratified, Comp@5 & Suff@5, 95% bootstrap CI, Holm-Bonferroni P_Holm).
  - 5-seed ROAR Top-5 + exact CH/KS overlap.
  - Rank stability sweep m in {32, 64, 128, 256, 512, 1024} (n=50, 3 independent mask draws).
  - QFF quadrature (D=4/8, sigma_p=0.40/0.80) & public baseline x_base=0 ablation (n=200, all d masked -> fixes B7).
  - Multi-seed MIA (10 independent 400/400 subsampling seeds with mean +/- std & 95% CI, Non-DP vs DP-SGD -> fixes A7).
  - Fair Attribute Inversion (n=500, same LR/RF attackers; strict subject_id-disjoint GroupKFold on ECG -> fixes A4.2).
  - Uniform Model Extraction (same label-agreement % metric across ALL 5 columns including Q=3200 + sigma_out on ECG -> fixes B8).
  - Qualitative Case Study data (real high-risk MIMIC-IV v2.2 test patient for Fig 4).
  - Exports clean 20-query eval bundle (.npz + metadata JSON) for A5+B11 live OpenFHE verification on 4-core Xeon.
"""

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp016_round2_clean_datasets"
OUT_JSON = OUT_DIR / "exp016c_full_plaintext_audit.json"
BUNDLE_DIR = OUT_DIR / "openfhe_a5_eval_bundle"
BUNDLE_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Exact Model Forward & Unified {0,1} Binary-Mask HSIC
# =============================================================================
def silu_np(z):
    return z / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def sigmoid_np(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def make_mlp_predict(layers):
    def predict_proba(X):
        h = np.asarray(X, dtype=np.float64)
        if h.ndim == 1:
            h = h[None, :]
        for l in layers[:-1]:
            h = silu_np(h @ l["W"].T + l["b"])
        lg = (h @ layers[-1]["W"].T + layers[-1]["b"]).squeeze(-1)
        return sigmoid_np(lg)

    def hidden_acts(X):
        h = np.asarray(X, dtype=np.float64)
        acts = []
        for l in layers[:-1]:
            h = silu_np(h @ l["W"].T + l["b"])
            acts.append(h)
        return np.hstack(acts)

    return predict_proba, hidden_acts


def qff_hsic_scores(S01: np.ndarray, p: np.ndarray, sigma_p: float = 0.40, D: int = 4) -> np.ndarray:
    """Unified {0,1} binary-mask Symmetric QFF-RBF HSIC (sigma_x = 0.5 -> c_x = exp(-2))."""
    m = len(p)
    c_x = math.exp(-2.0)
    M_nodes = D  # total nodes = 2*M_pos = D (D=4 -> 2 positive nodes, D=8 -> 4 positive nodes)
    xi, w_gh = np.polynomial.hermite.hermgauss(M_nodes)
    pos = xi > 0
    omega = (math.sqrt(2.0) * xi[pos]) / sigma_p
    a_j = w_gh[pos] / math.sqrt(math.pi)  # sum_{pos} 2*a_j = 1.0

    # Centered binary mask s_bar_k = H s_k
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    # Build Phi: [sqrt(2*a_j)*cos(w_j*p), sqrt(2*a_j)*sin(w_j*p)] -> m x D
    phases = p[:, None] * omega[None, :]
    w_root = np.sqrt(2.0 * a_j)[None, :]
    Phi = np.hstack([w_root * np.cos(phases), w_root * np.sin(phases)])
    Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
    proj = S_bar.T @ Phi_c  # (d, D)
    coeff = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    return coeff * np.sum(proj * proj, axis=1)


def exact_rbf_hsic_scores(S01: np.ndarray, p: np.ndarray, sigma_p: float = 0.40) -> np.ndarray:
    """Exact Gaussian RBF HSIC on {0,1} mask S (sigma_x = 0.5 -> c_x = exp(-2))."""
    m = len(p)
    c_x = math.exp(-2.0)
    H = np.eye(m) - np.ones((m, m)) / m
    Kp = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2.0 * sigma_p * sigma_p))
    HKH = H @ Kp @ H
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    coeff = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    # Tr(K_k H K^(p) H) = 2(1-c_x) * s_bar_k^T K^(p) s_bar_k
    return coeff * np.einsum("mi,mn,ni->i", S_bar, Kp, S_bar)


def explain_crypto_hsic(x0, predict_fn, baseline, S01, sigma_p=0.40, D=4):
    X_pert = S01 * x0[None, :] + (1.0 - S01) * baseline[None, :]
    p = predict_fn(X_pert)
    return qff_hsic_scores(S01, p, sigma_p=sigma_p, D=D), p


def explain_gaussian_hsic(x0, predict_fn, m=512, sigma_noise=0.5, sigma_p=0.40, rng=None):
    d = len(x0)
    Z = rng.normal(0.0, sigma_noise, size=(m, d))
    Z[0] = 0.0
    p = predict_fn(x0[None, :] + Z)
    # Fast QFF-RBF on both input (per-feature) and output
    M_n = 4
    xi, w_gh = np.polynomial.hermite.hermgauss(M_n)
    pos = xi > 0
    om_p = (math.sqrt(2.0) * xi[pos]) / sigma_p
    a_j = w_gh[pos] / math.sqrt(math.pi)
    wr = np.sqrt(2.0 * a_j)[None, :]
    Phi_p = np.hstack([wr * np.cos(p[:, None] * om_p[None, :]), wr * np.sin(p[:, None] * om_p[None, :])])
    Phi_p -= Phi_p.mean(axis=0, keepdims=True)
    om_x = (math.sqrt(2.0) * xi[pos]) / 1.0
    scores = np.zeros(d)
    for k in range(d):
        zk = Z[:, k]
        Phi_x = np.hstack([wr * np.cos(zk[:, None] * om_x[None, :]), wr * np.sin(zk[:, None] * om_x[None, :])])
        Phi_x -= Phi_x.mean(axis=0, keepdims=True)
        C = Phi_x.T @ Phi_p
        scores[k] = float(np.sum(C * C)) / float((m - 1) ** 2)
    return scores


def explain_lime_equal_budget(x0, predict_fn, X_train_std, n_samples=512, rng=None):
    d = len(x0)
    Z = rng.normal(0.0, 1.0, size=(n_samples, d))
    Z[0] = 0.0
    X_pert = x0[None, :] + Z * X_train_std[None, :]
    p = predict_fn(X_pert)
    dists = np.sqrt(np.sum(Z * Z, axis=1))
    kw = 0.75 * math.sqrt(d)
    weights = np.exp(-(dists ** 2) / (kw ** 2))
    reg = Ridge(alpha=1.0)
    reg.fit(Z, p, sample_weight=weights)
    return np.abs(reg.coef_)


def explain_kernelshap_equal_budget(x0, predict_fn, baseline, n_samples=512, rng=None):
    """Exact KernelSHAP weighted regression with strictly n_samples=512 model calls."""
    d = len(x0)
    # Sample coalitions biased toward Shapley kernel weights
    ks = np.arange(1, d)
    # Shapley coalition size distribution proportional to 1 / (k*(d-k))
    probs = 1.0 / (ks * (d - ks))
    probs = probs / probs.sum()
    n_coal = n_samples - 2
    sizes = rng.choice(ks, size=n_coal, p=probs)
    S = np.zeros((n_samples, d), dtype=np.float64)
    S[0, :] = 1.0  # full x0
    S[1, :] = 0.0  # full baseline
    w = np.ones(n_samples, dtype=np.float64)
    w[0] = 1e6
    w[1] = 1e6
    for i, k in enumerate(sizes, start=2):
        cols = rng.choice(d, size=int(k), replace=False)
        S[i, cols] = 1.0
        # Importance-corrected Shapley kernel weight = 1 (since sizes ~ Shapley kernel!)
        w[i] = 1.0
    X_pert = S * x0[None, :] + (1.0 - S) * baseline[None, :]
    p = predict_fn(X_pert)
    reg = Ridge(alpha=1e-4)
    reg.fit(S, p, sample_weight=w)
    return np.abs(reg.coef_)


def eval_comp_suff(x0, scores, predict_fn, baseline, k=5):
    p0 = float(predict_fn(x0)[0])
    top_k = np.argsort(scores)[::-1][:k]
    # Comp@k: mask top_k to baseline -> large drop from p0 is better
    x_comp = x0.copy()
    x_comp[top_k] = baseline[top_k]
    p_comp = float(predict_fn(x_comp)[0])
    # Suff@k: keep ONLY top_k, mask all others -> small diff from p0 is better
    x_suff = baseline.copy()
    x_suff[top_k] = x0[top_k]
    p_suff = float(predict_fn(x_suff)[0])
    return abs(p0 - p_comp), abs(p0 - p_suff)


def bootstrap_ci(arr, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=np.float64)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return float(a.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm_bonferroni(pvals: dict) -> dict:
    keys = list(pvals.keys())
    order = sorted(keys, key=lambda k: pvals[k])
    m = len(keys)
    adj = {}
    running_max = 0.0
    for rank, k in enumerate(order):
        val = min(1.0, pvals[k] * (m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


# =============================================================================
# 2. Load All 4 Clean Datasets + Checkpoints
# =============================================================================
def load_all_4_datasets():
    import sys
    sys.path.insert(0, str(OUT_DIR))
    datasets = {}

    # --- 1. MIMIC-IV v2.2 (24h, 39,521 unique patients) ---
    from exp016a_train_mimiciv_24h import load_mimic24h_leakfree
    dm = load_mimic24h_leakfree(42)
    ck_m_dp = torch.load(OUT_DIR / "mimic_clean/mimic24h_dp_2l_seed42.pt", weights_only=False)
    ck_m_nd = torch.load(OUT_DIR / "mimic_clean/mimic24h_nondp_2l_seed42.pt", weights_only=False)
    ck_m_4l = torch.load(OUT_DIR / "mimic_clean/mimic24h_dp_4l_seed42.pt", weights_only=False)
    datasets["MIMIC-IV"] = {
        "X_train": dm["X_train"], "y_train": dm["y_train"],
        "X_val": dm["X_val"], "y_val": dm["y_val"],
        "X_test": dm["X_test"], "y_test": dm["y_test"],
        "feature_names": dm["feature_names"],
        "layers_dp": ck_m_dp["layers"], "bounds_dp": ck_m_dp["bounds"],
        "layers_nondp": ck_m_nd["layers"],
        "layers_4l": ck_m_4l["layers"], "bounds_4l": ck_m_4l["bounds"],
        "n_blk": 64, "b_step": 8, "g_step": 8,
        "sens_test": {
            "Age > median": (dm["raw_age_test"] > np.median(dm["raw_age_test"])).astype(int),
        },
        "sens_drop_cols": {"Age > median": ["anchor_age"]},
        "subj_test": None,
    }

    # --- 2. Leipzig ECG v1.0.0 (all 39 patients, strict subject-disjoint split) ---
    ck_e_dp = torch.load(OUT_DIR / "ecg_clean/ecg_clean_dp_seed42.pt", weights_only=False)
    ck_e_nd = torch.load(OUT_DIR / "ecg_clean/ecg_clean_nondp_seed42.pt", weights_only=False)
    from exp016b_train_ecg_patient_disjoint import ECG_FULL, preprocess_split
    df_ecg = pd.read_csv(ECG_FULL)
    sm = ck_e_dp["split_meta"]
    df_e_tr = df_ecg[df_ecg["subject_id"].isin(sm["train_subjects"])].reset_index(drop=True)
    df_e_va = df_ecg[df_ecg["subject_id"].isin(sm["val_subjects"])].reset_index(drop=True)
    df_e_te = df_ecg[df_ecg["subject_id"].isin(sm["test_subjects"])].reset_index(drop=True)
    de = preprocess_split(df_e_tr, df_e_va, df_e_te, sm["selected_18_waveform"], include_demo=True, seed=42)
    # Also combine unseen val+test subjects (13 subjects) specifically for subject-disjoint attribute inversion (A4.2)
    X_unseen_ecg = np.vstack([de["X_val"], de["X_test"]])
    subj_unseen_ecg = np.concatenate([de["subj_val"], de["subj_test"]])
    age_unseen_ecg = np.concatenate([df_e_va["age"].values, df_e_te["age"].values])
    gen_unseen_ecg = np.concatenate([
        (df_e_va["gender"].astype(str).str.strip() == "M").astype(int).values,
        (df_e_te["gender"].astype(str).str.strip() == "M").astype(int).values,
    ])
    datasets["Leipzig ECG"] = {
        "X_train": de["X_train"], "y_train": de["y_train"],
        "X_val": de["X_val"], "y_val": de["y_val"],
        "X_test": de["X_test"], "y_test": de["y_test"],
        "feature_names": de["feature_names"],
        "layers_dp": ck_e_dp["layers"], "bounds_dp": ck_e_dp["bounds"],
        "layers_nondp": ck_e_nd["layers"],
        "n_blk": 32, "b_step": 4, "g_step": 8,
        "X_attr_pool": X_unseen_ecg,
        "subj_attr_pool": subj_unseen_ecg,
        "sens_attr_pool": {
            "Age > median": (age_unseen_ecg > np.median(age_unseen_ecg)).astype(int),
            "Gender (Male)": gen_unseen_ecg,
        },
        "sens_drop_cols": {"Age > median": ["age"], "Gender (Male)": ["gender_M"]},
        "subj_train": de["subj_train"],
        "subj_test": de["subj_test"],
    }

    # --- 3. UCI Adult ---
    import sys
    sys.path.insert(0, str(ROOT / "experiments/exp010_adult_complete"))
    from exp010a_train_adult import load_adult_leakfree
    da = load_adult_leakfree(42)
    ck_a_dp = torch.load(ROOT / "experiments/exp010_adult_complete/best_adult_dp_checkpoint.pt", weights_only=False)
    ck_a_nd = torch.load(ROOT / "experiments/exp010_adult_complete/checkpoints/Adult_NonDP_Bounded_SiLU_seed42.pt", weights_only=False)
    datasets["UCI Adult"] = {
        "X_train": da["X_train"], "y_train": da["y_train"],
        "X_val": da["X_val"], "y_val": da["y_val"],
        "X_test": da["X_test"], "y_test": da["y_test"],
        "feature_names": da["feature_names"],
        "layers_dp": ck_a_dp["layers"], "bounds_dp": ck_a_dp["bounds"],
        "layers_nondp": ck_a_nd["layers"],
        "n_blk": 64, "b_step": 8, "g_step": 8,
        "sens_test": {
            "Sex (Male)": da["sens_test"]["sex"],
            "Race (White)": da["sens_test"]["race"],
            "Age > 40": (da["sens_test"]["age"] > 40).astype(int),
        },
        "sens_drop_cols": {
            "Sex (Male)": [c for c in da["feature_names"] if "sex" in c.lower()],
            "Race (White)": [c for c in da["feature_names"] if "race" in c.lower()],
            "Age > 40": ["age"],
        },
        "subj_test": None,
    }

    # --- 4. FICO HELOC ---
    sys.path.insert(0, str(ROOT / "experiments/exp011_heloc_complete"))
    from exp011a_train_heloc import load_heloc_leakfree
    dh = load_heloc_leakfree(42)
    ck_h_dp = torch.load(ROOT / "experiments/exp011_heloc_complete/best_heloc_dp_checkpoint.pt", weights_only=False)
    ck_h_nd = torch.load(ROOT / "experiments/exp011_heloc_complete/checkpoints/HELOC_NonDP_Bounded_SiLU_seed42.pt", weights_only=False)
    datasets["FICO HELOC"] = {
        "X_train": dh["X_train"], "y_train": dh["y_train"],
        "X_val": dh["X_val"], "y_val": dh["y_val"],
        "X_test": dh["X_test"], "y_test": dh["y_test"],
        "feature_names": dh["feature_names"],
        "layers_dp": ck_h_dp["layers"], "bounds_dp": ck_h_dp["bounds"],
        "layers_nondp": ck_h_nd["layers"],
        "n_blk": 32, "b_step": 4, "g_step": 8,
        "sens_test": {
            "ExternalRisk > med": dh["sens_test"]["high_ext_risk"],
            "CreditHistory > med": dh["sens_test"]["long_credit_hist"],
        },
        "sens_drop_cols": {
            "ExternalRisk > med": ["ExternalRiskEstimate"],
            "CreditHistory > med": ["MSinceOldestTradeOpen"],
        },
        "subj_test": None,
    }
    return datasets


# =============================================================================
# 3. Audit Modules
# =============================================================================
def run_faithfulness_and_roar(name, ds, n_eval=500):
    print(f"\n--- [{name}] Faithfulness (n={n_eval}, equal 512 budget) + 5-seed ROAR + Stability + QFF ---", flush=True)
    predict_dp, _ = make_mlp_predict(ds["layers_dp"])
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    fnames = ds["feature_names"]
    d = len(fnames)
    baseline = X_tr.mean(axis=0).astype(np.float64)
    X_tr_std = np.maximum(X_tr.std(axis=0).astype(np.float64), 1e-3)

    # Strictly stratified n_eval=500 sample across all 4 datasets (fixes B5!)
    idx_eval, _ = train_test_split(np.arange(len(X_te)), train_size=n_eval, random_state=42, stratify=y_te)
    X_ev = X_te[idx_eval]
    y_ev = y_te[idx_eval]

    rng = np.random.default_rng(42)
    S512 = rng.binomial(1, 0.5, size=(512, d)).astype(np.float64)
    S512[0, :] = 1.0

    methods = ["Gaussian_HSIC", "LIME", "KernelSHAP", "Crypto_HSIC"]
    comp_arr = {m: np.zeros(n_eval) for m in methods}
    suff_arr = {m: np.zeros(n_eval) for m in methods}
    all_scores = {m: np.zeros((n_eval, d)) for m in methods}

    for i in range(n_eval):
        x0 = X_ev[i].astype(np.float64)
        sc_ch, _ = explain_crypto_hsic(x0, predict_dp, baseline, S512)
        sc_ks = explain_kernelshap_equal_budget(x0, predict_dp, baseline, n_samples=512, rng=rng)
        sc_lm = explain_lime_equal_budget(x0, predict_dp, X_tr_std, n_samples=512, rng=rng)
        sc_gh = explain_gaussian_hsic(x0, predict_dp, m=512, rng=rng)
        for m, sc in [("Crypto_HSIC", sc_ch), ("KernelSHAP", sc_ks), ("LIME", sc_lm), ("Gaussian_HSIC", sc_gh)]:
            all_scores[m][i] = sc
            c5, s5 = eval_comp_suff(x0, sc, predict_dp, baseline, k=5)
            comp_arr[m][i] = c5
            suff_arr[m][i] = s5

    # Summary + raw Wilcoxon p-values (will apply global 12-test Holm-Bonferroni outside)
    faith = {"n_eval": n_eval, "pos_in_eval": int(y_ev.sum()), "methods": {}, "raw_p": {}}
    for m in methods:
        cm, cl, ch = bootstrap_ci(comp_arr[m])
        sm, sl, sh = bootstrap_ci(suff_arr[m])
        faith["methods"][m] = {
            "comp_mean": round(cm, 4), "comp_ci": [round(cl, 4), round(ch, 4)],
            "suff_mean": round(sm, 4), "suff_ci": [round(sl, 4), round(sh, 4)],
        }
    for base_m in ["Gaussian_HSIC", "LIME", "KernelSHAP"]:
        p_c = float(wilcoxon(comp_arr["Crypto_HSIC"], comp_arr[base_m], zero_method="wilcox").pvalue)
        p_s = float(wilcoxon(suff_arr["Crypto_HSIC"], suff_arr[base_m], zero_method="wilcox").pvalue)
        faith["raw_p"][base_m] = {"comp": p_c, "suff": p_s}

    # Demographic top-5 appearance rate (proves all d features masked!)
    demo_rates = {}
    top5_idx = np.argsort(all_scores["Crypto_HSIC"], axis=1)[:, -5:]
    for j, fn in enumerate(fnames):
        if any(k in fn.lower() for k in ["age", "gender", "sex", "race"]):
            demo_rates[fn] = round(float(np.mean(np.any(top5_idx == j, axis=1)) * 100.0), 1)
    faith["demographic_top5_pct"] = demo_rates

    # --- 5-Seed ROAR Top-5 ---
    global_top5 = {}
    for m in ["Crypto_HSIC", "KernelSHAP", "LIME"]:
        mean_imp = all_scores[m].mean(axis=0)
        global_top5[m] = [int(i) for i in np.argsort(mean_imp)[::-1][:5]]
    overlap_ch_ks = len(set(global_top5["Crypto_HSIC"]) & set(global_top5["KernelSHAP"]))

    # Subsample train to <= 20k for fast 5-seed MLP retraining if huge (ECG 84k)
    if len(X_tr) > 20000:
        sub_idx, _ = train_test_split(np.arange(len(X_tr)), train_size=20000, random_state=42, stratify=y_tr)
        X_rtr, y_rtr = X_tr[sub_idx], y_tr[sub_idx]
    else:
        X_rtr, y_rtr = X_tr, y_tr

    roar_res = {
        "top5_names": {m: [fnames[i] for i in idx] for m, idx in global_top5.items()},
        "overlap_ch_ks": overlap_ch_ks,
        "drops": {},
    }
    base_aucs = []
    for sd in [42, 43, 44, 45, 46]:
        clf = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", batch_size=512, max_iter=35, random_state=sd)
        clf.fit(X_rtr, y_rtr)
        base_aucs.append(float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])))
    for m in ["Crypto_HSIC", "KernelSHAP", "LIME", "Random_5"]:
        drops = []
        rng_r = np.random.default_rng(777)
        for si, sd in enumerate([42, 43, 44, 45, 46]):
            rem = list(rng_r.choice(d, size=5, replace=False)) if m == "Random_5" else global_top5[m]
            keep = [j for j in range(d) if j not in rem]
            clf = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", batch_size=512, max_iter=35, random_state=sd)
            clf.fit(X_rtr[:, keep], y_rtr)
            auc_k = float(roc_auc_score(y_te, clf.predict_proba(X_te[:, keep])[:, 1]))
            drops.append(base_aucs[si] - auc_k)
        roar_res["drops"][m] = {"mean": round(float(np.mean(drops)), 4), "std": round(float(np.std(drops)), 4)}

    # --- Rank Stability Sweep (n=50, 3 independent mask draws, all d masked) ---
    stab = {}
    for mv in [32, 64, 128, 256, 512, 1024]:
        masks = []
        for s_draw in [101, 202, 303]:
            r_d = np.random.default_rng(s_draw + mv)
            Sm = r_d.binomial(1, 0.5, size=(mv, d)).astype(np.float64)
            Sm[0, :] = 1.0
            masks.append(Sm)
        rhos = []
        for i in range(50):
            x0 = X_ev[i].astype(np.float64)
            scs = [explain_crypto_hsic(x0, predict_dp, baseline, Sm)[0] for Sm in masks]
            for a_i in range(3):
                for b_i in range(a_i + 1, 3):
                    r_val = spearmanr(scs[a_i], scs[b_i]).statistic
                    if np.isfinite(r_val):
                        rhos.append(float(r_val))
        stab[str(mv)] = {"mean": round(float(np.mean(rhos)), 4), "std": round(float(np.std(rhos)), 4)}

    # --- QFF & Public Baseline (x_base = 0) Ablation (n=200 from same X_ev, all d masked -> fixes B7!) ---
    n_qff = 200
    dp_lt_044 = []
    rho_d4_04, t5_d4_04, suff_d4_04 = [], [], []
    rho_d8_04, t5_d8_04 = [], []
    rho_d4_08, t5_d4_08, suff_d4_08 = [], [], []
    suff_exact, suff_zero = [], []
    zero_base = np.zeros(d, dtype=np.float64)

    for i in range(n_qff):
        x0 = X_ev[i].astype(np.float64)
        sc4, p_vec = explain_crypto_hsic(x0, predict_dp, baseline, S512, sigma_p=0.40, D=4)
        sc8 = qff_hsic_scores(S512, p_vec, sigma_p=0.40, D=8)
        sc4_08 = qff_hsic_scores(S512, p_vec, sigma_p=0.80, D=4)
        sc_ex = exact_rbf_hsic_scores(S512, p_vec, sigma_p=0.40)
        sc_z, _ = explain_crypto_hsic(x0, predict_dp, zero_base, S512, sigma_p=0.40, D=4)

        # Pairwise |Delta p| < 0.4422
        sub_p = p_vec[:128]
        diffs = np.abs(sub_p[:, None] - sub_p[None, :])
        dp_lt_044.append(float(np.mean(diffs < 0.4422) * 100.0))

        t5_ex = set(np.argsort(sc_ex)[-5:])
        rho_d4_04.append(float(spearmanr(sc4, sc_ex).statistic))
        t5_d4_04.append(len(set(np.argsort(sc4)[-5:]) & t5_ex) / 5.0 * 100.0)
        rho_d8_04.append(float(spearmanr(sc8, sc_ex).statistic))
        t5_d8_04.append(len(set(np.argsort(sc8)[-5:]) & t5_ex) / 5.0 * 100.0)
        rho_d4_08.append(float(spearmanr(sc4_08, sc_ex).statistic))
        t5_d4_08.append(len(set(np.argsort(sc4_08)[-5:]) & t5_ex) / 5.0 * 100.0)

        suff_d4_04.append(eval_comp_suff(x0, sc4, predict_dp, baseline, k=5)[1])
        suff_d4_08.append(eval_comp_suff(x0, sc4_08, predict_dp, baseline, k=5)[1])
        suff_exact.append(eval_comp_suff(x0, sc_ex, predict_dp, baseline, k=5)[1])
        suff_zero.append(eval_comp_suff(x0, sc_z, predict_dp, baseline, k=5)[1])

    qff_abl = {
        "n_qff": n_qff,
        "pct_dp_lt_044": round(float(np.mean(dp_lt_044)), 1),
        "d4_sp040": {"rho": round(float(np.mean(rho_d4_04)), 4), "top5": round(float(np.mean(t5_d4_04)), 1), "suff5": round(float(np.mean(suff_d4_04)), 4)},
        "d8_sp040": {"rho": round(float(np.mean(rho_d8_04)), 4), "top5": round(float(np.mean(t5_d8_04)), 1)},
        "d4_sp080": {"rho": round(float(np.mean(rho_d4_08)), 4), "top5": round(float(np.mean(t5_d4_08)), 1), "suff5": round(float(np.mean(suff_d4_08)), 4)},
        "exact_rbf_suff5": round(float(np.mean(suff_exact)), 4),
        "public_zero_base_suff5": round(float(np.mean(suff_zero)), 4),
    }

    # --- Qualitative Case Study (for MIMIC-IV Fig 4) ---
    case_study = None
    if name == "MIMIC-IV":
        p_ev = predict_dp(X_ev)
        # Pick a true positive ICU patient with clear high risk in [0.65, 0.88]
        cands = np.where((y_ev == 1) & (p_ev >= 0.65) & (p_ev <= 0.88))[0]
        pick = int(cands[0]) if len(cands) > 0 else int(np.argmax(p_ev * y_ev))
        sc_ch_p = all_scores["Crypto_HSIC"][pick]
        sc_ks_p = all_scores["KernelSHAP"][pick]
        top10_ch = np.argsort(sc_ch_p)[::-1][:10]
        top10_ks = np.argsort(sc_ks_p)[::-1][:10]
        case_study = {
            "eval_local_idx": pick,
            "test_idx": int(idx_eval[pick]),
            "true_label": int(y_ev[pick]),
            "p0_exact": round(float(p_ev[pick]), 4),
            "crypto_hsic_scores": [float(v) for v in sc_ch_p],
            "kernelshap_scores": [float(v) for v in sc_ks_p],
            "top10_crypto_hsic": [[fnames[j], round(float(sc_ch_p[j]), 6)] for j in top10_ch],
            "top10_kernelshap": [[fnames[j], round(float(sc_ks_p[j]), 6)] for j in top10_ks],
            "x0": X_ev[pick].tolist(),
        }

    return faith, roar_res, stab, qff_abl, case_study, idx_eval


def run_security_audits(name, ds):
    print(f"--- [{name}] Multi-Seed MIA (10 seeds, Non-DP vs DP) + Fair Attribute Inversion + Uniform Extraction ---", flush=True)
    predict_dp, hidden_dp = make_mlp_predict(ds["layers_dp"])
    predict_nd, _ = make_mlp_predict(ds["layers_nondp"])
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    fnames = ds["feature_names"]
    d = len(fnames)
    baseline = X_tr.mean(axis=0).astype(np.float64)

    # --- T1: Multi-Seed MIA (10 independent 400/400 draws, fixes A7!) ---
    # Train a reference model strictly on validation split
    ref_clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=35, batch_size=256, random_state=99)
    ref_clf.fit(X_va, y_va)

    rng_m = np.random.default_rng(123)
    S128 = rng_m.binomial(1, 0.5, size=(128, d)).astype(np.float64)
    S128[0, :] = 1.0

    def bce_loss(p, y):
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

    mia_res = {}
    for tag, pfn in [("NonDP", predict_nd), ("DPSGD", predict_dp)]:
        loss_aucs, ref_aucs, out_aucs = [], [], []
        for sd in range(10):
            r = np.random.default_rng(1000 + sd)
            i_in = r.choice(len(X_tr), size=400, replace=False)
            i_out = r.choice(len(X_te), size=400, replace=False)
            Xm = np.vstack([X_tr[i_in], X_te[i_out]])
            ym = np.concatenate([y_tr[i_in], y_te[i_out]])
            mem = np.array([1] * 400 + [0] * 400)

            pt = pfn(Xm)
            lt = bce_loss(pt, ym)
            loss_aucs.append(float(roc_auc_score(mem, -lt)))

            pr = ref_clf.predict_proba(Xm)[:, 1]
            lr_val = bce_loss(pr, ym)
            ref_aucs.append(float(roc_auc_score(mem, lr_val - lt)))

            # Output (p0, HSIC) MIA via 5-fold CV (subject-disjoint StratifiedGroupKFold on ECG!)
            feats_out = np.zeros((800, 1 + d), dtype=np.float64)
            feats_out[:, 0] = pt
            for qi in range(800):
                sc, _ = explain_crypto_hsic(Xm[qi].astype(np.float64), pfn, baseline, S128)
                feats_out[qi, 1:] = sc / (np.sum(sc) + 1e-12)
            if ds.get("subj_train") is not None:
                groups_m = np.concatenate([ds["subj_train"][i_in], ds["subj_test"][i_out]])
                splitter = StratifiedGroupKFold(n_splits=5).split(feats_out, mem, groups=groups_m)
            else:
                splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=sd).split(feats_out, mem)
            oof_lr = np.zeros(800)
            oof_rf = np.zeros(800)
            for atr, ate in splitter:
                c1 = LogisticRegression(max_iter=300, C=0.5).fit(feats_out[atr], mem[atr])
                c2 = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=sd).fit(feats_out[atr], mem[atr])
                oof_lr[ate] = c1.predict_proba(feats_out[ate])[:, 1]
                oof_rf[ate] = c2.predict_proba(feats_out[ate])[:, 1]
            out_aucs.append(max(float(roc_auc_score(mem, oof_lr)), float(roc_auc_score(mem, oof_rf))))

        def pack(vals):
            m_v, s_v = float(np.mean(vals)), float(np.std(vals, ddof=1))
            ci_lo = m_v - 1.96 * s_v / math.sqrt(len(vals))
            ci_hi = m_v + 1.96 * s_v / math.sqrt(len(vals))
            return {"mean": round(m_v, 4), "std": round(s_v, 4), "ci95": [round(ci_lo, 4), round(ci_hi, 4)]}

        mia_res[tag] = {"loss": pack(loss_aucs), "reference": pack(ref_aucs), "output_p0_hsic": pack(out_aucs)}

    # --- T2: Fair Attribute Inversion (strict subject_id GroupKFold on ECG -> fixes A4.2!) ---
    attr_res = {}
    if name == "Leipzig ECG":
        X_pool = ds["X_attr_pool"]
        subj_pool = ds["subj_attr_pool"]
        sens_dict = ds["sens_attr_pool"]
        # Draw balanced <= 50 beats per unseen subject (13 unseen subjects -> ~500 beats, every subject represented!)
        rng_a = np.random.default_rng(42)
        picks = []
        for sid in sorted(np.unique(subj_pool)):
            s_idx = np.where(subj_pool == sid)[0]
            k_take = min(40, len(s_idx))
            picks.extend(rng_a.choice(s_idx, size=k_take, replace=False).tolist())
        picks = np.array(picks)
        X_a = X_pool[picks]
        subjs_a = subj_pool[picks]
    else:
        rng_a = np.random.default_rng(42)
        picks = rng_a.choice(len(X_te), size=min(500, len(X_te)), replace=False)
        X_a = X_te[picks]
        subjs_a = None
        sens_dict = ds["sens_test"]

    H_a = hidden_dp(X_a)
    S512 = np.random.default_rng(42).binomial(1, 0.5, size=(512, d)).astype(np.float64)
    S512[0, :] = 1.0
    OUT_a = np.zeros((len(X_a), 1 + d), dtype=np.float64)
    p_a = predict_dp(X_a)
    OUT_a[:, 0] = p_a
    for i in range(len(X_a)):
        sc, _ = explain_crypto_hsic(X_a[i].astype(np.float64), predict_dp, baseline, S512)
        OUT_a[i, 1:] = sc / (np.sum(sc) + 1e-12)

    for attr_name, y_full in sens_dict.items():
        y_a = y_full[picks]
        maj = max(float(y_a.mean()), float(1.0 - y_a.mean()))
        drop_cols = set(ds["sens_drop_cols"][attr_name])
        keep_idx = [j for j, fn in enumerate(fnames) if fn not in drop_cols]
        X_proxy = X_a[:, keep_idx]

        def eval_attacker(F_mat):
            if subjs_a is not None:
                # Strict subject-disjoint 5-fold GroupKFold on ECG (A4.2!)
                gkf = GroupKFold(n_splits=5)
                oof_lr = np.zeros(len(y_a))
                oof_rf = np.zeros(len(y_a))
                for tr_i, te_i in gkf.split(F_mat, y_a, groups=subjs_a):
                    if len(np.unique(y_a[tr_i])) < 2:
                        oof_lr[te_i] = y_a[tr_i].mean()
                        oof_rf[te_i] = y_a[tr_i].mean()
                        continue
                    c1 = LogisticRegression(max_iter=400).fit(F_mat[tr_i], y_a[tr_i])
                    c2 = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).fit(F_mat[tr_i], y_a[tr_i])
                    oof_lr[te_i] = c1.predict_proba(F_mat[te_i])[:, 1]
                    oof_rf[te_i] = c2.predict_proba(F_mat[te_i])[:, 1]
                acc = max(accuracy_score(y_a, oof_lr >= 0.5), accuracy_score(y_a, oof_rf >= 0.5))
                auc = max(roc_auc_score(y_a, oof_lr), roc_auc_score(y_a, oof_rf))
            else:
                tr_i, te_i = train_test_split(np.arange(len(y_a)), test_size=0.30, random_state=42, stratify=y_a)
                c1 = LogisticRegression(max_iter=400).fit(F_mat[tr_i], y_a[tr_i])
                c2 = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).fit(F_mat[tr_i], y_a[tr_i])
                p1, p2 = c1.predict_proba(F_mat[te_i])[:, 1], c2.predict_proba(F_mat[te_i])[:, 1]
                acc = max(accuracy_score(y_a[te_i], p1 >= 0.5), accuracy_score(y_a[te_i], p2 >= 0.5))
                auc = max(roc_auc_score(y_a[te_i], p1), roc_auc_score(y_a[te_i], p2))
            adv = max(0.0, (acc - maj) / max(1.0 - maj, 1e-6)) * 100.0
            return {"adv_pct": round(float(adv), 1), "acc_pct": round(float(acc * 100.0), 1), "auroc": round(float(auc), 3)}

        attr_res[attr_name] = {
            "n_samples": int(len(y_a)),
            "majority_pct": round(maj * 100.0, 1),
            "subject_disjoint_eval": subjs_a is not None,
            "from_x0_minus_sens": eval_attacker(X_proxy),
            "from_plaintext_hidden": eval_attacker(H_a),
            "from_decrypted_output": eval_attacker(OUT_a),
        }

    # --- T4: Uniform Model Extraction (SAME metric across ALL 5 columns -> fixes B8!) ---
    rng_e = np.random.default_rng(42)
    X_pool_ext = X_va if len(X_va) >= 3200 else np.vstack([X_va, X_tr[:4000]])
    y_target_test = (predict_dp(X_te) >= 0.5).astype(int)

    def fit_surrogate_agreement(X_q, p_q):
        y_q = (p_q >= 0.5).astype(int)
        if len(np.unique(y_q)) < 2:
            maj_pred = np.full_like(y_target_test, int(y_q[0]))
            return round(float(accuracy_score(y_target_test, maj_pred) * 100.0), 1)
        clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=80, random_state=42)
        clf.fit(X_q, y_q)
        pred = clf.predict(X_te)
        return round(float(accuracy_score(y_target_test, pred) * 100.0), 1)

    q50_idx = rng_e.choice(len(X_pool_ext), size=50, replace=False)
    X_q50 = X_pool_ext[q50_idx]
    S64 = rng_e.binomial(1, 0.5, size=(64, d)).astype(np.float64)
    S64[0, :] = 1.0
    # 1. Q=50, leaked 64 perturbed predictions (3200 pairs)
    X_leak = np.vstack([S64 * x[None, :] + (1.0 - S64) * baseline[None, :] for x in X_q50])
    p_leak = predict_dp(X_leak)
    agr_q50_leak = fit_surrogate_agreement(X_leak, p_leak)

    # 2. Q=50, only p0 returned
    p_q50 = predict_dp(X_q50)
    agr_q50_p0 = fit_surrogate_agreement(X_q50, p_q50)

    # 3. Q=50, p0 + sigma_out=0.25
    p_q50_noisy = np.clip(p_q50 + rng_e.normal(0.0, 0.25, size=50), 0.0, 1.0)
    agr_q50_noisy = fit_surrogate_agreement(X_q50, p_q50_noisy)

    # 4. Q=50 repeated 50x averaging attack against sigma_out=0.25
    p_q50_avg = np.clip(p_q50 + rng_e.normal(0.0, 0.25 / math.sqrt(50.0), size=50), 0.0, 1.0)
    agr_q50_avg50 = fit_surrogate_agreement(X_q50, p_q50_avg)

    # 5. Q=3200 independent queries, only p0
    q3200_idx = rng_e.choice(len(X_pool_ext), size=min(3200, len(X_pool_ext)), replace=False)
    X_q3200 = X_pool_ext[q3200_idx]
    p_q3200 = predict_dp(X_q3200)
    agr_q3200_p0 = fit_surrogate_agreement(X_q3200, p_q3200)

    # 6. Q=3200 independent queries, p0 + sigma_out=0.25 (NO missing cells on ECG!)
    p_q3200_noisy = np.clip(p_q3200 + rng_e.normal(0.0, 0.25, size=len(X_q3200)), 0.0, 1.0)
    agr_q3200_noisy = fit_surrogate_agreement(X_q3200, p_q3200_noisy)

    ext_res = {
        "q50_leaked64_pct": agr_q50_leak,
        "q50_only_p0_pct": agr_q50_p0,
        "q50_noisy_025_pct": agr_q50_noisy,
        "q50_repeat50x_avg_pct": agr_q50_avg50,
        "q3200_only_p0_pct": agr_q3200_p0,
        "q3200_noisy_025_pct": agr_q3200_noisy,
    }
    return mia_res, attr_res, ext_res


def export_openfhe_bundle(datasets, case_studies):
    """Export clean 20-query eval bundle (all d features masked!) for A5+B11 OpenFHE live runs."""
    meta = {}
    for key, name in [("mimic", "MIMIC-IV"), ("ecg", "Leipzig ECG"), ("adult", "UCI Adult"), ("heloc", "FICO HELOC")]:
        ds = datasets[name]
        X_te, y_te = ds["X_test"], ds["y_test"]
        baseline = ds["X_train"].mean(axis=0).astype(np.float64)
        # Stratified 20 test queries (and for MIMIC, guarantee query #0 is our exact qualitative case-study patient!)
        idx20, _ = train_test_split(np.arange(len(X_te)), train_size=20, random_state=42, stratify=y_te)
        if name == "MIMIC-IV" and case_studies.get("MIMIC-IV") is not None:
            cs_idx = case_studies["MIMIC-IV"]["test_idx"]
            idx20 = np.array([cs_idx] + [i for i in idx20 if i != cs_idx][:19])
        X_eval20 = X_te[idx20].astype(np.float64)
        y_eval20 = y_te[idx20].astype(np.int64)

        arrays = {
            "W0": ds["layers_dp"][0]["W"], "b0": ds["layers_dp"][0]["b"],
            "W1": ds["layers_dp"][1]["W"], "b1": ds["layers_dp"][1]["b"],
            "W2": ds["layers_dp"][2]["W"], "b2": ds["layers_dp"][2]["b"],
            "baseline": baseline,
            "X_eval": X_eval20,
            "y_eval": y_eval20,
        }
        if "layers_4l" in ds:
            for li, l in enumerate(ds["layers_4l"]):
                arrays[f"W4_{li}"] = l["W"]
                arrays[f"b4_{li}"] = l["b"]
        np.savez(BUNDLE_DIR / f"{key}_bundle.npz", **arrays)
        def norm_bounds(blist):
            if blist is None:
                return None
            out = []
            for b in blist:
                if isinstance(b, dict):
                    out.append({"safe_a": float(b["safe_a"]), "safe_b": float(b["safe_b"])})
                else:
                    out.append({"safe_a": float(b[2]), "safe_b": float(b[3])})
            return out

        meta[key] = {
            "name": name,
            "n_blk": ds["n_blk"],
            "b_step": ds["b_step"],
            "g_step": ds["g_step"],
            "feature_names": ds["feature_names"],
            "bounds": norm_bounds(ds["bounds_dp"]),
            "bounds_4l": norm_bounds(ds.get("bounds_4l")),
            "all_features_masked": True,
            "n_queries": len(X_eval20),
            "pos_queries": int(y_eval20.sum()),
        }
    (BUNDLE_DIR / "bundle_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nExported clean A5+B11 OpenFHE eval bundle to {BUNDLE_DIR}", flush=True)


def main():
    t0 = time.time()
    datasets = load_all_4_datasets()
    all_out = {"datasets": {}, "elapsed_s": 0.0}
    case_studies = {}

    # Run per-dataset faithfulness, ROAR, stability, QFF, and security audits
    raw_p_comp = {}
    raw_p_suff = {}
    for name in ["MIMIC-IV", "Leipzig ECG", "UCI Adult", "FICO HELOC"]:
        ds = datasets[name]
        faith, roar_res, stab, qff_abl, cs, _ = run_faithfulness_and_roar(name, ds, n_eval=500)
        if cs is not None:
            case_studies[name] = cs
        for bm in ["Gaussian_HSIC", "LIME", "KernelSHAP"]:
            raw_p_comp[f"{name}__{bm}"] = faith["raw_p"][bm]["comp"]
            raw_p_suff[f"{name}__{bm}"] = faith["raw_p"][bm]["suff"]

        mia_res, attr_res, ext_res = run_security_audits(name, ds)
        all_out["datasets"][name] = {
            "faithfulness": faith,
            "roar": roar_res,
            "stability": stab,
            "qff_ablation": qff_abl,
            "mia_10seed": mia_res,
            "attribute_inversion": attr_res,
            "model_extraction": ext_res,
            "case_study": cs,
        }

    # Global 12-comparison Holm-Bonferroni correction across all 4 datasets x 3 baselines
    holm_c = holm_bonferroni(raw_p_comp)
    holm_s = holm_bonferroni(raw_p_suff)
    for name in ["MIMIC-IV", "Leipzig ECG", "UCI Adult", "FICO HELOC"]:
        adj = {}
        for bm in ["Gaussian_HSIC", "LIME", "KernelSHAP"]:
            adj[bm] = {
                "comp_holm": holm_c[f"{name}__{bm}"],
                "suff_holm": holm_s[f"{name}__{bm}"],
            }
        all_out["datasets"][name]["faithfulness"]["holm_p"] = adj

    export_openfhe_bundle(datasets, case_studies)
    all_out["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(all_out, indent=2))
    print(f"\n=== EXP-016C COMPLETE in {all_out['elapsed_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
