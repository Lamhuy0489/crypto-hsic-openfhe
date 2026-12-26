#!/usr/bin/env python3
"""
EXP-019D: Strictly End-to-End Differential Privacy (Raw CSV -> DP Preprocessing -> DP-SGD -> Public x_base=0 -> Crypto-HSIC)
Addresses Major Comment 3 completely with ZERO private data leakage outside the privacy accountant:
  1. Uses strictly PUBLIC domain schema bounds [L_j, U_j] (physiological filter ranges for MIMIC-IV,
     public census ranges for UCI Adult, public FICO data dictionary ranges for HELOC) and public midpoint
     imputation (eps = 0).
  2. Rescales clipped raw inputs linearly to [-1, 1]^d (public map, eps = 0) and computes DP mean and
     DP variance via the Gaussian mechanism with exact L2 sensitivities:
       Delta_mean = 2*sqrt(d)/n_tr, Delta_sq = sqrt(d)/n_tr
     spending eps_pre = 0.20, delta_pre = 1e-6 (0.10 / 5e-7 each).
  3. Standardizes using ONLY the DP mean & DP std (clipped to [-4.5, 4.5]), sets public reference
     baseline x_base = 0 (eps = 0), uses uniform class weighting (eps = 0), and fixed epoch count
     with ZERO validation early stopping (eps_sel = 0).
  4. Trains DP-SGD MLP with (eps_train_renyi = 3.80, delta_train = 9e-6).
  5. Total formal end-to-end pipeline guarantee via basic composition:
       eps_total = eps_pre + eps_train = 4.00 (Rényi) / 3.52 (Balle), delta_total = 1e-5.
     Thus the post-processing theorem applies unconditionally to the full Crypto-HSIC output!
"""

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp019_major_revision"
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))

import exp019b_dp_sweep_ablation_and_e2e_dp as e19b


def dp_standardize_from_public_box(X_tr_box: np.ndarray, X_te_box: np.ndarray, eps_pre: float = 0.20, delta_pre: float = 1e-6, seed: int = 42):
    """
    Inputs X_tr_box, X_te_box MUST already lie in the public box [-1, 1]^d via public domain bounds.
    Computes (eps_pre, delta_pre)-DP mean & std via Gaussian mechanism and standardizes both splits.
    """
    n_tr, d = X_tr_box.shape
    rng = np.random.default_rng(seed)
    eps_h = eps_pre / 2.0
    del_h = delta_pre / 2.0
    # L2 sensitivity for mean of vectors in [-1, 1]^d: 2*sqrt(d)/n_tr
    sens_mean = 2.0 * math.sqrt(d) / float(n_tr)
    sig_mean = sens_mean * math.sqrt(2.0 * math.log(1.25 / del_h)) / eps_h
    dp_mean = X_tr_box.mean(axis=0) + rng.normal(0.0, sig_mean, size=d)

    # L2 sensitivity for mean(x^2) with x^2 in [0, 1]^d: sqrt(d)/n_tr
    sens_sq = math.sqrt(d) / float(n_tr)
    sig_sq = sens_sq * math.sqrt(2.0 * math.log(1.25 / del_h)) / eps_h
    dp_sq = (X_tr_box ** 2).mean(axis=0) + rng.normal(0.0, sig_sq, size=d)
    dp_std = np.sqrt(np.maximum(dp_sq - dp_mean ** 2, 0.04))  # public floor 0.20

    X_tr_std = np.clip((X_tr_box - dp_mean) / dp_std, -4.5, 4.5).astype(np.float32)
    X_te_std = np.clip((X_te_box - dp_mean) / dp_std, -4.5, 4.5).astype(np.float32)
    return X_tr_std, X_te_std


def load_raw_public_box_mimic(seed: int = 42):
    df = pd.read_csv("/tmp/mimiciv_2_2/mimiciv_2_2_icu24h_cohort.csv")
    y = df["Target_Mortality"].values.astype(np.float32)
    # Public physiological domain bounds (exact Table B1 bounds!)
    bounds_map = {
        "anchor_age": (18.0, 91.0),
        "BUN": (1.0, 300.0), "Creatinine": (0.1, 30.0), "Glucose": (20.0, 1000.0),
        "Hemoglobin": (3.0, 25.0), "Potassium": (1.5, 12.0), "Sodium": (100.0, 190.0),
        "WBC": (0.1, 300.0), "HeartRate": (20.0, 260.0), "RespRate": (4.0, 70.0),
        "SpO2": (50.0, 100.0), "SysBP": (30.0, 280.0), "DiasBP": (10.0, 200.0),
    }
    id_cat = {"subject_id", "hadm_id", "stay_id", "Target_Mortality", "gender", "race_group"}
    num_cols = [c for c in df.columns if c not in id_cat]
    X_num = np.zeros((len(df), len(num_cols)), dtype=np.float64)
    for j, c in enumerate(num_cols):
        prefix = c.split("_")[0]
        lo, hi = bounds_map[c if c in bounds_map else prefix]
        mid = 0.5 * (lo + hi)
        vals = df[c].fillna(mid).values.astype(np.float64)
        # Log-transform skewed lab markers (public monotonic map, eps=0) then map to [-1, 1]
        if prefix in ("BUN", "Creatinine", "Glucose", "WBC"):
            lo_t, hi_t = math.log1p(lo), math.log1p(hi)
            vals = np.log1p(np.clip(vals, lo, hi))
        else:
            lo_t, hi_t = lo, hi
            vals = np.clip(vals, lo, hi)
        X_num[:, j] = 2.0 * (vals - lo_t) / (hi_t - lo_t) - 1.0

    # Public fixed category vocabulary (no data-dependent fitting!)
    g_m = (df["gender"].astype(str).str.strip() == "M").astype(np.float64).values[:, None] * 2.0 - 1.0
    races = ["White", "Black", "Hispanic", "Asian"]
    r_oh = np.column_stack([(df["race_group"].astype(str).str.strip() == r).astype(np.float64).values * 2.0 - 1.0 for r in races])
    X_all = np.hstack([X_num, g_m, r_oh])

    idx = np.arange(len(df))
    idx_tv, idx_te = train_test_split(idx, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.15 / 0.85, random_state=seed, stratify=y[idx_tv])
    return X_all[idx_tr], y[idx_tr], X_all[idx_va], y[idx_va], X_all[idx_te], y[idx_te]


def load_raw_public_box_adult(seed: int = 42):
    df = pd.read_csv(ROOT / "data/adult_census_openml_48k.csv")
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)
    y = df["class"].astype(str).str.contains(">50K").astype(np.float32).values
    # Public census schema bounds
    num_bounds = {
        "age": (17.0, 90.0), "fnlwgt": (1e4, 1.5e6), "education-num": (1.0, 16.0),
        "capital-gain": (0.0, 1e5), "capital-loss": (0.0, 5000.0), "hours-per-week": (1.0, 99.0),
    }
    X_num = []
    for c, (lo, hi) in num_bounds.items():
        v = np.clip(df[c].values.astype(np.float64), lo, hi)
        if c in ("capital-gain", "capital-loss", "fnlwgt"):
            v = np.log1p(v)
            lo_t, hi_t = math.log1p(lo), math.log1p(hi)
        else:
            lo_t, hi_t = lo, hi
        X_num.append((2.0 * (v - lo_t) / (hi_t - lo_t) - 1.0)[:, None])

    # Public US Census categorical schema (fixed vocabulary, eps=0)
    pub_cats = {
        "workclass": ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Self-emp-inc", "Federal-gov"],
        "marital-status": ["Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed"],
        "occupation": ["Prof-specialty", "Craft-repair", "Exec-managerial", "Adm-clerical", "Sales", "Other-service", "Machine-op-inspct", "Transport-moving", "Tech-support"],
        "relationship": ["Husband", "Not-in-family", "Own-child", "Unmarried", "Wife"],
        "race": ["White", "Black", "Asian-Pac-Islander"],
        "sex": ["Male"],
    }
    X_cat = []
    for col, vals in pub_cats.items():
        s = df[col].astype(str).str.strip()
        for v in vals:
            X_cat.append(((s == v).astype(np.float64).values * 2.0 - 1.0)[:, None])
    X_all = np.hstack(X_num + X_cat)

    idx = np.arange(len(df))
    idx_tv, idx_te = train_test_split(idx, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.15 / 0.85, random_state=seed, stratify=y[idx_tv])
    return X_all[idx_tr], y[idx_tr], X_all[idx_va], y[idx_va], X_all[idx_te], y[idx_te]


def load_raw_public_box_heloc(seed: int = 42):
    df = pd.read_csv(ROOT / "data/fico_heloc_xai_10k.csv")
    feat_cols = [c for c in df.columns if c != "RiskPerformance"]
    # Drop all-missing rows (-9 everywhere) using public schema rule (row-local, 1-record independent!)
    mask_valid = ~(df[feat_cols] == -9).all(axis=1)
    df = df[mask_valid].reset_index(drop=True)
    y = (df["RiskPerformance"].astype(str).str.strip() == "Bad").astype(np.float32).values

    # Public FICO HELOC data dictionary bounds
    X_list = []
    for c in feat_cols:
        v = df[c].values.astype(np.float64).copy()
        if "Percent" in c or "Estimate" in c or "Burden" in c:
            lo, hi = 0.0, 100.0
        elif "MSince" in c or "AverageM" in c:
            lo, hi = 0.0, 500.0
        elif "MaxDelq" in c:
            lo, hi = 0.0, 10.0
        else:
            lo, hi = 0.0, 60.0
        # Special FICO missing codes (< 0) mapped to public midpoint (eps=0)
        mid = 0.5 * (lo + hi)
        v[v < 0] = mid
        v = np.clip(v, lo, hi)
        X_list.append((2.0 * (v - lo) / (hi - lo) - 1.0)[:, None])
    X_all = np.hstack(X_list)

    idx = np.arange(len(df))
    idx_tv, idx_te = train_test_split(idx, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.15 / 0.85, random_state=seed, stratify=y[idx_tv])
    return X_all[idx_tr], y[idx_tr], X_all[idx_va], y[idx_va], X_all[idx_te], y[idx_te]


def main():
    t0 = time.time()
    print("=== EXP-019D: STRICT RAW-CSV END-TO-END DP PIPELINE (MC3) ===", flush=True)
    loaders = {
        "MIMIC-IV": (load_raw_public_box_mimic, [48, 24], 26, 512),
        "UCI Adult": (load_raw_public_box_adult, [48, 24], 30, 512),
        "FICO HELOC": (load_raw_public_box_heloc, [32, 24], 30, 256),
    }
    res = {}
    for name, (loader, hidden, epochs, bs) in loaders.items():
        X_tr_b, y_tr, X_va_b, y_va, X_te_b, y_te = loader(seed=42)
        X_tr_dp, X_te_dp = dp_standardize_from_public_box(X_tr_b, X_te_b, eps_pre=0.20, delta_pre=1e-6, seed=42)
        n_tr, d = X_tr_dp.shape
        steps = epochs * max(1, n_tr // bs)
        sig = e19b.calibrate_sigma_for_target_eps(n_tr, bs, steps, target_eps_renyi=3.80, delta=9e-6)
        m_e2e = e19b.train_mlp_configurable(
            X_tr_dp, y_tr, X_tr_dp[:100], y_tr[:100], hidden,
            noise_mult=sig, use_rbound=True,
            use_early_stop=False,    # eps_sel = 0!
            use_class_weight=False,  # eps_cw = 0!
            epochs=epochs, batch_size=bs, seed=42,
        )
        eps_tr_r, eps_tr_b = e19b.compute_rdp_and_balle(n_tr, bs, sig, m_e2e["steps"], delta=9e-6)
        eps_tot_r = round(0.20 + eps_tr_r, 2)
        eps_tot_b = round(0.20 + eps_tr_b, 2)

        idx_ev, _ = train_test_split(np.arange(len(X_te_dp)), train_size=min(250, len(X_te_dp)), random_state=42, stratify=y_te)
        pub_zero = np.zeros(d, dtype=np.float64)
        ev, _ = e19b.eval_full_suite(m_e2e["layers"], X_tr_dp, y_tr, X_te_dp, y_te, X_te_dp[idx_ev], pub_zero)
        res[name] = {
            "d": int(d), "n_train": int(n_tr),
            "eps_pre": 0.20, "delta_pre": 1e-6,
            "eps_train_renyi": round(eps_tr_r, 2), "eps_train_balle": round(eps_tr_b, 2), "delta_train": 9e-6,
            "eps_sel": 0.0, "eps_cw": 0.0,
            "eps_total_renyi": eps_tot_r, "eps_total_balle": eps_tot_b, "delta_total": 1e-5,
            "public_baseline": "zero_vector",
            **ev,
        }
        print(f"  [TRUE RAW E2E-DP {name:10s}] d={d} eps_tot={eps_tot_r} (Balle {eps_tot_b}) | AUROC={ev['auroc']:.4f} AUPRC={ev['auprc']:.4f} Brier={ev['brier']:.4f} | Comp={ev['comp5']:.4f} Suff={ev['suff5']:.4f} Stab={ev['stability_rho']:.4f}", flush=True)

    out_path = OUT_DIR / "exp019d_true_raw_e2e_dp.json"
    out_path.write_text(json.dumps({"true_raw_e2e_dp": res, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"=== EXP-019D COMPLETE in {round(time.time() - t0, 1)}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
