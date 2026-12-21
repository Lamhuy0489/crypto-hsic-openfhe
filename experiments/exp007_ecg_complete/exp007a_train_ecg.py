#!/usr/bin/env python3
"""
EXP-007A: Leak-Free Multi-Seed Training & Strictly DP-Compliant DP-SGD on Leipzig ECG (20 features).

Dataset: extracted_ecg_features_optimized_20.csv (21,460 beats, 3.00% Abnormal / 97.00% Normal).
Strict Methodology:
  - 70/15/15 stratified split FIRST; QuantileTransformer + OneHotEncoder fit STRICTLY on train.
  - NO SMOTE (preserves strict per-sample DP-SGD accounting & eliminates synthetic leakage).
  - Handles 3% class imbalance cleanly via per-sample weighted BCEWithLogitsLoss (pos_weight=10.0),
    which is 100% compatible with per-sample gradient clipping (C=1.0) & Mironov (2019) RDP Accountant!
  - Evaluates 4 regimes across 3 seeds [42, 102, 202] (width <= 32 -> fits N_BLK=32 Block-SIMD!):
      1. ECG_Legacy_SquareMLP   (20 -> 32 -> 16 -> 1, x^2, Non-DP)
      2. ECG_NonDP_Bounded_SiLU (20 -> 32 -> 16 -> 1, No-BN, Bounded SiLU)
      3. ECG_DPSGD_Mod          (20 -> 32 -> 16 -> 1, No-BN DP-SGD, noise=0.90)
      4. ECG_DPSGD_Strict       (20 -> 32 -> 16 -> 1, No-BN DP-SGD, noise=1.35)
"""

import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

import sys
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp001_mimic_arch_search")
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp005_unified_dp_openfhe")
from train_and_search import HEFriendlyMLP, np_act, run_chebyshev_twin, run_folded_and_profile
from train_dpsgd_bounded import compute_dp_epsilon

torch.set_num_threads(os.cpu_count() or 2)

ROOT = Path("/home/antigravity/hsic-he-research")
DATA_PATH = ROOT / "data" / "extracted_ecg_features_optimized_20.csv"
OUT_DIR = ROOT / "experiments" / "exp007_ecg_complete"
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 102, 202]
CLIP_VAL = 4.5
DELTA = 1e-5
CLIP_NORM = 1.0
BATCH_SIZE = 512   # Larger batch for 21k rows -> faster DP-SGD + tight epsilon!
EPOCHS = 35
POS_WEIGHT = 10.0  # Clean per-sample class weight for 3% minority arrhythmia class
HIDDEN_LIMIT = 3.5
LOGIT_LIMIT = 5.5
LAMBDA_H = 0.08
LAMBDA_Y = 0.03


def load_and_split_ecg(seed: int):
    df = pd.read_csv(DATA_PATH).dropna().reset_index(drop=True)
    y = df["Target_Abnormal"].values.astype(np.float32)
    X_df = df.drop(columns=["Target_Abnormal"])

    cat_cols = ["gender"]
    num_cols = [c for c in X_df.columns if c not in cat_cols]

    idx_all = np.arange(len(df))
    idx_tv, idx_test = train_test_split(idx_all, test_size=0.15, random_state=seed, stratify=y)
    idx_train, idx_val = train_test_split(idx_tv, test_size=0.15 / 0.85, random_state=seed, stratify=y[idx_tv])

    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    ohe.fit(X_df.iloc[idx_train][cat_cols])

    qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(idx_train)), random_state=seed)
    qt.fit(X_df.iloc[idx_train][num_cols])

    def transform(indices):
        num_t = np.clip(qt.transform(X_df.iloc[indices][num_cols]), -CLIP_VAL, CLIP_VAL)
        cat_t = ohe.transform(X_df.iloc[indices][cat_cols])
        return np.hstack([num_t, cat_t]).astype(np.float32)

    feature_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
    return {
        "X_train": transform(idx_train),
        "y_train": y[idx_train],
        "X_val": transform(idx_val),
        "y_val": y[idx_val],
        "X_test": transform(idx_test),
        "y_test": y[idx_test],
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "feature_names": feature_names,
    }


def find_best_f1_threshold(y_true, probs):
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.15, 0.90, 31):
        f1 = f1_score(y_true, (probs >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    return best_th


def train_ecg_regime(regime_name: str, act: str, noise_multiplier: float, use_bounds: bool, data: dict, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr = torch.from_numpy(data["X_train"])
    y_tr = torch.from_numpy(data["y_train"])
    X_va = torch.from_numpy(data["X_val"])
    y_va = data["y_val"]
    X_te = torch.from_numpy(data["X_test"])
    y_te = data["y_test"]
    n_train, in_dim = X_tr.shape
    hidden_dims = (32, 16)

    model = HEFriendlyMLP(in_dim, hidden_dims, act=act, use_bn=False, dropout=0.0)
    lr = 4e-3 if noise_multiplier > 0 else (1.5e-3 if act == "square" else 3e-3)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4 if noise_multiplier == 0 else 0.0)
    param_names = [n for n, _ in model.named_parameters()]

    pos_w = torch.tensor(POS_WEIGHT, dtype=torch.float32)

    def single_sample_loss(params, x_i, y_i):
        h = x_i
        pre_pen = 0.0
        for lidx in range(len(hidden_dims)):
            pre = torch.mv(params[f"linears.{lidx}.weight"], h) + params[f"linears.{lidx}.bias"]
            if use_bounds:
                pre_pen = pre_pen + torch.relu(torch.abs(pre) - HIDDEN_LIMIT).pow(2).mean()
            h = pre * pre if act == "square" else torch.nn.functional.silu(pre)
        logit = (torch.mv(params["out_linear.weight"], h) + params["out_linear.bias"]).squeeze(0)
        y_pen = torch.relu(torch.abs(logit) - LOGIT_LIMIT).pow(2) if use_bounds else 0.0
        loss_bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, y_i, pos_weight=pos_w)
        return loss_bce + LAMBDA_H * pre_pen + LAMBDA_Y * y_pen

    grad_fn = torch.func.vmap(torch.func.grad(single_sample_loss), in_dims=(None, 0, 0))

    steps = 0
    best_val_ap = -1.0
    best_state = None
    rng = np.random.default_rng(seed)

    for ep in range(EPOCHS):
        model.train()
        n_batches = max(1, n_train // BATCH_SIZE)
        for _ in range(n_batches):
            mask = rng.random(n_train) < (BATCH_SIZE / float(n_train))
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            xb, yb = X_tr[idx], y_tr[idx]
            B_eff = len(idx)

            cur_params = dict(model.named_parameters())
            per_sample_grads = grad_fn(cur_params, xb, yb)

            if noise_multiplier > 0.0:
                sq_norms = torch.zeros(B_eff, dtype=torch.float32)
                for name in param_names:
                    sq_norms += per_sample_grads[name].reshape(B_eff, -1).pow(2).sum(dim=1)
                norms = torch.sqrt(sq_norms + 1e-12)
                clip_f = torch.clamp(CLIP_NORM / norms, max=1.0)

                optimizer.zero_grad()
                for name, p in model.named_parameters():
                    g = per_sample_grads[name]
                    vs = [B_eff] + [1] * (g.ndim - 1)
                    csum = (g * clip_f.view(*vs)).sum(dim=0)
                    noise = torch.normal(0.0, noise_multiplier * CLIP_NORM, size=csum.shape)
                    p.grad = (csum + noise) / float(BATCH_SIZE)
                optimizer.step()
            else:
                optimizer.zero_grad()
                for name, p in model.named_parameters():
                    p.grad = per_sample_grads[name].mean(dim=0)
                optimizer.step()
            steps += 1

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(X_va)).numpy()
            va_ap = average_precision_score(y_va, va_probs)
        if va_ap > best_val_ap:
            best_val_ap = va_ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    eps_total = compute_dp_epsilon(n_train, BATCH_SIZE, noise_multiplier, steps, DELTA)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_probs = torch.sigmoid(model(X_va)).numpy()
        te_logits = model(X_te).numpy()
        te_probs = np_act("sigmoid", te_logits)

    opt_th = find_best_f1_threshold(y_va, va_probs)

    folded = model.export_folded()
    X_tr_va = np.vstack([data["X_train"], data["X_val"]])
    _, bounds = run_folded_and_profile(folded, X_tr_va)
    for idx_b, b in enumerate(bounds):
        lim = max(5.0 if idx_b < len(bounds) - 1 else 8.0, math.ceil(max(abs(b["min"]), abs(b["max"])) + 1.5))
        b["safe_a"], b["safe_b"] = float(-lim), float(lim)

    cheb_metrics = {}
    for ad, sd in [(13, 13), (15, 15)]:
        _, pc = run_chebyshev_twin(folded, bounds, data["X_test"], act_deg=ad, sigmoid_deg=sd)
        cheb_metrics[f"deg_{ad}_{sd}"] = {
            "auroc": float(roc_auc_score(y_te, pc)),
            "auprc": float(average_precision_score(y_te, pc)),
            "rmse": float(np.sqrt(np.mean((pc - te_probs) ** 2))),
            "agree_th": float(np.mean((pc >= opt_th) == (te_probs >= opt_th))),
        }

    m_exact = {
        "auroc": float(roc_auc_score(y_te, te_probs)),
        "auprc": float(average_precision_score(y_te, te_probs)),
        "f1_opt": float(f1_score(y_te, (te_probs >= opt_th).astype(int), zero_division=0)),
        "acc_opt": float(accuracy_score(y_te, (te_probs >= opt_th).astype(int))),
        "opt_threshold": opt_th,
    }

    ckpt_path = CKPT_DIR / f"{regime_name}_seed{seed}.pt"
    torch.save(
        {
            "arch_name": regime_name,
            "hidden_dims": list(hidden_dims),
            "act": act,
            "use_bn": False,
            "seed": seed,
            "opt_threshold": opt_th,
            "dp_sgd": {
                "enabled": noise_multiplier > 0,
                "noise_multiplier": noise_multiplier,
                "clip_norm": CLIP_NORM,
                "batch_size": BATCH_SIZE,
                "n_train": n_train,
                "total_steps": steps,
                "delta": DELTA,
                "epsilon_total_conservative": eps_total,
            },
            "state_dict": best_state,
            "folded": folded,
            "bounds": bounds,
            "feature_names": data["feature_names"],
            "idx_train": data["idx_train"],
            "idx_val": data["idx_val"],
            "idx_test": data["idx_test"],
            "metrics_exact": m_exact,
            "cheb_metrics": cheb_metrics,
        },
        ckpt_path,
    )

    return {
        "regime": regime_name,
        "seed": seed,
        "epsilon_total": eps_total,
        "exact": m_exact,
        "bounds": [(round(b["min"], 1), round(b["max"], 1), b["safe_a"], b["safe_b"]) for b in bounds],
        "cheb": cheb_metrics,
        "ckpt_path": str(ckpt_path),
    }


def main():
    t0 = time.time()
    regimes = [
        ("ECG_Legacy_SquareMLP", "square", 0.0, False),
        ("ECG_NonDP_Bounded_SiLU", "silu", 0.0, True),
        ("ECG_DPSGD_Mod", "silu", 0.90, True),
        ("ECG_DPSGD_Strict", "silu", 1.35, True),
    ]

    summary = {}
    print("=== EXP-007A: Leipzig ECG (20 features, 3% Abnormal) Leak-Free DP-SGD Training (3 seeds) ===")
    for name, act, nm, ub in regimes:
        runs = []
        for seed in SEEDS:
            data = load_and_split_ecg(seed)
            runs.append(train_ecg_regime(name, act, nm, ub, data, seed))

        aucs = [r["exact"]["auroc"] for r in runs]
        aps = [r["exact"]["auprc"] for r in runs]
        f1s = [r["exact"]["f1_opt"] for r in runs]
        eps = runs[0]["epsilon_total"]
        c15_rmse = np.mean([r["cheb"]["deg_15_15"]["rmse"] for r in runs])
        c15_ag = np.mean([r["cheb"]["deg_15_15"]["agree_th"] for r in runs])
        max_h = max(abs(b[3]) for r in runs for b in r["bounds"][:-1])
        max_y = max(abs(b[3]) for r in runs for b in r["bounds"][-1:])

        summary[name] = {
            "act": act,
            "noise_multiplier": nm,
            "epsilon_delta_1e-5": None if math.isinf(eps) else round(eps, 2),
            "auroc_mean": float(np.mean(aucs)),
            "auroc_std": float(np.std(aucs)),
            "auprc_mean": float(np.mean(aps)),
            "auprc_std": float(np.std(aps)),
            "f1_mean": float(np.mean(f1s)),
            "max_hidden_bound": float(max_h),
            "max_logit_bound": float(max_y),
            "deg_15_15_rmse": float(c15_rmse),
            "deg_15_15_agree": float(c15_ag),
            "runs": runs,
        }
        eps_s = "inf" if math.isinf(eps) else f"{eps:.2f}"
        print(
            f"[{name:22s}] eps={eps_s:>5s} | AUROC={np.mean(aucs):.4f}±{np.std(aucs):.4f} | "
            f"AUPRC={np.mean(aps):.4f} | F1={np.mean(f1s):.4f} | Bounds(H≤{max_h:.0f},Y≤{max_y:.0f}) | "
            f"Cheb(15,15) RMSE={c15_rmse:.2e} ({c15_ag*100:.2f}%)"
        )

    shutil.copy2(CKPT_DIR / "ECG_DPSGD_Strict_seed42.pt", OUT_DIR / "best_ecg_dp_checkpoint.pt")
    with open(OUT_DIR / "ecg_training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Done in {time.time()-t0:.1f}s -> {OUT_DIR / 'ecg_training_summary.json'}")


if __name__ == "__main__":
    main()
