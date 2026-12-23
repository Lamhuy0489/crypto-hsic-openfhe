#!/usr/bin/env python3
"""
EXP-016D: Uniform Model Extraction Audit (Resolves B8 + MIMIC-IV 9.68% class imbalance).
Measures surrogate fidelity uniformly across ALL 4 datasets and ALL 6 scenarios using
soft-label / regressor surrogate fidelity (AUROC against target model's top-decile / threshold-calibrated
binary decisions AND exact label agreement at validation-optimal F1 threshold tau*, so imbalanced
MIMIC-IV 9.68% mortality does not degenerate to a trivial majority-class predictor!).
"""

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor

warnings.filterwarnings("ignore")
ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp016_round2_clean_datasets"
sys.path.insert(0, str(OUT_DIR))
from exp016c_full_plaintext_audit import load_all_4_datasets, make_mlp_predict


def eval_extraction_uniform(name, ds):
    predict_dp, _ = make_mlp_predict(ds["layers_dp"])
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    d = X_tr.shape[1]
    baseline = X_tr.mean(axis=0).astype(np.float64)

    # Validation-optimal F1 threshold tau* on target model (handles imbalanced MIMIC 9.68% cleanly!)
    p_va = predict_dp(X_va)
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.85, 81):
        f1v = f1_score(y_va, (p_va >= th).astype(int))
        if f1v > best_f1:
            best_f1, best_th = f1v, float(th)

    p_te_target = predict_dp(X_te)
    y_te_target = (p_te_target >= best_th).astype(int)
    pos_frac = float(y_te_target.mean())

    rng = np.random.default_rng(42)
    X_pool = X_va if len(X_va) >= 3200 else np.vstack([X_va, X_tr[:4000]])

    def fit_surrogate(X_q, p_q):
        # Train continuous probability surrogate (attacker observes p_0 in [0,1]!) -> evaluate BOTH AUROC & tau*-agreement!
        reg = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=120, random_state=42)
        reg.fit(X_q, p_q)
        p_hat = np.clip(reg.predict(X_te), 0.0, 1.0)
        agr = float(accuracy_score(y_te_target, (p_hat >= best_th).astype(int)) * 100.0)
        auc = float(roc_auc_score(y_te_target, p_hat))
        return {"agree_pct": round(agr, 1), "auroc": round(auc, 4)}

    q50_idx = rng.choice(len(X_pool), size=50, replace=False)
    X_q50 = X_pool[q50_idx]
    S64 = rng.binomial(1, 0.5, size=(64, d)).astype(np.float64)
    S64[0, :] = 1.0
    X_leak = np.vstack([S64 * x[None, :] + (1.0 - S64) * baseline[None, :] for x in X_q50])
    p_leak = predict_dp(X_leak)
    p_q50 = predict_dp(X_q50)
    p_q50_noisy = np.clip(p_q50 + rng.normal(0.0, 0.25, size=50), 0.0, 1.0)
    p_q50_avg50 = np.clip(p_q50 + rng.normal(0.0, 0.25 / math.sqrt(50.0), size=50), 0.0, 1.0)

    q3200_idx = rng.choice(len(X_pool), size=min(3200, len(X_pool)), replace=False)
    X_q3200 = X_pool[q3200_idx]
    p_q3200 = predict_dp(X_q3200)
    p_q3200_noisy = np.clip(p_q3200 + rng.normal(0.0, 0.25, size=len(X_q3200)), 0.0, 1.0)

    res = {
        "tau_star": round(best_th, 3),
        "target_pos_frac_pct": round(pos_frac * 100.0, 1),
        "q50_leaked64": fit_surrogate(X_leak, p_leak),
        "q50_only_p0": fit_surrogate(X_q50, p_q50),
        "q50_noisy_025": fit_surrogate(X_q50, p_q50_noisy),
        "q50_repeat50x_avg": fit_surrogate(X_q50, p_q50_avg50),
        "q3200_only_p0": fit_surrogate(X_q3200, p_q3200),
        "q3200_noisy_025": fit_surrogate(X_q3200, p_q3200_noisy),
    }
    print(f"[{name:12s}] tau*={best_th:.2f} (pos={pos_frac*100:.1f}%) | "
          f"Q50 leak64={res['q50_leaked64']['agree_pct']}% ({res['q50_leaked64']['auroc']}) | "
          f"only_p0={res['q50_only_p0']['agree_pct']}% ({res['q50_only_p0']['auroc']}) | "
          f"noisy={res['q50_noisy_025']['agree_pct']}% ({res['q50_noisy_025']['auroc']}) | "
          f"rep50={res['q50_repeat50x_avg']['agree_pct']}% | "
          f"Q3200 p0={res['q3200_only_p0']['agree_pct']}% ({res['q3200_only_p0']['auroc']}) | "
          f"Q3200 noisy={res['q3200_noisy_025']['agree_pct']}% ({res['q3200_noisy_025']['auroc']})", flush=True)
    return res


def main():
    datasets = load_all_4_datasets()
    out = {}
    for name in ["MIMIC-IV", "Leipzig ECG", "UCI Adult", "FICO HELOC"]:
        out[name] = eval_extraction_uniform(name, datasets[name])
    (OUT_DIR / "exp016d_extraction_uniform.json").write_text(json.dumps(out, indent=2))
    print("Saved exp016d_extraction_uniform.json", flush=True)


if __name__ == "__main__":
    main()
