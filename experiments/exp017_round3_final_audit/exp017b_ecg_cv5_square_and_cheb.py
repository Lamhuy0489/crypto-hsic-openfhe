#!/usr/bin/env python3
"""
EXP-017B: Fill the two remaining '---' cells in Table 5 (ECG 5-fold stratified patient-wise CV):
  1. Square-activation MLP (Non-DP) AUROC across the exact same 5 stratified patient folds
  2. DP-SGD Chebyshev deg-15 label agreement (%) across the exact same 5 stratified patient folds
Uses exact same folds, in-fold 18 waveform feature selection, seeds (42+f), and hyperparameters as EXP-017A Part 1.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp017_round3_final_audit/ecg18"
sys.path.insert(0, str(ROOT / "experiments/exp017_round3_final_audit"))

import exp017a_part1_ecg18_train_cv_xai as p1


def main():
    t0 = time.time()
    df = pd.read_csv(p1.ECG_CSV)
    wave_cols = [c for c in df.columns if c not in p1.META_COLS]
    folds5 = p1.make_stratified_subject_folds(df, n_folds=5)

    sq_aucs, dp_aucs, dp_agrees, dp_rmses = [], [], [], []
    for f in range(5):
        te_s = folds5[f]
        va_s = folds5[(f + 1) % 5]
        tr_s = [s for k in range(5) if k not in (f, (f + 1) % 5) for s in folds5[k]]
        df_f_tr = df[df["subject_id"].isin(tr_s)].reset_index(drop=True)
        df_f_va = df[df["subject_id"].isin(va_s)].reset_index(drop=True)
        df_f_te = df[df["subject_id"].isin(te_s)].reset_index(drop=True)

        f_cols18 = p1.select_top18_waveform(df_f_tr, wave_cols, seed=42 + f)
        fd = p1.fit_transform_18(df_f_tr, df_f_va, df_f_te, f_cols18)

        r_sq = p1.train_mlp_18(fd, act="square", noise_mult=0.0, seed=42 + f, epochs=18, batch_size=512, lr=2.5e-3, use_proj=False)
        r_dp = p1.train_mlp_18(fd, act="silu", noise_mult=1.15, seed=42 + f, epochs=18, batch_size=512, lr=3.5e-3, use_proj=True)

        sq_aucs.append(float(r_sq["exact_auroc"]))
        dp_aucs.append(float(r_dp["exact_auroc"]))
        dp_agrees.append(float(r_dp["cheb15_agree_pct"]))
        dp_rmses.append(float(r_dp["cheb15_rmse"]))
        print(
            f"[Fold {f+1}/5] Square_NonDP={r_sq['exact_auroc']:.4f} | "
            f"DP_SiLU={r_dp['exact_auroc']:.4f} | Cheb_Agree={r_dp['cheb15_agree_pct']:.2f}% | RMSE={r_dp['cheb15_rmse']:.4f}",
            flush=True,
        )

    res = {
        "fold_square_nondp_auroc": [round(x, 4) for x in sq_aucs],
        "square_nondp_mean": round(float(np.mean(sq_aucs)), 4),
        "square_nondp_std": round(float(np.std(sq_aucs, ddof=1)), 4),
        "fold_dp_auroc_verify": [round(x, 4) for x in dp_aucs],
        "dp_auroc_verify_mean": round(float(np.mean(dp_aucs)), 4),
        "dp_auroc_verify_std": round(float(np.std(dp_aucs, ddof=1)), 4),
        "fold_dp_cheb_agree_pct": [round(x, 2) for x in dp_agrees],
        "dp_cheb_agree_mean_pct": round(float(np.mean(dp_agrees)), 2),
        "dp_cheb_agree_std_pct": round(float(np.std(dp_agrees, ddof=1)), 2),
        "dp_cheb_rmse_mean": round(float(np.mean(dp_rmses)), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "part4_cv5_square_and_cheb.json"
    out_path.write_text(json.dumps(res, indent=2))
    print("\n=== SAVED ===", out_path)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
