#!/usr/bin/env python3
"""
Builds the strictly quintile-stratified n=50 OpenFHE eval bundle for EXP-019 (MC10).
For each of the 4 datasets (mimic, ecg, adult, heloc):
  - Loads exact deployed DP-SGD weights & bounds from existing openfhe_a5_eval_bundle.
  - Evaluates exact predicted probabilities on the held-out test set.
  - Partitions the test set into 5 predicted-probability quintiles (0-20%, ..., 80-100%).
  - Samples 10 queries per quintile (seed=42) and interleaves them cyclically [q0, q1, q2, q3, q4, ...],
    so:
      - First 5 queries cover all 5 quintiles (1 each) -> Deep+Flood feasibility / Lite decoupling
      - First 20 queries cover all 5 quintiles (4 each) -> Flood, Deep, KernelSHAP-CKKS
      - All 50 queries cover all 5 quintiles (10 each) -> Expanded Base benchmark!
  - Eliminates any possibility of favorable-case selection bias (MC10).
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/antigravity/hsic-he-research")
OLD_BUNDLE = ROOT / "experiments/exp016_round2_clean_datasets/openfhe_a5_eval_bundle"
NEW_BUNDLE = ROOT / "experiments/exp019_major_revision/openfhe_v3_eval_bundle"
NEW_BUNDLE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))
sys.path.insert(0, str(ROOT / "experiments/exp017_round3_final_audit"))

import exp016c_full_plaintext_audit as e16
import exp017a_part1_ecg18_train_cv_xai as p1


def pred_2layer(arr, X):
    h = X.astype(np.float64)
    for k in [0, 1]:
        pre = h @ arr[f"W{k}"].T + arr[f"b{k}"]
        h = pre / (1.0 + np.exp(-np.clip(pre, -50.0, 50.0)))
    lg = (h @ arr["W2"].T + arr["b2"]).squeeze(-1)
    return 1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0)))


def quintile_stratified_indices(probs: np.ndarray, n_total: int = 50, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_bins = 5
    per_bin = n_total // n_bins
    order = np.argsort(probs)
    bins = np.array_split(order, n_bins)
    picked_per_bin = []
    for b in bins:
        pick = rng.choice(b, size=min(per_bin, len(b)), replace=False)
        picked_per_bin.append(pick)
    # Interleave cyclically [q0_0, q1_0, q2_0, q3_0, q4_0, q0_1, ...]
    interleaved = []
    for k in range(per_bin):
        for bi in range(n_bins):
            interleaved.append(int(picked_per_bin[bi][k]))
    return np.array(interleaved, dtype=np.int64)


def main():
    all_ds = e16.load_all_4_datasets()
    df_ecg = pd.read_csv(p1.ECG_CSV)
    p1_json = json.loads((ROOT / "experiments/exp017_round3_final_audit/ecg18/part1_train_cv_xai.json").read_text())
    cols18 = p1_json["outer_18waveform_features"]
    sp_ecg = p1_json["outer_split"]
    df_e_tr = df_ecg[df_ecg["subject_id"].isin(sp_ecg["train_subjects"])].reset_index(drop=True)
    df_e_va = df_ecg[df_ecg["subject_id"].isin(sp_ecg["val_subjects"])].reset_index(drop=True)
    df_e_te = df_ecg[df_ecg["subject_id"].isin(sp_ecg["test_subjects"])].reset_index(drop=True)
    ecg_fd = p1.fit_transform_18(df_e_tr, df_e_va, df_e_te, cols18)

    test_pools = {
        "mimic": (all_ds["MIMIC-IV"]["X_test"], all_ds["MIMIC-IV"]["y_test"]),
        "ecg": (ecg_fd["X_test"], ecg_fd["y_test"]),
        "adult": (all_ds["UCI Adult"]["X_test"], all_ds["UCI Adult"]["y_test"]),
        "heloc": (all_ds["FICO HELOC"]["X_test"], all_ds["FICO HELOC"]["y_test"]),
    }

    meta = json.loads((OLD_BUNDLE / "bundle_meta.json").read_text())
    meta["sampling_protocol"] = "5-quintile predicted-probability stratified sampling (10/quintile, cyclically interleaved, seed=42)"

    for bkey, (X_te, y_te) in test_pools.items():
        old_arr = dict(np.load(OLD_BUNDLE / f"{bkey}_bundle.npz"))
        probs = pred_2layer(old_arr, X_te)
        idx50 = quintile_stratified_indices(probs, n_total=50, seed=42)
        p50 = probs[idx50]
        old_arr["X_eval"] = X_te[idx50].astype(np.float32)
        old_arr["y_eval"] = y_te[idx50].astype(np.float32)
        old_arr["p_eval_quintile"] = np.array([i % 5 for i in range(50)], dtype=np.int64)
        np.savez_compressed(NEW_BUNDLE / f"{bkey}_bundle.npz", **old_arr)
        meta[bkey]["n_eval_stratified"] = 50
        meta[bkey]["p_eval_quantiles"] = [round(float(np.quantile(p50, q)), 4) for q in [0.0, 0.25, 0.5, 0.75, 1.0]]
        print(f"  [{bkey:5s}] X_eval={old_arr['X_eval'].shape}, p_quantiles={meta[bkey]['p_eval_quantiles']}")

    (NEW_BUNDLE / "bundle_meta.json").write_text(json.dumps(meta, indent=2))
    (NEW_BUNDLE / "dataset-metadata.json").write_text(json.dumps({
        "title": "Crypto HSIC v2 Eval Bundle",
        "id": "lamhuy8904/crypto-hsic-v2-eval-bundle",
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2))
    print("Saved v3 stratified n=50 bundle to", NEW_BUNDLE)


if __name__ == "__main__":
    main()
