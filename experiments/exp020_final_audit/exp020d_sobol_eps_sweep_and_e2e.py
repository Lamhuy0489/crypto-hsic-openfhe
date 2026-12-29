#!/usr/bin/env python3
"""
EXP-020D: Re-run Table 12 (MC8 eps-sweep) and Table 13 (MC3 raw-CSV E2E DP)
using pure binarized scrambled Sobol masks (m=512, S[0]=1, S[1]=0) so 100% of manuscript tables
share the exact same mask generator cleanly.
"""

import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import qmc

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp020_final_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/exp019_major_revision"))
import exp019b_dp_sweep_ablation_and_e2e_dp as e19b
import exp019d_true_raw_e2e_dp as e19d


def gen_sobol_pure(d: int, m: int, seed: int) -> np.ndarray:
    pow2 = 1
    while pow2 < m:
        pow2 *= 2
    pts = qmc.Sobol(d=d, scramble=True, seed=seed).random(n=pow2)[:m]
    S = (pts >= 0.5).astype(np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    return S


# Monkey-patch both modules cleanly to use pure binarized scrambled Sobol
e19b.gen_antithetic_mask = gen_sobol_pure
e19d.gen_antithetic_mask = gen_sobol_pure


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["1", "2", "all"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    out_path = OUT_DIR / "exp020d_sobol_eps_sweep_and_e2e.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {
        "mask_type": "pure_scrambled_sobol",
        "sweep_config_meta": {},
        "mc8_eps_sweep_sobol": {},
        "mc3_true_raw_e2e_dp_sobol": {},
    }
    print(f"=== EXP-020D (part={args.part}): PURE-SOBOL EPSILON SWEEP (TABLE 12) + RAW E2E DP (TABLE 13) ===", flush=True)

    # 1. Run pure-Sobol true raw-CSV E2E DP (fast ~40s) in part 1/all
    if args.part in ("1", "all"):
        orig_e19d_out = e19d.OUT_DIR
        e19d.OUT_DIR = OUT_DIR
        e19d.main()
        e19d_data = json.loads((OUT_DIR / "exp019d_true_raw_e2e_dp.json").read_text())
        (OUT_DIR / "exp019d_true_raw_e2e_dp.json").unlink(missing_ok=True)
        e19d.OUT_DIR = orig_e19d_out
        out["mc3_true_raw_e2e_dp_sobol"] = e19d_data
        out_path.write_text(json.dumps(out, indent=2))

    # 2. Run pure-Sobol MC8 epsilon sweep (same exact config as exp019b Part 2, with epochs & C explicitly logged)
    import pandas as pd
    from sklearn.model_selection import train_test_split

    configs = {}
    if args.part in ("1", "all"):
        all_ds = e19b.e16.load_all_4_datasets()
        all_ds.pop("Leipzig ECG", None)
        configs["MIMIC-IV"] = {
            "X_tr": all_ds["MIMIC-IV"]["X_train"], "y_tr": all_ds["MIMIC-IV"]["y_train"],
            "X_va": all_ds["MIMIC-IV"]["X_val"], "y_va": all_ds["MIMIC-IV"]["y_val"],
            "X_te": all_ds["MIMIC-IV"]["X_test"], "y_te": all_ds["MIMIC-IV"]["y_test"],
            "hidden": [48, 24], "epochs": 26, "batch_size": 512, "l2_proj": None,
        }
        configs["UCI Adult"] = {
            "X_tr": all_ds["UCI Adult"]["X_train"], "y_tr": all_ds["UCI Adult"]["y_train"],
            "X_va": all_ds["UCI Adult"]["X_val"], "y_va": all_ds["UCI Adult"]["y_val"],
            "X_te": all_ds["UCI Adult"]["X_test"], "y_te": all_ds["UCI Adult"]["y_test"],
            "hidden": [48, 24], "epochs": 30, "batch_size": 512, "l2_proj": None,
        }
        configs["FICO HELOC"] = {
            "X_tr": all_ds["FICO HELOC"]["X_train"], "y_tr": all_ds["FICO HELOC"]["y_train"],
            "X_va": all_ds["FICO HELOC"]["X_val"], "y_va": all_ds["FICO HELOC"]["y_val"],
            "X_te": all_ds["FICO HELOC"]["X_test"], "y_te": all_ds["FICO HELOC"]["y_test"],
            "hidden": [32, 24], "epochs": 30, "batch_size": 256, "l2_proj": None,
        }
    if args.part in ("2", "all"):
        df_ecg = pd.read_csv(e19b.p1.ECG_CSV)
        p1_json = json.loads((ROOT / "experiments/exp017_round3_final_audit/ecg18/part1_train_cv_xai.json").read_text())
        cols18 = p1_json["outer_18waveform_features"]
        sp_ecg = p1_json["outer_split"]
        ecg_fd = e19b.p1.fit_transform_18(
            df_ecg[df_ecg["subject_id"].isin(sp_ecg["train_subjects"])].reset_index(drop=True),
            df_ecg[df_ecg["subject_id"].isin(sp_ecg["val_subjects"])].reset_index(drop=True),
            df_ecg[df_ecg["subject_id"].isin(sp_ecg["test_subjects"])].reset_index(drop=True),
            cols18,
        )
        del df_ecg
        gc.collect()
        configs["Leipzig ECG"] = {
            "X_tr": ecg_fd["X_train"], "y_tr": ecg_fd["y_train"],
            "X_va": ecg_fd["X_val"], "y_va": ecg_fd["y_val"],
            "X_te": ecg_fd["X_test"], "y_te": ecg_fd["y_test"],
            "hidden": [32, 16], "epochs": 18, "batch_size": 512, "l2_proj": e19b.p1.L2_PROJ,
        }

    eps_targets = [0.5, 1.0, 2.0, 4.0, 8.0]
    for name, cfg in configs.items():
        t_ds = time.time()
        X_tr, y_tr, X_va, y_va, X_te, y_te = cfg["X_tr"], cfg["y_tr"], cfg["X_va"], cfg["y_va"], cfg["X_te"], cfg["y_te"]
        idx_ev, _ = train_test_split(np.arange(len(X_te)), train_size=min(250, len(X_te)), random_state=42, stratify=y_te)
        X_ev = X_te[idx_ev]
        base = X_tr.mean(axis=0).astype(np.float64)
        steps_est = cfg["epochs"] * max(1, len(X_tr) // cfg["batch_size"])
        out["sweep_config_meta"][name] = {"epochs": cfg["epochs"], "batch_size": cfg["batch_size"], "steps": steps_est, "clip_norm": 5.0, "seed": 42}

        ds_sweep = {}
        m_ndp = e19b.train_mlp_configurable(
            X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=0.0, use_rbound=True,
            l2_proj=cfg["l2_proj"], epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42
        )
        ev_ndp, top5_ndp = e19b.eval_full_suite(m_ndp["layers"], X_tr, y_tr, X_te, y_te, X_ev, base, None)
        ds_sweep["Non-DP"] = {"target_eps": None, "eps_renyi": None, "eps_balle": None, "delta": None, "sigma": 0.0, "clip_norm": None, **ev_ndp}

        for eps_t in eps_targets:
            sig = e19b.calibrate_sigma_for_target_eps(len(X_tr), cfg["batch_size"], steps_est, target_eps_renyi=eps_t, delta=1e-5)
            m_dp = e19b.train_mlp_configurable(
                X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=sig, use_rbound=True,
                l2_proj=cfg["l2_proj"], epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42
            )
            ev_dp, _ = e19b.eval_full_suite(m_dp["layers"], X_tr, y_tr, X_te, y_te, X_ev, base, top5_ndp)
            ds_sweep[f"eps_{eps_t}"] = {
                "target_eps": eps_t, "eps_renyi": round(m_dp["eps_renyi"], 2), "eps_balle": round(m_dp["eps_balle"], 2),
                "delta": 1e-5, "sigma": sig, "clip_norm": 5.0, **ev_dp,
            }
        out["mc8_eps_sweep_sobol"][name] = ds_sweep
        out["elapsed_s"] = round(time.time() - t0, 1)
        out_path.write_text(json.dumps(out, indent=2))
        print(f"  [{name}] pure-Sobol MC8 sweep done in {time.time()-t_ds:.1f}s (T={steps_est})", flush=True)

    print(f"\n=== EXP-020D (part={args.part}) SAVED to {out_path} in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
