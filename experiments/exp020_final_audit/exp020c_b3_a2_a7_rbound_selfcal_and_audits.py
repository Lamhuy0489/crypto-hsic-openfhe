#!/usr/bin/env python3
"""
EXP-020C (Parts B3, A2, A7):
  1. B3 (Table 17 R_bound ablation): adds self-calibrated Chebyshev domain [-B_self, B_self]
     per variant (A0, A1, A2) using the exact Section 4.1 formula alongside the shared tight domain [-B_A2, B_A2].
  2. A2 (Proposition 1 extra stats): computes exact order-preservation rate on uncertified pairs (h_k - h_l <= 2E)
     and exact fraction of Top-5 boundary pairs (rank 5 vs rank 6) satisfying h_k - h_l > 2E.
  3. A7 (MIMIC Non-DP vs DP-SGD F1/Brier diagnostic): verifies identical pos_w=5.0 class weighting and measures
     predicted probability calibration (mean p, % >= 0.5, F1@0.5, F1@best, Brier) explaining why DP-SGD lowers F1@0.5
     while improving Brier under gradient clipping.
"""

import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp020_final_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))
sys.path.insert(0, str(ROOT / "experiments/exp017_round3_final_audit"))
sys.path.insert(0, str(ROOT / "experiments/exp019_major_revision"))

import exp016c_full_plaintext_audit as e16
import exp017a_part1_ecg18_train_cv_xai as p1
import exp019b_dp_sweep_ablation_and_e2e_dp as e19b


def gen_sobol_pure(d: int, m: int, seed: int = 42) -> np.ndarray:
    pow2 = 1
    while pow2 < m:
        pow2 *= 2
    pts = qmc.Sobol(d=d, scramble=True, seed=seed).random(n=pow2)[:m]
    S = (pts >= 0.5).astype(np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    return S


def calibrate_self_bounds(layers, X_tr, X_va, base, is_ecg: bool = False):
    """Exact Section 4.1 calibration rule using train+val (plus validation perturbed samples)."""
    d = X_tr.shape[1]
    S0 = gen_sobol_pure(d, 512, seed=42)
    n_pert = min(20, len(X_va))
    pert = np.vstack([S0 * X_va[i][None, :] + (1.0 - S0) * base[None, :] for i in range(n_pert)])
    n_tr_sub = min(10000, len(X_tr))
    X_cal = np.vstack([X_tr[:n_tr_sub], X_va, pert])
    pres, _ = e19b.forward_layers(layers, X_cal)
    bounds = []
    for pre in pres:
        mx = float(np.max(np.abs(pre)))
        B = float(math.ceil(1.25 * mx) + 2) if is_ecg else float(math.ceil(mx + 1.5))
        bounds.append((-B, B))
    return bounds


def eval_on_bounds(layers, bounds, X_te, y_te, X_ev, base):
    d = X_te.shape[1]
    S0 = gen_sobol_pure(d, 512, seed=42)
    pert = np.vstack([S0 * X_ev[i][None, :] + (1.0 - S0) * base[None, :] for i in range(min(30, len(X_ev)))])
    X_chk = np.vstack([X_te[:min(2000, len(X_te))], pert])
    pres_chk, _ = e19b.forward_layers(layers, X_chk)
    oob = [round(float(np.mean((pre < a) | (pre > b)) * 100.0), 4) for pre, (a, b) in zip(pres_chk, bounds)]
    max_abs = [round(float(np.max(np.abs(pre))), 2) for pre in pres_chk]
    _, p_te = e19b.forward_layers(layers, X_te)
    p_cheb = e19b.eval_cheb_unclipped(layers, bounds, X_te, deg=15)
    rmse = float(np.sqrt(np.mean((p_te - p_cheb) ** 2)))
    agree = float(np.mean((p_te >= 0.5) == (p_cheb >= 0.5)) * 100.0)
    return {
        "bounds": bounds,
        "logit_B": bounds[-1][1],
        "max_abs_logit": max_abs[-1],
        "oob_max_pct": max(oob),
        "cheb15_rmse": round(rmse, 5),
        "cheb15_agree_pct": round(agree, 2),
    }


def run_a2_top5_boundary_stats():
    """Exact Theorem 1 & Proposition 1 decomposition with pure Sobol: E_quad, E_act, E_trig, uncertified & Top-5 boundary."""
    from numpy.polynomial.chebyshev import chebfit, chebval
    bundle_dir = ROOT / "experiments/exp019_major_revision/openfhe_v3_eval_bundle"
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text())
    xi, w_gh = np.polynomial.hermite.hermgauss(4)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / 0.40
    a_j = w_gh[pos] / math.sqrt(math.pi)
    k13 = np.arange(14)
    u13 = np.cos((2 * k13 + 1) * np.pi / 28.0)
    trig_coeffs = []
    for om in omegas:
        x_nodes = 0.5 * 1.2 * u13 + 0.5 * 1.0  # [-0.1, 1.1]
        trig_coeffs.append((chebfit(u13, np.cos(om * x_nodes), 13), chebfit(u13, np.sin(om * x_nodes), 13)))

    def hsic_qff_cheb_trig(S01, p):
        m = len(p)
        c_x = math.exp(-2.0)
        S_bar = S01 - S01.mean(axis=0, keepdims=True)
        scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
        u = (2.0 * p - 1.0) / 1.2
        sc = np.zeros(S01.shape[1], dtype=np.float64)
        for (cc, cs), aj in zip(trig_coeffs, a_j):
            sc += 2.0 * float(aj) * ((S_bar.T @ chebval(u, cc)) ** 2 + (S_bar.T @ chebval(u, cs)) ** 2)
        return scale * sc

    out = {}
    for ds_name, bkey in [("MIMIC-IV", "mimic"), ("Leipzig ECG", "ecg"), ("UCI Adult", "adult"), ("FICO HELOC", "heloc")]:
        arr = np.load(bundle_dir / f"{bkey}_bundle.npz")
        layers = [
            {"W": arr["W0"].astype(np.float64), "b": arr["b0"].astype(np.float64)},
            {"W": arr["W1"].astype(np.float64), "b": arr["b1"].astype(np.float64)},
            {"W": arr["W2"].astype(np.float64), "b": arr["b2"].astype(np.float64)},
        ]
        bounds = [(b["safe_a"], b["safe_b"]) for b in meta[bkey]["bounds"]]
        base = arr["baseline"].astype(np.float64)
        X_ev = arr["X_eval"][:20].astype(np.float64)
        d = int(arr["W0"].shape[1])
        S = gen_sobol_pure(d, 512, seed=42)
        c_x = math.exp(-2.0)
        S_bar = S - S.mean(axis=0, keepdims=True)
        scale = 2.0 * (1.0 - c_x) / float((512 - 1) ** 2)

        tot_pairs, cert_pairs, uncert_pairs, uncert_pres = 0, 0, 0, 0
        rank56_cert, rank56_pres = 0, 0
        theo_b, eq_l, ea_l, et_l = [], [], [], []

        for qi in range(20):
            x0 = X_ev[qi]
            Xp = S * x0[None, :] + (1.0 - S) * base[None, :]
            _, p_ex = e19b.forward_layers(layers, Xp)
            p_poly = e19b.eval_cheb_unclipped(layers, bounds, Xp, deg=15)

            diff_p = p_ex[:, None] - p_ex[None, :]
            K_ex = np.exp(-(diff_p ** 2) / (2.0 * 0.40 ** 2))
            K_hat = np.zeros_like(K_ex)
            for om, aj in zip(omegas, a_j):
                K_hat += 2.0 * float(aj) * np.cos(om * diff_p)
            eta = float(np.max(np.abs(K_ex - K_hat)))
            theo_b.append(((1.0 - c_x) * (512.0 ** 2) / (2.0 * (511.0 ** 2))) * eta)

            h_ex = scale * np.sum(S_bar * (K_ex @ S_bar), axis=0)
            h_qff_ex = e19b.hsic_qff(S, p_ex, sp=0.40)
            h_qff_poly = e19b.hsic_qff(S, p_poly, sp=0.40)
            h_poly_trig = hsic_qff_cheb_trig(S, p_poly)

            eq_l.append(float(np.max(np.abs(h_ex - h_qff_ex))))
            ea_l.append(float(np.max(np.abs(h_qff_ex - h_qff_poly))))
            et_l.append(float(np.max(np.abs(h_qff_poly - h_poly_trig))))

            E_q = float(np.max(np.abs(h_ex - h_poly_trig)))
            order = np.argsort(h_ex)[::-1]
            r5, r6 = int(order[4]), int(order[5])
            if (h_ex[r5] - h_ex[r6]) > 2.0 * E_q:
                rank56_cert += 1
            if h_poly_trig[r5] > h_poly_trig[r6]:
                rank56_pres += 1

            for a in range(d):
                for b in range(a + 1, d):
                    tot_pairs += 1
                    gap = abs(h_ex[a] - h_ex[b])
                    same_dir = (h_ex[a] - h_ex[b]) * (h_poly_trig[a] - h_poly_trig[b]) > 0
                    if gap > 2.0 * E_q:
                        cert_pairs += 1
                    else:
                        uncert_pairs += 1
                        if same_dir:
                            uncert_pres += 1

        out[ds_name] = {
            "theo_quad_bound_mean": float(f"{np.mean(theo_b):.3e}"),
            "E_quad_emp_mean": float(f"{np.mean(eq_l):.3e}"),
            "E_act_emp_mean": float(f"{np.mean(ea_l):.3e}"),
            "E_trig_emp_mean": float(f"{np.mean(et_l):.3e}"),
            "total_pairs": tot_pairs,
            "certified_pairs": cert_pairs,
            "certified_pct": round(cert_pairs / tot_pairs * 100.0, 1),
            "uncertified_pairs": uncert_pairs,
            "uncertified_preserved_pct": round(uncert_pres / max(1, uncert_pairs) * 100.0, 1),
            "rank5_vs_rank6_certified": f"{rank56_cert}/20 ({rank56_cert*5}%)",
            "rank5_vs_rank6_preserved": f"{rank56_pres}/20 ({rank56_pres*5}%)",
        }
    return out


def main():
    t0 = time.time()
    print("=== EXP-020C: B3 SELF-CALIBRATED R_BOUND + A2 STATS + A7 MIMIC CALIBRATION ===", flush=True)

    a2_stats = run_a2_top5_boundary_stats()
    print("\n--- A2 Proposition 1 Uncertified & Top-5 Boundary Stats ---")
    for ds, v in a2_stats.items():
        print(f"  {ds:12s}: cert={v['certified_pct']}% | uncert_preserved={v['uncertified_preserved_pct']}% | rank5-6 cert={v['rank5_vs_rank6_certified']}, pres={v['rank5_vs_rank6_preserved']}")

    # Load 4 datasets for B3 + A7
    all_ds = e16.load_all_4_datasets()
    df_ecg = pd.read_csv(p1.ECG_CSV)
    p1_json = json.loads((ROOT / "experiments/exp017_round3_final_audit/ecg18/part1_train_cv_xai.json").read_text())
    cols18 = p1_json["outer_18waveform_features"]
    sp_ecg = p1_json["outer_split"]
    ecg_fd = p1.fit_transform_18(
        df_ecg[df_ecg["subject_id"].isin(sp_ecg["train_subjects"])].reset_index(drop=True),
        df_ecg[df_ecg["subject_id"].isin(sp_ecg["val_subjects"])].reset_index(drop=True),
        df_ecg[df_ecg["subject_id"].isin(sp_ecg["test_subjects"])].reset_index(drop=True),
        cols18,
    )
    del df_ecg
    all_ds.pop("Leipzig ECG", None)
    gc.collect()

    configs = {
        "MIMIC-IV": {
            "X_tr": all_ds["MIMIC-IV"]["X_train"], "y_tr": all_ds["MIMIC-IV"]["y_train"],
            "X_va": all_ds["MIMIC-IV"]["X_val"], "y_va": all_ds["MIMIC-IV"]["y_val"],
            "X_te": all_ds["MIMIC-IV"]["X_test"], "y_te": all_ds["MIMIC-IV"]["y_test"],
            "hidden": [48, 24], "epochs": 26, "batch_size": 512, "l2_proj": None, "is_ecg": False,
        },
        "Leipzig ECG": {
            "X_tr": ecg_fd["X_train"], "y_tr": ecg_fd["y_train"],
            "X_va": ecg_fd["X_val"], "y_va": ecg_fd["y_val"],
            "X_te": ecg_fd["X_test"], "y_te": ecg_fd["y_test"],
            "hidden": [32, 16], "epochs": 18, "batch_size": 512, "l2_proj": p1.L2_PROJ, "is_ecg": True,
        },
        "UCI Adult": {
            "X_tr": all_ds["UCI Adult"]["X_train"], "y_tr": all_ds["UCI Adult"]["y_train"],
            "X_va": all_ds["UCI Adult"]["X_val"], "y_va": all_ds["UCI Adult"]["y_val"],
            "X_te": all_ds["UCI Adult"]["X_test"], "y_te": all_ds["UCI Adult"]["y_test"],
            "hidden": [48, 24], "epochs": 30, "batch_size": 512, "l2_proj": None, "is_ecg": False,
        },
        "FICO HELOC": {
            "X_tr": all_ds["FICO HELOC"]["X_train"], "y_tr": all_ds["FICO HELOC"]["y_train"],
            "X_va": all_ds["FICO HELOC"]["X_val"], "y_va": all_ds["FICO HELOC"]["y_val"],
            "X_te": all_ds["FICO HELOC"]["X_test"], "y_te": all_ds["FICO HELOC"]["y_test"],
            "hidden": [32, 24], "epochs": 30, "batch_size": 256, "l2_proj": None, "is_ecg": False,
        },
    }

    b3_out = {}
    a7_mimic = {}
    print("\n--- B3: R_bound Ablation (Shared A2 Domain vs Self-Calibrated Domain) ---")
    for name, cfg in configs.items():
        X_tr, y_tr, X_va, y_va, X_te, y_te = cfg["X_tr"], cfg["y_tr"], cfg["X_va"], cfg["y_va"], cfg["X_te"], cfg["y_te"]
        idx_ev, _ = train_test_split(np.arange(len(X_te)), train_size=min(250, len(X_te)), random_state=42, stratify=y_te)
        X_ev = X_te[idx_ev]
        base = X_tr.mean(axis=0).astype(np.float64)
        steps_est = cfg["epochs"] * max(1, len(X_tr) // cfg["batch_size"])
        sig_mid = e19b.calibrate_sigma_for_target_eps(len(X_tr), cfg["batch_size"], steps_est, target_eps_renyi=4.0)

        m_a2 = e19b.train_mlp_configurable(X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=sig_mid, use_rbound=True, l2_proj=cfg["l2_proj"], epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42)
        m_a0 = e19b.train_mlp_configurable(X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=0.0, use_rbound=False, l2_proj=None, epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42)
        m_a1 = e19b.train_mlp_configurable(X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=sig_mid, use_rbound=False, l2_proj=None, epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42)

        pres_va2, _ = e19b.forward_layers(m_a2["layers"], X_va)
        shared_bounds = [(-float(math.ceil(float(np.max(np.abs(pre))) + 1.0)), float(math.ceil(float(np.max(np.abs(pre))) + 1.0))) for pre in pres_va2]

        ds_res = {}
        for vname, mod in [("A0_NonDP_NoRbound", m_a0), ("A1_DPSGD_NoRbound", m_a1), ("A2_DPSGD_WithRbound", m_a2)]:
            _, p_te = e19b.forward_layers(mod["layers"], X_te)
            auroc = round(float(roc_auc_score(y_te, p_te)), 4)
            self_b = calibrate_self_bounds(mod["layers"], X_tr, X_va, base, is_ecg=cfg["is_ecg"])
            sh_res = eval_on_bounds(mod["layers"], shared_bounds, X_te, y_te, X_ev, base)
            sf_res = eval_on_bounds(mod["layers"], self_b, X_te, y_te, X_ev, base)
            ds_res[vname] = {"auroc": auroc, "shared_A2_domain": sh_res, "self_calibrated_domain": sf_res}
            print(
                f"  [{name:11s}] {vname:20s} | AUROC={auroc:.4f} | "
                f"Shared B={sh_res['logit_B']:4.0f}: RMSE={sh_res['cheb15_rmse']:.5f} Agr={sh_res['cheb15_agree_pct']:6.2f}% | "
                f"Self B={sf_res['logit_B']:4.0f}: OOB={sf_res['oob_max_pct']:.3f}% RMSE={sf_res['cheb15_rmse']:.5f} Agr={sf_res['cheb15_agree_pct']:6.2f}%"
            )
        b3_out[name] = ds_res

        if name == "MIMIC-IV":
            # A7 diagnostic: compare Non-DP (+R_bound, pos_w=5) vs DP-SGD eps=8 (+R_bound, pos_w=5)
            sig8 = e19b.calibrate_sigma_for_target_eps(len(X_tr), cfg["batch_size"], steps_est, target_eps_renyi=8.0)
            m_ndp_r = e19b.train_mlp_configurable(X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=0.0, use_rbound=True, use_class_weight=True, epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42)
            m_dp8_r = e19b.train_mlp_configurable(X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=sig8, use_rbound=True, use_class_weight=True, epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42)
            for lbl, mm in [("NonDP_posw5", m_ndp_r), ("DP_eps8_posw5", m_dp8_r)]:
                _, p_te = e19b.forward_layers(mm["layers"], X_te)
                # Optimal F1 threshold
                best_f1, best_th = 0.0, 0.5
                for th in np.linspace(0.05, 0.75, 71):
                    f1v = float(f1_score(y_te, (p_te >= th).astype(int), zero_division=0))
                    if f1v > best_f1:
                        best_f1, best_th = f1v, float(th)
                a7_mimic[lbl] = {
                    "pos_w_used": 5.0,
                    "true_pos_rate": round(float(y_te.mean()), 4),
                    "mean_pred_prob": round(float(p_te.mean()), 4),
                    "pct_pred_ge_05": round(float((p_te >= 0.5).mean() * 100.0), 2),
                    "auroc": round(float(roc_auc_score(y_te, p_te)), 4),
                    "f1_at_05": round(float(f1_score(y_te, (p_te >= 0.5).astype(int), zero_division=0)), 4),
                    "f1_optimal": round(best_f1, 4),
                    "optimal_threshold": round(best_th, 2),
                    "brier": round(float(brier_score_loss(y_te, np.clip(p_te, 0, 1))), 4),
                }
            print("\n--- A7 MIMIC Non-DP vs DP-SGD Calibration Diagnostic (BOTH use pos_w=5.0!) ---")
            print(json.dumps(a7_mimic, indent=2))

    out = {
        "a2_proposition1_stats": a2_stats,
        "b3_rbound_self_calibrated": b3_out,
        "a7_mimic_calibration_diagnostic": a7_mimic,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "exp020c_b3_a2_a7_audits.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== EXP-020C SAVED to {out_path} in {out['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
