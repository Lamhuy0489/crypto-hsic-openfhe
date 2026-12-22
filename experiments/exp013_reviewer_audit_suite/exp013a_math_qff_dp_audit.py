#!/usr/bin/env python3
"""
EXP-013a: Exact Mathematical, QFF Truncation, x_base=0, sigma_x Invariance,
and DP-SGD Hyperparameter Audit across all 4 datasets.
"""
import json, math, os, sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import comb, logsumexp
from scipy.stats import spearmanr

ROOT = Path("/home/antigravity/hsic-he-research")
sys.path.insert(0, str(ROOT / "experiments/exp005_unified_dp_openfhe"))
sys.path.insert(0, str(ROOT / "experiments/exp007_ecg_complete"))
sys.path.insert(0, str(ROOT / "experiments/exp010_adult_complete"))
sys.path.insert(0, str(ROOT / "experiments/exp011_heloc_complete"))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
def load_mimic_leakfree(seed=42):
    df = pd.read_csv(ROOT / "data/mimic_icu_mortality_cfe_12671.csv")
    y = df["Target_Mortality"].values.astype(np.float32)
    X_df = df.drop(columns=["Target_Mortality"])
    cat_cols = [c for c in ["gender", "race_group"] if c in X_df.columns]
    num_cols = [c for c in X_df.columns if c not in cat_cols]
    idx = np.arange(len(df))
    idx_tv, idx_te = train_test_split(idx, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.15/0.85, random_state=seed, stratify=y[idx_tv])
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore").fit(X_df.iloc[idx_tr][cat_cols])
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit(X_df.iloc[idx_tr][num_cols])
    tf = lambda ii: np.hstack([np.clip(qt.transform(X_df.iloc[ii][num_cols]), -4.5, 4.5), ohe.transform(X_df.iloc[ii][cat_cols])]).astype(np.float32)
    return {"X_train": tf(idx_tr), "y_train": y[idx_tr], "X_val": tf(idx_va), "y_val": y[idx_va], "X_test": tf(idx_te), "y_test": y[idx_te], "feature_names": num_cols + list(ohe.get_feature_names_out(cat_cols))}
from exp007a_train_ecg import load_and_split_ecg
from exp010a_train_adult import load_adult_leakfree
from exp011a_train_heloc import load_heloc_leakfree


def rdp_sgm(alpha: int, q: float, sigma: float) -> float:
    terms = [
        math.log(comb(alpha, k, exact=False))
        + (k * math.log(q) if k > 0 else 0.0)
        + ((alpha - k) * math.log(1.0 - q) if alpha > k else 0.0)
        + (k * (k - 1)) / (2.0 * sigma * sigma)
        for k in range(alpha + 1)
    ]
    return float(logsumexp(terms)) / (alpha - 1.0)


def eps_mironov_and_balle(n_train: int, batch_size: int, sigma: float, steps: int, delta: float = 1e-5):
    q = batch_size / float(n_train)
    mironov, balle = [], []
    for a in range(2, 65):
        rdp = steps * rdp_sgm(a, q, sigma)
        mironov.append(rdp + math.log(1.0 / delta) / (a - 1.0))
        balle.append(
            rdp
            + math.log((a - 1.0) / a)
            - (math.log(delta) + math.log(a)) / (a - 1.0)
        )
    return q, float(min(mironov)), float(min(balle))


def extract_layers(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "layers" in ck:
        return [{"W": np.asarray(l["W"], dtype=np.float64), "b": np.asarray(l["b"], dtype=np.float64)} for l in ck["layers"]], ck
    sd = ck["state_dict"]
    if "linears.0.weight" in sd:
        layers = []
        i = 0
        while f"linears.{i}.weight" in sd:
            layers.append({"W": sd[f"linears.{i}.weight"].numpy().astype(np.float64),
                           "b": sd[f"linears.{i}.bias"].numpy().astype(np.float64)})
            i += 1
        layers.append({"W": sd["out_linear.weight"].numpy().astype(np.float64),
                       "b": sd["out_linear.bias"].numpy().astype(np.float64)})
        return layers, ck
    # fallback folded
    if "folded" in ck:
        return [{"W": np.asarray(l["W"], dtype=np.float64), "b": np.asarray(l["b"], dtype=np.float64)} for l in ck["folded"]], ck
    raise ValueError(f"Unknown ckpt structure: {list(ck.keys())}")


def forward_silu(X: np.ndarray, layers: list) -> np.ndarray:
    h = X.astype(np.float64)
    for li, l in enumerate(layers):
        z = h @ l["W"].T + l["b"]
        if li < len(layers) - 1:
            h = z / (1.0 + np.exp(-np.clip(z, -50, 50)))
        else:
            p = 1.0 / (1.0 + np.exp(-np.clip(z.squeeze(-1), -50, 50)))
    return p


def exact_rbf_hsic(B_pm1: np.ndarray, p: np.ndarray, sx: float = 1.0, sp: float = 0.40) -> np.ndarray:
    m = len(p)
    H = np.eye(m) - np.ones((m, m)) / m
    L = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2.0 * sp * sp))
    HLH = H @ L @ H
    cx = math.exp(-2.0 / (sx * sx))
    Hb = H @ B_pm1  # (m, d)
    # exact binary RBF trace = ((1-cx)/2) * diag(Hb^T L Hb) / (m-1)^2
    return 0.5 * (1.0 - cx) * np.sum(Hb * (L @ Hb), axis=0) / ((m - 1) ** 2)


def sym_qff_hsic(B_pm1: np.ndarray, p: np.ndarray, M_gh: int = 4, sx: float = 1.0, sp: float = 0.40) -> np.ndarray:
    m = len(p)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(M_gh)
    pos = gh_x > 0
    omegas = math.sqrt(2.0) * gh_x[pos] / sp
    weights = 2.0 * gh_w[pos] / math.sqrt(math.pi)
    if M_gh % 2 == 1:
        zero_mask = np.isclose(gh_x, 0.0)
        # w_0 cos(0) is constant -> eliminated by centering H
    Phi_cols = []
    for om, w in zip(omegas, weights):
        s = math.sqrt(w)
        Phi_cols.append(s * np.cos(om * p))
        Phi_cols.append(s * np.sin(om * p))
    Phi = np.column_stack(Phi_cols)  # (m, D=M_gh for even M_gh)
    H_Phi = Phi - Phi.mean(axis=0, keepdims=True)
    Hb = B_pm1 - B_pm1.mean(axis=0, keepdims=True)
    proj = Hb.T @ H_Phi  # (d, D)
    cx = math.exp(-2.0 / (sx * sx))
    return 0.5 * (1.0 - cx) * np.sum(proj * proj, axis=1) / ((m - 1) ** 2)


def eval_comp_suff(x0, layers, scores, baseline, mut_idx, k=5):
    p0 = float(forward_silu(x0[None, :], layers)[0])
    order = [mut_idx[i] for i in np.argsort(-scores[mut_idx])[:k]]
    x_comp = x0.copy(); x_comp[order] = baseline[order]
    p_comp = float(forward_silu(x_comp[None, :], layers)[0])
    x_suff = baseline.copy(); x_suff[order] = x0[order]
    p_suff = float(forward_silu(x_suff[None, :], layers)[0])
    return abs(p0 - p_comp), abs(p0 - p_suff)


def main():
    out = {"dp_params": {}, "qff_kernel_analytic": {}, "cheb_trig_errors": {}, "datasets": {}}

    # 1. Exact DP-SGD parameters audit
    dp_specs = [
        ("MIMIC-IV", 8869, 256, 40, 1.35),
        ("Leipzig ECG", 15022, 512, 35, 1.35),
        ("UCI Adult", 31655, 512, 35, 1.25),
        ("FICO HELOC", 6909, 256, 40, 1.45),
    ]
    for name, n_tr, bs, ep, sig in dp_specs:
        steps = max(1, n_tr // bs) * ep
        q, e_mir, e_bal = eps_mironov_and_balle(n_tr, bs, sig, steps, 1e-5)
        out["dp_params"][name] = {
            "n_train": n_tr, "batch_size": bs, "epochs": ep, "steps_T": steps,
            "q": round(q, 5), "sigma_dp": sig, "clip_C": 1.0, "delta": 1e-5,
            "eps_mironov_2017": round(e_mir, 2), "eps_balle_2020": round(e_bal, 2),
        }

    # 2. Analytic QFF kernel error over delta in [0, 1] for (M_gh, sigma_p)
    deltas = np.linspace(0.0, 1.0, 1001)
    for M_gh in [4, 8, 16]:
        gh_x, gh_w = np.polynomial.hermite.hermgauss(M_gh)
        pos = gh_x > 0
        for sp in [0.40, 0.60, 0.80, 1.00]:
            om = math.sqrt(2.0) * gh_x[pos] / sp
            w = 2.0 * gh_w[pos] / math.sqrt(math.pi)
            k_true = np.exp(-(deltas ** 2) / (2.0 * sp * sp))
            k_approx = np.sum(w[:, None] * np.cos(om[:, None] * deltas[None, :]), axis=0)
            err = k_approx - k_true
            out["qff_kernel_analytic"][f"D{M_gh}_sp{sp:.2f}"] = {
                "max_abs_err_0_1": float(np.max(np.abs(err))),
                "err_at_0.4": float(err[400]),
                "err_at_0.6": float(err[600]),
                "err_at_0.8": float(err[800]),
                "err_at_1.0": float(err[1000]),
                "min_k_approx": float(np.min(k_approx)),
            }

    # 3. Chebyshev polynomial approximation error for cos(omega_2 p), sin(omega_2 p) on [0, 1]
    gh_x, _ = np.polynomial.hermite.hermgauss(4)
    om2 = float(math.sqrt(2.0) * gh_x[gh_x > 0][1] / 0.40)  # ~5.836
    p_grid = np.linspace(0.0, 1.0, 2001)
    for deg in [5, 7, 9, 11, 13]:
        # Chebyshev interpolation on [0, 1]
        k = np.arange(deg + 1)
        nodes = 0.5 * (1.0 + np.cos(np.pi * (2 * k + 1) / (2 * (deg + 1))))
        t_nodes = 2.0 * nodes - 1.0
        t_grid = 2.0 * p_grid - 1.0
        c_cos = np.polynomial.chebyshev.chebfit(t_nodes, np.cos(om2 * nodes), deg)
        c_sin = np.polynomial.chebyshev.chebfit(t_nodes, np.sin(om2 * nodes), deg)
        e_cos = float(np.max(np.abs(np.polynomial.chebyshev.chebval(t_grid, c_cos) - np.cos(om2 * p_grid))))
        e_sin = float(np.max(np.abs(np.polynomial.chebyshev.chebval(t_grid, c_sin) - np.sin(om2 * p_grid))))
        out["cheb_trig_errors"][f"deg_{deg}"] = {"omega2": round(om2, 4), "max_err_cos": e_cos, "max_err_sin": e_sin}

    # 4. Per-dataset empirical delta_p, QFF ablation (D=4/8/16 & sigma_p=0.4/0.8/1.0), sigma_x invariance, x_base=0
    ds_configs = [
        ("MIMIC-IV", load_mimic_leakfree, ROOT / "experiments/exp005_unified_dp_openfhe/best_dp_checkpoint.pt",
         lambda fn: [i for i, f in enumerate(fn) if not (f.startswith("gender") or f.startswith("race_group") or f == "anchor_age")]),
        ("Leipzig ECG", load_and_split_ecg, ROOT / "experiments/exp007_ecg_complete/best_ecg_dp_checkpoint.pt",
         lambda fn: [i for i, f in enumerate(fn) if not (f.startswith("gender") or f == "age")]),
        ("UCI Adult", load_adult_leakfree, ROOT / "experiments/exp010_adult_complete/best_adult_dp_checkpoint.pt",
         lambda fn: [i for i, f in enumerate(fn) if not (f.startswith("sex") or f.startswith("race") or f == "age")]),
        ("FICO HELOC", load_heloc_leakfree, ROOT / "experiments/exp011_heloc_complete/best_heloc_dp_checkpoint.pt",
         lambda fn: list(range(len(fn)))),
    ]

    m = 512
    n_eval = 200
    for ds_name, loader, ckpt_path, mut_fn in ds_configs:
        data = loader(42)
        layers, ck = extract_layers(ckpt_path)
        X_tr, X_te, y_te = data["X_train"], data["X_test"], data["y_test"]
        fnames = data["feature_names"]
        d = X_tr.shape[1]
        mut = mut_fn(fnames)
        imm = set(range(d)) - set(mut)
        base_emp = np.mean(X_tr, axis=0).astype(np.float64)
        base_zero = np.zeros(d, dtype=np.float64)

        # Stratified sample n_eval from test
        rng = np.random.default_rng(42)
        pos_i = np.where(y_te == 1)[0]; neg_i = np.where(y_te == 0)[0]
        n_pos = min(n_eval // 2, len(pos_i)); n_neg = min(n_eval - n_pos, len(neg_i))
        sel = np.concatenate([rng.choice(pos_i, n_pos, replace=False), rng.choice(neg_i, n_neg, replace=False)])

        B = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
        B[0, :] = 1.0
        for ii in imm: B[:, ii] = 1.0
        B_pm1 = 2.0 * B - 1.0

        all_dp_q = []
        ablation = {k: {"rho": [], "top5": [], "comp": [], "suff": []}
                    for k in ["RBF_0.4", "D4_0.4", "D8_0.4", "D16_0.4", "D4_0.8", "D4_1.0", "D4_0.4_xbase0"]}
        sx_diffs = []

        for idx in sel:
            x0 = X_te[idx].astype(np.float64)
            Z_emp = B * x0[None, :] + (1.0 - B) * base_emp[None, :]
            p_emp = forward_silu(Z_emp, layers)
            # pairwise |p_i - p_j| on 128 subsampled pairs for fast exact quantiles
            ps = p_emp[:128]
            dp_abs = np.abs(ps[:, None] - ps[None, :])[np.triu_indices(128, 1)]
            all_dp_q.append(dp_abs)

            h_rbf = exact_rbf_hsic(B_pm1, p_emp, 1.0, 0.40)
            top5_ref = set(np.argsort(-h_rbf[mut])[:5])

            # Check sigma_x invariance on first 10 samples
            if len(sx_diffs) < 10:
                h_sx1 = sym_qff_hsic(B_pm1, p_emp, 4, 1.0, 0.40)[mut]
                h_sx1 /= (np.linalg.norm(h_sx1) + 1e-18)
                for sx_alt in [0.3, 0.5, 2.0, 10.0]:
                    h_alt = sym_qff_hsic(B_pm1, p_emp, 4, sx_alt, 0.40)[mut]
                    h_alt /= (np.linalg.norm(h_alt) + 1e-18)
                    sx_diffs.append(float(np.max(np.abs(h_sx1 - h_alt))))

            # Methods
            configs_run = [
                ("RBF_0.4", h_rbf, base_emp),
                ("D4_0.4", sym_qff_hsic(B_pm1, p_emp, 4, 1.0, 0.40), base_emp),
                ("D8_0.4", sym_qff_hsic(B_pm1, p_emp, 8, 1.0, 0.40), base_emp),
                ("D16_0.4", sym_qff_hsic(B_pm1, p_emp, 16, 1.0, 0.40), base_emp),
                ("D4_0.8", sym_qff_hsic(B_pm1, p_emp, 4, 1.0, 0.80), base_emp),
                ("D4_1.0", sym_qff_hsic(B_pm1, p_emp, 4, 1.0, 1.00), base_emp),
            ]
            # x_base = 0 (public constant)
            Z_zero = B * x0[None, :]  # + (1-B)*0
            p_zero = forward_silu(Z_zero, layers)
            configs_run.append(("D4_0.4_xbase0", sym_qff_hsic(B_pm1, p_zero, 4, 1.0, 0.40), base_zero))

            for cname, sc, base_eval in configs_run:
                rho = float(spearmanr(sc[mut], h_rbf[mut]).statistic)
                if np.isnan(rho): rho = 1.0
                t5 = len(top5_ref & set(np.argsort(-sc[mut])[:5])) / 5.0
                comp, suff = eval_comp_suff(x0, layers, sc, base_eval, mut, k=5)
                ablation[cname]["rho"].append(rho)
                ablation[cname]["top5"].append(t5)
                ablation[cname]["comp"].append(comp)
                ablation[cname]["suff"].append(suff)

        all_dp = np.concatenate(all_dp_q)
        out["datasets"][ds_name] = {
            "n_eval": int(len(sel)),
            "x_base_emp_l2": float(np.linalg.norm(base_emp)),
            "x_base_emp_linf": float(np.max(np.abs(base_emp))),
            "delta_p_dist": {
                "mean": float(np.mean(all_dp)),
                "median": float(np.median(all_dp)),
                "p90": float(np.quantile(all_dp, 0.90)),
                "p95": float(np.quantile(all_dp, 0.95)),
                "max": float(np.max(all_dp)),
                "frac_lt_0.4422": float(np.mean(all_dp < 0.4422)),
                "frac_gt_0.80": float(np.mean(all_dp > 0.80)),
            },
            "sigma_x_invariance_max_diff": float(np.max(sx_diffs)),
            "ablation": {
                k: {mk: round(float(np.mean(mv)), 4) for mk, mv in v.items()}
                for k, v in ablation.items()
            },
        }
        print(f"[{ds_name}] dp_median={out['datasets'][ds_name]['delta_p_dist']['median']:.3f}, "
              f"frac<0.442={out['datasets'][ds_name]['delta_p_dist']['frac_lt_0.4422']:.3f}, "
              f"D4_0.4 rho={out['datasets'][ds_name]['ablation']['D4_0.4']['rho']:.4f}, "
              f"D8_0.4 rho={out['datasets'][ds_name]['ablation']['D8_0.4']['rho']:.4f}, "
              f"D4_0.8 rho={out['datasets'][ds_name]['ablation']['D4_0.8']['rho']:.4f}, "
              f"xbase0 rho={out['datasets'][ds_name]['ablation']['D4_0.4_xbase0']['rho']:.4f}")

    save_p = ROOT / "experiments/exp013_reviewer_audit_suite/exp013a_math_qff_dp_results.json"
    save_p.parent.mkdir(parents=True, exist_ok=True)
    with open(save_p, "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved:", save_p)
    print("\n=== DP PARAMS ===")
    print(json.dumps(out["dp_params"], indent=2))
    print("\n=== CHEB TRIG ERRORS (omega2) ===")
    print(json.dumps(out["cheb_trig_errors"], indent=2))
    print("\n=== QFF KERNEL ANALYTIC ===")
    for k in ["D4_sp0.40", "D8_sp0.40", "D4_sp0.80", "D4_sp1.00"]:
        print(" ", k, out["qff_kernel_analytic"][k])


if __name__ == "__main__":
    main()
