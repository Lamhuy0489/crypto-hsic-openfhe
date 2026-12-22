#!/usr/bin/env python3
"""
EXP-013b: High-Power Plaintext XAI Faithfulness (n_eval=500, 95% Bootstrap CI,
Paired Wilcoxon Signed-Rank Test), ROAR (Remove-And-Retrain Top-5),
Output-Based Attribute Inversion from (p_0, HSIC), and Equal-Budget + Repeated-Query
Layer-4 Model Extraction Audit across all 4 datasets.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

ROOT = Path("/home/antigravity/hsic-he-research")
sys.path.insert(0, str(ROOT / "experiments/exp007_ecg_complete"))
sys.path.insert(0, str(ROOT / "experiments/exp010_adult_complete"))
sys.path.insert(0, str(ROOT / "experiments/exp011_heloc_complete"))

from exp007a_train_ecg import load_and_split_ecg
from exp010a_train_adult import load_adult_leakfree
from exp011a_train_heloc import load_heloc_leakfree


def load_mimic_with_attrs(seed=42):
    df = pd.read_csv(ROOT / "data/mimic_icu_mortality_cfe_12671.csv").dropna().reset_index(drop=True)
    y = df["Target_Mortality"].values.astype(np.float32)
    X_df = df.drop(columns=["Target_Mortality"])
    cat_cols = ["gender", "race_group"]
    num_cols = [c for c in X_df.columns if c not in cat_cols]
    idx = np.arange(len(df))
    idx_tv, idx_te = train_test_split(idx, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.15 / 0.85, random_state=seed, stratify=y[idx_tv])
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore").fit(X_df.iloc[idx_tr][cat_cols])
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit(X_df.iloc[idx_tr][num_cols])
    tf = lambda ii: np.hstack([np.clip(qt.transform(X_df.iloc[ii][num_cols]), -4.5, 4.5), ohe.transform(X_df.iloc[ii][cat_cols])]).astype(np.float32)
    age_med = float(np.median(df.iloc[idx_tr]["anchor_age"].values))
    return {
        "X_train": tf(idx_tr), "y_train": y[idx_tr],
        "X_val": tf(idx_va), "y_val": y[idx_va],
        "X_test": tf(idx_te), "y_test": y[idx_te],
        "feature_names": num_cols + list(ohe.get_feature_names_out(cat_cols)),
        "sens_test": {"age_gt_med": (df.iloc[idx_te]["anchor_age"].values > age_med).astype(int)},
    }


def extract_layers(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "layers" in ck:
        return [{"W": np.asarray(l["W"], dtype=np.float64), "b": np.asarray(l["b"], dtype=np.float64)} for l in ck["layers"]]
    sd = ck["state_dict"]
    if "linears.0.weight" in sd:
        layers, i = [], 0
        while f"linears.{i}.weight" in sd:
            layers.append({"W": sd[f"linears.{i}.weight"].numpy().astype(np.float64),
                           "b": sd[f"linears.{i}.bias"].numpy().astype(np.float64)})
            i += 1
        layers.append({"W": sd["out_linear.weight"].numpy().astype(np.float64),
                       "b": sd["out_linear.bias"].numpy().astype(np.float64)})
        return layers
    return [{"W": np.asarray(l["W"], dtype=np.float64), "b": np.asarray(l["b"], dtype=np.float64)} for l in ck["folded"]]


def forward_silu(X: np.ndarray, layers: list) -> np.ndarray:
    h = X.astype(np.float64)
    for li, l in enumerate(layers):
        z = h @ l["W"].T + l["b"]
        if li < len(layers) - 1:
            h = z / (1.0 + np.exp(-np.clip(z, -50, 50)))
        else:
            return 1.0 / (1.0 + np.exp(-np.clip(z.squeeze(-1), -50, 50)))


# Precompute Sym-QFF D=4 constants (sigma_p=0.40)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(4)
_POS = _GH_X > 0
_OM = math.sqrt(2.0) * _GH_X[_POS] / 0.40
_SW = np.sqrt(2.0 * _GH_W[_POS] / math.sqrt(math.pi))
_CX = math.exp(-2.0)


def qff_phi(p: np.ndarray) -> np.ndarray:
    cols = []
    for om, sw in zip(_OM, _SW):
        cols.append(sw * np.cos(om * p))
        cols.append(sw * np.sin(om * p))
    Phi = np.column_stack(cols)
    return Phi - Phi.mean(axis=0, keepdims=True)


def explain_crypto_hsic(x0, layers, B, B_pm1_c, baseline):
    Z = B * x0[None, :] + (1.0 - B) * baseline[None, :]
    p = forward_silu(Z, layers)
    H_Phi = qff_phi(p)
    proj = B_pm1_c.T @ H_Phi
    return 0.5 * (1.0 - _CX) * np.sum(proj * proj, axis=1) / ((len(p) - 1) ** 2), float(p[0])


def explain_gauss_hsic(x0, layers, eps_noise, mut_mask):
    Z = x0[None, :] + eps_noise * mut_mask[None, :]
    p = forward_silu(Z, layers)
    H_Phi = qff_phi(p)
    # 1D QFF D=4 on Gaussian perturbed features (matches exp004/007/010/011)
    m, d = Z.shape
    scores = np.zeros(d)
    om_x = math.sqrt(2.0) * _GH_X[_POS] / 1.0
    for k in range(d):
        if mut_mask[k] == 0:
            continue
        zk = Z[:, k]
        cols = []
        for om, sw in zip(om_x, _SW):
            cols.append(sw * np.cos(om * zk))
            cols.append(sw * np.sin(om * zk))
        Xk = np.column_stack(cols)
        Xk -= Xk.mean(axis=0, keepdims=True)
        M_mat = Xk.T @ H_Phi
        scores[k] = np.sum(M_mat * M_mat) / ((m - 1) ** 2)
    return scores


def explain_lime(x0, layers, rng, std_tr, mut_mask, n_samples=500):
    d = len(x0)
    noise = rng.normal(0.0, 0.5, size=(n_samples, d)) * std_tr[None, :] * mut_mask[None, :]
    Z = x0[None, :] + noise
    Z[0] = x0
    p = forward_silu(Z, layers)
    dist = np.linalg.norm((Z - x0[None, :]) / (std_tr[None, :] + 1e-6), axis=1)
    kw = 0.75 * math.sqrt(d)
    w = np.exp(-(dist ** 2) / (kw ** 2))
    # Weighted ridge regression
    W_sqrt = np.sqrt(w)[:, None]
    X_aug = np.hstack([Z, np.ones((n_samples, 1))]) * W_sqrt
    y_w = p * W_sqrt[:, 0]
    A = X_aug.T @ X_aug + 1.0 * np.eye(d + 1)
    A[-1, -1] -= 1.0
    coef = np.linalg.solve(A, X_aug.T @ y_w)[:d]
    return np.abs(coef) * mut_mask


def explain_kernelshap(x0, layers, rng, baseline, mut_idx, n_evals=200):
    d = len(x0)
    M_mut = len(mut_idx)
    S = np.zeros((n_evals, M_mut), dtype=np.float64)
    w = np.zeros(n_evals, dtype=np.float64)
    for i in range(n_evals):
        k = int(rng.integers(1, M_mut))
        chosen = rng.choice(M_mut, size=k, replace=False)
        S[i, chosen] = 1.0
        # Shapley kernel weight (capped for stability)
        denom = k * (M_mut - k)
        w[i] = (M_mut - 1.0) / max(denom, 1.0)
    Z = np.tile(baseline, (n_evals, 1))
    # Keep immutable features at x0
    imm = [j for j in range(d) if j not in set(mut_idx)]
    if imm:
        Z[:, imm] = x0[imm]
    for ci, feat_i in enumerate(mut_idx):
        Z[:, feat_i] = np.where(S[:, ci] > 0.5, x0[feat_i], baseline[feat_i])
    p = forward_silu(Z, layers)
    p_base = float(forward_silu(np.where(np.isin(np.arange(d), imm), x0, baseline)[None, :], layers)[0])
    y_shift = p - p_base
    Sw = S * np.sqrt(w)[:, None]
    yw = y_shift * np.sqrt(w)
    A = Sw.T @ Sw + 1e-3 * np.eye(M_mut)
    phi_mut = np.linalg.solve(A, Sw.T @ yw)
    scores = np.zeros(d)
    scores[mut_idx] = np.abs(phi_mut)
    return scores


def eval_4metrics(x0, layers, scores, baseline, mut_idx, k=5):
    p0 = float(forward_silu(x0[None, :], layers)[0])
    order = [mut_idx[i] for i in np.argsort(-scores[mut_idx])[:k]]
    x_c = x0.copy(); x_c[order] = baseline[order]
    comp = abs(p0 - float(forward_silu(x_c[None, :], layers)[0]))
    x_s = baseline.copy()
    imm = [j for j in range(len(x0)) if j not in set(mut_idx)]
    if imm: x_s[imm] = x0[imm]
    x_s[order] = x0[order]
    suff = abs(p0 - float(forward_silu(x_s[None, :], layers)[0]))

    # Deletion & Insertion curves normalized by p0 (same convention as RISE / exp004..011)
    y_ref = 1 if p0 >= 0.5 else 0
    def target_prob(prob):
        return prob if y_ref == 1 else (1.0 - prob)

    del_x = np.tile(x0, (k + 1, 1))
    ins_x = np.tile(baseline, (k + 1, 1))
    if imm: ins_x[:, imm] = x0[imm]
    for step in range(1, k + 1):
        del_x[step, order[:step]] = baseline[order[:step]]
        ins_x[step, order[:step]] = x0[order[:step]]
    del_p = target_prob(forward_silu(del_x, layers))
    ins_p = target_prob(forward_silu(ins_x, layers))
    # Trapezoid AUC on normalized step [0, 1]
    t = np.linspace(0.0, 1.0, k + 1)
    del_auc = float(np.trapezoid(del_p, t))
    ins_auc = float(np.trapezoid(ins_p, t))
    return comp, suff, del_auc, ins_auc


def bootstrap_ci(arr, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=np.float64)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return float(a.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_roar(X_tr, y_tr, X_te, y_te, top5_idx, seed=42):
    Xtr_m = X_tr.copy(); Xte_m = X_te.copy()
    if len(top5_idx) > 0:
        Xtr_m[:, top5_idx] = 0.0
        Xte_m[:, top5_idx] = 0.0
    clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=60, random_state=seed, early_stopping=True)
    clf.fit(Xtr_m, y_tr.astype(int))
    return float(roc_auc_score(y_te.astype(int), clf.predict_proba(Xte_m)[:, 1]))


def main():
    t0 = time.time()
    out = {}

    # Prepare datasets + sensitive attributes
    def prep_ecg():
        d = load_and_split_ecg(42)
        df = pd.read_csv(ROOT / "data/extracted_ecg_features_optimized_20.csv").dropna().reset_index(drop=True)
        idx_te = d["idx_test"]
        age_med = float(np.median(df.iloc[d["idx_train"]]["age"].values))
        d["sens_test"] = {
            "age_gt_med": (df.iloc[idx_te]["age"].values > age_med).astype(int),
            "gender_M": (df.iloc[idx_te]["gender"].astype(str).str.strip() == "M").astype(int).values,
        }
        return d

    def prep_adult():
        d = load_adult_leakfree(42)
        st = d["sens_test"]
        d["sens_test"] = {
            "sex_M": st["sex"].astype(int),
            "race_W": st["race"].astype(int),
            "age_gt40": (st["age"] > 40).astype(int),
        }
        return d

    def prep_heloc():
        d = load_heloc_leakfree(42)
        st = d["sens_test"]
        d["sens_test"] = {
            "ext_risk_hi": st["high_ext_risk"].astype(int),
            "oldest_hi": st["long_credit_hist"].astype(int),
        }
        return d

    ds_list = [
        ("MIMIC-IV", load_mimic_with_attrs, ROOT / "experiments/exp005_unified_dp_openfhe/best_dp_checkpoint.pt",
         lambda fn: [i for i, f in enumerate(fn) if not (f.startswith("gender") or f.startswith("race_group") or f == "anchor_age")]),
        ("Leipzig ECG", prep_ecg, ROOT / "experiments/exp007_ecg_complete/best_ecg_dp_checkpoint.pt",
         lambda fn: [i for i, f in enumerate(fn) if not (f.startswith("gender") or f == "age")]),
        ("UCI Adult", prep_adult, ROOT / "experiments/exp010_adult_complete/best_adult_dp_checkpoint.pt",
         lambda fn: [i for i, f in enumerate(fn) if not (f.startswith("sex") or f.startswith("race") or f == "age")]),
        ("FICO HELOC", prep_heloc, ROOT / "experiments/exp011_heloc_complete/best_heloc_dp_checkpoint.pt",
         lambda fn: list(range(len(fn)))),
    ]

    for ds_name, loader, ckpt_path, mut_fn in ds_list:
        ts = time.time()
        data = loader()
        layers = extract_layers(ckpt_path)
        X_tr, y_tr = data["X_train"], data["y_train"]
        X_te, y_te = data["X_test"], data["y_test"]
        fnames = data["feature_names"]
        d = X_tr.shape[1]
        mut = mut_fn(fnames)
        imm = set(range(d)) - set(mut)
        mut_mask = np.array([1.0 if i in set(mut) else 0.0 for i in range(d)])
        baseline = np.mean(X_tr, axis=0).astype(np.float64)
        std_tr = np.std(X_tr, axis=0).astype(np.float64) + 1e-6

        # Select n_eval = 500 stratified/balanced test samples
        rng = np.random.default_rng(42)
        pos_i = np.where(y_te == 1)[0]; neg_i = np.where(y_te == 0)[0]
        n_pos = min(250, len(pos_i))
        n_neg = min(500 - n_pos, len(neg_i))
        sel = np.concatenate([rng.choice(pos_i, n_pos, replace=False), rng.choice(neg_i, n_neg, replace=False)])

        m = 512
        B = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
        B[0, :] = 1.0
        for ii in imm: B[:, ii] = 1.0
        B_pm1 = 2.0 * B - 1.0
        B_pm1_c = B_pm1 - B_pm1.mean(axis=0, keepdims=True)
        eps_noise = rng.normal(0.0, 0.5, size=(m, d)) * std_tr[None, :]
        eps_noise[0, :] = 0.0

        methods = ["Gauss_HSIC", "LIME", "KernelSHAP", "Crypto_HSIC"]
        res_m = {mn: {"comp": [], "suff": [], "del": [], "ins": []} for mn in methods}
        all_scores = {mn: [] for mn in methods}
        all_p0 = []

        for idx in sel:
            x0 = X_te[idx].astype(np.float64)
            s_ch, p0 = explain_crypto_hsic(x0, layers, B, B_pm1_c, baseline)
            s_gh = explain_gauss_hsic(x0, layers, eps_noise, mut_mask)
            s_lm = explain_lime(x0, layers, rng, std_tr, mut_mask, n_samples=500)
            s_ks = explain_kernelshap(x0, layers, rng, baseline, mut, n_evals=200)
            all_p0.append(p0)
            for mn, sc in [("Gauss_HSIC", s_gh), ("LIME", s_lm), ("KernelSHAP", s_ks), ("Crypto_HSIC", s_ch)]:
                all_scores[mn].append(sc)
                c, sf, dl, ins = eval_4metrics(x0, layers, sc, baseline, mut, k=5)
                res_m[mn]["comp"].append(c); res_m[mn]["suff"].append(sf)
                res_m[mn]["del"].append(dl); res_m[mn]["ins"].append(ins)

        # Bootstrap 95% CIs and paired Wilcoxon p-values (Crypto_HSIC vs each baseline)
        faith_summary = {"n_eval": int(len(sel)), "n_pos": int(n_pos), "n_neg": int(n_neg), "metrics": {}, "wilcoxon_p": {}}
        for mn in methods:
            faith_summary["metrics"][mn] = {}
            for mk in ["comp", "suff", "del", "ins"]:
                mu, lo, hi = bootstrap_ci(res_m[mn][mk])
                faith_summary["metrics"][mn][mk] = {"mean": round(mu, 4), "ci95": [round(lo, 4), round(hi, 4)]}
        for bl in ["Gauss_HSIC", "LIME", "KernelSHAP"]:
            faith_summary["wilcoxon_p"][bl] = {}
            for mk in ["comp", "suff", "del", "ins"]:
                diff = np.array(res_m["Crypto_HSIC"][mk]) - np.array(res_m[bl][mk])
                if np.allclose(diff, 0):
                    pval = 1.0
                else:
                    pval = float(wilcoxon(diff).pvalue)
                faith_summary["wilcoxon_p"][bl][mk] = pval

        # ROAR (Remove-And-Retrain Top-5 globally attributed mutable features)
        base_roar_auc = run_roar(X_tr, y_tr, X_te, y_te, [], seed=42)
        roar_res = {"baseline_auroc": round(base_roar_auc, 4)}
        for mn in ["Crypto_HSIC", "KernelSHAP", "LIME", "Gauss_HSIC"]:
            mean_imp = np.mean(np.vstack(all_scores[mn]), axis=0)
            top5 = [mut[i] for i in np.argsort(-mean_imp[mut])[:5]]
            auc_after = run_roar(X_tr, y_tr, X_te, y_te, top5, seed=42)
            roar_res[mn] = {"auroc_after_drop5": round(auc_after, 4), "auroc_drop": round(base_roar_auc - auc_after, 4)}
        rand_top5 = list(rng.choice(mut, 5, replace=False))
        auc_rand = run_roar(X_tr, y_tr, X_te, y_te, rand_top5, seed=42)
        roar_res["Random_5"] = {"auroc_after_drop5": round(auc_rand, 4), "auroc_drop": round(base_roar_auc - auc_rand, 4)}

        # Output-Based Attribute Inversion from released (p_0, HSIC)
        X_out_feat = np.hstack([np.array(all_p0)[:, None], np.vstack(all_scores["Crypto_HSIC"])[:, mut]])
        # Normalize features for attacker
        X_out_feat = (X_out_feat - X_out_feat.mean(0, keepdims=True)) / (X_out_feat.std(0, keepdims=True) + 1e-8)
        out_inv = {}
        for sname, svals in data["sens_test"].items():
            y_s = np.asarray(svals)[sel]
            if len(np.unique(y_s)) < 2:
                continue
            Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(X_out_feat, y_s, test_size=0.3, random_state=42, stratify=y_s)
            maj = max(np.mean(yi_te == 0), np.mean(yi_te == 1))
            lr_a = LogisticRegression(max_iter=500).fit(Xi_tr, yi_tr)
            rf_a = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(Xi_tr, yi_tr)
            acc = max(accuracy_score(yi_te, lr_a.predict(Xi_te)), accuracy_score(yi_te, rf_a.predict(Xi_te)))
            auc = max(roc_auc_score(yi_te, lr_a.predict_proba(Xi_te)[:, 1]), roc_auc_score(yi_te, rf_a.predict_proba(Xi_te)[:, 1]))
            adv = max(0.0, (acc - maj) / max(1.0 - maj, 1e-6))
            out_inv[sname] = {"majority": round(float(maj), 4), "acc": round(float(acc), 4),
                              "norm_adv_pct": round(float(adv * 100), 1), "auroc": round(float(auc), 4)}

        # Layer-4 Model Extraction: Equal-API-Call (Q=50) vs Equal-Label-Pair Budget (3200 pairs) + Repeated-Query Averaging
        X_pool, y_pool = data["X_val"], data["y_val"]
        p_te_true = forward_silu(X_te, layers)
        y_te_hat = (p_te_true >= 0.5).astype(int)

        def eval_surrogate(Xq, pq):
            # Train surrogate MLP regressor/classifier on soft labels
            clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=150, random_state=42)
            # Soft-label surrogate via Ridge or MLP on thresholded/continuous -> match exp005..011 soft-label PyTorch MSE
            torch.manual_seed(42)
            sur = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
            opt = torch.optim.Adam(sur.parameters(), lr=5e-3)
            xt = torch.from_numpy(Xq.astype(np.float32))
            yt = torch.from_numpy(np.clip(pq, 1e-5, 1.0 - 1e-5).astype(np.float32))
            for _ in range(120):
                opt.zero_grad()
                pred = torch.sigmoid(sur(xt).squeeze(-1))
                loss = ((pred - yt) ** 2).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                p_sur = torch.sigmoid(sur(torch.from_numpy(X_te.astype(np.float32))).squeeze(-1)).numpy()
            ag = float(np.mean((p_sur >= 0.5).astype(int) == y_te_hat))
            auc = float(roc_auc_score(y_te.astype(int), p_sur))
            return round(ag * 100, 1), round(auc, 4)

        # Build Q=50 queries (leaked 64x = 3200 pairs vs masked = 50 pairs) and Equal-Pair budget Q=min(3200, len(X_pool))
        B64 = B[:64]
        q50_idx = rng.choice(len(X_pool), min(50, len(X_pool)), replace=False)
        X_leak = np.vstack([B64 * X_pool[i][None, :] + (1.0 - B64) * baseline[None, :] for i in q50_idx])
        p_leak = forward_silu(X_leak, layers)
        X_m50 = X_pool[q50_idx]
        p_m50 = forward_silu(X_m50, layers)

        # Equal label-pair budget: adversary queries up to 3200 distinct points (using X_val + synthetic/train-free pool if X_val < 3200)
        n_eq = 3200
        if len(X_pool) >= n_eq:
            X_eq = X_pool[rng.choice(len(X_pool), n_eq, replace=False)]
        else:
            # Generate realistic Gaussian query pool from N(0, 1) (black-box adversary with no train data)
            extra = rng.normal(0.0, 1.0, size=(n_eq - len(X_pool), d)).astype(np.float32)
            X_eq = np.vstack([X_pool, extra])
        p_eq = forward_silu(X_eq, layers)

        # Repeated-query averaging against sigma_out = 0.25 at Q=50
        rep_res = {}
        for K_rep in [1, 10, 50]:
            noise_avg = rng.normal(0.0, 0.25, size=(len(X_m50), K_rep)).mean(axis=1)
            ag_r, auc_r = eval_surrogate(X_m50, p_m50 + noise_avg)
            rep_res[f"K{K_rep}"] = {"agree_pct": ag_r, "auroc": auc_r}

        ag_l, auc_l = eval_surrogate(X_leak, p_leak)
        ag_m50, auc_m50 = eval_surrogate(X_m50, p_m50)
        ag_eq, auc_eq = eval_surrogate(X_eq, p_eq)
        ag_eq_opt, auc_eq_opt = eval_surrogate(X_eq, p_eq + rng.normal(0.0, 0.25, size=len(X_eq)))

        ext_summary = {
            "leaked_64x_Q50_3200pairs": {"agree_pct": ag_l, "auroc": auc_l},
            "masked_Q50_50pairs": {"agree_pct": ag_m50, "auroc": auc_m50},
            "masked_equal_budget_Q3200_3200pairs": {"agree_pct": ag_eq, "auroc": auc_eq},
            "masked_opt025_Q3200_3200pairs": {"agree_pct": ag_eq_opt, "auroc": auc_eq_opt},
            "repeated_query_averaging_Q50_opt025": rep_res,
        }

        out[ds_name] = {
            "faithfulness_n500": faith_summary,
            "roar_top5": roar_res,
            "output_attribute_inversion": out_inv,
            "extraction_equal_budget": ext_summary,
        }
        print(f"[{ds_name}] done in {time.time()-ts:.1f}s | "
              f"Suff@5 CH={faith_summary['metrics']['Crypto_HSIC']['suff']['mean']} vs KS={faith_summary['metrics']['KernelSHAP']['suff']['mean']} "
              f"(p={faith_summary['wilcoxon_p']['KernelSHAP']['suff']:.2e}) | "
              f"ROAR drop CH={roar_res['Crypto_HSIC']['auroc_drop']} KS={roar_res['KernelSHAP']['auroc_drop']} Rand={roar_res['Random_5']['auroc_drop']} | "
              f"Ext eq3200={ag_eq}% (Opt={ag_eq_opt}%) K50={rep_res['K50']['agree_pct']}%", flush=True)

    save_p = ROOT / "experiments/exp013_reviewer_audit_suite/exp013b_xai_n500_roar_security.json"
    with open(save_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nAll done in {time.time()-t0:.1f}s -> {save_p}")


if __name__ == "__main__":
    main()
