#!/usr/bin/env python3
"""
EXP-015: Comprehensive Reviewer-Audit Revision Suite
Addresses N1 (#18), N8 (#28), N9, N10 (#33), N11 (#38), N12 (#39), #35, #36:
1. Fair Equal-Budget Plaintext XAI (512 model evaluations for ALL 4 methods:
   Crypto-HSIC, KernelSHAP, LIME, Gaussian HSIC) on n_eval=500 across all 4 datasets,
   with 95% bootstrap CIs and Holm-Bonferroni corrected paired Wilcoxon tests.
   Runs BOTH:
     - Mode A (all_masked): ALL features including demographics (age, gender/sex, race) masked
       so demographic bias receives real non-zero attribution scores (fixes N1/#18).
     - Mode B (imm_frozen): Immutable demographics fixed to +1 (for direct comparison with
       existing OpenFHE encrypted logs).
2. ROAR Top-5 over 5 independent random seeds (mean +/- std) + prints exact top-5 feature names
   and set overlaps between Crypto-HSIC and KernelSHAP (fixes N10/#33).
3. Exact 3-seed rank stability across m in {32, 64, 128, 256, 512, 1024} (fixes #35).
4. MIA with Non-DP SiLU control vs DP-SGD across all 4 datasets (Loss MIA, Output (p0, HSIC)
   Classifier MIA, and Reference-Model Calibrated Loss-Ratio MIA) (fixes N11/#38).
5. Apples-to-Apples Attribute Inversion (same n=500 split, same binary targets, same LR & RF
   attackers, same normalized advantage formula) comparing:
     (a) Plaintext x_0 (proxy features excluding sensitive attr; direct x_0 is trivially 100%),
     (b) Plaintext server hidden activations (h1, h2),
     (c) Decrypted output (p0, HSIC) (fixes N12/#39).
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp015_reviewer_revision_suite"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    tf = lambda ii: np.hstack([
        np.clip(qt.transform(X_df.iloc[ii][num_cols]), -4.5, 4.5),
        ohe.transform(X_df.iloc[ii][cat_cols]),
    ]).astype(np.float32)
    age_med = float(np.median(df.iloc[idx_tr]["anchor_age"].values))
    fnames = num_cols + list(ohe.get_feature_names_out(cat_cols))
    return {
        "X_train": tf(idx_tr), "y_train": y[idx_tr],
        "X_val": tf(idx_va), "y_val": y[idx_va],
        "X_test": tf(idx_te), "y_test": y[idx_te],
        "feature_names": fnames,
        "sens_test": {
            "age_gt_med": (df.iloc[idx_te]["anchor_age"].values > age_med).astype(int),
        },
        "sens_cols": {
            "age_gt_med": [fnames.index("anchor_age")],
        },
    }


def prep_ecg(seed=42):
    d = load_and_split_ecg(seed)
    df = pd.read_csv(ROOT / "data/extracted_ecg_features_optimized_20.csv").dropna().reset_index(drop=True)
    idx_te = d["idx_test"]
    age_med = float(np.median(df.iloc[d["idx_train"]]["age"].values))
    fn = d["feature_names"]
    d["sens_test"] = {
        "age_gt_med": (df.iloc[idx_te]["age"].values > age_med).astype(int),
        "gender_M": (df.iloc[idx_te]["gender"].astype(str).str.strip() == "M").astype(int).values,
    }
    d["sens_cols"] = {
        "age_gt_med": [fn.index("age")],
        "gender_M": [i for i, f in enumerate(fn) if f.startswith("gender")],
    }
    return d


def prep_adult(seed=42):
    d = load_adult_leakfree(seed)
    st = d["sens_test"]
    fn = d["feature_names"]
    d["sens_test"] = {
        "sex_M": st["sex"].astype(int),
        "race_W": st["race"].astype(int),
        "age_gt40": (st["age"] > 40).astype(int),
    }
    d["sens_cols"] = {
        "sex_M": [i for i, f in enumerate(fn) if f.startswith("sex")],
        "race_W": [i for i, f in enumerate(fn) if f.startswith("race")],
        "age_gt40": [fn.index("age")],
    }
    return d


def prep_heloc(seed=42):
    d = load_heloc_leakfree(seed)
    st = d["sens_test"]
    fn = d["feature_names"]
    d["sens_test"] = {
        "ext_risk_hi": st["high_ext_risk"].astype(int),
        "oldest_hi": st["long_credit_hist"].astype(int),
    }
    d["sens_cols"] = {
        "ext_risk_hi": [fn.index("ExternalRiskEstimate")],
        "oldest_hi": [fn.index("MSinceOldestTradeOpen")],
    }
    return d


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


def forward_silu_full(X: np.ndarray, layers: list):
    h = X.astype(np.float64)
    hids = []
    for li, l in enumerate(layers):
        z = h @ l["W"].T + l["b"]
        if li < len(layers) - 1:
            h = z / (1.0 + np.exp(-np.clip(z, -50, 50)))
            hids.append(h)
        else:
            logits = z.squeeze(-1)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
            return probs, logits, hids


def forward_silu(X: np.ndarray, layers: list) -> np.ndarray:
    return forward_silu_full(X, layers)[0]


def train_nondp_control(X_tr, y_tr, X_va, y_va, hidden_dims, pos_weight=1.0, epochs=40, batch_size=256, lr=3.5e-3, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = X_tr.shape[1]
    dims = [d] + list(hidden_dims)
    linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden_dims))])
    out_lin = nn.Linear(dims[-1], 1)
    model = nn.Module()
    model.linears = linears
    model.out_lin = out_lin
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pw = torch.tensor([pos_weight], dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xtr_t = torch.from_numpy(X_tr.astype(np.float32))
    ytr_t = torch.from_numpy(y_tr.astype(np.float32))
    Xva_t = torch.from_numpy(X_va.astype(np.float32))
    best_auc, best_layers = -1.0, None
    n = len(X_tr)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            bi = perm[start:start + batch_size]
            h = Xtr_t[bi]
            pen = 0.0
            for lin in model.linears:
                z = lin(h)
                pen = pen + 0.08 * torch.relu(z.abs() - 3.5).pow(2).mean()
                h = torch.nn.functional.silu(z)
            logits = model.out_lin(h).squeeze(-1)
            pen = pen + 0.03 * torch.relu(logits.abs() - 5.5).pow(2).mean()
            loss = bce(logits, ytr_t[bi]) + pen
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            h = Xva_t
            for lin in model.linears:
                h = torch.nn.functional.silu(lin(h))
            p_va = torch.sigmoid(model.out_lin(h).squeeze(-1)).numpy()
            auc = roc_auc_score(y_va.astype(int), p_va)
            if auc > best_auc:
                best_auc = auc
                best_layers = [
                    {"W": lin.weight.detach().numpy().astype(np.float64).copy(),
                     "b": lin.bias.detach().numpy().astype(np.float64).copy()}
                    for lin in list(model.linears) + [model.out_lin]
                ]
    return best_layers


# Sym-QFF D=4 constants (sigma_p = 0.40)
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


def explain_lime(x0, layers, rng, std_tr, mut_mask, n_samples=512):
    d = len(x0)
    noise = rng.normal(0.0, 0.5, size=(n_samples, d)) * std_tr[None, :] * mut_mask[None, :]
    Z = x0[None, :] + noise
    Z[0] = x0
    p = forward_silu(Z, layers)
    dist = np.linalg.norm((Z - x0[None, :]) / (std_tr[None, :] + 1e-6), axis=1)
    kw = 0.75 * math.sqrt(d)
    w = np.exp(-(dist ** 2) / (kw ** 2))
    W_sqrt = np.sqrt(w)[:, None]
    X_aug = np.hstack([Z, np.ones((n_samples, 1))]) * W_sqrt
    y_w = p * W_sqrt[:, 0]
    A = X_aug.T @ X_aug + 1.0 * np.eye(d + 1)
    A[-1, -1] -= 1.0
    coef = np.linalg.solve(A, X_aug.T @ y_w)[:d]
    return np.abs(coef) * mut_mask


def explain_kernelshap(x0, layers, rng, baseline, mut_idx, n_evals=512):
    d = len(x0)
    M_mut = len(mut_idx)
    S = np.zeros((n_evals, M_mut), dtype=np.float64)
    w = np.zeros(n_evals, dtype=np.float64)
    for i in range(n_evals):
        k = int(rng.integers(1, M_mut))
        chosen = rng.choice(M_mut, size=k, replace=False)
        S[i, chosen] = 1.0
        denom = k * (M_mut - k)
        w[i] = (M_mut - 1.0) / max(denom, 1.0)
    Z = np.tile(baseline, (n_evals, 1))
    imm = [j for j in range(d) if j not in set(mut_idx)]
    if imm:
        Z[:, imm] = x0[imm]
    for ci, feat_i in enumerate(mut_idx):
        Z[:, feat_i] = np.where(S[:, ci] > 0.5, x0[feat_i], baseline[feat_i])
    p = forward_silu(Z, layers)
    x_base_eff = baseline.copy()
    if imm:
        x_base_eff[imm] = x0[imm]
    p_base = float(forward_silu(x_base_eff[None, :], layers)[0])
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
    if imm:
        x_s[imm] = x0[imm]
    x_s[order] = x0[order]
    suff = abs(p0 - float(forward_silu(x_s[None, :], layers)[0]))
    y_ref = 1 if p0 >= 0.5 else 0
    t_prob = lambda pr: pr if y_ref == 1 else (1.0 - pr)
    del_x = np.tile(x0, (k + 1, 1))
    ins_x = np.tile(baseline, (k + 1, 1))
    if imm:
        ins_x[:, imm] = x0[imm]
    for step in range(1, k + 1):
        del_x[step, order[:step]] = baseline[order[:step]]
        ins_x[step, order[:step]] = x0[order[:step]]
    t = np.linspace(0.0, 1.0, k + 1)
    del_auc = float(np.trapezoid(t_prob(forward_silu(del_x, layers)), t))
    ins_auc = float(np.trapezoid(t_prob(forward_silu(ins_x, layers)), t))
    return comp, suff, del_auc, ins_auc


def bootstrap_ci(arr, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=np.float64)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return float(a.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def holm_bonferroni(pvals_dict):
    items = list(pvals_dict.items())
    m = len(items)
    order = np.argsort([p for _, p in items])
    adj = {}
    running_max = 0.0
    for rank, idx in enumerate(order):
        k, p = items[idx]
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def run_roar_multiseed(X_tr, y_tr, X_te, y_te, top5_idx, seeds=(42, 43, 44, 45, 46)):
    aucs = []
    bs = min(512, max(64, len(X_tr) // 16))
    for sd in seeds:
        Xtr_m = X_tr.copy(); Xte_m = X_te.copy()
        if len(top5_idx) > 0:
            Xtr_m[:, top5_idx] = 0.0
            Xte_m[:, top5_idx] = 0.0
        clf = MLPClassifier(hidden_layer_sizes=(32, 16), batch_size=bs, max_iter=40, random_state=sd, early_stopping=True)
        clf.fit(Xtr_m, y_tr.astype(int))
        aucs.append(float(roc_auc_score(y_te.astype(int), clf.predict_proba(Xte_m)[:, 1])))
    return np.array(aucs)


def run_mia_battery(layers_target, layers_ref, X_tr, y_tr, X_te, y_te, B, B_pm1_c, baseline, n_each=400, seed=42):
    """3 MIA attacks: (1) Loss-threshold, (2) Output (p0, HSIC) LR/RF, (3) Reference-calibrated Loss Ratio."""
    rng = np.random.default_rng(seed)
    i_m = rng.choice(len(X_tr), min(n_each, len(X_tr)), replace=False)
    i_n = rng.choice(len(X_te), min(n_each, len(X_te)), replace=False)
    Xm, ym = X_tr[i_m], y_tr[i_m]
    Xn, yn = X_te[i_n], y_te[i_n]
    X_all = np.vstack([Xm, Xn])
    y_all = np.concatenate([ym, yn])
    mem_lbl = np.array([1] * len(Xm) + [0] * len(Xn))

    # 1. Loss-threshold MIA (lower BCE loss -> more likely member)
    p_all = np.clip(forward_silu(X_all, layers_target), 1e-7, 1.0 - 1e-7)
    loss_target = -(y_all * np.log(p_all) + (1.0 - y_all) * np.log(1.0 - p_all))
    loss_mia_auc = float(roc_auc_score(mem_lbl, -loss_target))

    # 2. Reference-calibrated Loss-Ratio MIA (LiRA-style: target beats ref more on members)
    p_ref = np.clip(forward_silu(X_all, layers_ref), 1e-7, 1.0 - 1e-7)
    loss_ref = -(y_all * np.log(p_ref) + (1.0 - y_all) * np.log(1.0 - p_ref))
    ref_mia_auc = float(roc_auc_score(mem_lbl, loss_ref - loss_target))

    # 3. Output-vector classifier MIA on (p0, |p0-0.5|, norm(HSIC), var(HSIC), HSIC)
    hsic_all = np.zeros((len(X_all), X_all.shape[1]))
    p0_all = np.zeros(len(X_all))
    for i in range(len(X_all)):
        hsic_all[i], p0_all[i] = explain_crypto_hsic(X_all[i].astype(np.float64), layers_target, B, B_pm1_c, baseline)
    F = np.hstack([
        p0_all[:, None],
        np.abs(p0_all[:, None] - 0.5),
        np.linalg.norm(hsic_all, axis=1, keepdims=True),
        np.var(hsic_all, axis=1, keepdims=True),
        hsic_all,
    ])
    F_tr, F_te, m_tr, m_te = train_test_split(F, mem_lbl, test_size=0.5, random_state=seed, stratify=mem_lbl)
    sc = StandardScaler().fit(F_tr)
    lr_auc = float(roc_auc_score(m_te, LogisticRegression(max_iter=500).fit(sc.transform(F_tr), m_tr).predict_proba(sc.transform(F_te))[:, 1]))
    rf_auc = float(roc_auc_score(m_te, RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed).fit(sc.transform(F_tr), m_tr).predict_proba(sc.transform(F_te))[:, 1]))
    return {
        "loss_mia_auroc": round(loss_mia_auc, 4),
        "ref_calibrated_mia_auroc": round(ref_mia_auc, 4),
        "output_clf_lr_auroc": round(lr_auc, 4),
        "output_clf_rf_auroc": round(rf_auc, 4),
        "output_clf_max_auroc": round(max(lr_auc, rf_auc), 4),
    }


def eval_attr_inversion_fair(X_repr, y_s, seed=42):
    """Exact same 70/30 stratified split, LR + RF attackers, normalized advantage = max(0, (acc - maj)/(1 - maj))."""
    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(X_repr, y_s, test_size=0.3, random_state=seed, stratify=y_s)
    sc = StandardScaler().fit(Xi_tr)
    Xtr_s, Xte_s = sc.transform(Xi_tr), sc.transform(Xi_te)
    maj = float(max(np.mean(yi_te == 0), np.mean(yi_te == 1)))
    lr = LogisticRegression(max_iter=500).fit(Xtr_s, yi_tr)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed).fit(Xtr_s, yi_tr)
    lr_acc = float(accuracy_score(yi_te, lr.predict(Xte_s)))
    rf_acc = float(accuracy_score(yi_te, rf.predict(Xte_s)))
    lr_auc = float(roc_auc_score(yi_te, lr.predict_proba(Xte_s)[:, 1]))
    rf_auc = float(roc_auc_score(yi_te, rf.predict_proba(Xte_s)[:, 1]))
    acc = max(lr_acc, rf_acc)
    auc = max(lr_auc, rf_auc)
    adv = max(0.0, (acc - maj) / max(1.0 - maj, 1e-6)) * 100.0
    return {
        "majority": round(maj, 4),
        "acc": round(acc, 4),
        "lr_acc": round(lr_acc, 4),
        "rf_acc": round(rf_acc, 4),
        "norm_adv_pct": round(adv, 1),
        "auroc": round(auc, 4),
    }


def main():
    t_start = time.time()
    out = {}

    ds_specs = [
        ("MIMIC-IV", load_mimic_with_attrs, ROOT / "experiments/exp005_unified_dp_openfhe/best_dp_checkpoint.pt",
         (48, 24), 1.0, 256, 40,
         lambda fn: [i for i, f in enumerate(fn) if not (f.startswith("gender") or f.startswith("race_group") or f == "anchor_age")]),
        ("Leipzig ECG", prep_ecg, ROOT / "experiments/exp007_ecg_complete/best_ecg_dp_checkpoint.pt",
         (32, 16), 10.0, 512, 35,
         lambda fn: [i for i, f in enumerate(fn) if not (f.startswith("gender") or f == "age")]),
        ("UCI Adult", prep_adult, ROOT / "experiments/exp010_adult_complete/best_adult_dp_checkpoint.pt",
         (48, 24), 1.0, 512, 35,
         lambda fn: [i for i, f in enumerate(fn) if not (f.startswith("sex") or f.startswith("race") or f == "age")]),
        ("FICO HELOC", prep_heloc, ROOT / "experiments/exp011_heloc_complete/best_heloc_dp_checkpoint.pt",
         (32, 24), 1.0, 256, 40,
         lambda fn: list(range(len(fn)))),
    ]

    for ds_name, loader, ckpt_path, hdims, pos_w, bs, ep, imm_mut_fn in ds_specs:
        ts = time.time()
        print(f"\n==================== {ds_name} ====================", flush=True)
        data = loader(42)
        dp_layers = extract_layers(ckpt_path)
        X_tr, y_tr = data["X_train"], data["y_train"]
        X_va, y_va = data["X_val"], data["y_val"]
        X_te, y_te = data["X_test"], data["y_test"]
        fnames = data["feature_names"]
        d = X_tr.shape[1]
        baseline = np.mean(X_tr, axis=0).astype(np.float64)
        std_tr = np.std(X_tr, axis=0).astype(np.float64) + 1e-6

        # Stratified n_eval = 500 test selection (exact same seed as exp013b)
        rng = np.random.default_rng(42)
        pos_i = np.where(y_te == 1)[0]; neg_i = np.where(y_te == 0)[0]
        n_pos = min(250, len(pos_i))
        n_neg = min(500 - n_pos, len(neg_i))
        sel = np.concatenate([rng.choice(pos_i, n_pos, replace=False), rng.choice(neg_i, n_neg, replace=False)])

        ds_out = {"n_eval": int(len(sel)), "n_pos": int(n_pos), "n_neg": int(n_neg)}

        # --- PART 1 & 2: Equal-budget 512-eval XAI + ROAR 5-seed ---
        # Run BOTH Mode A (all features masked, fixes N1/#18) and Mode B (immutable frozen)
        modes_to_run = [("all_masked", list(range(d)))]
        mut_imm = imm_mut_fn(fnames)
        if len(mut_imm) < d:
            modes_to_run.append(("imm_frozen", mut_imm))

        for mode_name, mut in modes_to_run:
            rng_m = np.random.default_rng(42)
            imm = set(range(d)) - set(mut)
            mut_mask = np.array([1.0 if i in set(mut) else 0.0 for i in range(d)])
            m = 512
            B = rng_m.binomial(1, 0.5, size=(m, d)).astype(np.float64)
            B[0, :] = 1.0
            for ii in imm:
                B[:, ii] = 1.0
            B_pm1 = 2.0 * B - 1.0
            B_pm1_c = B_pm1 - B_pm1.mean(axis=0, keepdims=True)
            eps_noise = rng_m.normal(0.0, 0.5, size=(m, d)) * std_tr[None, :]
            eps_noise[0, :] = 0.0

            methods = ["Gauss_HSIC", "LIME", "KernelSHAP", "Crypto_HSIC"]
            res_m = {mn: {"comp": [], "suff": [], "del": [], "ins": []} for mn in methods}
            all_scores = {mn: [] for mn in methods}
            all_p0 = []

            for idx in sel:
                x0 = X_te[idx].astype(np.float64)
                s_ch, p0 = explain_crypto_hsic(x0, dp_layers, B, B_pm1_c, baseline)
                s_gh = explain_gauss_hsic(x0, dp_layers, eps_noise, mut_mask)
                s_lm = explain_lime(x0, dp_layers, rng_m, std_tr, mut_mask, n_samples=512)
                s_ks = explain_kernelshap(x0, dp_layers, rng_m, baseline, mut, n_evals=512)
                all_p0.append(p0)
                for mn, sc in [("Gauss_HSIC", s_gh), ("LIME", s_lm), ("KernelSHAP", s_ks), ("Crypto_HSIC", s_ch)]:
                    all_scores[mn].append(sc)
                    c, sf, dl, ins = eval_4metrics(x0, dp_layers, sc, baseline, mut, k=5)
                    res_m[mn]["comp"].append(c); res_m[mn]["suff"].append(sf)
                    res_m[mn]["del"].append(dl); res_m[mn]["ins"].append(ins)

            m_summary = {"metrics": {}, "wilcoxon_raw_p": {}, "demo_attr_top5_rate": {}}
            for mn in methods:
                m_summary["metrics"][mn] = {}
                for mk in ["comp", "suff", "del", "ins"]:
                    mu, lo, hi = bootstrap_ci(res_m[mn][mk])
                    m_summary["metrics"][mn][mk] = {"mean": round(mu, 4), "ci95": [round(lo, 4), round(hi, 4)]}
            for bl in ["Gauss_HSIC", "LIME", "KernelSHAP"]:
                m_summary["wilcoxon_raw_p"][bl] = {}
                for mk in ["comp", "suff", "del", "ins"]:
                    diff = np.array(res_m["Crypto_HSIC"][mk]) - np.array(res_m[bl][mk])
                    m_summary["wilcoxon_raw_p"][bl][mk] = 1.0 if np.allclose(diff, 0) else float(wilcoxon(diff).pvalue)

            # Check demographic features (e.g., age, gender/sex, race) mean score & top-5 rate in all_masked
            if mode_name == "all_masked":
                sc_mat = np.vstack(all_scores["Crypto_HSIC"])
                demo_idx = [i for i in range(d) if i not in set(mut_imm)]
                for di in demo_idx:
                    ranks = np.argsort(-sc_mat, axis=1)
                    in_t5 = float(np.mean(np.any(ranks[:, :5] == di, axis=1)))
                    m_summary["demo_attr_top5_rate"][fnames[di]] = {
                        "mean_hsic": round(float(np.mean(sc_mat[:, di])), 6),
                        "top5_pct": round(in_t5 * 100.0, 1),
                    }

            # ROAR Top-5 over 5 seeds + exact selected top-5 feature names (on primary all_masked mode)
            if mode_name == "all_masked":
                base_aucs = run_roar_multiseed(X_tr, y_tr, X_te, y_te, [], seeds=(42, 43, 44, 45, 46))
                roar_res = {"baseline_mean": round(float(base_aucs.mean()), 4), "baseline_std": round(float(base_aucs.std()), 4)}
                selected_top5 = {}
                for mn in ["Crypto_HSIC", "KernelSHAP", "LIME", "Gauss_HSIC"]:
                    mean_imp = np.mean(np.vstack(all_scores[mn]), axis=0)
                    top5 = [mut[i] for i in np.argsort(-mean_imp[mut])[:5]]
                    selected_top5[mn] = [fnames[i] for i in top5]
                    aucs = run_roar_multiseed(X_tr, y_tr, X_te, y_te, top5, seeds=(42, 43, 44, 45, 46))
                    drops = base_aucs - aucs
                    roar_res[mn] = {
                        "top5_features": selected_top5[mn],
                        "auroc_mean": round(float(aucs.mean()), 4),
                        "auroc_std": round(float(aucs.std()), 4),
                        "drop_mean": round(float(drops.mean()), 4),
                        "drop_std": round(float(drops.std()), 4),
                    }
                rand_drops = []
                for rdraw, sd in enumerate((42, 43, 44, 45, 46)):
                    r5 = list(rng_m.choice(mut, 5, replace=False))
                    r_auc = run_roar_multiseed(X_tr, y_tr, X_te, y_te, r5, seeds=(sd,))[0]
                    rand_drops.append(float(base_aucs[rdraw] - r_auc))
                roar_res["Random_5"] = {
                    "drop_mean": round(float(np.mean(rand_drops)), 4),
                    "drop_std": round(float(np.std(rand_drops)), 4),
                }
                roar_res["overlap_CH_vs_KS"] = len(set(selected_top5["Crypto_HSIC"]) & set(selected_top5["KernelSHAP"]))
                m_summary["roar_5seed"] = roar_res
            ds_out[f"xai_512_{mode_name}"] = m_summary

            print(f"  [{mode_name}] Comp@5: CH={m_summary['metrics']['Crypto_HSIC']['comp']['mean']:.4f} "
                  f"KS={m_summary['metrics']['KernelSHAP']['comp']['mean']:.4f} "
                  f"LIME={m_summary['metrics']['LIME']['comp']['mean']:.4f} "
                  f"GH={m_summary['metrics']['Gauss_HSIC']['comp']['mean']:.4f}", flush=True)
            print(f"  [{mode_name}] Suff@5: CH={m_summary['metrics']['Crypto_HSIC']['suff']['mean']:.4f} "
                  f"KS={m_summary['metrics']['KernelSHAP']['suff']['mean']:.4f} (p={m_summary['wilcoxon_raw_p']['KernelSHAP']['suff']:.3g}) "
                  f"LIME={m_summary['metrics']['LIME']['suff']['mean']:.4f} (p={m_summary['wilcoxon_raw_p']['LIME']['suff']:.3g})", flush=True)
            if mode_name == "all_masked":
                print(f"  [all_masked] ROAR drop: CH={roar_res['Crypto_HSIC']['drop_mean']:.4f}+/-{roar_res['Crypto_HSIC']['drop_std']:.4f} "
                      f"KS={roar_res['KernelSHAP']['drop_mean']:.4f}+/-{roar_res['KernelSHAP']['drop_std']:.4f} "
                      f"(overlap={roar_res['overlap_CH_vs_KS']}/5) LIME={roar_res['LIME']['drop_mean']:.4f} Rnd={roar_res['Random_5']['drop_mean']:.4f}", flush=True)
                print(f"  [all_masked] Demo features: {m_summary['demo_attr_top5_rate']}", flush=True)
                all_scores_primary = np.vstack(all_scores["Crypto_HSIC"])
                all_p0_primary = np.array(all_p0)
                B_primary, B_pm1_c_primary = B, B_pm1_c

        # --- PART 3: Exact 3-seed stability for m in {32, 64, 128, 256, 512, 1024} (n=50 stratified, all_masked) ---
        stab_res = {}
        sel_stab = sel[:50] if len(sel) >= 50 else sel
        for m_val in [32, 64, 128, 256, 512, 1024]:
            stabs = []
            for i_idx in sel_stab:
                x0 = X_te[i_idx].astype(np.float64)
                reps = []
                for rep in range(3):
                    rl = np.random.default_rng(1000 * rep + 42 + int(i_idx))
                    Bm = rl.binomial(1, 0.5, size=(m_val, d)).astype(np.float64)
                    Bm[0, :] = 1.0
                    Bpm = 2.0 * Bm - 1.0
                    Bpm_c = Bpm - Bpm.mean(axis=0, keepdims=True)
                    sc, _ = explain_crypto_hsic(x0, dp_layers, Bm, Bpm_c, baseline)
                    reps.append(sc)
                r01 = spearmanr(reps[0], reps[1]).statistic
                r02 = spearmanr(reps[0], reps[2]).statistic
                r12 = spearmanr(reps[1], reps[2]).statistic
                vals = [v for v in (r01, r02, r12) if not np.isnan(v)]
                if vals:
                    stabs.append(float(np.mean(vals)))
            stab_res[str(m_val)] = round(float(np.mean(stabs)), 4)
        ds_out["stability_all_masked_n50"] = stab_res
        print(f"  [Stability n=50 all_masked] {stab_res}", flush=True)

        # --- PART 4: MIA WITH Non-DP Control + Reference-Calibrated Attack (N11/#38) ---
        nondp_layers = train_nondp_control(X_tr, y_tr, X_va, y_va, hdims, pos_weight=pos_w, epochs=ep, batch_size=bs, seed=42)
        nondp_auc = float(roc_auc_score(y_te.astype(int), forward_silu(X_te, nondp_layers)))
        dp_auc = float(roc_auc_score(y_te.astype(int), forward_silu(X_te, dp_layers)))
        # Disjoint reference model trained ONLY on validation split (never saw X_train or X_test)
        ref_layers = train_nondp_control(X_va, y_va, X_va, y_va, hdims, pos_weight=pos_w, epochs=max(25, ep // 2), batch_size=min(bs, len(X_va)), seed=99)
        mia_dp = run_mia_battery(dp_layers, ref_layers, X_tr, y_tr, X_te, y_te, B_primary, B_pm1_c_primary, baseline, n_each=400, seed=42)
        mia_nondp = run_mia_battery(nondp_layers, ref_layers, X_tr, y_tr, X_te, y_te, B_primary, B_pm1_c_primary, baseline, n_each=400, seed=42)
        ds_out["mia_control"] = {
            "dp_test_auroc": round(dp_auc, 4),
            "nondp_test_auroc": round(nondp_auc, 4),
            "dp_sgd": mia_dp,
            "nondp_control": mia_nondp,
        }
        print(f"  [MIA Control] NonDP(AUC={nondp_auc:.4f}): loss={mia_nondp['loss_mia_auroc']}, ref={mia_nondp['ref_calibrated_mia_auroc']}, out_clf={mia_nondp['output_clf_max_auroc']} | "
              f"DP(AUC={dp_auc:.4f}): loss={mia_dp['loss_mia_auroc']}, ref={mia_dp['ref_calibrated_mia_auroc']}, out_clf={mia_dp['output_clf_max_auroc']}", flush=True)

        # --- PART 5: Apples-to-Apples Attribute Inversion (N12/#39) ---
        # EXACT same n=500 sel samples, same 70/30 split, same LR/RF attackers, same binary targets!
        X_sel = X_te[sel].astype(np.float64)
        _, _, hids_sel = forward_silu_full(X_sel, dp_layers)
        H_srv_sel = np.hstack(hids_sel)  # hidden activations observed by plaintext server
        Out_sel = np.hstack([all_p0_primary[:, None], all_scores_primary])  # decrypted output (p0, HSIC)
        attr_fair = {}
        for sname, svals in data["sens_test"].items():
            y_s = np.asarray(svals)[sel]
            if len(np.unique(y_s)) < 2:
                continue
            excl = set(data["sens_cols"].get(sname, []))
            keep = [j for j in range(d) if j not in excl]
            res_x_full = eval_attr_inversion_fair(X_sel, y_s, seed=42)
            res_x_proxy = eval_attr_inversion_fair(X_sel[:, keep], y_s, seed=42)
            res_hid = eval_attr_inversion_fair(H_srv_sel, y_s, seed=42)
            res_out = eval_attr_inversion_fair(Out_sel, y_s, seed=42)
            attr_fair[sname] = {
                "plaintext_x0_direct": res_x_full,
                "plaintext_x0_proxy_excl_attr": res_x_proxy,
                "plaintext_hidden_h1_h2": res_hid,
                "decrypted_output_p0_hsic": res_out,
            }
            print(f"  [Fair AttrInv {sname:11s}] x0_direct={res_x_full['norm_adv_pct']:5.1f}% | "
                  f"x0_proxy={res_x_proxy['norm_adv_pct']:5.1f}% | "
                  f"hidden_h1h2={res_hid['norm_adv_pct']:5.1f}% | "
                  f"output_p0_hsic={res_out['norm_adv_pct']:5.1f}% (AUC {res_out['auroc']:.3f})", flush=True)
        ds_out["fair_attribute_inversion"] = attr_fair
        ds_out["elapsed_sec"] = round(time.time() - ts, 1)
        out[ds_name] = ds_out

    # Compute global Holm-Bonferroni corrected p-values across the 4 datasets x 3 baselines (= 12 tests per metric)
    for mode_key in ["xai_512_all_masked", "xai_512_imm_frozen"]:
        for mk in ["comp", "suff"]:
            p_map = {}
            for ds_name in out:
                if mode_key not in out[ds_name]:
                    continue
                for bl in ["Gauss_HSIC", "LIME", "KernelSHAP"]:
                    p_map[f"{ds_name}::{bl}"] = out[ds_name][mode_key]["wilcoxon_raw_p"][bl][mk]
            adj = holm_bonferroni(p_map)
            for ds_name in out:
                if mode_key not in out[ds_name]:
                    continue
                out[ds_name][mode_key].setdefault("wilcoxon_holm_p", {})
                for bl in ["Gauss_HSIC", "LIME", "KernelSHAP"]:
                    out[ds_name][mode_key]["wilcoxon_holm_p"].setdefault(bl, {})[mk] = adj[f"{ds_name}::{bl}"]

    out["total_elapsed_sec"] = round(time.time() - t_start, 1)
    out_path = OUT_DIR / "exp015_reviewer_revision_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDONE! Saved {out_path} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
