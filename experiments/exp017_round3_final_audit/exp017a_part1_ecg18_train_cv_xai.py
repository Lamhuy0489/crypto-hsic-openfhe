#!/usr/bin/env python3
"""
EXP-017A Part 1 (Clean 18-Waveform ECG: Training, Stratified 5-Fold CV, Within-Patient AUROC,
N-Prex Ablation, All-39-Patient Subject-Level XAI Faithfulness & QFF Ablation, Kaggle Bundle Export).
Addresses Web 1.1, A2, A3, B7, B11 cleanly in ~3.5 minutes.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.polynomial.chebyshev import chebinterpolate, chebval
from scipy.spatial.distance import cdist
from scipy.special import gammaln
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

ROOT = Path("/home/antigravity/hsic-he-research")
ECG_CSV = ROOT / "data/ecg_leipzig_v1/ecg_beats_features_full.csv"
OUT_DIR = ROOT / "experiments/exp017_round3_final_audit/ecg18"
BUNDLE_DIR = ROOT / "experiments/exp016_round2_clean_datasets/openfhe_a5_eval_bundle"
OUT_DIR.mkdir(parents=True, exist_ok=True)

META_COLS = {
    "subject_id", "record_id", "cohort", "diagnosis", "beat_sample",
    "beat_symbol", "beat_aux", "age", "gender", "Target_Abnormal",
}
L2_PROJ = (1.2, 1.0, 0.60)  # DP-safe post-step row-L2 projection keeping logits tightly bounded!


def compute_rdp_and_balle(n_train: int, batch_size: int, sigma: float, steps: int, delta: float = 1e-5):
    if sigma <= 0 or steps <= 0:
        return float("inf"), float("inf")
    q = batch_size / float(n_train)
    orders = list(range(2, 65)) + [80, 100, 128, 256]
    best_m, best_b = float("inf"), float("inf")
    for alpha in orders:
        terms = [
            gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
            + k * math.log(q) + (alpha - k) * math.log(1.0 - q)
            + (k * (k - 1)) / (2.0 * sigma * sigma)
            for k in range(alpha + 1)
        ]
        m_t = max(terms)
        rdp = steps * ((m_t + math.log(sum(math.exp(t - m_t) for t in terms))) / (alpha - 1.0))
        best_m = min(best_m, rdp + math.log(1.0 / delta) / (alpha - 1.0))
        best_b = min(best_b, rdp + math.log((alpha - 1.0) / alpha) - (math.log(delta) + math.log(alpha)) / (alpha - 1.0))
    return best_m, best_b


def silu_np(z):
    return z / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def sig_np(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def make_stratified_subject_folds(df: pd.DataFrame, n_folds: int = 5):
    subj = df.groupby(["subject_id", "cohort"])["Target_Abnormal"].agg(["count", "mean"]).reset_index()
    folds = {f: [] for f in range(n_folds)}
    for cohort in ["child", "adult"]:
        sub = subj[subj["cohort"] == cohort].sort_values(["mean", "count", "subject_id"]).reset_index(drop=True)
        for idx, row in sub.iterrows():
            block = idx // n_folds
            pos = idx % n_folds
            f = pos if (block % 2 == 0) else (n_folds - 1 - pos)
            folds[f].append(int(row["subject_id"]))
    return folds


def select_top18_waveform(df_tr: pd.DataFrame, wave_cols: list[str], seed: int = 42) -> list[str]:
    sub_counts = df_tr["subject_id"].value_counts()
    w = df_tr["subject_id"].map(lambda s: 1.0 / sub_counts[s]).values.astype(np.float64)
    w = w * (len(w) / w.sum())
    X = df_tr[wave_cols].values.astype(np.float32)
    y = df_tr["Target_Abnormal"].values.astype(np.int64)
    et = ExtraTreesClassifier(n_estimators=150, max_depth=12, random_state=seed, n_jobs=-1)
    et.fit(X, y, sample_weight=w)
    order = np.argsort(et.feature_importances_)[::-1][:18]
    return [wave_cols[i] for i in order]


def fit_transform_18(df_tr: pd.DataFrame, df_va: pd.DataFrame, df_te: pd.DataFrame, cols18: list[str]):
    med = df_tr[cols18].median()
    qt = QuantileTransformer(n_quantiles=min(1000, len(df_tr)), output_distribution="normal", random_state=42)
    qt.fit(df_tr[cols18].fillna(med).values)

    def tf(d):
        return np.clip(qt.transform(d[cols18].fillna(med).values), -4.5, 4.5).astype(np.float32)

    return {
        "X_train": tf(df_tr), "y_train": df_tr["Target_Abnormal"].values.astype(np.float32),
        "subj_train": df_tr["subject_id"].values.astype(np.int64),
        "X_val": tf(df_va), "y_val": df_va["Target_Abnormal"].values.astype(np.float32),
        "subj_val": df_va["subject_id"].values.astype(np.int64),
        "X_test": tf(df_te), "y_test": df_te["Target_Abnormal"].values.astype(np.float32),
        "subj_test": df_te["subject_id"].values.astype(np.int64),
        "aux_test": df_te["beat_aux"].fillna("").astype(str).values,
        "feature_names": cols18,
    }


def forward_np(params_np, X, act="silu"):
    W0, b0, W1, b1, W2, b2 = params_np
    z1 = X @ W0.T + b0
    h1 = z1 * z1 if act == "square" else silu_np(z1)
    z2 = h1 @ W1.T + b1
    h2 = z2 * z2 if act == "square" else silu_np(z2)
    y = (h2 @ W2.T + b2).squeeze(-1)
    return z1, h1, z2, h2, y, sig_np(y)


def cheb_eval_np(params_np, X, bounds, deg=15):
    W0, b0, W1, b1, W2, b2 = params_np
    h = X
    for (W, b, bnd) in [(W0, b0, bounds[0]), (W1, b1, bounds[1])]:
        pre = h @ W.T + b
        a, bb = bnd["safe_a"], bnd["safe_b"]
        c = chebinterpolate(lambda u: silu_np(0.5 * (bb - a) * u + 0.5 * (a + bb)), deg)
        h = chebval((2.0 * pre - (a + bb)) / (bb - a), c)
    lg = (h @ W2.T + b2).squeeze(-1)
    a, bb = bounds[2]["safe_a"], bounds[2]["safe_b"]
    cs = chebinterpolate(lambda u: sig_np(0.5 * (bb - a) * u + 0.5 * (a + bb)), deg)
    return chebval((2.0 * lg - (a + bb)) / (bb - a), cs)


def compute_trainval_safe_bounds(params_np, X_tr, X_va, seed=42):
    """A3: Strict Train+Val bound calibration (ZERO test-set peeking!)."""
    x_base = X_tr.mean(axis=0)
    rng = np.random.default_rng(seed)
    idx_tr = rng.choice(len(X_tr), size=min(4000, len(X_tr)), replace=False)
    idx_va = rng.choice(len(X_va), size=min(100, len(X_va)), replace=False)
    S = (rng.random((512, X_tr.shape[1])) < 0.5).astype(np.float32)
    S[0, :] = 1.0
    pert_list = [S * X_va[i][None, :] + (1.0 - S) * x_base[None, :] for i in idx_va]
    X_cal = np.vstack([X_tr[idx_tr], X_va, np.vstack(pert_list)])
    z1, _, z2, _, y, _ = forward_np(params_np, X_cal, act="silu")
    raw_max = [float(np.max(np.abs(z1))), float(np.max(np.abs(z2))), float(np.max(np.abs(y)))]
    bounds = []
    for rm in raw_max:
        B = float(math.ceil(1.25 * rm) + 2)
        bounds.append({"trainval_max_abs": round(rm, 3), "safe_a": -B, "safe_b": B})
    By = bounds[2]["safe_b"]
    cs = chebinterpolate(lambda u: sig_np(By * u), 15)
    grid = np.linspace(-By, By, 20001)
    err_grid = chebval(grid / By, cs) - sig_np(grid)
    bounds[2]["cheb15_max_abs_err"] = round(float(np.max(np.abs(err_grid))), 5)
    bounds[2]["cheb15_min_val"] = round(float(np.min(chebval(grid / By, cs))), 5)
    return bounds


def proj_l2_rows(W, max_l2):
    with torch.no_grad():
        norms = W.pow(2).sum(dim=1, keepdim=True).sqrt()
        W.mul_(torch.clamp(max_l2 / (norms + 1e-12), max=1.0))


def train_mlp_18(data, act, noise_mult, seed, epochs=20, batch_size=512, lr=3.5e-3, use_proj=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_tr = torch.from_numpy(data["X_train"])
    y_tr = torch.from_numpy(data["y_train"])
    X_va = torch.from_numpy(data["X_val"])
    y_va = data["y_val"]
    y_te = data["y_test"]
    n_train, in_dim = X_tr.shape

    pos_rate = float(data["y_train"].mean())
    pos_w = torch.tensor((1.0 - pos_rate) / max(pos_rate, 1e-6), dtype=torch.float32)

    subj_s = pd.Series(data["subj_train"])
    w_eq = 1.0 / subj_s.map(subj_s.value_counts()).values.astype(np.float32)
    w_eq = np.clip(w_eq * (len(w_eq) / w_eq.sum()), 0.2, 5.0).astype(np.float32)
    w_tr_t = torch.from_numpy(w_eq)

    class PureMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(in_dim, 32)
            self.l2 = nn.Linear(32, 16)
            self.l3 = nn.Linear(16, 1)

        def forward(self, x):
            if act == "square":
                return self.l3(self.l2(self.l1(x).pow(2)).pow(2)).squeeze(-1)
            return self.l3(torch.nn.functional.silu(self.l2(torch.nn.functional.silu(self.l1(x))))).squeeze(-1)

    model = PureMLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr if noise_mult > 0 else 2.5e-3)
    pnames = [n for n, _ in model.named_parameters()]

    def loss_one(params, xi, yi, wi):
        p1 = torch.mv(params["l1.weight"], xi) + params["l1.bias"]
        h1 = p1 * p1 if act == "square" else torch.nn.functional.silu(p1)
        p2 = torch.mv(params["l2.weight"], h1) + params["l2.bias"]
        h2 = p2 * p2 if act == "square" else torch.nn.functional.silu(p2)
        lg = (torch.mv(params["l3.weight"], h2) + params["l3.bias"]).squeeze(0)
        bce = wi * torch.nn.functional.binary_cross_entropy_with_logits(lg, yi, pos_weight=pos_w)
        if act == "silu":
            pen = (
                0.08 * (torch.relu(torch.abs(p1) - 3.5).pow(2).mean() + torch.relu(torch.abs(p2) - 3.5).pow(2).mean())
                + 0.08 * torch.relu(torch.abs(lg) - 5.5).pow(2)
            )
            return bce + pen
        return bce

    gfn = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0, 0)) if noise_mult > 0 else None
    rng = np.random.default_rng(seed)
    steps, best_auc, best_st = 0, -1.0, None
    q = batch_size / float(n_train)

    for _ in range(epochs):
        if noise_mult > 0:
            for _ in range(max(1, n_train // batch_size)):
                idx = np.where(rng.random(n_train) < q)[0]
                if len(idx) == 0:
                    continue
                grads = gfn(dict(model.named_parameters()), X_tr[idx], y_tr[idx], w_tr_t[idx])
                B_eff = len(idx)
                sq = torch.zeros(B_eff)
                for n in pnames:
                    sq += grads[n].reshape(B_eff, -1).pow(2).sum(dim=1)
                cf = torch.clamp(1.0 / torch.sqrt(sq + 1e-12), max=1.0)
                opt.zero_grad()
                for n, p in model.named_parameters():
                    g = grads[n]
                    cs = (g * cf.view([B_eff] + [1] * (g.ndim - 1))).sum(dim=0)
                    p.grad = (cs + torch.normal(0.0, noise_mult, size=cs.shape)) / float(batch_size)
                opt.step()
                if act == "silu" and use_proj:
                    proj_l2_rows(model.l1.weight, L2_PROJ[0]); model.l1.bias.data.clamp_(-1.0, 1.0)
                    proj_l2_rows(model.l2.weight, L2_PROJ[1]); model.l2.bias.data.clamp_(-1.0, 1.0)
                    proj_l2_rows(model.l3.weight, L2_PROJ[2]); model.l3.bias.data.clamp_(-1.0, 1.0)
                steps += 1
        else:
            perm = rng.permutation(n_train)
            for s in range(0, n_train, batch_size):
                idx = perm[s : s + batch_size]
                xb, yb, wb = X_tr[idx], y_tr[idx], w_tr_t[idx]
                p1 = model.l1(xb)
                h1 = p1.pow(2) if act == "square" else torch.nn.functional.silu(p1)
                p2 = model.l2(h1)
                h2 = p2.pow(2) if act == "square" else torch.nn.functional.silu(p2)
                lg = model.l3(h2).squeeze(-1)
                loss = (wb * torch.nn.functional.binary_cross_entropy_with_logits(lg, yb, pos_weight=pos_w, reduction="none")).mean()
                if act == "silu":
                    loss = loss + 0.08 * (
                        torch.relu(torch.abs(p1) - 3.5).pow(2).mean()
                        + torch.relu(torch.abs(p2) - 3.5).pow(2).mean()
                    ) + 0.08 * torch.relu(torch.abs(lg) - 5.5).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if act == "silu" and use_proj:
                    proj_l2_rows(model.l1.weight, L2_PROJ[0]); model.l1.bias.data.clamp_(-1.0, 1.0)
                    proj_l2_rows(model.l2.weight, L2_PROJ[1]); model.l2.bias.data.clamp_(-1.0, 1.0)
                    proj_l2_rows(model.l3.weight, L2_PROJ[2]); model.l3.bias.data.clamp_(-1.0, 1.0)

        with torch.no_grad():
            va_p = torch.sigmoid(model(X_va)).numpy()
            va_auc = roc_auc_score(y_va, va_p) if len(np.unique(y_va)) == 2 else 0.5
        if va_auc > best_auc:
            best_auc = va_auc
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    eps_r, eps_b = compute_rdp_and_balle(n_train, batch_size, noise_mult, steps, 1e-5)
    params_np = (
        model.l1.weight.detach().numpy(), model.l1.bias.detach().numpy(),
        model.l2.weight.detach().numpy(), model.l2.bias.detach().numpy(),
        model.l3.weight.detach().numpy(), model.l3.bias.detach().numpy(),
    )
    _, _, _, _, te_lg, te_p = forward_np(params_np, data["X_test"], act=act)
    exact_auroc = float(roc_auc_score(y_te, te_p)) if len(np.unique(y_te)) == 2 else float("nan")

    bounds = None
    test_pert_check = None
    if act == "silu":
        bounds = compute_trainval_safe_bounds(params_np, data["X_train"], data["X_val"], seed=seed)
        ch_p = np.clip(cheb_eval_np(params_np, data["X_test"], bounds, deg=15), 0.0, 1.0)
        cheb_agree = float(np.mean((ch_p >= 0.5) == (te_p >= 0.5)) * 100.0)
        cheb_rmse = float(np.sqrt(np.mean((ch_p - te_p) ** 2)))
        x_base = data["X_train"].mean(axis=0)
        rng_c = np.random.default_rng(42)
        S_c = (rng_c.random((512, in_dim)) < 0.5).astype(np.float32)
        S_c[0, :] = 1.0
        idx_te_sub = rng_c.choice(len(data["X_test"]), size=min(200, len(data["X_test"])), replace=False)
        X_tp = np.vstack([S_c * data["X_test"][i][None, :] + (1.0 - S_c) * x_base[None, :] for i in idx_te_sub])
        tz1, _, tz2, _, ty, _ = forward_np(params_np, X_tp, act="silu")
        test_pert_check = {
            "test_pert_max_abs": [round(float(np.max(np.abs(tz1))), 3), round(float(np.max(np.abs(tz2))), 3), round(float(np.max(np.abs(ty))), 3)],
            "pct_inside_layer1": round(float(np.mean(np.abs(tz1) <= bounds[0]["safe_b"]) * 100.0), 4),
            "pct_inside_layer2": round(float(np.mean(np.abs(tz2) <= bounds[1]["safe_b"]) * 100.0), 4),
            "pct_inside_logit": round(float(np.mean(np.abs(ty) <= bounds[2]["safe_b"]) * 100.0), 4),
        }
    else:
        my = float(np.max(np.abs(te_lg)))
        By_sq = float(math.ceil(my + 2))
        cs = chebinterpolate(lambda u: sig_np(By_sq * u), 15)
        ch_p = np.clip(chebval(te_lg / By_sq, cs), 0.0, 1.0)
        cheb_agree = float(np.mean((ch_p >= 0.5) == (te_p >= 0.5)) * 100.0)
        cheb_rmse = float(np.sqrt(np.mean((ch_p - te_p) ** 2)))
        bounds = [{"max_abs_logit": round(my, 2)}]

    return {
        "model_state": best_st, "params_np": params_np,
        "exact_auroc": round(exact_auroc, 4), "val_auroc": round(best_auc, 4),
        "cheb15_agree_pct": round(cheb_agree, 2), "cheb15_rmse": round(cheb_rmse, 4),
        "bounds": bounds, "test_pert_check": test_pert_check,
        "steps": steps, "q": round(q, 5), "sigma_dp": noise_mult,
        "eps_renyi": round(eps_r, 4) if math.isfinite(eps_r) else None,
        "eps_balle": round(eps_b, 4) if math.isfinite(eps_b) else None,
        "te_p": te_p,
    }


def sym_qff_nodes(sigma_p=0.40):
    xi, w_gh = np.polynomial.hermite.hermgauss(4)
    pos = xi > 0
    return np.sqrt(2.0) * xi[pos] / sigma_p, w_gh[pos] / np.sqrt(np.pi)


def explain_crypto_hsic(predict_fn, x0, x_base, m=512, seed=42, sigma_p=0.40, d_qff=4):
    d = len(x0)
    rng = np.random.default_rng(seed)
    S = (rng.random((m, d)) < 0.5).astype(np.float64)
    S[0, :] = 1.0
    p = predict_fn(S * x0[None, :] + (1.0 - S) * x_base[None, :])
    S_c = S - S.mean(axis=0, keepdims=True)
    c_x = math.exp(-2.0)
    if d_qff == 0:
        K_out = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2.0 * sigma_p ** 2))
        HKH = K_out - K_out.mean(axis=0, keepdims=True) - K_out.mean(axis=1, keepdims=True) + K_out.mean()
        return (2.0 * (1.0 - c_x) / ((m - 1) ** 2)) * np.einsum("ij,ik,kj->j", S_c, HKH, S_c)
    xi, w_gh = np.polynomial.hermite.hermgauss(d_qff)
    pos = xi > 0
    om, aj = np.sqrt(2.0) * xi[pos] / sigma_p, w_gh[pos] / np.sqrt(np.pi)
    Phi = np.column_stack([v for o, a in zip(om, aj) for v in (math.sqrt(2 * a) * np.cos(o * p), math.sqrt(2 * a) * np.sin(o * p))])
    Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
    return (2.0 * (1.0 - c_x) / ((m - 1) ** 2)) * np.sum((S_c.T @ Phi_c) ** 2, axis=1)


def explain_gaussian_hsic(predict_fn, x0, m=512, seed=42, sigma_p=0.40):
    d = len(x0)
    rng = np.random.default_rng(seed)
    Xp = x0[None, :] + rng.normal(0.0, 0.5, size=(m, d))
    Xp[0] = x0
    p = predict_fn(Xp)
    om, aj = sym_qff_nodes(sigma_p)
    Phi = np.column_stack([v for o, a in zip(om, aj) for v in (math.sqrt(2 * a) * np.cos(o * p), math.sqrt(2 * a) * np.sin(o * p))])
    Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
    scores = np.zeros(d)
    for k in range(d):
        xk = Xp[:, k : k + 1]
        Kk = np.exp(-cdist(xk, xk, "sqeuclidean") / 2.0)
        HKK = Kk - Kk.mean(axis=0, keepdims=True) - Kk.mean(axis=1, keepdims=True) + Kk.mean()
        scores[k] = np.sum((HKK @ Phi_c) * Phi_c) / ((m - 1) ** 2)
    return scores


def explain_lime(predict_fn, x0, x_base, m=512, seed=42):
    d = len(x0)
    rng = np.random.default_rng(seed)
    Z = rng.normal(0.0, 1.0, size=(m, d))
    Z[0] = 0.0
    p = predict_fn(x0[None, :] + 0.5 * Z)
    w = np.exp(-(np.sum(Z ** 2, axis=1)) / ((math.sqrt(d) * 0.75) ** 2))
    return np.abs(Ridge(alpha=1.0).fit(Z, p, sample_weight=w).coef_)


def explain_kernelshap(predict_fn, x0, x_base, m=512, seed=42):
    d = len(x0)
    rng = np.random.default_rng(seed)
    ks = np.arange(1, d)
    probs = (d - 1.0) / (ks * (d - ks))
    probs /= probs.sum()
    sizes = rng.choice(ks, size=m - 2, p=probs)
    S = np.zeros((m, d), dtype=np.float64)
    S[0, :] = 1.0
    for i, sz in enumerate(sizes, start=2):
        S[i, rng.choice(d, size=int(sz), replace=False)] = 1.0
    p = predict_fn(S * x0[None, :] + (1.0 - S) * x_base[None, :])
    w = np.ones(m); w[0] = 1e6; w[1] = 1e6
    return np.abs(Ridge(alpha=1e-4).fit(S, p - p[1], sample_weight=w).coef_)


def comp_suff_at_k(predict_fn, x0, x_base, scores, k=5):
    p0 = float(predict_fn(x0[None, :])[0])
    top = np.argsort(scores)[::-1][:k]
    x_drop = x0.copy(); x_drop[top] = x_base[top]
    x_keep = x_base.copy(); x_keep[top] = x0[top]
    return abs(p0 - float(predict_fn(x_drop[None, :])[0])), abs(p0 - float(predict_fn(x_keep[None, :])[0]))


def cluster_bootstrap_ci(vals, n_boot=2000, seed=42):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def main():
    t0 = time.time()
    df = pd.read_csv(ECG_CSV)
    wave_cols = [c for c in df.columns if c not in META_COLS]
    folds6 = make_stratified_subject_folds(df, n_folds=6)
    test_subjs = sorted(folds6[0])
    val_subjs = sorted(folds6[1])
    train_subjs = sorted([s for f in [2, 3, 4, 5] for s in folds6[f]])
    df_tr = df[df["subject_id"].isin(train_subjs)].reset_index(drop=True)
    df_va = df[df["subject_id"].isin(val_subjs)].reset_index(drop=True)
    df_te = df[df["subject_id"].isin(test_subjs)].reset_index(drop=True)

    cols18 = select_top18_waveform(df_tr, wave_cols, seed=42)
    data18 = fit_transform_18(df_tr, df_va, df_te, cols18)
    print(f"ECG-18f Outer Split: train={len(train_subjs)} ({len(df_tr):,}), val={len(val_subjs)} ({len(df_va):,}), test={len(test_subjs)} ({len(df_te):,})", flush=True)
    print("Selected 18 waveform features:", cols18, flush=True)

    # 1. Outer 3-Seed Training
    outer_res = {}
    deployed_dp = deployed_nondp = None
    for name, act, nm in [("Square_NonDP", "square", 0.0), ("SiLU_NonDP", "silu", 0.0), ("SiLU_DPSGD", "silu", 1.15)]:
        runs = []
        for s in [42, 102, 202]:
            r = train_mlp_18(data18, act=act, noise_mult=nm, seed=s, epochs=20, batch_size=512, lr=3.5e-3, use_proj=(act == "silu"))
            print(f"  [Outer18 {name:12s} s={s}] auroc={r['exact_auroc']:.4f} agree={r['cheb15_agree_pct']:.2f}% rmse={r['cheb15_rmse']:.4f} bnd={r['bounds']} cov={r['test_pert_check']}", flush=True)
            if s == 42 and name == "SiLU_DPSGD":
                deployed_dp = r
            if s == 42 and name == "SiLU_NonDP":
                deployed_nondp = r
            runs.append({k: v for k, v in r.items() if k not in ("model_state", "params_np", "te_p")})
        outer_res[name] = {
            "auroc_mean": round(float(np.mean([x["exact_auroc"] for x in runs])), 4),
            "auroc_std": round(float(np.std([x["exact_auroc"] for x in runs], ddof=1)), 4),
            "cheb15_agree_mean": round(float(np.mean([x["cheb15_agree_pct"] for x in runs])), 2),
            "cheb15_rmse_mean": round(float(np.mean([x["cheb15_rmse"] for x in runs])), 4),
            "runs": runs,
        }

    # Save checkpoints + immediately update Kaggle OpenFHE ecg_bundle.npz & bundle_meta.json!
    xb_outer = data18["X_train"].mean(axis=0).astype(np.float64)
    torch.save({
        "state_dict": deployed_dp["model_state"], "params_np": deployed_dp["params_np"],
        "feature_names": cols18, "bounds": deployed_dp["bounds"], "x_base": xb_outer,
        "train_subjects": train_subjs, "val_subjects": val_subjs, "test_subjects": test_subjs,
    }, OUT_DIR / "ecg18_dp_seed42.pt")
    torch.save({
        "state_dict": deployed_nondp["model_state"], "params_np": deployed_nondp["params_np"],
        "feature_names": cols18,
    }, OUT_DIR / "ecg18_nondp_seed42.pt")

    # Export 20 stratified ECG-18f test queries (balanced across all 6 test subjects) to Kaggle bundle
    rng_q = np.random.default_rng(42)
    q_idx = []
    # Pick 3-4 beats per test patient (6 patients -> 20 queries total)
    for si_i, sid in enumerate(test_subjs):
        sm = np.where(data18["subj_test"] == sid)[0]
        n_pick = 4 if si_i < 2 else 3
        ys = data18["y_test"][sm]
        if len(np.unique(ys)) == 2 and (ys == 0).sum() >= 1 and (ys == 1).sum() >= 2:
            i0, i1 = sm[ys == 0], sm[ys == 1]
            q_idx.extend(rng_q.choice(i0, size=1, replace=False).tolist())
            q_idx.extend(rng_q.choice(i1, size=n_pick - 1, replace=False).tolist())
        else:
            q_idx.extend(rng_q.choice(sm, size=n_pick, replace=False).tolist())
    q_idx = np.array(q_idx[:20], dtype=int)
    W0, b0, W1, b1, W2, b2 = [a.astype(np.float64) for a in deployed_dp["params_np"]]
    np.savez(
        BUNDLE_DIR / "ecg_bundle.npz",
        W0=W0, b0=b0, W1=W1, b1=b1, W2=W2, b2=b2,
        baseline=xb_outer,
        X_eval=data18["X_test"][q_idx].astype(np.float64),
        y_eval=data18["y_test"][q_idx].astype(np.float64),
    )
    bmeta = json.loads((BUNDLE_DIR / "bundle_meta.json").read_text())
    bmeta["ecg"] = {
        "name": "Leipzig ECG",
        "n_blk": 32, "b_step": 4, "g_step": 8,
        "feature_names": cols18,
        "bounds": [{"safe_a": b["safe_a"], "safe_b": b["safe_b"]} for b in deployed_dp["bounds"]],
        "bounds_4l": None,
        "all_features_masked": True,
        "n_queries": 20,
        "pos_queries": int(data18["y_test"][q_idx].sum()),
    }
    (BUNDLE_DIR / "bundle_meta.json").write_text(json.dumps(bmeta, indent=2))
    print(f"Exported clean 18-waveform ecg_bundle.npz (bounds={bmeta['ecg']['bounds']}, pos={bmeta['ecg']['pos_queries']}/20)", flush=True)

    # 2. 5-Fold STRATIFIED Subject-Disjoint CV on ALL 39 Patients (In-Fold 18-Waveform Selection)
    print("\n--- 5-Fold Stratified Subject-Disjoint CV (All 39 Patients, 18 Waveform Features) ---", flush=True)
    folds5 = make_stratified_subject_folds(df, n_folds=5)
    oof_dp_p = np.zeros(len(df), dtype=np.float64)
    oof_nd_p = np.zeros(len(df), dtype=np.float64)
    fold_dp_aucs, fold_nd_aucs, fold_dp_noprex_eval = [], [], []
    fold_eps_r, fold_eps_b = [], []

    methods = ["Gaussian_HSIC", "LIME", "KernelSHAP", "Crypto_HSIC"]
    pat_comp = {m: {} for m in methods}
    pat_suff = {m: {} for m in methods}
    qff_rec = {k: [] for k in ["dp_lt_044", "d4_40_rho", "d4_40_top5", "d4_40_suff", "d8_40_rho", "d8_40_top5",
                               "d4_80_rho", "d4_80_top5", "d4_80_suff", "exact_suff", "zero_suff"]}

    for f in range(5):
        te_s = folds5[f]
        va_s = folds5[(f + 1) % 5]
        tr_s = [s for k in range(5) if k not in (f, (f + 1) % 5) for s in folds5[k]]
        te_mask = df["subject_id"].isin(te_s).values
        df_f_tr = df[df["subject_id"].isin(tr_s)].reset_index(drop=True)
        df_f_va = df[df["subject_id"].isin(va_s)].reset_index(drop=True)
        df_f_te = df[te_mask].reset_index(drop=True)

        f_cols18 = select_top18_waveform(df_f_tr, wave_cols, seed=42 + f)
        fd = fit_transform_18(df_f_tr, df_f_va, df_f_te, f_cols18)
        r_nd = train_mlp_18(fd, act="silu", noise_mult=0.0, seed=42 + f, epochs=18, batch_size=512, lr=3.5e-3, use_proj=True)
        r_dp = train_mlp_18(fd, act="silu", noise_mult=1.15, seed=42 + f, epochs=18, batch_size=512, lr=3.5e-3, use_proj=True)

        oof_nd_p[te_mask] = r_nd["te_p"]
        oof_dp_p[te_mask] = r_dp["te_p"]
        fold_nd_aucs.append(r_nd["exact_auroc"])
        fold_dp_aucs.append(r_dp["exact_auroc"])
        fold_eps_r.append(r_dp["eps_renyi"])
        fold_eps_b.append(r_dp["eps_balle"])
        no_prex = fd["aux_test"] != "N-Prex"
        if len(np.unique(fd["y_test"][no_prex])) == 2:
            fold_dp_noprex_eval.append(float(roc_auc_score(fd["y_test"][no_prex], r_dp["te_p"][no_prex])))
        print(f"  [StratFold {f+1}/5] n_te={len(te_s)} NonDP={r_nd['exact_auroc']:.4f} DP={r_dp['exact_auroc']:.4f} By={r_dp['bounds'][2]['safe_b']} eps={r_dp['eps_renyi']}/{r_dp['eps_balle']}", flush=True)

        # Patient-level XAI across ALL test patients in this fold (15 beats/patient, equal 512 budget)
        p_dp = r_dp["params_np"]
        xb = fd["X_train"].mean(axis=0).astype(np.float64)
        pred_fn = lambda X, _p=p_dp: forward_np(_p, X.astype(np.float32), act="silu")[-1].astype(np.float64)
        for sid in sorted(te_s):
            s_mask = np.where(fd["subj_test"] == sid)[0]
            rng_s = np.random.default_rng(1000 + int(sid))
            ys = fd["y_test"][s_mask]
            if len(np.unique(ys)) == 2 and (ys == 0).sum() >= 3 and (ys == 1).sum() >= 3:
                i0, i1 = s_mask[ys == 0], s_mask[ys == 1]
                n0 = min(len(i0), max(3, int(round(15 * len(i0) / len(s_mask)))))
                n1 = min(len(i1), 15 - n0)
                pick = np.concatenate([rng_s.choice(i0, n0, replace=False), rng_s.choice(i1, n1, replace=False)])
            else:
                pick = rng_s.choice(s_mask, size=min(15, len(s_mask)), replace=False)

            c_acc = {m: [] for m in methods}
            s_acc = {m: [] for m in methods}
            for bi, idx_b in enumerate(pick):
                x0 = fd["X_test"][idx_b].astype(np.float64)
                sd = 5000 + int(sid) * 100 + bi
                sc_ch = explain_crypto_hsic(pred_fn, x0, xb, m=512, seed=sd)
                sc_gh = explain_gaussian_hsic(pred_fn, x0, m=512, seed=sd)
                sc_lm = explain_lime(pred_fn, x0, xb, m=512, seed=sd)
                sc_ks = explain_kernelshap(pred_fn, x0, xb, m=512, seed=sd)
                for mname, sc in [("Gaussian_HSIC", sc_gh), ("LIME", sc_lm), ("KernelSHAP", sc_ks), ("Crypto_HSIC", sc_ch)]:
                    cc_v, sf_v = comp_suff_at_k(pred_fn, x0, xb, sc, k=5)
                    c_acc[mname].append(cc_v)
                    s_acc[mname].append(sf_v)

                if bi < 5:
                    rng_q = np.random.default_rng(sd)
                    Sq = (rng_q.random((512, 18)) < 0.5).astype(np.float64); Sq[0, :] = 1.0
                    pq = pred_fn(Sq * x0[None, :] + (1.0 - Sq) * xb[None, :])
                    qff_rec["dp_lt_044"].append(float(np.mean(np.abs(pq[:, None] - pq[None, :]) < 0.4422) * 100.0))
                    sc_ex = explain_crypto_hsic(pred_fn, x0, xb, m=512, seed=sd, sigma_p=0.40, d_qff=0)
                    sc_d8 = explain_crypto_hsic(pred_fn, x0, xb, m=512, seed=sd, sigma_p=0.40, d_qff=8)
                    sc_80 = explain_crypto_hsic(pred_fn, x0, xb, m=512, seed=sd, sigma_p=0.80, d_qff=4)
                    sc_z0 = explain_crypto_hsic(pred_fn, x0, np.zeros_like(xb), m=512, seed=sd, sigma_p=0.40, d_qff=4)
                    top_ex = set(np.argsort(sc_ex)[-5:])
                    qff_rec["d4_40_rho"].append(float(spearmanr(sc_ch, sc_ex).statistic))
                    qff_rec["d4_40_top5"].append(len(set(np.argsort(sc_ch)[-5:]) & top_ex) / 5.0 * 100.0)
                    qff_rec["d4_40_suff"].append(comp_suff_at_k(pred_fn, x0, xb, sc_ch, k=5)[1])
                    qff_rec["d8_40_rho"].append(float(spearmanr(sc_d8, sc_ex).statistic))
                    qff_rec["d8_40_top5"].append(len(set(np.argsort(sc_d8)[-5:]) & top_ex) / 5.0 * 100.0)
                    qff_rec["d4_80_rho"].append(float(spearmanr(sc_80, sc_ex).statistic))
                    qff_rec["d4_80_top5"].append(len(set(np.argsort(sc_80)[-5:]) & top_ex) / 5.0 * 100.0)
                    qff_rec["d4_80_suff"].append(comp_suff_at_k(pred_fn, x0, xb, sc_80, k=5)[1])
                    qff_rec["exact_suff"].append(comp_suff_at_k(pred_fn, x0, xb, sc_ex, k=5)[1])
                    qff_rec["zero_suff"].append(comp_suff_at_k(pred_fn, x0, xb, sc_z0, k=5)[1])

            for mname in methods:
                pat_comp[mname][int(sid)] = float(np.mean(c_acc[mname]))
                pat_suff[mname][int(sid)] = float(np.mean(s_acc[mname]))

    # Within-patient AUROC across the 24 two-class patients
    wp_dp, wp_nd, per_pat_table = [], [], []
    for sid, grp in df.groupby("subject_id"):
        y_g = grp["Target_Abnormal"].values
        idx_g = grp.index.values
        n_pos, n_neg = int(y_g.sum()), int((y_g == 0).sum())
        row = {"subject_id": int(sid), "cohort": str(grp["cohort"].iloc[0]), "age": float(grp["age"].iloc[0]),
               "n_beats": int(len(y_g)), "n_pos": n_pos, "n_neg": n_neg}
        if n_pos > 0 and n_neg > 0:
            a_dp = float(roc_auc_score(y_g, oof_dp_p[idx_g]))
            a_nd = float(roc_auc_score(y_g, oof_nd_p[idx_g]))
            wp_dp.append(a_dp); wp_nd.append(a_nd)
            row["wp_auroc_dp"] = round(a_dp, 4); row["wp_auroc_nondp"] = round(a_nd, 4)
        per_pat_table.append(row)

    print(f"5-fold Stratified 18f CV: DP={np.mean(fold_dp_aucs):.4f}±{np.std(fold_dp_aucs, ddof=1):.4f} | NonDP={np.mean(fold_nd_aucs):.4f}±{np.std(fold_nd_aucs, ddof=1):.4f}", flush=True)
    print(f"Within-patient AUROC (n={len(wp_dp)} two-class): DP={np.mean(wp_dp):.4f}±{np.std(wp_dp, ddof=1):.4f} (med {np.median(wp_dp):.4f}) | NonDP={np.mean(wp_nd):.4f}±{np.std(wp_nd, ddof=1):.4f} (med {np.median(wp_nd):.4f})", flush=True)

    # 3. Retrained 5-fold Stratified CV excluding ALL N-Prex beats (B7!)
    df_np = df[df["beat_aux"].fillna("") != "N-Prex"].reset_index(drop=True)
    folds5_np = make_stratified_subject_folds(df_np, n_folds=5)
    np_re_dp, np_re_nd = [], []
    for f in range(5):
        te_s = folds5_np[f]; va_s = folds5_np[(f + 1) % 5]
        tr_s = [s for k in range(5) if k not in (f, (f + 1) % 5) for s in folds5_np[k]]
        d_tr = df_np[df_np["subject_id"].isin(tr_s)].reset_index(drop=True)
        d_va = df_np[df_np["subject_id"].isin(va_s)].reset_index(drop=True)
        d_te = df_np[df_np["subject_id"].isin(te_s)].reset_index(drop=True)
        fc18 = select_top18_waveform(d_tr, wave_cols, seed=42 + f)
        fd = fit_transform_18(d_tr, d_va, d_te, fc18)
        r_nd = train_mlp_18(fd, act="silu", noise_mult=0.0, seed=42 + f, epochs=18, batch_size=512, lr=3.5e-3, use_proj=True)
        r_dp = train_mlp_18(fd, act="silu", noise_mult=1.15, seed=42 + f, epochs=18, batch_size=512, lr=3.5e-3, use_proj=True)
        if not math.isnan(r_dp["exact_auroc"]):
            np_re_dp.append(r_dp["exact_auroc"]); np_re_nd.append(r_nd["exact_auroc"])
    print(f"N-Prex excluded (n_beats={len(df_np):,}) 5-fold retrained: DP={np.mean(np_re_dp):.4f}±{np.std(np_re_dp, ddof=1):.4f} | NonDP={np.mean(np_re_nd):.4f}±{np.std(np_re_nd, ddof=1):.4f}", flush=True)

    # Aggregate patient-level XAI (n=39 independent patients!)
    sids_39 = sorted(pat_comp["Crypto_HSIC"].keys())
    faith39 = {"n_patients": len(sids_39), "beats_per_patient": 15, "total_beats": len(sids_39) * 15, "methods": {}, "raw_p": {}}
    ch_c39 = np.array([pat_comp["Crypto_HSIC"][s] for s in sids_39])
    ch_s39 = np.array([pat_suff["Crypto_HSIC"][s] for s in sids_39])
    for mname in methods:
        vc = np.array([pat_comp[mname][s] for s in sids_39])
        vs = np.array([pat_suff[mname][s] for s in sids_39])
        faith39["methods"][mname] = {
            "comp_mean": round(float(vc.mean()), 4), "comp_ci": cluster_bootstrap_ci(vc),
            "suff_mean": round(float(vs.mean()), 4), "suff_ci": cluster_bootstrap_ci(vs),
        }
        if mname != "Crypto_HSIC":
            faith39["raw_p"][mname] = {"comp": float(wilcoxon(ch_c39, vc).pvalue), "suff": float(wilcoxon(ch_s39, vs).pvalue)}
    print("\n--- All-39-Patient Subject-Level XAI Faithfulness (n=39 patients, 585 beats) ---", flush=True)
    for mname, mv in faith39["methods"].items():
        print(f"  {mname:15s}: Comp={mv['comp_mean']:.4f} {mv['comp_ci']} | Suff={mv['suff_mean']:.4f} {mv['suff_ci']}", flush=True)
    print("  Raw patient-level Wilcoxon p:", faith39["raw_p"], flush=True)

    out = {
        "l2_proj": list(L2_PROJ),
        "outer_18waveform_features": cols18,
        "outer_split": {"train_subjects": train_subjs, "val_subjects": val_subjs, "test_subjects": test_subjs},
        "outer_3seed": outer_res,
        "group_cv5_18waveform": {
            "NonDP_mean": round(float(np.mean(fold_nd_aucs)), 4), "NonDP_std": round(float(np.std(fold_nd_aucs, ddof=1)), 4),
            "NonDP_folds": [round(x, 4) for x in fold_nd_aucs],
            "DPSGD_mean": round(float(np.mean(fold_dp_aucs)), 4), "DPSGD_std": round(float(np.std(fold_dp_aucs, ddof=1)), 4),
            "DPSGD_folds": [round(x, 4) for x in fold_dp_aucs],
            "eps_renyi_mean": round(float(np.mean(fold_eps_r)), 2), "eps_balle_mean": round(float(np.mean(fold_eps_b)), 2),
            "within_patient_24_dp": {"n_patients": len(wp_dp), "mean": round(float(np.mean(wp_dp)), 4), "std": round(float(np.std(wp_dp, ddof=1)), 4), "median": round(float(np.median(wp_dp)), 4)},
            "within_patient_24_nondp": {"n_patients": len(wp_nd), "mean": round(float(np.mean(wp_nd)), 4), "std": round(float(np.std(wp_nd, ddof=1)), 4), "median": round(float(np.median(wp_nd)), 4)},
            "noprex_eval_only_dp": {"mean": round(float(np.mean(fold_dp_noprex_eval)), 4), "std": round(float(np.std(fold_dp_noprex_eval, ddof=1)), 4)},
            "noprex_retrained_dp": {"mean": round(float(np.mean(np_re_dp)), 4), "std": round(float(np.std(np_re_dp, ddof=1)), 4)},
            "noprex_retrained_nondp": {"mean": round(float(np.mean(np_re_nd)), 4), "std": round(float(np.std(np_re_nd, ddof=1)), 4)},
        },
        "faithfulness_39patients": faith39,
        "qff_ablation_39patients": {
            "n_beats": len(qff_rec["dp_lt_044"]),
            "pct_dp_lt_044": round(float(np.mean(qff_rec["dp_lt_044"])), 1),
            "d4_sp040": {"rho": round(float(np.mean(qff_rec["d4_40_rho"])), 4), "top5": round(float(np.mean(qff_rec["d4_40_top5"])), 1), "suff5": round(float(np.mean(qff_rec["d4_40_suff"])), 4)},
            "d8_sp040": {"rho": round(float(np.mean(qff_rec["d8_40_rho"])), 4), "top5": round(float(np.mean(qff_rec["d8_40_top5"])), 1)},
            "d4_sp080": {"rho": round(float(np.mean(qff_rec["d4_80_rho"])), 4), "top5": round(float(np.mean(qff_rec["d4_80_top5"])), 1), "suff5": round(float(np.mean(qff_rec["d4_80_suff"])), 4)},
            "exact_rbf_suff5": round(float(np.mean(qff_rec["exact_suff"])), 4),
            "public_zero_base_suff5": round(float(np.mean(qff_rec["zero_suff"])), 4),
        },
        "per_patient_table": per_pat_table,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "part1_train_cv_xai.json").write_text(json.dumps(out, indent=2))
    print(f"=== PART 1 COMPLETE in {out['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
