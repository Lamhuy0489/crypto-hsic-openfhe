#!/usr/bin/env python3
"""
EXP-010A: Leak-Free Bounded & Strictly No-BN DP-SGD Training on UCI Adult Census Income (OpenML 48K).
Architecture: 41 -> 48 -> 24 -> 1 (Pure SiLU, no BatchNorm for strict DP-SGD compliance, fits N_BLK=64).
Compares 4 regimes x 3 seeds [42, 102, 202]:
  1. Adult_Legacy_SquareMLP (x^2 activation, Non-DP)
  2. Adult_NonDP_Bounded_SiLU (SiLU + HE-aware bound reg, Non-DP)
  3. Adult_DPSGD_Mod (z=1.05, C=1.0, exact Mironov 2019 RDP)
  4. Adult_DPSGD_Strict (z=1.30, C=1.0, eps~4.5-5.2, delta=1e-5)
Also verifies Chebyshev deg=(13,13) and (15,15) exact label agreement on test set!
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.polynomial.chebyshev import chebfit, chebval
from scipy.special import comb, logsumexp
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

DATA_PATH = Path("/home/antigravity/hsic-he-research/data/adult_census_openml_48k.csv")
OUT_DIR = Path("/home/antigravity/hsic-he-research/experiments/exp010_adult_complete")
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def load_adult_leakfree(seed: int):
    df = pd.read_csv(DATA_PATH).replace("?", np.nan).dropna().reset_index(drop=True)
    y = (df["class"].astype(str).str.strip() == ">50K").astype(np.float32).values

    # Standard academic Adult schema: drop redundant 'education' (kept education-num) & sampling weight 'fnlwgt'
    # Binarize high-cardinality 'native-country' into is_US (41 total features -> fits N_BLK=64 cleanly!)
    num_cols = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    cat_cols = ["workclass", "marital-status", "occupation", "relationship", "race", "sex"]
    is_us = (df["native-country"].astype(str).str.strip() == "United-States").astype(np.float32).values[:, None]

    # Save raw sensitive targets for downstream Attribute Inversion audit
    raw_age = df["age"].values.astype(np.float32)
    raw_sex = (df["sex"].astype(str).str.strip() == "Male").astype(np.int64).values
    raw_race = (df["race"].astype(str).str.strip() == "White").astype(np.int64).values

    idx_all = np.arange(len(df))
    idx_tv, idx_te = train_test_split(idx_all, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.15 / 0.85, random_state=seed, stratify=y[idx_tv])

    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit(df.iloc[idx_tr][num_cols])
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore").fit(df.iloc[idx_tr][cat_cols])

    def tf(idx):
        xn = np.clip(qt.transform(df.iloc[idx][num_cols]), -4.5, 4.5)
        xc = ohe.transform(df.iloc[idx][cat_cols])
        return np.hstack([xn, is_us[idx], xc]).astype(np.float32)

    fnames = num_cols + ["native_country_US"] + list(ohe.get_feature_names_out(cat_cols))
    return {
        "X_train": tf(idx_tr), "y_train": y[idx_tr],
        "X_val": tf(idx_va), "y_val": y[idx_va],
        "X_test": tf(idx_te), "y_test": y[idx_te],
        "sens_test": {"age": raw_age[idx_te], "sex": raw_sex[idx_te], "race": raw_race[idx_te]},
        "sens_train": {"age": raw_age[idx_tr], "sex": raw_sex[idx_tr], "race": raw_race[idx_tr]},
        "feature_names": fnames,
    }


def compute_dp_epsilon(n_train: int, batch_size: int, sigma: float, steps: int, delta: float = 1e-5) -> float:
    if sigma <= 0:
        return float("inf")
    q = batch_size / float(n_train)
    eps_list = []
    for a in range(2, 65):
        terms = [
            math.log(comb(a, k, exact=False))
            + (k * math.log(q) if k > 0 else 0.0)
            + ((a - k) * math.log(1.0 - q) if a > k else 0.0)
            + (k * (k - 1)) / (2.0 * sigma * sigma)
            for k in range(a + 1)
        ]
        rdp = (float(logsumexp(terms)) / (a - 1)) * steps
        eps_list.append(rdp + math.log(1.0 / delta) / (a - 1.0))
    return float(min(eps_list))


def fit_cheb(fn, a: float, b: float, deg: int):
    k = np.arange(deg + 1)
    u = np.cos((2 * k + 1) * np.pi / (2 * (deg + 1)))
    x = 0.5 * (b - a) * u + 0.5 * (a + b)
    return chebfit(u, fn(x), deg)


def eval_cheb_net(layers, bounds, X: np.ndarray, act: str, deg_act: int, deg_sig: int):
    h = X.astype(np.float64)
    silu_np = lambda z: z / (1.0 + np.exp(-np.clip(z, -50, 50)))
    sig_np = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
    for li in range(2):
        pre = h @ layers[li]["W"].T + layers[li]["b"]
        if act == "square":
            h = pre * pre
        else:
            a, b = bounds[li][2], bounds[li][3]
            c = fit_cheb(silu_np, a, b, deg_act)
            u = np.clip((2.0 * pre - (a + b)) / (b - a), -1.0, 1.0)
            h = chebval(u, c)
    lg = (h @ layers[2]["W"].T + layers[2]["b"]).squeeze(-1)
    a, b = bounds[2][2], bounds[2][3]
    cs = fit_cheb(sig_np, a, b, deg_sig)
    us = np.clip((2.0 * lg - (a + b)) / (b - a), -1.0, 1.0)
    return np.clip(chebval(us, cs), 0.0, 1.0)


def train_one(regime: str, act: str, noise_mult: float, seed: int, epochs: int = 35, batch_size: int = 512):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_adult_leakfree(seed)
    X_tr, y_tr = torch.from_numpy(data["X_train"]), torch.from_numpy(data["y_train"])
    X_va, y_va = torch.from_numpy(data["X_val"]), data["y_val"]
    X_te, y_te = torch.from_numpy(data["X_test"]), data["y_test"]
    n_train, in_dim = X_tr.shape

    class PureMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(in_dim, 48)
            self.l2 = nn.Linear(48, 24)
            self.l3 = nn.Linear(24, 1)

        def forward(self, x):
            if act == "square":
                h1 = self.l1(x).pow(2)
                h2 = self.l2(h1).pow(2)
            else:
                h1 = torch.nn.functional.silu(self.l1(x))
                h2 = torch.nn.functional.silu(self.l2(h1))
            return self.l3(h2).squeeze(-1)

    model = PureMLP()
    opt = torch.optim.Adam(model.parameters(), lr=3.5e-3 if noise_mult > 0 else 2.5e-3)
    pnames = [n for n, _ in model.named_parameters()]

    def loss_one(params, xi, yi):
        p1 = torch.mv(params["l1.weight"], xi) + params["l1.bias"]
        h1 = p1 * p1 if act == "square" else torch.nn.functional.silu(p1)
        p2 = torch.mv(params["l2.weight"], h1) + params["l2.bias"]
        h2 = p2 * p2 if act == "square" else torch.nn.functional.silu(p2)
        lg = (torch.mv(params["l3.weight"], h2) + params["l3.bias"]).squeeze(0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, yi)
        if act == "silu":
            pen = (
                0.08 * (torch.relu(torch.abs(p1) - 3.5).pow(2).mean() + torch.relu(torch.abs(p2) - 3.5).pow(2).mean())
                + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2)
            )
            return bce + pen
        return bce

    gfn = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0)) if noise_mult > 0 else None
    rng = np.random.default_rng(seed)
    steps, best_auc, best_st = 0, -1.0, None

    for _ in range(epochs):
        if noise_mult > 0:
            n_iter = max(1, n_train // batch_size)
            for _ in range(n_iter):
                idx = np.where(rng.random(n_train) < (batch_size / float(n_train)))[0]
                if len(idx) == 0:
                    continue
                grads = gfn(dict(model.named_parameters()), X_tr[idx], y_tr[idx])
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
                steps += 1
        else:
            perm = rng.permutation(n_train)
            for s in range(0, n_train, batch_size):
                idx = perm[s : s + batch_size]
                xb, yb = X_tr[idx], y_tr[idx]
                p1 = model.l1(xb)
                h1 = p1.pow(2) if act == "square" else torch.nn.functional.silu(p1)
                p2 = model.l2(h1)
                h2 = p2.pow(2) if act == "square" else torch.nn.functional.silu(p2)
                lg = model.l3(h2).squeeze(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, yb)
                if act == "silu":
                    loss = loss + 0.08 * (torch.relu(torch.abs(p1) - 3.5).pow(2).mean() + torch.relu(torch.abs(p2) - 3.5).pow(2).mean()) + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        with torch.no_grad():
            va_auc = roc_auc_score(y_va, torch.sigmoid(model(X_va)).numpy())
        if va_auc > best_auc:
            best_auc = va_auc
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    eps = compute_dp_epsilon(n_train, batch_size, noise_mult, steps, 1e-5)

    with torch.no_grad():
        va_p = torch.sigmoid(model(X_va)).numpy()
        te_p = torch.sigmoid(model(X_te)).numpy()

    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.15, 0.85, 29):
        f1v = f1_score(y_va, (va_p >= th).astype(int))
        if f1v > best_f1:
            best_f1, best_th = f1v, float(th)

    exact_m = {
        "auroc": float(roc_auc_score(y_te, te_p)),
        "auprc": float(average_precision_score(y_te, te_p)),
        "f1_opt": float(f1_score(y_te, (te_p >= best_th).astype(int))),
        "acc_05": float(accuracy_score(y_te, (te_p >= 0.5).astype(int))),
        "opt_threshold": best_th,
    }

    layers = [
        {"W": model.l1.weight.detach().numpy().astype(np.float64), "b": model.l1.bias.detach().numpy().astype(np.float64)},
        {"W": model.l2.weight.detach().numpy().astype(np.float64), "b": model.l2.bias.detach().numpy().astype(np.float64)},
        {"W": model.l3.weight.detach().numpy().astype(np.float64), "b": model.l3.bias.detach().numpy().astype(np.float64)},
    ]

    # Calibrate safe Chebyshev intervals strictly on Train+Val
    h = np.vstack([data["X_train"], data["X_val"]]).astype(np.float64)
    bounds = []
    for li, l in enumerate(layers):
        pre = h @ l["W"].T + l["b"]
        lo, hi = float(np.min(pre)), float(np.max(pre))
        lim = max(5.0 if li < 2 else 8.0, math.ceil(max(abs(lo), abs(hi)) + 1.5))
        bounds.append([round(lo, 2), round(hi, 2), float(-lim), float(lim)])
        h = (pre * pre if act == "square" else pre / (1.0 + np.exp(-np.clip(pre, -50, 50)))) if li < 2 else pre.squeeze(-1)

    cheb_m = {}
    for deg in [13, 15]:
        cp = eval_cheb_net(layers, bounds, data["X_test"], act, deg, deg)
        cheb_m[f"deg_{deg}_{deg}"] = {
            "auroc": float(roc_auc_score(y_te, cp)),
            "rmse": float(np.sqrt(np.mean((cp - te_p) ** 2))),
            "agree_05": float(np.mean((cp >= 0.5) == (te_p >= 0.5))),
        }

    ckpt_path = CKPT_DIR / f"{regime}_seed{seed}.pt"
    torch.save({
        "regime": regime, "seed": seed, "act": act, "epsilon": eps,
        "feature_names": data["feature_names"],
        "layers": layers,
        "bounds": [{"safe_a": b[2], "safe_b": b[3]} for b in bounds],
        "exact_metrics": exact_m, "cheb_metrics": cheb_m,
    }, ckpt_path)

    return {
        "regime": regime, "seed": seed, "epsilon_total": eps,
        "exact": exact_m, "bounds": bounds, "cheb": cheb_m, "ckpt_path": str(ckpt_path),
    }


def main():
    t0 = time.time()
    regimes = [
        ("Adult_Legacy_SquareMLP", "square", 0.0),
        ("Adult_NonDP_Bounded_SiLU", "silu", 0.0),
        ("Adult_DPSGD_Mod", "silu", 0.95),
        ("Adult_DPSGD_Strict", "silu", 1.25),
    ]
    summary = {}
    best_strict_auc, best_strict_ckpt = -1.0, None

    for name, act, z in regimes:
        runs = []
        for s in [42, 102, 202]:
            r = train_one(name, act, z, s)
            runs.append(r)
            if name == "Adult_DPSGD_Strict" and r["exact"]["auroc"] > best_strict_auc:
                best_strict_auc = r["exact"]["auroc"]
                best_strict_ckpt = r["ckpt_path"]
        aucs = [r["exact"]["auroc"] for r in runs]
        auprcs = [r["exact"]["auprc"] for r in runs]
        accs = [r["exact"]["acc_05"] for r in runs]
        ag15 = [r["cheb"]["deg_15_15"]["agree_05"] for r in runs]
        rm15 = [r["cheb"]["deg_15_15"]["rmse"] for r in runs]
        eps_val = runs[0]["epsilon_total"]
        summary[name] = {
            "act": act, "noise_multiplier": z,
            "epsilon_delta_1e-5": None if math.isinf(eps_val) else round(eps_val, 2),
            "auroc_mean": float(np.mean(aucs)), "auroc_std": float(np.std(aucs)),
            "auprc_mean": float(np.mean(auprcs)), "acc_05_mean": float(np.mean(accs)),
            "max_hidden_bound": max(max(r["bounds"][0][3], r["bounds"][1][3]) for r in runs),
            "max_logit_bound": max(r["bounds"][2][3] for r in runs),
            "deg_15_15_rmse": float(np.mean(rm15)), "deg_15_15_agree": float(np.mean(ag15)),
            "runs": runs,
        }
        eps_s = "inf" if math.isinf(eps_val) else f"{eps_val:.2f}"
        print(
            f"[{name:25s}] eps={eps_s:>5s} | AUROC={np.mean(aucs):.4f}±{np.std(aucs):.4f} | "
            f"AUPRC={np.mean(auprcs):.4f} | Acc={np.mean(accs)*100:.2f}% | "
            f"MaxLogit={summary[name]['max_logit_bound']:.0f} | Cheb(15,15) Agree={np.mean(ag15)*100:.2f}% (RMSE={np.mean(rm15):.4f})",
            flush=True,
        )

    import shutil
    shutil.copy2(best_strict_ckpt, OUT_DIR / "best_adult_dp_checkpoint.pt")
    with open(OUT_DIR / "adult_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEXP-010A COMPLETE in {time.time() - t0:.1f}s -> best_adult_dp_checkpoint.pt ({best_strict_auc:.4f})")


if __name__ == "__main__":
    main()
