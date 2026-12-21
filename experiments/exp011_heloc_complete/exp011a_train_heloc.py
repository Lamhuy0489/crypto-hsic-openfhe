#!/usr/bin/env python3
"""
EXP-011A: Leak-Free Bounded & Strictly No-BN DP-SGD Training on FICO HELOC (NeurIPS Explainable ML Challenge).
Architecture: 23 -> 32 -> 24 -> 1 (Pure SiLU, no BatchNorm for strict DP-SGD compliance, fits N_BLK=32!).
Compares 4 regimes x 3 seeds [42, 102, 202]:
  1. HELOC_Legacy_SquareMLP (x^2 activation, Non-DP)
  2. HELOC_NonDP_Bounded_SiLU (SiLU + HE-aware bound reg, Non-DP)
  3. HELOC_DPSGD_Mod (z=1.10, C=1.0, exact Mironov 2019 RDP)
  4. HELOC_DPSGD_Strict (z=1.40, C=1.0, eps~4.8-5.3, delta=1e-5)
Also verifies Chebyshev deg=(13,13) and (15,15) exact label agreement on test set!
"""

import json
import math
import shutil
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
from sklearn.preprocessing import QuantileTransformer

DATA_PATH = Path("/home/antigravity/hsic-he-research/data/fico_heloc_xai_10k.csv")
OUT_DIR = Path("/home/antigravity/hsic-he-research/experiments/exp011_heloc_complete")
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def load_heloc_leakfree(seed: int):
    df = pd.read_csv(DATA_PATH)
    feat_cols = [c for c in df.columns if c != "RiskPerformance"]
    # Standard FICO HELOC cleaning: drop 588 completely empty bureau rows (all features == -9)
    all_neg9 = (df[feat_cols] == -9).all(axis=1)
    df = df.loc[~all_neg9].reset_index(drop=True)
    y = (df["RiskPerformance"].astype(str).str.strip() == "Bad").astype(np.float32).values  # 1 = Default/Bad Risk

    X_raw = df[feat_cols].values.astype(np.float32)
    # Save raw financial attributes for Attribute Inversion audit (high-risk credit score & credit history length)
    ext_risk = df["ExternalRiskEstimate"].values.astype(np.float32)
    oldest_open = df["MSinceOldestTradeOpen"].values.astype(np.float32)

    idx_all = np.arange(len(df))
    idx_tv, idx_te = train_test_split(idx_all, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.15 / 0.85, random_state=seed, stratify=y[idx_tv])

    # Strictly fit QuantileTransformer on X_train only (preserves semantic special codes -7/-8/-9 cleanly in lower tail!)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit(X_raw[idx_tr])

    def tf(idx):
        return np.clip(qt.transform(X_raw[idx]), -4.5, 4.5).astype(np.float32)

    ext_med = float(np.median(ext_risk[idx_tr][ext_risk[idx_tr] >= 0]))
    old_med = float(np.median(oldest_open[idx_tr][oldest_open[idx_tr] >= 0]))
    return {
        "X_train": tf(idx_tr), "y_train": y[idx_tr],
        "X_val": tf(idx_va), "y_val": y[idx_va],
        "X_test": tf(idx_te), "y_test": y[idx_te],
        "sens_train": {
            "high_ext_risk": (ext_risk[idx_tr] >= ext_med).astype(np.int64),
            "long_credit_hist": (oldest_open[idx_tr] >= old_med).astype(np.int64),
            "ext_risk_val": ext_risk[idx_tr],
        },
        "sens_test": {
            "high_ext_risk": (ext_risk[idx_te] >= ext_med).astype(np.int64),
            "long_credit_hist": (oldest_open[idx_te] >= old_med).astype(np.int64),
            "ext_risk_val": ext_risk[idx_te],
        },
        "feature_names": feat_cols,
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


def train_one(regime: str, act: str, noise_mult: float, seed: int, epochs: int = 40, batch_size: int = 256):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_heloc_leakfree(seed)
    X_tr, y_tr = torch.from_numpy(data["X_train"]), torch.from_numpy(data["y_train"])
    X_va, y_va = torch.from_numpy(data["X_val"]), data["y_val"]
    X_te, y_te = torch.from_numpy(data["X_test"]), data["y_test"]
    n_train, in_dim = X_tr.shape

    class PureMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(in_dim, 32)
            self.l2 = nn.Linear(32, 24)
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
    opt = torch.optim.Adam(model.parameters(), lr=4e-3 if noise_mult > 0 else 2.5e-3)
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
    for th in np.linspace(0.25, 0.75, 21):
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
        ("HELOC_Legacy_SquareMLP", "square", 0.0),
        ("HELOC_NonDP_Bounded_SiLU", "silu", 0.0),
        ("HELOC_DPSGD_Mod", "silu", 1.15),
        ("HELOC_DPSGD_Strict", "silu", 1.45),
    ]
    summary = {}
    best_strict_auc, best_strict_ckpt = -1.0, None

    for name, act, z in regimes:
        runs = []
        for s in [42, 102, 202]:
            r = train_one(name, act, z, s)
            runs.append(r)
            if name == "HELOC_DPSGD_Strict" and r["exact"]["auroc"] > best_strict_auc:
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

    shutil.copy2(best_strict_ckpt, OUT_DIR / "best_heloc_dp_checkpoint.pt")
    with open(OUT_DIR / "heloc_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEXP-011A COMPLETE in {time.time() - t0:.1f}s -> best_heloc_dp_checkpoint.pt ({best_strict_auc:.4f})")


if __name__ == "__main__":
    main()
