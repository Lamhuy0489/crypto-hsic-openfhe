#!/usr/bin/env python3
"""
EXP-016A: Clean Leak-Free Training on Official PhysioNet MIMIC-IV v2.2 First-24h ICU Mortality Cohort.
Resolves Round-2 Audit A1, A2, A3 completely:
  - Input: /tmp/mimiciv_2_2/mimiciv_2_2_icu24h_cohort.csv (1 row = 1 unique subject_id, strictly [intime, intime+24h],
    los >= 24h, alive past 24h, 39 raw clinical predictors -> 42 encoded inputs fitting N_blk = 64).
  - Strictly split-first 70/15/15 by unique subject_id (stratified on Target_Mortality).
  - Median imputation + QuantileTransformer(normal, [-4.5, 4.5]) + OneHotEncoder fit EXCLUSIVELY on train split.
  - Trains 2-layer MLP (42 -> 48 -> 24 -> 1) across 3 regimes x 3 seeds [42, 102, 202]:
      1. Square_NonDP (CryptoNets-style x^2)
      2. SiLU_NonDP (No-BN SiLU + bound penalty)
      3. SiLU_DPSGD (No-BN SiLU + bound penalty + exact Poisson DP-SGD, Mironov 2019 & Balle 2020 epsilon)
  - Also trains 4-layer DP-SGD MLP (42 -> 48 -> 32 -> 24 -> 16 -> 1) for Deep & Deep+Flood bootstrapping tests.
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

COHORT_CSV = Path("/tmp/mimiciv_2_2/mimiciv_2_2_icu24h_cohort.csv")
OUT_DIR = Path("/home/antigravity/hsic-he-research/experiments/exp016_round2_clean_datasets/mimic_clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_rdp_and_balle(n_train: int, batch_size: int, sigma: float, steps: int, delta: float = 1e-5):
    if sigma <= 0:
        return float("inf"), float("inf")
    q = batch_size / float(n_train)
    mironov_vals = []
    balle_vals = []
    for a in range(2, 65):
        terms = [
            math.log(comb(a, k, exact=False))
            + (k * math.log(q) if k > 0 else 0.0)
            + ((a - k) * math.log(1.0 - q) if a > k else 0.0)
            + (k * (k - 1)) / (2.0 * sigma * sigma)
            for k in range(a + 1)
        ]
        rdp = (float(logsumexp(terms)) / (a - 1)) * steps
        mironov_vals.append(rdp + math.log(1.0 / delta) / (a - 1.0))
        balle_vals.append(
            rdp + math.log((a - 1.0) / a) - (math.log(delta) + math.log(a)) / (a - 1.0)
        )
    return float(min(mironov_vals)), float(min(balle_vals))


def fit_cheb(fn, a: float, b: float, deg: int):
    k = np.arange(deg + 1)
    u = np.cos((2 * k + 1) * np.pi / (2 * (deg + 1)))
    x = 0.5 * (b - a) * u + 0.5 * (a + b)
    return chebfit(u, fn(x), deg)


def eval_cheb_net(layers, bounds, X: np.ndarray, act: str, deg_act: int, deg_sig: int):
    h = X.astype(np.float64)
    silu_np = lambda z: z / (1.0 + np.exp(-np.clip(z, -50, 50)))
    sig_np = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
    n_hid = len(layers) - 1
    for li in range(n_hid):
        pre = h @ layers[li]["W"].T + layers[li]["b"]
        if act == "square":
            h = pre * pre
        else:
            a, b = bounds[li][2], bounds[li][3]
            c = fit_cheb(silu_np, a, b, deg_act)
            u = np.clip((2.0 * pre - (a + b)) / (b - a), -1.0, 1.0)
            h = chebval(u, c)
    lg = (h @ layers[-1]["W"].T + layers[-1]["b"]).squeeze(-1)
    a, b = bounds[-1][2], bounds[-1][3]
    cs = fit_cheb(sig_np, a, b, deg_sig)
    us = np.clip((2.0 * lg - (a + b)) / (b - a), -1.0, 1.0)
    return np.clip(chebval(us, cs), 0.0, 1.0)


def load_mimic24h_leakfree(seed: int):
    df = pd.read_csv(COHORT_CSV)
    assert df["subject_id"].nunique() == len(df), "Expected 1 unique subject_id per row!"
    y = df["Target_Mortality"].values.astype(np.float32)

    cat_cols = ["gender", "race_group"]
    id_target = {"subject_id", "hadm_id", "stay_id", "Target_Mortality"}
    num_cols = [c for c in df.columns if c not in id_target and c not in cat_cols]
    assert len(num_cols) + len(cat_cols) == 39, f"Expected 39 raw features, got {len(num_cols) + len(cat_cols)}"

    idx_all = np.arange(len(df))
    idx_tv, idx_te = train_test_split(idx_all, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.15 / 0.85, random_state=seed, stratify=y[idx_tv])

    # Strictly train-only median imputation + QuantileTransformer + OneHotEncoder
    meds = df.iloc[idx_tr][num_cols].median()
    tr_num = df.iloc[idx_tr][num_cols].fillna(meds).values
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit(tr_num)
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore").fit(df.iloc[idx_tr][cat_cols])

    def tf(idx):
        xn = np.clip(qt.transform(df.iloc[idx][num_cols].fillna(meds).values), -4.5, 4.5)
        xc = ohe.transform(df.iloc[idx][cat_cols])
        return np.hstack([xn, xc]).astype(np.float32)

    fnames = num_cols + list(ohe.get_feature_names_out(cat_cols))
    return {
        "X_train": tf(idx_tr), "y_train": y[idx_tr],
        "X_val": tf(idx_va), "y_val": y[idx_va],
        "X_test": tf(idx_te), "y_test": y[idx_te],
        "idx_train": idx_tr, "idx_val": idx_va, "idx_test": idx_te,
        "raw_age_test": df.iloc[idx_te]["anchor_age"].values.astype(np.float32),
        "raw_gender_test": (df.iloc[idx_te]["gender"].astype(str).str.strip() == "M").astype(np.int64).values,
        "raw_race_white_test": (df.iloc[idx_te]["race_group"].astype(str).str.strip() == "White").astype(np.int64).values,
        "feature_names": fnames,
        "n_total": len(df),
    }


def build_mlp(in_dim: int, hidden_dims: list, act: str):
    class FlexMLP(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [in_dim] + list(hidden_dims) + [1]
            self.linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

        def forward(self, x):
            h = x
            for lin in self.linears[:-1]:
                pre = lin(h)
                h = pre.pow(2) if act == "square" else torch.nn.functional.silu(pre)
            return self.linears[-1](h).squeeze(-1)

    return FlexMLP()


def train_one(
    data: dict,
    hidden_dims: list,
    act: str,
    noise_mult: float,
    seed: int,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 3.5e-3,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_tr = torch.from_numpy(data["X_train"])
    y_tr = torch.from_numpy(data["y_train"])
    X_va = torch.from_numpy(data["X_val"])
    y_va = data["y_val"]
    X_te = torch.from_numpy(data["X_test"])
    y_te = data["y_test"]
    n_train, in_dim = X_tr.shape

    pos_rate = float(data["y_train"].mean())
    # Mild class weight for realistic ~11-12% ICU mortality
    pos_w = torch.tensor(min(5.0, (1.0 - pos_rate) / max(pos_rate, 1e-6)), dtype=torch.float32)

    model = build_mlp(in_dim, hidden_dims, act)
    opt = torch.optim.Adam(model.parameters(), lr=lr if noise_mult > 0 else 2.5e-3)
    pnames = [n for n, _ in model.named_parameters()]
    n_layers = len(hidden_dims) + 1

    def loss_one(params, xi, yi):
        h = xi
        pen = torch.tensor(0.0)
        for li in range(n_layers - 1):
            pre = torch.mv(params[f"linears.{li}.weight"], h) + params[f"linears.{li}.bias"]
            if act == "silu":
                pen = pen + 0.08 * torch.relu(torch.abs(pre) - 3.5).pow(2).mean()
            h = pre * pre if act == "square" else torch.nn.functional.silu(pre)
        lg = (torch.mv(params[f"linears.{n_layers-1}.weight"], h) + params[f"linears.{n_layers-1}.bias"]).squeeze(0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, yi, pos_weight=pos_w)
        if act == "silu":
            pen = pen + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2)
            return bce + pen
        return bce

    gfn = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0)) if noise_mult > 0 else None
    rng = np.random.default_rng(seed)
    steps, best_auc, best_st = 0, -1.0, None
    q = batch_size / float(n_train)

    for _ in range(epochs):
        if noise_mult > 0:
            n_iter = max(1, n_train // batch_size)
            for _ in range(n_iter):
                idx = np.where(rng.random(n_train) < q)[0]
                if len(idx) == 0:
                    continue
                grads = gfn(dict(model.named_parameters()), X_tr[idx], y_tr[idx])
                B_eff = len(idx)
                clip_norm = 5.0
                sq = torch.zeros(B_eff)
                for n in pnames:
                    sq += grads[n].reshape(B_eff, -1).pow(2).sum(dim=1)
                cf = torch.clamp(clip_norm / torch.sqrt(sq + 1e-12), max=1.0)
                opt.zero_grad()
                for n, p in model.named_parameters():
                    g = grads[n]
                    cs = (g * cf.view([B_eff] + [1] * (g.ndim - 1))).sum(dim=0)
                    p.grad = (cs + torch.normal(0.0, noise_mult * clip_norm, size=cs.shape)) / float(batch_size)
                opt.step()
                steps += 1
        else:
            perm = rng.permutation(n_train)
            for s in range(0, n_train, batch_size):
                idx = perm[s : s + batch_size]
                xb, yb = X_tr[idx], y_tr[idx]
                h = xb
                pen = 0.0
                for lin in model.linears[:-1]:
                    pre = lin(h)
                    if act == "silu":
                        pen = pen + 0.08 * torch.relu(torch.abs(pre) - 3.5).pow(2).mean()
                    h = pre.pow(2) if act == "square" else torch.nn.functional.silu(pre)
                lg = model.linears[-1](h).squeeze(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, yb, pos_weight=pos_w)
                if act == "silu":
                    loss = loss + pen + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        with torch.no_grad():
            va_auc = roc_auc_score(y_va, torch.sigmoid(model(X_va)).numpy())
        if va_auc > best_auc:
            best_auc = va_auc
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    eps_renyi, eps_balle = compute_rdp_and_balle(n_train, batch_size, noise_mult, steps, 1e-5)

    with torch.no_grad():
        te_p = torch.sigmoid(model(X_te)).numpy()
    exact_auroc = float(roc_auc_score(y_te, te_p))
    exact_auprc = float(average_precision_score(y_te, te_p))

    layers = [
        {"W": lin.weight.detach().numpy().astype(np.float64), "b": lin.bias.detach().numpy().astype(np.float64)}
        for lin in model.linears
    ]
    h = np.vstack([data["X_train"], data["X_val"]]).astype(np.float64)
    bounds = []
    for li, l in enumerate(layers):
        pre = h @ l["W"].T + l["b"]
        lo, hi = float(np.min(pre)), float(np.max(pre))
        lim = max(5.0 if li < len(layers) - 1 else 8.0, math.ceil(max(abs(lo), abs(hi)) + 1.5))
        bounds.append([round(lo, 2), round(hi, 2), float(-lim), float(lim)])
        h = (pre * pre if act == "square" else pre / (1.0 + np.exp(-np.clip(pre, -50, 50)))) if li < len(layers) - 1 else pre.squeeze(-1)

    deg = 15 if len(hidden_dims) == 2 else 13
    cp = eval_cheb_net(layers, bounds, data["X_test"], act, deg, deg)
    agree = float(np.mean((cp >= 0.5) == (te_p >= 0.5)) * 100.0)
    rmse = float(np.sqrt(np.mean((cp - te_p) ** 2)))
    auroc_c = float(roc_auc_score(y_te, cp))

    return {
        "model_state": best_st,
        "layers": layers,
        "bounds": bounds,
        "hidden_dims": list(hidden_dims),
        "exact_auroc": exact_auroc,
        "exact_auprc": exact_auprc,
        "cheb_deg": deg,
        "cheb_auroc": auroc_c,
        "cheb_agree_pct": agree,
        "cheb_rmse": rmse,
        "val_auroc": float(best_auc),
        "n_train": int(n_train),
        "steps": int(steps),
        "q": round(q, 5),
        "sigma_dp": float(noise_mult),
        "eps_renyi": round(eps_renyi, 4) if math.isfinite(eps_renyi) else None,
        "eps_balle": round(eps_balle, 4) if math.isfinite(eps_balle) else None,
    }


def main():
    t0 = time.time()
    data42 = load_mimic24h_leakfree(42)
    print(
        f"Loaded MIMIC-IV v2.2 24h cohort: n={data42['n_total']:,}, d={len(data42['feature_names'])}, "
        f"train={len(data42['X_train']):,}, val={len(data42['X_val']):,}, test={len(data42['X_test']):,}, "
        f"pos={data42['y_train'].mean()*100:.2f}%",
        flush=True,
    )

    results = {}
    best_dp = None
    best_nondp = None
    for reg, act, nm in [
        ("Square_NonDP", "square", 0.0),
        ("SiLU_NonDP", "silu", 0.0),
        ("SiLU_DPSGD", "silu", 1.25),
    ]:
        runs = []
        for s in [42, 102, 202]:
            d = load_mimic24h_leakfree(s)
            r = train_one(d, hidden_dims=[48, 24], act=act, noise_mult=nm, seed=s, epochs=30, batch_size=512, lr=3.5e-3)
            print(
                f"  [2L] {reg:12s} seed={s} | exact_AUROC={r['exact_auroc']:.4f} AUPRC={r['exact_auprc']:.4f} "
                f"cheb15_agree={r['cheb_agree_pct']:.2f}% rmse={r['cheb_rmse']:.4f} "
                f"eps={r['eps_renyi']}/{r['eps_balle']}",
                flush=True,
            )
            if reg == "SiLU_DPSGD" and s == 42:
                best_dp = r
            if reg == "SiLU_NonDP" and s == 42:
                best_nondp = r
            runs.append({k: v for k, v in r.items() if k not in ("model_state", "layers")})
        aucs = [r["exact_auroc"] for r in runs]
        results[reg] = {
            "auroc_mean": round(float(np.mean(aucs)), 4),
            "auroc_std": round(float(np.std(aucs)), 4),
            "auprc_mean": round(float(np.mean([r["exact_auprc"] for r in runs])), 4),
            "cheb_agree_mean": round(float(np.mean([r["cheb_agree_pct"] for r in runs])), 2),
            "cheb_rmse_mean": round(float(np.mean([r["cheb_rmse"] for r in runs])), 4),
            "runs": runs,
        }

    # 4-layer DP-SGD MLP for Deep / Deep+Flood bootstrapping evaluation
    r4 = train_one(data42, hidden_dims=[48, 32, 24, 16], act="silu", noise_mult=1.25, seed=42, epochs=30, batch_size=512, lr=3.5e-3)
    print(
        f"  [4L] SiLU_DPSGD   seed=42 | exact_AUROC={r4['exact_auroc']:.4f} cheb13_agree={r4['cheb_agree_pct']:.2f}% "
        f"rmse={r4['cheb_rmse']:.4f} eps={r4['eps_renyi']}/{r4['eps_balle']}",
        flush=True,
    )
    results["Deep4L_SiLU_DPSGD"] = {k: v for k, v in r4.items() if k not in ("model_state", "layers")}

    torch.save(
        {
            "state_dict": best_dp["model_state"],
            "layers": best_dp["layers"],
            "bounds": best_dp["bounds"],
            "feature_names": data42["feature_names"],
            "metrics": {k: v for k, v in best_dp.items() if k not in ("model_state", "layers")},
        },
        OUT_DIR / "mimic24h_dp_2l_seed42.pt",
    )
    torch.save(
        {
            "state_dict": best_nondp["model_state"],
            "layers": best_nondp["layers"],
            "bounds": best_nondp["bounds"],
            "feature_names": data42["feature_names"],
            "metrics": {k: v for k, v in best_nondp.items() if k not in ("model_state", "layers")},
        },
        OUT_DIR / "mimic24h_nondp_2l_seed42.pt",
    )
    torch.save(
        {
            "state_dict": r4["model_state"],
            "layers": r4["layers"],
            "bounds": r4["bounds"],
            "feature_names": data42["feature_names"],
            "metrics": {k: v for k, v in r4.items() if k not in ("model_state", "layers")},
        },
        OUT_DIR / "mimic24h_dp_4l_seed42.pt",
    )

    summary = {
        "dataset": "Official PhysioNet MIMIC-IV v2.2 (Adult first ICU stay >= 24h, alive@24h, [intime, intime+24h])",
        "n_total": data42["n_total"],
        "n_train": len(data42["X_train"]),
        "n_val": len(data42["X_val"]),
        "n_test": len(data42["X_test"]),
        "n_features_encoded": len(data42["feature_names"]),
        "feature_names": data42["feature_names"],
        "pos_rate_pct": round(float(data42["y_train"].mean() * 100.0), 2),
        "results": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "mimic24h_training_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== MIMIC-IV v2.2 24H TRAINING SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
