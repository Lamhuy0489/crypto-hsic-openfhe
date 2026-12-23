#!/usr/bin/env python3
"""
EXP-016B: Clean Patient-Disjoint Training & 5-Fold Group CV on Official Leipzig Heart Center ECG v1.0.0.
Resolves Round-2 Audit A4 completely:
  - Uses ALL 39 unique patients (29 children x001-x029 + 10 adults x100-x109), 113,846 usable beats.
  - Explicit subject_id-disjoint outer split (27 train / 6 val / 6 test subjects) stratified by cohort & abnormal rate.
  - Feature selection (top 18 waveform features by ExtraTrees Gini with equal-subject weights + age + gender = 20)
    fit STRICTLY inside the training subjects (zero leakage!).
  - QuantileTransformer fit STRICTLY on training subjects.
  - Evaluates 3 regimes x 3 seeds on the outer subject-disjoint test split AND 5-fold GroupKFold by subject_id
    (both 20-feature and 18-waveform-only ablations).
  - Computes exact Mironov (2019) RDP and Balle et al. (2020) tight epsilon at delta=1e-5.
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
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import QuantileTransformer

ECG_FULL = Path("/home/antigravity/hsic-he-research/data/ecg_leipzig_v1/ecg_beats_features_full.csv")
OUT_DIR = Path("/home/antigravity/hsic-he-research/experiments/exp016_round2_clean_datasets/ecg_clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)

META_COLS = ["subject_id", "record_id", "cohort", "diagnosis", "beat_sample", "beat_symbol", "beat_aux"]
WAVEFORM_COLS = [
    "pre_rr", "post_rr", "mean", "median", "std", "var", "skew", "kurtosis",
    "max", "min", "p2p", "rms", "crest_factor", "form_factor", "zcr", "iqr",
    "mad", "energy", "entropy", "p25", "p75", "hjorth_mob", "hjorth_comp",
    "total_power", "peak_freq", "spectral_entropy", "power_vlf", "power_lf",
    "power_hf", "power_vhf",
]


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
    for li in range(len(layers) - 1):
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


def make_stratified_subject_folds(df: pd.DataFrame, n_folds: int = 5):
    """Assign 39 subjects to n_folds stratified by cohort (child/adult) and subject abnormal rate."""
    subj = (
        df.groupby(["subject_id", "cohort"])["Target_Abnormal"]
        .agg(["count", "mean"])
        .reset_index()
    )
    folds = {f: [] for f in range(n_folds)}
    for cohort in ["child", "adult"]:
        sub = subj[subj["cohort"] == cohort].sort_values(["mean", "count", "subject_id"]).reset_index(drop=True)
        # Snake ordering balances abnormal rate and beat volume across folds
        for idx, row in sub.iterrows():
            block = idx // n_folds
            pos = idx % n_folds
            f = pos if (block % 2 == 0) else (n_folds - 1 - pos)
            folds[f].append(int(row["subject_id"]))
    return folds


def select_top18_waveform_train_only(df_train: pd.DataFrame, seed: int = 42):
    """Select top 18 waveform features strictly on training subjects with equal-subject weights."""
    X_w = df_train[WAVEFORM_COLS].values.astype(np.float32)
    y_w = df_train["Target_Abnormal"].values.astype(np.int64)
    subj_counts = df_train.groupby("subject_id")["Target_Abnormal"].transform("count").values
    sample_w = (1.0 / subj_counts)
    sample_w = sample_w * (len(sample_w) / sample_w.sum())

    et = ExtraTreesClassifier(n_estimators=200, max_depth=12, random_state=seed, n_jobs=-1)
    et.fit(X_w, y_w, sample_weight=sample_w)
    order = np.argsort(et.feature_importances_)[::-1]
    selected = [WAVEFORM_COLS[i] for i in order[:18]]
    return selected


def preprocess_split(df_tr, df_va, df_te, selected_waveform, include_demo: bool = True, seed: int = 42):
    num_cols = (["age"] + selected_waveform) if include_demo else list(selected_waveform)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit(df_tr[num_cols].values)

    def tf(d):
        xn = np.clip(qt.transform(d[num_cols].values), -4.5, 4.5).astype(np.float32)
        if include_demo:
            g = (d["gender"].astype(str).str.strip() == "M").astype(np.float32).values[:, None]
            return np.hstack([xn[:, :1], g, xn[:, 1:]]).astype(np.float32)
        return xn

    fnames = (["age", "gender_M"] + selected_waveform) if include_demo else list(selected_waveform)
    return {
        "X_train": tf(df_tr), "y_train": df_tr["Target_Abnormal"].values.astype(np.float32),
        "subj_train": df_tr["subject_id"].values.astype(np.int64),
        "X_val": tf(df_va), "y_val": df_va["Target_Abnormal"].values.astype(np.float32),
        "subj_val": df_va["subject_id"].values.astype(np.int64),
        "X_test": tf(df_te), "y_test": df_te["Target_Abnormal"].values.astype(np.float32),
        "subj_test": df_te["subject_id"].values.astype(np.int64),
        "raw_age_test": df_te["age"].values.astype(np.float32),
        "raw_gender_test": (df_te["gender"].astype(str).str.strip() == "M").astype(np.int64).values,
        "feature_names": fnames,
    }


def train_mlp(
    data: dict,
    act: str,
    noise_mult: float,
    seed: int,
    epochs: int = 25,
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

    # Mild positive/negative class weighting for balanced calibration (abnormal is 67%, normal 33%)
    pos_rate = float(data["y_train"].mean())
    pos_w = torch.tensor((1.0 - pos_rate) / max(pos_rate, 1e-6), dtype=torch.float32)

    # Equal-subject weights for non-DP only or normalized per-sample weights (bounded in [0.2, 5.0])
    subj_s = pd.Series(data["subj_train"])
    s_cnt = subj_s.map(subj_s.value_counts()).values.astype(np.float32)
    w_eq = (1.0 / s_cnt)
    w_eq = w_eq * (len(w_eq) / w_eq.sum())
    w_eq = np.clip(w_eq, 0.2, 5.0).astype(np.float32)
    w_tr_t = torch.from_numpy(w_eq)

    class PureMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(in_dim, 32)
            self.l2 = nn.Linear(32, 16)
            self.l3 = nn.Linear(16, 1)

        def forward(self, x):
            if act == "square":
                h1 = self.l1(x).pow(2)
                h2 = self.l2(h1).pow(2)
            else:
                h1 = torch.nn.functional.silu(self.l1(x))
                h2 = torch.nn.functional.silu(self.l2(h1))
            return self.l3(h2).squeeze(-1)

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
                + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2)
            )
            return bce + pen
        return bce

    gfn = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0, 0)) if noise_mult > 0 else None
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
                bce = (wb * torch.nn.functional.binary_cross_entropy_with_logits(lg, yb, pos_weight=pos_w, reduction="none")).mean()
                loss = bce
                if act == "silu":
                    loss = loss + 0.08 * (
                        torch.relu(torch.abs(p1) - 3.5).pow(2).mean()
                        + torch.relu(torch.abs(p2) - 3.5).pow(2).mean()
                    ) + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        with torch.no_grad():
            va_p = torch.sigmoid(model(X_va)).numpy()
            va_auc = roc_auc_score(y_va, va_p)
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

    cp15 = eval_cheb_net(layers, bounds, data["X_test"], act, 15, 15)
    agree15 = float(np.mean((cp15 >= 0.5) == (te_p >= 0.5)) * 100.0)
    rmse15 = float(np.sqrt(np.mean((cp15 - te_p) ** 2)))
    auroc15 = float(roc_auc_score(y_te, cp15))

    return {
        "model_state": best_st,
        "layers": layers,
        "bounds": bounds,
        "exact_auroc": exact_auroc,
        "exact_auprc": exact_auprc,
        "cheb15_auroc": auroc15,
        "cheb15_agree_pct": agree15,
        "cheb15_rmse": rmse15,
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
    df = pd.read_csv(ECG_FULL)
    folds = make_stratified_subject_folds(df, n_folds=5)

    # Outer subject-disjoint split: Fold 0 = Test (8 subjects), Fold 1 = Val (8 subjects), Folds 2,3,4 = Train (23 subjects)
    # Check counts: 39 subjects -> 8 test, 8 val, 23 train (~60/20/20 by subject)
    # Better: use 6-fold subject split -> 4 train (26 subj), 1 val (6 subj), 1 test (7 subj) -> ~67/16/17!
    folds6 = make_stratified_subject_folds(df, n_folds=6)
    test_subjs = sorted(folds6[0])
    val_subjs = sorted(folds6[1])
    train_subjs = sorted([s for f in [2, 3, 4, 5] for s in folds6[f]])

    df_tr = df[df["subject_id"].isin(train_subjs)].reset_index(drop=True)
    df_va = df[df["subject_id"].isin(val_subjs)].reset_index(drop=True)
    df_te = df[df["subject_id"].isin(test_subjs)].reset_index(drop=True)

    print(
        f"Outer Subject-Disjoint Split (39 subjects): "
        f"Train={len(train_subjs)} subj ({len(df_tr):,} beats, pos={df_tr['Target_Abnormal'].mean()*100:.1f}%), "
        f"Val={len(val_subjs)} subj ({len(df_va):,} beats, pos={df_va['Target_Abnormal'].mean()*100:.1f}%), "
        f"Test={len(test_subjs)} subj ({len(df_te):,} beats, pos={df_te['Target_Abnormal'].mean()*100:.1f}%)",
        flush=True,
    )

    # Strictly train-only feature selection (A4.3)
    selected_18 = select_top18_waveform_train_only(df_tr, seed=42)
    print("Train-only selected 18 waveform features:", selected_18, flush=True)

    data_20 = preprocess_split(df_tr, df_va, df_te, selected_18, include_demo=True, seed=42)
    data_18 = preprocess_split(df_tr, df_va, df_te, selected_18, include_demo=False, seed=42)

    # Save exact subject split + selected features for downstream XAI / MIA / OpenFHE
    split_meta = {
        "train_subjects": train_subjs,
        "val_subjects": val_subjs,
        "test_subjects": test_subjs,
        "n_beats": {"train": len(df_tr), "val": len(df_va), "test": len(df_te)},
        "pos_rate_pct": {
            "train": round(float(df_tr["Target_Abnormal"].mean() * 100), 2),
            "val": round(float(df_va["Target_Abnormal"].mean() * 100), 2),
            "test": round(float(df_te["Target_Abnormal"].mean() * 100), 2),
        },
        "selected_18_waveform": selected_18,
        "feature_names_20": data_20["feature_names"],
    }

    # Train 3 regimes x 3 seeds on outer subject-disjoint split (20 features)
    outer_results = {}
    best_dp_ckpt = None
    best_nondp_ckpt = None
    for reg, act, nm in [
        ("Square_NonDP", "square", 0.0),
        ("SiLU_NonDP", "silu", 0.0),
        ("SiLU_DPSGD", "silu", 1.15),
    ]:
        runs = []
        for s in [42, 102, 202]:
            res = train_mlp(data_20, act=act, noise_mult=nm, seed=s, epochs=20, batch_size=512, lr=3.5e-3)
            print(
                f"  [Outer 20f] {reg:12s} seed={s} | exact_AUROC={res['exact_auroc']:.4f} "
                f"cheb15_agree={res['cheb15_agree_pct']:.2f}% rmse={res['cheb15_rmse']:.4f} "
                f"eps={res['eps_renyi']}/{res['eps_balle']}",
                flush=True,
            )
            if reg == "SiLU_DPSGD" and s == 42:
                best_dp_ckpt = res
            if reg == "SiLU_NonDP" and s == 42:
                best_nondp_ckpt = res
            runs.append({k: v for k, v in res.items() if k not in ("model_state", "layers")})
        aucs = [r["exact_auroc"] for r in runs]
        outer_results[reg] = {
            "auroc_mean": round(float(np.mean(aucs)), 4),
            "auroc_std": round(float(np.std(aucs)), 4),
            "cheb15_agree_mean": round(float(np.mean([r["cheb15_agree_pct"] for r in runs])), 2),
            "cheb15_rmse_mean": round(float(np.mean([r["cheb15_rmse"] for r in runs])), 4),
            "runs": runs,
        }

    # Save seed-42 DP & Non-DP checkpoints for downstream EXP-016 XAI, MIA, Attr, OpenFHE
    torch.save(
        {
            "state_dict": best_dp_ckpt["model_state"],
            "layers": best_dp_ckpt["layers"],
            "bounds": best_dp_ckpt["bounds"],
            "feature_names": data_20["feature_names"],
            "split_meta": split_meta,
            "metrics": {k: v for k, v in best_dp_ckpt.items() if k not in ("model_state", "layers")},
        },
        OUT_DIR / "ecg_clean_dp_seed42.pt",
    )
    torch.save(
        {
            "state_dict": best_nondp_ckpt["model_state"],
            "layers": best_nondp_ckpt["layers"],
            "bounds": best_nondp_ckpt["bounds"],
            "feature_names": data_20["feature_names"],
            "split_meta": split_meta,
            "metrics": {k: v for k, v in best_nondp_ckpt.items() if k not in ("model_state", "layers")},
        },
        OUT_DIR / "ecg_clean_nondp_seed42.pt",
    )

    # 5-fold GroupKFold by subject_id (both 20f with in-fold selection AND 18f waveform-only)
    print("\n=== 5-Fold Subject-Disjoint GroupKFold (in-fold feature selection) ===", flush=True)
    cv5 = {"20f_NonDP": [], "20f_DPSGD": [], "18f_NonDP": [], "18f_DPSGD": []}
    for f in range(5):
        te_s = folds[f]
        va_s = folds[(f + 1) % 5]
        tr_s = [s for k in range(5) if k not in (f, (f + 1) % 5) for s in folds[k]]
        d_tr = df[df["subject_id"].isin(tr_s)].reset_index(drop=True)
        d_va = df[df["subject_id"].isin(va_s)].reset_index(drop=True)
        d_te = df[df["subject_id"].isin(te_s)].reset_index(drop=True)
        sel18_f = select_top18_waveform_train_only(d_tr, seed=42 + f)
        for tag, inc_demo in [("20f", True), ("18f", False)]:
            dd = preprocess_split(d_tr, d_va, d_te, sel18_f, include_demo=inc_demo, seed=42 + f)
            for mtag, nm in [("NonDP", 0.0), ("DPSGD", 1.15)]:
                r = train_mlp(dd, act="silu", noise_mult=nm, seed=42 + f, epochs=18, batch_size=512, lr=3.5e-3)
                cv5[f"{tag}_{mtag}"].append(r["exact_auroc"])
        print(
            f"  Fold {f}: 20f NonDP={cv5['20f_NonDP'][-1]:.4f}, DP={cv5['20f_DPSGD'][-1]:.4f} | "
            f"18f NonDP={cv5['18f_NonDP'][-1]:.4f}, DP={cv5['18f_DPSGD'][-1]:.4f}",
            flush=True,
        )

    cv5_summary = {
        k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "folds": [round(x, 4) for x in v]}
        for k, v in cv5.items()
    }

    summary = {
        "dataset": "Leipzig Heart Center ECG-Database v1.0.0 (39 subjects, 113,846 beats)",
        "split_meta": split_meta,
        "outer_subject_disjoint_results": outer_results,
        "group_cv5_results": cv5_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "ecg_clean_training_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== ECG CLEAN TRAINING SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
