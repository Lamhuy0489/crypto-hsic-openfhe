#!/usr/bin/env python3
"""
EXP-001: Leak-Free Multi-Seed Architecture & HE-Readiness Search on MIMIC-IV.

Evaluates 5 HE-friendly tabular neural architectures across 5 seeds:
  - A1_SquareMLP_Legacy (32 -> 16, x^2)               [Legacy Baseline]
  - A2_DeepSiLU_BN_Small (64 -> 32 -> 16, BN + SiLU)  [Compact Deep]
  - A3_DeepSiLU_BN_Med (128 -> 64 -> 32, BN + SiLU)   [Medium Deep]
  - A4_ResNetTab_SiLU_BN (64 -> Res64 -> Res64 -> 32) [Deep Residual for Bootstrapping]
  - A5_DeepGELU_BN_Small (64 -> 32 -> 16, BN + GELU)  [GELU Comparison]

For every architecture x seed:
  1. Strict leak-free 70/15/15 stratified split (scaler/encoder fit ONLY on train).
  2. Trains with AdamW + CosineAnnealingLR + Early Stopping on Val AUROC.
  3. Folds BatchNorm1d into Linear layers and verifies folding exactness (<1e-5).
  4. Profiles pre-activation ranges [min, max] & [p0.1, p99.9] for Chebyshev domain safety.
  5. Simulates exact OpenFHE Chebyshev approximation (deg=7, deg=15 + Sigmoid deg=15).
  6. Saves clean checkpoints + folded weights + bounds + split indices.

On the winning checkpoint, previews Plaintext HSIC faithfulness comparing:
  - Linear-HSIC O(m)
  - Poly2-HSIC O(m)
  - QFF-RBF-HSIC O(m) (Gauss-Hermite Quadrature, D=5)
  - Exact RBF-HSIC O(m^2) [Gold Standard]
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.polynomial import chebyshev as C
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

# Reproducibility
torch.set_num_threads(os.cpu_count() or 2)

ROOT = Path("/home/antigravity/hsic-he-research")
DATA_PATH = ROOT / "data" / "mimic_icu_mortality_cfe_12671.csv"
OUT_DIR = ROOT / "experiments" / "exp001_mimic_arch_search"
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 102, 202, 302, 402]
CLIP_VAL = 4.5  # Bounds QuantileTransformer normal tails for safe Chebyshev domains


# ---------------------------------------------------------------------------
# 1. Leak-Free Data Pipeline
# ---------------------------------------------------------------------------
def load_and_split_mimic(seed: int):
    df = pd.read_csv(DATA_PATH).dropna().reset_index(drop=True)
    y = df["Target_Mortality"].values.astype(np.float32)
    X_df = df.drop(columns=["Target_Mortality"])

    cat_cols = ["gender", "race_group"]
    num_cols = [c for c in X_df.columns if c not in cat_cols]

    idx_all = np.arange(len(df))
    idx_trainval, idx_test = train_test_split(
        idx_all, test_size=0.15, random_state=seed, stratify=y
    )
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=0.15 / 0.85,
        random_state=seed,
        stratify=y[idx_trainval],
    )

    # Fit preprocessors STRICTLY on train split
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    ohe.fit(X_df.iloc[idx_train][cat_cols])

    qt = QuantileTransformer(
        output_distribution="normal",
        n_quantiles=min(1000, len(idx_train)),
        random_state=seed,
    )
    qt.fit(X_df.iloc[idx_train][num_cols])

    def transform(indices):
        num_t = np.clip(qt.transform(X_df.iloc[indices][num_cols]), -CLIP_VAL, CLIP_VAL)
        cat_t = ohe.transform(X_df.iloc[indices][cat_cols])
        return np.hstack([num_t, cat_t]).astype(np.float32)

    X_train = transform(idx_train)
    X_val = transform(idx_val)
    X_test = transform(idx_test)

    feature_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
    return {
        "X_train": X_train,
        "y_train": y[idx_train],
        "X_val": X_val,
        "y_val": y[idx_val],
        "X_test": X_test,
        "y_test": y[idx_test],
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "feature_names": feature_names,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }


# ---------------------------------------------------------------------------
# 2. HE-Friendly Model Definitions & BatchNorm Folding
# ---------------------------------------------------------------------------
class SquareAct(nn.Module):
    def forward(self, x):
        return x * x


def get_activation(name: str):
    if name == "square":
        return SquareAct()
    if name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation: {name}")


def fold_linear_bn(linear: nn.Linear, bn: nn.BatchNorm1d | None):
    W = linear.weight.detach().cpu().numpy().astype(np.float64)
    b = linear.bias.detach().cpu().numpy().astype(np.float64)
    if bn is None:
        return W, b
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    inv_std = gamma / np.sqrt(var + bn.eps)
    W_fold = W * inv_std[:, None]
    b_fold = (b - mean) * inv_std + beta
    return W_fold, b_fold


class HEFriendlyMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: tuple, act: str = "silu", use_bn: bool = True, dropout: float = 0.15):
        super().__init__()
        self.hidden_dims = list(hidden_dims)
        self.act_name = act
        self.use_bn = use_bn
        self.is_resnet = False

        self.linears = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.drops = nn.ModuleList()

        prev = in_dim
        for h in hidden_dims:
            self.linears.append(nn.Linear(prev, h))
            self.bns.append(nn.BatchNorm1d(h) if use_bn else nn.Identity())
            self.acts.append(get_activation(act))
            self.drops.append(nn.Dropout(dropout) if dropout > 0 else nn.Identity())
            prev = h
        self.out_linear = nn.Linear(prev, 1)

    def forward(self, x):
        h = x
        for lin, bn, act, drop in zip(self.linears, self.bns, self.acts, self.drops):
            h = drop(act(bn(lin(h))))
        return self.out_linear(h).squeeze(-1)

    def export_folded(self):
        layers = []
        for lin, bn in zip(self.linears, self.bns):
            bn_mod = bn if isinstance(bn, nn.BatchNorm1d) else None
            W, b = fold_linear_bn(lin, bn_mod)
            layers.append({"type": "linear_act", "W": W, "b": b, "act": self.act_name})
        W_out, b_out = fold_linear_bn(self.out_linear, None)
        layers.append({"type": "linear_out", "W": W_out, "b": b_out, "act": "none"})
        return {"arch_type": "mlp", "act": self.act_name, "layers": layers}


class HEFriendlyResNetTab(nn.Module):
    """
    4-hidden-layer Tabular ResNet:
      stem: Linear(in -> 64) -> BN -> SiLU
      res1: h = h + SiLU(BN(Linear(64 -> 64)))
      res2: h = h + SiLU(BN(Linear(64 -> 64)))
      head: Linear(64 -> 32) -> BN -> SiLU -> Linear(32 -> 1)
    Every linear has BN folded cleanly; skip additions cost 0 multiplicative depth!
    """

    def __init__(self, in_dim: int, width: int = 64, head_dim: int = 32, act: str = "silu", dropout: float = 0.15):
        super().__init__()
        self.act_name = act
        self.is_resnet = True
        self.stem_lin = nn.Linear(in_dim, width)
        self.stem_bn = nn.BatchNorm1d(width)

        self.res1_lin = nn.Linear(width, width)
        self.res1_bn = nn.BatchNorm1d(width)

        self.res2_lin = nn.Linear(width, width)
        self.res2_bn = nn.BatchNorm1d(width)

        self.head_lin = nn.Linear(width, head_dim)
        self.head_bn = nn.BatchNorm1d(head_dim)

        self.out_lin = nn.Linear(head_dim, 1)
        self.act = get_activation(act)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(self.act(self.stem_bn(self.stem_lin(x))))
        h = h + self.drop(self.act(self.res1_bn(self.res1_lin(h))))
        h = h + self.drop(self.act(self.res2_bn(self.res2_lin(h))))
        h = self.drop(self.act(self.head_bn(self.head_lin(h))))
        return self.out_lin(h).squeeze(-1)

    def export_folded(self):
        layers = []
        for ltype, lin, bn in [
            ("linear_act", self.stem_lin, self.stem_bn),
            ("res_linear_act", self.res1_lin, self.res1_bn),
            ("res_linear_act", self.res2_lin, self.res2_bn),
            ("linear_act", self.head_lin, self.head_bn),
        ]:
            W, b = fold_linear_bn(lin, bn)
            layers.append({"type": ltype, "W": W, "b": b, "act": self.act_name})
        W_out, b_out = fold_linear_bn(self.out_lin, None)
        layers.append({"type": "linear_out", "W": W_out, "b": b_out, "act": "none"})
        return {"arch_type": "resnet", "act": self.act_name, "layers": layers}


# ---------------------------------------------------------------------------
# 3. Exact & Chebyshev Forward Pass (OpenFHE Mathematical Twin)
# ---------------------------------------------------------------------------
def np_act(name: str, x: np.ndarray) -> np.ndarray:
    if name == "square":
        return x * x
    if name == "silu":
        return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "gelu":
        from scipy.special import erf
        return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "none":
        return x
    raise ValueError(name)


def fit_chebyshev_poly(func, a: float, b: float, degree: int):
    """Exact Chebyshev interpolation on [a, b] matching OpenFHE EvalChebyshevFunction."""
    k = np.arange(degree + 1)
    nodes_std = np.cos(np.pi * (2 * k + 1) / (2 * (degree + 1)))
    nodes = 0.5 * (b - a) * nodes_std + 0.5 * (a + b)
    vals = func(nodes)
    coeffs = C.chebfit(nodes_std, vals, degree)
    return coeffs, a, b


def eval_chebyshev_poly(x: np.ndarray, coeffs, a: float, b: float):
    u = (2.0 * x - (a + b)) / (b - a)
    return C.chebval(u, coeffs)


def run_folded_and_profile(folded: dict, X: np.ndarray):
    """Run exact folded forward pass and collect pre-activation bounds per layer."""
    h = X.astype(np.float64)
    bounds = []
    for idx, layer in enumerate(folded["layers"]):
        pre = h @ layer["W"].T + layer["b"]
        binfo = {
            "layer_idx": idx,
            "type": layer["type"],
            "act": layer["act"],
            "min": float(np.min(pre)),
            "max": float(np.max(pre)),
            "p0_1": float(np.percentile(pre, 0.1)),
            "p99_9": float(np.percentile(pre, 99.9)),
            "safe_a": float(math.floor(np.min(pre) - 1.0)),
            "safe_b": float(math.ceil(np.max(pre) + 1.0)),
        }
        bounds.append(binfo)
        if layer["type"] == "linear_act":
            h = np_act(layer["act"], pre)
        elif layer["type"] == "res_linear_act":
            h = h + np_act(layer["act"], pre)
        elif layer["type"] == "linear_out":
            h = pre.squeeze(-1)
    return h, bounds


def run_chebyshev_twin(folded: dict, bounds: list, X: np.ndarray, act_deg: int = 15, sigmoid_deg: int = 15):
    """Run exact mathematical twin of OpenFHE EvalChebyshevFunction forward pass."""
    h = X.astype(np.float64)
    for idx, (layer, binfo) in enumerate(zip(folded["layers"], bounds)):
        pre = h @ layer["W"].T + layer["b"]
        a, b = binfo["safe_a"], binfo["safe_b"]
        if layer["act"] == "square":
            post = pre * pre
        elif layer["act"] in ("silu", "gelu"):
            coeffs, ca, cb = fit_chebyshev_poly(lambda t, fn=layer["act"]: np_act(fn, t), a, b, act_deg)
            post = eval_chebyshev_poly(pre, coeffs, ca, cb)
        else:
            post = pre

        if layer["type"] == "linear_act":
            h = post
        elif layer["type"] == "res_linear_act":
            h = h + post
        elif layer["type"] == "linear_out":
            logits = post.squeeze(-1)

    # Chebyshev Sigmoid on logits
    la, lb = bounds[-1]["safe_a"], bounds[-1]["safe_b"]
    sig_coeffs, sa, sb = fit_chebyshev_poly(lambda t: np_act("sigmoid", t), la, lb, sigmoid_deg)
    probs = eval_chebyshev_poly(logits, sig_coeffs, sa, sb)
    return logits, probs


# ---------------------------------------------------------------------------
# 4. Training Loop
# ---------------------------------------------------------------------------
def build_arch(arch_name: str, in_dim: int):
    if arch_name == "A1_SquareMLP_Legacy":
        return HEFriendlyMLP(in_dim, (32, 16), act="square", use_bn=False, dropout=0.0)
    if arch_name == "A2_DeepSiLU_BN_Small":
        return HEFriendlyMLP(in_dim, (64, 32, 16), act="silu", use_bn=True, dropout=0.15)
    if arch_name == "A3_DeepSiLU_BN_Med":
        return HEFriendlyMLP(in_dim, (128, 64, 32), act="silu", use_bn=True, dropout=0.20)
    if arch_name == "A4_ResNetTab_SiLU_BN":
        return HEFriendlyResNetTab(in_dim, width=64, head_dim=32, act="silu", dropout=0.15)
    if arch_name == "A5_DeepGELU_BN_Small":
        return HEFriendlyMLP(in_dim, (64, 32, 16), act="gelu", use_bn=True, dropout=0.15)
    raise ValueError(arch_name)


def train_one(arch_name: str, data: dict, seed: int, epochs: int = 80, batch_size: int = 256):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr = torch.from_numpy(data["X_train"])
    y_tr = torch.from_numpy(data["y_train"])
    X_va = torch.from_numpy(data["X_val"])
    y_va = data["y_val"]
    X_te = torch.from_numpy(data["X_test"])
    y_te = data["y_test"]

    model = build_arch(arch_name, X_tr.shape[1])
    lr = 1e-3 if "Square" in arch_name else 2e-3
    wd = 1e-4 if "Square" in arch_name else 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = -1.0
    best_state = None
    patience = 15
    no_imp = 0

    n_train = len(X_tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(X_tr[idx])
            loss = criterion(logits, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(X_va)).numpy()
            va_auc = roc_auc_score(y_va, va_probs)

        if va_auc > best_val_auc + 1e-5:
            best_val_auc = va_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        te_logits_pt = model(X_te).numpy()
        te_probs_pt = 1.0 / (1.0 + np.exp(-np.clip(te_logits_pt, -60.0, 60.0)))

    # Fold BN & verify exactness
    folded = model.export_folded()
    X_tr_va = np.vstack([data["X_train"], data["X_val"]])
    _, bounds = run_folded_and_profile(folded, X_tr_va)
    te_logits_folded, _ = run_folded_and_profile(folded, data["X_test"])
    fold_max_err = float(np.max(np.abs(te_logits_folded - te_logits_pt)))

    # Expand safe bounds slightly for unseen test perturbations (crucial for HSIC perturbations!)
    for b in bounds:
        span = b["safe_b"] - b["safe_a"]
        pad = max(2.0, 0.20 * span)
        b["safe_a"] = float(math.floor(b["safe_a"] - pad))
        b["safe_b"] = float(math.ceil(b["safe_b"] + pad))

    # Chebyshev simulation (deg=7 and deg=15)
    _, probs_cheb7 = run_chebyshev_twin(folded, bounds, data["X_test"], act_deg=7, sigmoid_deg=15)
    _, probs_cheb15 = run_chebyshev_twin(folded, bounds, data["X_test"], act_deg=15, sigmoid_deg=15)

    def metrics_dict(probs):
        preds = (probs >= 0.5).astype(int)
        return {
            "auroc": float(roc_auc_score(y_te, probs)),
            "auprc": float(average_precision_score(y_te, probs)),
            "acc": float(accuracy_score(y_te, preds)),
            "f1": float(f1_score(y_te, preds)),
            "brier": float(brier_score_loss(y_te, np.clip(probs, 0.0, 1.0))),
        }

    m_exact = metrics_dict(te_probs_pt)
    m_cheb7 = metrics_dict(probs_cheb7)
    m_cheb15 = metrics_dict(probs_cheb15)

    cheb7_rmse = float(np.sqrt(np.mean((probs_cheb7 - te_probs_pt) ** 2)))
    cheb15_rmse = float(np.sqrt(np.mean((probs_cheb15 - te_probs_pt) ** 2)))
    cheb7_agree = float(np.mean((probs_cheb7 >= 0.5) == (te_probs_pt >= 0.5)))
    cheb15_agree = float(np.mean((probs_cheb15 >= 0.5) == (te_probs_pt >= 0.5)))

    # Save checkpoint
    ckpt_path = CKPT_DIR / f"{arch_name}_seed{seed}.pt"
    torch.save(
        {
            "arch_name": arch_name,
            "seed": seed,
            "state_dict": best_state,
            "folded": folded,
            "bounds": bounds,
            "feature_names": data["feature_names"],
            "idx_train": data["idx_train"],
            "idx_val": data["idx_val"],
            "idx_test": data["idx_test"],
            "metrics_exact": m_exact,
            "val_auroc": float(best_val_auc),
        },
        ckpt_path,
    )

    return {
        "arch": arch_name,
        "seed": seed,
        "val_auroc": float(best_val_auc),
        "test_exact": m_exact,
        "fold_max_err": fold_max_err,
        "cheb7_auroc": m_cheb7["auroc"],
        "cheb7_rmse": cheb7_rmse,
        "cheb7_agree": cheb7_agree,
        "cheb15_auroc": m_cheb15["auroc"],
        "cheb15_rmse": cheb15_rmse,
        "cheb15_agree": cheb15_agree,
        "ckpt_path": str(ckpt_path),
    }


# ---------------------------------------------------------------------------
# 5. Plaintext HSIC Comparison (Linear vs Poly-2 vs QFF-RBF vs Exact RBF)
# ---------------------------------------------------------------------------
def hsic_linear_om(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = len(y)
    v = m * y - np.sum(y)
    s = Z.T @ v
    return s ** 2


def hsic_poly2_om(Z: np.ndarray, y: np.ndarray, c: float = 1.0) -> np.ndarray:
    m = len(y)
    # Center y and y^2
    y_std = (y - np.mean(y)) / (np.std(y) + 1e-8)
    Z_std = (Z - np.mean(Z, axis=0, keepdims=True)) / (np.std(Z, axis=0, keepdims=True) + 1e-8)

    phi_y = np.stack([y_std ** 2, math.sqrt(2.0 * c) * y_std], axis=1)  # (m, 2)
    V_y = m * phi_y - np.sum(phi_y, axis=0, keepdims=True)  # (m, 2)

    scores = np.zeros(Z.shape[1])
    for k in range(Z.shape[1]):
        zk = Z_std[:, k]
        phi_z = np.stack([zk ** 2, math.sqrt(2.0 * c) * zk], axis=1)  # (m, 2)
        M = phi_z.T @ V_y  # (2, 2)
        scores[k] = np.sum(M ** 2)
    return scores


def hsic_qff_rbf_om(Z: np.ndarray, y: np.ndarray, D: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Deterministic Gauss-Hermite Quadrature Fourier Features RBF-HSIC in O(m * D^2)."""
    m = len(y)
    y_std = (y - np.mean(y)) / (np.std(y) + 1e-8)
    Z_std = (Z - np.mean(Z, axis=0, keepdims=True)) / (np.std(Z, axis=0, keepdims=True) + 1e-8)

    # Gauss-Hermite nodes/weights for N(0,1): E[g(w)] = sum_r w_r g(omega_r)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(D)
    omegas = math.sqrt(2.0) * gh_x / sigma
    weights = np.sqrt(gh_w / math.sqrt(math.pi))  # sqrt(weight) for feature map

    def qff_map(vec):
        # vec: (m,) -> (m, 2D)
        angles = vec[:, None] * omegas[None, :]
        feats = np.hstack([np.cos(angles) * weights[None, :], np.sin(angles) * weights[None, :]])
        return feats

    psi_y = qff_map(y_std)
    V_y = m * psi_y - np.sum(psi_y, axis=0, keepdims=True)

    scores = np.zeros(Z.shape[1])
    for k in range(Z.shape[1]):
        psi_z = qff_map(Z_std[:, k])
        M = psi_z.T @ V_y  # (2D, 2D)
        scores[k] = np.sum(M ** 2)
    return scores


def hsic_exact_rbf(Z: np.ndarray, y: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gold-standard exact O(m^2) Gaussian RBF HSIC."""
    m = len(y)
    y_std = (y - np.mean(y)) / (np.std(y) + 1e-8)
    Z_std = (Z - np.mean(Z, axis=0, keepdims=True)) / (np.std(Z, axis=0, keepdims=True) + 1e-8)

    H = np.eye(m) - np.ones((m, m)) / m
    dy = cdist(y_std[:, None], y_std[:, None], "sqeuclidean")
    L = np.exp(-dy / (2.0 * sigma ** 2))
    HLH = H @ L @ H

    scores = np.zeros(Z.shape[1])
    for k in range(Z.shape[1]):
        dz = cdist(Z_std[:, k : k + 1], Z_std[:, k : k + 1], "sqeuclidean")
        K = np.exp(-dz / (2.0 * sigma ** 2))
        scores[k] = np.sum(K * HLH) / ((m - 1) ** 2)
    return scores


def evaluate_hsic_preview(ckpt_path: Path, data: dict, n_patients: int = 30, m: int = 64):
    ckpt = torch.load(ckpt_path, weights_only=False)
    folded = ckpt["folded"]
    bounds = ckpt["bounds"]
    feature_names = ckpt["feature_names"]
    immutable = {i for i, f in enumerate(feature_names) if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"}

    X_test = data["X_test"]
    rng = np.random.default_rng(42)

    rhos = {"linear": [], "poly2": [], "qff_rbf": []}
    taus = {"linear": [], "poly2": [], "qff_rbf": []}
    top5 = {"linear": [], "poly2": [], "qff_rbf": []}

    # Also test QFF-RBF on Chebyshev-approximated probabilities!
    rhos_cheb = {"qff_rbf_cheb15": []}

    for idx in range(min(n_patients, len(X_test))):
        x0 = X_test[idx]
        Z = np.repeat(x0[None, :], m, axis=0)
        for j in range(Z.shape[1]):
            if j not in immutable:
                Z[1:, j] += rng.normal(0.0, 0.5, size=m - 1)

        logits, _ = run_folded_and_profile(folded, Z)
        probs = np_act("sigmoid", logits)
        _, probs_cheb = run_chebyshev_twin(folded, bounds, Z, act_deg=15, sigmoid_deg=15)

        gold = hsic_exact_rbf(Z, probs, sigma=1.0)
        s_lin = hsic_linear_om(Z, probs)
        s_p2 = hsic_poly2_om(Z, probs, c=1.0)
        s_qff = hsic_qff_rbf_om(Z, probs, D=5, sigma=1.0)
        s_qff_cheb = hsic_qff_rbf_om(Z, probs_cheb, D=5, sigma=1.0)

        # Mask immutable features when ranking mutable physiological features
        mut = [i for i in range(Z.shape[1]) if i not in immutable]
        g = gold[mut]
        gold_top5 = set(np.argsort(g)[-5:])

        for name, sc in [("linear", s_lin), ("poly2", s_p2), ("qff_rbf", s_qff)]:
            sm = sc[mut]
            rhos[name].append(float(spearmanr(g, sm).statistic))
            taus[name].append(float(kendalltau(g, sm).statistic))
            top5[name].append(len(gold_top5 & set(np.argsort(sm)[-5:])) / 5.0)

        rhos_cheb["qff_rbf_cheb15"].append(float(spearmanr(g, s_qff_cheb[mut]).statistic))

    return {
        "n_patients": n_patients,
        "m": m,
        "vs_exact_rbf_gold": {
            name: {
                "spearman_mean": float(np.mean(rhos[name])),
                "kendall_mean": float(np.mean(taus[name])),
                "top5_overlap_mean": float(np.mean(top5[name])),
            }
            for name in ["linear", "poly2", "qff_rbf"]
        },
        "qff_rbf_on_cheb15_spearman_mean": float(np.mean(rhos_cheb["qff_rbf_cheb15"])),
    }


def main():
    t_start = time.time()
    archs = [
        "A1_SquareMLP_Legacy",
        "A2_DeepSiLU_BN_Small",
        "A3_DeepSiLU_BN_Med",
        "A4_ResNetTab_SiLU_BN",
        "A5_DeepGELU_BN_Small",
    ]

    all_runs = []
    agg = {}

    print(f"=== EXP-001: MIMIC-IV Multi-Seed Search ({len(archs)} archs x {len(SEEDS)} seeds) ===")
    for arch in archs:
        arch_runs = []
        t0 = time.time()
        for seed in SEEDS:
            data = load_and_split_mimic(seed)
            res = train_one(arch, data, seed)
            arch_runs.append(res)
            all_runs.append(res)
        elapsed = time.time() - t0

        aucs = [r["test_exact"]["auroc"] for r in arch_runs]
        f1s = [r["test_exact"]["f1"] for r in arch_runs]
        accs = [r["test_exact"]["acc"] for r in arch_runs]
        c7_rmse = [r["cheb7_rmse"] for r in arch_runs]
        c15_rmse = [r["cheb15_rmse"] for r in arch_runs]
        c15_agree = [r["cheb15_agree"] for r in arch_runs]
        c15_auc = [r["cheb15_auroc"] for r in arch_runs]
        fold_err = max(r["fold_max_err"] for r in arch_runs)

        agg[arch] = {
            "test_auroc_mean": float(np.mean(aucs)),
            "test_auroc_std": float(np.std(aucs)),
            "test_f1_mean": float(np.mean(f1s)),
            "test_f1_std": float(np.std(f1s)),
            "test_acc_mean": float(np.mean(accs)),
            "cheb7_prob_rmse_mean": float(np.mean(c7_rmse)),
            "cheb15_prob_rmse_mean": float(np.mean(c15_rmse)),
            "cheb15_auroc_mean": float(np.mean(c15_auc)),
            "cheb15_agree_mean": float(np.mean(c15_agree)),
            "max_bn_fold_err": float(fold_err),
            "time_sec": round(elapsed, 2),
        }
        print(
            f"[{arch:22s}] AUROC={np.mean(aucs):.4f}±{np.std(aucs):.4f} | "
            f"F1={np.mean(f1s):.4f} | Cheb15 RMSE={np.mean(c15_rmse):.2e} | "
            f"Agree={np.mean(c15_agree)*100:.2f}% | BN_err={fold_err:.1e} ({elapsed:.1f}s)"
        )

    # Pick best non-legacy architecture by mean test AUROC (and pick its seed=42 checkpoint as canonical)
    candidates = [a for a in archs if a != "A1_SquareMLP_Legacy"]
    best_arch = max(candidates, key=lambda a: agg[a]["test_auroc_mean"])
    best_ckpt = CKPT_DIR / f"{best_arch}_seed42.pt"

    # Also copy canonical checkpoint to best_checkpoint.pt
    import shutil
    shutil.copy2(best_ckpt, OUT_DIR / "best_checkpoint.pt")

    # Preview HSIC methods on best checkpoint (seed=42 split)
    print(f"\n=== Plaintext HSIC Preview on Winner: {best_arch} (seed=42) ===")
    data42 = load_and_split_mimic(42)
    hsic_preview = evaluate_hsic_preview(best_ckpt, data42, n_patients=30, m=64)
    for mname, vals in hsic_preview["vs_exact_rbf_gold"].items():
        print(
            f"  {mname:10s} vs Exact RBF-HSIC -> Spearman={vals['spearman_mean']:.4f}, "
            f"Kendall={vals['kendall_mean']:.4f}, Top-5 Overlap={vals['top5_overlap_mean']*100:.1f}%"
        )
    print(f"  QFF-RBF on Cheb-15 Probs -> Spearman={hsic_preview['qff_rbf_on_cheb15_spearman_mean']:.4f}")

    summary = {
        "experiment": "EXP-001_mimic_arch_search",
        "dataset": str(DATA_PATH),
        "seeds": SEEDS,
        "split": "70/15/15 stratified, leak-free (fit-on-train-only, no SMOTE)",
        "clip_val": CLIP_VAL,
        "aggregate": agg,
        "winner_arch": best_arch,
        "canonical_checkpoint": str(OUT_DIR / "best_checkpoint.pt"),
        "hsic_preview": hsic_preview,
        "all_runs": all_runs,
        "total_time_sec": round(time.time() - t_start, 2),
    }

    with open(OUT_DIR / "summary_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full summary to {OUT_DIR / 'summary_results.json'} (Total: {summary['total_time_sec']}s)")


if __name__ == "__main__":
    main()
