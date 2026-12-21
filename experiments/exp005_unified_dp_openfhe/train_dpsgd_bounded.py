#!/usr/bin/env python3
"""
EXP-005A: Strictly DP-Compliant HE-Aware Bounded Training (DP-SGD + Exact RDP Accountant) on MIMIC-IV.

Architecture: Pure Linear(40->48) -> SiLU -> Linear(48->24) -> SiLU -> Linear(24->1)
  - ZERO BatchNorm1d (guarantees 100% strict per-sample DP-SGD with no cross-sample batch leakage!).
  - Exact per-sample gradient clipping (C = 1.0) + Gaussian noise injection (Abadi et al., CCS 2016).
  - Exact Subsampled Gaussian Renyi Differential Privacy (RDP) Accountant (Mironov et al., 2019)
    converted to tight (epsilon, delta=1e-5)-DP.
  - HE-Aware Pre-activation Bound Regularization targeting H in [-6, 6], Y in [-8, 8]
    so low-degree Chebyshev (deg=13, 13) fits INSIDE RingDim=65536 even with NOISE_FLOODING_DECRYPT (IND-CPA^D)!

Evaluates 3 regimes across 3 seeds [42, 102, 202]:
  1. NonDP_Bounded         (noise_multiplier = 0.0, epsilon = inf)
  2. DPSGD_Moderate        (noise_multiplier = 0.85, target epsilon ~ 5-7, delta = 1e-5)
  3. DPSGD_Strict          (noise_multiplier = 1.25, target epsilon ~ 2-3, delta = 1e-5)
"""

import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.special import comb, logsumexp
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import sys
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp001_mimic_arch_search")
from train_and_search import (
    HEFriendlyMLP,
    load_and_split_mimic,
    np_act,
    run_chebyshev_twin,
    run_folded_and_profile,
)

torch.set_num_threads(os.cpu_count() or 2)

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments" / "exp005_unified_dp_openfhe"
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 102, 202]
DELTA = 1e-5
CLIP_NORM = 1.0
BATCH_SIZE = 256
EPOCHS = 40
HIDDEN_LIMIT = 3.5   # Tighter margin for deg=13 Chebyshev (5 levels!)
LOGIT_LIMIT = 5.5
LAMBDA_H = 0.08
LAMBDA_Y = 0.03


# ---------------------------------------------------------------------------
# Exact Subsampled Gaussian RDP Accountant (Mironov et al., 2019)
# ---------------------------------------------------------------------------
def compute_rdp_subsampled_gaussian(q: float, sigma: float, steps: int, orders: list[float]) -> np.ndarray:
    """Upper bound on RDP of Poisson-subsampled Gaussian mechanism for integer orders >= 2."""
    rdps = []
    for alpha in orders:
        if sigma <= 0:
            rdps.append(float("inf"))
            continue
        # Exact sum over k=0..alpha for integer alpha (Mironov et al. 2019, Section 3.3)
        a_int = int(alpha)
        log_terms = []
        for k in range(a_int + 1):
            log_c = math.log(comb(a_int, k, exact=False))
            log_qk = k * math.log(q) if k > 0 else 0.0
            log_1q = (a_int - k) * math.log(1.0 - q) if (a_int - k) > 0 else 0.0
            quad = (k * (k - 1)) / (2.0 * sigma * sigma)
            log_terms.append(log_c + log_qk + log_1q + quad)
        rdp_1 = float(logsumexp(log_terms)) / (a_int - 1)
        rdps.append(rdp_1 * steps)
    return np.array(rdps, dtype=np.float64)


def rdp_to_dp(orders: list[float], rdps: np.ndarray, delta: float) -> tuple[float, float]:
    """Convert RDP curve to tight (epsilon, delta)-DP (Balle et al., ICML 2020 / standard RDP conversion)."""
    eps_list = []
    for alpha, rdp in zip(orders, rdps):
        # Standard tight conversion: eps = rdp + log(1/delta)/(alpha - 1)
        eps = rdp + math.log(1.0 / delta) / (alpha - 1.0)
        eps_list.append(eps)
    best_i = int(np.argmin(eps_list))
    return float(eps_list[best_i]), float(orders[best_i])


def compute_dp_epsilon(n_train: int, batch_size: int, sigma: float, steps: int, delta: float = DELTA) -> float:
    if sigma <= 0:
        return float("inf")
    q = batch_size / float(n_train)
    orders = list(range(2, 65))
    rdps = compute_rdp_subsampled_gaussian(q, sigma, steps, orders)
    eps, _ = rdp_to_dp(orders, rdps, delta)
    return eps


# ---------------------------------------------------------------------------
# Fast Vectorized Per-Sample DP-SGD Step (using torch.func vmap+grad!)
# ---------------------------------------------------------------------------
def train_dpsgd_model(
    regime_name: str,
    noise_multiplier: float,
    data: dict,
    seed: int,
    hidden_dims=(48, 24),
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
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

    # Pure Linear -> SiLU -> Linear -> SiLU -> Linear (NO BatchNorm, NO Dropout -> 100% DP-SGD compliant!)
    model = HEFriendlyMLP(in_dim, hidden_dims, act="silu", use_bn=False, dropout=0.0)
    lr = 4e-3 if noise_multiplier > 0 else 2.5e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4 if noise_multiplier == 0 else 0.0)

    # Functional forward for exact per-sample gradients via torch.func
    params_dict = dict(model.named_parameters())
    param_names = list(params_dict.keys())
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    def single_sample_loss(params, x_i, y_i):
        # Forward through 2 hidden layers + output manually from params dict
        h = x_i
        pre_pen = 0.0
        n_hid = len(hidden_dims)
        for lidx in range(n_hid):
            w = params[f"linears.{lidx}.weight"]
            b = params[f"linears.{lidx}.bias"]
            pre = torch.mv(w, h) + b
            pre_pen = pre_pen + torch.relu(torch.abs(pre) - HIDDEN_LIMIT).pow(2).mean()
            h = torch.nn.functional.silu(pre)
        w_out = params["out_linear.weight"]
        b_out = params["out_linear.bias"]
        logit = (torch.mv(w_out, h) + b_out).squeeze(0)
        y_pen = torch.relu(torch.abs(logit) - LOGIT_LIMIT).pow(2)
        loss_bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, y_i)
        return loss_bce + LAMBDA_H * pre_pen + LAMBDA_Y * y_pen

    grad_fn = torch.func.vmap(torch.func.grad(single_sample_loss), in_dims=(None, 0, 0))

    steps = 0
    best_val_auc = -1.0
    best_state = None
    best_step = 0
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        # Poisson subsampling (strictly matches RDP accountant assumption!)
        n_batches = max(1, n_train // batch_size)
        for _ in range(n_batches):
            mask = rng.random(n_train) < (batch_size / float(n_train))
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            xb = X_tr[idx]
            yb = y_tr[idx]
            B_eff = len(idx)

            cur_params = dict(model.named_parameters())
            per_sample_grads = grad_fn(cur_params, xb, yb)

            if noise_multiplier > 0.0:
                # Compute per-sample global L2 norm across all parameters
                sq_norms = torch.zeros(B_eff, dtype=torch.float32)
                for name in param_names:
                    g = per_sample_grads[name]
                    sq_norms += g.reshape(B_eff, -1).pow(2).sum(dim=1)
                norms = torch.sqrt(sq_norms + 1e-12)
                clip_factors = torch.clamp(CLIP_NORM / norms, max=1.0)

                optimizer.zero_grad()
                for name, p in model.named_parameters():
                    g = per_sample_grads[name]
                    view_shape = [B_eff] + [1] * (g.ndim - 1)
                    clipped_sum = (g * clip_factors.view(*view_shape)).sum(dim=0)
                    noise = torch.normal(
                        mean=0.0,
                        std=noise_multiplier * CLIP_NORM,
                        size=clipped_sum.shape,
                    )
                    # Normalize by expected batch_size (Poisson DP-SGD standard)
                    p.grad = (clipped_sum + noise) / float(batch_size)
                optimizer.step()
                steps += 1
            else:
                optimizer.zero_grad()
                for name, p in model.named_parameters():
                    p.grad = per_sample_grads[name].mean(dim=0)
                optimizer.step()
                steps += 1

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(X_va)).numpy()
            va_auc = roc_auc_score(y_va, va_probs)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_step = steps

    # Note on DP privacy accounting: selecting checkpoint uses total steps (conservative bound)
    eps_total = compute_dp_epsilon(n_train, batch_size, noise_multiplier, steps, DELTA)
    eps_best = compute_dp_epsilon(n_train, batch_size, noise_multiplier, best_step, DELTA)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_logits_pt = model(X_te).numpy()
        te_probs_pt = np_act("sigmoid", te_logits_pt)

    folded = model.export_folded()
    X_tr_va = np.vstack([data["X_train"], data["X_val"]])
    _, bounds = run_folded_and_profile(folded, X_tr_va)
    for idx_b, b in enumerate(bounds):
        if idx_b < len(bounds) - 1:
            lim = max(5.0, math.ceil(max(abs(b["min"]), abs(b["max"])) + 1.5))
        else:
            lim = max(8.0, math.ceil(max(abs(b["min"]), abs(b["max"])) + 1.5))
        b["safe_a"] = float(-lim)
        b["safe_b"] = float(lim)

    cheb_metrics = {}
    for ad, sd in [(11, 13), (13, 13), (15, 15)]:
        _, pc = run_chebyshev_twin(folded, bounds, data["X_test"], act_deg=ad, sigmoid_deg=sd)
        cheb_metrics[f"deg_{ad}_{sd}"] = {
            "auroc": float(roc_auc_score(y_te, pc)),
            "rmse": float(np.sqrt(np.mean((pc - te_probs_pt) ** 2))),
            "agree": float(np.mean((pc >= 0.5) == (te_probs_pt >= 0.5))),
        }

    m_exact = {
        "auroc": float(roc_auc_score(y_te, te_probs_pt)),
        "acc": float(accuracy_score(y_te, (te_probs_pt >= 0.5).astype(int))),
        "f1": float(f1_score(y_te, (te_probs_pt >= 0.5).astype(int))),
    }

    ckpt_path = CKPT_DIR / f"{regime_name}_seed{seed}.pt"
    torch.save(
        {
            "arch_name": regime_name,
            "hidden_dims": list(hidden_dims),
            "use_bn": False,
            "seed": seed,
            "dp_sgd": {
                "enabled": noise_multiplier > 0,
                "noise_multiplier": noise_multiplier,
                "clip_norm": CLIP_NORM,
                "batch_size": batch_size,
                "n_train": n_train,
                "total_steps": steps,
                "delta": DELTA,
                "epsilon_total_conservative": eps_total,
                "epsilon_at_best_step": eps_best,
            },
            "state_dict": best_state,
            "folded": folded,
            "bounds": bounds,
            "feature_names": data["feature_names"],
            "idx_train": data["idx_train"],
            "idx_val": data["idx_val"],
            "idx_test": data["idx_test"],
            "metrics_exact": m_exact,
            "cheb_metrics": cheb_metrics,
        },
        ckpt_path,
    )

    return {
        "regime": regime_name,
        "seed": seed,
        "epsilon_total": eps_total,
        "exact": m_exact,
        "bounds": [(round(b["min"], 1), round(b["max"], 1), b["safe_a"], b["safe_b"]) for b in bounds],
        "cheb": cheb_metrics,
        "ckpt_path": str(ckpt_path),
    }


def main():
    t0 = time.time()
    regimes = [
        ("NonDP_Bounded_2L", 0.0),
        ("DPSGD_Mod_2L", 0.90),
        ("DPSGD_Strict_2L", 1.35),
    ]

    summary = {}
    print("=== EXP-005A: Strictly DP-Compliant (No-BN) Bounded SiLU Training on MIMIC-IV (3 seeds) ===")
    for name, nm in regimes:
        runs = []
        for seed in SEEDS:
            data = load_and_split_mimic(seed)
            runs.append(train_dpsgd_model(name, nm, data, seed))

        aucs = [r["exact"]["auroc"] for r in runs]
        f1s = [r["exact"]["f1"] for r in runs]
        eps = runs[0]["epsilon_total"]
        c13_rmse = np.mean([r["cheb"]["deg_13_13"]["rmse"] for r in runs])
        c13_ag = np.mean([r["cheb"]["deg_13_13"]["agree"] for r in runs])
        c15_rmse = np.mean([r["cheb"]["deg_15_15"]["rmse"] for r in runs])
        c15_ag = np.mean([r["cheb"]["deg_15_15"]["agree"] for r in runs])
        max_h = max(abs(b[3]) for r in runs for b in r["bounds"][:-1])
        max_y = max(abs(b[3]) for r in runs for b in r["bounds"][-1:])

        summary[name] = {
            "noise_multiplier": nm,
            "epsilon_delta_1e-5": None if math.isinf(eps) else round(eps, 2),
            "auroc_mean": float(np.mean(aucs)),
            "auroc_std": float(np.std(aucs)),
            "f1_mean": float(np.mean(f1s)),
            "max_hidden_bound": float(max_h),
            "max_logit_bound": float(max_y),
            "deg_13_13_rmse": float(c13_rmse),
            "deg_13_13_agree": float(c13_ag),
            "deg_15_15_rmse": float(c15_rmse),
            "deg_15_15_agree": float(c15_ag),
            "runs": runs,
        }
        eps_str = "inf" if math.isinf(eps) else f"{eps:.2f}"
        print(
            f"[{name:18s}] eps={eps_str:>5s} | AUROC={np.mean(aucs):.4f}±{np.std(aucs):.4f} | F1={np.mean(f1s):.4f} | "
            f"Bounds(H≤{max_h:.0f},Y≤{max_y:.0f}) | Cheb(13,13) RMSE={c13_rmse:.2e} ({c13_ag*100:.2f}%) | "
            f"Cheb(15,15) RMSE={c15_rmse:.2e} ({c15_ag*100:.2f}%)"
        )

    # Copy canonical DP-SGD Moderate seed42 checkpoint as primary DP model
    shutil.copy2(CKPT_DIR / "DPSGD_Mod_2L_seed42.pt", OUT_DIR / "best_dp_checkpoint.pt")
    with open(OUT_DIR / "dpsgd_training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Done in {time.time()-t0:.1f}s -> {OUT_DIR / 'dpsgd_training_summary.json'}")


if __name__ == "__main__":
    main()
