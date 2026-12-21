#!/usr/bin/env python3
"""
EXP-002A: HE-Aware Bounded Training for Ultra-Fast OpenFHE 128-bit Inference on MIMIC-IV.

Trains 3 compact BN-SiLU architectures with gentle pre-activation bound regularization:
  - B1_BoundedSiLU_2L      (48 -> 24)        [72 hidden neurons, fits RingDim=32768!]
  - B2_BoundedSiLU_Compact (32 -> 16 -> 8)   [56 hidden neurons, 3 hidden layers]
  - B3_BoundedSiLU_Small   (64 -> 32 -> 16)  [112 hidden neurons, 3 hidden layers]

Goal: Keep hidden pre-activations cleanly inside [-5.5, 5.5] and logits inside [-8.5, 8.5]
so low-degree Chebyshev (deg=5 or deg=7 for SiLU, deg=13/15 for Sigmoid) achieves
>99.5% agreement and <5e-3 RMSE with minimal multiplicative depth and fast OpenFHE runtime.
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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
OUT_DIR = ROOT / "experiments" / "exp002_bounded_openfhe"
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 102, 202]
HIDDEN_LIMIT = 4.0   # Soft margin so worst-case perturbations stay within [-6, 6]
LOGIT_LIMIT = 6.5    # Soft margin so worst-case logits stay within [-10, 10]
LAMBDA_H = 0.05
LAMBDA_Y = 0.02
LABEL_SMOOTH = 0.02


def forward_with_preacts(model: HEFriendlyMLP, x: torch.Tensor):
    h = x
    preacts = []
    for lin, bn, act, drop in zip(model.linears, model.bns, model.acts, model.drops):
        pre = bn(lin(h))
        preacts.append(pre)
        h = drop(act(pre))
    logits = model.out_linear(h).squeeze(-1)
    return logits, preacts


def train_bounded(arch_name: str, hidden_dims: tuple, data: dict, seed: int, epochs: int = 80, batch_size: int = 256):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr = torch.from_numpy(data["X_train"])
    y_tr = torch.from_numpy(data["y_train"])
    y_tr_smooth = y_tr * (1.0 - LABEL_SMOOTH) + 0.5 * LABEL_SMOOTH
    X_va = torch.from_numpy(data["X_val"])
    y_va = data["y_val"]
    X_te = torch.from_numpy(data["X_test"])
    y_te = data["y_test"]

    model = HEFriendlyMLP(X_tr.shape[1], hidden_dims, act="silu", use_bn=True, dropout=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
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
            logits, preacts = forward_with_preacts(model, X_tr[idx])
            loss_bce = criterion(logits, y_tr_smooth[idx])

            # Gentle bound regularization on pre-activations and logits
            loss_h = sum(torch.relu(torch.abs(p) - HIDDEN_LIMIT).pow(2).mean() for p in preacts)
            loss_y = torch.relu(torch.abs(logits) - LOGIT_LIMIT).pow(2).mean()
            loss = loss_bce + LAMBDA_H * loss_h + LAMBDA_Y * loss_y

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
        te_probs_pt = np_act("sigmoid", te_logits_pt)

    folded = model.export_folded()
    X_tr_va = np.vstack([data["X_train"], data["X_val"]])
    _, bounds = run_folded_and_profile(folded, X_tr_va)
    te_logits_folded, _ = run_folded_and_profile(folded, data["X_test"])
    fold_err = float(np.max(np.abs(te_logits_folded - te_logits_pt)))

    # Set clean tight Chebyshev bounds with safe margin for perturbations
    for idx_b, b in enumerate(bounds):
        if idx_b < len(bounds) - 1:
            lim = max(6.0, math.ceil(max(abs(b["min"]), abs(b["max"])) + 1.5))
        else:
            lim = max(10.0, math.ceil(max(abs(b["min"]), abs(b["max"])) + 2.0))
        b["safe_a"] = float(-lim)
        b["safe_b"] = float(lim)

    # Evaluate Chebyshev twins at low degrees (deg 5, deg 7, deg 15)
    cheb_metrics = {}
    for ad, sd in [(5, 13), (7, 13), (7, 15), (15, 15)]:
        _, probs_c = run_chebyshev_twin(folded, bounds, data["X_test"], act_deg=ad, sigmoid_deg=sd)
        rmse = float(np.sqrt(np.mean((probs_c - te_probs_pt) ** 2)))
        agree = float(np.mean((probs_c >= 0.5) == (te_probs_pt >= 0.5)))
        auc_c = float(roc_auc_score(y_te, probs_c))
        cheb_metrics[f"deg_{ad}_{sd}"] = {"auroc": auc_c, "rmse": rmse, "agree": agree}

    m_exact = {
        "auroc": float(roc_auc_score(y_te, te_probs_pt)),
        "acc": float(accuracy_score(y_te, (te_probs_pt >= 0.5).astype(int))),
        "f1": float(f1_score(y_te, (te_probs_pt >= 0.5).astype(int))),
    }

    ckpt_path = CKPT_DIR / f"{arch_name}_seed{seed}.pt"
    torch.save(
        {
            "arch_name": arch_name,
            "hidden_dims": list(hidden_dims),
            "seed": seed,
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
        "arch": arch_name,
        "seed": seed,
        "exact": m_exact,
        "fold_err": fold_err,
        "bounds_summary": [(b["min"], b["max"], b["safe_a"], b["safe_b"]) for b in bounds],
        "cheb": cheb_metrics,
        "ckpt_path": str(ckpt_path),
    }


def main():
    t0 = time.time()
    configs = [
        ("B1_BoundedSiLU_2L", (48, 24)),
        ("B2_BoundedSiLU_Compact", (32, 16, 8)),
        ("B3_BoundedSiLU_Small", (64, 32, 16)),
    ]

    results = {}
    print("=== EXP-002A: HE-Aware Bounded Training on MIMIC-IV (3 seeds) ===")
    for name, dims in configs:
        runs = []
        for seed in SEEDS:
            data = load_and_split_mimic(seed)
            runs.append(train_bounded(name, dims, data, seed))

        auc_m = np.mean([r["exact"]["auroc"] for r in runs])
        auc_s = np.std([r["exact"]["auroc"] for r in runs])
        f1_m = np.mean([r["exact"]["f1"] for r in runs])
        c5_rmse = np.mean([r["cheb"]["deg_5_13"]["rmse"] for r in runs])
        c5_ag = np.mean([r["cheb"]["deg_5_13"]["agree"] for r in runs])
        c7_rmse = np.mean([r["cheb"]["deg_7_15"]["rmse"] for r in runs])
        c7_ag = np.mean([r["cheb"]["deg_7_15"]["agree"] for r in runs])
        max_h_bound = max(abs(b[3]) for r in runs for b in r["bounds_summary"][:-1])
        max_y_bound = max(abs(b[3]) for r in runs for b in r["bounds_summary"][-1:])

        results[name] = {
            "dims": list(dims),
            "auroc_mean": float(auc_m),
            "auroc_std": float(auc_s),
            "f1_mean": float(f1_m),
            "max_hidden_safe_bound": float(max_h_bound),
            "max_logit_safe_bound": float(max_y_bound),
            "deg_5_13_rmse": float(c5_rmse),
            "deg_5_13_agree": float(c5_ag),
            "deg_7_15_rmse": float(c7_rmse),
            "deg_7_15_agree": float(c7_ag),
            "runs": runs,
        }
        print(
            f"[{name:22s}] AUROC={auc_m:.4f}±{auc_s:.4f} | F1={f1_m:.4f} | "
            f"Bounds(H≤{max_h_bound:.0f}, Y≤{max_y_bound:.0f}) | "
            f"Cheb(5,13) RMSE={c5_rmse:.2e} ({c5_ag*100:.2f}%) | "
            f"Cheb(7,15) RMSE={c7_rmse:.2e} ({c7_ag*100:.2f}%)"
        )

    out_json = OUT_DIR / "bounded_search_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Done in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
