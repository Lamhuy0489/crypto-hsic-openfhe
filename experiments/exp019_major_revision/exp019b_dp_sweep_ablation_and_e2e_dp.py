#!/usr/bin/env python3
"""
EXP-019B: Major Revision Suite — Part B
Covers:
  - MC7 (Plaintext Ablations A0/A1/A2): R_bound & DP-SGD ablation across all 4 datasets.
         Measures AUROC, AUPRC, F1, Brier, % activations/logits outside fixed polynomial bounds,
         Chebyshev deg-15 RMSE & label agreement, Comp@5, Suff@5, and m=512 stability.
  - MC8 (Privacy-Utility-Explainability-Security Trade-off Sweep):
         Across eps_renyi in {0.5, 1.0, 2.0, 4.0, 8.0} + Non-DP on all 4 datasets, reporting ALL 13 criteria
         from Review Table 10:
         Privacy: eps_renyi, eps_balle, delta, sigma_dp, clip_norm C
         Prediction: AUROC, AUPRC, F1, Brier score
         Explainability: Comp@5, Suff@5, Stability (rho @ m=512), Top-5 overlap vs Non-DP model (%)
         Security (Loss MIA): MIA-AUROC, Attack Advantage (max|TPR-FPR|), TPR@1%FPR, TPR@5%FPR
  - MC3 (End-to-End Pipeline DP Feasibility Study):
         Public-bounded clipped DP-mean/std preprocessing (eps_pre=0.20, delta_pre=1e-6),
         public fixed baseline x_base=0 (eps=0), uniform class weighting, fixed epochs (eps_sel=0),
         strict composition eps_total = eps_pre + eps_train on MIMIC-IV, UCI Adult, FICO HELOC,
         plus ECG beat-level vs patient-level DP group-privacy analysis.
"""

import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.polynomial.chebyshev import chebfit, chebval
from scipy.special import comb, gammaln, logsumexp
from scipy.stats import qmc, spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp019_major_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))
sys.path.insert(0, str(ROOT / "experiments/exp017_round3_final_audit"))

import exp016c_full_plaintext_audit as e16
import exp017a_part1_ecg18_train_cv_xai as p1


# =============================================================================
# 1. EXACT RDP/BALLE ACCOUNTANT + SIGMA CALIBRATION
# =============================================================================

def compute_rdp_and_balle(n_train: int, batch_size: int, sigma: float, steps: int, delta: float = 1e-5):
    if sigma <= 0 or steps <= 0:
        return float("inf"), float("inf")
    q = batch_size / float(n_train)
    orders = list(range(2, 65)) + [80, 100, 128, 256]
    best_m, best_b = float("inf"), float("inf")
    for alpha in orders:
        terms = [
            gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
            + (k * math.log(q) if k > 0 else 0.0)
            + ((alpha - k) * math.log(1.0 - q) if alpha > k else 0.0)
            + (k * (k - 1)) / (2.0 * sigma * sigma)
            for k in range(alpha + 1)
        ]
        m_t = max(terms)
        rdp = steps * ((m_t + math.log(sum(math.exp(t - m_t) for t in terms))) / (alpha - 1.0))
        best_m = min(best_m, rdp + math.log(1.0 / delta) / (alpha - 1.0))
        best_b = min(best_b, rdp + math.log((alpha - 1.0) / alpha) - (math.log(delta) + math.log(alpha)) / (alpha - 1.0))
    return float(best_m), float(best_b)


def calibrate_sigma_for_target_eps(n_train: int, batch_size: int, steps: int, target_eps_renyi: float, delta: float = 1e-5) -> float:
    lo, hi = 0.35, 40.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        em, _ = compute_rdp_and_balle(n_train, batch_size, mid, steps, delta)
        if em > target_eps_renyi:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


# =============================================================================
# 2. MODEL & TRAINING ENGINE (EXACT MATCH TO EXP-016A / EXP-017A)
# =============================================================================

def build_mlp(in_dim: int, hidden_dims: list[int]):
    class FlexMLP(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [in_dim] + list(hidden_dims) + [1]
            self.linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

        def forward(self, x):
            h = x
            for lin in self.linears[:-1]:
                h = torch.nn.functional.silu(lin(h))
            return self.linears[-1](h).squeeze(-1)

    return FlexMLP()


def train_mlp_configurable(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hidden_dims: list[int],
    noise_mult: float,
    use_rbound: bool = True,
    use_early_stop: bool = True,
    use_class_weight: bool = True,
    l2_proj: tuple | None = None,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 3.5e-3,
    clip_norm: float = 5.0,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    Xv = torch.from_numpy(X_va.astype(np.float32))
    n_train, in_dim = Xt.shape

    pos_rate = float(y_tr.mean())
    if use_class_weight:
        pos_w = torch.tensor(min(5.0, (1.0 - pos_rate) / max(pos_rate, 1e-6)), dtype=torch.float32)
    else:
        pos_w = torch.tensor(1.0, dtype=torch.float32)

    model = build_mlp(in_dim, hidden_dims)
    opt = torch.optim.Adam(model.parameters(), lr=lr if noise_mult > 0 else 2.5e-3)
    pnames = [n for n, _ in model.named_parameters()]
    n_layers = len(hidden_dims) + 1

    def loss_one(params, xi, yi):
        h = xi
        pen = torch.tensor(0.0)
        for li in range(n_layers - 1):
            pre = torch.mv(params[f"linears.{li}.weight"], h) + params[f"linears.{li}.bias"]
            if use_rbound:
                pen = pen + 0.08 * torch.relu(torch.abs(pre) - 3.5).pow(2).mean()
            h = torch.nn.functional.silu(pre)
        lg = (torch.mv(params[f"linears.{n_layers-1}.weight"], h) + params[f"linears.{n_layers-1}.bias"]).squeeze(0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, yi, pos_weight=pos_w)
        if use_rbound:
            pen = pen + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2)
        return bce + pen

    gfn = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0)) if noise_mult > 0 else None
    rng = np.random.default_rng(seed)
    steps, best_auc, best_st = 0, -1.0, None
    q = batch_size / float(n_train)
    n_iter = max(1, n_train // batch_size)

    for _ in range(epochs):
        if noise_mult > 0:
            for _ in range(n_iter):
                idx = np.where(rng.random(n_train) < q)[0]
                if len(idx) == 0:
                    continue
                grads = gfn(dict(model.named_parameters()), Xt[idx], yt[idx])
                B_eff = len(idx)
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
                if l2_proj is not None and use_rbound:
                    with torch.no_grad():
                        for li, max_n in enumerate(l2_proj):
                            W = model.linears[li].weight
                            norms = W.norm(dim=1, keepdim=True).clamp(min=1e-12)
                            W.mul_(torch.clamp(max_n / norms, max=1.0))
                steps += 1
        else:
            perm = rng.permutation(n_train)
            for s in range(0, n_train, batch_size):
                idx = perm[s : s + batch_size]
                xb, yb = Xt[idx], yt[idx]
                h = xb
                pen = 0.0
                for lin in model.linears[:-1]:
                    pre = lin(h)
                    if use_rbound:
                        pen = pen + 0.08 * torch.relu(torch.abs(pre) - 3.5).pow(2).mean()
                    h = torch.nn.functional.silu(pre)
                lg = model.linears[-1](h).squeeze(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, yb, pos_weight=pos_w)
                if use_rbound:
                    loss = loss + pen + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if l2_proj is not None and use_rbound:
                    with torch.no_grad():
                        for li, max_n in enumerate(l2_proj):
                            W = model.linears[li].weight
                            norms = W.norm(dim=1, keepdim=True).clamp(min=1e-12)
                            W.mul_(torch.clamp(max_n / norms, max=1.0))

        if use_early_stop:
            with torch.no_grad():
                va_auc = roc_auc_score(y_va, torch.sigmoid(model(Xv)).numpy())
            if va_auc > best_auc:
                best_auc = va_auc
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if use_early_stop and best_st is not None:
        model.load_state_dict(best_st)

    eps_renyi, eps_balle = compute_rdp_and_balle(n_train, batch_size, noise_mult, steps, 1e-5)
    layers = [
        {"W": lin.weight.detach().numpy().astype(np.float64), "b": lin.bias.detach().numpy().astype(np.float64)}
        for lin in model.linears
    ]
    return {
        "layers": layers,
        "steps": int(steps),
        "sigma": float(noise_mult),
        "clip_norm": float(clip_norm),
        "eps_renyi": float(eps_renyi),
        "eps_balle": float(eps_balle),
    }


def forward_layers(layers, X: np.ndarray):
    silu = lambda z: z / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    h = np.atleast_2d(X).astype(np.float64)
    pres = []
    for li in range(len(layers) - 1):
        pre = h @ layers[li]["W"].T + layers[li]["b"]
        pres.append(pre)
        h = silu(pre)
    lg = np.atleast_1d((h @ layers[-1]["W"].T + layers[-1]["b"]).squeeze(-1))
    pres.append(lg)
    return pres, sig(lg)


def eval_cheb_unclipped(layers, bounds, X: np.ndarray, deg: int = 15):
    """Evaluate Chebyshev polynomial WITHOUT clipping to detect real CKKS blowup when activations leave bounds!"""
    silu = lambda z: z / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    k = np.arange(deg + 1)
    u_nodes = np.cos((2 * k + 1) * np.pi / (2 * (deg + 1)))

    def fit_c(fn, a, b):
        return chebfit(u_nodes, fn(0.5 * (b - a) * u_nodes + 0.5 * (a + b)), deg)

    h = X.astype(np.float64)
    for li in range(len(layers) - 1):
        pre = h @ layers[li]["W"].T + layers[li]["b"]
        a, b = bounds[li]
        c = fit_c(silu, a, b)
        u = (2.0 * pre - (a + b)) / (b - a)
        h = chebval(np.clip(u, -5.0, 5.0), c)  # cap at +/-5 so float64 doesn't NaN while still registering blowup
    lg = (h @ layers[-1]["W"].T + layers[-1]["b"]).squeeze(-1)
    a, b = bounds[-1]
    cs = fit_c(sig, a, b)
    us = (2.0 * lg - (a + b)) / (b - a)
    return chebval(np.clip(us, -5.0, 5.0), cs)


# =============================================================================
# 3. EXPLAINABILITY & SECURITY METRICS (REVIEW TABLE 10)
# =============================================================================

def gen_antithetic_mask(d: int, m: int, seed: int) -> np.ndarray:
    """Balanced Low-Discrepancy (Scrambled Sobol QMC + Antithetic) masking."""
    n_pairs = (m - 2) // 2
    pow2 = 1
    while pow2 < max(1, n_pairs):
        pow2 *= 2
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    half = (sampler.random(n=pow2)[:n_pairs] >= 0.5).astype(np.float64)
    S = np.zeros((m, d), dtype=np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    S[2 : 2 + 2 * n_pairs : 2] = half
    S[3 : 2 + 2 * n_pairs : 2] = 1.0 - half
    return S


def hsic_qff(S01: np.ndarray, p: np.ndarray, sp: float = 0.40) -> np.ndarray:
    m = len(p)
    c_x = math.exp(-2.0)
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    xi, w_gh = np.polynomial.hermite.hermgauss(4)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / sp
    a_j = w_gh[pos] / math.sqrt(math.pi)
    scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    sc = np.zeros(S01.shape[1], dtype=np.float64)
    for om, aj in zip(omegas, a_j):
        sc += 2.0 * float(aj) * ((S_bar.T @ np.cos(om * p)) ** 2 + (S_bar.T @ np.sin(om * p)) ** 2)
    return scale * sc


def eval_full_suite(
    layers,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    X_ev: np.ndarray,
    baseline: np.ndarray,
    nondp_top5_list: list[set] | None = None,
    ref_bounds: list[tuple[float, float]] | None = None,
):
    pred_fn = lambda X: forward_layers(layers, X)[1]
    pres_te, p_te = forward_layers(layers, X_te)
    auroc = float(roc_auc_score(y_te, p_te))
    auprc = float(average_precision_score(y_te, p_te))
    # F1 at optimal Youden/0.5 threshold (standard 0.5 for consistency)
    f1_05 = float(f1_score(y_te, (p_te >= 0.5).astype(int), zero_division=0))
    brier = float(brier_score_loss(y_te, np.clip(p_te, 0.0, 1.0)))

    # XAI metrics on n=200 queries (fast and precise)
    n_xai = min(200, len(X_ev))
    d = X_tr.shape[1]
    S0 = gen_antithetic_mask(d, 512, seed=42)
    S_stab = [gen_antithetic_mask(d, 512, seed=sd) for sd in [101, 202, 303]]

    comps, suffs, overlaps, top5_sets = [], [], [], []
    for i in range(n_xai):
        x0 = X_ev[i].astype(np.float64)
        X_pert = S0 * x0[None, :] + (1.0 - S0) * baseline[None, :]
        sc = hsic_qff(S0, pred_fn(X_pert))
        c5, s5 = e16.eval_comp_suff(x0, sc, pred_fn, baseline, k=5)
        comps.append(c5)
        suffs.append(s5)
        t5 = set(np.argsort(sc)[-5:].tolist())
        top5_sets.append(t5)
        if nondp_top5_list is not None:
            overlaps.append(len(t5 & nondp_top5_list[i]) / 5.0 * 100.0)

    # Stability on 40 queries x 3 draws
    rhos = []
    for i in range(min(40, n_xai)):
        x0 = X_ev[i].astype(np.float64)
        scs = [hsic_qff(Sm, pred_fn(Sm * x0[None, :] + (1.0 - Sm) * baseline[None, :])) for Sm in S_stab]
        for a_i in range(3):
            for b_i in range(a_i + 1, 3):
                rv = spearmanr(scs[a_i], scs[b_i]).statistic
                if np.isfinite(rv):
                    rhos.append(float(rv))

    # Loss-based MIA (balanced members vs non-members)
    n_mia = min(2000, len(X_tr), len(X_te))
    rng_m = np.random.default_rng(42)
    idx_m = rng_m.choice(len(X_tr), size=n_mia, replace=False)
    idx_nm = rng_m.choice(len(X_te), size=n_mia, replace=False)
    p_m = np.clip(pred_fn(X_tr[idx_m]), 1e-7, 1.0 - 1e-7)
    p_nm = np.clip(pred_fn(X_te[idx_nm]), 1e-7, 1.0 - 1e-7)
    loss_m = -(y_tr[idx_m] * np.log(p_m) + (1.0 - y_tr[idx_m]) * np.log(1.0 - p_m))
    loss_nm = -(y_te[idx_nm] * np.log(p_nm) + (1.0 - y_te[idx_nm]) * np.log(1.0 - p_nm))
    # Lower loss -> member score = -loss
    mia_y = np.concatenate([np.ones(n_mia), np.zeros(n_mia)])
    mia_s = np.concatenate([-loss_m, -loss_nm])
    mia_auc = float(roc_auc_score(mia_y, mia_s))
    fpr, tpr, _ = roc_curve(mia_y, mia_s)
    adv = float(np.max(np.abs(tpr - fpr)))
    tpr_1 = float(np.interp(0.01, fpr, tpr))
    tpr_5 = float(np.interp(0.05, fpr, tpr))

    res = {
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "f1": round(f1_05, 4),
        "brier": round(brier, 4),
        "comp5": round(float(np.mean(comps)), 4),
        "suff5": round(float(np.mean(suffs)), 4),
        "stability_rho": round(float(np.mean(rhos)), 4),
        "top5_overlap_vs_nondp_pct": round(float(np.mean(overlaps)), 1) if overlaps else 100.0,
        "mia_auroc": round(mia_auc, 4),
        "mia_advantage": round(adv, 4),
        "mia_tpr_at_1pct_fpr": round(tpr_1, 4),
        "mia_tpr_at_5pct_fpr": round(tpr_5, 4),
    }

    # Optional polynomial-interval violation & Chebyshev accuracy check (for MC7 R_bound ablation!)
    if ref_bounds is not None:
        # Check activations on test + perturbed samples
        pert_samples = np.vstack([S0 * X_ev[i][None, :] + (1.0 - S0) * baseline[None, :] for i in range(min(30, len(X_ev)))])
        X_chk = np.vstack([X_te[:min(2000, len(X_te))], pert_samples])
        pres_chk, p_chk = forward_layers(layers, X_chk)
        oob_rates = []
        max_abs_vals = []
        for li, pre in enumerate(pres_chk):
            a, b = ref_bounds[li]
            oob = float(np.mean((pre < a) | (pre > b)) * 100.0)
            oob_rates.append(round(oob, 4))
            max_abs_vals.append(round(float(np.max(np.abs(pre))), 3))
        p_cheb = eval_cheb_unclipped(layers, ref_bounds, X_te, deg=15)
        rmse = float(np.sqrt(np.mean((p_te - p_cheb) ** 2)))
        agree = float(np.mean((p_te >= 0.5) == (p_cheb >= 0.5)) * 100.0)
        res["rbound_check"] = {
            "ref_bounds": ref_bounds,
            "max_abs_per_layer": max_abs_vals,
            "pct_oob_per_layer": oob_rates,
            "pct_oob_any_layer_max": max(oob_rates),
            "cheb15_rmse": round(rmse, 5),
            "cheb15_label_agree_pct": round(agree, 2),
        }

    return res, top5_sets


# =============================================================================
# MAIN
# =============================================================================

def main():
    t_all = time.time()
    print("=== EXP-019B: MC7 R_BOUND ABLATION + MC8 EPSILON SWEEP + MC3 E2E DP ===", flush=True)

    all_ds = e16.load_all_4_datasets()

    # Load ECG-18f cleanly
    df_ecg = pd.read_csv(p1.ECG_CSV)
    beats_per_pat = df_ecg.groupby("subject_id").size()
    ecg_granularity = {
        "n_patients": int(len(beats_per_pat)),
        "total_beats": int(beats_per_pat.sum()),
        "beats_per_patient_min": int(beats_per_pat.min()),
        "beats_per_patient_median": float(beats_per_pat.median()),
        "beats_per_patient_mean": round(float(beats_per_pat.mean()), 1),
        "beats_per_patient_max": int(beats_per_pat.max()),
        "note": "Beat-level DP-SGD (eps_renyi=1.96) protects a single heartbeat record; group privacy for a full patient with k beats scales linearly as k*eps in the worst case. True patient-level DP requires user-level DP-FedAvg/subsampling over patients, which is infeasible with only 27 training patients without severe utility collapse.",
    }
    p1_json = json.loads((ROOT / "experiments/exp017_round3_final_audit/ecg18/part1_train_cv_xai.json").read_text())
    cols18 = p1_json["outer_18waveform_features"]
    sp_ecg = p1_json["outer_split"]
    df_e_tr = df_ecg[df_ecg["subject_id"].isin(sp_ecg["train_subjects"])].reset_index(drop=True)
    df_e_va = df_ecg[df_ecg["subject_id"].isin(sp_ecg["val_subjects"])].reset_index(drop=True)
    df_e_te = df_ecg[df_ecg["subject_id"].isin(sp_ecg["test_subjects"])].reset_index(drop=True)
    ecg_fd = p1.fit_transform_18(df_e_tr, df_e_va, df_e_te, cols18)
    del df_ecg, df_e_tr, df_e_va, df_e_te
    all_ds.pop("Leipzig ECG", None)
    gc.collect()

    configs = {
        "MIMIC-IV": {
            "X_tr": all_ds["MIMIC-IV"]["X_train"], "y_tr": all_ds["MIMIC-IV"]["y_train"],
            "X_va": all_ds["MIMIC-IV"]["X_val"], "y_va": all_ds["MIMIC-IV"]["y_val"],
            "X_te": all_ds["MIMIC-IV"]["X_test"], "y_te": all_ds["MIMIC-IV"]["y_test"],
            "hidden": [48, 24], "epochs": 26, "batch_size": 512, "l2_proj": None,
        },
        "Leipzig ECG": {
            "X_tr": ecg_fd["X_train"], "y_tr": ecg_fd["y_train"],
            "X_va": ecg_fd["X_val"], "y_va": ecg_fd["y_val"],
            "X_te": ecg_fd["X_test"], "y_te": ecg_fd["y_test"],
            "hidden": [32, 16], "epochs": 18, "batch_size": 512, "l2_proj": p1.L2_PROJ,
        },
        "UCI Adult": {
            "X_tr": all_ds["UCI Adult"]["X_train"], "y_tr": all_ds["UCI Adult"]["y_train"],
            "X_va": all_ds["UCI Adult"]["X_val"], "y_va": all_ds["UCI Adult"]["y_val"],
            "X_te": all_ds["UCI Adult"]["X_test"], "y_te": all_ds["UCI Adult"]["y_test"],
            "hidden": [48, 24], "epochs": 30, "batch_size": 512, "l2_proj": None,
        },
        "FICO HELOC": {
            "X_tr": all_ds["FICO HELOC"]["X_train"], "y_tr": all_ds["FICO HELOC"]["y_train"],
            "X_va": all_ds["FICO HELOC"]["X_val"], "y_va": all_ds["FICO HELOC"]["y_val"],
            "X_te": all_ds["FICO HELOC"]["X_test"], "y_te": all_ds["FICO HELOC"]["y_test"],
            "hidden": [32, 24], "epochs": 30, "batch_size": 256, "l2_proj": None,
        },
    }
    del all_ds, ecg_fd
    gc.collect()

    out_path = OUT_DIR / "exp019b_dp_sweep_ablation_and_e2e_dp.json"

    # =========================================================================
    # PART 1: MC7 R_BOUND & DP-SGD ABLATION (A0, A1, A2)
    # =========================================================================
    print("\n--- PART 1: MC7 R_BOUND & DP-SGD ABLATION (A0, A1, A2) ---", flush=True)
    mc7_rbound = {}
    for name, cfg in configs.items():
        t0 = time.time()
        X_tr, y_tr, X_va, y_va, X_te, y_te = cfg["X_tr"], cfg["y_tr"], cfg["X_va"], cfg["y_va"], cfg["X_te"], cfg["y_te"]
        idx_ev, _ = train_test_split(np.arange(len(X_te)), train_size=min(250, len(X_te)), random_state=42, stratify=y_te)
        X_ev = X_te[idx_ev]
        base = X_tr.mean(axis=0).astype(np.float64)
        steps_est = cfg["epochs"] * max(1, len(X_tr) // cfg["batch_size"])
        sig_mid = calibrate_sigma_for_target_eps(len(X_tr), cfg["batch_size"], steps_est, target_eps_renyi=4.0)

        # Train A2 first to obtain the tight R_bound-calibrated polynomial domain [-B_A2, B_A2]
        m_a2 = train_mlp_configurable(X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=sig_mid, use_rbound=True, l2_proj=cfg["l2_proj"], epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42)
        pres_va2, _ = forward_layers(m_a2["layers"], X_va)
        tight_bounds = []
        for li, pre in enumerate(pres_va2):
            B = float(math.ceil(float(np.max(np.abs(pre))) + 1.0))
            tight_bounds.append((-B, B))

        # A0: Non-DP, no R_bound
        m_a0 = train_mlp_configurable(X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=0.0, use_rbound=False, l2_proj=None, epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42)
        ev_a0, top5_a0 = eval_full_suite(m_a0["layers"], X_tr, y_tr, X_te, y_te, X_ev, base, None, tight_bounds)

        # A1: DP-SGD (eps~4), NO R_bound
        m_a1 = train_mlp_configurable(X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=sig_mid, use_rbound=False, l2_proj=None, epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42)
        ev_a1, _ = eval_full_suite(m_a1["layers"], X_tr, y_tr, X_te, y_te, X_ev, base, top5_a0, tight_bounds)

        # Evaluate A2 on same tight bounds
        ev_a2, _ = eval_full_suite(m_a2["layers"], X_tr, y_tr, X_te, y_te, X_ev, base, top5_a0, tight_bounds)

        mc7_rbound[name] = {
            "A0_NonDP_NoRbound": {**ev_a0, "eps_renyi": None},
            "A1_DPSGD_NoRbound": {**ev_a1, "eps_renyi": round(m_a1["eps_renyi"], 2), "eps_balle": round(m_a1["eps_balle"], 2), "sigma": sig_mid},
            "A2_DPSGD_WithRbound": {**ev_a2, "eps_renyi": round(m_a2["eps_renyi"], 2), "eps_balle": round(m_a2["eps_balle"], 2), "sigma": sig_mid},
        }
        del m_a0, m_a1, m_a2
        gc.collect()
        print(f"  [{name}] MC7 done in {time.time()-t0:.1f}s (tight bounds={tight_bounds}):", flush=True)
        for k in ["A0_NonDP_NoRbound", "A1_DPSGD_NoRbound", "A2_DPSGD_WithRbound"]:
            v = mc7_rbound[name][k]
            rc = v["rbound_check"]
            print(f"    {k:22s}: AUROC={v['auroc']:.4f} | max|pre|={rc['max_abs_per_layer']} | OOB%={rc['pct_oob_per_layer']} | ChebRMSE={rc['cheb15_rmse']:.5f} | Agree={rc['cheb15_label_agree_pct']:.2f}%", flush=True)
        out_path.write_text(json.dumps({"mc7_rbound_and_dpsgd_ablation": mc7_rbound}, indent=2))

    # =========================================================================
    # PART 2: MC8 — PRIVACY-UTILITY-EXPLAINABILITY-SECURITY SWEEP (eps in {0.5, 1, 2, 4, 8, inf})
    # =========================================================================
    print("\n--- PART 2: MC8 EPSILON SWEEP {0.5, 1, 2, 4, 8, Non-DP} x 4 DATASETS ---", flush=True)
    eps_targets = [0.5, 1.0, 2.0, 4.0, 8.0]
    mc8_sweep = {}
    for name, cfg in configs.items():
        t0 = time.time()
        X_tr, y_tr, X_va, y_va, X_te, y_te = cfg["X_tr"], cfg["y_tr"], cfg["X_va"], cfg["y_va"], cfg["X_te"], cfg["y_te"]
        idx_ev, _ = train_test_split(np.arange(len(X_te)), train_size=min(250, len(X_te)), random_state=42, stratify=y_te)
        X_ev = X_te[idx_ev]
        base = X_tr.mean(axis=0).astype(np.float64)
        steps_est = cfg["epochs"] * max(1, len(X_tr) // cfg["batch_size"])

        ds_sweep = {}
        # First train Non-DP (+ R_bound) as reference for Top-5 overlap
        m_ndp = train_mlp_configurable(
            X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=0.0, use_rbound=True,
            l2_proj=cfg["l2_proj"], epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42
        )
        ev_ndp, top5_ndp = eval_full_suite(m_ndp["layers"], X_tr, y_tr, X_te, y_te, X_ev, base, None)
        ds_sweep["Non-DP"] = {
            "target_eps": None, "eps_renyi": None, "eps_balle": None, "delta": None, "sigma": 0.0, "clip_norm": None,
            **ev_ndp,
        }

        for eps_t in eps_targets:
            sig = calibrate_sigma_for_target_eps(len(X_tr), cfg["batch_size"], steps_est, target_eps_renyi=eps_t, delta=1e-5)
            m_dp = train_mlp_configurable(
                X_tr, y_tr, X_va, y_va, cfg["hidden"], noise_mult=sig, use_rbound=True,
                l2_proj=cfg["l2_proj"], epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42
            )
            ev_dp, _ = eval_full_suite(m_dp["layers"], X_tr, y_tr, X_te, y_te, X_ev, base, top5_ndp)
            ds_sweep[f"eps_{eps_t}"] = {
                "target_eps": eps_t,
                "eps_renyi": round(m_dp["eps_renyi"], 2),
                "eps_balle": round(m_dp["eps_balle"], 2),
                "delta": 1e-5,
                "sigma": sig,
                "clip_norm": 5.0,
                **ev_dp,
            }

        mc8_sweep[name] = ds_sweep
        print(f"  [{name}] MC8 sweep done in {time.time()-t0:.1f}s:", flush=True)
        for k, v in ds_sweep.items():
            print(f"    {k:8s}: epsR={v['eps_renyi']} sig={v['sigma']} | AUROC={v['auroc']:.4f} AUPRC={v['auprc']:.4f} F1={v['f1']:.4f} Brier={v['brier']:.4f} | Comp={v['comp5']:.4f} Suff={v['suff5']:.4f} Stab={v['stability_rho']:.4f} Top5Ov={v['top5_overlap_vs_nondp_pct']:.1f}% | MIA={v['mia_auroc']:.4f} Adv={v['mia_advantage']:.4f} TPR@1%={v['mia_tpr_at_1pct_fpr']:.4f}", flush=True)

    # =========================================================================
    # PART 3: MC3 — STRICT END-TO-END PIPELINE DP FEASIBILITY STUDY
    # =========================================================================
    print("\n--- PART 3: MC3 END-TO-END PIPELINE DP FEASIBILITY STUDY ---", flush=True)
    # Formal DP preprocessing:
    #   On inputs already clipped to a public domain [-4.5, 4.5], compute DP mean and DP second moment
    #   using the Gaussian mechanism with eps_pre = 0.20, delta_pre = 1e-6 (allocated half to mean, half to var).
    #   Standardize using DP mean/std (clipped to [-4.5, 4.5]), set public reference baseline x_base = 0 (eps=0),
    #   use uniform class weight (1.0, eps=0) or DP-accounted positive rate, and fixed epoch count (no val early stopping, eps_sel=0).
    #   Then total formal pipeline budget via basic composition: eps_total = eps_pre + eps_train, delta_total = delta_pre + delta_train!
    mc3_e2e = {}
    for name in ["MIMIC-IV", "UCI Adult", "FICO HELOC"]:
        cfg = configs[name]
        X_tr_raw, y_tr = cfg["X_tr"].astype(np.float64), cfg["y_tr"]
        X_va_raw, y_va = cfg["X_va"].astype(np.float64), cfg["y_va"]
        X_te_raw, y_te = cfg["X_te"].astype(np.float64), cfg["y_te"]
        n_tr, d = X_tr_raw.shape

        # Clipped public box [-B, B], B = 4.5
        B = 4.5
        rng_dp = np.random.default_rng(42)
        eps_pre_half = 0.10
        delta_pre_half = 5e-7
        # Sensitivity of mean of n_tr vectors in [-B, B]^d under L2 norm: Delta_mean = 2*B*sqrt(d)/n_tr
        sens_mean = (2.0 * B * math.sqrt(d)) / float(n_tr)
        sigma_mean = sens_mean * math.sqrt(2.0 * math.log(1.25 / delta_pre_half)) / eps_pre_half
        dp_mean = X_tr_raw.mean(axis=0) + rng_dp.normal(0.0, sigma_mean, size=d)

        # Sensitivity of mean(x^2) where x^2 in [0, B^2]: Delta_sq = B^2*sqrt(d)/n_tr
        sens_sq = ((B ** 2) * math.sqrt(d)) / float(n_tr)
        sigma_sq = sens_sq * math.sqrt(2.0 * math.log(1.25 / delta_pre_half)) / eps_pre_half
        dp_sq = (X_tr_raw ** 2).mean(axis=0) + rng_dp.normal(0.0, sigma_sq, size=d)
        dp_std = np.sqrt(np.maximum(dp_sq - dp_mean ** 2, 0.25))  # floor at 0.5 for numerical stability

        X_tr_dp = np.clip((X_tr_raw - dp_mean) / dp_std, -4.5, 4.5).astype(np.float32)
        X_va_dp = np.clip((X_va_raw - dp_mean) / dp_std, -4.5, 4.5).astype(np.float32)
        X_te_dp = np.clip((X_te_raw - dp_mean) / dp_std, -4.5, 4.5).astype(np.float32)

        steps_est = cfg["epochs"] * max(1, n_tr // cfg["batch_size"])
        sig_train = calibrate_sigma_for_target_eps(n_tr, cfg["batch_size"], steps_est, target_eps_renyi=3.80, delta=9e-6)
        m_e2e = train_mlp_configurable(
            X_tr_dp, y_tr, X_va_dp, y_va, cfg["hidden"],
            noise_mult=sig_train, use_rbound=True,
            use_early_stop=False,     # eps_sel = 0 (fixed epoch count!)
            use_class_weight=False,   # eps_cw = 0 (no private pos_rate weight!)
            epochs=cfg["epochs"], batch_size=cfg["batch_size"], seed=42,
        )
        # Strict composition: eps_total = eps_pre (0.20) + eps_train (at delta=9e-6), delta_total = 1e-6 + 9e-6 = 1e-5
        eps_tr_r, eps_tr_b = compute_rdp_and_balle(n_tr, cfg["batch_size"], sig_train, m_e2e["steps"], delta=9e-6)
        eps_tot_r = round(0.20 + eps_tr_r, 2)
        eps_tot_b = round(0.20 + eps_tr_b, 2)

        idx_ev, _ = train_test_split(np.arange(len(X_te_dp)), train_size=min(250, len(X_te_dp)), random_state=42, stratify=y_te)
        public_zero_base = np.zeros(d, dtype=np.float64)
        ev_e2e, _ = eval_full_suite(m_e2e["layers"], X_tr_dp, y_tr, X_te_dp, y_te, X_te_dp[idx_ev], public_zero_base)
        mc3_e2e[name] = {
            "eps_pre": 0.20, "delta_pre": 1e-6,
            "eps_train_renyi": round(eps_tr_r, 2), "eps_train_balle": round(eps_tr_b, 2), "delta_train": 9e-6,
            "eps_sel": 0.0,
            "eps_total_renyi": eps_tot_r, "eps_total_balle": eps_tot_b, "delta_total": 1e-5,
            "public_baseline": "zero_vector",
            **ev_e2e,
        }
        ref4 = mc8_sweep[name]["eps_4.0"]
        print(f"  [E2E-DP {name}] eps_tot={eps_tot_r} (Balle {eps_tot_b}) | AUROC={ev_e2e['auroc']:.4f} (vs train-only DP {ref4['auroc']:.4f}) | Suff@5={ev_e2e['suff5']:.4f} (vs {ref4['suff5']:.4f})", flush=True)

    mc3_e2e["Leipzig_ECG_Granularity_Analysis"] = ecg_granularity

    out = {
        "mc7_rbound_and_dpsgd_ablation": mc7_rbound,
        "mc8_privacy_utility_explainability_security_sweep": mc8_sweep,
        "mc3_e2e_pipeline_dp_feasibility": mc3_e2e,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== EXP-019B COMPLETE in {out['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
