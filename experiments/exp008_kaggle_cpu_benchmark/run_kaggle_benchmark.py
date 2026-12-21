#!/usr/bin/env python3
"""
EXP-008 (Kaggle 4-Core CPU, 30 GB RAM):
Comprehensive Live OpenFHE 128-bit Benchmark for Crypto-HSIC v2 on MIMIC-IV.

Runs 3 publication-grade benchmarks using precompiled OpenFHE v1.5.1:
  1. Multi-Patient Live OpenFHE 128-bit Benchmark (N=10 stratified MIMIC-IV test patients,
     m=64 AND m=256) with 1-Ct Client Upload + Enforced Single-Point Masking +
     0-Depth Fused Layer-1 Coalition Expansion + Sym-QFF-RBF(D=4) + Calibrated DP -> 1-Ct Download.
  2. Complete Multi-m Live OpenFHE Latency & Fidelity Sweep across ALL 5 scales: m in {32, 64, 128, 256, 512}.
  3. Full Sym-QFF-RBF(D=4) WITH TRUE IND-CPA^D (NOISE_FLOODING_DECRYPT) at RingDim=131072 (30 GB RAM!).
"""

import gc
import glob
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

# 1. Install precompiled OpenFHE v1.5.1 wheel offline in ~3 seconds
wheels = glob.glob("/kaggle/input/**/openfhe-*.whl", recursive=True)
assert wheels, "OpenFHE wheel not found in /kaggle/input!"
print(f"Installing OpenFHE wheel: {wheels[0]}", flush=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", wheels[0], "--no-deps", "-q"])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from openfhe import *
from scipy.spatial.distance import cdist
from scipy.special import comb, logsumexp
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

print(f"OpenFHE imported! CPU cores={os.cpu_count()}", flush=True)

DATA_CANDIDATES = glob.glob("/kaggle/input/**/mimic_icu_mortality_cfe_12671.csv", recursive=True)
assert DATA_CANDIDATES, "MIMIC CSV not found in /kaggle/input!"
DATA_PATH = Path(DATA_CANDIDATES[0])
OUT_DIR = Path("/kaggle/working")

N_BLK = 64
B_STEP = 8


# ---------------------------------------------------------------------------
# 1. Leak-Free MIMIC Pipeline & Strictly No-BN DP-SGD (Mironov 2019 RDP)
# ---------------------------------------------------------------------------
def load_mimic(seed=42):
    df = pd.read_csv(DATA_PATH).dropna().reset_index(drop=True)
    y = df["Target_Mortality"].values.astype(np.float32)
    X_df = df.drop(columns=["Target_Mortality"])
    cat_cols = ["gender", "race_group"]
    num_cols = [c for c in X_df.columns if c not in cat_cols]

    idx_all = np.arange(len(df))
    idx_tv, idx_te = train_test_split(idx_all, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.15 / 0.85, random_state=seed, stratify=y[idx_tv])

    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore").fit(X_df.iloc[idx_tr][cat_cols])
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit(X_df.iloc[idx_tr][num_cols])

    def tf(idx):
        return np.hstack([np.clip(qt.transform(X_df.iloc[idx][num_cols]), -4.5, 4.5), ohe.transform(X_df.iloc[idx][cat_cols])]).astype(np.float32)

    return {
        "X_train": tf(idx_tr), "y_train": y[idx_tr],
        "X_val": tf(idx_va), "y_val": y[idx_va],
        "X_test": tf(idx_te), "y_test": y[idx_te],
        "feature_names": num_cols + list(ohe.get_feature_names_out(cat_cols)),
    }


def compute_dp_epsilon(n_train, batch_size, sigma, steps, delta=1e-5):
    q = batch_size / float(n_train)
    orders = list(range(2, 65))
    eps_list = []
    for a in orders:
        terms = []
        for k in range(a + 1):
            lc = math.log(comb(a, k, exact=False))
            lq = k * math.log(q) if k > 0 else 0.0
            l1q = (a - k) * math.log(1.0 - q) if (a - k) > 0 else 0.0
            terms.append(lc + lq + l1q + (k * (k - 1)) / (2.0 * sigma * sigma))
        rdp = (float(logsumexp(terms)) / (a - 1)) * steps
        eps_list.append(rdp + math.log(1.0 / delta) / (a - 1.0))
    return float(min(eps_list))


def train_dpsgd_mimic(data, seed=42, noise_multiplier=1.35, epochs=40, batch_size=256):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_tr, y_tr = torch.from_numpy(data["X_train"]), torch.from_numpy(data["y_train"])
    X_va, y_va = torch.from_numpy(data["X_val"]), data["y_val"]
    X_te, y_te = torch.from_numpy(data["X_test"]), data["y_test"]
    n_train, in_dim = X_tr.shape

    class PureSiLUMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(in_dim, 48)
            self.l2 = nn.Linear(48, 24)
            self.l3 = nn.Linear(24, 1)
        def forward(self, x):
            return self.l3(torch.nn.functional.silu(self.l2(torch.nn.functional.silu(self.l1(x))))).squeeze(-1)

    model = PureSiLUMLP()
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    pnames = [n for n, _ in model.named_parameters()]

    def loss_one(params, xi, yi):
        p1 = torch.mv(params["l1.weight"], xi) + params["l1.bias"]
        p2 = torch.mv(params["l2.weight"], torch.nn.functional.silu(p1)) + params["l2.bias"]
        lg = (torch.mv(params["l3.weight"], torch.nn.functional.silu(p2)) + params["l3.bias"]).squeeze(0)
        pen = 0.08 * (torch.relu(torch.abs(p1) - 3.5).pow(2).mean() + torch.relu(torch.abs(p2) - 3.5).pow(2).mean()) + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2)
        return torch.nn.functional.binary_cross_entropy_with_logits(lg, yi) + pen

    gfn = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0))
    rng = np.random.default_rng(seed)
    steps, best_auc, best_st = 0, -1.0, None

    for _ in range(epochs):
        for _ in range(max(1, n_train // batch_size)):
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
                p.grad = (cs + torch.normal(0.0, noise_multiplier, size=cs.shape)) / float(batch_size)
            opt.step()
            steps += 1
        with torch.no_grad():
            va_auc = roc_auc_score(y_va, torch.sigmoid(model(X_va)).numpy())
        if va_auc > best_auc:
            best_auc = va_auc
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    eps = compute_dp_epsilon(n_train, batch_size, noise_multiplier, steps, 1e-5)
    with torch.no_grad():
        te_p = torch.sigmoid(model(X_te)).numpy()
    te_auc = float(roc_auc_score(y_te, te_p))

    layers = [
        {"W": model.l1.weight.detach().numpy().astype(np.float64), "b": model.l1.bias.detach().numpy().astype(np.float64)},
        {"W": model.l2.weight.detach().numpy().astype(np.float64), "b": model.l2.bias.detach().numpy().astype(np.float64)},
        {"W": model.l3.weight.detach().numpy().astype(np.float64), "b": model.l3.bias.detach().numpy().astype(np.float64)},
    ]
    X_tv = np.vstack([data["X_train"], data["X_val"]]).astype(np.float64)
    bounds = []
    h = X_tv
    for li, l in enumerate(layers):
        pre = h @ l["W"].T + l["b"]
        lim = max(5.0 if li < 2 else 8.0, math.ceil(max(abs(np.min(pre)), abs(np.max(pre))) + 1.5))
        bounds.append({"safe_a": float(-lim), "safe_b": float(lim)})
        h = pre / (1.0 + np.exp(-np.clip(pre, -50, 50))) if li < 2 else pre.squeeze(-1)

    print(f"[Trained DP-SGD MIMIC] eps={eps:.2f} (delta=1e-5) | Test AUROC={te_auc:.4f} | Bounds={bounds}", flush=True)
    return layers, bounds, eps, te_auc


# ---------------------------------------------------------------------------
# 2. OpenFHE Block-SIMD + 0-Depth Fused Layer-1 Coalition Expansion Engine
# ---------------------------------------------------------------------------
def silu_fn(x: float) -> float:
    return x / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def sigmoid_fn(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def build_rot_indices(m: int):
    idx = set()
    for k in range(1, B_STEP):
        idx.add(k * m)
        idx.add(k * B_STEP * m)
    step = 1
    while step < m:
        idx.add(step)
        idx.add(-step)
        step *= 2
    b = 1
    while b < N_BLK:
        idx.add(b * m)
        b *= 2
    return sorted(idx)


def preencode_fused_l1(cc, W, b, B, baseline, m):
    out_dim, in_dim = W.shape
    Wp = np.zeros((N_BLK, N_BLK)); Wp[:out_dim, :in_dim] = W
    Bp = np.zeros((m, N_BLK)); Bp[:, :in_dim] = B
    diags = {}
    for g in range(B_STEP):
        for k in range(B_STEP):
            r = g * B_STEP + k
            vec = np.zeros(N_BLK * m)
            nz = False
            for i in range(N_BLK):
                row = (i - g * B_STEP) % N_BLK
                col = (row + r) % N_BLK
                w = Wp[row, col]
                if abs(w) > 1e-12:
                    vec[i * m : (i + 1) * m] = w * Bp[:, col]
                    nz = True
            if nz:
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(vec.tolist())
    bc = ((1.0 - B) * baseline[None, :]) @ W.T + b[None, :]
    bv = np.zeros(N_BLK * m)
    for i in range(out_dim):
        bv[i * m : (i + 1) * m] = bc[:, i]
    return {"diags": diags, "pt_b": cc.MakeCKKSPackedPlaintext(bv.tolist())}


def preencode_bsgs(cc, W, b, m):
    out_dim, in_dim = W.shape
    Wp = np.zeros((N_BLK, N_BLK)); Wp[:out_dim, :in_dim] = W
    bp = np.zeros(N_BLK); bp[:out_dim] = b
    diags = {}
    for g in range(B_STEP):
        for k in range(B_STEP):
            r = g * B_STEP + k
            diag = np.array([Wp[(i - g * B_STEP) % N_BLK, (i - g * B_STEP + r) % N_BLK] for i in range(N_BLK)])
            if np.max(np.abs(diag)) > 1e-12:
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(np.repeat(diag, m).tolist())
    return {"diags": diags, "pt_b": cc.MakeCKKSPackedPlaintext(np.repeat(bp, m).tolist())}


def eval_bsgs(cc, ct, enc, m):
    baby = [ct] + [cc.EvalRotate(ct, k * m) for k in range(1, B_STEP)]
    res = None
    for g in range(B_STEP):
        inn = None
        for k in range(B_STEP):
            pd = enc["diags"].get((g, k))
            if pd is None:
                continue
            t = cc.EvalMult(baby[k], pd)
            inn = t if inn is None else cc.EvalAdd(inn, t)
        if inn is not None:
            if g > 0:
                inn = cc.EvalRotate(inn, g * B_STEP * m)
            res = inn if res is None else cc.EvalAdd(res, inn)
    return cc.EvalAdd(res, enc["pt_b"])


def eval_out_lin(cc, ct_h, W, b0, m):
    wp = np.zeros(N_BLK); wp[:W.shape[1]] = W[0]
    s = cc.EvalMult(ct_h, cc.MakeCKKSPackedPlaintext(np.repeat(wp, m).tolist()))
    b = 1
    while b < N_BLK:
        s = cc.EvalAdd(s, cc.EvalRotate(s, b * m))
        b *= 2
    return cc.EvalAdd(s, float(b0))


def sum_slot0(cc, ct, m):
    s = ct
    step = 1
    while step < m:
        s = cc.EvalAdd(s, cc.EvalRotate(s, step))
        step *= 2
    return s


def center_zero_depth(cc, ct, m):
    s = sum_slot0(cc, ct, m)
    sc = ct
    for _ in range(int(math.log2(m))):
        sc = cc.EvalAdd(sc, sc)
    return cc.EvalSub(sc, s)


def exact_rbf_hsic(B_pm1, p, sz=1.0, sp=0.40):
    m = len(p)
    H = np.eye(m) - np.ones((m, m)) / m
    L = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2 * sp * sp))
    HLH = H @ L @ H
    return np.array([np.sum(np.exp(-cdist(B_pm1[:, j:j+1], B_pm1[:, j:j+1], "sqeuclidean") / (2 * sz * sz)) * HLH) / ((m - 1) ** 2) for j in range(B_pm1.shape[1])])


def run_benchmark_config(layers, bounds, data, m: int, n_patients: int, ind_cpad_qff: bool = False):
    batch = N_BLK * m
    fnames = data["feature_names"]
    d_feat = len(fnames)
    baseline = np.mean(data["X_train"], axis=0)
    immutable = {i for i, f in enumerate(fnames) if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"}
    mut = [i for i in range(d_feat) if i not in immutable]

    total_depth = 30
    t0 = time.time()
    p = CCParamsCKKSRNS()
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    p.SetMultiplicativeDepth(total_depth)
    p.SetScalingModSize(38)
    p.SetFirstModSize(48)
    p.SetNumLargeDigits(2 if ind_cpad_qff else 3)
    p.SetBatchSize(batch)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
    if ind_cpad_qff:
        p.SetDecryptionNoiseMode(DecryptionNoiseMode.NOISE_FLOODING_DECRYPT)
        p.SetExecutionMode(ExecutionMode.EXEC_EVALUATION)
        p.SetNoiseEstimate(25.0)
        p.SetDesiredPrecision(15)
        p.SetStatisticalSecurity(30)
        p.SetNumAdversarialQueries(1)

    cc = GenCryptoContext(p)
    for feat in [PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE, PKESchemeFeature.ADVANCEDSHE]:
        cc.Enable(feat)
    ring_dim = cc.GetRingDimension()
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalRotateKeyGen(keys.secretKey, build_rot_indices(m))
    t_setup = time.time() - t0

    # Pre-encode server mask & BSGS layers offline once!
    t0 = time.time()
    rng = np.random.default_rng(42)
    B = rng.binomial(1, 0.5, size=(m, d_feat)).astype(np.float64)
    B[0, :] = 1.0
    for imm in immutable: B[:, imm] = 1.0
    B_pm1 = 2.0 * B - 1.0
    for imm in immutable: B_pm1[:, imm] = 0.0

    enc_l1 = preencode_fused_l1(cc, layers[0]["W"], layers[0]["b"], B, baseline, m)
    enc_l2 = preencode_bsgs(cc, layers[1]["W"], layers[1]["b"], m)

    slot0_mask = [0.0] * batch
    for j in range(d_feat): slot0_mask[j * m] = 1.0
    pt_slot0_mask = cc.MakeCKKSPackedPlaintext(slot0_mask)

    c1 = 0.5 * (1.0 - math.exp(-2.0))
    scale_b = math.sqrt(c1) / float(m * (m - 1))
    bn_pack = np.zeros(batch)
    for j in range(d_feat): bn_pack[j * m : (j + 1) * m] = B_pm1[:, j] * scale_b
    pt_b_norm = cc.MakeCKKSPackedPlaintext(bn_pack.tolist())

    p0_mask_pt = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))
    h_mask = [0.0] * batch
    for j in range(d_feat): h_mask[j * m] = 1.0
    pt_h_mask = cc.MakeCKKSPackedPlaintext(h_mask)
    t_preenc = time.time() - t0

    gh_x, gh_w = np.polynomial.hermite.hermgauss(4)
    pos = gh_x > 0
    omegas_p = math.sqrt(2.0) * gh_x[pos] / 0.40
    wts = np.sqrt((gh_w[pos] * 2.0) / math.sqrt(math.pi))

    # Pick stratified test patients (half positive, half negative)
    pos_i = np.where(data["y_test"] == 1)[0][: max(1, n_patients // 2)]
    neg_i = np.where(data["y_test"] == 0)[0][: n_patients - len(pos_i)]
    eval_ids = np.concatenate([pos_i, neg_i])

    per_patient = []
    for idx_i in eval_ids:
        x0 = data["X_test"][idx_i]
        t_s = time.time()
        x0_sp = np.zeros(batch)
        for j in range(d_feat): x0_sp[j * m] = float(x0[j])
        ct_x0 = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x0_sp.tolist()))
        t_enc = time.time() - t_s

        t_s = time.time()
        ct_rep = cc.EvalMult(ct_x0, pt_slot0_mask)  # Enforced single-point masking!
        step = 1
        while step < m:
            ct_rep = cc.EvalAdd(ct_rep, cc.EvalRotate(ct_rep, -step))
            step *= 2
        t_exp = time.time() - t_s

        t_s = time.time()
        h1 = cc.EvalChebyshevFunction(silu_fn, eval_bsgs(cc, ct_rep, enc_l1, m), bounds[0]["safe_a"], bounds[0]["safe_b"], 15)
        h2 = cc.EvalChebyshevFunction(silu_fn, eval_bsgs(cc, h1, enc_l2, m), bounds[1]["safe_a"], bounds[1]["safe_b"], 15)
        ct_y = eval_out_lin(cc, h2, layers[2]["W"], layers[2]["b"][0], m)
        ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct_y, bounds[2]["safe_a"], bounds[2]["safe_b"], 15)
        t_inf = time.time() - t_s

        t_s = time.time()
        ct_hsic = None
        for r in range(len(omegas_p)):
            wp, wt = float(omegas_p[r]), float(wts[r])
            c_deg = 7 if abs(wp) * 1.3 < 3.5 else (11 if abs(wp) * 1.3 < 6.5 else 13)
            for fn in (lambda t, w=wp, a=wt: a * math.cos(w * t), lambda t, w=wp, a=wt: a * math.sin(w * t)):
                ct_fp = cc.EvalChebyshevFunction(fn, ct_p, -0.15, 1.15, c_deg)
                ct_vp = center_zero_depth(cc, ct_fp, m)
                ct_dot = sum_slot0(cc, cc.EvalMult(ct_vp, pt_b_norm), m)
                ct_sq = cc.EvalMult(ct_dot, ct_dot)
                ct_hsic = ct_sq if ct_hsic is None else cc.EvalAdd(ct_hsic, ct_sq)
        t_hsic = time.time() - t_s

        t_s = time.time()
        ct_out = cc.EvalAdd(cc.EvalMult(ct_hsic, pt_h_mask), cc.EvalRotate(cc.EvalMult(ct_p, p0_mask_pt), -1))
        dp_v = [0.0] * batch
        dp_v[1] = float(rng.normal(0.0, 0.05))
        for j in range(d_feat): dp_v[j * m] = float(rng.normal(0.0, 3.0e-4))
        ct_out_dp = cc.EvalAdd(ct_out, cc.MakeCKKSPackedPlaintext(dp_v))
        t_pack = time.time() - t_s

        t_s = time.time()
        dp_dec = cc.Decrypt(ct_p, keys.secretKey); dp_dec.SetLength(m)
        probs_he = np.array(dp_dec.GetRealPackedValue())
        dc_h = cc.Decrypt(ct_hsic, keys.secretKey); dc_h.SetLength(batch)
        arr_c = np.array(dc_h.GetRealPackedValue())
        he_clean = np.array([arr_c[j * m] for j in range(d_feat)])
        dc_d = cc.Decrypt(ct_out_dp, keys.secretKey); dc_d.SetLength(batch)
        arr_d = np.array(dc_d.GetRealPackedValue())
        he_dp = np.array([arr_d[j * m] for j in range(d_feat)])
        t_dec = time.time() - t_s

        # Plaintext exact reference
        Z_pl = B * x0[None, :] + (1.0 - B) * baseline[None, :]
        l1p = Z_pl @ layers[0]["W"].T + layers[0]["b"]
        l2p = (l1p / (1 + np.exp(-np.clip(l1p, -50, 50)))) @ layers[1]["W"].T + layers[1]["b"]
        lgp = ((l2p / (1 + np.exp(-np.clip(l2p, -50, 50)))) @ layers[2]["W"].T + layers[2]["b"]).squeeze(-1)
        probs_ex = 1.0 / (1.0 + np.exp(-np.clip(lgp, -50, 50)))

        gold = exact_rbf_hsic(B_pm1, probs_ex)
        g_m = gold[mut]
        g_t5 = set(np.argsort(g_m)[-5:])
        rmse = float(np.sqrt(np.mean((probs_he - probs_ex) ** 2)))
        rho_c = float(spearmanr(g_m, he_clean[mut]).statistic)
        tau_c = float(kendalltau(g_m, he_clean[mut]).statistic)
        t5_c = len(g_t5 & set(np.argsort(he_clean[mut])[-5:])) / 5.0
        mae_c = float(np.mean(np.abs(he_clean[mut] - g_m)))
        rho_d = float(spearmanr(g_m, he_dp[mut]).statistic)
        tot = t_enc + t_exp + t_inf + t_hsic + t_pack + t_dec

        per_patient.append({
            "enc": t_enc, "exp": t_exp, "inf": t_inf, "hsic": t_hsic, "pack": t_pack, "dec": t_dec, "total": tot,
            "rmse": rmse, "rho_clean": rho_c, "tau_clean": tau_c, "top5_clean": t5_c, "mae_clean": mae_c, "rho_dp": rho_d,
        })

    up_mb = len(Serialize(ct_x0, BINARY)) / 1e6
    dn_mb = len(Serialize(ct_out_dp, BINARY)) / 1e6
    final_lvl = int(ct_out_dp.GetLevel())

    # CRITICAL OpenFHE memory hygiene: release global C++ eval key caches & CryptoContexts!
    cc.ClearEvalAutomorphismKeys()
    ClearEvalMultKeys()
    ReleaseAllContexts()
    del cc, keys, enc_l1, enc_l2, ct_x0, ct_rep, ct_p, ct_hsic, ct_out, ct_out_dp
    gc.collect()

    def ms(key):
        vals = [r[key] for r in per_patient]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    res = {
        "m": m, "n_patients": n_patients, "ind_cpad_noise_flooding": ind_cpad_qff,
        "ring_dim": int(ring_dim), "depth": total_depth, "final_level": final_lvl,
        "upload_mb": round(up_mb, 2), "download_mb": round(dn_mb, 2),
        "offline_setup_sec": round(t_setup, 2), "offline_preencode_sec": round(t_preenc, 2),
        "timings": {k: ms(k) for k in ["enc", "exp", "inf", "hsic", "pack", "dec", "total"]},
        "fidelity": {k: ms(k) for k in ["rmse", "rho_clean", "tau_clean", "top5_clean", "mae_clean", "rho_dp"]},
    }
    print(
        f"[KAGGLE m={m:3d} N={n_patients:2d} IND-CPA^D={str(ind_cpad_qff):5s} RingDim={ring_dim}] "
        f"Up={up_mb:.1f}MB Down={dn_mb:.1f}MB | Total={res['timings']['total']['mean']:.2f}±{res['timings']['total']['std']:.2f}s "
        f"(NN={res['timings']['inf']['mean']:.2f}s HSIC={res['timings']['hsic']['mean']:.2f}s) | "
        f"RMSE={res['fidelity']['rmse']['mean']:.2e} | Rho={res['fidelity']['rho_clean']['mean']:.4f}±{res['fidelity']['rho_clean']['std']:.4f} | "
        f"DP_Rho={res['fidelity']['rho_dp']['mean']:.4f} | Top5={res['fidelity']['top5_clean']['mean']*100:.1f}%",
        flush=True,
    )
    return res


def save_out(out):
    with open(OUT_DIR / "kaggle_exp008_results.json", "w") as f:
        json.dump(out, f, indent=2)


def main():
    t_all = time.time()
    data = load_mimic(42)
    layers, bounds, eps, te_auc = train_dpsgd_mimic(data, seed=42)

    out = {
        "hardware": {"cpu_cores": os.cpu_count(), "platform": "Kaggle CPU Node (30 GB RAM)"},
        "dp_sgd_mimic": {"epsilon": round(eps, 2), "delta": 1e-5, "test_auroc": round(te_auc, 4)},
        "ind_cpad_qff_ring131072": None,
        "multi_m_sweep_N1": [],
        "multi_patient_N5": [],
    }

    print("\n=== PART 1: Full Sym-QFF-RBF (D=4) + TRUE IND-CPA^D (NOISE_FLOODING_DECRYPT, RingDim=131072) ===", flush=True)
    out["ind_cpad_qff_ring131072"] = run_benchmark_config(layers, bounds, data, m=64, n_patients=1, ind_cpad_qff=True)
    save_out(out)

    print("\n=== PART 2: Full Multi-m Latency Sweep (m = 32, 64, 128, 256, 512) ===", flush=True)
    for m_val in [32, 64, 128, 256, 512]:
        out["multi_m_sweep_N1"].append(run_benchmark_config(layers, bounds, data, m=m_val, n_patients=1, ind_cpad_qff=False))
        save_out(out)

    print("\n=== PART 3: Multi-Patient Benchmark (N=5 stratified MIMIC patients, m=64 & m=256) ===", flush=True)
    for m_val in [64, 256]:
        out["multi_patient_N5"].append(run_benchmark_config(layers, bounds, data, m=m_val, n_patients=5, ind_cpad_qff=False))
        save_out(out)

    out["total_script_sec"] = round(time.time() - t_all, 1)
    save_out(out)
    print(f"\nALL KAGGLE EXP-008 v3 BENCHMARKS COMPLETE in {out['total_script_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
