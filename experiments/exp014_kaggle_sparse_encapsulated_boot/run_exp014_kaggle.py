#!/usr/bin/env python3
"""
EXP-014 (Kaggle 4-Core CPU, 30 GB RAM):
OpenFHE v1.5.1 Unified Verification Suite using officially recommended SPARSE_ENCAPSULATED:
  1. Deep 4-Hidden-Layer DP-SGD + 2-Round Periodic Sparse Bootstrapping (m=64, RingDim=65536,
     SPARSE_ENCAPSULATED, HEStd_128_classic, WITH Enforced Single-Point Masking).
  2. Deep 4-Hidden-Layer DP-SGD + 2-Round Periodic Sparse Bootstrapping at FULL PACKING
     (m=512, BATCH=32768, boot_slots=512, RingDim=65536, SPARSE_ENCAPSULATED, HEStd_128_classic).
  3. Unified ALL-IN-ONE Run: DP-SGD + 128-bit CKKS (SPARSE_ENCAPSULATED) + Enforced Single-Point
     Masking + 2-Round Periodic Sparse Bootstrapping + IND-CPA^D (NOISE_FLOODING_DECRYPT) +
     Sym-QFF-RBF (D=4) + Output Masking (m=64, RingDim=131072, HEStd_128_classic).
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

IS_KAGGLE = Path("/kaggle/input").exists()
if IS_KAGGLE:
    wheels = glob.glob("/kaggle/input/**/openfhe-*.whl", recursive=True)
    assert wheels, "OpenFHE wheel not found in /kaggle/input!"
    subprocess.check_call([sys.executable, "-m", "pip", "install", wheels[0], "--no-deps", "-q"])
    DATA_PATH = Path(glob.glob("/kaggle/input/**/mimic_icu_mortality_cfe_12671.csv", recursive=True)[0])
    OUT_DIR = Path("/kaggle/working")
else:
    DATA_PATH = Path("/home/antigravity/hsic-he-research/data/mimic_icu_mortality_cfe_12671.csv")
    OUT_DIR = Path("/home/antigravity/hsic-he-research/experiments/exp014_kaggle_sparse_encapsulated_boot/results")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from openfhe import *
from scipy.spatial.distance import cdist
from scipy.special import comb, logsumexp
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

N_BLK = 64
B_STEP = 8


def mem_gb():
    rss = hwm = 0.0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / (1024.0 * 1024.0)
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return round(rss, 2), round(hwm, 2)


def get_hardware_info():
    cpu_model = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    ram_gb = 0.0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                ram_gb = round(int(line.split()[1]) / (1024.0 * 1024.0), 1)
                break
    except Exception:
        pass
    return {"cpu_model": cpu_model, "cpu_cores": os.cpu_count(), "ram_gb": ram_gb, "is_kaggle": IS_KAGGLE}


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
    tf = lambda idx: np.hstack([np.clip(qt.transform(X_df.iloc[idx][num_cols]), -4.5, 4.5), ohe.transform(X_df.iloc[idx][cat_cols])]).astype(np.float32)
    return {
        "X_train": tf(idx_tr), "y_train": y[idx_tr],
        "X_val": tf(idx_va), "y_val": y[idx_va],
        "X_test": tf(idx_te), "y_test": y[idx_te],
        "feature_names": num_cols + list(ohe.get_feature_names_out(cat_cols)),
    }


def compute_dp_epsilon(n_train, batch_size, sigma, steps, delta=1e-5):
    q = batch_size / float(n_train)
    eps_list = []
    for a in range(2, 65):
        terms = [
            math.log(comb(a, k, exact=False))
            + (k * math.log(q) if k > 0 else 0.0)
            + ((a - k) * math.log(1 - q) if a > k else 0.0)
            + (k * (k - 1)) / (2 * sigma * sigma)
            for k in range(a + 1)
        ]
        eps_list.append((float(logsumexp(terms)) / (a - 1)) * steps + math.log(1.0 / delta) / (a - 1.0))
    return float(min(eps_list))


def train_deep_4layer_dpsgd(data, seed=42, noise_multiplier=1.35, epochs=40, batch_size=256):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_tr, y_tr = torch.from_numpy(data["X_train"]), torch.from_numpy(data["y_train"])
    X_va, y_va = torch.from_numpy(data["X_val"]), data["y_val"]
    X_te, y_te = torch.from_numpy(data["X_test"]), data["y_test"]
    n_train, in_dim = X_tr.shape

    class Deep4SiLUMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(in_dim, 48)
            self.l2 = nn.Linear(48, 32)
            self.l3 = nn.Linear(32, 24)
            self.l4 = nn.Linear(24, 16)
            self.l5 = nn.Linear(16, 1)

        def forward(self, x):
            h = torch.nn.functional.silu(self.l1(x))
            h = torch.nn.functional.silu(self.l2(h))
            h = torch.nn.functional.silu(self.l3(h))
            h = torch.nn.functional.silu(self.l4(h))
            return self.l5(h).squeeze(-1)

    model = Deep4SiLUMLP()
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    pnames = [n for n, _ in model.named_parameters()]

    def loss_one(params, xi, yi):
        h = xi
        pen = 0.0
        for idx_l in [1, 2, 3, 4]:
            pre = torch.mv(params[f"l{idx_l}.weight"], h) + params[f"l{idx_l}.bias"]
            pen = pen + 0.08 * torch.relu(torch.abs(pre) - 3.5).pow(2).mean()
            h = torch.nn.functional.silu(pre)
        lg = (torch.mv(params["l5.weight"], h) + params["l5.bias"]).squeeze(0)
        pen = pen + 0.03 * torch.relu(torch.abs(lg) - 5.5).pow(2)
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
        te_auc = float(roc_auc_score(y_te, torch.sigmoid(model(X_te)).numpy()))

    layers = [
        {
            "W": getattr(model, f"l{i}").weight.detach().numpy().astype(np.float64),
            "b": getattr(model, f"l{i}").bias.detach().numpy().astype(np.float64),
        }
        for i in range(1, 6)
    ]
    h = np.vstack([data["X_train"], data["X_val"]]).astype(np.float64)
    bounds = []
    for li, l in enumerate(layers):
        pre = h @ l["W"].T + l["b"]
        lim = max(5.0 if li < 4 else 8.0, math.ceil(max(abs(np.min(pre)), abs(np.max(pre))) + 1.5))
        bounds.append({"safe_a": float(-lim), "safe_b": float(lim)})
        h = pre / (1.0 + np.exp(-np.clip(pre, -50, 50))) if li < 4 else pre.squeeze(-1)

    print(f"[Trained 4-Hidden-Layer DP-SGD MIMIC] eps={eps:.2f} | Test AUROC={te_auc:.4f} | Bounds={bounds}", flush=True)
    return layers, bounds, eps, te_auc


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


def preencode_fused_l1(cc, W, b, B, baseline, m: int):
    batch = N_BLK * m
    out_dim, in_dim = W.shape
    Wp = np.zeros((N_BLK, N_BLK))
    Wp[:out_dim, :in_dim] = W
    Bp = np.zeros((m, N_BLK))
    Bp[:, :in_dim] = B
    diags = {}
    for g in range(B_STEP):
        for k in range(B_STEP):
            r = g * B_STEP + k
            vec = np.zeros(batch)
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
    bv = np.zeros(batch)
    for i in range(out_dim):
        bv[i * m : (i + 1) * m] = bc[:, i]
    return {"diags": diags, "pt_b": cc.MakeCKKSPackedPlaintext(bv.tolist())}


def preencode_bsgs(cc, W, b, m: int):
    out_dim, in_dim = W.shape
    Wp = np.zeros((N_BLK, N_BLK))
    Wp[:out_dim, :in_dim] = W
    bp = np.zeros(N_BLK)
    bp[:out_dim] = b
    diags = {}
    for g in range(B_STEP):
        for k in range(B_STEP):
            r = g * B_STEP + k
            diag = np.array([Wp[(i - g * B_STEP) % N_BLK, (i - g * B_STEP + r) % N_BLK] for i in range(N_BLK)])
            if np.max(np.abs(diag)) > 1e-12:
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(np.repeat(diag, m).tolist())
    return {"diags": diags, "pt_b": cc.MakeCKKSPackedPlaintext(np.repeat(bp, m).tolist())}


def eval_bsgs(cc, ct, enc, m: int):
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


def eval_out_lin(cc, ct_h, W, b0, m: int):
    wp = np.zeros(N_BLK)
    wp[: W.shape[1]] = W[0]
    s = cc.EvalMult(ct_h, cc.MakeCKKSPackedPlaintext(np.repeat(wp, m).tolist()))
    b = 1
    while b < N_BLK:
        s = cc.EvalAdd(s, cc.EvalRotate(s, b * m))
        b *= 2
    return cc.EvalAdd(s, float(b0))


def sum_slot0(cc, ct, m: int):
    s = ct
    step = 1
    while step < m:
        s = cc.EvalAdd(s, cc.EvalRotate(s, step))
        step *= 2
    return s


def center_zero_depth(cc, ct, m: int):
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
    return np.array([
        np.sum(np.exp(-cdist(B_pm1[:, j : j + 1], B_pm1[:, j : j + 1], "sqeuclidean") / (2 * sz * sz)) * HLH)
        / ((m - 1) ** 2)
        for j in range(B_pm1.shape[1])
    ])


def run_boot_config(
    name: str,
    layers,
    bounds,
    data,
    m: int,
    enable_ind_cpad: bool = False,
    enforce_single_point_mask: bool = True,
    low_mem_stream_layers: bool = True,
    dry_run: bool = False,
):
    batch = N_BLK * m
    fnames = data["feature_names"]
    d_feat = len(fnames)
    baseline = np.mean(data["X_train"], axis=0)
    immutable = {i for i, f in enumerate(fnames) if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"}
    mut = [i for i in range(d_feat) if i not in immutable]

    t0 = time.time()
    skd = SecretKeyDist.SPARSE_ENCAPSULATED
    level_budget = [3, 3]
    levels_after_boot = 11
    bdepth = FHECKKSRNS.GetBootstrapDepth(level_budget, skd)
    total_depth = levels_after_boot + bdepth  # 11 + 16 = 27 -> RingDim=65536 at 44/52!

    p = CCParamsCKKSRNS()
    p.SetSecretKeyDist(skd)
    if dry_run:
        p.SetSecurityLevel(SecurityLevel.HEStd_NotSet)
        p.SetRingDim(max(8192, 2 * batch))
    else:
        p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    p.SetScalingModSize(44)
    p.SetFirstModSize(52)
    p.SetNumLargeDigits(2 if enable_ind_cpad else 3)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
    p.SetBatchSize(batch)
    p.SetMultiplicativeDepth(total_depth)
    if enable_ind_cpad:
        p.SetDecryptionNoiseMode(DecryptionNoiseMode.NOISE_FLOODING_DECRYPT)
        p.SetExecutionMode(ExecutionMode.EXEC_EVALUATION)
        p.SetNoiseEstimate(25.0)
        p.SetDesiredPrecision(15)
        p.SetStatisticalSecurity(30)
        p.SetNumAdversarialQueries(1)

    cc = GenCryptoContext(p)
    for feat in [
        PKESchemeFeature.PKE,
        PKESchemeFeature.KEYSWITCH,
        PKESchemeFeature.LEVELEDSHE,
        PKESchemeFeature.ADVANCEDSHE,
        PKESchemeFeature.FHE,
    ]:
        cc.Enable(feat)
    ring_dim = cc.GetRingDimension()
    cc.EvalBootstrapSetup(level_budget, [0, 0], m)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalRotateKeyGen(keys.secretKey, build_rot_indices(m))
    cc.EvalBootstrapKeyGen(keys.secretKey, m)
    t_setup = time.time() - t0
    rss_setup, hwm_setup = mem_gb()
    print(
        f"\n[{name}] Setup OK | SPARSE_ENCAPSULATED | IND-CPA^D={enable_ind_cpad} | RingDim={ring_dim} | "
        f"m={m} (BATCH={batch}, boot_slots={m}) | bdepth={bdepth}, total_depth={total_depth} | "
        f"Setup={t_setup:.2f}s | RSS={rss_setup:.2f}GB (HWM={hwm_setup:.2f}GB)",
        flush=True,
    )

    rng = np.random.default_rng(42)
    B = rng.binomial(1, 0.5, size=(m, d_feat)).astype(np.float64)
    B[0, :] = 1.0
    for imm in immutable:
        B[:, imm] = 1.0
    B_pm1 = 2.0 * B - 1.0
    for imm in immutable:
        B_pm1[:, imm] = 0.0

    # Pre-encode static masks (small)
    slot0_mask = [0.0] * batch
    for j in range(d_feat):
        slot0_mask[j * m] = 1.0
    pt_slot0_mask = cc.MakeCKKSPackedPlaintext(slot0_mask)

    c1 = 0.5 * (1.0 - math.exp(-2.0))
    scale_b = math.sqrt(c1) / float(m * (m - 1))
    bn_pack = np.zeros(batch)
    for j in range(d_feat):
        bn_pack[j * m : (j + 1) * m] = B_pm1[:, j] * scale_b
    pt_b_norm = cc.MakeCKKSPackedPlaintext(bn_pack.tolist())

    p0_mask_pt = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))
    pt_h_mask = pt_slot0_mask

    # Encrypt 1 positive test patient (same pos_i as EXP-009)
    pos_i = np.where(data["y_test"] == 1)[0][0]
    x0 = data["X_test"][pos_i]
    x0_sp = np.zeros(batch)
    for j in range(d_feat):
        x0_sp[j * m] = float(x0[j])
    t0 = time.time()
    ct_x0 = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x0_sp.tolist()))
    t_enc = time.time() - t0
    up_mb = len(Serialize(ct_x0, BINARY)) / 1e6

    # Server Enforced Single-Point Masking + 0-depth replication
    t0 = time.time()
    ct_rep = cc.EvalMult(ct_x0, pt_slot0_mask) if enforce_single_point_mask else ct_x0
    step = 1
    while step < m:
        ct_rep = cc.EvalAdd(ct_rep, cc.EvalRotate(ct_rep, -step))
        step *= 2
    t_exp = time.time() - t0

    # Plaintext exact reference
    Z_pl = B * x0[None, :] + (1.0 - B) * baseline[None, :]
    hp = Z_pl
    for li in range(4):
        pre = hp @ layers[li]["W"].T + layers[li]["b"]
        hp = pre / (1.0 + np.exp(-np.clip(pre, -50, 50)))
    logits_ex = (hp @ layers[4]["W"].T + layers[4]["b"]).squeeze(-1)
    probs_ex = 1.0 / (1.0 + np.exp(-np.clip(logits_ex, -50, 50)))

    # Evaluate Deep 4-Hidden-Layer Network (streaming layer plaintexts keeps RAM low while timing preencode separately)
    y_scale = float(max(abs(bounds[4]["safe_a"]), abs(bounds[4]["safe_b"])))
    t_preenc_total = 0.0
    t_nn_total = 0.0
    h = ct_rep
    for li in range(4):
        tp0 = time.time()
        enc_l = (
            preencode_fused_l1(cc, layers[0]["W"], layers[0]["b"], B, baseline, m)
            if li == 0
            else preencode_bsgs(cc, layers[li]["W"], layers[li]["b"], m)
        )
        t_preenc_total += time.time() - tp0

        tn0 = time.time()
        pre = eval_bsgs(cc, h, enc_l, m)
        h = cc.EvalChebyshevFunction(silu_fn, pre, bounds[li]["safe_a"], bounds[li]["safe_b"], 13)
        t_nn_total += time.time() - tn0
        print(f"  [{name} Layer {li+1}] level={h.GetLevel()}/{total_depth} | RSS={mem_gb()[0]:.2f}GB", flush=True)
        if low_mem_stream_layers:
            del enc_l
            gc.collect()

    tn0 = time.time()
    ct_y_norm = eval_out_lin(cc, h, layers[4]["W"] / y_scale, layers[4]["b"][0] / y_scale, m)
    t_nn_total += time.time() - tn0
    lvl_before_b1 = int(ct_y_norm.GetLevel())
    print(f"  [{name} Deep 4L NN Done] nn={t_nn_total:.2f}s (preenc={t_preenc_total:.2f}s) | level={lvl_before_b1}/{total_depth}", flush=True)

    # Periodic Sparse Bootstrap #1 on [y/y_scale]
    dec_pre_b1 = cc.Decrypt(ct_y_norm, keys.secretKey)
    dec_pre_b1.SetLength(m)
    y_pre_b1 = np.array(dec_pre_b1.GetRealPackedValue()) * y_scale

    ct_y_norm.SetSlots(m)
    t0 = time.time()
    ct_y_ref = cc.EvalBootstrap(ct_y_norm)
    t_boot1 = time.time() - t0
    ct_y_ref.SetSlots(batch)
    lvl_after_b1 = int(ct_y_ref.GetLevel())

    dec_post_b1 = cc.Decrypt(ct_y_ref, keys.secretKey)
    dec_post_b1.SetLength(m)
    y_post_b1 = np.array(dec_post_b1.GetRealPackedValue()) * y_scale
    boot1_err = float(np.sqrt(np.mean((y_post_b1 - y_pre_b1) ** 2)))
    print(f"  [{name} BOOT #1] time={t_boot1:.2f}s | lvl {lvl_before_b1} -> {lvl_after_b1} | RMSE(y)={boot1_err:.2e}", flush=True)

    # Chebyshev-Sigmoid(y_scale * t, deg=13)
    t0 = time.time()
    ct_p = cc.EvalChebyshevFunction(lambda t, s=y_scale: sigmoid_fn(s * t), ct_y_ref, -1.0, 1.0, 13)
    t_sig = time.time() - t0
    lvl_before_b2 = int(ct_p.GetLevel())
    dec_p1 = cc.Decrypt(ct_p, keys.secretKey)
    dec_p1.SetLength(m)
    p_pre_b2 = np.array(dec_p1.GetRealPackedValue())

    # Periodic Sparse Bootstrap #2 on [p]
    ct_p.SetSlots(m)
    t0 = time.time()
    ct_p_ref = cc.EvalBootstrap(ct_p)
    t_boot2 = time.time() - t0
    ct_p_ref.SetSlots(batch)
    lvl_after_b2 = int(ct_p_ref.GetLevel())
    dec_p2 = cc.Decrypt(ct_p_ref, keys.secretKey)
    dec_p2.SetLength(m)
    p_post_b2 = np.array(dec_p2.GetRealPackedValue())
    boot2_err = float(np.sqrt(np.mean((p_post_b2 - p_pre_b2) ** 2)))
    final_prob_rmse = float(np.sqrt(np.mean((p_post_b2 - probs_ex) ** 2)))
    print(f"  [{name} BOOT #2] time={t_boot2:.2f}s | lvl {lvl_before_b2} -> {lvl_after_b2} | RMSE(p)={boot2_err:.2e} | ProbRMSE={final_prob_rmse:.2e}", flush=True)

    # Binary-Coalition Sym-QFF-RBF (D=4) + Output Masking + Optional DP
    t0 = time.time()
    gh_x, gh_w = np.polynomial.hermite.hermgauss(4)
    pos = gh_x > 0
    omegas_p = math.sqrt(2.0) * gh_x[pos] / 0.40
    wts = np.sqrt((gh_w[pos] * 2.0) / math.sqrt(math.pi))
    ct_hsic = None
    for r in range(len(omegas_p)):
        wp, wt = float(omegas_p[r]), float(wts[r])
        c_deg = 7 if abs(wp) * 1.3 < 3.5 else (11 if abs(wp) * 1.3 < 6.5 else 13)
        for fn in (lambda t, w=wp, a=wt: a * math.cos(w * t), lambda t, w=wp, a=wt: a * math.sin(w * t)):
            ct_fp = cc.EvalChebyshevFunction(fn, ct_p_ref, -0.15, 1.15, c_deg)
            ct_vp = center_zero_depth(cc, ct_fp, m)
            ct_dot = sum_slot0(cc, cc.EvalMult(ct_vp, pt_b_norm), m)
            ct_sq = cc.EvalMult(ct_dot, ct_dot)
            ct_hsic = ct_sq if ct_hsic is None else cc.EvalAdd(ct_hsic, ct_sq)
    t_hsic = time.time() - t0

    t0 = time.time()
    ct_out = cc.EvalAdd(cc.EvalMult(ct_hsic, pt_h_mask), cc.EvalRotate(cc.EvalMult(ct_p_ref, p0_mask_pt), -1))
    dp_v = [0.0] * batch
    dp_v[1] = float(rng.normal(0.0, 0.05))
    for j in range(d_feat):
        dp_v[j * m] = float(rng.normal(0.0, 3.0e-4))
    ct_out_dp = cc.EvalAdd(ct_out, cc.MakeCKKSPackedPlaintext(dp_v))
    t_pack = time.time() - t0
    final_hsic_lvl = int(ct_out_dp.GetLevel())
    dn_mb = len(Serialize(ct_out, BINARY)) / 1e6

    t0 = time.time()
    dec_h = cc.Decrypt(ct_out, keys.secretKey)
    dec_h.SetLength(batch)
    arr_h = np.array(dec_h.GetRealPackedValue())
    he_scores = np.array([arr_h[j * m] for j in range(d_feat)])
    p0_he = float(arr_h[1])
    t_dec = time.time() - t0

    dec_dp = cc.Decrypt(ct_out_dp, keys.secretKey)
    dec_dp.SetLength(batch)
    arr_dp = np.array(dec_dp.GetRealPackedValue())
    he_scores_dp = np.array([arr_dp[j * m] for j in range(d_feat)])

    gold = exact_rbf_hsic(B_pm1, probs_ex)
    g_m = gold[mut]
    rho = float(spearmanr(g_m, he_scores[mut]).statistic)
    rho_dp = float(spearmanr(g_m, he_scores_dp[mut]).statistic)
    tau = float(kendalltau(g_m, he_scores[mut]).statistic)
    t5 = len(set(np.argsort(g_m)[-5:]) & set(np.argsort(he_scores[mut])[-5:])) / 5.0
    mae = float(np.mean(np.abs(he_scores[mut] - g_m)))
    total_online = t_enc + t_exp + t_nn_total + t_boot1 + t_sig + t_boot2 + t_hsic + t_pack + t_dec
    rss_end, hwm_end = mem_gb()

    print(
        f"[{name} DONE] Online={total_online:.2f}s (Exp={t_exp:.2f}, NN={t_nn_total:.2f}, B1={t_boot1:.2f}, "
        f"Sig={t_sig:.2f}, B2={t_boot2:.2f}, HSIC={t_hsic:.2f}, Pack+Dec={t_pack+t_dec:.2f}) | "
        f"Up={up_mb:.2f}MB Down={dn_mb:.2f}MB | rho={rho:.4f} (opt_dp={rho_dp:.4f}) | tau={tau:.4f} | "
        f"Top5={t5*100:.0f}% | MAE={mae:.2e} | p0={p0_he:.4f} (ex={probs_ex[0]:.4f}) | HWM={hwm_end:.2f}GB",
        flush=True,
    )

    res = {
        "config_name": name,
        "crypto_params": {
            "security_level": "HEStd_NotSet_DRYRUN" if dry_run else "HEStd_128_classic",
            "secret_key_dist": "SPARSE_ENCAPSULATED",
            "ind_cpad_noise_flooding": enable_ind_cpad,
            "enforce_single_point_mask": enforce_single_point_mask,
            "ring_dim": int(ring_dim),
            "scaling_mod_size": 44,
            "first_mod_size": 52,
            "num_large_digits": 2 if enable_ind_cpad else 3,
            "m": m,
            "batch_size": batch,
            "periodic_boot_slots": m,
            "level_budget": level_budget,
            "bootstrap_depth": int(bdepth),
            "physical_depth": int(total_depth),
            "upload_mb": round(up_mb, 2),
            "download_mb": round(dn_mb, 2),
        },
        "bootstrapping_telemetry": {
            "boot1_level_before": lvl_before_b1,
            "boot1_level_after": lvl_after_b1,
            "boot1_time_sec": round(t_boot1, 2),
            "boot1_rmse_logit": boot1_err,
            "boot2_level_before": lvl_before_b2,
            "boot2_level_after": lvl_after_b2,
            "boot2_time_sec": round(t_boot2, 2),
            "boot2_rmse_prob": boot2_err,
            "final_hsic_level": final_hsic_lvl,
        },
        "fidelity": {
            "p0_he": round(p0_he, 6),
            "p0_exact": round(float(probs_ex[0]), 6),
            "final_prob_rmse": final_prob_rmse,
            "spearman_vs_exact_rbf": round(rho, 6),
            "spearman_with_opt_noise": round(rho_dp, 6),
            "kendall_vs_exact_rbf": round(tau, 6),
            "top5_overlap": round(t5, 4),
            "abs_scale_mae": mae,
        },
        "timings_sec": {
            "offline_setup_keygen": round(t_setup, 2),
            "offline_preencode_4L": round(t_preenc_total, 2),
            "online_encrypt_1ct": round(t_enc, 2),
            "online_mask_expand": round(t_exp, 2),
            "online_deep4L_nn": round(t_nn_total, 2),
            "online_boot1_y": round(t_boot1, 2),
            "online_sigmoid": round(t_sig, 2),
            "online_boot2_p": round(t_boot2, 2),
            "online_qff_hsic": round(t_hsic, 2),
            "online_pack": round(t_pack, 2),
            "online_decrypt": round(t_dec, 2),
            "online_total": round(total_online, 2),
        },
        "memory_gb": {"rss_after_setup": rss_setup, "rss_end": rss_end, "vm_hwm_peak": hwm_end},
    }

    # Strict OpenFHE memory cleanup before next config!
    cc.ClearEvalAutomorphismKeys()
    ClearEvalMultKeys()
    ReleaseAllContexts()
    del cc, keys, ct_x0, ct_rep, h, ct_y_norm, ct_y_ref, ct_p, ct_p_ref, ct_hsic, ct_out, ct_out_dp
    gc.collect()
    return res


def main():
    dry_run = "--dry-run" in sys.argv
    t_all = time.time()
    data = load_mimic(42)
    layers, bounds, eps, te_auc = train_deep_4layer_dpsgd(data, seed=42, epochs=5 if dry_run else 40)

    hw = get_hardware_info()
    print(f"[Hardware] {hw}", flush=True)
    out = {
        "experiment": "EXP-014_sparse_encapsulated_boot_and_unified_indcpad",
        "hardware": hw,
        "dp_sgd_deep4L": {"epsilon_mironov": round(eps, 2), "delta": 1e-5, "test_auroc": round(te_auc, 4)},
        "runs": {},
    }
    out_file = OUT_DIR / "exp014_sparse_encapsulated_results.json"

    def save():
        out["total_script_sec"] = round(time.time() - t_all, 1)
        with open(out_file, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved checkpoint -> {out_file}", flush=True)

    # Run 1: Deep 4L SPARSE_ENCAPSULATED (m=64, RingDim=65536, WITH single-point lock)
    out["runs"]["deep4L_sparse_encapsulated_m64"] = run_boot_config(
        "R1_Deep4L_SE_m64", layers, bounds, data, m=64, enable_ind_cpad=False, enforce_single_point_mask=True, dry_run=dry_run
    )
    save()

    if dry_run:
        # Also verify m=64 with IND-CPA^D in dry-run (takes ~5s at RingDim=8192)
        out["runs"]["deep4L_sparse_encapsulated_indcpad_m64"] = run_boot_config(
            "R3_Deep4L_SE_INDCPAD_m64", layers, bounds, data, m=64, enable_ind_cpad=True, enforce_single_point_mask=True, dry_run=True
        )
        save()
        return

    # Run 2: Deep 4L SPARSE_ENCAPSULATED at FULL PACKING m=512 (BATCH=32768, boot_slots=512, RingDim=65536)
    try:
        out["runs"]["deep4L_sparse_encapsulated_m512_fullpack"] = run_boot_config(
            "R2_Deep4L_SE_m512_FullPack", layers, bounds, data, m=512, enable_ind_cpad=False, enforce_single_point_mask=True, dry_run=False
        )
    except Exception as e:
        out["runs"]["deep4L_sparse_encapsulated_m512_fullpack"] = {"error": str(e)}
        print(f"[R2 ERROR] {e}", flush=True)
    save()

    # Run 3: UNIFIED ALL-4-LAYERS + 2-ROUND BOOTSTRAPPING + SPARSE_ENCAPSULATED + IND-CPA^D (m=64, RingDim=131072)
    try:
        out["runs"]["deep4L_sparse_encapsulated_indcpad_unified_m64"] = run_boot_config(
            "R3_Deep4L_SE_INDCPAD_Unified_m64", layers, bounds, data, m=64, enable_ind_cpad=True, enforce_single_point_mask=True, dry_run=False
        )
    except Exception as e:
        out["runs"]["deep4L_sparse_encapsulated_indcpad_unified_m64"] = {"error": str(e)}
        print(f"[R3 ERROR] {e}", flush=True)
    save()


if __name__ == "__main__":
    main()
