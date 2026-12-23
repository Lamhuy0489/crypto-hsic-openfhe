#!/usr/bin/env python3
"""
EXP-016K3 (Kaggle 4-Core Intel Xeon 2.20 GHz, 31.3 GB RAM):
Live OpenFHE v1.5.1 (128-bit CKKS, ALL d features masked, unified {0,1} mask S, sigma_x=0.5):
  1. Flood (N=131072, NOISE_FLOODING_DECRYPT, full Sym-QFF D=4, m=512):
     - MIMIC-IV v2.2 (n=10 queries)
     - UCI Adult (n=10 queries)
  2. Deep (4-layer MIMIC-IV v2.2, 2-round Slot-Periodic Bootstrapping, SPARSE_ENCAPSULATED, m=512):
     - n=5 queries
  3. Deep+Flood (exploratory 4-layer MIMIC-IV v2.2, N=131072, SPARSE_ENCAPSULATED + NOISE_FLOODING_DECRYPT, m=64):
     - n=1 query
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

wheels = glob.glob("/kaggle/input/**/openfhe-*.whl", recursive=True)
assert wheels, "OpenFHE wheel not found!"
subprocess.check_call([sys.executable, "-m", "pip", "install", wheels[0], "--no-deps", "-q"])

import numpy as np
from openfhe import *
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

META_PATH = Path(glob.glob("/kaggle/input/**/bundle_meta.json", recursive=True)[0])
BUNDLE_DIR = META_PATH.parent
OUT_FILE = Path("/kaggle/working/exp016k3_flood_deep.json")


def mem_gb():
    rss = hwm = 0.0
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / (1024.0 * 1024.0)
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return round(rss, 2), round(hwm, 2)


def silu_fn(x: float) -> float:
    return x / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def sigmoid_fn(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def build_rot_indices(m: int, n_blk: int, b_step: int, g_step: int):
    idx = set()
    for k in range(1, b_step):
        idx.add(k * m)
    for g in range(1, g_step):
        idx.add(g * b_step * m)
    step = 1
    while step < m:
        idx.add(step)
        idx.add(-step)
        step *= 2
    b = 1
    while b < n_blk:
        idx.add(b * m)
        b *= 2
    return sorted(idx)


def preencode_fused_l1(cc, W, b, S01, baseline, m, n_blk, b_step, g_step):
    out_dim, in_dim = W.shape
    Wp = np.zeros((n_blk, n_blk))
    Wp[:out_dim, :in_dim] = W
    Sp = np.zeros((m, n_blk))
    Sp[:, :in_dim] = S01
    diags = {}
    for g in range(g_step):
        for k in range(b_step):
            r = g * b_step + k
            vec = np.zeros(n_blk * m)
            nz = False
            for u in range(n_blk):
                row = (u - g * b_step) % n_blk
                col = (row + r) % n_blk
                w = Wp[row, col]
                if abs(w) > 1e-12:
                    vec[u * m : (u + 1) * m] = w * Sp[:, col]
                    nz = True
            if nz:
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(vec.tolist())
    bc = ((1.0 - S01) * baseline[None, :]) @ W.T + b[None, :]
    bv = np.zeros(n_blk * m)
    for u in range(out_dim):
        bv[u * m : (u + 1) * m] = bc[:, u]
    return {"diags": diags, "pt_b": cc.MakeCKKSPackedPlaintext(bv.tolist())}


def preencode_bsgs(cc, W, b, m, n_blk, b_step, g_step):
    out_dim, in_dim = W.shape
    Wp = np.zeros((n_blk, n_blk))
    Wp[:out_dim, :in_dim] = W
    bp = np.zeros(n_blk)
    bp[:out_dim] = b
    diags = {}
    for g in range(g_step):
        for k in range(b_step):
            r = g * b_step + k
            diag = np.array([Wp[(u - g * b_step) % n_blk, (u - g * b_step + r) % n_blk] for u in range(n_blk)])
            if np.max(np.abs(diag)) > 1e-12:
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(np.repeat(diag, m).tolist())
    return {"diags": diags, "pt_b": cc.MakeCKKSPackedPlaintext(np.repeat(bp, m).tolist())}


def eval_bsgs(cc, ct, enc, m, b_step, g_step):
    baby = [ct] + [cc.EvalRotate(ct, k * m) for k in range(1, b_step)]
    res = None
    for g in range(g_step):
        inn = None
        for k in range(b_step):
            pd = enc["diags"].get((g, k))
            if pd is None:
                continue
            t = cc.EvalMult(baby[k], pd)
            inn = t if inn is None else cc.EvalAdd(inn, t)
        if inn is not None:
            if g > 0:
                inn = cc.EvalRotate(inn, g * b_step * m)
            res = inn if res is None else cc.EvalAdd(res, inn)
    return cc.EvalAdd(res, enc["pt_b"])


def eval_out_lin(cc, ct_h, W, b0, m, n_blk):
    wp = np.zeros(n_blk)
    wp[: W.shape[1]] = W[0]
    s = cc.EvalMult(ct_h, cc.MakeCKKSPackedPlaintext(np.repeat(wp, m).tolist()))
    b = 1
    while b < n_blk:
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


def exact_rbf_hsic_01(S01, p, sp=0.40):
    m = len(p)
    c_x = math.exp(-2.0)
    Kp = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2.0 * sp * sp))
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    return (2.0 * (1.0 - c_x) / float((m - 1) ** 2)) * np.einsum("mi,mn,ni->i", S_bar, Kp, S_bar)


def run_flood_2layer(tag, meta, arrs, m=512, n_queries=10):
    n_blk, b_step, g_step = meta["n_blk"], meta["b_step"], meta["g_step"]
    fnames = meta["feature_names"]
    bounds = meta["bounds"]
    d = len(fnames)
    batch = n_blk * m
    W0, b0, W1, b1, W2, b2 = arrs["W0"], arrs["b0"], arrs["W1"], arrs["b1"], arrs["W2"], arrs["b2"]
    baseline, X_eval = arrs["baseline"], arrs["X_eval"]

    t0 = time.time()
    p = CCParamsCKKSRNS()
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    p.SetMultiplicativeDepth(30)
    p.SetScalingModSize(38)
    p.SetFirstModSize(48)
    p.SetNumLargeDigits(3)
    p.SetBatchSize(batch)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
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
    cc.EvalRotateKeyGen(keys.secretKey, build_rot_indices(m, n_blk, b_step, g_step))
    t_setup = time.time() - t0

    t0 = time.time()
    rng = np.random.default_rng(42)
    S01 = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
    S01[0, :] = 1.0

    enc_l1 = preencode_fused_l1(cc, W0, b0, S01, baseline, m, n_blk, b_step, g_step)
    enc_l2 = preencode_bsgs(cc, W1, b1, m, n_blk, b_step, g_step)
    s0_mask = [0.0] * batch
    for j in range(d):
        s0_mask[j * m] = 1.0
    pt_s0_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    h_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    p0_mask = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))

    c_x = math.exp(-2.0)
    scale_s = math.sqrt(2.0 * (1.0 - c_x)) / float(m * (m - 1))
    sn_pack = np.zeros(batch)
    for j in range(d):
        sn_pack[j * m : (j + 1) * m] = S01[:, j] * scale_s
    pt_s_norm = cc.MakeCKKSPackedPlaintext(sn_pack.tolist())

    xi, w_gh = np.polynomial.hermite.hermgauss(4)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / 0.40
    a_j = w_gh[pos] / math.sqrt(math.pi)
    t_preenc = time.time() - t0

    per_q = []
    for qi in range(n_queries):
        x0 = X_eval[qi].astype(np.float64)
        X_pert = S01 * x0[None, :] + (1.0 - S01) * baseline[None, :]
        h1 = X_pert @ W0.T + b0
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -50, 50)))
        h2 = h1 @ W1.T + b1
        h2 = h2 / (1.0 + np.exp(-np.clip(h2, -50, 50)))
        p_exact = 1.0 / (1.0 + np.exp(-np.clip((h2 @ W2.T + b2).squeeze(-1), -50, 50)))
        hsic_exact = exact_rbf_hsic_01(S01, p_exact, sp=0.40)

        t_a = time.time()
        in_vec = [0.0] * batch
        for j in range(d):
            in_vec[j * m] = float(x0[j])
        ct = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(in_vec))
        t_enc = time.time() - t_a

        t_a = time.time()
        ct = cc.EvalMult(ct, pt_s0_mask)
        step = 1
        while step < m:
            ct = cc.EvalAdd(ct, cc.EvalRotate(ct, -step))
            step *= 2
        t_rep = time.time() - t_a

        t_a = time.time()
        ct = eval_bsgs(cc, ct, enc_l1, m, b_step, g_step)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[0]["safe_a"], bounds[0]["safe_b"], 15)
        ct = eval_bsgs(cc, ct, enc_l2, m, b_step, g_step)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[1]["safe_a"], bounds[1]["safe_b"], 15)
        ct = eval_out_lin(cc, ct, W2, float(b2[0]), m, n_blk)
        ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct, bounds[2]["safe_a"], bounds[2]["safe_b"], 15)
        t_nn = time.time() - t_a

        t_a = time.time()
        ct_hsic = None
        for om, aj in zip(omegas, a_j):
            rw = math.sqrt(2.0 * float(aj))
            om_f = float(om)
            for fn in [
                lambda x, w=om_f, r=rw: r * math.cos(w * x),
                lambda x, w=om_f, r=rw: r * math.sin(w * x),
            ]:
                phi_c = center_zero_depth(cc, cc.EvalChebyshevFunction(fn, ct_p, -0.1, 1.1, 13), m)
                proj = sum_slot0(cc, cc.EvalMult(phi_c, pt_s_norm), m)
                sq = cc.EvalMult(proj, proj)
                ct_hsic = sq if ct_hsic is None else cc.EvalAdd(ct_hsic, sq)
        t_hsic = time.time() - t_a

        t_a = time.time()
        ct_out = cc.EvalAdd(cc.EvalMult(ct_p, p0_mask), cc.EvalRotate(cc.EvalMult(ct_hsic, h_mask), -1))
        dec = cc.Decrypt(keys.secretKey, ct_out)
        dec.SetLength(batch)
        vals = np.array(dec.GetRealPackedValue())
        p0_he = float(vals[0])
        hsic_he = np.array([float(vals[j * m + 1]) for j in range(d)])
        t_pack = time.time() - t_a

        tot = t_enc + t_rep + t_nn + t_hsic + t_pack
        rho = float(spearmanr(hsic_exact, hsic_he).statistic)
        t5 = len(set(np.argsort(hsic_exact)[-5:]) & set(np.argsort(hsic_he)[-5:])) / 5.0 * 100.0
        per_q.append({
            "q": qi, "tot": round(tot, 3), "enc": round(t_enc, 3), "rep": round(t_rep, 3),
            "nn": round(t_nn, 3), "hsic": round(t_hsic, 3), "pack": round(t_pack, 3),
            "p0_exact": round(float(p_exact[0]), 5), "p0_he": round(p0_he, 5),
            "p0_err": round(abs(p0_he - float(p_exact[0])), 6),
            "rho": round(rho, 4), "top5_pct": round(t5, 1),
        })
        print(f"  [{tag} m={m}] q={qi+1:2d}/{n_queries} tot={tot:.2f}s rho={rho:.4f} top5={t5:.0f}%", flush=True)

    rss, hwm = mem_gb()
    res = {
        "tag": tag, "dataset": meta["name"], "m": m, "n": n_queries,
        "ring_dim": int(ring_dim), "total_depth": 30, "all_features_masked": True,
        "t_setup": round(t_setup, 2), "t_preenc": round(t_preenc, 2),
        "tot_mean": round(float(np.mean([r["tot"] for r in per_q])), 2),
        "tot_std": round(float(np.std([r["tot"] for r in per_q], ddof=1 if n_queries > 1 else 0)), 2),
        "enc_mean": round(float(np.mean([r["enc"] for r in per_q])), 2),
        "rep_mean": round(float(np.mean([r["rep"] for r in per_q])), 2),
        "nn_mean": round(float(np.mean([r["nn"] for r in per_q])), 2),
        "hsic_mean": round(float(np.mean([r["hsic"] for r in per_q])), 2),
        "pack_mean": round(float(np.mean([r["pack"] for r in per_q])), 2),
        "rho_mean": round(float(np.mean([r["rho"] for r in per_q])), 4),
        "rho_std": round(float(np.std([r["rho"] for r in per_q], ddof=1 if n_queries > 1 else 0)), 4),
        "top5_mean": round(float(np.mean([r["top5_pct"] for r in per_q])), 1),
        "top5_std": round(float(np.std([r["top5_pct"] for r in per_q], ddof=1 if n_queries > 1 else 0)), 1),
        "p0_err_mean": round(float(np.mean([r["p0_err"] for r in per_q])), 5),
        "rss_gb": rss, "hwm_gb": hwm,
        "per_query": per_q,
    }
    cc.ClearEvalAutomorphismKeys()
    ClearEvalMultKeys()
    del cc, keys, enc_l1, enc_l2
    ReleaseAllContexts()
    gc.collect()
    return res


def run_deep_4layer(tag, meta, arrs, m, n_queries, use_flood=False):
    n_blk, b_step, g_step = meta["n_blk"], meta["b_step"], meta["g_step"]
    fnames = meta["feature_names"]
    bounds = meta["bounds_4l"]
    d = len(fnames)
    batch = n_blk * m
    layers = [{"W": arrs[f"W4_{i}"], "b": arrs[f"b4_{i}"]} for i in range(5)]
    baseline, X_eval = arrs["baseline"], arrs["X_eval"]

    level_budget = [3, 3]
    boot_depth = FHECKKSRNS.GetBootstrapDepth(level_budget, SecretKeyDist.SPARSE_ENCAPSULATED)
    total_depth = 27

    t0 = time.time()
    p = CCParamsCKKSRNS()
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    p.SetSecretKeyDist(SecretKeyDist.SPARSE_ENCAPSULATED)
    p.SetMultiplicativeDepth(total_depth)
    p.SetScalingModSize(44)
    p.SetFirstModSize(52)
    p.SetNumLargeDigits(2 if use_flood else 3)
    p.SetBatchSize(batch)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
    if use_flood:
        p.SetDecryptionNoiseMode(DecryptionNoiseMode.NOISE_FLOODING_DECRYPT)
        p.SetExecutionMode(ExecutionMode.EXEC_EVALUATION)
        p.SetNoiseEstimate(25.0)
        p.SetDesiredPrecision(15)
        p.SetStatisticalSecurity(30)
        p.SetNumAdversarialQueries(1)

    cc = GenCryptoContext(p)
    for feat in [PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE, PKESchemeFeature.ADVANCEDSHE, PKESchemeFeature.FHE]:
        cc.Enable(feat)
    ring_dim = cc.GetRingDimension()
    cc.EvalBootstrapSetup(level_budget, [0, 0], m)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalBootstrapKeyGen(keys.secretKey, m)
    cc.EvalRotateKeyGen(keys.secretKey, build_rot_indices(m, n_blk, b_step, g_step))
    t_setup = time.time() - t0

    rng = np.random.default_rng(42)
    S01 = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
    S01[0, :] = 1.0

    # Layer-by-layer streaming plaintext encode (keeps RAM <= 12 GB!)
    s0_mask = [0.0] * batch
    for j in range(d):
        s0_mask[j * m] = 1.0
    pt_s0_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    h_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    p0_mask = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))

    c_x = math.exp(-2.0)
    scale_s = math.sqrt(2.0 * (1.0 - c_x)) / float(m * (m - 1))
    sn_pack = np.zeros(batch)
    for j in range(d):
        sn_pack[j * m : (j + 1) * m] = S01[:, j] * scale_s
    pt_s_norm = cc.MakeCKKSPackedPlaintext(sn_pack.tolist())

    xi, w_gh = np.polynomial.hermite.hermgauss(4)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / 0.40
    a_j = w_gh[pos] / math.sqrt(math.pi)

    # Pre-encode layers once (for n=5 queries reuse cleanly!)
    enc_l1 = preencode_fused_l1(cc, layers[0]["W"], layers[0]["b"], S01, baseline, m, n_blk, b_step, g_step)
    enc_hid = [preencode_bsgs(cc, layers[li]["W"], layers[li]["b"], m, n_blk, b_step, g_step) for li in [1, 2, 3]]

    # Scale factor for logit into [-1, 1] before Boot #1
    log_lim = float(bounds[4]["safe_b"])
    inv_lim = 1.0 / log_lim

    per_q = []
    for qi in range(n_queries):
        x0 = X_eval[qi].astype(np.float64)
        h = S01 * x0[None, :] + (1.0 - S01) * baseline[None, :]
        for li in range(4):
            z = h @ layers[li]["W"].T + layers[li]["b"]
            h = z / (1.0 + np.exp(-np.clip(z, -50, 50)))
        lg_exact = (h @ layers[4]["W"].T + layers[4]["b"]).squeeze(-1)
        p_exact = 1.0 / (1.0 + np.exp(-np.clip(lg_exact, -50, 50)))
        hsic_exact = exact_rbf_hsic_01(S01, p_exact, sp=0.40)

        t_a = time.time()
        in_vec = [0.0] * batch
        for j in range(d):
            in_vec[j * m] = float(x0[j])
        ct = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(in_vec))
        t_enc = time.time() - t_a

        t_a = time.time()
        ct = cc.EvalMult(ct, pt_s0_mask)
        step = 1
        while step < m:
            ct = cc.EvalAdd(ct, cc.EvalRotate(ct, -step))
            step *= 2
        t_rep = time.time() - t_a

        t_a = time.time()
        ct = eval_bsgs(cc, ct, enc_l1, m, b_step, g_step)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[0]["safe_a"], bounds[0]["safe_b"], 13)
        for idx_h, li in enumerate([1, 2, 3]):
            ct = eval_bsgs(cc, ct, enc_hid[idx_h], m, b_step, g_step)
            ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[li]["safe_a"], bounds[li]["safe_b"], 13)
        # Fuse 1/log_lim into output linear layer (0 extra depth!)
        ct = eval_out_lin(cc, ct, layers[4]["W"] * inv_lim, float(layers[4]["b"][0]) * inv_lim, m, n_blk)
        t_nn1 = time.time() - t_a

        t_a = time.time()
        ct.SetSlots(m)
        ct = cc.EvalBootstrap(ct)
        ct.SetSlots(batch)
        t_b1 = time.time() - t_a

        t_a = time.time()
        ct_p = cc.EvalChebyshevFunction(lambda u, L=log_lim: sigmoid_fn(L * u), ct, -1.0, 1.0, 13)
        t_sig = time.time() - t_a

        t_a = time.time()
        ct_p.SetSlots(m)
        ct_p = cc.EvalBootstrap(ct_p)
        ct_p.SetSlots(batch)
        t_b2 = time.time() - t_a

        t_a = time.time()
        ct_hsic = None
        for om, aj in zip(omegas, a_j):
            rw = math.sqrt(2.0 * float(aj))
            om_f = float(om)
            for fn in [
                lambda x, w=om_f, r=rw: r * math.cos(w * x),
                lambda x, w=om_f, r=rw: r * math.sin(w * x),
            ]:
                phi_c = center_zero_depth(cc, cc.EvalChebyshevFunction(fn, ct_p, -0.1, 1.1, 13), m)
                proj = sum_slot0(cc, cc.EvalMult(phi_c, pt_s_norm), m)
                sq = cc.EvalMult(proj, proj)
                ct_hsic = sq if ct_hsic is None else cc.EvalAdd(ct_hsic, sq)
        t_hsic = time.time() - t_a

        t_a = time.time()
        ct_out = cc.EvalAdd(cc.EvalMult(ct_p, p0_mask), cc.EvalRotate(cc.EvalMult(ct_hsic, h_mask), -1))
        dec = cc.Decrypt(keys.secretKey, ct_out)
        dec.SetLength(batch)
        vals = np.array(dec.GetRealPackedValue())
        p0_he = float(vals[0])
        hsic_he = np.array([float(vals[j * m + 1]) for j in range(d)])
        t_pack = time.time() - t_a

        t_nn = t_nn1 + t_sig
        t_boot = t_b1 + t_b2
        tot = t_enc + t_rep + t_nn + t_boot + t_hsic + t_pack
        rho = float(spearmanr(hsic_exact, hsic_he).statistic)
        t5 = len(set(np.argsort(hsic_exact)[-5:]) & set(np.argsort(hsic_he)[-5:])) / 5.0 * 100.0
        per_q.append({
            "q": qi, "tot": round(tot, 3), "enc": round(t_enc, 3), "rep": round(t_rep, 3),
            "nn": round(t_nn, 3), "boot": round(t_boot, 3), "hsic": round(t_hsic, 3), "pack": round(t_pack, 3),
            "p0_exact": round(float(p_exact[0]), 5), "p0_he": round(p0_he, 5),
            "p0_err": round(abs(p0_he - float(p_exact[0])), 6),
            "rho": round(rho, 4), "top5_pct": round(t5, 1),
        })
        print(f"  [{tag} m={m}] q={qi+1}/{n_queries} tot={tot:.2f}s (boot={t_boot:.2f}) rho={rho:.4f} top5={t5:.0f}%", flush=True)

    rss, hwm = mem_gb()
    res = {
        "tag": tag, "dataset": meta["name"], "m": m, "n": n_queries, "use_flood": use_flood,
        "ring_dim": int(ring_dim), "boot_depth": int(boot_depth), "total_depth": total_depth,
        "all_features_masked": True, "t_setup": round(t_setup, 2),
        "tot_mean": round(float(np.mean([r["tot"] for r in per_q])), 2),
        "tot_std": round(float(np.std([r["tot"] for r in per_q], ddof=1 if n_queries > 1 else 0)), 2),
        "enc_mean": round(float(np.mean([r["enc"] for r in per_q])), 2),
        "rep_mean": round(float(np.mean([r["rep"] for r in per_q])), 2),
        "nn_mean": round(float(np.mean([r["nn"] for r in per_q])), 2),
        "boot_mean": round(float(np.mean([r["boot"] for r in per_q])), 2),
        "hsic_mean": round(float(np.mean([r["hsic"] for r in per_q])), 2),
        "pack_mean": round(float(np.mean([r["pack"] for r in per_q])), 2),
        "rho_mean": round(float(np.mean([r["rho"] for r in per_q])), 4),
        "rho_std": round(float(np.std([r["rho"] for r in per_q], ddof=1 if n_queries > 1 else 0)), 4),
        "top5_mean": round(float(np.mean([r["top5_pct"] for r in per_q])), 1),
        "top5_std": round(float(np.std([r["top5_pct"] for r in per_q], ddof=1 if n_queries > 1 else 0)), 1),
        "p0_err_mean": round(float(np.mean([r["p0_err"] for r in per_q])), 5),
        "rss_gb": rss, "hwm_gb": hwm,
        "per_query": per_q,
    }
    cc.ClearEvalAutomorphismKeys()
    ClearEvalMultKeys()
    del cc, keys, enc_l1, enc_hid
    ReleaseAllContexts()
    gc.collect()
    return res


def main():
    meta_all = json.loads(META_PATH.read_text())
    out = {"kernel": "exp016k3_flood_deep", "runs": {}}

    m_meta = meta_all["mimic"]
    m_arrs = dict(np.load(BUNDLE_DIR / "mimic_bundle.npz"))
    a_meta = meta_all["adult"]
    a_arrs = dict(np.load(BUNDLE_DIR / "adult_bundle.npz"))

    # 1. Deep (4-layer MIMIC-IV v2.2, m=512, n=5)
    out["runs"]["mimic_deep_m512_n5"] = run_deep_4layer("MIMIC_Deep", m_meta, m_arrs, m=512, n_queries=5, use_flood=False)
    OUT_FILE.write_text(json.dumps(out, indent=2))

    # 2. Flood (2-layer MIMIC-IV v2.2, m=512, n=10)
    out["runs"]["mimic_flood_m512_n10"] = run_flood_2layer("MIMIC_Flood", m_meta, m_arrs, m=512, n_queries=10)
    OUT_FILE.write_text(json.dumps(out, indent=2))

    # 3. Flood (2-layer UCI Adult, m=512, n=10)
    out["runs"]["adult_flood_m512_n10"] = run_flood_2layer("Adult_Flood", a_meta, a_arrs, m=512, n_queries=10)
    OUT_FILE.write_text(json.dumps(out, indent=2))

    # 4. Deep+Flood exploratory (4-layer MIMIC-IV v2.2, m=64, n=1)
    out["runs"]["mimic_deep_flood_m64_n1"] = run_deep_4layer("MIMIC_DeepFlood", m_meta, m_arrs, m=64, n_queries=1, use_flood=True)
    OUT_FILE.write_text(json.dumps(out, indent=2))
    print("=== EXP-016K3 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
