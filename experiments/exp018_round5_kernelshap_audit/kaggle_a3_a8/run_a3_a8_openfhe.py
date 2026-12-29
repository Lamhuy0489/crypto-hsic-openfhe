#!/usr/bin/env python3
"""
EXP-018B: SINGLE-MACHINE OPENFHE v1.5.1 BENCHMARK FOR ROUND-5 (A3 + A6 + A8).
Runs sequentially on ONE 4-core Intel Xeon CPU node (identical hardware to EXP-017):
  Part 1 (A3 - Depth 30): Linear KernelSHAP on CKKS (Base params, L=30, m=512, n=20/dataset)
      across all 4 datasets (MIMIC-IV, Leipzig ECG-18f, UCI Adult, FICO HELOC).
      Compares ciphertext phi vs plaintext linear KernelSHAP (M @ p_exact) with identical Z!
  Part 2 (A3 - Depth 24): Linear KernelSHAP on CKKS with tight multiplicative depth L=24
      (m=512, n=20/dataset across all 4 datasets), plus exact serialized key & ciphertext sizes.
  Part 3 (A8 + A6): Ablation on MIMIC-IV Base (m=512, n=5 queries each, SAME machine):
      (a) Full Crypto-HSIC (fused L1 + D=4, original 8*log2(m) rotations)
      (b) Full Crypto-HSIC with plaintext-centered S_bar (4*log2(m) = 36 rotations -> A6 check!)
      (c) Unfused mask multiplication (separate EvalMult(ct, pt_S01) + pt_base -> +1 level!)
      (d) D=8 symmetric QFF instead of D=4 (8 trig branches, same depth)
      (e) Same-machine 5-query Base HSIC reference on ECG, Adult, HELOC for exact apples-to-apples
          speedup % vs Linear KernelSHAP on the same physical CPU node.
"""

import argparse
import datetime
import gc
import glob
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

try:
    from openfhe import *
except ImportError:
    wheels = glob.glob("/kaggle/input/**/openfhe-*.whl", recursive=True)
    assert wheels, "OpenFHE wheel not found!"
    subprocess.check_call([sys.executable, "-m", "pip", "install", wheels[0], "--no-deps", "-q"])
    from openfhe import *

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def ks_masks(d: int, m: int = 512, seed: int = 42, antithetic: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = np.zeros((m, d), dtype=np.float64)
    Z[0, :] = 1.0
    Z[1, :] = 0.0
    ks = np.arange(1, d)
    probs = 1.0 / (ks * (d - ks))
    probs /= probs.sum()
    if antithetic:
        n_pairs = (m - 2) // 2
        sizes = rng.choice(ks, size=n_pairs, p=probs)
        row = 2
        for sz in sizes:
            cols = rng.choice(d, size=int(sz), replace=False)
            z = np.zeros(d, dtype=np.float64)
            z[cols] = 1.0
            Z[row] = z
            Z[row + 1] = 1.0 - z
            row += 2
    else:
        sizes = rng.choice(ks, size=m - 2, p=probs)
        for i, sz in enumerate(sizes, start=2):
            cols = rng.choice(d, size=int(sz), replace=False)
            Z[i, cols] = 1.0
    return Z


def ks_matrix(Z: np.ndarray, lam: float = 1e-6) -> np.ndarray:
    m, d = Z.shape
    Z_sub = Z[2:, :]
    A = Z_sub.T @ Z_sub + lam * np.eye(d, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    B = A_inv @ Z_sub.T
    ones_d = np.ones(d, dtype=np.float64)
    u = A_inv @ ones_d
    denom = float(ones_d @ u)
    P = np.eye(d, dtype=np.float64) - np.outer(u, ones_d) / denom
    M = np.zeros((d, m), dtype=np.float64)
    PB = P @ B
    M[:, 2:] = PB
    M[:, 0] = u / denom
    M[:, 1] = -(u / denom) - PB.sum(axis=1)
    return M


def mem_gb():
    rss = hwm = 0.0
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024.0 / 1e9
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) * 1024.0 / 1e9
    except Exception:
        pass
    return round(rss, 2), round(hwm, 2)


def machine_info():
    cpu_model = ""
    cpu_mhz = []
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name") and not cpu_model:
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("cpu MHz"):
                cpu_mhz.append(round(float(line.split(":", 1)[1].strip()), 1))
    except Exception:
        pass
    mem_total_gb = 0.0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                mem_total_gb = round(int(line.split()[1]) * 1024.0 / 1e9, 2)
                break
    except Exception:
        pass
    return {
        "hostname": platform.node(),
        "cpu_model": cpu_model,
        "nproc": os.cpu_count(),
        "cpu_mhz": cpu_mhz,
        "mem_total_gb": mem_total_gb,
        "start_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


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


def preencode_fused_l1(cc, W, b, mask01, baseline, m, n_blk, b_step, g_step):
    out_dim, in_dim = W.shape
    Wp = np.zeros((n_blk, n_blk))
    Wp[:out_dim, :in_dim] = W
    Sp = np.zeros((m, n_blk))
    Sp[:, :in_dim] = mask01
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
    bc = ((1.0 - mask01) * baseline[None, :]) @ W.T + b[None, :]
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


def ser_size(fn_call, path_str):
    ok = fn_call(path_str)
    sz = os.path.getsize(path_str) if (ok and os.path.exists(path_str)) else -1
    if os.path.exists(path_str):
        os.remove(path_str)
    return sz


def run_kernelshap_ckks(
    bundle_dir: Path,
    meta: dict,
    ds_key: str,
    depth: int = 30,
    m: int = 512,
    n_queries: int = 20,
    measure_keys: bool = False,
):
    info = meta[ds_key]
    arr = np.load(bundle_dir / f"{ds_key}_bundle.npz")
    W0, b0 = arr["W0"], arr["b0"]
    W1, b1 = arr["W1"], arr["b1"]
    W2, b2 = arr["W2"], arr["b2"]
    baseline, X_eval = arr["baseline"], arr["X_eval"]
    bounds = info["bounds"]
    d = int(W0.shape[1])
    n_blk, b_step, g_step = int(info["n_blk"]), int(info["b_step"]), int(info["g_step"])
    batch = n_blk * m

    t0 = time.time()
    p = CCParamsCKKSRNS()
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    p.SetMultiplicativeDepth(depth)
    p.SetScalingModSize(38)
    p.SetFirstModSize(48)
    p.SetNumLargeDigits(3)
    p.SetBatchSize(batch)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
    cc = GenCryptoContext(p)
    for feat in [PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE, PKESchemeFeature.ADVANCEDSHE]:
        cc.Enable(feat)
    ring_dim = cc.GetRingDimension()
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    rot_idx = build_rot_indices(m, n_blk, b_step, g_step)
    cc.EvalRotateKeyGen(keys.secretKey, rot_idx)
    t_setup = time.time() - t0

    key_sizes = None
    if measure_keys:
        tmp = "/tmp/ks_ser_audit"
        sz_pk = ser_size(lambda f: SerializeToFile(f, keys.publicKey, BINARY), f"{tmp}_pk.bin")
        sz_mk = ser_size(lambda f: cc.SerializeEvalMultKey(f, BINARY), f"{tmp}_mk.bin")
        sz_rk = ser_size(lambda f: cc.SerializeEvalAutomorphismKey(f, BINARY), f"{tmp}_rk.bin")
        ct_tmp = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext([0.0] * batch))
        sz_ct = ser_size(lambda f: SerializeToFile(f, ct_tmp, BINARY), f"{tmp}_ct.bin")
        key_sizes = {
            "ring_dim": int(ring_dim),
            "n_rot_keys": len(rot_idx),
            "total_key_gb": round((sz_pk + sz_mk + sz_rk) / 1e9, 3),
            "total_key_gib": round((sz_pk + sz_mk + sz_rk) / (1024.0 ** 3), 3),
            "ct_in_mb": round(sz_ct / 1e6, 3),
        }

    # Pre-encode fused L1 with Z (Shapley coalitions!) and linear matrix M
    t0 = time.time()
    Z = ks_masks(d, m, seed=42, antithetic=True)
    M = ks_matrix(Z)

    enc_l1 = preencode_fused_l1(cc, W0, b0, Z, baseline, m, n_blk, b_step, g_step)
    enc_l2 = preencode_bsgs(cc, W1, b1, m, n_blk, b_step, g_step)

    s0_mask = [0.0] * batch
    for j in range(d):
        s0_mask[j * m] = 1.0
    pt_s0_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    h_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    p0_mask = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))

    M_pack = np.zeros(batch, dtype=np.float64)
    for j in range(d):
        M_pack[j * m : (j + 1) * m] = M[j, :]
    pt_M = cc.MakeCKKSPackedPlaintext(M_pack.tolist())
    t_preenc = time.time() - t0

    per_q = []
    levels_trace = None
    for qi in range(n_queries):
        x0 = X_eval[qi].astype(np.float64)
        X_pert = Z * x0[None, :] + (1.0 - Z) * baseline[None, :]
        h1 = X_pert @ W0.T + b0
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -50, 50)))
        h2 = h1 @ W1.T + b1
        h2 = h2 / (1.0 + np.exp(-np.clip(h2, -50, 50)))
        p_exact = 1.0 / (1.0 + np.exp(-np.clip((h2 @ W2.T + b2).squeeze(-1), -50, 50)))
        phi_exact = M @ p_exact
        abs_phi_exact = np.abs(phi_exact)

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
        lvl_after_rep = int(ct.GetLevel())
        t_rep = time.time() - t_a

        t_a = time.time()
        ct = eval_bsgs(cc, ct, enc_l1, m, b_step, g_step)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[0]["safe_a"], bounds[0]["safe_b"], 15)
        ct = eval_bsgs(cc, ct, enc_l2, m, b_step, g_step)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[1]["safe_a"], bounds[1]["safe_b"], 15)
        ct = eval_out_lin(cc, ct, W2, float(b2[0]), m, n_blk)
        ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct, bounds[2]["safe_a"], bounds[2]["safe_b"], 15)
        lvl_after_nn = int(ct_p.GetLevel())
        t_nn = time.time() - t_a

        t_a = time.time()
        ct_phi = sum_slot0(cc, cc.EvalMult(ct_p, pt_M), m)
        lvl_after_ks = int(ct_phi.GetLevel())
        t_ks = time.time() - t_a

        t_a = time.time()
        ct_out = cc.EvalAdd(cc.EvalMult(ct_p, p0_mask), cc.EvalRotate(cc.EvalMult(ct_phi, h_mask), -1))
        lvl_out = int(ct_out.GetLevel())
        dec = cc.Decrypt(keys.secretKey, ct_out)
        dec.SetLength(batch)
        vals = np.array(dec.GetRealPackedValue())
        p0_he = float(vals[0])
        phi_he = np.array([float(vals[j * m + 1]) for j in range(d)])
        abs_phi_he = np.abs(phi_he)
        t_pack = time.time() - t_a

        if qi == 0:
            levels_trace = {
                "after_rep": lvl_after_rep,
                "after_nn": lvl_after_nn,
                "after_ks": lvl_after_ks,
                "after_pack": lvl_out,
            }

        tot = t_enc + t_rep + t_nn + t_ks + t_pack
        rho_abs = float(spearmanr(abs_phi_exact, abs_phi_he).statistic)
        rho_signed = float(spearmanr(phi_exact, phi_he).statistic)
        t5 = len(set(np.argsort(abs_phi_exact)[-5:]) & set(np.argsort(abs_phi_he)[-5:])) / 5.0 * 100.0
        max_phi_err = float(np.max(np.abs(phi_exact - phi_he)))
        per_q.append({
            "q": qi, "tot": round(tot, 3), "enc": round(t_enc, 3), "rep": round(t_rep, 3),
            "nn": round(t_nn, 3), "score": round(t_ks, 3), "pack": round(t_pack, 3),
            "p0_exact": round(float(p_exact[0]), 5), "p0_he": round(p0_he, 5),
            "p0_err": round(abs(p0_he - float(p_exact[0])), 6),
            "max_phi_err": round(max_phi_err, 6),
            "rho": round(rho_abs, 4), "rho_signed": round(rho_signed, 4), "top5_pct": round(t5, 1),
        })

    rss, hwm = mem_gb()
    tots = [x["tot"] for x in per_q]
    nns = [x["nn"] for x in per_q]
    scs = [x["score"] for x in per_q]
    rhos = [x["rho"] for x in per_q]
    t5s = [x["top5_pct"] for x in per_q]
    p0e = [x["p0_err"] for x in per_q]
    phie = [x["max_phi_err"] for x in per_q]

    res = {
        "method": "Linear_KernelSHAP",
        "dataset": ds_key, "depth": depth, "m": m, "n_blk": n_blk, "ring_dim": int(ring_dim),
        "n_queries": n_queries,
        "levels_trace": levels_trace,
        "setup_s": round(t_setup, 2), "preenc_s": round(t_preenc, 2),
        "total_s_mean": round(float(np.mean(tots)), 2),
        "total_s_std": round(float(np.std(tots, ddof=1)) if len(tots) > 1 else 0.0, 2),
        "nn_s_mean": round(float(np.mean(nns)), 2),
        "score_s_mean": round(float(np.mean(scs)), 2),
        "rho_mean": round(float(np.mean(rhos)), 4),
        "rho_std": round(float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0, 4),
        "rho_median": round(float(np.median(rhos)), 4),
        "top5_mean_pct": round(float(np.mean(t5s)), 1),
        "p0_mae": round(float(np.mean(p0e)), 5),
        "phi_max_err_mean": round(float(np.mean(phie)), 5),
        "rss_gb": rss, "hwm_gb": hwm,
        "key_sizes": key_sizes,
        "per_query": per_q,
    }
    print(f"  [KS-CKKS {ds_key} L={depth} m={m} n={n_queries}] total={res['total_s_mean']}±{res['total_s_std']}s (nn={res['nn_s_mean']}s, ks={res['score_s_mean']}s) | rho={res['rho_mean']} (med {res['rho_median']}) | top5={res['top5_mean_pct']}% | lvls={levels_trace} | RSS={rss}GB", flush=True)
    try:
        cc.ClearEvalMultKeys()
        cc.ClearEvalAutomorphismKeys()
        ReleaseAllContexts()
    except Exception:
        pass
    del cc, keys, enc_l1, enc_l2, pt_M
    gc.collect()
    return res


def run_hsic_variant(
    bundle_dir: Path,
    meta: dict,
    ds_key: str,
    variant: str = "full_orig",
    m: int = 512,
    n_queries: int = 5,
):
    """
    Variants for A8 & A6:
      - 'full_orig':     Fused L1 + D=4, original ciphertext-centered phi (8*log2(m) rots), L=30
      - 'full_4logm':    Fused L1 + D=4, plaintext-centered S_bar (4*log2(m) rots!), L=30
      - 'unfused_mask':  Separate mask multiplication step (+1 level!), D=4, L=31
      - 'd8_qff':        Fused L1 + D=8 (4 positive GH nodes, 8 trig branches), L=30
    """
    info = meta[ds_key]
    arr = np.load(bundle_dir / f"{ds_key}_bundle.npz")
    W0, b0 = arr["W0"], arr["b0"]
    W1, b1 = arr["W1"], arr["b1"]
    W2, b2 = arr["W2"], arr["b2"]
    baseline, X_eval = arr["baseline"], arr["X_eval"]
    bounds = info["bounds"]
    d = int(W0.shape[1])
    n_blk, b_step, g_step = int(info["n_blk"]), int(info["b_step"]), int(info["g_step"])
    batch = n_blk * m

    unfused = (variant == "unfused_mask")
    depth = 31 if unfused else 30
    d_qff = 8 if variant == "d8_qff" else 4
    center_in_pt = (variant == "full_4logm")

    t0 = time.time()
    p = CCParamsCKKSRNS()
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    p.SetMultiplicativeDepth(depth)
    p.SetScalingModSize(38)
    p.SetFirstModSize(48)
    p.SetNumLargeDigits(3)
    p.SetBatchSize(batch)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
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

    if unfused:
        enc_l1 = preencode_bsgs(cc, W0, b0, m, n_blk, b_step, g_step)
        s_vec = np.zeros(batch, dtype=np.float64)
        base_vec = np.zeros(batch, dtype=np.float64)
        for j in range(d):
            s_vec[j * m : (j + 1) * m] = S01[:, j]
            base_vec[j * m : (j + 1) * m] = (1.0 - S01[:, j]) * baseline[j]
        pt_S_unfused = cc.MakeCKKSPackedPlaintext(s_vec.tolist())
        pt_base_unfused = cc.MakeCKKSPackedPlaintext(base_vec.tolist())
    else:
        enc_l1 = preencode_fused_l1(cc, W0, b0, S01, baseline, m, n_blk, b_step, g_step)
        pt_S_unfused = pt_base_unfused = None

    enc_l2 = preencode_bsgs(cc, W1, b1, m, n_blk, b_step, g_step)
    s0_mask = [0.0] * batch
    for j in range(d):
        s0_mask[j * m] = 1.0
    pt_s0_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    h_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    p0_mask = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))

    c_x = math.exp(-2.0)
    sn_pack = np.zeros(batch, dtype=np.float64)
    if center_in_pt:
        # Plaintext-centered S_bar: sum_i S_bar[i, j] * phi(p_i) == sum_i S[i, j] * (phi(p_i) - mean(phi))!
        scale_s = math.sqrt(2.0 * (1.0 - c_x)) / float(m - 1)
        S_bar = S01 - S01.mean(axis=0, keepdims=True)
        for j in range(d):
            sn_pack[j * m : (j + 1) * m] = S_bar[:, j] * scale_s
    else:
        scale_s = math.sqrt(2.0 * (1.0 - c_x)) / float(m * (m - 1))
        for j in range(d):
            sn_pack[j * m : (j + 1) * m] = S01[:, j] * scale_s
    pt_s_norm = cc.MakeCKKSPackedPlaintext(sn_pack.tolist())

    xi, w_gh = np.polynomial.hermite.hermgauss(d_qff)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / 0.40
    a_j = w_gh[pos] / math.sqrt(math.pi)
    t_preenc = time.time() - t0

    per_q = []
    levels_trace = None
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
        if unfused:
            ct = cc.EvalAdd(cc.EvalMult(ct, pt_S_unfused), pt_base_unfused)
        lvl_after_rep = int(ct.GetLevel())
        t_rep = time.time() - t_a

        t_a = time.time()
        ct = eval_bsgs(cc, ct, enc_l1, m, b_step, g_step)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[0]["safe_a"], bounds[0]["safe_b"], 15)
        ct = eval_bsgs(cc, ct, enc_l2, m, b_step, g_step)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[1]["safe_a"], bounds[1]["safe_b"], 15)
        ct = eval_out_lin(cc, ct, W2, float(b2[0]), m, n_blk)
        ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct, bounds[2]["safe_a"], bounds[2]["safe_b"], 15)
        lvl_after_nn = int(ct_p.GetLevel())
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
                phi_b = cc.EvalChebyshevFunction(fn, ct_p, -0.1, 1.1, 13)
                if not center_in_pt:
                    phi_b = center_zero_depth(cc, phi_b, m)
                proj = sum_slot0(cc, cc.EvalMult(phi_b, pt_s_norm), m)
                sq = cc.EvalMult(proj, proj)
                ct_hsic = sq if ct_hsic is None else cc.EvalAdd(ct_hsic, sq)
        lvl_after_hsic = int(ct_hsic.GetLevel())
        t_hsic = time.time() - t_a

        t_a = time.time()
        ct_out = cc.EvalAdd(cc.EvalMult(ct_p, p0_mask), cc.EvalRotate(cc.EvalMult(ct_hsic, h_mask), -1))
        lvl_out = int(ct_out.GetLevel())
        dec = cc.Decrypt(keys.secretKey, ct_out)
        dec.SetLength(batch)
        vals = np.array(dec.GetRealPackedValue())
        p0_he = float(vals[0])
        hsic_he = np.array([float(vals[j * m + 1]) for j in range(d)])
        t_pack = time.time() - t_a

        if qi == 0:
            levels_trace = {
                "after_rep": lvl_after_rep,
                "after_nn": lvl_after_nn,
                "after_hsic": lvl_after_hsic,
                "after_pack": lvl_out,
            }

        tot = t_enc + t_rep + t_nn + t_hsic + t_pack
        rho = float(spearmanr(hsic_exact, hsic_he).statistic)
        t5 = len(set(np.argsort(hsic_exact)[-5:]) & set(np.argsort(hsic_he)[-5:])) / 5.0 * 100.0
        per_q.append({
            "q": qi, "tot": round(tot, 3), "enc": round(t_enc, 3), "rep": round(t_rep, 3),
            "nn": round(t_nn, 3), "score": round(t_hsic, 3), "pack": round(t_pack, 3),
            "p0_err": round(abs(p0_he - float(p_exact[0])), 6),
            "rho": round(rho, 4), "top5_pct": round(t5, 1),
        })

    rss, hwm = mem_gb()
    tots = [x["tot"] for x in per_q]
    nns = [x["nn"] for x in per_q]
    scs = [x["score"] for x in per_q]
    rhos = [x["rho"] for x in per_q]
    t5s = [x["top5_pct"] for x in per_q]
    res = {
        "variant": variant, "dataset": ds_key, "depth_param": depth, "used_levels": levels_trace["after_pack"],
        "ring_dim": int(ring_dim), "n_queries": n_queries, "levels_trace": levels_trace,
        "setup_s": round(t_setup, 2), "preenc_s": round(t_preenc, 2),
        "total_s_mean": round(float(np.mean(tots)), 2),
        "total_s_std": round(float(np.std(tots, ddof=1)) if len(tots) > 1 else 0.0, 2),
        "nn_s_mean": round(float(np.mean(nns)), 2),
        "score_s_mean": round(float(np.mean(scs)), 2),
        "rho_mean": round(float(np.mean(rhos)), 4),
        "rho_std": round(float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0, 4),
        "top5_mean_pct": round(float(np.mean(t5s)), 1),
        "rss_gb": rss, "hwm_gb": hwm,
        "per_query": per_q,
    }
    print(f"  [HSIC-{variant} {ds_key} L={depth} used={levels_trace['after_pack']}] total={res['total_s_mean']}±{res['total_s_std']}s (nn={res['nn_s_mean']}s, hsic={res['score_s_mean']}s) | rho={res['rho_mean']} | top5={res['top5_mean_pct']}%", flush=True)
    try:
        cc.ClearEvalMultKeys()
        cc.ClearEvalAutomorphismKeys()
        ReleaseAllContexts()
    except Exception:
        pass
    del cc, keys, enc_l1, enc_l2
    gc.collect()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=str, default=None)
    ap.add_argument("--out", type=str, default="/kaggle/working/exp018b_a3_a8_results.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.bundle_dir:
        bundle_dir = Path(args.bundle_dir)
    else:
        found = glob.glob("/kaggle/input/**/bundle_meta.json", recursive=True)
        assert found, "bundle_meta.json not found!"
        bundle_dir = Path(found[0]).parent

    meta = json.loads((bundle_dir / "bundle_meta.json").read_text())
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    out = {
        "machine": machine_info(),
        "a3_kernelshap_depth30": {},
        "a3_kernelshap_depth24": {},
        "a8_ablation_mimic": {},
        "same_machine_hsic_ref": {},
    }
    print("=== EXP-018B: SINGLE-MACHINE OPENFHE A3 + A6 + A8 ===", flush=True)
    print("Machine:", json.dumps(out["machine"]), flush=True)

    def checkpoint():
        out["elapsed_total_s"] = round(time.time() - t_all, 1)
        out_file.write_text(json.dumps(out, indent=2))

    if args.dry_run:
        out["a3_kernelshap_depth30"]["ecg"] = run_kernelshap_ckks(bundle_dir, meta, "ecg", depth=30, n_queries=1)
        out["a3_kernelshap_depth24"]["ecg"] = run_kernelshap_ckks(bundle_dir, meta, "ecg", depth=24, n_queries=1, measure_keys=True)
        out["a8_ablation_mimic"]["full_4logm"] = run_hsic_variant(bundle_dir, meta, "ecg", variant="full_4logm", n_queries=1)
        out["a8_ablation_mimic"]["unfused_mask"] = run_hsic_variant(bundle_dir, meta, "ecg", variant="unfused_mask", n_queries=1)
        checkpoint()
        return

    # Part 1: A3 Linear KernelSHAP at Depth 30 (n=20 each, all 4 datasets)
    print("\n=== PART 1: A3 LINEAR KERNELSHAP (DEPTH 30, n=20/dataset) ===", flush=True)
    for ds in ["mimic", "ecg", "adult", "heloc"]:
        out["a3_kernelshap_depth30"][ds] = run_kernelshap_ckks(bundle_dir, meta, ds, depth=30, n_queries=20)
        checkpoint()

    # Part 2: A3 Linear KernelSHAP at Depth 24 (n=20 each, all 4 datasets)
    print("\n=== PART 2: A3 LINEAR KERNELSHAP (DEPTH 24, n=20/dataset) ===", flush=True)
    for ds in ["mimic", "ecg", "adult", "heloc"]:
        out["a3_kernelshap_depth24"][ds] = run_kernelshap_ckks(
            bundle_dir, meta, ds, depth=24, n_queries=20, measure_keys=(ds in ["mimic", "ecg"])
        )
        checkpoint()

    # Part 3: A8 Ablation on MIMIC-IV Base (n=5 each) + A6 4*log2(m) check
    print("\n=== PART 3: A8 ABLATION ON MIMIC-IV BASE (n=5 each) + A6 4*log2(m) ===", flush=True)
    for var in ["full_orig", "full_4logm", "unfused_mask", "d8_qff"]:
        out["a8_ablation_mimic"][var] = run_hsic_variant(bundle_dir, meta, "mimic", variant=var, n_queries=5)
        checkpoint()

    # Part 4: Same-machine 5-query Base HSIC reference on ECG, Adult, HELOC
    print("\n=== PART 4: SAME-MACHINE BASE HSIC REF (n=5 on ECG, Adult, HELOC) ===", flush=True)
    out["same_machine_hsic_ref"]["mimic"] = out["a8_ablation_mimic"]["full_orig"]
    for ds in ["ecg", "adult", "heloc"]:
        out["same_machine_hsic_ref"][ds] = run_hsic_variant(bundle_dir, meta, ds, variant="full_orig", n_queries=5)
        checkpoint()

    out["end_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    checkpoint()
    print(f"\n=== ALL DONE IN {out['elapsed_total_s']}s! ===", flush=True)


if __name__ == "__main__":
    main()
