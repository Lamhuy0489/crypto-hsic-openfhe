#!/usr/bin/env python3
"""
EXP-016K2 (Kaggle 4-Core Intel Xeon 2.20 GHz, 31.3 GB RAM):
Live OpenFHE v1.5.1 (128-bit CKKS, ALL d features masked, unified {0,1} mask S, sigma_x=0.5):
  1. UCI Adult (d=41, N_BLK=64): Base (m=512, n=20) + Lite (m=64, n=5)
  2. FICO HELOC (d=23, N_BLK=32): Base (m=512, n=20) + Lite (m=64, n=5)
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
OUT_FILE = Path("/kaggle/working/exp016k2_base_lite_tabular.json")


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


def run_eval(tag, meta, arrs, m, n_queries, lite=False):
    n_blk, b_step, g_step = meta["n_blk"], meta["b_step"], meta["g_step"]
    fnames = meta["feature_names"]
    bounds = meta["bounds"]
    d = len(fnames)
    batch = n_blk * m
    W0, b0, W1, b1, W2, b2 = arrs["W0"], arrs["b0"], arrs["W1"], arrs["b1"], arrs["W2"], arrs["b2"]
    baseline, X_eval = arrs["baseline"], arrs["X_eval"]

    total_depth = 20 if lite else 30
    act_deg = 5 if lite else 15

    t0 = time.time()
    p = CCParamsCKKSRNS()
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    p.SetMultiplicativeDepth(total_depth)
    p.SetScalingModSize(38)
    p.SetFirstModSize(48)
    p.SetNumLargeDigits(3)
    p.SetBatchSize(batch)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
    if lite:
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
    scale_s = math.sqrt(2.0 * (1.0 - c_x)) / float(m * (m - 1)) if not lite else (2.0 / float(m * (m - 1)))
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
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[0]["safe_a"], bounds[0]["safe_b"], act_deg)
        ct = eval_bsgs(cc, ct, enc_l2, m, b_step, g_step)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[1]["safe_a"], bounds[1]["safe_b"], act_deg)
        ct = eval_out_lin(cc, ct, W2, float(b2[0]), m, n_blk)
        ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct, bounds[2]["safe_a"], bounds[2]["safe_b"], act_deg)
        t_nn = time.time() - t_a

        t_a = time.time()
        if lite:
            ct_pc = center_zero_depth(cc, ct_p, m)
            proj = sum_slot0(cc, cc.EvalMult(ct_pc, pt_s_norm), m)
            ct_hsic = cc.EvalMult(proj, proj)
        else:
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
        "tag": tag, "dataset": meta["name"], "m": m, "n": n_queries, "lite": lite,
        "ring_dim": int(ring_dim), "total_depth": total_depth, "all_features_masked": True,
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


def main():
    meta_all = json.loads(META_PATH.read_text())
    out = {"kernel": "exp016k2_base_lite_tabular", "runs": {}}

    for key, label in [("adult", "Adult"), ("heloc", "HELOC")]:
        mt = meta_all[key]
        ar = dict(np.load(BUNDLE_DIR / f"{key}_bundle.npz"))
        out["runs"][f"{key}_base_m512_n20"] = run_eval(f"{label}_Base", mt, ar, m=512, n_queries=20, lite=False)
        OUT_FILE.write_text(json.dumps(out, indent=2))
        out["runs"][f"{key}_lite_m64_n5"] = run_eval(f"{label}_Lite", mt, ar, m=64, n_queries=5, lite=True)
        OUT_FILE.write_text(json.dumps(out, indent=2))
    print("=== EXP-016K2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
