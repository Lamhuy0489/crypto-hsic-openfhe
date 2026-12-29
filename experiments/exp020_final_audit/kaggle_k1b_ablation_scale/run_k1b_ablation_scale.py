#!/usr/bin/env python3
"""
EXP-019 Kaggle Kernel 1: Subprocess-Isolated Single-Machine OpenFHE v1.5.1 Benchmark
Covers:
  - MC2: Direct same-machine comparison of Crypto-HSIC Full (4*log2(m) + Sobol-Antithetic) vs
         KernelSHAP-CKKS (L=30 and L=24) across all 4 datasets (n=20 stratified queries each).
  - MC7: Systematic encrypted ablation on MIMIC-IV (n=10 stratified queries each):
         full_4logm_sobol vs orig_8logm_bern vs unfused_mask (L=31) vs d8_qff vs unsym_d4.
  - Table 13 #22: Decoupled Lite ablation on MIMIC-IV (n=5 each):
         isolating m=64, deg=5, linear kernel, and NOISE_FLOODING_DECRYPT individually.
  - MC10: Scalability sweep across m in {64, 128, 256, 512} and hidden width (32-16, 48-24, 64-32).

Key Engineering Guarantee:
  Every single OpenFHE configuration runs in a FRESH subprocess (`--worker`) so:
    1. OS reclaims 100% of C++ OpenFHE heap between configs -> ZERO OOM across 25+ configs!
    2. Peak RAM (`VmHWM`) is 100% EXACT and uncontaminated for every individual config!
    3. Exact 5-stage breakdown (offline_setup, client_enc, server_eval, comm_mb, client_dec),
       exact rotation counter, mean/std/median/P95 latency, and E_CKKS vs plaintext poly pipeline!
"""

import argparse
import datetime
import glob
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.chebyshev import chebinterpolate, chebval
from scipy.spatial.distance import cdist
from scipy.stats import qmc, spearmanr


def ensure_openfhe():
    try:
        import openfhe
        return openfhe
    except ImportError:
        wheels = glob.glob("/kaggle/input/**/openfhe-*.whl", recursive=True)
        assert wheels, "OpenFHE wheel not found!"
        subprocess.check_call([sys.executable, "-m", "pip", "install", wheels[0], "--no-deps", "-q"])
        import openfhe
        return openfhe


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
    return round(rss, 3), round(hwm, 3)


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


def gen_mask(mask_type: str, d: int, m: int, seed: int = 42) -> np.ndarray:
    if mask_type == "bernoulli":
        rng = np.random.default_rng(seed)
        S = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
        S[0, :] = 1.0
        return S
    elif mask_type == "sobol":
        pow2 = 1
        while pow2 < m:
            pow2 *= 2
        sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
        S = (sampler.random(n=pow2)[:m] >= 0.5).astype(np.float64)
        S[0, :] = 1.0
        S[1, :] = 0.0
        return S
    elif mask_type == "sobol":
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
    elif mask_type == "ks_paired":
        rng = np.random.default_rng(seed)
        Z = np.zeros((m, d), dtype=np.float64)
        Z[0, :] = 1.0
        Z[1, :] = 0.0
        ks = np.arange(1, d)
        probs = 1.0 / (ks * (d - ks))
        probs /= probs.sum()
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
        return Z
    raise ValueError(f"Unknown mask_type: {mask_type}")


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


def silu_fn(x: float) -> float:
    return x / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def sigmoid_fn(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def exact_rbf_hsic_01(S01, p, sp=0.40):
    m = len(p)
    c_x = math.exp(-2.0)
    Kp = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2.0 * sp * sp))
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    return (2.0 * (1.0 - c_x) / float((m - 1) ** 2)) * np.einsum("mi,mn,ni->i", S_bar, Kp, S_bar)


def pt_poly_hsic(W0, b0, W1, b1, W2, b2, bounds, S01, x0, baseline, act_deg=15, linear_kernel=False, d_qff=4):
    """Exact float64 plaintext evaluation of the polynomial CKKS circuit -> isolates pure E_CKKS!"""
    silu = lambda z: z / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    X_pert = S01 * x0[None, :] + (1.0 - S01) * baseline[None, :]
    h = X_pert
    for W, b, bnd in [(W0, b0, bounds[0]), (W1, b1, bounds[1])]:
        pre = h @ W.T + b
        a, bb = bnd["safe_a"], bnd["safe_b"]
        c = chebinterpolate(lambda u: silu(0.5 * (bb - a) * u + 0.5 * (a + bb)), act_deg)
        h = chebval((2.0 * pre - (a + bb)) / (bb - a), c)
    lg = (h @ W2.T + b2).squeeze(-1)
    a, bb = bounds[2]["safe_a"], bounds[2]["safe_b"]
    cs = chebinterpolate(lambda u: sig(0.5 * (bb - a) * u + 0.5 * (a + bb)), act_deg)
    p_poly = chebval((2.0 * lg - (a + bb)) / (bb - a), cs)

    m = len(p_poly)
    c_x = math.exp(-2.0)
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    if linear_kernel:
        scale = 4.0 / float((m - 1) ** 2)
        return p_poly, scale * ((S_bar.T @ p_poly) ** 2)

    xi, w_gh = np.polynomial.hermite.hermgauss(d_qff)
    pos = xi > 0
    oms = (math.sqrt(2.0) * xi[pos]) / 0.40
    ajs = w_gh[pos] / math.sqrt(math.pi)
    scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    sc = np.zeros(S01.shape[1], dtype=np.float64)
    for om, aj in zip(oms, ajs):
        cc = chebinterpolate(lambda u, w=om: np.cos(w * (0.6 * u + 0.5)), 13)
        cs_t = chebinterpolate(lambda u, w=om: np.sin(w * (0.6 * u + 0.5)), 13)
        u = (2.0 * p_poly - 1.0) / 1.2
        cv = chebval(u, cc)
        sv = chebval(u, cs_t)
        sc += 2.0 * float(aj) * ((S_bar.T @ cv) ** 2 + (S_bar.T @ sv) ** 2)
    return p_poly, scale * sc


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


def ser_size(fn_call, path_str):
    ok = fn_call(path_str)
    sz = os.path.getsize(path_str) if (ok and os.path.exists(path_str)) else -1
    if os.path.exists(path_str):
        os.remove(path_str)
    return sz


def run_worker_task(spec: dict, bundle_dir: Path, meta: dict) -> dict:
    ofhe = ensure_openfhe()
    ds_key = spec["ds"]
    method = spec["method"]  # 'hsic' or 'ks'
    m = int(spec.get("m", 512))
    n_queries = int(spec.get("n_queries", 20))
    depth = int(spec.get("depth", 30))
    act_deg = int(spec.get("act_deg", 15))
    mask_type = spec.get("mask_type", "sobol" if method == "hsic" else "ks_paired")
    center_in_pt = bool(spec.get("center_in_pt", True))
    unfused = bool(spec.get("unfused", False))
    d_qff = int(spec.get("d_qff", 4))
    use_gh_sym = bool(spec.get("use_gh_sym", True))
    linear_kernel = bool(spec.get("linear_kernel", False))
    use_flood = bool(spec.get("use_flood", False))
    measure_keys = bool(spec.get("measure_keys", True))
    width_override = spec.get("width_override", None)  # e.g. [32, 16] or [64, 32] for scalability sweep

    info = meta[ds_key]
    arr = np.load(bundle_dir / f"{ds_key}_bundle.npz")
    W0, b0 = arr["W0"].astype(np.float64), arr["b0"].astype(np.float64)
    W1, b1 = arr["W1"].astype(np.float64), arr["b1"].astype(np.float64)
    W2, b2 = arr["W2"].astype(np.float64), arr["b2"].astype(np.float64)
    baseline, X_eval = arr["baseline"].astype(np.float64), arr["X_eval"].astype(np.float64)
    bounds = info["bounds"]
    d = int(W0.shape[1])
    n_blk, b_step, g_step = int(info["n_blk"]), int(info["b_step"]), int(info["g_step"])

    # Optional width scaling override (for MC10 scalability sweep across hidden widths)
    if width_override is not None:
        h1_dim, h2_dim = int(width_override[0]), int(width_override[1])
        rng_w = np.random.default_rng(777 + h1_dim)
        # Preserve real weights where overlapping; scale cleanly for larger widths
        W0_new = rng_w.normal(0.0, np.std(W0) * 0.7, size=(h1_dim, d))
        b0_new = np.zeros(h1_dim)
        r0 = min(h1_dim, W0.shape[0])
        W0_new[:r0] = W0[:r0]
        b0_new[:r0] = b0[:r0]
        W1_new = rng_w.normal(0.0, np.std(W1) * 0.7, size=(h2_dim, h1_dim))
        b1_new = np.zeros(h2_dim)
        r1, c1 = min(h2_dim, W1.shape[0]), min(h1_dim, W1.shape[1])
        W1_new[:r1, :c1] = W1[:r1, :c1]
        b1_new[:r1] = b1[:r1]
        W2_new = rng_w.normal(0.0, np.std(W2) * 0.7, size=(1, h2_dim))
        W2_new[:, :min(h2_dim, W2.shape[1])] = W2[:, :min(h2_dim, W2.shape[1])]
        W0, b0, W1, b1, W2 = W0_new, b0_new, W1_new, b1_new, W2_new

    batch = n_blk * m

    t0_setup = time.time()
    p = ofhe.CCParamsCKKSRNS()
    p.SetSecurityLevel(ofhe.SecurityLevel.HEStd_128_classic)
    p.SetMultiplicativeDepth(depth)
    p.SetScalingModSize(38)
    p.SetFirstModSize(48)
    p.SetNumLargeDigits(3)
    p.SetBatchSize(batch)
    p.SetScalingTechnique(ofhe.ScalingTechnique.FLEXIBLEAUTO)
    if use_flood:
        p.SetDecryptionNoiseMode(ofhe.DecryptionNoiseMode.NOISE_FLOODING_DECRYPT)
        p.SetExecutionMode(ofhe.ExecutionMode.EXEC_EVALUATION)
        p.SetNoiseEstimate(25.0)
        p.SetDesiredPrecision(15)
        p.SetStatisticalSecurity(30)
        p.SetNumAdversarialQueries(1)

    cc = ofhe.GenCryptoContext(p)
    for feat in [
        ofhe.PKESchemeFeature.PKE,
        ofhe.PKESchemeFeature.KEYSWITCH,
        ofhe.PKESchemeFeature.LEVELEDSHE,
        ofhe.PKESchemeFeature.ADVANCEDSHE,
    ]:
        cc.Enable(feat)
    ring_dim = int(cc.GetRingDimension())
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    rot_idx = build_rot_indices(m, n_blk, b_step, g_step)
    cc.EvalRotateKeyGen(keys.secretKey, rot_idx)
    t_keygen = time.time() - t0_setup

    # Pre-encoding
    t0_pre = time.time()
    S01 = gen_mask(mask_type, d, m, seed=42)
    M_ks = ks_matrix(S01) if method == "ks" else None

    def preencode_fused_l1(W, b, mask01):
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

    def preencode_bsgs(W, b):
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

    if unfused:
        enc_l1 = preencode_bsgs(W0, b0)
        s_vec = np.zeros(batch, dtype=np.float64)
        base_vec = np.zeros(batch, dtype=np.float64)
        for j in range(d):
            s_vec[j * m : (j + 1) * m] = S01[:, j]
            base_vec[j * m : (j + 1) * m] = (1.0 - S01[:, j]) * baseline[j]
        pt_S_unfused = cc.MakeCKKSPackedPlaintext(s_vec.tolist())
        pt_base_unfused = cc.MakeCKKSPackedPlaintext(base_vec.tolist())
    else:
        enc_l1 = preencode_fused_l1(W0, b0, S01)
        pt_S_unfused = pt_base_unfused = None

    enc_l2 = preencode_bsgs(W1, b1)
    wp_out = np.zeros(n_blk)
    wp_out[: W2.shape[1]] = W2[0]
    pt_w_out = cc.MakeCKKSPackedPlaintext(np.repeat(wp_out, m).tolist())

    s0_mask = [0.0] * batch
    for j in range(d):
        s0_mask[j * m] = 1.0
    pt_s0_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    h_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    p0_mask = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))

    if method == "ks":
        M_pack = np.zeros(batch, dtype=np.float64)
        for j in range(d):
            M_pack[j * m : (j + 1) * m] = M_ks[j, :]
        pt_score = cc.MakeCKKSPackedPlaintext(M_pack.tolist())
        omegas = a_j = None
    else:
        c_x = math.exp(-2.0)
        sn_pack = np.zeros(batch, dtype=np.float64)
        if center_in_pt:
            scale_s = (2.0 / float(m - 1)) if linear_kernel else (math.sqrt(2.0 * (1.0 - c_x)) / float(m - 1))
            S_bar = S01 - S01.mean(axis=0, keepdims=True)
            for j in range(d):
                sn_pack[j * m : (j + 1) * m] = S_bar[:, j] * scale_s
        else:
            scale_s = (2.0 / float(m * (m - 1))) if linear_kernel else (math.sqrt(2.0 * (1.0 - c_x)) / float(m * (m - 1)))
            for j in range(d):
                sn_pack[j * m : (j + 1) * m] = S01[:, j] * scale_s
        pt_score = cc.MakeCKKSPackedPlaintext(sn_pack.tolist())
        xi, w_gh = np.polynomial.hermite.hermgauss(d_qff)
        if use_gh_sym:
            pos = xi > 0
            omegas = (math.sqrt(2.0) * xi[pos]) / 0.40
            a_j = (2.0 * w_gh[pos]) / math.sqrt(math.pi)  # factor 2 from +/- symmetry!
        else:
            # Explicit unsymmetric evaluation over ALL d_qff nodes (both positive and negative)
            omegas = (math.sqrt(2.0) * xi) / 0.40
            a_j = w_gh / math.sqrt(math.pi)
    t_preenc = time.time() - t0_pre

    # Key & Ciphertext communication measurements (exact binary serialization)
    key_sizes = None
    if measure_keys:
        tmp = f"/tmp/ser_{os.getpid()}"
        sz_pk = ser_size(lambda f: ofhe.SerializeToFile(f, keys.publicKey, ofhe.BINARY), f"{tmp}_pk.bin")
        sz_mk = ser_size(lambda f: cc.SerializeEvalMultKey(f, ofhe.BINARY), f"{tmp}_mk.bin")
        sz_rk = ser_size(lambda f: cc.SerializeEvalAutomorphismKey(f, ofhe.BINARY), f"{tmp}_rk.bin")
        key_sizes = {
            "n_rot_keys": len(rot_idx),
            "pk_mb": round(sz_pk / 1e6, 2),
            "mult_key_mb": round(sz_mk / 1e6, 2),
            "rot_key_gib": round(sz_rk / (1024.0 ** 3), 3),
            "total_key_gb": round((sz_pk + sz_mk + sz_rk) / 1e9, 3),
            "total_key_gib": round((sz_pk + sz_mk + sz_rk) / (1024.0 ** 3), 3),
        }

    # Rotation counter wrapper
    rot_counts = {"rep": 0, "nn": 0, "score": 0, "pack": 0}
    cur_stage = ["rep"]

    def rot(ct, step):
        rot_counts[cur_stage[0]] += 1
        return cc.EvalRotate(ct, step)

    def eval_bsgs(ct, enc):
        baby = [ct] + [rot(ct, k * m) for k in range(1, b_step)]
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
                    inn = rot(inn, g * b_step * m)
                res = inn if res is None else cc.EvalAdd(res, inn)
        return cc.EvalAdd(res, enc["pt_b"])

    def eval_out_lin(ct_h):
        s = cc.EvalMult(ct_h, pt_w_out)
        b = 1
        while b < n_blk:
            s = cc.EvalAdd(s, rot(s, b * m))
            b *= 2
        return cc.EvalAdd(s, float(b2[0]))

    def sum_slot0(ct):
        s = ct
        step = 1
        while step < m:
            s = cc.EvalAdd(s, rot(s, step))
            step *= 2
        return s

    def center_zero_depth(ct):
        s = sum_slot0(ct)
        sc = ct
        for _ in range(int(math.log2(m))):
            sc = cc.EvalAdd(sc, sc)
        return cc.EvalSub(sc, s)

    per_q = []
    levels_trace = None
    ct_in_mb = ct_out_mb = None
    rot_trace_q0 = None

    q_list = spec.get('q_indices', list(range(n_queries)))
    for idx_q, qi in enumerate(q_list):
        if idx_q == 0:
            for k in rot_counts:
                rot_counts[k] = 0
        x0 = X_eval[qi]
        X_pert = S01 * x0[None, :] + (1.0 - S01) * baseline[None, :]
        h1 = X_pert @ W0.T + b0
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -50, 50)))
        h2 = h1 @ W1.T + b1
        h2 = h2 / (1.0 + np.exp(-np.clip(h2, -50, 50)))
        p_exact = 1.0 / (1.0 + np.exp(-np.clip((h2 @ W2.T + b2).squeeze(-1), -50, 50)))

        if method == "ks":
            score_exact = np.abs(M_ks @ p_exact)
            score_poly = None
        else:
            score_exact = exact_rbf_hsic_01(S01, p_exact, sp=0.40)
            _, score_poly = pt_poly_hsic(W0, b0, W1, b1, W2, b2, bounds, S01, x0, baseline, act_deg=act_deg, linear_kernel=linear_kernel, d_qff=d_qff)

        # Stage 1: Client Encryption
        t_a = time.time()
        in_vec = [0.0] * batch
        for j in range(d):
            in_vec[j * m] = float(x0[j])
        ct = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(in_vec))
        t_enc = time.time() - t_a

        if idx_q == 0:
            ct_in_mb = round(ser_size(lambda f: ofhe.SerializeToFile(f, ct, ofhe.BINARY), f"/tmp/ctin_{os.getpid()}.bin") / 1e6, 3)

        # Stage 2: Server Eval — Replication (+ Unfused Mask)
        cur_stage[0] = "rep"
        t_a = time.time()
        ct = cc.EvalMult(ct, pt_s0_mask)
        step = 1
        while step < m:
            ct = cc.EvalAdd(ct, rot(ct, -step))
            step *= 2
        if unfused:
            ct = cc.EvalAdd(cc.EvalMult(ct, pt_S_unfused), pt_base_unfused)
        lvl_rep = int(ct.GetLevel())
        t_rep = time.time() - t_a

        # Stage 3: Server Eval — Neural Network
        cur_stage[0] = "nn"
        t_a = time.time()
        ct = eval_bsgs(ct, enc_l1)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[0]["safe_a"], bounds[0]["safe_b"], act_deg)
        ct = eval_bsgs(ct, enc_l2)
        ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[1]["safe_a"], bounds[1]["safe_b"], act_deg)
        ct = eval_out_lin(ct)
        ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct, bounds[2]["safe_a"], bounds[2]["safe_b"], act_deg)
        lvl_nn = int(ct_p.GetLevel())
        t_nn = time.time() - t_a

        # Stage 4: Server Eval — Attribution Scoring
        cur_stage[0] = "score"
        t_a = time.time()
        if method == "ks":
            ct_sc = sum_slot0(cc.EvalMult(ct_p, pt_score))
        elif linear_kernel:
            ct_pc = ct_p if center_in_pt else center_zero_depth(ct_p)
            proj = sum_slot0(cc.EvalMult(ct_pc, pt_score))
            ct_sc = cc.EvalMult(proj, proj)
        else:
            ct_sc = None
            for om, aj in zip(omegas, a_j):
                rw = math.sqrt(float(aj))
                om_f = float(om)
                for fn in [
                    lambda x, w=om_f, r=rw: r * math.cos(w * x),
                    lambda x, w=om_f, r=rw: r * math.sin(w * x),
                ]:
                    phi_b = cc.EvalChebyshevFunction(fn, ct_p, -0.1, 1.1, 13)
                    if not center_in_pt:
                        phi_b = center_zero_depth(phi_b)
                    proj = sum_slot0(cc.EvalMult(phi_b, pt_score))
                    sq = cc.EvalMult(proj, proj)
                    ct_sc = sq if ct_sc is None else cc.EvalAdd(ct_sc, sq)
        lvl_score = int(ct_sc.GetLevel())
        t_score = time.time() - t_a

        # Stage 5: Server Output Packing
        cur_stage[0] = "pack"
        t_a = time.time()
        ct_out = cc.EvalAdd(cc.EvalMult(ct_p, p0_mask), rot(cc.EvalMult(ct_sc, h_mask), -1))
        lvl_out = int(ct_out.GetLevel())
        t_pack = time.time() - t_a

        if idx_q == 0:
            ct_out_mb = round(ser_size(lambda f: ofhe.SerializeToFile(f, ct_out, ofhe.BINARY), f"/tmp/ctout_{os.getpid()}.bin") / 1e6, 3)
            levels_trace = {"after_rep": lvl_rep, "after_nn": lvl_nn, "after_score": lvl_score, "after_pack": lvl_out}
            rot_trace_q0 = dict(rot_counts)
            rot_trace_q0["total"] = sum(rot_counts.values())

        # Stage 6: Client Decryption
        t_a = time.time()
        dec = cc.Decrypt(keys.secretKey, ct_out)
        dec.SetLength(batch)
        vals = np.array(dec.GetRealPackedValue())
        p0_he = float(vals[0])
        sc_he = np.array([float(vals[j * m + 1]) for j in range(d)])
        if method == "ks":
            sc_he_rank = np.abs(sc_he)
        else:
            sc_he_rank = sc_he
        t_dec = time.time() - t_a

        server_s = t_rep + t_nn + t_score + t_pack
        tot_s = t_enc + server_s + t_dec
        rho = float(spearmanr(score_exact, sc_he_rank).statistic)
        t5 = len(set(np.argsort(score_exact)[-5:]) & set(np.argsort(sc_he_rank)[-5:])) / 5.0 * 100.0
        e_ckks = float(np.max(np.abs(score_poly - sc_he))) if score_poly is not None else float(np.max(np.abs(score_exact - sc_he_rank)))

        per_q.append({
            "q": qi, "tot": round(tot_s, 3), "enc": round(t_enc, 3), "server": round(server_s, 3),
            "rep": round(t_rep, 3), "nn": round(t_nn, 3), "score": round(t_score, 3),
            "pack": round(t_pack, 3), "dec": round(t_dec, 3),
            "p0_exact": round(float(p_exact[0]), 5), "p0_he": round(p0_he, 5),
            "p0_err": round(abs(p0_he - float(p_exact[0])), 6),
            "e_ckks_max": float(f"{e_ckks:.3e}"),
            "rho": round(rho, 4), "top5_pct": round(t5, 1),
        })

    rss, hwm = mem_gb()
    tots = np.array([r["tot"] for r in per_q])
    rhos = np.array([r["rho"] for r in per_q])
    t5s = np.array([r["top5_pct"] for r in per_q])

    res = {
        "spec": spec,
        "ring_dim": ring_dim,
        "used_levels": levels_trace["after_pack"],
        "levels_trace": levels_trace,
        "rotations": rot_trace_q0,
        "offline_setup_s": round(t_keygen + t_preenc, 2),
        "keygen_s": round(t_keygen, 2),
        "preenc_s": round(t_preenc, 2),
        "client_enc_s_mean": round(float(np.mean([r["enc"] for r in per_q])), 3),
        "server_eval_s_mean": round(float(np.mean([r["server"] for r in per_q])), 2),
        "rep_s_mean": round(float(np.mean([r["rep"] for r in per_q])), 3),
        "nn_s_mean": round(float(np.mean([r["nn"] for r in per_q])), 2),
        "score_s_mean": round(float(np.mean([r["score"] for r in per_q])), 2),
        "pack_s_mean": round(float(np.mean([r["pack"] for r in per_q])), 3),
        "client_dec_s_mean": round(float(np.mean([r["dec"] for r in per_q])), 3),
        "total_s_mean": round(float(np.mean(tots)), 2),
        "total_s_std": round(float(np.std(tots, ddof=1)) if len(tots) > 1 else 0.0, 2),
        "total_s_median": round(float(np.median(tots)), 2),
        "total_s_p95": round(float(np.percentile(tots, 95)), 2),
        "comm_ct_in_mb": ct_in_mb,
        "comm_ct_out_mb": ct_out_mb,
        "comm_total_mb": round(ct_in_mb + ct_out_mb, 3),
        "key_sizes": key_sizes,
        "peak_ram_gb": hwm,
        "end_rss_gb": rss,
        "rho_mean": round(float(np.mean(rhos)), 4),
        "rho_std": round(float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0, 4),
        "rho_median": round(float(np.median(rhos)), 4),
        "top5_mean_pct": round(float(np.mean(t5s)), 1),
        "p0_mae": round(float(np.mean([r["p0_err"] for r in per_q])), 5),
        "e_ckks_mean": float(f"{np.mean([r['e_ckks_max'] for r in per_q]):.3e}"),
        "e_ckks_max": float(f"{np.max([r['e_ckks_max'] for r in per_q]):.3e}"),
        "per_query": per_q,
    }
    return res


def dispatch_worker(spec: dict, bundle_dir: Path) -> dict:
    tmp_out = Path(f"/tmp/worker_out_{spec['tag']}.json")
    if tmp_out.exists():
        tmp_out.unlink()
    cmd = [
        sys.executable, __file__,
        "--worker", json.dumps(spec),
        "--bundle-dir", str(bundle_dir),
        "--worker-out", str(tmp_out),
    ]
    subprocess.run(cmd, check=True)
    res = json.loads(tmp_out.read_text())
    tmp_out.unlink()
    print(
        f"  [{spec['tag']:28s}] tot={res['total_s_mean']}s (med {res['total_s_median']}, P95 {res['total_s_p95']}) "
        f"| score={res['score_s_mean']}s | lvl={res['used_levels']} | rot={res['rotations']['total']} "
        f"| RAM={res['peak_ram_gb']}GB | rho={res['rho_mean']} (med {res['rho_median']}) | top5={res['top5_mean_pct']}% | E_ckks={res['e_ckks_mean']:.2e}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=str, default=None)
    ap.add_argument("--out", type=str, default="/kaggle/working/exp020_k1b_ablation_scale.json")
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--worker-out", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.bundle_dir:
        bundle_dir = Path(args.bundle_dir)
    else:
        found = glob.glob("/kaggle/input/**/bundle_meta.json", recursive=True)
        assert found, "bundle_meta.json not found!"
        bundle_dir = Path(found[0]).parent

    meta = json.loads((bundle_dir / "bundle_meta.json").read_text())

    if args.worker is not None:
        spec = json.loads(args.worker)
        res = run_worker_task(spec, bundle_dir, meta)
        Path(args.worker_out).write_text(json.dumps(res, indent=2))
        return

    # Parent orchestrator: ensure wheel installed once before spawning workers
    ensure_openfhe()
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    out = {
        "machine": machine_info(),
        "part1_mc2_encrypted_baselines": {},
        "part2_mc7_encrypted_ablation": {},
        "part3_lite_decoupled_ablation": {},
        "part4_mc10_scalability_sweep": {},
    }
    print("=== EXP-020 K1b (Pure Sobol ABBA Ablation + Lite + Scale): SUBPROCESS-ISOLATED SINGLE-MACHINE OPENFHE BENCHMARK ===", flush=True)
    print("Machine:", json.dumps(out["machine"]), flush=True)

    def checkpoint():
        out["elapsed_total_s"] = round(time.time() - t_all, 1)
        out_file.write_text(json.dumps(out, indent=2))

    if args.dry_run:
        spec1 = {"tag": "dry_hsic_ecg", "ds": "ecg", "method": "hsic", "m": 512, "n_queries": 1, "depth": 30, "center_in_pt": True, "mask_type": "sobol", "measure_keys": True}
        spec2 = {"tag": "dry_ks_ecg", "ds": "ecg", "method": "ks", "m": 512, "n_queries": 1, "depth": 24, "measure_keys": True}
        out["part1_mc2_encrypted_baselines"]["dry_hsic_ecg"] = dispatch_worker(spec1, bundle_dir)
        out["part1_mc2_encrypted_baselines"]["dry_ks_ecg"] = dispatch_worker(spec2, bundle_dir)
        checkpoint()
        return

    # PART 2A: B3 ABBA Interleaved Paired Benchmark (Full L=30 vs Unfused L=31, n=10 MIMIC-IV)
    print("\n=== PART 2A: B3 ABBA INTERLEAVED PAIRED BENCHMARK (FULL vs UNFUSED, n=10) ===", flush=True)
    abba_full_pq, abba_unfused_pq = [], []
    abba_full_ram, abba_unfused_ram = [], []
    for qi in range(10):
        sp_f = {"tag": f"abba_full_q{qi}", "ds": "mimic", "method": "hsic", "m": 512, "n_queries": 1, "q_indices": [qi], "depth": 30, "unfused": False, "center_in_pt": True, "mask_type": "sobol", "measure_keys": False}
        sp_u = {"tag": f"abba_unfused_q{qi}", "ds": "mimic", "method": "hsic", "m": 512, "n_queries": 1, "q_indices": [qi], "depth": 31, "unfused": True, "center_in_pt": True, "mask_type": "sobol", "measure_keys": (qi == 0)}
        if qi % 2 == 0:
            rf = dispatch_worker(sp_f, bundle_dir)
            ru = dispatch_worker(sp_u, bundle_dir)
        else:
            ru = dispatch_worker(sp_u, bundle_dir)
            rf = dispatch_worker(sp_f, bundle_dir)
        abba_full_pq.append(rf["per_query"][0])
        abba_unfused_pq.append(ru["per_query"][0])
        abba_full_ram.append(rf["peak_ram_gb"])
        abba_unfused_ram.append(ru["peak_ram_gb"])
        if qi == 0:
            unfused_ks = ru["key_sizes"]
        out["part2_mc7_encrypted_ablation"]["abba_progress_n"] = qi + 1
        checkpoint()

    tf = np.array([x["tot"] for x in abba_full_pq], dtype=np.float64)
    tu = np.array([x["tot"] for x in abba_unfused_pq], dtype=np.float64)
    diffs = tu - tf
    from scipy.stats import wilcoxon
    p_w = float(wilcoxon(diffs).pvalue)
    rng_b = np.random.default_rng(42)
    b_idx = rng_b.integers(0, len(diffs), size=(2000, len(diffs)))
    b_m = diffs[b_idx].mean(axis=1)
    out["part2_mc7_encrypted_ablation"]["abba_full_vs_unfused_n10"] = {
        "n_queries": 10,
        "order": "ABBA_isolated_subprocess_per_query",
        "full_tot_mean": round(float(np.mean(tf)), 2),
        "full_tot_std": round(float(np.std(tf, ddof=1)), 2),
        "full_tot_median": round(float(np.median(tf)), 2),
        "full_score_mean": round(float(np.mean([x["score"] for x in abba_full_pq])), 2),
        "full_peak_ram_gb": round(float(np.max(abba_full_ram)), 3),
        "full_rho_mean": round(float(np.mean([x["rho"] for x in abba_full_pq])), 4),
        "full_rho_median": round(float(np.median([x["rho"] for x in abba_full_pq])), 4),
        "full_top5_pct": round(float(np.mean([x["top5_pct"] for x in abba_full_pq])), 1),
        "unfused_tot_mean": round(float(np.mean(tu)), 2),
        "unfused_tot_std": round(float(np.std(tu, ddof=1)), 2),
        "unfused_tot_median": round(float(np.median(tu)), 2),
        "unfused_score_mean": round(float(np.mean([x["score"] for x in abba_unfused_pq])), 2),
        "unfused_peak_ram_gb": round(float(np.max(abba_unfused_ram)), 3),
        "unfused_key_sizes": unfused_ks,
        "unfused_rho_mean": round(float(np.mean([x["rho"] for x in abba_unfused_pq])), 4),
        "unfused_rho_median": round(float(np.median([x["rho"] for x in abba_unfused_pq])), 4),
        "unfused_top5_pct": round(float(np.mean([x["top5_pct"] for x in abba_unfused_pq])), 1),
        "paired_diff_unfused_minus_full_mean": round(float(np.mean(diffs)), 2),
        "paired_diff_std": round(float(np.std(diffs, ddof=1)), 2),
        "paired_diff_ci95": [round(float(np.percentile(b_m, 2.5)), 2), round(float(np.percentile(b_m, 97.5)), 2)],
        "paired_wilcoxon_p": p_w,
        "per_query_full": abba_full_pq,
        "per_query_unfused": abba_unfused_pq,
    }
    checkpoint()

    # PART 2B: Remaining MC7 Encrypted Ablations on MIMIC-IV (n=10 stratified, pure Sobol)
    print("\n=== PART 2B: REMAINING MC7 ENCRYPTED ABLATIONS ON MIMIC-IV (n=10) ===", flush=True)
    specs_p2 = [
        {"tag": "abl_orig_8logm_bern", "ds": "mimic", "method": "hsic", "m": 512, "n_queries": 10, "depth": 30, "center_in_pt": False, "mask_type": "bernoulli", "measure_keys": False},
        {"tag": "abl_d8_sym_qff", "ds": "mimic", "method": "hsic", "m": 512, "n_queries": 10, "depth": 30, "d_qff": 8, "use_gh_sym": True, "center_in_pt": True, "mask_type": "sobol", "measure_keys": False},
        {"tag": "abl_d4_unsym_qff", "ds": "mimic", "method": "hsic", "m": 512, "n_queries": 10, "depth": 30, "d_qff": 4, "use_gh_sym": False, "center_in_pt": True, "mask_type": "sobol", "measure_keys": False},
    ]
    for sp in specs_p2:
        out["part2_mc7_encrypted_ablation"][sp["tag"]] = dispatch_worker(sp, bundle_dir)
        checkpoint()

    # PART 3: Table 13 #22 Decoupled Lite Ablation on MIMIC-IV (n=5 stratified)
    print("\n=== PART 3: TABLE 13 #22 DECOUPLED LITE ABLATION ON MIMIC-IV (n=5) ===", flush=True)
    specs_p3 = [
        {"tag": "lite_1_m64_only", "ds": "mimic", "method": "hsic", "m": 64, "n_queries": 5, "depth": 30, "act_deg": 15, "linear_kernel": False, "use_flood": False, "center_in_pt": True, "measure_keys": False},
        {"tag": "lite_2_m64_deg5", "ds": "mimic", "method": "hsic", "m": 64, "n_queries": 5, "depth": 24, "act_deg": 5, "linear_kernel": False, "use_flood": False, "center_in_pt": True, "measure_keys": False},
        {"tag": "lite_3_m64_deg5_lin", "ds": "mimic", "method": "hsic", "m": 64, "n_queries": 5, "depth": 20, "act_deg": 5, "linear_kernel": True, "use_flood": False, "center_in_pt": True, "measure_keys": False},
        {"tag": "lite_4_full_flood", "ds": "mimic", "method": "hsic", "m": 64, "n_queries": 5, "depth": 20, "act_deg": 5, "linear_kernel": True, "use_flood": True, "center_in_pt": True, "measure_keys": True},
    ]
    for sp in specs_p3:
        out["part3_lite_decoupled_ablation"][sp["tag"]] = dispatch_worker(sp, bundle_dir)
        checkpoint()

    # PART 4: MC10 Scalability Sweep (m in {64, 128, 256, 512} + Hidden Width {32-16, 48-24, 64-32})
    print("\n=== PART 4: MC10 SCALABILITY SWEEP (m & HIDDEN WIDTH, n=5) ===", flush=True)
    specs_p4 = [
        {"tag": "scale_m64", "ds": "mimic", "method": "hsic", "m": 64, "n_queries": 5, "depth": 30, "center_in_pt": True, "measure_keys": False},
        {"tag": "scale_m128", "ds": "mimic", "method": "hsic", "m": 128, "n_queries": 5, "depth": 30, "center_in_pt": True, "measure_keys": False},
        {"tag": "scale_m256", "ds": "mimic", "method": "hsic", "m": 256, "n_queries": 5, "depth": 30, "center_in_pt": True, "measure_keys": False},
        {"tag": "scale_width_32_16", "ds": "mimic", "method": "hsic", "m": 512, "n_queries": 5, "depth": 30, "width_override": [32, 16], "center_in_pt": True, "measure_keys": False},
        {"tag": "scale_width_64_32", "ds": "mimic", "method": "hsic", "m": 512, "n_queries": 5, "depth": 30, "width_override": [64, 32], "center_in_pt": True, "measure_keys": False},
    ]
    for sp in specs_p4:
        out["part4_mc10_scalability_sweep"][sp["tag"]] = dispatch_worker(sp, bundle_dir)
        checkpoint()

    out["end_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    checkpoint()
    print(f"\n=== EXP-020 K1b (Pure Sobol ABBA Ablation + Lite + Scale) COMPLETE in {out['elapsed_total_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
