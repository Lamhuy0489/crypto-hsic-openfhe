#!/usr/bin/env python3
"""
EXP-019 Kaggle Kernel 2: Subprocess-Isolated Single-Machine OpenFHE v1.5.1 Scale & Protected Configs
Covers:
  - MC10 (Expanded Base): n=50 quintile-stratified queries on ALL 4 datasets (MIMIC-IV, ECG, Adult, HELOC)
         using Sobol-Antithetic mask + 4*log2(m) plaintext-centered S_bar (L=30, m=512).
         Reports mean, std, median, P95 latency, exact peak RAM (VmHWM), 5-stage breakdown,
         quintile-stratified Spearman rho, E_CKKS, and full HSIC vectors for multi-case study!
  - MC10 (Expanded Flood): n=20 quintile-stratified queries on MIMIC-IV and UCI Adult (NOISE_FLOODING_DECRYPT, N=131072).
  - MC10 (Expanded Deep): n=20 quintile-stratified queries on MIMIC-IV 4-hidden-layer MLP (SPARSE_ENCAPSULATED bootstrapping).
  - Table 13 #23 (Feasibility Deep+Flood): n=5 quintile-stratified queries (1 per quintile) on MIMIC-IV -> Appendix A!

Every config runs in a fresh subprocess (`--worker`) -> ZERO OOM, 100% uncontaminated VmHWM Peak RAM!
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


def gen_sobol_antithetic(d: int, m: int, seed: int = 42) -> np.ndarray:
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


def pt_poly_hsic_2l(W0, b0, W1, b1, W2, b2, bounds, S01, x0, baseline):
    silu = lambda z: z / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    h = S01 * x0[None, :] + (1.0 - S01) * baseline[None, :]
    for W, b, bnd in [(W0, b0, bounds[0]), (W1, b1, bounds[1])]:
        pre = h @ W.T + b
        a, bb = bnd["safe_a"], bnd["safe_b"]
        c = chebinterpolate(lambda u: silu(0.5 * (bb - a) * u + 0.5 * (a + bb)), 15)
        h = chebval((2.0 * pre - (a + bb)) / (bb - a), c)
    lg = (h @ W2.T + b2).squeeze(-1)
    a, bb = bounds[2]["safe_a"], bounds[2]["safe_b"]
    cs = chebinterpolate(lambda u: sig(0.5 * (bb - a) * u + 0.5 * (a + bb)), 15)
    p_poly = chebval((2.0 * lg - (a + bb)) / (bb - a), cs)

    m = len(p_poly)
    c_x = math.exp(-2.0)
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    xi, w_gh = np.polynomial.hermite.hermgauss(4)
    pos = xi > 0
    oms = (math.sqrt(2.0) * xi[pos]) / 0.40
    ajs = w_gh[pos] / math.sqrt(math.pi)
    scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    sc = np.zeros(S01.shape[1], dtype=np.float64)
    for om, aj in zip(oms, ajs):
        cc = chebinterpolate(lambda u, w=om: np.cos(w * (0.6 * u + 0.5)), 13)
        cs_t = chebinterpolate(lambda u, w=om: np.sin(w * (0.6 * u + 0.5)), 13)
        u = (2.0 * p_poly - 1.0) / 1.2
        sc += 2.0 * float(aj) * ((S_bar.T @ chebval(u, cc)) ** 2 + (S_bar.T @ chebval(u, cs_t)) ** 2)
    return sc * scale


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
    mode = spec["mode"]  # 'base', 'flood', 'deep', 'deep_flood'
    ds_key = spec["ds"]
    m = int(spec.get("m", 512))
    n_queries = int(spec.get("n_queries", 20))
    save_cases = bool(spec.get("save_cases", False))
    measure_keys = bool(spec.get("measure_keys", True))

    info = meta[ds_key]
    arr = np.load(bundle_dir / f"{ds_key}_bundle.npz")
    baseline, X_eval, y_eval = arr["baseline"].astype(np.float64), arr["X_eval"].astype(np.float64), arr["y_eval"]
    n_blk, b_step, g_step = int(info["n_blk"]), int(info["b_step"]), int(info["g_step"])
    batch = n_blk * m
    is_deep = mode in ("deep", "deep_flood")
    use_flood = mode in ("flood", "deep_flood")

    t0_setup = time.time()
    p = ofhe.CCParamsCKKSRNS()
    p.SetSecurityLevel(ofhe.SecurityLevel.HEStd_128_classic)
    if is_deep:
        level_budget = [3, 3]
        p.SetSecretKeyDist(ofhe.SecretKeyDist.SPARSE_ENCAPSULATED)
        p.SetMultiplicativeDepth(27)
        p.SetScalingModSize(44)
        p.SetFirstModSize(52)
        p.SetNumLargeDigits(2 if use_flood else 3)
    else:
        p.SetMultiplicativeDepth(30)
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
    feats = [
        ofhe.PKESchemeFeature.PKE,
        ofhe.PKESchemeFeature.KEYSWITCH,
        ofhe.PKESchemeFeature.LEVELEDSHE,
        ofhe.PKESchemeFeature.ADVANCEDSHE,
    ]
    if is_deep:
        feats.append(ofhe.PKESchemeFeature.FHE)
    for feat in feats:
        cc.Enable(feat)
    ring_dim = int(cc.GetRingDimension())
    if is_deep:
        cc.EvalBootstrapSetup(level_budget, [0, 0], m)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    if is_deep:
        cc.EvalBootstrapKeyGen(keys.secretKey, m)
    rot_idx = build_rot_indices(m, n_blk, b_step, g_step)
    cc.EvalRotateKeyGen(keys.secretKey, rot_idx)
    t_keygen = time.time() - t0_setup

    t0_pre = time.time()
    if is_deep:
        layers = [{"W": arr[f"W4_{i}"].astype(np.float64), "b": arr[f"b4_{i}"].astype(np.float64)} for i in range(5)]
        bounds = info["bounds_4l"]
        d = int(layers[0]["W"].shape[1])
    else:
        layers = [
            {"W": arr["W0"].astype(np.float64), "b": arr["b0"].astype(np.float64)},
            {"W": arr["W1"].astype(np.float64), "b": arr["b1"].astype(np.float64)},
            {"W": arr["W2"].astype(np.float64), "b": arr["b2"].astype(np.float64)},
        ]
        bounds = info["bounds"]
        d = int(layers[0]["W"].shape[1])

    S01 = gen_sobol_antithetic(d, m, seed=42)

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

    enc_l1 = preencode_fused_l1(layers[0]["W"], layers[0]["b"], S01)
    enc_hid = [preencode_bsgs(layers[li]["W"], layers[li]["b"]) for li in range(1, len(layers) - 1)]

    s0_mask = [0.0] * batch
    for j in range(d):
        s0_mask[j * m] = 1.0
    pt_s0_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    h_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    p0_mask = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))

    # Plaintext-centered S_bar -> 4*log2(m) rotations!
    c_x = math.exp(-2.0)
    scale_s = math.sqrt(2.0 * (1.0 - c_x)) / float(m - 1)
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    sn_pack = np.zeros(batch, dtype=np.float64)
    for j in range(d):
        sn_pack[j * m : (j + 1) * m] = S_bar[:, j] * scale_s
    pt_s_norm = cc.MakeCKKSPackedPlaintext(sn_pack.tolist())

    xi, w_gh = np.polynomial.hermite.hermgauss(4)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / 0.40
    a_j = (2.0 * w_gh[pos]) / math.sqrt(math.pi)

    if is_deep:
        log_lim = float(bounds[4]["safe_b"])
        inv_lim = 1.0 / log_lim
        w_out = layers[4]["W"][0] * inv_lim
        b_out = float(layers[4]["b"][0]) * inv_lim
    else:
        log_lim = None
        w_out = layers[2]["W"][0]
        b_out = float(layers[2]["b"][0])
    wp_out = np.zeros(n_blk)
    wp_out[: len(w_out)] = w_out
    pt_w_out = cc.MakeCKKSPackedPlaintext(np.repeat(wp_out, m).tolist())
    t_preenc = time.time() - t0_pre

    key_sizes = None
    if measure_keys:
        tmp = f"/tmp/k2_ser_{os.getpid()}"
        sz_pk = ser_size(lambda f: ofhe.SerializeToFile(f, keys.publicKey, ofhe.BINARY), f"{tmp}_pk.bin")
        sz_mk = ser_size(lambda f: cc.SerializeEvalMultKey(f, ofhe.BINARY), f"{tmp}_mk.bin")
        sz_rk = ser_size(lambda f: cc.SerializeEvalAutomorphismKey(f, ofhe.BINARY), f"{tmp}_rk.bin")
        key_sizes = {
            "n_rot_keys": len(rot_idx),
            "total_key_gb": round((sz_pk + sz_mk + sz_rk) / 1e9, 3),
            "total_key_gib": round((sz_pk + sz_mk + sz_rk) / (1024.0 ** 3), 3),
        }

    def eval_bsgs(ct, enc):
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

    def eval_out_lin(ct_h):
        s = cc.EvalMult(ct_h, pt_w_out)
        b = 1
        while b < n_blk:
            s = cc.EvalAdd(s, cc.EvalRotate(s, b * m))
            b *= 2
        return cc.EvalAdd(s, b_out)

    def sum_slot0(ct):
        s = ct
        step = 1
        while step < m:
            s = cc.EvalAdd(s, cc.EvalRotate(s, step))
            step *= 2
        return s

    per_q = []
    saved_cases = []
    ct_in_mb = ct_out_mb = None

    for qi in range(n_queries):
        x0 = X_eval[qi]
        h_ex = S01 * x0[None, :] + (1.0 - S01) * baseline[None, :]
        for li in range(len(layers) - 1):
            z = h_ex @ layers[li]["W"].T + layers[li]["b"]
            h_ex = z / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
        lg_ex = (h_ex @ layers[-1]["W"].T + layers[-1]["b"]).squeeze(-1)
        p_exact = 1.0 / (1.0 + np.exp(-np.clip(lg_ex, -50.0, 50.0)))
        hsic_exact = exact_rbf_hsic_01(S01, p_exact, sp=0.40)
        hsic_poly = None if is_deep else pt_poly_hsic_2l(
            layers[0]["W"], layers[0]["b"], layers[1]["W"], layers[1]["b"], layers[2]["W"], layers[2]["b"],
            bounds, S01, x0, baseline,
        )

        # 1. Client Enc
        t_a = time.time()
        in_vec = [0.0] * batch
        for j in range(d):
            in_vec[j * m] = float(x0[j])
        ct = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(in_vec))
        t_enc = time.time() - t_a
        if qi == 0:
            ct_in_mb = round(ser_size(lambda f: ofhe.SerializeToFile(f, ct, ofhe.BINARY), f"/tmp/k2_in_{os.getpid()}.bin") / 1e6, 3)

        # 2. Server Rep
        t_a = time.time()
        ct = cc.EvalMult(ct, pt_s0_mask)
        step = 1
        while step < m:
            ct = cc.EvalAdd(ct, cc.EvalRotate(ct, -step))
            step *= 2
        t_rep = time.time() - t_a

        # 3. Server NN (+ Bootstrapping if Deep)
        t_a = time.time()
        t_boot = 0.0
        if is_deep:
            ct = eval_bsgs(ct, enc_l1)
            ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[0]["safe_a"], bounds[0]["safe_b"], 13)
            for idx_h, li in enumerate([1, 2, 3]):
                ct = eval_bsgs(ct, enc_hid[idx_h])
                ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[li]["safe_a"], bounds[li]["safe_b"], 13)
            ct = eval_out_lin(ct)
            t_b = time.time()
            ct.SetSlots(m)
            ct = cc.EvalBootstrap(ct)
            ct.SetSlots(batch)
            t_boot += time.time() - t_b
            ct_p = cc.EvalChebyshevFunction(lambda u, L=log_lim: sigmoid_fn(L * u), ct, -1.0, 1.0, 13)
            t_b = time.time()
            ct_p.SetSlots(m)
            ct_p = cc.EvalBootstrap(ct_p)
            ct_p.SetSlots(batch)
            t_boot += time.time() - t_b
        else:
            ct = eval_bsgs(ct, enc_l1)
            ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[0]["safe_a"], bounds[0]["safe_b"], 15)
            ct = eval_bsgs(ct, enc_hid[0])
            ct = cc.EvalChebyshevFunction(silu_fn, ct, bounds[1]["safe_a"], bounds[1]["safe_b"], 15)
            ct = eval_out_lin(ct)
            ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct, bounds[2]["safe_a"], bounds[2]["safe_b"], 15)
        t_nn = time.time() - t_a

        # 4. Server HSIC (4*log2(m) rotations via plaintext-centered S_bar!)
        t_a = time.time()
        ct_hsic = None
        for om, aj in zip(omegas, a_j):
            rw = math.sqrt(float(aj))
            om_f = float(om)
            for fn in [
                lambda x, w=om_f, r=rw: r * math.cos(w * x),
                lambda x, w=om_f, r=rw: r * math.sin(w * x),
            ]:
                phi_b = cc.EvalChebyshevFunction(fn, ct_p, -0.1, 1.1, 13)
                proj = sum_slot0(cc.EvalMult(phi_b, pt_s_norm))
                sq = cc.EvalMult(proj, proj)
                ct_hsic = sq if ct_hsic is None else cc.EvalAdd(ct_hsic, sq)
        t_hsic = time.time() - t_a

        # 5. Server Pack
        t_a = time.time()
        ct_out = cc.EvalAdd(cc.EvalMult(ct_p, p0_mask), cc.EvalRotate(cc.EvalMult(ct_hsic, h_mask), -1))
        t_pack = time.time() - t_a
        if qi == 0:
            ct_out_mb = round(ser_size(lambda f: ofhe.SerializeToFile(f, ct_out, ofhe.BINARY), f"/tmp/k2_out_{os.getpid()}.bin") / 1e6, 3)

        # 6. Client Dec
        t_a = time.time()
        dec = cc.Decrypt(keys.secretKey, ct_out)
        dec.SetLength(batch)
        vals = np.array(dec.GetRealPackedValue())
        p0_he = float(vals[0])
        hsic_he = np.array([float(vals[j * m + 1]) for j in range(d)])
        t_dec = time.time() - t_a

        server_s = t_rep + t_nn + t_hsic + t_pack
        tot_s = t_enc + server_s + t_dec
        rho = float(spearmanr(hsic_exact, hsic_he).statistic)
        t5 = len(set(np.argsort(hsic_exact)[-5:]) & set(np.argsort(hsic_he)[-5:])) / 5.0 * 100.0
        e_ckks = float(np.max(np.abs(hsic_poly - hsic_he))) if hsic_poly is not None else float(np.max(np.abs(hsic_exact - hsic_he)))

        rec = {
            "q": qi, "quintile": qi % 5, "y_true": int(y_eval[qi]),
            "tot": round(tot_s, 3), "enc": round(t_enc, 3), "server": round(server_s, 3),
            "rep": round(t_rep, 3), "nn": round(t_nn, 3), "boot": round(t_boot, 3),
            "hsic": round(t_hsic, 3), "pack": round(t_pack, 3), "dec": round(t_dec, 3),
            "p0_exact": round(float(p_exact[0]), 5), "p0_he": round(p0_he, 5),
            "p0_err": round(abs(p0_he - float(p_exact[0])), 6),
            "e_ckks_max": float(f"{e_ckks:.3e}"),
            "rho": round(rho, 4), "top5_pct": round(t5, 1),
        }
        per_q.append(rec)
        # Save first 10 full vectors for multi-case study (covers 2 full quintile cycles!)
        if save_cases and qi < 15:
            saved_cases.append({
                "q": qi, "quintile": qi % 5, "y_true": int(y_eval[qi]),
                "p0_exact": round(float(p_exact[0]), 5), "p0_he": round(p0_he, 5),
                "rho": round(rho, 4), "top5_pct": round(t5, 1),
                "hsic_exact": [float(f"{v:.5e}") for v in hsic_exact],
                "hsic_he": [float(f"{v:.5e}") for v in hsic_he],
            })

    rss, hwm = mem_gb()
    tots = np.array([r["tot"] for r in per_q])
    rhos = np.array([r["rho"] for r in per_q])
    t5s = np.array([r["top5_pct"] for r in per_q])

    # Quintile breakdown of Spearman rho (directly illustrates error bound across probability regimes!)
    by_quintile = {}
    for q_bin in range(5):
        sub = [r for r in per_q if r["quintile"] == q_bin]
        if sub:
            by_quintile[f"Q{q_bin+1}"] = {
                "n": len(sub),
                "p0_mean": round(float(np.mean([r["p0_exact"] for r in sub])), 4),
                "rho_mean": round(float(np.mean([r["rho"] for r in sub])), 4),
                "rho_median": round(float(np.median([r["rho"] for r in sub])), 4),
                "top5_mean_pct": round(float(np.mean([r["top5_pct"] for r in sub])), 1),
            }

    return {
        "spec": spec,
        "ring_dim": ring_dim,
        "offline_setup_s": round(t_keygen + t_preenc, 2),
        "keygen_s": round(t_keygen, 2),
        "preenc_s": round(t_preenc, 2),
        "client_enc_s_mean": round(float(np.mean([r["enc"] for r in per_q])), 3),
        "server_eval_s_mean": round(float(np.mean([r["server"] for r in per_q])), 2),
        "nn_s_mean": round(float(np.mean([r["nn"] for r in per_q])), 2),
        "boot_s_mean": round(float(np.mean([r["boot"] for r in per_q])), 2),
        "hsic_s_mean": round(float(np.mean([r["hsic"] for r in per_q])), 2),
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
        "rho_mean": round(float(np.mean(rhos)), 4),
        "rho_std": round(float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0, 4),
        "rho_median": round(float(np.median(rhos)), 4),
        "top5_mean_pct": round(float(np.mean(t5s)), 1),
        "p0_mae": round(float(np.mean([r["p0_err"] for r in per_q])), 5),
        "e_ckks_mean": float(f"{np.mean([r['e_ckks_max'] for r in per_q]):.3e}"),
        "e_ckks_max": float(f"{np.max([r['e_ckks_max'] for r in per_q]):.3e}"),
        "by_quintile": by_quintile,
        "saved_cases": saved_cases if save_cases else None,
        "per_query": per_q,
    }


def dispatch_worker(spec: dict, bundle_dir: Path) -> dict:
    tmp_out = Path(f"/tmp/k2_out_{spec['tag']}.json")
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
        f"  [{spec['tag']:22s}] n={spec['n_queries']:2d} tot={res['total_s_mean']}s (med {res['total_s_median']}, P95 {res['total_s_p95']}) "
        f"| RAM={res['peak_ram_gb']}GB | rho={res['rho_mean']} (med {res['rho_median']}) | top5={res['top5_mean_pct']}% | E_ckks={res['e_ckks_mean']:.2e}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=str, default=None)
    ap.add_argument("--out", type=str, default="/kaggle/working/exp019_k2_scale_flood_deep.json")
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

    ensure_openfhe()
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    out = {
        "machine": machine_info(),
        "base_n50_all4": {},
        "flood_n20": {},
        "deep_n20": {},
        "deep_flood_n5_appendix": {},
    }
    print("=== EXP-019 K2: EXPANDED SCALE (BASE n=50, FLOOD n=20, DEEP n=20, DEEP+FLOOD n=5) ===", flush=True)
    print("Machine:", json.dumps(out["machine"]), flush=True)

    def checkpoint():
        out["elapsed_total_s"] = round(time.time() - t_all, 1)
        out_file.write_text(json.dumps(out, indent=2))

    if args.dry_run:
        sp = {"tag": "dry_base_ecg", "mode": "base", "ds": "ecg", "m": 512, "n_queries": 1, "measure_keys": False}
        out["base_n50_all4"]["ecg"] = dispatch_worker(sp, bundle_dir)
        checkpoint()
        return

    # 1. Expanded Base: n=50 quintile-stratified across ALL 4 datasets!
    print("\n=== PART 1: EXPANDED BASE (n=50 quintile-stratified/dataset) ===", flush=True)
    for ds in ["mimic", "ecg", "adult", "heloc"]:
        sp = {"tag": f"base_n50_{ds}", "mode": "base", "ds": ds, "m": 512, "n_queries": 50, "save_cases": (ds in ["mimic", "adult"]), "measure_keys": (ds in ["mimic", "ecg"])}
        out["base_n50_all4"][ds] = dispatch_worker(sp, bundle_dir)
        checkpoint()

    # 2. Expanded Flood: n=20 quintile-stratified on MIMIC-IV and UCI Adult!
    print("\n=== PART 2: EXPANDED FLOOD (n=20 quintile-stratified on MIMIC-IV & Adult) ===", flush=True)
    for ds in ["mimic", "adult"]:
        sp = {"tag": f"flood_n20_{ds}", "mode": "flood", "ds": ds, "m": 512, "n_queries": 20, "measure_keys": (ds == "mimic")}
        out["flood_n20"][ds] = dispatch_worker(sp, bundle_dir)
        checkpoint()

    # 3. Expanded Deep (4 hidden layers + SPARSE_ENCAPSULATED): n=20 quintile-stratified on MIMIC-IV!
    print("\n=== PART 3: EXPANDED DEEP (n=20 quintile-stratified on MIMIC-IV) ===", flush=True)
    sp_d = {"tag": "deep_n20_mimic", "mode": "deep", "ds": "mimic", "m": 512, "n_queries": 20, "measure_keys": True}
    out["deep_n20"]["mimic"] = dispatch_worker(sp_d, bundle_dir)
    checkpoint()

    # 4. Feasibility Deep+Flood (Appendix A): n=5 quintile-stratified on MIMIC-IV!
    print("\n=== PART 4: FEASIBILITY DEEP+FLOOD (n=5 quintile-stratified on MIMIC-IV -> Appendix A) ===", flush=True)
    sp_df = {"tag": "deep_flood_n5_mimic", "mode": "deep_flood", "ds": "mimic", "m": 512, "n_queries": 5, "measure_keys": True}
    out["deep_flood_n5_appendix"]["mimic"] = dispatch_worker(sp_df, bundle_dir)
    checkpoint()

    out["end_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    checkpoint()
    print(f"\n=== EXP-019 K2 COMPLETE in {out['elapsed_total_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
