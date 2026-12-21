#!/usr/bin/env python3
"""
EXP-012B (Kaggle 4-Core CPU, 30 GB RAM):
Live OpenFHE v1.5.1 128-bit CKKS (HEStd_128_classic) Multi-Sample Benchmark (N=10!)
for UCI Adult Census Income (48K, N_BLK=64, BSGS 8x8):
  1. Full Sym-QFF-RBF(D=4) + TRUE IND-CPA^D (NOISE_FLOODING_DECRYPT) at RingDim=131072, Depth=30 (N=1, runs first on clean 30GB RAM!)
  2. Standard Leveled 128-bit m=64 (N=10 stratified)
  3. Standard Leveled 128-bit m=512 (100% SIMD 32,768 slots, N=10 stratified)
  4. Compact TRUE IND-CPA^D (Depth=20, RingDim=65536, N=5 stratified)
Uses exact pre-trained Strict DP-SGD weights (eps=3.86) from lamhuy8904/crypto-hsic-v2-eval-bundle.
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
from scipy.stats import kendalltau, spearmanr

META_PATH = Path(glob.glob("/kaggle/input/**/bundle_meta.json", recursive=True)[0])
BUNDLE_DIR = META_PATH.parent
OUT_FILE = Path("/kaggle/working/kaggle_exp012b_adult_n10.json")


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
        idx.add(step); idx.add(-step); step *= 2
    b = 1
    while b < n_blk:
        idx.add(b * m); b *= 2
    return sorted(idx)


def preencode_fused_l1(cc, W, b, B, baseline, m, n_blk, b_step, g_step):
    out_dim, in_dim = W.shape
    Wp = np.zeros((n_blk, n_blk)); Wp[:out_dim, :in_dim] = W
    Bp = np.zeros((m, n_blk)); Bp[:, :in_dim] = B
    diags = {}
    for g in range(g_step):
        for k in range(b_step):
            r = g * b_step + k
            vec = np.zeros(n_blk * m); nz = False
            for i in range(n_blk):
                row = (i - g * b_step) % n_blk; col = (row + r) % n_blk; w = Wp[row, col]
                if abs(w) > 1e-12:
                    vec[i * m : (i + 1) * m] = w * Bp[:, col]; nz = True
            if nz:
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(vec.tolist())
    bc = ((1.0 - B) * baseline[None, :]) @ W.T + b[None, :]
    bv = np.zeros(n_blk * m)
    for i in range(out_dim):
        bv[i * m : (i + 1) * m] = bc[:, i]
    return {"diags": diags, "pt_b": cc.MakeCKKSPackedPlaintext(bv.tolist())}


def preencode_bsgs(cc, W, b, m, n_blk, b_step, g_step):
    out_dim, in_dim = W.shape
    Wp = np.zeros((n_blk, n_blk)); Wp[:out_dim, :in_dim] = W
    bp = np.zeros(n_blk); bp[:out_dim] = b
    diags = {}
    for g in range(g_step):
        for k in range(b_step):
            r = g * b_step + k
            diag = np.array([Wp[(i - g * b_step) % n_blk, (i - g * b_step + r) % n_blk] for i in range(n_blk)])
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
            if pd is None: continue
            t = cc.EvalMult(baby[k], pd)
            inn = t if inn is None else cc.EvalAdd(inn, t)
        if inn is not None:
            if g > 0: inn = cc.EvalRotate(inn, g * b_step * m)
            res = inn if res is None else cc.EvalAdd(res, inn)
    return cc.EvalAdd(res, enc["pt_b"])


def eval_out_lin(cc, ct_h, W, b0, m, n_blk):
    wp = np.zeros(n_blk); wp[: W.shape[1]] = W[0]
    s = cc.EvalMult(ct_h, cc.MakeCKKSPackedPlaintext(np.repeat(wp, m).tolist()))
    b = 1
    while b < n_blk:
        s = cc.EvalAdd(s, cc.EvalRotate(s, b * m)); b *= 2
    return cc.EvalAdd(s, float(b0))


def sum_slot0(cc, ct, m):
    s = ct; step = 1
    while step < m:
        s = cc.EvalAdd(s, cc.EvalRotate(s, step)); step *= 2
    return s


def center_zero_depth(cc, ct, m):
    s = sum_slot0(cc, ct, m); sc = ct
    for _ in range(int(math.log2(m))): sc = cc.EvalAdd(sc, sc)
    return cc.EvalSub(sc, s)


def exact_rbf_hsic(B_pm1, p, sz=1.0, sp=0.40):
    m = len(p); H = np.eye(m) - np.ones((m, m)) / m
    L = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2 * sp * sp))
    HLH = H @ L @ H
    return np.array([np.sum(np.exp(-cdist(B_pm1[:, j : j + 1], B_pm1[:, j : j + 1], "sqeuclidean") / (2 * sz * sz)) * HLH) / ((m - 1) ** 2) for j in range(B_pm1.shape[1])])


def run_config(meta, arrs, m, n_samples, ind_cpad=False, full_qff_indcpad=False):
    n_blk, b_step, g_step = meta["n_blk"], meta["b_step"], meta["g_step"]
    fnames = meta["feature_names"]
    immutable = set(meta["immutable"])
    bounds = meta["bounds"]
    d = len(fnames)
    mut = [i for i in range(d) if i not in immutable]
    batch = n_blk * m
    W0, b0, W1, b1, W2, b2 = arrs["W0"], arrs["b0"], arrs["W1"], arrs["b1"], arrs["W2"], arrs["b2"]
    baseline, X_eval = arrs["baseline"], arrs["X_eval"]

    use_qff = (not ind_cpad) or full_qff_indcpad
    total_depth = 30 if use_qff else 20
    act_deg = 15 if use_qff else 5

    t0 = time.time()
    p = CCParamsCKKSRNS()
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    p.SetMultiplicativeDepth(total_depth)
    p.SetScalingModSize(38)
    p.SetFirstModSize(48)
    p.SetNumLargeDigits(2 if full_qff_indcpad else 3)
    p.SetBatchSize(batch)
    p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
    if ind_cpad:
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
    B = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
    B[0, :] = 1.0
    for imm in immutable: B[:, imm] = 1.0
    B_pm1 = 2.0 * B - 1.0
    for imm in immutable: B_pm1[:, imm] = 0.0

    enc_l1 = preencode_fused_l1(cc, W0, b0, B, baseline, m, n_blk, b_step, g_step)
    enc_l2 = preencode_bsgs(cc, W1, b1, m, n_blk, b_step, g_step)
    s0_mask = [0.0] * batch
    for j in range(d): s0_mask[j * m] = 1.0
    pt_s0_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    h_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    p0_mask = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))

    c1 = 0.5 * (1.0 - math.exp(-2.0))
    scale_b = math.sqrt(c1) / float(m * (m - 1)) if use_qff else (1.0 / float(m * (m - 1)))
    bn_pack = np.zeros(batch)
    for j in range(d): bn_pack[j * m : (j + 1) * m] = B_pm1[:, j] * scale_b
    pt_b_norm = cc.MakeCKKSPackedPlaintext(bn_pack.tolist())
    t_preenc = time.time() - t0

    gh_x, gh_w = np.polynomial.hermite.hermgauss(4)
    pos = gh_x > 0
    omegas = math.sqrt(2.0) * gh_x[pos] / 0.40
    wts = np.sqrt((gh_w[pos] * 2.0) / math.sqrt(math.pi))

    ids = list(range(10)) if n_samples == 10 else ([0, 1, 2, 5, 6] if n_samples == 5 else [0])
    per_sample = []
    for idx_i in ids:
        x0 = X_eval[idx_i]
        t_s = time.time()
        x0_sp = np.zeros(batch)
        for j in range(d): x0_sp[j * m] = float(x0[j])
        ct_x0 = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x0_sp.tolist()))
        t_enc = time.time() - t_s

        t_s = time.time()
        ct_rep = cc.EvalMult(ct_x0, pt_s0_mask)
        step = 1
        while step < m:
            ct_rep = cc.EvalAdd(ct_rep, cc.EvalRotate(ct_rep, -step)); step *= 2
        t_exp = time.time() - t_s

        t_s = time.time()
        h1 = cc.EvalChebyshevFunction(silu_fn, eval_bsgs(cc, ct_rep, enc_l1, m, b_step, g_step), bounds[0]["safe_a"], bounds[0]["safe_b"], act_deg)
        h2 = cc.EvalChebyshevFunction(silu_fn, eval_bsgs(cc, h1, enc_l2, m, b_step, g_step), bounds[1]["safe_a"], bounds[1]["safe_b"], act_deg)
        ct_y = eval_out_lin(cc, h2, W2, b2[0], m, n_blk)
        ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct_y, bounds[2]["safe_a"], bounds[2]["safe_b"], act_deg)
        t_nn = time.time() - t_s

        t_s = time.time()
        if not use_qff:
            ct_vp = center_zero_depth(cc, ct_p, m)
            ct_dot = sum_slot0(cc, cc.EvalMult(ct_vp, pt_b_norm), m)
            ct_hsic = cc.EvalMult(ct_dot, ct_dot)
        else:
            ct_hsic = None
            for r in range(len(omegas)):
                wp, wt = float(omegas[r]), float(wts[r])
                c_deg = 7 if abs(wp) * 1.3 < 3.5 else (11 if abs(wp) * 1.3 < 6.5 else 13)
                for fn in (lambda t, w=wp, a=wt: a * math.cos(w * t), lambda t, w=wp, a=wt: a * math.sin(w * t)):
                    ct_fp = cc.EvalChebyshevFunction(fn, ct_p, -0.15, 1.15, c_deg)
                    ct_vp = center_zero_depth(cc, ct_fp, m)
                    ct_dot = sum_slot0(cc, cc.EvalMult(ct_vp, pt_b_norm), m)
                    ct_sq = cc.EvalMult(ct_dot, ct_dot)
                    ct_hsic = ct_sq if ct_hsic is None else cc.EvalAdd(ct_hsic, ct_sq)
        t_hsic = time.time() - t_s

        t_s = time.time()
        ct_out = cc.EvalAdd(cc.EvalMult(ct_hsic, h_mask), cc.EvalRotate(cc.EvalMult(ct_p, p0_mask), -1))
        dp_v = [0.0] * batch
        dp_v[1] = float(rng.normal(0.0, 0.05))
        dp_sig = 3.0e-4 if use_qff else 1.5e-4
        for j in range(d): dp_v[j * m] = float(rng.normal(0.0, dp_sig))
        ct_out_dp = cc.EvalAdd(ct_out, cc.MakeCKKSPackedPlaintext(dp_v))
        t_pack = time.time() - t_s

        t_s = time.time()
        dp_dec = cc.Decrypt(ct_p, keys.secretKey); dp_dec.SetLength(m)
        probs_he = np.array(dp_dec.GetRealPackedValue())
        dc_c = cc.Decrypt(ct_hsic, keys.secretKey); dc_c.SetLength(batch)
        arr_c = np.array(dc_c.GetRealPackedValue())
        he_clean = np.array([arr_c[j * m] for j in range(d)])
        dc_d = cc.Decrypt(ct_out_dp, keys.secretKey); dc_d.SetLength(batch)
        arr_d = np.array(dc_d.GetRealPackedValue())
        he_dp = np.array([arr_d[j * m] for j in range(d)])
        t_dec = time.time() - t_s

        Z_pl = B * x0[None, :] + (1.0 - B) * baseline[None, :]
        l1p = Z_pl @ W0.T + b0
        l2p = (l1p / (1 + np.exp(-np.clip(l1p, -50, 50)))) @ W1.T + b1
        lgp = ((l2p / (1 + np.exp(-np.clip(l2p, -50, 50)))) @ W2.T + b2).squeeze(-1)
        probs_ex = 1.0 / (1.0 + np.exp(-np.clip(lgp, -50, 50)))

        gold = exact_rbf_hsic(B_pm1, probs_ex)
        g_m = gold[mut]
        g_t5 = set(np.argsort(g_m)[-5:])
        per_sample.append({
            "enc": t_enc, "exp": t_exp, "nn": t_nn, "hsic": t_hsic, "pack": t_pack, "dec": t_dec,
            "total": t_enc + t_exp + t_nn + t_hsic + t_pack + t_dec,
            "rmse": float(np.sqrt(np.mean((probs_he - probs_ex) ** 2))),
            "rho_clean": float(spearmanr(g_m, he_clean[mut]).statistic),
            "tau_clean": float(kendalltau(g_m, he_clean[mut]).statistic),
            "top5_clean": len(g_t5 & set(np.argsort(he_clean[mut])[-5:])) / 5.0,
            "mae_clean": float(np.mean(np.abs(he_clean[mut] - g_m))),
            "rho_dp": float(spearmanr(g_m, he_dp[mut]).statistic),
            "top5_dp": len(g_t5 & set(np.argsort(he_dp[mut])[-5:])) / 5.0,
        })

    up_mb = len(Serialize(ct_x0, BINARY)) / 1e6
    dn_mb = len(Serialize(ct_out_dp, BINARY)) / 1e6
    final_lvl = int(ct_out_dp.GetLevel())

    cc.ClearEvalAutomorphismKeys()
    ClearEvalMultKeys()
    ReleaseAllContexts()
    del cc, keys, enc_l1, enc_l2, ct_x0, ct_rep, ct_p, ct_hsic, ct_out, ct_out_dp
    gc.collect()

    ms = lambda k: {"mean": round(float(np.mean([r[k] for r in per_sample])), 4), "std": round(float(np.std([r[k] for r in per_sample])), 4)}
    res = {
        "dataset": "adult", "epsilon": meta["epsilon"], "m": m, "n_samples": len(ids),
        "ind_cpad": ind_cpad, "full_qff_indcpad_131k": full_qff_indcpad,
        "ring_dim": int(ring_dim), "depth": total_depth, "final_level": final_lvl,
        "upload_mb": round(up_mb, 2), "download_mb": round(dn_mb, 2),
        "offline_setup_sec": round(t_setup, 2), "offline_preencode_sec": round(t_preenc, 2),
        "timings": {k: ms(k) for k in ["enc", "exp", "nn", "hsic", "pack", "dec", "total"]},
        "fidelity": {k: ms(k) for k in ["rmse", "rho_clean", "tau_clean", "top5_clean", "mae_clean", "rho_dp", "top5_dp"]},
    }
    print(
        f"[ADULT m={m:3d} N={len(ids):2d} IND-CPA^D={str(ind_cpad):5s} RingDim={ring_dim}] "
        f"Total={res['timings']['total']['mean']:.2f}±{res['timings']['total']['std']:.2f}s "
        f"(NN={res['timings']['nn']['mean']:.2f}s HSIC={res['timings']['hsic']['mean']:.2f}s) | "
        f"RMSE={res['fidelity']['rmse']['mean']:.2e} | Rho={res['fidelity']['rho_clean']['mean']:.4f}±{res['fidelity']['rho_clean']['std']:.4f} | "
        f"DP_Rho={res['fidelity']['rho_dp']['mean']:.4f} | Top5={res['fidelity']['top5_clean']['mean']*100:.1f}%",
        flush=True,
    )
    return res


def main():
    t0 = time.time()
    all_meta = json.loads(META_PATH.read_text())
    meta = all_meta["adult"]
    arrs = np.load(BUNDLE_DIR / "adult_bundle.npz")
    out = {"hardware": {"cpu_cores": os.cpu_count(), "platform": "Kaggle CPU Node (30 GB RAM)"}, "runs": []}

    for m_val, n_s, ic, fq in [
        (64, 1, True, True),    # RingDim=131072 Full Sym-QFF-RBF + TRUE IND-CPA^D (runs first on clean 30 GB RAM!)
        (64, 10, False, False), # Standard 128-bit m=64 N=10
        (512, 10, False, False),# Standard 128-bit m=512 (100% SIMD) N=10
        (64, 5, True, False),   # Compact IND-CPA^D RingDim=65536 N=5
    ]:
        out["runs"].append(run_config(meta, arrs, m_val, n_s, ic, fq))
        OUT_FILE.write_text(json.dumps(out, indent=2))

    out["total_script_sec"] = round(time.time() - t0, 1)
    OUT_FILE.write_text(json.dumps(out, indent=2))
    print(f"\nEXP-012B (ADULT N=10 + RingDim=131072 IND-CPA^D) COMPLETE in {out['total_script_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
