#!/usr/bin/env python3
"""
EXP-010C: Live OpenFHE v1.5.1 128-bit CKKS (HEStd_128_classic, RingDim=65536) on UCI Adult Census Income.
Uses N_BLK=64 (BSGS 8x8), 1-Ciphertext Client Upload + Enforced Single-Point Masking +
0-Depth Fused Layer-1 Coalition Expansion -> 1-Ciphertext Download + Calibrated Normalized DP.
Tests all 3 modes sequentially with strict OpenFHE C++ memory cleanup:
  1. Adult_1ct_QFF_m64 (Depth=30, Sym-QFF-RBF D=4)
  2. Adult_1ct_QFF_m512 (Depth=30, 100% SIMD 32,768 slots, Sym-QFF-RBF D=4)
  3. Adult_1ct_INDCPAD (Depth=20, TRUE NOISE_FLOODING_DECRYPT, Linear HSIC on p)
"""

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from openfhe import *
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp010_adult_complete")
from exp010a_train_adult import load_adult_leakfree

OUT_DIR = Path("/home/antigravity/hsic-he-research/experiments/exp010_adult_complete")
CKPT_PATH = OUT_DIR / "checkpoints" / "Adult_DPSGD_Strict_seed42.pt"

N_BLK = 64
B_STEP = 8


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
            vec = np.zeros(N_BLK * m); nz = False
            for i in range(N_BLK):
                row = (i - g * B_STEP) % N_BLK; col = (row + r) % N_BLK; w = Wp[row, col]
                if abs(w) > 1e-12:
                    vec[i * m : (i + 1) * m] = w * Bp[:, col]; nz = True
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
            if pd is None: continue
            t = cc.EvalMult(baby[k], pd)
            inn = t if inn is None else cc.EvalAdd(inn, t)
        if inn is not None:
            if g > 0: inn = cc.EvalRotate(inn, g * B_STEP * m)
            res = inn if res is None else cc.EvalAdd(res, inn)
    return cc.EvalAdd(res, enc["pt_b"])


def eval_out_lin(cc, ct_h, W, b0, m):
    wp = np.zeros(N_BLK); wp[: W.shape[1]] = W[0]
    s = cc.EvalMult(ct_h, cc.MakeCKKSPackedPlaintext(np.repeat(wp, m).tolist()))
    b = 1
    while b < N_BLK:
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


def run_mode(mode_name, layers, bounds, data, m, ind_cpad=False):
    fnames = data["feature_names"]
    d = len(fnames)
    batch = N_BLK * m
    baseline = np.mean(data["X_train"], axis=0)
    immutable = {i for i, f in enumerate(fnames) if f == "age" or f.startswith("sex_") or f.startswith("race_")}
    mut = [i for i in range(d) if i not in immutable]

    total_depth = 20 if ind_cpad else 30
    act_deg = 5 if ind_cpad else 15

    t0 = time.time()
    p = CCParamsCKKSRNS()
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    p.SetMultiplicativeDepth(total_depth)
    p.SetScalingModSize(38)
    p.SetFirstModSize(48)
    p.SetNumLargeDigits(3)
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
    assert ring_dim <= 65536, f"Unexpected RingDim={ring_dim}!"
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalRotateKeyGen(keys.secretKey, build_rot_indices(m))
    t_setup = time.time() - t0

    t0 = time.time()
    rng = np.random.default_rng(42)
    B = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
    B[0, :] = 1.0
    for imm in immutable: B[:, imm] = 1.0
    B_pm1 = 2.0 * B - 1.0
    for imm in immutable: B_pm1[:, imm] = 0.0

    enc_l1 = preencode_fused_l1(cc, layers[0]["W"], layers[0]["b"], B, baseline, m)
    enc_l2 = preencode_bsgs(cc, layers[1]["W"], layers[1]["b"], m)
    s0_mask = [0.0] * batch
    for j in range(d): s0_mask[j * m] = 1.0
    pt_s0_mask = cc.MakeCKKSPackedPlaintext(s0_mask)

    c1 = 0.5 * (1.0 - math.exp(-2.0))
    scale_b = math.sqrt(c1) / float(m * (m - 1)) if not ind_cpad else (1.0 / float(m * (m - 1)))
    bn_pack = np.zeros(batch)
    for j in range(d): bn_pack[j * m : (j + 1) * m] = B_pm1[:, j] * scale_b
    pt_b_norm = cc.MakeCKKSPackedPlaintext(bn_pack.tolist())

    p0_mask = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))
    h_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    t_preenc = time.time() - t0

    # Positive high-income test individual
    pos_i = np.where(data["y_test"] == 1)[0][0]
    x0 = data["X_test"][pos_i]
    x0_sp = np.zeros(batch)
    for j in range(d): x0_sp[j * m] = float(x0[j])

    t0 = time.time()
    ct_x0 = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x0_sp.tolist()))
    t_enc = time.time() - t0

    t0 = time.time()
    ct_rep = cc.EvalMult(ct_x0, pt_s0_mask)
    step = 1
    while step < m:
        ct_rep = cc.EvalAdd(ct_rep, cc.EvalRotate(ct_rep, -step)); step *= 2
    t_exp = time.time() - t0

    t0 = time.time()
    h1 = cc.EvalChebyshevFunction(silu_fn, eval_bsgs(cc, ct_rep, enc_l1, m), bounds[0]["safe_a"], bounds[0]["safe_b"], act_deg)
    h2 = cc.EvalChebyshevFunction(silu_fn, eval_bsgs(cc, h1, enc_l2, m), bounds[1]["safe_a"], bounds[1]["safe_b"], act_deg)
    ct_y = eval_out_lin(cc, h2, layers[2]["W"], layers[2]["b"][0], m)
    ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct_y, bounds[2]["safe_a"], bounds[2]["safe_b"], act_deg)
    t_nn = time.time() - t0

    t0 = time.time()
    if ind_cpad:
        ct_vp = center_zero_depth(cc, ct_p, m)
        ct_dot = sum_slot0(cc, cc.EvalMult(ct_vp, pt_b_norm), m)
        ct_hsic = cc.EvalMult(ct_dot, ct_dot)
    else:
        gh_x, gh_w = np.polynomial.hermite.hermgauss(4)
        pos = gh_x > 0
        omegas = math.sqrt(2.0) * gh_x[pos] / 0.40
        wts = np.sqrt((gh_w[pos] * 2.0) / math.sqrt(math.pi))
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
    t_hsic = time.time() - t0

    t0 = time.time()
    ct_out = cc.EvalAdd(cc.EvalMult(ct_hsic, h_mask), cc.EvalRotate(cc.EvalMult(ct_p, p0_mask), -1))
    dp_v = [0.0] * batch
    dp_v[1] = float(rng.normal(0.0, 0.05))
    dp_sig = 3.0e-4 if not ind_cpad else 1.5e-4
    for j in range(d): dp_v[j * m] = float(rng.normal(0.0, dp_sig))
    ct_out_dp = cc.EvalAdd(ct_out, cc.MakeCKKSPackedPlaintext(dp_v))
    t_pack = time.time() - t0

    t0 = time.time()
    dp_dec = cc.Decrypt(ct_p, keys.secretKey); dp_dec.SetLength(m)
    probs_he = np.array(dp_dec.GetRealPackedValue())
    dc_c = cc.Decrypt(ct_hsic, keys.secretKey); dc_c.SetLength(batch)
    arr_c = np.array(dc_c.GetRealPackedValue())
    he_clean = np.array([arr_c[j * m] for j in range(d)])
    dc_d = cc.Decrypt(ct_out_dp, keys.secretKey); dc_d.SetLength(batch)
    arr_d = np.array(dc_d.GetRealPackedValue())
    he_dp = np.array([arr_d[j * m] for j in range(d)])
    t_dec = time.time() - t0

    up_mb = len(Serialize(ct_x0, BINARY)) / 1e6
    dn_mb = len(Serialize(ct_out_dp, BINARY)) / 1e6
    final_lvl = int(ct_out_dp.GetLevel())

    # Exact plaintext reference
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
    t5_d = len(g_t5 & set(np.argsort(he_dp[mut])[-5:])) / 5.0
    top5_names = [fnames[mut[i]] for i in np.argsort(he_clean[mut])[-5:][::-1]]
    tot = t_enc + t_exp + t_nn + t_hsic + t_pack + t_dec

    # OpenFHE memory hygiene
    cc.ClearEvalAutomorphismKeys()
    ClearEvalMultKeys()
    ReleaseAllContexts()
    del cc, keys, enc_l1, enc_l2, ct_x0, ct_rep, ct_p, ct_hsic, ct_out, ct_out_dp
    gc.collect()

    print(
        f"[{mode_name:18s} m={m:3d} IND-CPA^D={str(ind_cpad):5s}] RingDim={ring_dim} Lvl={final_lvl}/{total_depth} | "
        f"Up={up_mb:.1f}MB Down={dn_mb:.1f}MB | Total={tot:.2f}s (NN={t_nn:.2f}s HSIC={t_hsic:.2f}s) | "
        f"RMSE={rmse:.2e} | Rho={rho_c:.4f} (DP={rho_d:.4f}) | Top5={t5_c*100:.0f}% | Top5={top5_names}",
        flush=True,
    )
    return {
        "mode": mode_name, "m": m, "ind_cpad": ind_cpad, "ring_dim": int(ring_dim),
        "depth": total_depth, "final_level": final_lvl, "upload_mb": round(up_mb, 2), "download_mb": round(dn_mb, 2),
        "timings_sec": {
            "offline_setup": round(t_setup, 2), "offline_preencode": round(t_preenc, 2),
            "client_encrypt_1ct": round(t_enc, 2), "server_expand": round(t_exp, 2),
            "server_nn_sigmoid": round(t_nn, 2), "server_hsic": round(t_hsic, 2),
            "server_pack_dp": round(t_pack, 2), "client_decrypt": round(t_dec, 2),
            "online_total": round(tot, 2),
        },
        "fidelity": {
            "prob_rmse": rmse, "clean_spearman_vs_rbf": rho_c, "clean_kendall": tau_c,
            "clean_top5_overlap": t5_c, "clean_scale_mae": mae_c,
            "dp_spearman_vs_rbf": rho_d, "dp_top5_overlap": t5_d,
        },
        "top5_features": top5_names,
    }


def main():
    ckpt = torch.load(CKPT_PATH, weights_only=False)
    data = load_adult_leakfree(ckpt["seed"])
    runs = []
    for name, m_val, ic in [
        ("Adult_1ct_QFF_m64", 64, False),
        ("Adult_1ct_QFF_m512", 512, False),
        ("Adult_1ct_INDCPAD", 64, True),
    ]:
        runs.append(run_mode(name, ckpt["layers"], ckpt["bounds"], data, m=m_val, ind_cpad=ic))
    with open(OUT_DIR / "adult_openfhe_live_reports.json", "w") as f:
        json.dump({"experiment": "EXP-010C_adult_openfhe_128bit", "runs": runs}, f, indent=2)
    print("\nEXP-010C COMPLETE -> adult_openfhe_live_reports.json")


if __name__ == "__main__":
    main()
