#!/usr/bin/env python3
"""
EXP-007C: Live OpenFHE 128-bit Unified Engine on Leipzig ECG (20 features, N_BLK=32, BSGS 4x8).

Runs 3 live OpenFHE 128-bit (HEStd_128_classic, RingDim=65536) modes on ECG_DPSGD_Strict_seed42.pt:
  1. m=64  (1-Ct Upload + Enforced Single-Point Masking + Server Expand + Sym-QFF-RBF D=4 + Calibrated DP -> 1-Ct Download)
  2. m=512 (Same 1-Ct Upload / 1-Ct Download, 16,384 SIMD slots = 8x more samples!)
  3. IND-CPA^D (NOISE_FLOODING_DECRYPT, Depth=20, m=64 -> full 3-layer cryptographic security!)

Because ECG has d=20 features and width<=32 (20->32->16->1), we pack into N_BLK=32 blocks (BSGS 4x8):
  - Only 10 rotations per Linear layer (vs 14 on MIMIC) and 4x fewer BSGS diagonals!
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from openfhe import *
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, spearmanr

import sys
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp001_mimic_arch_search")
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp007_ecg_complete")
from train_and_search import np_act, run_folded_and_profile
from exp007a_train_ecg import load_and_split_ecg

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments" / "exp007_ecg_complete"
CKPT_PATH = OUT_DIR / "checkpoints" / "ECG_DPSGD_Strict_seed42.pt"

N_BLK = 32
B_BABY = 8
B_GIANT = 4  # 8 * 4 = 32 BSGS -> only 7 + 3 = 10 rotations per linear layer!


def silu_fn(x: float) -> float:
    return x / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def sigmoid_fn(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def build_rot_indices(m: int) -> list[int]:
    idx = set()
    for k in range(1, B_BABY):
        idx.add(k * m)
    for g in range(1, B_GIANT):
        idx.add(g * B_BABY * m)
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


def preencode_bsgs_32(cc, W: np.ndarray, b: np.ndarray, m: int):
    out_dim, in_dim = W.shape
    assert out_dim <= N_BLK and in_dim <= N_BLK
    W_pad = np.zeros((N_BLK, N_BLK), dtype=np.float64)
    W_pad[:out_dim, :in_dim] = W
    b_pad = np.zeros(N_BLK, dtype=np.float64)
    b_pad[:out_dim] = b

    diags = {}
    for g in range(B_GIANT):
        for k in range(B_BABY):
            r = g * B_BABY + k
            diag = np.array(
                [W_pad[(i - g * B_BABY) % N_BLK, (i - g * B_BABY + r) % N_BLK] for i in range(N_BLK)],
                dtype=np.float64,
            )
            if np.max(np.abs(diag)) > 1e-12:
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(np.repeat(diag, m).tolist())
    pt_b = cc.MakeCKKSPackedPlaintext(np.repeat(b_pad, m).tolist())
    return {"diags": diags, "pt_b": pt_b}


def eval_bsgs_32(cc, ct_x, enc_l: dict, m: int):
    ct_baby = [ct_x] + [cc.EvalRotate(ct_x, k * m) for k in range(1, B_BABY)]
    ct_res = None
    for g in range(B_GIANT):
        ct_inner = None
        for k in range(B_BABY):
            pt_d = enc_l["diags"].get((g, k))
            if pt_d is None:
                continue
            term = cc.EvalMult(ct_baby[k], pt_d)
            ct_inner = term if ct_inner is None else cc.EvalAdd(ct_inner, term)
        if ct_inner is not None:
            if g > 0:
                ct_inner = cc.EvalRotate(ct_inner, g * B_BABY * m)
            ct_res = ct_inner if ct_res is None else cc.EvalAdd(ct_res, ct_inner)
    return cc.EvalAdd(ct_res, enc_l["pt_b"])


def eval_output_linear_32(cc, ct_h, W_out: np.ndarray, b_out: float, m: int):
    in_dim = W_out.shape[1]
    w_pad = np.zeros(N_BLK, dtype=np.float64)
    w_pad[:in_dim] = W_out[0]
    ct_prod = cc.EvalMult(ct_h, cc.MakeCKKSPackedPlaintext(np.repeat(w_pad, m).tolist()))
    ct_sum = ct_prod
    b = 1
    while b < N_BLK:
        ct_sum = cc.EvalAdd(ct_sum, cc.EvalRotate(ct_sum, b * m))
        b *= 2
    return cc.EvalAdd(ct_sum, float(b_out))


def intra_block_sum_slot0(cc, ct_vec, m: int):
    ct_s = ct_vec
    step = 1
    while step < m:
        ct_s = cc.EvalAdd(ct_s, cc.EvalRotate(ct_s, step))
        step *= 2
    return ct_s


def zero_depth_center_replicated(cc, ct_rep, m: int):
    ct_sum = intra_block_sum_slot0(cc, ct_rep, m)
    ct_scaled = ct_rep
    for _ in range(int(math.log2(m))):
        ct_scaled = cc.EvalAdd(ct_scaled, ct_scaled)
    return cc.EvalSub(ct_scaled, ct_sum)


def exact_rbf_hsic_norm(B_pm1: np.ndarray, p: np.ndarray, sigma_z: float = 1.0, sigma_p: float = 0.40):
    m = len(p)
    H = np.eye(m) - np.ones((m, m)) / m
    L = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2.0 * sigma_p ** 2))
    HLH = H @ L @ H
    scores = np.zeros(B_pm1.shape[1])
    for j in range(B_pm1.shape[1]):
        K = np.exp(-cdist(B_pm1[:, j : j + 1], B_pm1[:, j : j + 1], "sqeuclidean") / (2.0 * sigma_z ** 2))
        scores[j] = np.sum(K * HLH) / ((m - 1) ** 2)
    return scores


def preencode_fused_coalition_layer1(cc, W: np.ndarray, b: np.ndarray, B: np.ndarray, baseline: np.ndarray, m: int):
    """
    0-DEPTH FUSED SERVER COALITION EXPANSION + LAYER 1 BSGS:
      Computes W @ (B * x_0 + (1 - B) * baseline) + b directly from replicated ct_x0_rep!
      - Each BSGS diagonal entry (i, j) is scaled per-slot by B[s, j] -> 0 extra multiplicative depth!
      - Plaintext bias per slot (i, s) absorbs W @ ((1 - B) * baseline) + b -> 0 extra depth!
    """
    out_dim, in_dim = W.shape
    W_pad = np.zeros((N_BLK, N_BLK), dtype=np.float64)
    W_pad[:out_dim, :in_dim] = W
    B_pad = np.zeros((m, N_BLK), dtype=np.float64)
    B_pad[:, :in_dim] = B

    diags = {}
    for g in range(B_GIANT):
        for k in range(B_BABY):
            r = g * B_BABY + k
            vec = np.zeros(N_BLK * m, dtype=np.float64)
            has_nz = False
            for i in range(N_BLK):
                row = (i - g * B_BABY) % N_BLK
                col = (row + r) % N_BLK
                w_val = W_pad[row, col]
                if abs(w_val) > 1e-12:
                    vec[i * m : (i + 1) * m] = w_val * B_pad[:, col]
                    has_nz = True
            if has_nz:
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(vec.tolist())

    # Absorbed bias for each output neuron i and sample s: sum_j W[i, j] * (1 - B[s, j]) * baseline[j] + b[i]
    base_contrib = ((1.0 - B) * baseline[None, :]) @ W.T + b[None, :]  # (m, out_dim)
    b_vec = np.zeros(N_BLK * m, dtype=np.float64)
    for i in range(out_dim):
        b_vec[i * m : (i + 1) * m] = base_contrib[:, i]
    pt_b = cc.MakeCKKSPackedPlaintext(b_vec.tolist())
    return {"diags": diags, "pt_b": pt_b}


def run_ecg_mode(mode_name: str, m: int, is_indcpad: bool, ckpt: dict, data: dict):
    batch = N_BLK * m
    folded, bounds, feature_names = ckpt["folded"], ckpt["bounds"], ckpt["feature_names"]
    d_feat = len(feature_names)
    baseline_vec = np.mean(data["X_train"], axis=0)
    immutable = {i for i, f in enumerate(feature_names) if f == "age" or f.startswith("gender")}
    mut = [i for i in range(d_feat) if i not in immutable]

    # Pick an Abnormal arrhythmia test beat
    pos_indices = np.where(data["y_test"] == 1)[0]
    x0 = data["X_test"][pos_indices[0]]

    if is_indcpad:
        total_depth = 20  # 0-depth fused coalition expand! NN(17) + Linear HSIC(2) = 19/20 at RingDim=65536!
        smod, fmod = 38, 48
        act_deg, sig_deg = 13, 13
        enforce_mask = False
    else:
        total_depth = 30  # +1 Enforced Single-Point Mask + 0-depth Fused Expand + 20 NN&Sig + 7 QFF + 1 Pack + 1 margin!
        smod, fmod = 38, 48
        act_deg, sig_deg = 15, 15
        enforce_mask = True

    t0 = time.time()
    params = CCParamsCKKSRNS()
    params.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    params.SetMultiplicativeDepth(total_depth)
    params.SetScalingModSize(smod)
    params.SetFirstModSize(fmod)
    params.SetNumLargeDigits(3)
    params.SetBatchSize(batch)
    params.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
    if is_indcpad:
        params.SetDecryptionNoiseMode(DecryptionNoiseMode.NOISE_FLOODING_DECRYPT)
        params.SetExecutionMode(ExecutionMode.EXEC_EVALUATION)
        params.SetNoiseEstimate(25.0)
        params.SetDesiredPrecision(15)
        params.SetStatisticalSecurity(30)
        params.SetNumAdversarialQueries(1)

    cc = GenCryptoContext(params)
    cc.Enable(PKESchemeFeature.PKE)
    cc.Enable(PKESchemeFeature.KEYSWITCH)
    cc.Enable(PKESchemeFeature.LEVELEDSHE)
    cc.Enable(PKESchemeFeature.ADVANCEDSHE)
    ring_dim = cc.GetRingDimension()
    assert ring_dim == 65536, f"Expected RingDim=65536, got {ring_dim}!"

    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    rot_indices = build_rot_indices(m)
    cc.EvalRotateKeyGen(keys.secretKey, rot_indices)
    t_setup = time.time() - t0

    t0 = time.time()
    rng = np.random.default_rng(42)
    B = rng.binomial(1, 0.5, size=(m, d_feat)).astype(np.float64)
    B[0, :] = 1.0
    for imm in immutable:
        B[:, imm] = 1.0
    B_pm1 = 2.0 * B - 1.0
    for imm in immutable:
        B_pm1[:, imm] = 0.0

    # Fused Layer 1 (0-depth coalition expansion!) + regular BSGS for deeper hidden layers
    enc_layer1 = preencode_fused_coalition_layer1(cc, folded["layers"][0]["W"], folded["layers"][0]["b"], B, baseline_vec, m)
    enc_hidden = [enc_layer1] + [preencode_bsgs_32(cc, l["W"], l["b"], m) for l in folded["layers"][1:-1]]
    out_layer = folded["layers"][-1]

    slot0_mask = [0.0] * batch
    for j in range(d_feat):
        slot0_mask[j * m] = 1.0
    pt_slot0_mask = cc.MakeCKKSPackedPlaintext(slot0_mask)

    sigma_z, sigma_p = 1.0, 0.40
    c1 = 0.5 * (1.0 - math.exp(-2.0 / (sigma_z ** 2)))
    scale_b = (math.sqrt(c1) if not is_indcpad else 1.0) / float(m * (m - 1))
    b_norm_pack = np.zeros(batch, dtype=np.float64)
    for j in range(d_feat):
        b_norm_pack[j * m : (j + 1) * m] = B_pm1[:, j] * scale_b
    pt_b_norm = cc.MakeCKKSPackedPlaintext(b_norm_pack.tolist())
    t_preenc = time.time() - t0

    # 1. CLIENT ENCRYPTS ONLY 1 SINGLE ECG BEAT (20 NUMBERS) -> 1 CIPHERTEXT!
    t0 = time.time()
    x0_sparse = np.zeros(batch, dtype=np.float64)
    for j in range(d_feat):
        x0_sparse[j * m] = float(x0[j])
    ct_x0 = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x0_sparse.tolist()))
    t_enc = time.time() - t0
    upload_mb = len(Serialize(ct_x0, BINARY)) / 1e6

    # 2. SERVER ENFORCES SINGLE-POINT MASKING + 0-DEPTH REPLICATION (Coalition mask B fused into Layer 1!)
    t0 = time.time()
    ct_base_x0 = cc.EvalMult(ct_x0, pt_slot0_mask) if enforce_mask else ct_x0
    ct_x0_rep = ct_base_x0
    step = 1
    while step < m:
        ct_x0_rep = cc.EvalAdd(ct_x0_rep, cc.EvalRotate(ct_x0_rep, -step))
        step *= 2
    ct_Z = ct_x0_rep  # Fused into Layer 1!
    t_expand = time.time() - t0

    Z_plain = B * x0[None, :] + (1.0 - B) * baseline_vec[None, :]
    lg_ex, _ = run_folded_and_profile(folded, Z_plain)
    probs_ex = np_act("sigmoid", lg_ex)

    # 3. SERVER FULL SiLU NN + SIGMOID
    t0 = time.time()
    ct_h = ct_Z
    for lidx, enc_l in enumerate(enc_hidden):
        ct_pre = eval_bsgs_32(cc, ct_h, enc_l, m)
        a, b = bounds[lidx]["safe_a"], bounds[lidx]["safe_b"]
        ct_h = cc.EvalChebyshevFunction(silu_fn, ct_pre, a, b, act_deg)
    ct_y = eval_output_linear_32(cc, ct_h, out_layer["W"], float(out_layer["b"][0]), m)
    la, lb = bounds[-1]["safe_a"], bounds[-1]["safe_b"]
    ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct_y, la, lb, sig_deg)
    t_infer = time.time() - t0

    dec_p = cc.Decrypt(ct_p, keys.secretKey)
    dec_p.SetLength(m)
    probs_he = np.array(dec_p.GetRealPackedValue())
    prob_rmse = float(np.sqrt(np.mean((probs_he - probs_ex) ** 2)))

    # 4. SERVER BINARY-COALITION HSIC (Plaintext pt_b_norm!)
    t0 = time.time()
    if is_indcpad:
        ct_v = zero_depth_center_replicated(cc, ct_p, m)
        ct_dot = intra_block_sum_slot0(cc, cc.EvalMult(ct_v, pt_b_norm), m)
        ct_hsic = cc.EvalMult(ct_dot, ct_dot)
    else:
        gh_x, gh_w = np.polynomial.hermite.hermgauss(4)
        pos = gh_x > 0
        omegas_p = math.sqrt(2.0) * gh_x[pos] / sigma_p
        wts = np.sqrt((gh_w[pos] * 2.0) / math.sqrt(math.pi))
        ct_hsic = None
        for r in range(len(omegas_p)):
            wp, wt = float(omegas_p[r]), float(wts[r])
            freq_span = abs(wp) * 1.3
            c_deg = 7 if freq_span < 3.5 else (11 if freq_span < 6.5 else 13)
            for fn in (lambda t, w=wp, a=wt: a * math.cos(w * t), lambda t, w=wp, a=wt: a * math.sin(w * t)):
                ct_fp = cc.EvalChebyshevFunction(fn, ct_p, -0.15, 1.15, c_deg)
                ct_vp = zero_depth_center_replicated(cc, ct_fp, m)
                ct_dot = intra_block_sum_slot0(cc, cc.EvalMult(ct_vp, pt_b_norm), m)
                ct_sq = cc.EvalMult(ct_dot, ct_dot)
                ct_hsic = ct_sq if ct_hsic is None else cc.EvalAdd(ct_hsic, ct_sq)
    t_hsic = time.time() - t0

    # 5. OUTPUT PACKING + CALIBRATED SERVER DP
    t0 = time.time()
    p0_mask = [1.0] + [0.0] * (batch - 1)
    ct_p0_m = cc.EvalMult(ct_p, cc.MakeCKKSPackedPlaintext(p0_mask))
    dp_p0 = [float(rng.normal(0.0, 0.05))] + [0.0] * (batch - 1)
    ct_p0_dp = cc.EvalAdd(ct_p0_m, cc.MakeCKKSPackedPlaintext(dp_p0))

    dp_h = [0.0] * batch
    for j in range(d_feat):
        dp_h[j * m] = float(rng.normal(0.0, 3.0e-4))
    ct_hsic_dp = cc.EvalAdd(ct_hsic, cc.MakeCKKSPackedPlaintext(dp_h))

    if not is_indcpad:
        h_mask = [0.0] * batch
        for j in range(d_feat):
            h_mask[j * m] = 1.0
        ct_out_1ct = cc.EvalAdd(cc.EvalMult(ct_hsic_dp, cc.MakeCKKSPackedPlaintext(h_mask)), cc.EvalRotate(ct_p0_dp, -1))
        download_mb = len(Serialize(ct_out_1ct, BINARY)) / 1e6
        n_down = 1
    else:
        ct_out_1ct = None
        download_mb = (len(Serialize(ct_p0_dp, BINARY)) + len(Serialize(ct_hsic_dp, BINARY))) / 1e6
        n_down = 2
    t_pack = time.time() - t0

    # 6. DECRYPT
    t0 = time.time()
    dec_c = cc.Decrypt(ct_hsic, keys.secretKey)
    dec_c.SetLength(batch)
    arr_c = np.array(dec_c.GetRealPackedValue())
    he_clean = np.array([arr_c[j * m] for j in range(d_feat)])

    if ct_out_1ct is not None:
        dec_d = cc.Decrypt(ct_out_1ct, keys.secretKey)
        dec_d.SetLength(batch)
        arr_d = np.array(dec_d.GetRealPackedValue())
        p0_dp = float(arr_d[1])
        he_dp = np.array([arr_d[j * m] for j in range(d_feat)])
    else:
        dp0 = cc.Decrypt(ct_p0_dp, keys.secretKey); dp0.SetLength(1); p0_dp = float(dp0.GetRealPackedValue()[0])
        dh = cc.Decrypt(ct_hsic_dp, keys.secretKey); dh.SetLength(batch)
        arr_d = np.array(dh.GetRealPackedValue())
        he_dp = np.array([arr_d[j * m] for j in range(d_feat)])
    t_dec = time.time() - t0

    gold = exact_rbf_hsic_norm(B_pm1, probs_ex, sigma_z=sigma_z, sigma_p=sigma_p)
    g_m = gold[mut]
    g_top5 = set(np.argsort(g_m)[-5:])
    rho_c = float(spearmanr(g_m, he_clean[mut]).statistic)
    t5_c = len(g_top5 & set(np.argsort(he_clean[mut])[-5:])) / 5.0
    mae_c = float(np.mean(np.abs(he_clean[mut] - g_m)))
    rho_d = float(spearmanr(g_m, he_dp[mut]).statistic)
    t5_d = len(g_top5 & set(np.argsort(he_dp[mut])[-5:])) / 5.0

    online_total = t_enc + t_expand + t_infer + t_hsic + t_pack + t_dec
    top5_names = [feature_names[mut[i]] for i in np.argsort(he_clean[mut])[::-1][:5]]
    print(
        f"[{mode_name:18s} | m={m:3d} | IND-CPA^D={str(is_indcpad):5s}] "
        f"Up=1ct({upload_mb:.1f}MB) Down={n_down}ct({download_mb:.1f}MB) | "
        f"Enc={t_enc:.2f}s Exp={t_expand:.2f}s NN+Sig={t_infer:.2f}s HSIC={t_hsic:.2f}s -> TOTAL={online_total:.2f}s | "
        f"RMSE={prob_rmse:.2e} | Rho={rho_c:.4f} (DP {rho_d:.4f}) | Top5={t5_c*100:.0f}% | MAE={mae_c:.2e}",
        flush=True,
    )
    print(f"   Top-5 ECG Arrhythmia Drivers: {top5_names}", flush=True)

    return {
        "mode": mode_name,
        "m": m,
        "ind_cpad": is_indcpad,
        "enforced_single_point_mask": enforce_mask,
        "ring_dim": int(ring_dim),
        "depth": total_depth,
        "hsic_level": int(ct_hsic.GetLevel()),
        "upload_cts": 1,
        "upload_mb": round(upload_mb, 2),
        "download_cts": n_down,
        "download_mb": round(download_mb, 2),
        "timings_sec": {
            "offline_setup": round(t_setup, 2),
            "offline_preencode": round(t_preenc, 2),
            "client_encrypt_1ct": round(t_enc, 2),
            "server_expand": round(t_expand, 2),
            "server_nn_sigmoid": round(t_infer, 2),
            "server_hsic": round(t_hsic, 2),
            "server_pack_dp": round(t_pack, 2),
            "client_decrypt": round(t_dec, 2),
            "online_total_1_beat": round(online_total, 2),
        },
        "fidelity": {
            "prob_rmse": prob_rmse,
            "p0_exact": float(probs_ex[0]),
            "p0_he": float(probs_he[0]),
            "p0_he_dp": p0_dp,
            "clean_spearman_vs_rbf": rho_c,
            "clean_top5_overlap": t5_c,
            "clean_scale_mae": mae_c,
            "dp_spearman_vs_rbf": rho_d,
            "dp_top5_overlap": t5_d,
        },
        "top5_features": top5_names,
    }


def main():
    ckpt = torch.load(CKPT_PATH, weights_only=False)
    data = load_and_split_ecg(ckpt["seed"])
    print(f"=== EXP-007C: Live OpenFHE 128-bit on Leipzig ECG (N_BLK=32, BSGS 4x8, DP-SGD eps={ckpt['dp_sgd']['epsilon_total_conservative']:.2f}) ===", flush=True)

    runs = [
        run_ecg_mode("ECG_1ct_QFF_m64", m=64, is_indcpad=False, ckpt=ckpt, data=data),
        run_ecg_mode("ECG_1ct_QFF_m512", m=512, is_indcpad=False, ckpt=ckpt, data=data),
        run_ecg_mode("ECG_1ct_INDCPAD", m=64, is_indcpad=True, ckpt=ckpt, data=data),
    ]
    out_p = OUT_DIR / "ecg_openfhe_live_reports.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"experiment": "EXP-007C_ecg_openfhe_128bit", "runs": runs}, f, indent=2)
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
