#!/usr/bin/env python3
"""
EXP-005B & 005C: Unified End-to-End OpenFHE 128-bit Engine (DP-SGD Model + Coalition-Mask Exact QFF-RBF HSIC + IND-CPA^D).

Architectural Highlights:
  1. Uses DP-SGD trained model (epsilon=5.08, delta=1e-5, strictly No-BatchNorm).
  2. Binary Coalition Mask Perturbations (Novello et al., 2022):
     Z = B * x_0 + (1 - B) * x_baseline, B in {0, 1}^{m x d}, B[0] = 1 (patient x_0).
  3. Exact Binary-Mask Kernel Theorem:
     On feature side b in {-1, +1}, RBF kernel K_b = c0*11^T + c1*b*b^T is EXACTLY LINEAR!
     -> Client uploads ONLY 2 CIPHERTEXTS TOTAL: [Z] (for NN) and [sqrt(c1)*B_pm1] (for HSIC)!
     -> Server QFF-RBF(D=4) computes ONLY 4 dot products (down from 64 -> 16x speedup over naive QFF!).
  4. Zero-Depth Normalization & Calibrated Server DP Noise directly in exact empirical [0, 1] HSIC scale.
  5. Supports BOTH:
     - mode="coalition_qff" (Full deg=15 SiLU+Sigmoid + Binary-Coalition Sym-QFF-RBF D=4, Depth=29, RingDim=65536)
     - mode="coalition_indcpad" (TRUE IND-CPA^D NOISE_FLOODING_DECRYPT at Depth=20, RingDim=65536, zero swap!)
"""

import argparse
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
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp002_bounded_openfhe")
from train_and_search import load_and_split_mimic, np_act, run_folded_and_profile
from run_openfhe_block_simd import (
    BATCH,
    M,
    N_BLK,
    build_rot_indices,
    eval_bsgs_linear,
    eval_output_linear,
    intra_block_dot_slot0,
    preencode_bsgs_layer,
    sigmoid_fn,
    silu_fn,
    zero_depth_center_replicated,
)

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments" / "exp005_unified_dp_openfhe"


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(OUT_DIR / "checkpoints" / "DPSGD_Strict_2L_seed42.pt"))
    parser.add_argument("--mode", type=str, default="coalition_qff", choices=["coalition_qff", "coalition_indcpad"])
    parser.add_argument("--act-deg", type=int, default=15)
    parser.add_argument("--sig-deg", type=int, default=15)
    parser.add_argument("--qff-d", type=int, default=4)
    parser.add_argument("--dp-sigma-p", type=float, default=0.05)
    parser.add_argument("--dp-sigma-hsic", type=float, default=3.0e-4)
    parser.add_argument("--patient-idx", type=int, default=0)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, weights_only=False)
    folded = ckpt["folded"]
    bounds = ckpt["bounds"]
    feature_names = ckpt["feature_names"]
    d_feat = len(feature_names)
    data = load_and_split_mimic(ckpt["seed"])
    baseline_vec = np.mean(data["X_train"], axis=0)

    immutable = {
        i for i, f in enumerate(feature_names)
        if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"
    }
    mut = [i for i in range(d_feat) if i not in immutable]

    # Pick a high-risk positive test patient if patient_idx == 0 so mortality drivers are vivid
    pos_indices = np.where(data["y_test"] == 1)[0]
    x0 = data["X_test"][pos_indices[args.patient_idx]]

    # Generate Binary Coalition Mask B in {0, 1}, B[0] = 1 (original patient x0)
    rng = np.random.default_rng(42)
    B = rng.binomial(1, 0.5, size=(M, d_feat)).astype(np.float64)
    B[0, :] = 1.0
    for imm in immutable:
        B[:, imm] = 1.0
    B_pm1 = 2.0 * B - 1.0
    for imm in immutable:
        B_pm1[:, imm] = 0.0

    Z = B * x0[None, :] + (1.0 - B) * baseline_vec[None, :]
    logits_exact, _ = run_folded_and_profile(folded, Z)
    probs_exact = np_act("sigmoid", logits_exact)

    sigma_z, sigma_p = 1.0, 0.40
    c1 = 0.5 * (1.0 - math.exp(-2.0 / (sigma_z ** 2)))
    sqrt_c1 = math.sqrt(c1)
    norm_factor = float((M ** 2) * ((M - 1) ** 2))
    # Fold 1/(M*(M-1)) into B_client directly (0 server depth! Output is IMMEDIATELY normalized after squaring!)
    inv_sqrt_norm = 1.0 / float(M * (M - 1))

    is_indcpad = args.mode == "coalition_indcpad"
    if is_indcpad:
        total_depth = 20  # Fits strictly inside RingDim=65536 WITH NOISE_FLOODING_DECRYPT (IND-CPA^D)!
    else:
        total_depth = 29  # 20 (NN+Sig) + 7 (Sym-QFF) + 1 (Pack mask) + 1 margin, stays at RingDim=65536!

    print(f"=== Unified OpenFHE 128-bit Coalition-HSIC (mode={args.mode}, IND-CPA^D={is_indcpad}) ===", flush=True)
    print(f"Model: {ckpt['arch_name']} (DP-SGD eps={ckpt.get('dp_sgd', {}).get('epsilon_total_conservative', 'N/A'):.2f})", flush=True)

    # 1. OpenFHE Setup
    t0 = time.time()
    params = CCParamsCKKSRNS()
    params.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    params.SetMultiplicativeDepth(total_depth)
    params.SetScalingModSize(38)
    params.SetFirstModSize(48)
    params.SetNumLargeDigits(3)
    params.SetBatchSize(BATCH)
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
    assert ring_dim <= 65536, f"RingDim jumped to {ring_dim}!"

    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    rot_indices = build_rot_indices()
    cc.EvalRotateKeyGen(keys.secretKey, rot_indices)
    t_setup = time.time() - t0
    print(f"[Setup] HEStd_128_classic | RingDim={ring_dim} | Depth={total_depth} | IND-CPA^D={is_indcpad} | Time={t_setup:.2f}s", flush=True)

    t0 = time.time()
    enc_hidden = [preencode_bsgs_layer(cc, l["W"], l["b"]) for l in folded["layers"][:-1]]
    out_layer = folded["layers"][-1]
    t_preenc = time.time() - t0

    # 2. Client Encryption: ONLY 2 CIPHERTEXTS TOTAL! ([Z] + [normalized binary mask])
    t0 = time.time()
    x_pack = np.zeros(BATCH, dtype=np.float64)
    b_pack = np.zeros(BATCH, dtype=np.float64)
    for j in range(d_feat):
        x_pack[j * M : (j + 1) * M] = Z[:, j]
        # Fold sqrt(c1) / (M*(M-1)) at client -> 0 server depth & exact normalized HSIC!
        scale_b = sqrt_c1 * inv_sqrt_norm if not is_indcpad else inv_sqrt_norm
        b_pack[j * M : (j + 1) * M] = B_pm1[:, j] * scale_b

    ct_x = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x_pack.tolist()))
    ct_b = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(b_pack.tolist()))
    t_enc = time.time() - t0
    print(f"[Client Encrypt] ONLY 2 ciphertexts ([Z] + [B_norm]) in {t_enc:.2f}s", flush=True)

    # 3. Server Full-NN Inference + Sigmoid
    t0 = time.time()
    ct_h = ct_x
    for lidx, enc_l in enumerate(enc_hidden):
        ct_pre = eval_bsgs_linear(cc, ct_h, enc_l)
        a, b = bounds[lidx]["safe_a"], bounds[lidx]["safe_b"]
        ct_h = cc.EvalChebyshevFunction(silu_fn, ct_pre, a, b, args.act_deg)
    ct_y = eval_output_linear(cc, ct_h, out_layer["W"], float(out_layer["b"][0]))
    la, lb = bounds[-1]["safe_a"], bounds[-1]["safe_b"]
    ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct_y, la, lb, args.sig_deg)
    t_infer = time.time() - t0

    dec_p = cc.Decrypt(ct_p, keys.secretKey)
    dec_p.SetLength(M)
    probs_he = np.array(dec_p.GetRealPackedValue())
    prob_rmse = float(np.sqrt(np.mean((probs_he - probs_exact) ** 2)))
    print(f"[Server Inference] Full SiLU NN + Sigmoid(deg={args.act_deg},{args.sig_deg}) in {t_infer:.2f}s | level={ct_p.GetLevel()}/{total_depth} | Prob RMSE={prob_rmse:.2e} | p0(HE)={probs_he[0]:.4f} vs Exact={probs_exact[0]:.4f}", flush=True)

    # 4. Server Ultra-Fast Binary-Coalition HSIC!
    t0 = time.time()
    if is_indcpad:
        # Linear Coalition HSIC (2 levels: level 17 -> 19, fits strictly inside Depth=20 IND-CPA^D!)
        ct_v = zero_depth_center_replicated(cc, ct_p)
        ct_dot = intra_block_dot_slot0(cc, cc.EvalMult(ct_v, ct_b))  # level 18
        ct_hsic = cc.EvalMult(ct_dot, ct_dot)                        # level 19 (already normalized!)
        t_hsic = time.time() - t0
        hsic_label = "Coalition_Linear_INDCPAD"
    else:
        # Exact Binary-Mask + Sym-QFF-RBF (ONLY D=4 dot products instead of 16 -> ~4.5s!)
        D = args.qff_d
        gh_x, gh_w = np.polynomial.hermite.hermgauss(D)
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
                ct_vp = zero_depth_center_replicated(cc, ct_fp)
                ct_dot = intra_block_dot_slot0(cc, cc.EvalMult(ct_b, ct_vp))
                ct_sq = cc.EvalMult(ct_dot, ct_dot)
                ct_hsic = ct_sq if ct_hsic is None else cc.EvalAdd(ct_hsic, ct_sq)
        t_hsic = time.time() - t0
        hsic_label = f"Coalition_SymQFF_RBF_D{D}"

    print(f"[Server HSIC] {hsic_label} done in {t_hsic:.2f}s (level={ct_hsic.GetLevel()}/{total_depth})", flush=True)

    # 5. Calibrated DP Noise Injection (0 depth) + Masking p_0 (1 level)
    t0 = time.time()
    p0_mask = [1.0] + [0.0] * (BATCH - 1)
    ct_p0_masked = cc.EvalMult(ct_p, cc.MakeCKKSPackedPlaintext(p0_mask))  # deletes m-1 perturbations!

    dp_p0 = [float(rng.normal(0.0, args.dp_sigma_p))] + [0.0] * (BATCH - 1)
    ct_p0_dp = cc.EvalAdd(ct_p0_masked, cc.MakeCKKSPackedPlaintext(dp_p0))

    dp_h = [0.0] * BATCH
    for j in range(d_feat):
        dp_h[j * M] = float(rng.normal(0.0, args.dp_sigma_hsic))
    ct_hsic_dp = cc.EvalAdd(ct_hsic, cc.MakeCKKSPackedPlaintext(dp_h))

    if not is_indcpad:
        # Pack into 1 single output ciphertext (uses 1 extra level -> 27/28)
        h_mask = [0.0] * BATCH
        for j in range(d_feat):
            h_mask[j * M] = 1.0
        ct_out_1ct = cc.EvalAdd(
            cc.EvalMult(ct_hsic_dp, cc.MakeCKKSPackedPlaintext(h_mask)),
            cc.EvalRotate(ct_p0_dp, -1),
        )
        n_out_cts = 1
    else:
        # In tight Depth=20 IND-CPA^D mode, return 2 compact cts (ct_p0_dp at L=18, ct_hsic_dp at L=19) to save 1 level!
        ct_out_1ct = None
        n_out_cts = 2
    t_pack = time.time() - t0

    # 6. Client Decryption (with NOISE_FLOODING_DECRYPT active in IND-CPA^D mode!)
    t0 = time.time()
    dec_h_clean = cc.Decrypt(ct_hsic, keys.secretKey)
    dec_h_clean.SetLength(BATCH)
    arr_clean = np.array(dec_h_clean.GetRealPackedValue())
    he_scores_clean = np.array([arr_clean[j * M] for j in range(d_feat)])

    if ct_out_1ct is not None:
        dec_out = cc.Decrypt(ct_out_1ct, keys.secretKey)
        dec_out.SetLength(BATCH)
        arr_out = np.array(dec_out.GetRealPackedValue())
        p0_dp_val = float(arr_out[1])
        he_scores_dp = np.array([arr_out[j * M] for j in range(d_feat)])
    else:
        dec_p0 = cc.Decrypt(ct_p0_dp, keys.secretKey)
        dec_p0.SetLength(1)
        p0_dp_val = float(dec_p0.GetRealPackedValue()[0])
        dec_hd = cc.Decrypt(ct_hsic_dp, keys.secretKey)
        dec_hd.SetLength(BATCH)
        arr_hd = np.array(dec_hd.GetRealPackedValue())
        he_scores_dp = np.array([arr_hd[j * M] for j in range(d_feat)])
    t_dec = time.time() - t0

    gold_rbf = exact_rbf_hsic_norm(B_pm1, probs_exact, sigma_z=sigma_z, sigma_p=sigma_p)
    g_m = gold_rbf[mut]
    g_top5 = set(np.argsort(g_m)[-5:])

    rho_c = float(spearmanr(g_m, he_scores_clean[mut]).statistic)
    tau_c = float(kendalltau(g_m, he_scores_clean[mut]).statistic)
    t5_c = len(g_top5 & set(np.argsort(he_scores_clean[mut])[-5:])) / 5.0
    mae_c = float(np.mean(np.abs(he_scores_clean[mut] - g_m)))

    rho_dp = float(spearmanr(g_m, he_scores_dp[mut]).statistic)
    t5_dp = len(g_top5 & set(np.argsort(he_scores_dp[mut])[-5:])) / 5.0

    total_online = t_enc + t_infer + t_hsic + t_pack + t_dec
    print(f"  [Clean {hsic_label}] vs Exact RBF -> Spearman={rho_c:.4f} | Kendall={tau_c:.4f} | Top-5={t5_c*100:.0f}% | Abs Scale MAE={mae_c:.2e}", flush=True)
    print(f"  [DP    {hsic_label}] vs Exact RBF -> Spearman={rho_dp:.4f} | Top-5={t5_dp*100:.0f}%", flush=True)
    print(f"  [TOTAL ONLINE 1-PATIENT LATENCY (2 CPU cores)] = {total_online:.2f}s (Upload=2 cts, Download={n_out_cts} ct(s))", flush=True)

    top5_idx = [mut[i] for i in np.argsort(he_scores_clean[mut])[::-1][:5]]
    for rank, fidx in enumerate(top5_idx, 1):
        print(f"    {rank}. {feature_names[fidx]:20s} | HE={he_scores_clean[fidx]:.6f} | ExactRBF={gold_rbf[fidx]:.6f} | HE+DP={he_scores_dp[fidx]:.6f}")

    report = {
        "mode": args.mode,
        "ind_cpad_noise_flooding": is_indcpad,
        "dp_sgd_train": ckpt.get("dp_sgd", {}),
        "crypto_params": {
            "security_level": "HEStd_128_classic",
            "ring_dim": int(ring_dim),
            "depth": total_depth,
            "infer_level": int(ct_p.GetLevel()),
            "hsic_level": int(ct_hsic.GetLevel()),
            "upload_cts": 2,
            "download_cts": n_out_cts,
            "dp_sigma_p": args.dp_sigma_p,
            "dp_sigma_hsic": args.dp_sigma_hsic,
        },
        "fidelity": {
            "prob_rmse_64": prob_rmse,
            "p0_exact": float(probs_exact[0]),
            "p0_he": float(probs_he[0]),
            "p0_he_dp": p0_dp_val,
            "clean_spearman_vs_rbf": rho_c,
            "clean_kendall_vs_rbf": tau_c,
            "clean_top5_overlap": t5_c,
            "clean_abs_scale_mae_vs_rbf": mae_c,
            "dp_spearman_vs_rbf": rho_dp,
            "dp_top5_overlap": t5_dp,
        },
        "timings_sec": {
            "offline_setup": round(t_setup, 2),
            "offline_preencode": round(t_preenc, 2),
            "online_encrypt_2cts": round(t_enc, 2),
            "online_server_nn_sigmoid": round(t_infer, 2),
            "online_server_hsic": round(t_hsic, 2),
            "online_pack_dp": round(t_pack, 2),
            "online_decrypt": round(t_dec, 2),
            "online_total_1_patient": round(total_online, 2),
        },
        "top5_features": [feature_names[i] for i in top5_idx],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
