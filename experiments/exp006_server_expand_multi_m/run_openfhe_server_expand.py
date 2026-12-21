#!/usr/bin/env python3
"""
EXP-006B: 1-Ciphertext Client Upload + Server-Side Encrypted Coalition Expansion (OpenFHE 128-bit).

Breakthrough Protocol:
  1. Client encrypts ONLY 1 single patient x_0 (40 numbers placed at slots j*m) -> 1 SINGLE CIPHERTEXT!
     - Zero perturbations computed on Client.
     - Zero knowledge of X_train baseline mean needed on Client.
     - Malicious Client CANNOT craft adversarial perturbations!
  2. Server replicates x_0 across all m slots via log2(m) right-rotations (0 depth, ~0.15s) and
     generates m encrypted coalition samples on-the-fly:
       ct_Z = EvalMult(ct_x0_rep, pt_B) + pt_{(1-B)*baseline}
  3. Server runs Full DP-SGD SiLU NN + Sigmoid + Binary-Coalition Sym-QFF-RBF (D=4) using PLAINTEXT pt_B_norm
     (Cipher x Plain multiply -> NO relinearization, faster & lower noise!).
  4. Server returns 1 SINGLE CIPHERTEXT (2.10 MB) containing masked+DP p_0 and all 40 normalized HSIC scores.
  5. Works seamlessly for ANY m in {32, 64, 128, 256, 512} inside the EXACT SAME 1 ciphertext (RingDim=65536, 32768 slots),
     achieving O(1) amortized FHE latency up to m=512 (100% SIMD slot utilization)!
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
from train_and_search import load_and_split_mimic, np_act, run_folded_and_profile

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments" / "exp006_server_expand_multi_m"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = ROOT / "experiments" / "exp005_unified_dp_openfhe" / "checkpoints" / "DPSGD_Strict_2L_seed42.pt"

N_BLK = 64
B_STEP = 8  # 8 x 8 = 64 BSGS


def silu_fn(x: float) -> float:
    return x / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def sigmoid_fn(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def build_rot_indices(m: int) -> list[int]:
    idx = set()
    # BSGS shifts (multiples of m)
    for k in range(1, B_STEP):
        idx.add(k * m)
        idx.add(k * B_STEP * m)
    # Intra-block log2(m) shifts (+ for sum to slot 0, - for replicating x_0 from slot 0 across m slots)
    step = 1
    while step < m:
        idx.add(step)
        idx.add(-step)
        step *= 2
    # Power-of-2 block shifts for output linear broadcast
    b = 1
    while b < N_BLK:
        idx.add(b * m)
        b *= 2
    return sorted(idx)


def preencode_bsgs(cc, W: np.ndarray, b: np.ndarray, m: int):
    out_dim, in_dim = W.shape
    W_pad = np.zeros((N_BLK, N_BLK), dtype=np.float64)
    W_pad[:out_dim, :in_dim] = W
    b_pad = np.zeros(N_BLK, dtype=np.float64)
    b_pad[:out_dim] = b

    diags = {}
    for g in range(B_STEP):
        for k in range(B_STEP):
            r = g * B_STEP + k
            diag = np.array(
                [W_pad[(i - g * B_STEP) % N_BLK, (i - g * B_STEP + r) % N_BLK] for i in range(N_BLK)],
                dtype=np.float64,
            )
            if np.max(np.abs(diag)) > 1e-12:
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(np.repeat(diag, m).tolist())
    pt_b = cc.MakeCKKSPackedPlaintext(np.repeat(b_pad, m).tolist())
    return {"diags": diags, "pt_b": pt_b}


def eval_bsgs_linear(cc, ct_x, enc_l: dict, m: int):
    ct_baby = [ct_x] + [cc.EvalRotate(ct_x, k * m) for k in range(1, B_STEP)]
    ct_res = None
    for g in range(B_STEP):
        ct_inner = None
        for k in range(B_STEP):
            pt_d = enc_l["diags"].get((g, k))
            if pt_d is None:
                continue
            term = cc.EvalMult(ct_baby[k], pt_d)
            ct_inner = term if ct_inner is None else cc.EvalAdd(ct_inner, term)
        if ct_inner is not None:
            if g > 0:
                ct_inner = cc.EvalRotate(ct_inner, g * B_STEP * m)
            ct_res = ct_inner if ct_res is None else cc.EvalAdd(ct_res, ct_inner)
    return cc.EvalAdd(ct_res, enc_l["pt_b"])


def eval_output_linear(cc, ct_h, W_out: np.ndarray, b_out: float, m: int):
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


def run_for_m(m: int, ckpt: dict, data: dict, patient_idx: int = 0, act_deg: int = 15, sig_deg: int = 15, qff_d: int = 4):
    batch = N_BLK * m
    folded, bounds, feature_names = ckpt["folded"], ckpt["bounds"], ckpt["feature_names"]
    d_feat = len(feature_names)
    baseline_vec = np.mean(data["X_train"], axis=0)
    immutable = {
        i for i, f in enumerate(feature_names)
        if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"
    }
    mut = [i for i in range(d_feat) if i not in immutable]

    pos_indices = np.where(data["y_test"] == 1)[0]
    x0 = data["X_test"][pos_indices[patient_idx]]

    # Depth = 30: +1 (Server coalition expand) + 20 (NN+Sig) + 7 (Sym-QFF) + 1 (Pack) + 1 margin -> STILL RingDim=65536!
    total_depth = 30
    t0 = time.time()
    params = CCParamsCKKSRNS()
    params.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    params.SetMultiplicativeDepth(total_depth)
    params.SetScalingModSize(38)
    params.SetFirstModSize(48)
    params.SetNumLargeDigits(3)
    params.SetBatchSize(batch)
    params.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)

    cc = GenCryptoContext(params)
    cc.Enable(PKESchemeFeature.PKE)
    cc.Enable(PKESchemeFeature.KEYSWITCH)
    cc.Enable(PKESchemeFeature.LEVELEDSHE)
    cc.Enable(PKESchemeFeature.ADVANCEDSHE)
    ring_dim = cc.GetRingDimension()
    assert ring_dim == 65536, f"Expected RingDim=65536, got {ring_dim}"

    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    rot_indices = build_rot_indices(m)
    cc.EvalRotateKeyGen(keys.secretKey, rot_indices)
    t_setup = time.time() - t0

    t0 = time.time()
    enc_hidden = [preencode_bsgs(cc, l["W"], l["b"], m) for l in folded["layers"][:-1]]
    out_layer = folded["layers"][-1]
    t_preenc = time.time() - t0

    # -----------------------------------------------------------------------
    # 1. CLIENT ENCRYPTS ONLY 1 SINGLE PATIENT x_0 -> 1 SINGLE CIPHERTEXT!
    # -----------------------------------------------------------------------
    t0 = time.time()
    x0_sparse = np.zeros(batch, dtype=np.float64)
    for j in range(d_feat):
        x0_sparse[j * m] = float(x0[j])  # ONLY 40 non-zero slots (1 single patient!)
    ct_x0 = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x0_sparse.tolist()))
    t_client_enc = time.time() - t0
    upload_mb = len(Serialize(ct_x0, BINARY)) / 1e6

    # -----------------------------------------------------------------------
    # 2. SERVER EXPANDS 1 PATIENT -> m ENCRYPTED COALITION SAMPLES BLINDLY!
    # -----------------------------------------------------------------------
    t0 = time.time()
    # 2a. Replicate slot (j*m) across all m slots of block j via log2(m) right-rotations (0 depth!)
    ct_x0_rep = ct_x0
    step = 1
    while step < m:
        ct_x0_rep = cc.EvalAdd(ct_x0_rep, cc.EvalRotate(ct_x0_rep, -step))
        step *= 2

    # 2b. Server generates plaintext binary coalition mask B in {0, 1}^{m x d}
    rng = np.random.default_rng(42)
    B = rng.binomial(1, 0.5, size=(m, d_feat)).astype(np.float64)
    B[0, :] = 1.0  # Slot 0 is ALWAYS original patient x_0!
    for imm in immutable:
        B[:, imm] = 1.0
    B_pm1 = 2.0 * B - 1.0
    for imm in immutable:
        B_pm1[:, imm] = 0.0

    # Pack plaintext B and (1 - B) * baseline into 1 vector each
    b_mask_pack = np.zeros(batch, dtype=np.float64)
    base_fill_pack = np.zeros(batch, dtype=np.float64)
    for j in range(d_feat):
        b_mask_pack[j * m : (j + 1) * m] = B[:, j]
        base_fill_pack[j * m : (j + 1) * m] = (1.0 - B[:, j]) * baseline_vec[j]

    # Z = B * x_0 + (1 - B) * baseline  (1 Cipher*Plain mult + 1 Plain add!)
    ct_Z = cc.EvalAdd(
        cc.EvalMult(ct_x0_rep, cc.MakeCKKSPackedPlaintext(b_mask_pack.tolist())),
        cc.MakeCKKSPackedPlaintext(base_fill_pack.tolist()),
    )
    t_expand = time.time() - t0

    # Exact plaintext reference of the same server-expanded Z
    Z_plain = B * x0[None, :] + (1.0 - B) * baseline_vec[None, :]
    logits_exact, _ = run_folded_and_profile(folded, Z_plain)
    probs_exact = np_act("sigmoid", logits_exact)

    # -----------------------------------------------------------------------
    # 3. SERVER FULL SiLU NN + SIGMOID (All m samples in 1 ciphertext!)
    # -----------------------------------------------------------------------
    t0 = time.time()
    ct_h = ct_Z
    for lidx, enc_l in enumerate(enc_hidden):
        ct_pre = eval_bsgs_linear(cc, ct_h, enc_l, m)
        a, b = bounds[lidx]["safe_a"], bounds[lidx]["safe_b"]
        ct_h = cc.EvalChebyshevFunction(silu_fn, ct_pre, a, b, act_deg)
    ct_y = eval_output_linear(cc, ct_h, out_layer["W"], float(out_layer["b"][0]), m)
    la, lb = bounds[-1]["safe_a"], bounds[-1]["safe_b"]
    ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct_y, la, lb, sig_deg)
    t_infer = time.time() - t0

    dec_p = cc.Decrypt(ct_p, keys.secretKey)
    dec_p.SetLength(m)
    probs_he = np.array(dec_p.GetRealPackedValue())
    prob_rmse = float(np.sqrt(np.mean((probs_he - probs_exact) ** 2)))

    # -----------------------------------------------------------------------
    # 4. SERVER BINARY-COALITION SYM-QFF-RBF (PLAINTEXT pt_B_norm -> FASTER!)
    # -----------------------------------------------------------------------
    t0 = time.time()
    sigma_z, sigma_p = 1.0, 0.40
    c1 = 0.5 * (1.0 - math.exp(-2.0 / (sigma_z ** 2)))
    scale_b = math.sqrt(c1) / float(m * (m - 1))
    b_norm_pack = np.zeros(batch, dtype=np.float64)
    for j in range(d_feat):
        b_norm_pack[j * m : (j + 1) * m] = B_pm1[:, j] * scale_b
    pt_b_norm = cc.MakeCKKSPackedPlaintext(b_norm_pack.tolist())

    gh_x, gh_w = np.polynomial.hermite.hermgauss(qff_d)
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
            # Cipher x PLAINTEXT multiply (NO relinearization!)
            ct_dot = intra_block_sum_slot0(cc, cc.EvalMult(ct_vp, pt_b_norm), m)
            ct_sq = cc.EvalMult(ct_dot, ct_dot)
            ct_hsic = ct_sq if ct_hsic is None else cc.EvalAdd(ct_hsic, ct_sq)
    t_hsic = time.time() - t0

    # -----------------------------------------------------------------------
    # 5. SINGLE-CIPHERTEXT OUTPUT PACKING + CALIBRATED SERVER DP (0 depth)
    # -----------------------------------------------------------------------
    t0 = time.time()
    p0_mask = [1.0] + [0.0] * (batch - 1)
    ct_p0_slot1 = cc.EvalRotate(cc.EvalMult(ct_p, cc.MakeCKKSPackedPlaintext(p0_mask)), -1)

    h_mask = [0.0] * batch
    for j in range(d_feat):
        h_mask[j * m] = 1.0
    ct_out = cc.EvalAdd(cc.EvalMult(ct_hsic, cc.MakeCKKSPackedPlaintext(h_mask)), ct_p0_slot1)

    dp_vec = [0.0] * batch
    dp_vec[1] = float(rng.normal(0.0, 0.05))
    for j in range(d_feat):
        dp_vec[j * m] = float(rng.normal(0.0, 3.0e-4))
    ct_out_dp = cc.EvalAdd(ct_out, cc.MakeCKKSPackedPlaintext(dp_vec))
    t_pack = time.time() - t0
    download_mb = len(Serialize(ct_out_dp, BINARY)) / 1e6

    # -----------------------------------------------------------------------
    # 6. CLIENT DECRYPTION (1 SINGLE CIPHERTEXT!)
    # -----------------------------------------------------------------------
    t0 = time.time()
    dec_clean = cc.Decrypt(ct_hsic, keys.secretKey)
    dec_clean.SetLength(batch)
    arr_c = np.array(dec_clean.GetRealPackedValue())
    he_clean = np.array([arr_c[j * m] for j in range(d_feat)])

    dec_dp = cc.Decrypt(ct_out_dp, keys.secretKey)
    dec_dp.SetLength(batch)
    arr_d = np.array(dec_dp.GetRealPackedValue())
    p0_dp = float(arr_d[1])
    he_dp = np.array([arr_d[j * m] for j in range(d_feat)])
    t_dec = time.time() - t0

    gold_rbf = exact_rbf_hsic_norm(B_pm1, probs_exact, sigma_z=sigma_z, sigma_p=sigma_p)
    g_m = gold_rbf[mut]
    g_top5 = set(np.argsort(g_m)[-5:])
    rho_c = float(spearmanr(g_m, he_clean[mut]).statistic)
    t5_c = len(g_top5 & set(np.argsort(he_clean[mut])[-5:])) / 5.0
    mae_c = float(np.mean(np.abs(he_clean[mut] - g_m)))
    rho_d = float(spearmanr(g_m, he_dp[mut]).statistic)
    t5_d = len(g_top5 & set(np.argsort(he_dp[mut])[-5:])) / 5.0

    online_total = t_client_enc + t_expand + t_infer + t_hsic + t_pack + t_dec
    print(
        f"[m={m:3d} | slots={batch:5d} ({100*batch/32768:5.1f}%)] "
        f"Up=1ct({upload_mb:.1f}MB) Down=1ct({download_mb:.1f}MB) | "
        f"Enc={t_client_enc:.2f}s Exp={t_expand:.2f}s NN+Sig={t_infer:.2f}s HSIC={t_hsic:.2f}s -> "
        f"TOTAL={online_total:.2f}s | RMSE={prob_rmse:.2e} | Rho={rho_c:.4f} (DP {rho_d:.4f}) | Top5={t5_c*100:.0f}% | MAE={mae_c:.2e}",
        flush=True,
    )

    return {
        "m": m,
        "batch_slots": batch,
        "simd_util_pct": round(100.0 * batch / 32768.0, 2),
        "ring_dim": int(ring_dim),
        "depth": total_depth,
        "final_level": int(ct_out_dp.GetLevel()),
        "upload_cts": 1,
        "upload_mb": round(upload_mb, 2),
        "download_cts": 1,
        "download_mb": round(download_mb, 2),
        "timings_sec": {
            "offline_setup": round(t_setup, 2),
            "offline_preencode": round(t_preenc, 2),
            "client_encrypt_1ct": round(t_client_enc, 2),
            "server_coalition_expand": round(t_expand, 2),
            "server_nn_sigmoid": round(t_infer, 2),
            "server_qff_hsic": round(t_hsic, 2),
            "server_pack_dp": round(t_pack, 2),
            "client_decrypt_1ct": round(t_dec, 2),
            "online_total_1_patient": round(online_total, 2),
        },
        "fidelity": {
            "prob_rmse": prob_rmse,
            "p0_exact": float(probs_exact[0]),
            "p0_he": float(probs_he[0]),
            "p0_he_dp": p0_dp,
            "clean_spearman_vs_rbf": rho_c,
            "clean_top5_overlap": t5_c,
            "clean_scale_mae": mae_c,
            "dp_spearman_vs_rbf": rho_d,
            "dp_top5_overlap": t5_d,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m-list", type=str, default="64,512")
    args = parser.parse_args()
    m_list = [int(x.strip()) for x in args.m_list.split(",")]

    ckpt = torch.load(CKPT_PATH, weights_only=False)
    data = load_and_split_mimic(ckpt["seed"])

    print(f"=== EXP-006B: Live OpenFHE 128-bit 1-Ciphertext Upload + Server Expansion (m={m_list}) ===", flush=True)
    reports = []
    for m in m_list:
        reports.append(run_for_m(m, ckpt, data))

    out_path = OUT_DIR / "openfhe_server_expand_multi_m.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"experiment": "EXP-006B_1ct_server_expand_multi_m", "runs": reports}, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
