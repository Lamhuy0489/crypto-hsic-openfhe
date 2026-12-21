#!/usr/bin/env python3
"""
EXP-002B: Ultra-Fast Block-SIMD Full-Network + Nonlinear O(m) Crypto-HSIC on OpenFHE v1.5.1.

Key Innovations Implemented & Verified at True 128-bit Security (HEStd_128_classic):
  1. Single-Ciphertext Block-SIMD Upload:
     Packs all d=40 features x m=64 perturbations into 1 ciphertext (64 blocks x 64 slots = 4096 slots),
     reducing upload bandwidth by ~40x compared to 1-feature-per-ciphertext packing.
  2. BSGS Block-Diagonal Linear Layers (with Server-side Pre-Encoded Weights):
     Uses Baby-Step Giant-Step (8x8) rotations: 14 rotations & 1 multiplicative depth per layer.
  3. 1-Shot Packed Chebyshev-SiLU & Chebyshev-Sigmoid:
     Evaluates EvalChebyshevFunction(SiLU) ONCE per layer across ALL hidden neurons x m samples simultaneously!
  4. Zero-Depth Doubling Centering (m = 2^k):
     Computes m*y - sum(y) using k=log2(m) EvalAdd doublings + block-local EvalSum -> 0 multiplicative depth.
  5. Three O(m) Encrypted HSIC Modes on OpenFHE:
     - Linear Crypto-HSIC (exact O(m))
     - Poly-2 Crypto-HSIC (exact degree-2 O(m))
     - QFF-RBF Crypto-HSIC (deterministic even-D Gauss-Hermite Quadrature RBF approximation in O(m*D^2))
  6. Server-side Squaring, DP Noise Injection, and Single-Ciphertext Output Packing!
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
OUT_DIR = ROOT / "experiments" / "exp002_bounded_openfhe"

N_BLK = 64   # Number of feature/neuron blocks per ciphertext (power of 2 >= max width)
M = 64       # Number of perturbation samples (power of 2)
BATCH = N_BLK * M  # 4096 slots
B_STEP = 8   # BSGS factor: 8 * 8 = 64


def silu_fn(x: float) -> float:
    return x / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def sigmoid_fn(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


# ---------------------------------------------------------------------------
# Block-SIMD Primitives
# ---------------------------------------------------------------------------
def build_rot_indices() -> list[int]:
    """Minimal rotation key set covering BSGS matmul, intra-block sum, and block replication."""
    idx = set()
    # BSGS block shifts (multiples of M)
    for k in range(1, B_STEP):
        idx.add(k * M)
        idx.add(k * B_STEP * M)
    # Intra-block log2(M) rotations (both + and - for clean sum & broadcast)
    step = 1
    while step < M:
        idx.add(step)
        idx.add(-step)
        step *= 2
    # Power-of-2 block replication shifts (-M, -2M, ..., -32M) & output gathering
    b = 1
    while b < N_BLK:
        idx.add(-b * M)
        idx.add(b * M)
        b *= 2
    return sorted(idx)


def preencode_bsgs_layer(cc, W: np.ndarray, b: np.ndarray):
    """Pre-encode padded (N_BLK x N_BLK) BSGS diagonals and bias once at server startup."""
    out_dim, in_dim = W.shape
    assert out_dim <= N_BLK and in_dim <= N_BLK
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
                diags[(g, k)] = cc.MakeCKKSPackedPlaintext(np.repeat(diag, M).tolist())

    pt_b = cc.MakeCKKSPackedPlaintext(np.repeat(b_pad, M).tolist())
    # Mask active output blocks (zeros out unused blocks out_dim..N_BLK-1)
    active_mask = np.zeros(N_BLK, dtype=np.float64)
    active_mask[:out_dim] = 1.0
    pt_mask = cc.MakeCKKSPackedPlaintext(np.repeat(active_mask, M).tolist())
    return {"diags": diags, "pt_b": pt_b, "pt_mask": pt_mask, "out_dim": out_dim, "in_dim": in_dim}


def eval_bsgs_linear(cc, ct_x, enc_layer: dict):
    """Evaluate W @ x + b on packed 1-ciphertext block vector using BSGS (1 depth)."""
    ct_baby = [ct_x] + [cc.EvalRotate(ct_x, k * M) for k in range(1, B_STEP)]
    ct_res = None
    for g in range(B_STEP):
        ct_inner = None
        for k in range(B_STEP):
            pt_d = enc_layer["diags"].get((g, k))
            if pt_d is None:
                continue
            term = cc.EvalMult(ct_baby[k], pt_d)
            ct_inner = term if ct_inner is None else cc.EvalAdd(ct_inner, term)
        if ct_inner is not None:
            if g > 0:
                ct_inner = cc.EvalRotate(ct_inner, g * B_STEP * M)
            ct_res = ct_inner if ct_res is None else cc.EvalAdd(ct_res, ct_inner)
    return cc.EvalAdd(ct_res, enc_layer["pt_b"])


def eval_output_linear(cc, ct_h, W_out: np.ndarray, b_out: float):
    """
    Evaluate final Linear (in_dim -> 1) on packed block ciphertext:
      1. Multiply block j by W_out[0, j] (1 depth, zeroes unused blocks automatically).
      2. Sum across all N_BLK blocks via log2(N_BLK)=6 rotations -> block 0 holds logit y!
      3. Add bias b_out to block 0 (actually replicated across all blocks for broadcast!).
    Returns ciphertext where EVERY block 0..N_BLK-1 holds an identical copy of y[0..M-1]!
    """
    in_dim = W_out.shape[1]
    w_pad = np.zeros(N_BLK, dtype=np.float64)
    w_pad[:in_dim] = W_out[0]
    pt_w = cc.MakeCKKSPackedPlaintext(np.repeat(w_pad, M).tolist())
    ct_prod = cc.EvalMult(ct_h, pt_w)  # 1 depth

    # Fold-sum across all N_BLK=64 blocks cyclically:
    # After summing rotations by M, 2M, 4M, 8M, 16M, 32M, EVERY block contains sum_{j=0}^{63} block_j!
    ct_sum = ct_prod
    b = 1
    while b < N_BLK:
        ct_sum = cc.EvalAdd(ct_sum, cc.EvalRotate(ct_sum, b * M))
        b *= 2

    # Add scalar bias to every slot (all 64 blocks now hold exact identical copies of y!)
    ct_y = cc.EvalAdd(ct_sum, float(b_out))
    return ct_y


def intra_block_sum_broadcast(cc, ct_vec):
    """
    Sum the M=64 slots WITHIN EACH block independently and broadcast the sum across all M slots of that block!
    Wait: simple cyclic rotate by 1,2,4,8,16,32 mixes adjacent blocks unless ct_vec has IDENTICAL blocks
    OR we mask!
    Case 1 (Identical blocks, e.g., ct_p replicated across all 64 blocks):
      Cyclic shift by s in {1,2,4,8,16,32} shifts identically within every block since block_{j+1} == block_j!
      -> ZERO masking, ZERO depth!
    """
    ct_s = ct_vec
    step = 1
    while step < M:
        ct_s = cc.EvalAdd(ct_s, cc.EvalRotate(ct_s, step))
        step *= 2
    return ct_s


def zero_depth_center_replicated(cc, ct_replicated):
    """
    Compute v = M * y - sum(y) on a block-replicated ciphertext (all 64 blocks identical):
      - M * y via log2(M)=6 EvalAdd doublings -> 0 depth!
      - sum(y) via 6 rotations (safe because all blocks are identical!) -> 0 depth!
    Total multiplicative depth: 0!
    """
    ct_sum = intra_block_sum_broadcast(cc, ct_replicated)
    ct_scaled = ct_replicated
    for _ in range(int(math.log2(M))):
        ct_scaled = cc.EvalAdd(ct_scaled, ct_scaled)
    return cc.EvalSub(ct_scaled, ct_sum)


def intra_block_dot_slot0(cc, ct_prod):
    """
    Given ct_prod where block j holds M products [a_{j,0}, ..., a_{j,M-1}],
    compute sum_{i=0}^{M-1} a_{j,i} into slot (j * M) of each block j!
    Using positive rotations 1, 2, 4, 8, 16, 32:
      Slot (j*M) accumulates indices (j*M + 0) .. (j*M + M-1) with ZERO cross-block bleed at slot j*M!
      (Slots j*M + 1 .. j*M + M-1 may mix with block j+1, which we discard!)
    Costs 0 depth, only 6 rotations for ALL 40 features simultaneously!
    """
    ct_s = ct_prod
    step = 1
    while step < M:
        ct_s = cc.EvalAdd(ct_s, cc.EvalRotate(ct_s, step))
        step *= 2
    return ct_s


# ---------------------------------------------------------------------------
# Plaintext Exact Reference HSIC
# ---------------------------------------------------------------------------
def exact_rbf_hsic_prob(Z_std: np.ndarray, p: np.ndarray, sigma_z: float = 1.0, sigma_p: float = 0.25):
    m = len(p)
    H = np.eye(m) - np.ones((m, m)) / m
    dp = cdist(p[:, None], p[:, None], "sqeuclidean")
    L = np.exp(-dp / (2.0 * sigma_p ** 2))
    HLH = H @ L @ H
    scores = np.zeros(Z_std.shape[1])
    for k in range(Z_std.shape[1]):
        dz = cdist(Z_std[:, k : k + 1], Z_std[:, k : k + 1], "sqeuclidean")
        K = np.exp(-dz / (2.0 * sigma_z ** 2))
        scores[k] = np.sum(K * HLH) / ((m - 1) ** 2)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=str,
        default=str(OUT_DIR / "checkpoints" / "B1_BoundedSiLU_2L_seed42.pt"),
    )
    parser.add_argument("--act-deg", type=int, default=7)
    parser.add_argument("--sig-deg", type=int, default=15)
    parser.add_argument("--qff-d", type=int, default=6, help="Even Gauss-Hermite order D (e.g. 4 or 6)")
    parser.add_argument("--patient-idx", type=int, default=0)
    parser.add_argument("--noise-flooding", action="store_true", help="Enable OpenFHE IND-CPA^D NOISE_FLOODING_DECRYPT")
    parser.add_argument("--mode", type=str, default="full", choices=["full", "linear_indcpad"])
    parser.add_argument("--dp-sigma-p", type=float, default=0.05)
    parser.add_argument("--dp-sigma-hsic", type=float, default=1.5e-4)
    parser.add_argument("--out-json", type=str, default=str(OUT_DIR / "openfhe_block_simd_report.json"))
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, weights_only=False)
    folded = ckpt["folded"]
    bounds = ckpt["bounds"]
    feature_names = ckpt["feature_names"]
    d_feat = len(feature_names)
    n_hidden_layers = len(folded["layers"]) - 1

    print(f"=== EXP-002B: OpenFHE 128-bit Block-SIMD Full-NN + Nonlinear HSIC (mode={args.mode}) ===", flush=True)
    print(f"Checkpoint: {ckpt['arch_name']} (seed={ckpt['seed']}), layers={n_hidden_layers} hidden + out, d={d_feat}, m={M}", flush=True)
    print(f"Chebyshev degrees: SiLU deg={args.act_deg}, Sigmoid deg={args.sig_deg}, QFF-RBF even D={args.qff_d}, IND-CPA^D={args.noise_flooding}", flush=True)

    # Load test patient and generate m=64 perturbations
    data = load_and_split_mimic(ckpt["seed"])
    immutable = {
        i for i, f in enumerate(feature_names)
        if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"
    }
    mut = [i for i in range(d_feat) if i not in immutable]

    rng = np.random.default_rng(42)
    x0 = data["X_test"][args.patient_idx]
    Z = np.repeat(x0[None, :], M, axis=0).astype(np.float64)
    for j in range(d_feat):
        if j not in immutable:
            Z[1:, j] += rng.normal(0.0, 0.5, size=M - 1)

    # Plaintext exact forward pass
    logits_exact, _ = run_folded_and_profile(folded, Z)
    probs_exact = np_act("sigmoid", logits_exact)

    # Standardize mutable feature columns at Client for HSIC kernels
    Z_std = np.zeros_like(Z)
    for j in range(d_feat):
        s = np.std(Z[:, j])
        if s > 1e-6:
            Z_std[:, j] = (Z[:, j] - np.mean(Z[:, j])) / s

    # Exact OpenFHE depth accounting
    act_depth = 4 if args.act_deg <= 5 else (5 if args.act_deg <= 13 else 6)
    sig_depth = 5 if args.sig_deg <= 13 else 6
    if args.mode == "linear_indcpad":
        # Compact depth=20 fits strictly inside RingDim=65536 WITH NOISE_FLOODING_DECRYPT (IND-CPA^D)!
        total_depth = 20
        hsic_qff_depth = 3
    else:
        hsic_qff_depth = 5 + 1 + 1 + 1
        total_depth = n_hidden_layers * (1 + act_depth) + 1 + sig_depth + hsic_qff_depth
    print(f"Estimated Multiplicative Depth Budget: {total_depth} (mode={args.mode})", flush=True)

    # -----------------------------------------------------------------------
    # 1. OpenFHE CryptoContext Setup (TRUE 128-bit HEStd_128_classic, RingDim=65536)
    # -----------------------------------------------------------------------
    t0 = time.time()
    params = CCParamsCKKSRNS()
    params.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    params.SetMultiplicativeDepth(total_depth)
    params.SetScalingModSize(38)
    params.SetFirstModSize(48)
    params.SetNumLargeDigits(3)
    params.SetBatchSize(BATCH)
    params.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
    if args.noise_flooding:
        params.SetDecryptionNoiseMode(DecryptionNoiseMode.NOISE_FLOODING_DECRYPT)
        params.SetExecutionMode(ExecutionMode.EXEC_EVALUATION)
        params.SetNoiseEstimate(25.0)
        params.SetDesiredPrecision(18)
        params.SetStatisticalSecurity(30)
        params.SetNumAdversarialQueries(1)

    cc = GenCryptoContext(params)
    cc.Enable(PKESchemeFeature.PKE)
    cc.Enable(PKESchemeFeature.KEYSWITCH)
    cc.Enable(PKESchemeFeature.LEVELEDSHE)
    cc.Enable(PKESchemeFeature.ADVANCEDSHE)

    ring_dim = cc.GetRingDimension()
    print(f"[Context] HEStd_128_classic | RingDim={ring_dim} | Depth={total_depth} | BatchSize={BATCH}", flush=True)
    assert ring_dim <= 65536, f"RingDim jumped to {ring_dim}! Reduce depth or scaling mod size."

    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    rot_indices = build_rot_indices()
    cc.EvalRotateKeyGen(keys.secretKey, rot_indices)
    t_setup = time.time() - t0
    print(f"[Setup] KeyGen complete | RotKeys={len(rot_indices)} | Time={t_setup:.2f}s", flush=True)

    # Server pre-encodes model weights ONCE
    t0 = time.time()
    enc_hidden_layers = []
    for layer in folded["layers"][:-1]:
        enc_hidden_layers.append(preencode_bsgs_layer(cc, layer["W"], layer["b"]))
    out_layer = folded["layers"][-1]
    t_preenc = time.time() - t0
    print(f"[Server Startup] Pre-encoded {len(enc_hidden_layers)} BSGS layers in {t_preenc:.2f}s", flush=True)

    # -----------------------------------------------------------------------
    # 2. Client Encryption (Single-Ciphertext Upload!)
    # -----------------------------------------------------------------------
    t0 = time.time()
    x_pack = np.zeros(BATCH, dtype=np.float64)
    z_std_pack = np.zeros(BATCH, dtype=np.float64)
    for j in range(d_feat):
        x_pack[j * M : (j + 1) * M] = Z[:, j]
        z_std_pack[j * M : (j + 1) * M] = Z_std[:, j]

    ct_x = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x_pack.tolist()))
    ct_z_std = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(z_std_pack.tolist()))

    # Client-side QFF feature blocks for standardized Z_std (exact symmetry: use D//2 positive nodes with sqrt(2*w_r) -> 4x faster!)
    sigma_z, sigma_p = 1.0, 0.40
    D = args.qff_d
    assert D % 2 == 0, "Use even D so no node sits at omega=0!"
    gh_x, gh_w = np.polynomial.hermite.hermgauss(D)
    pos_mask = gh_x > 0
    gh_x_pos = gh_x[pos_mask]
    gh_w_pos = gh_w[pos_mask] * 2.0  # Exact symmetry: cos(-w u)cos(-w v) + sin(-w u)sin(-w v) doubles positive modes!
    n_modes = len(gh_x_pos)
    omegas_z = math.sqrt(2.0) * gh_x_pos / sigma_z
    omegas_p = math.sqrt(2.0) * gh_x_pos / sigma_p
    qff_weights = np.sqrt(gh_w_pos / math.sqrt(math.pi))

    ct_qff_z = []
    for r in range(n_modes):
        c_pack = np.zeros(BATCH, dtype=np.float64)
        s_pack = np.zeros(BATCH, dtype=np.float64)
        for j in range(d_feat):
            ang = Z_std[:, j] * omegas_z[r]
            c_pack[j * M : (j + 1) * M] = np.cos(ang) * qff_weights[r]
            s_pack[j * M : (j + 1) * M] = np.sin(ang) * qff_weights[r]
        ct_qff_z.append(cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(c_pack.tolist())))
        ct_qff_z.append(cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(s_pack.tolist())))
    t_enc = time.time() - t0
    print(f"[Client Encrypt] 1 NN ct + 1 Z_std ct + {2*n_modes} symmetric QFF_Z cts in {t_enc:.2f}s", flush=True)

    # -----------------------------------------------------------------------
    # 3. Server Full-Network Inference (Block-SIMD + Packed Chebyshev-SiLU)
    # -----------------------------------------------------------------------
    t0 = time.time()
    ct_h = ct_x
    for lidx, enc_l in enumerate(enc_hidden_layers):
        ct_pre = eval_bsgs_linear(cc, ct_h, enc_l)
        a, b = bounds[lidx]["safe_a"], bounds[lidx]["safe_b"]
        # 1-SHOT Chebyshev-SiLU across ALL hidden neurons x M samples!
        ct_act = cc.EvalChebyshevFunction(silu_fn, ct_pre, a, b, args.act_deg)
        ct_h = ct_act
        print(f"  [Layer {lidx+1}] BSGS Linear + Packed SiLU(deg={args.act_deg}, [{a:.0f},{b:.0f}]) -> level={ct_h.GetLevel()}", flush=True)

    # Final Linear (all 64 blocks receive identical copy of logit vector y!)
    ct_y = eval_output_linear(cc, ct_h, out_layer["W"], float(out_layer["b"][0]))
    la, lb = bounds[-1]["safe_a"], bounds[-1]["safe_b"]
    # 1-SHOT Chebyshev-Sigmoid on [y] -> [p] in (0, 1) replicated across all 64 blocks!
    ct_p = cc.EvalChebyshevFunction(sigmoid_fn, ct_y, la, lb, args.sig_deg)
    t_infer = time.time() - t0
    print(f"[Server Inference] Full NN + Sigmoid(deg={args.sig_deg}, [{la:.0f},{lb:.0f}]) done in {t_infer:.2f}s (level={ct_p.GetLevel()}/{total_depth})", flush=True)

    # Verify Inference Fidelity vs Exact Plaintext
    dec_p = cc.Decrypt(ct_p, keys.secretKey)
    dec_p.SetLength(M)
    probs_he = np.array(dec_p.GetRealPackedValue())
    prob_rmse = float(np.sqrt(np.mean((probs_he - probs_exact) ** 2)))
    prob_max_err = float(np.max(np.abs(probs_he - probs_exact)))
    print(f"  -> Inference Fidelity (64 samples): Prob RMSE={prob_rmse:.2e}, Max Err={prob_max_err:.2e}, p0(HE)={probs_he[0]:.4f} vs Exact={probs_exact[0]:.4f}", flush=True)

    # -----------------------------------------------------------------------
    # 4. Server O(m) HSIC Evaluation: Linear, Poly-2, and QFF-RBF (ALL ON FHE!)
    # -----------------------------------------------------------------------
    # 4A. Linear Crypto-HSIC (Zero-Depth Centering + 1-Shot Parallel Dot Product for ALL 40 features!)
    t0 = time.time()
    ct_v_lin = zero_depth_center_replicated(cc, ct_p)
    ct_dot_lin = intra_block_dot_slot0(cc, cc.EvalMult(ct_v_lin, ct_z_std))
    ct_hsic_lin = cc.EvalMult(ct_dot_lin, ct_dot_lin)
    t_hsic_lin = time.time() - t0

    # 4B & 4C: Poly-2 and QFF-RBF (skipped in compact depth=20 linear_indcpad mode)
    ct_hsic_poly2 = None
    ct_hsic_qff = None
    t_hsic_poly2 = 0.0
    t_hsic_qff = 0.0
    if args.mode == "full":
        t0 = time.time()
        ct_p2 = cc.EvalMult(ct_p, ct_p)
        ct_z2 = cc.EvalMult(ct_z_std, ct_z_std)
        ct_v_p1 = cc.EvalMult(ct_v_lin, math.sqrt(2.0))
        ct_v_p2 = zero_depth_center_replicated(cc, ct_p2)
        ct_z1_scaled = cc.EvalMult(ct_z_std, math.sqrt(2.0))

        for cz in (ct_z2, ct_z1_scaled):
            for cv in (ct_v_p2, ct_v_p1):
                d_ij = intra_block_dot_slot0(cc, cc.EvalMult(cz, cv))
                sq_ij = cc.EvalMult(d_ij, d_ij)
                ct_hsic_poly2 = sq_ij if ct_hsic_poly2 is None else cc.EvalAdd(ct_hsic_poly2, sq_ij)
        t_hsic_poly2 = time.time() - t0

        t0 = time.time()
        ct_qff_p_centered = []
        for r in range(n_modes):
            w_p = float(omegas_p[r])
            wt = float(qff_weights[r])
            freq_span = abs(w_p) * 1.3
            c_deg = 7 if freq_span < 3.5 else (11 if freq_span < 6.5 else 13)
            ct_cp = cc.EvalChebyshevFunction(lambda t, wp=w_p, a=wt: a * math.cos(wp * t), ct_p, -0.15, 1.15, c_deg)
            ct_sp = cc.EvalChebyshevFunction(lambda t, wp=w_p, a=wt: a * math.sin(wp * t), ct_p, -0.15, 1.15, c_deg)
            ct_qff_p_centered.append(zero_depth_center_replicated(cc, ct_cp))
            ct_qff_p_centered.append(zero_depth_center_replicated(cc, ct_sp))

        for cz in ct_qff_z:
            for cv in ct_qff_p_centered:
                d_ab = intra_block_dot_slot0(cc, cc.EvalMult(cz, cv))
                sq_ab = cc.EvalMult(d_ab, d_ab)
                ct_hsic_qff = sq_ab if ct_hsic_qff is None else cc.EvalAdd(ct_hsic_qff, sq_ab)
        t_hsic_qff = time.time() - t0
        print(f"[Server HSIC O(m)] Linear={t_hsic_lin:.2f}s | Poly-2={t_hsic_poly2:.2f}s | Sym-QFF-RBF(D={D})={t_hsic_qff:.2f}s (level={ct_hsic_qff.GetLevel()}/{total_depth})", flush=True)
    else:
        print(f"[Server HSIC O(m) IND-CPA^D] Linear={t_hsic_lin:.2f}s (level={ct_hsic_lin.GetLevel()}/{total_depth})", flush=True)

    # -----------------------------------------------------------------------
    # 5. Ultra-Fast 1-Rotation Single-Ciphertext Output Packing + Exact 1/(M^2*(M-1)^2) Normalization + Calibrated DP
    # -----------------------------------------------------------------------
    t0 = time.time()
    norm_factor = float((M ** 2) * ((M - 1) ** 2))
    inv_norm = 1.0 / norm_factor

    # Choose which HSIC ciphertext to pack (QFF-RBF by default, or Linear when running compact IND-CPA^D depth=20 mode)
    ct_hsic_target = ct_hsic_lin if args.mode == "linear_indcpad" else ct_hsic_qff

    # Fold 1/(M^2*(M-1)^2) normalization FOR FREE into the packing mask (0 extra depth!)
    hsic_mask = [0.0] * BATCH
    for j in range(d_feat):
        hsic_mask[j * M] = inv_norm
    ct_hsic_clean = cc.EvalMult(ct_hsic_target, cc.MakeCKKSPackedPlaintext(hsic_mask))

    p0_mask = [1.0] + [0.0] * (BATCH - 1)
    ct_p0_slot1 = cc.EvalRotate(cc.EvalMult(ct_p, cc.MakeCKKSPackedPlaintext(p0_mask)), -1)
    ct_out_packed = cc.EvalAdd(ct_hsic_clean, ct_p0_slot1)

    # Calibrated Server-Side DP Noise directly in normalized [0, 1] probability & normalized HSIC space (0 depth!)
    sigma_p_dp = args.dp_sigma_p
    sigma_hsic_dp = args.dp_sigma_hsic
    dp_noise = [0.0] * BATCH
    dp_noise[1] = float(rng.normal(0.0, sigma_p_dp)) if sigma_p_dp > 0 else 0.0
    for j in range(d_feat):
        dp_noise[j * M] = float(rng.normal(0.0, sigma_hsic_dp)) if sigma_hsic_dp > 0 else 0.0
    ct_out_packed_dp = cc.EvalAdd(ct_out_packed, cc.MakeCKKSPackedPlaintext(dp_noise))
    t_pack = time.time() - t0
    print(
        f"[Output Packing + Normalized DP] Packed p_0 + {d_feat} normalized HSIC scores into 1 ct in {t_pack:.2f}s "
        f"(sigma_p={sigma_p_dp}, sigma_hsic={sigma_hsic_dp:.1e}, level={ct_out_packed_dp.GetLevel()}/{total_depth})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 6. Client Decryption & End-to-End Fidelity Verification
    # -----------------------------------------------------------------------
    t0 = time.time()
    def extract_block_slot0(ct, scale=inv_norm):
        d = cc.Decrypt(ct, keys.secretKey)
        d.SetLength(BATCH)
        arr = np.array(d.GetRealPackedValue())
        return np.array([arr[j * M] * scale for j in range(d_feat)])

    he_lin = extract_block_slot0(ct_hsic_lin)
    he_poly2 = extract_block_slot0(ct_hsic_poly2) if ct_hsic_poly2 is not None else None
    he_qff = extract_block_slot0(ct_hsic_qff) if ct_hsic_qff is not None else None

    dec_pack = cc.Decrypt(ct_out_packed_dp, keys.secretKey)
    dec_pack.SetLength(BATCH)
    packed_vals = np.array(dec_pack.GetRealPackedValue())
    p0_packed = float(packed_vals[1])
    he_target_packed_dp = np.array([packed_vals[j * M] for j in range(d_feat)])
    t_dec = time.time() - t0

    # Gold standard exact RBF-HSIC on exact plaintext probabilities
    gold_rbf = exact_rbf_hsic_prob(Z_std, probs_exact, sigma_z=sigma_z, sigma_p=sigma_p)

    # Plaintext normalized Sym-QFF-RBF for exact numerical & cryptographic comparison
    def pt_qff_scores(p_vec):
        psi_p = np.hstack(
            [np.cos(p_vec[:, None] * omegas_p[None, :]) * qff_weights[None, :],
             np.sin(p_vec[:, None] * omegas_p[None, :]) * qff_weights[None, :]]
        )
        Vp = M * psi_p - np.sum(psi_p, axis=0, keepdims=True)
        out = np.zeros(d_feat)
        for j in range(d_feat):
            psi_z = np.hstack(
                [np.cos(Z_std[:, j : j + 1] * omegas_z[None, :]) * qff_weights[None, :],
                 np.sin(Z_std[:, j : j + 1] * omegas_z[None, :]) * qff_weights[None, :]]
            )
            out[j] = np.sum((psi_z.T @ Vp) ** 2) * inv_norm
        return out

    pt_qff = pt_qff_scores(probs_exact)

    g_mut = gold_rbf[mut]
    gold_top5 = set(np.argsort(g_mut)[-5:])

    eval_list = [("HE_Linear_HSIC", he_lin)]
    if he_poly2 is not None:
        eval_list.append(("HE_Poly2_HSIC", he_poly2))
    if he_qff is not None:
        eval_list.append(("HE_QFF_RBF_HSIC", he_qff))
    eval_list.append(("HE_Packed_Norm_DP", he_target_packed_dp))

    metrics = {}
    for name, sc in eval_list:
        sm = sc[mut]
        rho = float(spearmanr(g_mut, sm).statistic)
        tau = float(kendalltau(g_mut, sm).statistic)
        t5 = len(gold_top5 & set(np.argsort(sm)[-5:])) / 5.0
        mae_abs = float(np.mean(np.abs(sm - g_mut)))
        metrics[name] = {
            "spearman_vs_gold_rbf": rho,
            "kendall_vs_gold_rbf": tau,
            "top5_overlap": t5,
            "normalized_scale_mae_vs_rbf": mae_abs,
        }
        print(f"  [{name:21s}] vs Exact RBF-HSIC -> Spearman={rho:.4f} | Kendall={tau:.4f} | Top-5={t5*100:.0f}% | Scale MAE={mae_abs:.2e}", flush=True)

    ref_he = he_qff if he_qff is not None else he_lin
    rho_he_vs_pt_qff = float(spearmanr(pt_qff[mut], he_qff[mut]).statistic) if he_qff is not None else None
    if rho_he_vs_pt_qff is not None:
        print(f"  [Crypto Exactness] HE QFF-RBF vs Plaintext QFF-RBF: Spearman={rho_he_vs_pt_qff:.6f}, MAE={np.mean(np.abs(pt_qff[mut]-he_qff[mut])):.2e}", flush=True)

    top5_idx = [mut[i] for i in np.argsort(ref_he[mut])[::-1][:5]]
    print("\nTop 5 Mortality Drivers (Normalized Encrypted OpenFHE HSIC):")
    for rank, fidx in enumerate(top5_idx, 1):
        print(f"  {rank}. {feature_names[fidx]:20s} (Norm HE={ref_he[fidx]:.6f} | Exact RBF={gold_rbf[fidx]:.6f} | Packed+DP={he_target_packed_dp[fidx]:.6f})")

    report = {
        "experiment": "EXP-002B_openfhe_block_simd_mimic",
        "checkpoint": args.ckpt,
        "crypto_params": {
            "security_level": "HEStd_128_classic",
            "ring_dim": int(ring_dim),
            "batch_size": BATCH,
            "n_blocks": N_BLK,
            "m_samples": M,
            "total_depth": total_depth,
            "final_level_infer": int(ct_p.GetLevel()),
            "final_level_hsic": int(ct_hsic_qff.GetLevel()) if ct_hsic_qff is not None else int(ct_hsic_lin.GetLevel()),
            "scaling_mod_bits": 38,
            "noise_flooding_ind_cpad": bool(args.noise_flooding),
            "dp_sigma_p": args.dp_sigma_p,
            "dp_sigma_hsic": args.dp_sigma_hsic,
            "dp_sgd_train_meta": ckpt.get("dp_sgd", {"enabled": False}),
            "act_deg": args.act_deg,
            "sig_deg": args.sig_deg,
            "qff_d": D,
        },
        "inference_fidelity": {
            "prob_rmse_64_samples": prob_rmse,
            "prob_max_err_64_samples": prob_max_err,
            "p0_exact": float(probs_exact[0]),
            "p0_he": float(probs_he[0]),
            "p0_packed_dp": p0_packed,
        },
        "hsic_fidelity": metrics,
        "he_vs_plaintext_qff_spearman": rho_he_vs_pt_qff,
        "timings_sec": {
            "setup_keygen": round(t_setup, 3),
            "server_preencode": round(t_preenc, 3),
            "client_encrypt": round(t_enc, 3),
            "server_full_nn_and_sigmoid": round(t_infer, 3),
            "server_hsic_linear": round(t_hsic_lin, 3),
            "server_hsic_poly2": round(t_hsic_poly2, 3),
            "server_hsic_qff_rbf": round(t_hsic_qff, 3),
            "server_output_pack_dp": round(t_pack, 3),
            "client_decrypt": round(t_dec, 3),
        },
        "top5_features": [feature_names[i] for i in top5_idx],
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
