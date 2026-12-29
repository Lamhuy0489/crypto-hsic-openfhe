"""
Portable OpenFHE (>= 1.5.1, compatible with v1.5.1 and v1.6.x wheels) 128-bit CKKS engine for
Crypto-HSIC (0-depth BSGS Layer-1 mask fusion, plaintext-centered 4*log2(m) symmetric Gauss-Hermite
QFF-HSIC) and KernelSHAP-CKKS.
"""

import math
import time
import numpy as np

from .masks import gen_sobol_mask, ks_masks, ks_matrix


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


def _bsgs_dims(n_blk: int) -> tuple[int, int]:
    b = int(math.isqrt(n_blk))
    while n_blk % b != 0:
        b -= 1
    return b, n_blk // b


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def run_encrypted_attribution(
    layers: list[dict],
    bounds: list[tuple[float, float]],
    x0: np.ndarray,
    baseline: np.ndarray,
    method: str = "hsic",
    m: int = 256,
    depth: int | None = None,
    use_flood: bool = False,
    seed: int = 42,
) -> dict:
    """
    Execute a complete single-ciphertext 128-bit CKKS encrypted inference + feature attribution query.
    Supports method='hsic' (Crypto-HSIC, pure Sobol mask, 4*log2(m) scoring rotations) and
    method='ks' (KernelSHAP-CKKS with precomputed linear matrix M(Z)).
    """
    import openfhe as ofhe

    W0, b0 = layers[0]["W"], layers[0]["b"]
    W1, b1 = layers[1]["W"], layers[1]["b"]
    W2, b2 = layers[2]["W"], layers[2]["b"]
    d = int(W0.shape[1])
    n_blk = _next_pow2(max(d, int(W0.shape[0]), int(W1.shape[0])))
    b_step, g_step = _bsgs_dims(n_blk)
    batch = n_blk * m
    if depth is None:
        depth = 30 if method == "hsic" else 24

    t0 = time.time()
    p = ofhe.CCParamsCKKSRNS()
    p.SetSecurityLevel(ofhe.SecurityLevel.HEStd_128_classic)
    p.SetMultiplicativeDepth(depth)
    p.SetScalingModSize(59 if use_flood else 38)
    p.SetFirstModSize(60 if use_flood else 48)
    p.SetNumLargeDigits(3)
    p.SetBatchSize(batch)
    p.SetScalingTechnique(ofhe.ScalingTechnique.FLEXIBLEAUTO)
    if use_flood:
        # WARNING (OpenFHE v1.5.1): under FLEXIBLEAUTO, a ciphertext ending on EvalMult
        # retains noiseScaleDeg=2 (pending rescale), causing v1.5.1 PKECKKSRNS::Decrypt
        # to divide the flooding noise by Delta^2 instead of Delta (crushing it by ~2^59).
        # Fixed in OpenFHE v1.6.1.1+; on v1.5.1, treat use_flood=True as a parameter-cost
        # benchmark only, or explicitly call cc.ModReduceInPlace / cc.Compress(ct_out, 1)
        # before decrypting (with values strictly within (-1, 1) since FirstModSize-ScalingModSize=1).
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
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)

    rot_set = {-1}
    st = 1
    while st < m:
        rot_set.add(-st)
        rot_set.add(st)
        st *= 2
    for k in range(1, b_step):
        rot_set.add(k * m)
    for g in range(1, g_step):
        rot_set.add(g * b_step * m)
    b_r = 1
    while b_r < n_blk:
        rot_set.add(b_r * m)
        b_r *= 2
    cc.EvalRotateKeyGen(keys.secretKey, sorted(rot_set))

    # Offline plaintext pre-encoding (fused Layer-1 BSGS diagonals)
    S01 = ks_masks(d, m, seed=seed, antithetic=True) if method == "ks" else gen_sobol_mask(d, m, seed=seed)

    def preencode_fused(W, b, mask01):
        od, idim = W.shape
        Wp = np.zeros((n_blk, n_blk))
        Wp[:od, :idim] = W
        Sp = np.zeros((m, n_blk))
        Sp[:, :idim] = mask01
        diags = {}
        for g in range(g_step):
            for k in range(b_step):
                r = g * b_step + k
                vec = np.zeros(batch)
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
        bv = np.zeros(batch)
        for u in range(od):
            bv[u * m : (u + 1) * m] = bc[:, u]
        return {"diags": diags, "pt_b": cc.MakeCKKSPackedPlaintext(bv.tolist())}

    def preencode_bsgs(W, b):
        od, idim = W.shape
        Wp = np.zeros((n_blk, n_blk))
        Wp[:od, :idim] = W
        bp = np.zeros(n_blk)
        bp[:od] = b
        diags = {}
        for g in range(g_step):
            for k in range(b_step):
                r = g * b_step + k
                diag = np.array([Wp[(u - g * b_step) % n_blk, (u - g * b_step + r) % n_blk] for u in range(n_blk)])
                if np.max(np.abs(diag)) > 1e-12:
                    diags[(g, k)] = cc.MakeCKKSPackedPlaintext(np.repeat(diag, m).tolist())
        return {"diags": diags, "pt_b": cc.MakeCKKSPackedPlaintext(np.repeat(bp, m).tolist())}

    enc_l1 = preencode_fused(W0, b0, S01)
    enc_l2 = preencode_bsgs(W1, b1)
    wp_out = np.zeros(n_blk)
    wp_out[: W2.shape[1]] = W2[0]
    pt_w_out = cc.MakeCKKSPackedPlaintext(np.repeat(wp_out, m).tolist())

    s0_mask = [0.0] * batch
    for j in range(d):
        s0_mask[j * m] = 1.0
    pt_s0_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    pt_h_mask = cc.MakeCKKSPackedPlaintext(s0_mask)
    pt_p0_mask = cc.MakeCKKSPackedPlaintext([1.0] + [0.0] * (batch - 1))

    if method == "ks":
        M_ks = ks_matrix(S01)
        M_pack = np.zeros(batch)
        for j in range(d):
            M_pack[j * m : (j + 1) * m] = M_ks[j, :]
        pt_score = cc.MakeCKKSPackedPlaintext(M_pack.tolist())
    else:
        c_x = math.exp(-2.0)
        scale_s = math.sqrt(2.0 * (1.0 - c_x)) / float(m - 1)
        S_bar = S01 - S01.mean(axis=0, keepdims=True)
        sn_pack = np.zeros(batch)
        for j in range(d):
            sn_pack[j * m : (j + 1) * m] = S_bar[:, j] * scale_s
        pt_score = cc.MakeCKKSPackedPlaintext(sn_pack.tolist())
        xi, w_gh = np.polynomial.hermite.hermgauss(4)
        pos = xi > 0
        omegas = (math.sqrt(2.0) * xi[pos]) / 0.40
        a_j = (2.0 * w_gh[pos]) / math.sqrt(math.pi)
    t_setup = time.time() - t0

    # Online query execution
    t_q = time.time()
    in_v = [0.0] * batch
    for j in range(d):
        in_v[j * m] = float(x0[j])
    ct = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(in_v))
    ct = cc.EvalMult(ct, pt_s0_mask)
    st = 1
    while st < m:
        ct = cc.EvalAdd(ct, cc.EvalRotate(ct, -st))
        st *= 2

    def eval_bsgs(ct_in, enc):
        baby = [ct_in] + [cc.EvalRotate(ct_in, k * m) for k in range(1, b_step)]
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

    ct = eval_bsgs(ct, enc_l1)
    ct = cc.EvalChebyshevFunction(_silu, ct, bounds[0][0], bounds[0][1], 15)
    ct = eval_bsgs(ct, enc_l2)
    ct = cc.EvalChebyshevFunction(_silu, ct, bounds[1][0], bounds[1][1], 15)
    s_out = cc.EvalMult(ct, pt_w_out)
    b_r = 1
    while b_r < n_blk:
        s_out = cc.EvalAdd(s_out, cc.EvalRotate(s_out, b_r * m))
        b_r *= 2
    ct_logit = cc.EvalAdd(s_out, float(b2[0]))
    ct_p = cc.EvalChebyshevFunction(_sigmoid, ct_logit, bounds[2][0], bounds[2][1], 15)

    def sum_slot0(ct_in):
        s = ct_in
        step = 1
        while step < m:
            s = cc.EvalAdd(s, cc.EvalRotate(s, step))
            step *= 2
        return s

    if method == "ks":
        ct_sc = sum_slot0(cc.EvalMult(ct_p, pt_score))
    else:
        ct_sc = None
        for om, aj in zip(omegas, a_j):
            rw = math.sqrt(float(aj))
            om_f = float(om)
            for fn in [lambda x, w=om_f, r=rw: r * math.cos(w * x), lambda x, w=om_f, r=rw: r * math.sin(w * x)]:
                phi_b = cc.EvalChebyshevFunction(fn, ct_p, -0.1, 1.1, 13)
                proj = sum_slot0(cc.EvalMult(phi_b, pt_score))
                sq = cc.EvalMult(proj, proj)
                ct_sc = sq if ct_sc is None else cc.EvalAdd(ct_sc, sq)

    ct_out = cc.EvalAdd(cc.EvalMult(ct_p, pt_p0_mask), cc.EvalRotate(cc.EvalMult(ct_sc, pt_h_mask), -1))
    dec = cc.Decrypt(keys.secretKey, ct_out)
    dec.SetLength(batch)
    vals = np.array(dec.GetRealPackedValue())
    t_query = time.time() - t_q

    p0_he = float(vals[0])
    scores_he = np.array([float(vals[j * m + 1]) for j in range(d)])
    if method == "ks":
        scores_he = np.abs(scores_he)
    return {
        "method": method,
        "ring_dim": int(cc.GetRingDimension()),
        "used_levels": int(ct_out.GetLevel()),
        "setup_s": round(t_setup, 2),
        "query_s": round(t_query, 2),
        "p0_he": p0_he,
        "scores_he": scores_he,
        "mask": S01,
    }
