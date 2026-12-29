"""Binary coalition mask generators and exact linear KernelSHAP matrix M(Z)."""

import numpy as np
from scipy.stats import qmc


def gen_sobol_mask(d: int, m: int = 512, seed: int = 42) -> np.ndarray:
    """
    Generate an m x d binary mask S in {0, 1}^{m x d} via binarized scrambled Sobol sequence.
    When m = 2^r, every column has exact balance sum_i S[i, k] = m / 2 (so ||s_bar_k||_1 = m / 2),
    and zero column collisions for m >= 128 up to d <= 64. Row 0 is all-ones (x0); Row 1 is all-zeros (x_base).
    """
    if m < 4 or (m & (m - 1)) != 0:
        raise ValueError(f"m should be a power of 2 >= 4 for exact Sobol balance; got {m}")
    pts = qmc.Sobol(d=d, scramble=True, seed=seed).random(n=m)
    S = (pts >= 0.5).astype(np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    return S


def gen_bernoulli_mask(d: int, m: int = 512, seed: int = 42) -> np.ndarray:
    """Independent Bernoulli(0.5) binary mask with S[0] = 1, S[1] = 0."""
    rng = np.random.default_rng(seed)
    S = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    return S


def ks_masks(d: int, m: int = 512, seed: int = 42, antithetic: bool = True) -> np.ndarray:
    """Importance-sampled KernelSHAP binary coalition matrix Z with Z[0] = 1, Z[1] = 0."""
    if m < 4 or m % 2 != 0:
        raise ValueError(f"m must be even and >= 4, got {m}")
    rng = np.random.default_rng(seed)
    Z = np.zeros((m, d), dtype=np.float64)
    Z[0, :] = 1.0
    Z[1, :] = 0.0
    ks = np.arange(1, d)
    probs = 1.0 / (ks * (d - ks))
    probs /= probs.sum()
    if antithetic:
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
    else:
        sizes = rng.choice(ks, size=m - 2, p=probs)
        for i, sz in enumerate(sizes, start=2):
            cols = rng.choice(d, size=int(sz), replace=False)
            Z[i, cols] = 1.0
    return Z


def ks_matrix(Z: np.ndarray, lam: float = 1e-6) -> np.ndarray:
    """Precompute exact efficiency-constrained linear KernelSHAP matrix M(Z) so phi = M @ p."""
    m, d = Z.shape
    Z_sub = Z[2:, :]
    A = Z_sub.T @ Z_sub + lam * np.eye(d, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    B = A_inv @ Z_sub.T
    ones_d = np.ones(d, dtype=np.float64)
    u = A_inv @ ones_d
    denom = float(ones_d @ u)
    P = np.eye(d, dtype=np.float64) - np.outer(u, ones_d) / denom
    PB = P @ B
    M = np.zeros((d, m), dtype=np.float64)
    M[:, 2:] = PB
    M[:, 0] = u / denom
    M[:, 1] = -(u / denom) - PB.sum(axis=1)
    return M
