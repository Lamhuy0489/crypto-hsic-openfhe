#!/usr/bin/env python3
"""
Exact linear KernelSHAP precomputation matrix M(Z) for both plaintext auditing (A2)
and CKKS ciphertext execution (A3).

Given a fixed binary coalition matrix Z in {0, 1}^{m x d} with Z[0] = 1_d, Z[1] = 0_d
and m - 2 non-trivial coalitions sampled from the Shapley kernel size distribution
P(k) proportional to 1 / (k * (d - k)) (antithetic pairs z, 1 - z for lower variance),
exact efficiency-constrained weighted least squares solves:

    min_phi || W^{1/2} (Z_sub phi - (p_sub - p_1 1)) ||_2^2 + lam ||phi||_2^2
    s.t. 1^T phi = p_0 - p_1

By KKT conditions, the unique solution is strictly linear in p = (p_0, ..., p_{m-1})^T:
    phi = M @ p,   M in R^{d x m}
where M depends ONLY on Z and is precomputed in plaintext once per dataset.
"""

import numpy as np


def ks_masks(d: int, m: int = 512, seed: int = 42, antithetic: bool = True) -> np.ndarray:
    """Generate m x d binary coalition matrix Z with Z[0] = 1_d, Z[1] = 0_d."""
    if m < 4 or m % 2 != 0:
        raise ValueError(f"m must be even and >= 4, got {m}")
    rng = np.random.default_rng(seed)
    Z = np.zeros((m, d), dtype=np.float64)
    Z[0, :] = 1.0  # full x0
    Z[1, :] = 0.0  # full x_base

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
    """
    Precompute exact d x m linear KernelSHAP matrix M such that phi = M @ p
    satisfies sum(phi) = p[0] - p[1] identically for any prediction vector p.

    Because coalition sizes k in {1, ..., d-1} are importance-sampled directly from
    the Shapley kernel distribution P(k) ~ 1 / (k*(d-k)) and subsets of size k are
    drawn uniformly among C(d, k) subsets, every row i >= 2 carries equal residual
    importance weight w_i = 1.
    """
    m, d = Z.shape
    Z_sub = Z[2:, :]  # (m - 2, d)
    # Normal matrix A = Z_sub^T Z_sub + lam * I
    A = Z_sub.T @ Z_sub + lam * np.eye(d, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    B = A_inv @ Z_sub.T  # (d, m - 2): unconstrained map from (p_sub - p_1) -> phi_hat

    ones_d = np.ones(d, dtype=np.float64)
    u = A_inv @ ones_d  # (d,)
    denom = float(ones_d @ u)
    # Projection operator P = I - (u 1^T) / denom
    P = np.eye(d, dtype=np.float64) - np.outer(u, ones_d) / denom

    # phi = P @ B @ (p_sub - p_1 1) + (u / denom) * (p_0 - p_1)
    M = np.zeros((d, m), dtype=np.float64)
    PB = P @ B  # (d, m - 2)
    M[:, 2:] = PB
    M[:, 0] = u / denom
    M[:, 1] = -(u / denom) - PB.sum(axis=1)
    return M


if __name__ == "__main__":
    # Quick algebraic self-test
    for d in [18, 23, 42, 64]:
        Z = ks_masks(d, 512, seed=42)
        M = ks_matrix(Z)
        rng = np.random.default_rng(0)
        p = rng.uniform(0.0, 1.0, size=512)
        phi = M @ p
        eff_err = abs(phi.sum() - (p[0] - p[1]))
        # Check linear ground truth: if f(x) = a0 + a^T x, phi must recover a exactly
        a = rng.normal(size=d)
        p_lin = 0.3 + Z @ a
        phi_lin = M @ p_lin
        lin_err = np.max(np.abs(phi_lin - a))
        print(f"d={d:2d}: efficiency_err={eff_err:.2e}, exact_linear_recovery_err={lin_err:.2e}, max|M|={np.max(np.abs(M)):.4f}")
