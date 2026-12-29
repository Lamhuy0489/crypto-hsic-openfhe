"""Binary-mask RBF HSIC, Symmetric Gauss-Hermite QFF-HSIC, and Theorem 1 error bound."""

import math
import numpy as np
from scipy.spatial.distance import cdist


def exact_binary_rbf_hsic(S01: np.ndarray, p: np.ndarray, sigma_p: float = 0.40, sigma_x: float = 0.50) -> np.ndarray:
    """
    Exact biased empirical HSIC for binary coalition masks S01 in {0, 1}^{m x d} (Lemma 1):
        HSIC_k = (2 * (1 - c_x) / (m - 1)^2) * s_bar_k^T K^(p) s_bar_k,
    where c_x = exp(-1 / (2 * sigma_x^2)) (= exp(-2) when sigma_x = 0.5).
    """
    m = len(p)
    c_x = math.exp(-1.0 / (2.0 * sigma_x * sigma_x))
    Kp = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2.0 * sigma_p * sigma_p))
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    return scale * np.einsum("mi,mn,ni->i", S_bar, Kp, S_bar)


def sym_qff_hsic(
    S01: np.ndarray, p: np.ndarray, sigma_p: float = 0.40, sigma_x: float = 0.50, d_qff: int = 4
) -> np.ndarray:
    """
    Symmetric Gauss-Hermite QFF-HSIC (CKKS-compatible):
      - Exploits even symmetry of the RBF kernel -> D/2 positive nodes (2 nodes -> 4 trig branches for D=4).
      - Plaintext-centered columns s_bar_k = H s_k eliminate online ciphertext centering (4*log2(m) rotations).
    """
    m = len(p)
    c_x = math.exp(-1.0 / (2.0 * sigma_x * sigma_x))
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    xi, w_gh = np.polynomial.hermite.hermgauss(d_qff)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / sigma_p
    a_j = w_gh[pos] / math.sqrt(math.pi)
    scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    scores = np.zeros(S01.shape[1], dtype=np.float64)
    for om, aj in zip(omegas, a_j):
        c_proj = S_bar.T @ np.cos(om * p)
        s_proj = S_bar.T @ np.sin(om * p)
        scores += 2.0 * float(aj) * (c_proj ** 2 + s_proj ** 2)
    return scale * scores


def theorem1_quad_bound(
    S01: np.ndarray, p: np.ndarray, sigma_p: float = 0.40, sigma_x: float = 0.50, d_qff: int = 4
) -> tuple[float, float]:
    """Compute kernel approximation sup-error eta and Theorem 1 upper bound on |h_k - h_hat_k|."""
    m = len(p)
    c_x = math.exp(-1.0 / (2.0 * sigma_x * sigma_x))
    xi, w_gh = np.polynomial.hermite.hermgauss(d_qff)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / sigma_p
    a_j = w_gh[pos] / math.sqrt(math.pi)
    diff = p[:, None] - p[None, :]
    K_ex = np.exp(-(diff ** 2) / (2.0 * sigma_p * sigma_p))
    K_hat = np.zeros_like(K_ex)
    for om, aj in zip(omegas, a_j):
        K_hat += 2.0 * float(aj) * np.cos(om * diff)
    eta = float(np.max(np.abs(K_ex - K_hat)))
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    max_l1 = float(np.max(np.sum(np.abs(S_bar), axis=0)))
    bound = (2.0 * (1.0 - c_x) / float((m - 1) ** 2)) * eta * (max_l1 ** 2)
    return eta, bound
