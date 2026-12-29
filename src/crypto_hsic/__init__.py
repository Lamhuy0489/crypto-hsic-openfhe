"""Crypto-HSIC: Encrypted Feature Attribution for Tabular Neural Networks Trained with DP-SGD."""

from .masks import gen_sobol_mask, gen_bernoulli_mask, ks_masks, ks_matrix
from .hsic import exact_binary_rbf_hsic, sym_qff_hsic, theorem1_quad_bound
from .dp_training import compute_rdp_and_balle, calibrate_sigma_for_eps, train_dpsgd_mlp, forward_mlp

__all__ = [
    "gen_sobol_mask",
    "gen_bernoulli_mask",
    "ks_masks",
    "ks_matrix",
    "exact_binary_rbf_hsic",
    "sym_qff_hsic",
    "theorem1_quad_bound",
    "compute_rdp_and_balle",
    "calibrate_sigma_for_eps",
    "train_dpsgd_mlp",
    "forward_mlp",
]
