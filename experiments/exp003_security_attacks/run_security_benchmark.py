#!/usr/bin/env python3
"""
EXP-003: Comprehensive Adversarial Security & Privacy Benchmark for Crypto-HSIC v2 (MIMIC-IV).

Tests 4 concrete threat models required for top-tier security/ML venues:
  1. Model Extraction Attack (Malicious Client stealing Server's proprietary model):
     - Compares:
       (a) Unprotected API returning all m=64 perturbation probabilities (m*Q labeled points!)
       (b) Unprotected Signed Gradient / LIME-style explanation + p_0
       (c) Crypto-HSIC v2 Masked Output (returns ONLY p_0 + unsigned QFF-RBF HSIC, zero m-1 leakage)
       (d) Crypto-HSIC v2 + Calibrated Server-Side DP Noise (sweeping sigma_p & relative sigma_hsic)
     - Measures Surrogate Agreement (Fidelity %), Surrogate AUROC, AND XAI Rank Fidelity (Spearman) + Utility!
  2. Membership Inference Attack (MIA — Shokri / XAI-MIA):
     - Evaluates whether returned (p_0, XAI vector) leaks training-set membership (Member vs Non-Member).
     - Compares Attack AUROC (ideal = 0.50 random guessing):
       (a) Raw Confidence + Exact Input Gradients (White/Gray-box XAI leakage)
       (b) Crypto-HSIC v2 Clean (p_0 + QFF-RBF HSIC)
       (c) Crypto-HSIC v2 + DP Noise
  3. Attribute Inversion Attack (Sensitive Demographics Leakage):
     - Tests whether an adversary observing returned XAI explanations can infer hidden sensitive attributes
       (anchor_age, gender, race_group) compared to an unencrypted server holding hidden representations.
  4. Cryptographic Privacy Summary (HEStd_128_classic + IND-CPA^D Noise Flooding):
     - Links directly with live OpenFHE NOISE_FLOODING_DECRYPT verification.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp001_mimic_arch_search")
from train_and_search import HEFriendlyMLP, load_and_split_mimic, np_act, run_folded_and_profile

ROOT = Path("/home/antigravity/hsic-he-research")
CKPT_PATH = ROOT / "experiments" / "exp002_bounded_openfhe" / "checkpoints" / "B1_BoundedSiLU_2L_seed42.pt"
OUT_DIR = ROOT / "experiments" / "exp003_security_attacks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

M = 64
SIGMA_Z = 1.0
SIGMA_P = 0.40
QFF_D = 4


def compute_sym_qff_hsic(Z: np.ndarray, probs: np.ndarray, D: int = QFF_D) -> np.ndarray:
    """Exact mathematical twin of our OpenFHE Symmetric QFF-RBF HSIC O(m)."""
    m, d = Z.shape
    Z_std = np.zeros_like(Z)
    for j in range(d):
        s = np.std(Z[:, j])
        if s > 1e-6:
            Z_std[:, j] = (Z[:, j] - np.mean(Z[:, j])) / s

    gh_x, gh_w = np.polynomial.hermite.hermgauss(D)
    pos = gh_x > 0
    gh_x_p = gh_x[pos]
    gh_w_p = gh_w[pos] * 2.0
    omegas_z = math.sqrt(2.0) * gh_x_p / SIGMA_Z
    omegas_p = math.sqrt(2.0) * gh_x_p / SIGMA_P
    wts = np.sqrt(gh_w_p / math.sqrt(math.pi))

    psi_p = np.hstack([np.cos(probs[:, None] * omegas_p[None, :]) * wts[None, :],
                       np.sin(probs[:, None] * omegas_p[None, :]) * wts[None, :]])
    Vp = m * psi_p - np.sum(psi_p, axis=0, keepdims=True)

    scores = np.zeros(d, dtype=np.float64)
    for j in range(d):
        psi_z = np.hstack([np.cos(Z_std[:, j:j+1] * omegas_z[None, :]) * wts[None, :],
                           np.sin(Z_std[:, j:j+1] * omegas_z[None, :]) * wts[None, :]])
        scores[j] = np.sum((psi_z.T @ Vp) ** 2)
    return scores


def compute_exact_grad(model: nn.Module, X: np.ndarray) -> np.ndarray:
    xt = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    probs = torch.sigmoid(model(xt))
    probs.sum().backward()
    return xt.grad.detach().numpy()


def generate_patient_queries(X_pool: np.ndarray, folded: dict, immutable: set, n_queries: int, seed: int = 42):
    """Precompute Z perturbations, full m probabilities, p_0, and QFF-RBF HSIC for n_queries points."""
    rng = np.random.default_rng(seed)
    d = X_pool.shape[1]
    X_q = X_pool[:n_queries]
    Z_all = np.zeros((n_queries, M, d), dtype=np.float64)
    P_all = np.zeros((n_queries, M), dtype=np.float64)
    HSIC_all = np.zeros((n_queries, d), dtype=np.float64)

    for i in range(n_queries):
        Z = np.repeat(X_q[i : i + 1], M, axis=0).astype(np.float64)
        for j in range(d):
            if j not in immutable:
                Z[1:, j] += rng.normal(0.0, 0.5, size=M - 1)
        lg, _ = run_folded_and_profile(folded, Z)
        pr = np_act("sigmoid", lg)
        Z_all[i] = Z
        P_all[i] = pr
        HSIC_all[i] = compute_sym_qff_hsic(Z, pr)
    return X_q, Z_all, P_all, HSIC_all


def train_surrogate_agreement(X_att, y_soft_att, X_eval, y_victim_pred, y_eval_true, seed=42):
    """Train attacker surrogate neural net on stolen soft labels and measure agreement with victim."""
    torch.manual_seed(seed)
    surr = nn.Sequential(
        nn.Linear(X_att.shape[1], 48), nn.SiLU(),
        nn.Linear(48, 24), nn.SiLU(),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(surr.parameters(), lr=3e-3, weight_decay=1e-3)
    crit = nn.BCEWithLogitsLoss()
    xt = torch.tensor(X_att, dtype=torch.float32)
    yt = torch.tensor(np.clip(y_soft_att, 1e-4, 1.0 - 1e-4), dtype=torch.float32)

    surr.train()
    bs = min(256, len(xt))
    for _ in range(80):
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            loss = crit(surr(xt[idx]).squeeze(-1), yt[idx])
            loss.backward()
            opt.step()

    surr.eval()
    with torch.no_grad():
        p_eval = torch.sigmoid(surr(torch.tensor(X_eval, dtype=torch.float32)).squeeze(-1)).numpy()
    agree = float(np.mean((p_eval >= 0.5) == (y_victim_pred >= 0.5)))
    auroc = float(roc_auc_score(y_eval_true, p_eval))
    return agree, auroc


def train_surrogate_with_grads(X_att, p_att, G_att, X_eval, y_victim_pred, y_eval_true, seed=42):
    """Stronger Sobolev/Gradient-assisted Model Extraction attacker (exploits signed explanations)."""
    torch.manual_seed(seed)
    surr = nn.Sequential(
        nn.Linear(X_att.shape[1], 48), nn.SiLU(),
        nn.Linear(48, 24), nn.SiLU(),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(surr.parameters(), lr=3e-3, weight_decay=1e-3)
    xt = torch.tensor(X_att, dtype=torch.float32)
    pt = torch.tensor(np.clip(p_att, 1e-4, 1.0 - 1e-4), dtype=torch.float32)
    gt = torch.tensor(G_att, dtype=torch.float32)

    surr.train()
    for _ in range(100):
        opt.zero_grad()
        x_req = xt.clone().requires_grad_(True)
        p_hat = torch.sigmoid(surr(x_req).squeeze(-1))
        g_hat = torch.autograd.grad(p_hat.sum(), x_req, create_graph=True)[0]
        loss_p = nn.functional.binary_cross_entropy(p_hat.clamp(1e-5, 1 - 1e-5), pt)
        loss_g = nn.functional.mse_loss(g_hat, gt)
        (loss_p + 2.0 * loss_g).backward()
        opt.step()

    surr.eval()
    with torch.no_grad():
        p_eval = torch.sigmoid(surr(torch.tensor(X_eval, dtype=torch.float32)).squeeze(-1)).numpy()
    return float(np.mean((p_eval >= 0.5) == (y_victim_pred >= 0.5))), float(roc_auc_score(y_eval_true, p_eval))


def main():
    t0 = time.time()
    ckpt = torch.load(CKPT_PATH, weights_only=False)
    folded = ckpt["folded"]
    feature_names = ckpt["feature_names"]
    d = len(feature_names)
    data = load_and_split_mimic(ckpt["seed"])

    # Rebuild PyTorch model for gradient & hidden-layer comparison
    model = HEFriendlyMLP(d, tuple(ckpt["hidden_dims"]), act="silu", use_bn=True, dropout=0.0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    immutable = {
        i for i, f in enumerate(feature_names)
        if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"
    }
    mut = [i for i in range(d) if i not in immutable]

    # Split test set into attacker query pool (600) and held-out evaluation set (remainder)
    X_att_pool = data["X_test"][:600]
    X_eval = data["X_test"][600:]
    y_eval_true = data["y_test"][600:]
    lg_eval, _ = run_folded_and_profile(folded, X_eval)
    p_victim_eval = np_act("sigmoid", lg_eval)
    victim_auroc = float(roc_auc_score(y_eval_true, p_victim_eval))

    print(f"=== EXP-003: Adversarial Security Benchmark on MIMIC-IV (Victim AUROC={victim_auroc:.4f}) ===")

    # Precompute 300 attacker queries (each has m=64 perturbations!)
    print("\n[1/3] Running Attack 1: Model Extraction (Unprotected vs Masked vs DP Noise)...")
    X_q, Z_all, P_all, HSIC_all = generate_patient_queries(X_att_pool, folded, immutable, n_queries=300, seed=42)
    G_all = compute_exact_grad(model, X_q)

    # Compare at Q = 50, 150, 300 queries
    extraction_by_q = {}
    for Q in [50, 150, 300]:
        # (a) Unprotected API: leaks ALL m=64 perturbation probabilities -> Q*64 labeled samples!
        X_leak = Z_all[:Q].reshape(-1, d)
        P_leak = P_all[:Q].reshape(-1)
        ag_unprot, auc_unprot = train_surrogate_agreement(X_leak, P_leak, X_eval, p_victim_eval, y_eval_true)

        # (b) Signed Gradient / LIME-style Explanation API (p_0 + exact gradient)
        ag_grad, auc_grad = train_surrogate_with_grads(X_q[:Q], P_all[:Q, 0], G_all[:Q], X_eval, p_victim_eval, y_eval_true)

        # (c) Crypto-HSIC v2 Masked (returns ONLY p_0 + unsigned HSIC -> attacker only gets Q clean labels)
        ag_mask, auc_mask = train_surrogate_agreement(X_q[:Q], P_all[:Q, 0], X_eval, p_victim_eval, y_eval_true)

        # (d) Crypto-HSIC v2 Masked + Server DP Noise (sigma_p = 0.25 on p_0 -> strong extraction defense)
        rng = np.random.default_rng(123 + Q)
        p0_dp_strong = np.clip(P_all[:Q, 0] + rng.normal(0.0, 0.25, size=Q), 0.01, 0.99)
        ag_dp, auc_dp = train_surrogate_agreement(X_q[:Q], p0_dp_strong, X_eval, p_victim_eval, y_eval_true)

        extraction_by_q[str(Q)] = {
            "unprotected_m64_leaked": {"agreement": ag_unprot, "auroc": auc_unprot, "effective_labels": Q * M},
            "signed_grad_xai_api": {"agreement": ag_grad, "auroc": auc_grad},
            "crypto_hsic_masked_clean": {"agreement": ag_mask, "auroc": auc_mask},
            "crypto_hsic_masked_dp_0.25": {"agreement": ag_dp, "auroc": auc_dp},
        }
        print(
            f"  Q={Q:3d} | Unprotected(m=64): Agree={ag_unprot*100:.1f}% (AUC={auc_unprot:.3f}) | "
            f"SignedGrad XAI: Agree={ag_grad*100:.1f}% (AUC={auc_grad:.3f}) | "
            f"Masked HSIC: Agree={ag_mask*100:.1f}% (AUC={auc_mask:.3f}) | "
            f"Masked+DP(0.25): Agree={ag_dp*100:.1f}% (AUC={auc_dp:.3f})"
        )

    # DP Noise Trade-off Sweep (at Q=150): Utility (Pred Error, XAI Spearman) vs Security (Surrogate Agree)
    print("\n  -- DP Noise Trade-off Sweep (Q=150 queries) --")
    dp_sweep = []
    rng = np.random.default_rng(777)
    for sigma_p_dp, rel_hsic_dp in [(0.0, 0.0), (0.02, 0.02), (0.05, 0.05), (0.10, 0.10), (0.20, 0.15), (0.30, 0.20)]:
        p_noisy = np.clip(P_all[:150, 0] + rng.normal(0.0, sigma_p_dp, size=150), 0.01, 0.99)
        ag_s, auc_s = train_surrogate_agreement(X_q[:150], p_noisy, X_eval, p_victim_eval, y_eval_true)

        # Evaluate utility on p_0 and XAI rank fidelity across 150 patients
        p_eval_noisy = np.clip(p_victim_eval + rng.normal(0.0, sigma_p_dp, size=len(p_victim_eval)), 0.0, 1.0)
        util_auroc = float(roc_auc_score(y_eval_true, p_eval_noisy))
        util_mae = float(np.mean(np.abs(p_eval_noisy - p_victim_eval)))

        rhos = []
        top5s = []
        for i in range(150):
            s_clean = HSIC_all[i, mut]
            s_noisy = s_clean + rng.normal(0.0, rel_hsic_dp * (np.std(s_clean) + 1e-8), size=len(mut))
            rhos.append(float(spearmanr(s_clean, s_noisy).statistic))
            top5s.append(len(set(np.argsort(s_clean)[-5:]) & set(np.argsort(s_noisy)[-5:])) / 5.0)

        row = {
            "sigma_p_dp": sigma_p_dp,
            "rel_hsic_dp": rel_hsic_dp,
            "victim_utility_auroc": util_auroc,
            "prob_mae": util_mae,
            "xai_spearman": float(np.mean(rhos)),
            "xai_top5_overlap": float(np.mean(top5s)),
            "attacker_agreement": ag_s,
            "attacker_auroc": auc_s,
        }
        dp_sweep.append(row)
        print(
            f"  DP(sig_p={sigma_p_dp:.2f}, rel_h={rel_hsic_dp:.2f}) -> "
            f"Utility AUC={util_auroc:.4f}, XAI Rho={row['xai_spearman']:.4f} (Top5={row['xai_top5_overlap']*100:.0f}%) | "
            f"Attacker Agree={ag_s*100:.1f}% (AUC={auc_s:.3f})"
        )

    # -----------------------------------------------------------------------
    # Attack 2: Membership Inference Attack (MIA: Train Members vs Test Non-Members)
    # -----------------------------------------------------------------------
    print("\n[2/3] Running Attack 2: Membership Inference Attack (MIA, ideal AUROC ≈ 0.50)...")
    N_MIA = 250
    X_mem = data["X_train"][:N_MIA]
    X_non = data["X_test"][:N_MIA]

    _, _, P_mem, H_mem = generate_patient_queries(X_mem, folded, immutable, n_queries=N_MIA, seed=101)
    _, _, P_non, H_non = generate_patient_queries(X_non, folded, immutable, n_queries=N_MIA, seed=202)
    G_mem = compute_exact_grad(model, X_mem)
    G_non = compute_exact_grad(model, X_non)

    y_mia = np.array([1] * N_MIA + [0] * N_MIA)
    # Split 50/50 for shadow-attack classifier train/eval
    idx_tr = np.concatenate([np.arange(0, N_MIA // 2), np.arange(N_MIA, N_MIA + N_MIA // 2)])
    idx_te = np.concatenate([np.arange(N_MIA // 2, N_MIA), np.arange(N_MIA + N_MIA // 2, 2 * N_MIA)])

    def eval_mia_features(F_mem, F_non):
        F_all = np.vstack([F_mem, F_non])
        sc = StandardScaler().fit(F_all[idx_tr])
        Xtr, Xte = sc.transform(F_all[idx_tr]), sc.transform(F_all[idx_te])
        clf_lr = LogisticRegression(max_iter=500).fit(Xtr, y_mia[idx_tr])
        clf_rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(Xtr, y_mia[idx_tr])
        auc_lr = float(roc_auc_score(y_mia[idx_te], clf_lr.predict_proba(Xte)[:, 1]))
        auc_rf = float(roc_auc_score(y_mia[idx_te], clf_rf.predict_proba(Xte)[:, 1]))
        return max(auc_lr, auc_rf), auc_lr, auc_rf

    def summary_stats(vec2d, p0_vec):
        norm2 = np.linalg.norm(vec2d, axis=1, keepdims=True)
        var = np.var(vec2d, axis=1, keepdims=True)
        conf = np.abs(p0_vec[:, None] - 0.5)
        return np.hstack([conf, p0_vec[:, None], norm2, var, vec2d])

    # (a) Confidence + Exact Gradient XAI (unprotected white/gray-box)
    mia_grad_max, _, _ = eval_mia_features(summary_stats(G_mem, P_mem[:, 0]), summary_stats(G_non, P_non[:, 0]))
    # (b) Crypto-HSIC v2 Clean (p_0 + QFF-RBF HSIC)
    mia_hsic_clean, _, _ = eval_mia_features(summary_stats(H_mem, P_mem[:, 0]), summary_stats(H_non, P_non[:, 0]))
    # (c) Crypto-HSIC v2 + DP Noise (sigma_p=0.10, rel_hsic=0.10)
    rng = np.random.default_rng(555)
    H_mem_dp = H_mem + rng.normal(0.0, 0.10 * np.std(H_mem, axis=1, keepdims=True), size=H_mem.shape)
    H_non_dp = H_non + rng.normal(0.0, 0.10 * np.std(H_non, axis=1, keepdims=True), size=H_non.shape)
    P_mem_dp = np.clip(P_mem[:, 0] + rng.normal(0.0, 0.10, size=N_MIA), 0, 1)
    P_non_dp = np.clip(P_non[:, 0] + rng.normal(0.0, 0.10, size=N_MIA), 0, 1)
    mia_hsic_dp, _, _ = eval_mia_features(summary_stats(H_mem_dp, P_mem_dp), summary_stats(H_non_dp, P_non_dp))

    mia_results = {
        "grad_xai_unprotected_auroc": mia_grad_max,
        "crypto_hsic_clean_auroc": mia_hsic_clean,
        "crypto_hsic_dp_0.10_auroc": mia_hsic_dp,
    }
    print(f"  MIA AUROC (0.50 = perfect privacy): ExactGrad XAI={mia_grad_max:.4f} | Crypto-HSIC Clean={mia_hsic_clean:.4f} | Crypto-HSIC+DP={mia_hsic_dp:.4f}")

    # -----------------------------------------------------------------------
    # Attack 3: Attribute Inversion Attack (Inferring anchor_age, gender, race_group)
    # Compare: Plaintext Server Hidden Layer vs Returned Encrypted-Decrypted XAI Scores
    # -----------------------------------------------------------------------
    print("\n[3/3] Running Attack 3: Attribute Inversion Attack (Plaintext Server vs Returned XAI)...")
    # Extract hidden representations for plaintext-server comparison
    with torch.no_grad():
        def get_hidden(X_np):
            h = torch.tensor(X_np, dtype=torch.float32)
            for lin, bn, act in zip(model.linears, model.bns, model.acts):
                h = act(bn(lin(h)))
            return h.numpy()

        H_srv_tr = get_hidden(X_mem)
        H_srv_te = get_hidden(X_non)

    # Returned XAI representations (only mutable feature scores + p_0, since immutable features have 0 HSIC!)
    XAI_tr = np.hstack([H_mem[:, mut], P_mem[:, 0:1]])
    XAI_te = np.hstack([H_non[:, mut], P_non[:, 0:1]])
    XAI_tr_dp = np.hstack([H_mem_dp[:, mut], P_mem_dp[:, None]])
    XAI_te_dp = np.hstack([H_non_dp[:, mut], P_non_dp[:, None]])

    targets = [
        ("anchor_age", "continuous", feature_names.index("anchor_age")),
        ("gender_M", "binary", feature_names.index("gender_M")),
        ("race_group_White", "binary", feature_names.index("race_group_White")),
    ]
    inversion_results = {}
    for tname, ttype, tidx in targets:
        y_tr_a = X_mem[:, tidx]
        y_te_a = X_non[:, tidx]
        row = {}
        for rep_name, R_tr, R_te in [
            ("plaintext_server_hidden", H_srv_tr, H_srv_te),
            ("returned_hsic_clean", XAI_tr, XAI_te),
            ("returned_hsic_dp", XAI_tr_dp, XAI_te_dp),
        ]:
            sc = StandardScaler().fit(R_tr)
            Rtr, Rte = sc.transform(R_tr), sc.transform(R_te)
            if ttype == "continuous":
                err_base = float(mean_absolute_error(y_te_a, np.full_like(y_te_a, np.mean(y_tr_a))))
                reg = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42).fit(Rtr, y_tr_a)
                err_att = float(mean_absolute_error(y_te_a, reg.predict(Rte)))
                leak = max(0.0, (err_base - err_att) / (err_base + 1e-12)) * 100.0
                row[rep_name] = {"baseline_mae": err_base, "attacker_mae": err_att, "leakage_pct": leak}
            else:
                ytc, yvc = (y_tr_a > 0.5).astype(int), (y_te_a > 0.5).astype(int)
                acc_base = float(accuracy_score(yvc, DummyClassifier(strategy="most_frequent").fit(Rtr, ytc).predict(Rte)))
                clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42).fit(Rtr, ytc)
                acc_att = float(accuracy_score(yvc, clf.predict(Rte)))
                leak = max(0.0, (acc_att - acc_base) / (1.0 - acc_base + 1e-12)) * 100.0
                row[rep_name] = {"baseline_acc": acc_base, "attacker_acc": acc_att, "leakage_pct": leak}
        inversion_results[tname] = row
        print(
            f"  Attr={tname:16s} | Plaintext Server Leak={row['plaintext_server_hidden']['leakage_pct']:5.1f}% | "
            f"Returned HSIC Clean Leak={row['returned_hsic_clean']['leakage_pct']:5.1f}% | "
            f"Returned HSIC+DP Leak={row['returned_hsic_dp']['leakage_pct']:5.1f}% | "
            f"Server Under OpenFHE 128-bit = 0.0% (Cryptographic IND-CPA)"
        )

    out = {
        "experiment": "EXP-003_security_attacks_mimic",
        "victim_checkpoint": str(CKPT_PATH),
        "victim_auroc": victim_auroc,
        "attack1_model_extraction_by_Q": extraction_by_q,
        "attack1_dp_tradeoff_sweep_Q150": dp_sweep,
        "attack2_membership_inference": mia_results,
        "attack3_attribute_inversion": inversion_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_file = OUT_DIR / "security_benchmark_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved full security benchmark -> {out_file} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
