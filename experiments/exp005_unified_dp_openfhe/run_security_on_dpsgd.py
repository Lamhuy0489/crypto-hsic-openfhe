#!/usr/bin/env python3
"""
EXP-005D: Re-measure Adversarial Security Benchmarks on the NEW Unified Model:
  - Victim: DPSGD_Strict_2L_seed42.pt (epsilon=5.08, delta=1e-5, strictly No-BN)
  - XAI: Binary-Coalition Sym-QFF-RBF HSIC (D=4, m=64, normalized scale, calibrated DP)

Re-evaluates all 3 attacks:
  1. Model Extraction (Unprotected m=64 leaked vs SignedGrad vs Coalition Masked Clean vs Masked+DP)
  2. Membership Inference Attack (MIA: Train vs Test, ideal = 0.50) -> verifying formal DP-SGD effect!
  3. Attribute Inversion Attack (anchor_age, gender_M, race_group_White)
"""

import json
import math
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp001_mimic_arch_search")
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp003_security_attacks")
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp004_xai_faithfulness")
from train_and_search import HEFriendlyMLP, load_and_split_mimic, np_act, run_folded_and_profile
from run_security_benchmark import compute_exact_grad, train_surrogate_agreement, train_surrogate_with_grads
from run_faithfulness_benchmark import hsic_binary_coalition_sym_qff_norm

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments" / "exp005_unified_dp_openfhe"
CKPT_PATH = OUT_DIR / "checkpoints" / "DPSGD_Strict_2L_seed42.pt"
M = 64


def generate_coalition_queries(X_pool, baseline, folded, immutable, n_queries, seed=42):
    rng = np.random.default_rng(seed)
    d = X_pool.shape[1]
    X_q = X_pool[:n_queries]
    Z_all = np.zeros((n_queries, M, d), dtype=np.float64)
    P_all = np.zeros((n_queries, M), dtype=np.float64)
    HSIC_all = np.zeros((n_queries, d), dtype=np.float64)

    for i in range(n_queries):
        B = rng.binomial(1, 0.5, size=(M, d)).astype(np.float64)
        B[0, :] = 1.0
        for imm in immutable:
            B[:, imm] = 1.0
        B_pm1 = 2.0 * B - 1.0
        for imm in immutable:
            B_pm1[:, imm] = 0.0

        Z = B * X_q[i : i + 1] + (1.0 - B) * baseline[None, :]
        lg, _ = run_folded_and_profile(folded, Z)
        pr = np_act("sigmoid", lg)
        Z_all[i] = Z
        P_all[i] = pr
        HSIC_all[i] = hsic_binary_coalition_sym_qff_norm(B_pm1, pr, D=4)
    return X_q, Z_all, P_all, HSIC_all


def main():
    t0 = time.time()
    ckpt = torch.load(CKPT_PATH, weights_only=False)
    folded = ckpt["folded"]
    feature_names = ckpt["feature_names"]
    d = len(feature_names)
    data = load_and_split_mimic(ckpt["seed"])
    baseline = np.mean(data["X_train"], axis=0)

    model = HEFriendlyMLP(d, tuple(ckpt["hidden_dims"]), act="silu", use_bn=False, dropout=0.0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    immutable = {
        i for i, f in enumerate(feature_names)
        if f.startswith("gender") or f.startswith("race_group") or f == "anchor_age"
    }
    mut = [i for i in range(d) if i not in immutable]

    X_att_pool = data["X_test"][:600]
    X_eval = data["X_test"][600:]
    y_eval_true = data["y_test"][600:]
    lg_eval, _ = run_folded_and_profile(folded, X_eval)
    p_victim_eval = np_act("sigmoid", lg_eval)
    victim_auroc = float(roc_auc_score(y_eval_true, p_victim_eval))

    print(f"=== EXP-005D: Security Re-Audit on Unified DP-SGD (eps={ckpt['dp_sgd']['epsilon_total_conservative']:.2f}) + Coalition HSIC ===")
    print(f"Victim AUROC={victim_auroc:.4f}")

    # 1. Model Extraction
    print("\n[1/3] Attack 1: Model Extraction (Coalition Unprotected m=64 vs Masked vs Masked+DP)...")
    X_q, Z_all, P_all, HSIC_all = generate_coalition_queries(X_att_pool, baseline, folded, immutable, n_queries=300, seed=42)
    G_all = compute_exact_grad(model, X_q)

    extraction = {}
    for Q in [50, 150, 300]:
        ag_u, auc_u = train_surrogate_agreement(Z_all[:Q].reshape(-1, d), P_all[:Q].reshape(-1), X_eval, p_victim_eval, y_eval_true)
        ag_g, auc_g = train_surrogate_with_grads(X_q[:Q], P_all[:Q, 0], G_all[:Q], X_eval, p_victim_eval, y_eval_true)
        ag_m, auc_m = train_surrogate_agreement(X_q[:Q], P_all[:Q, 0], X_eval, p_victim_eval, y_eval_true)
        rng = np.random.default_rng(123 + Q)
        p_dp05 = np.clip(P_all[:Q, 0] + rng.normal(0.0, 0.05, size=Q), 0.01, 0.99)
        p_dp25 = np.clip(P_all[:Q, 0] + rng.normal(0.0, 0.25, size=Q), 0.01, 0.99)
        ag_d05, auc_d05 = train_surrogate_agreement(X_q[:Q], p_dp05, X_eval, p_victim_eval, y_eval_true)
        ag_d25, auc_d25 = train_surrogate_agreement(X_q[:Q], p_dp25, X_eval, p_victim_eval, y_eval_true)

        extraction[str(Q)] = {
            "unprotected_m64": {"agree": ag_u, "auroc": auc_u},
            "signed_grad_xai": {"agree": ag_g, "auroc": auc_g},
            "coalition_masked_clean": {"agree": ag_m, "auroc": auc_m},
            "coalition_masked_dp05": {"agree": ag_d05, "auroc": auc_d05},
            "coalition_masked_dp25": {"agree": ag_d25, "auroc": auc_d25},
        }
        print(
            f"  Q={Q:3d} | Unprot(m=64): {ag_u*100:.1f}% (AUC {auc_u:.3f}) | "
            f"SignedGrad: {ag_g*100:.1f}% | Masked: {ag_m*100:.1f}% | "
            f"Masked+DP(0.05): {ag_d05*100:.1f}% | Masked+DP(0.25): {ag_d25*100:.1f}% (AUC {auc_d25:.3f})"
        )

    # 2. Membership Inference Attack (MIA)
    print("\n[2/3] Attack 2: Membership Inference Attack (MIA on DP-SGD eps=5.08, ideal=0.50)...")
    N_MIA = 250
    X_mem, X_non = data["X_train"][:N_MIA], data["X_test"][:N_MIA]
    _, _, P_mem, H_mem = generate_coalition_queries(X_mem, baseline, folded, immutable, N_MIA, seed=101)
    _, _, P_non, H_non = generate_coalition_queries(X_non, baseline, folded, immutable, N_MIA, seed=202)
    G_mem, G_non = compute_exact_grad(model, X_mem), compute_exact_grad(model, X_non)

    y_mia = np.array([1] * N_MIA + [0] * N_MIA)
    idx_tr = np.concatenate([np.arange(0, N_MIA // 2), np.arange(N_MIA, N_MIA + N_MIA // 2)])
    idx_te = np.concatenate([np.arange(N_MIA // 2, N_MIA), np.arange(N_MIA + N_MIA // 2, 2 * N_MIA)])

    def eval_mia(F_m, F_n):
        F = np.vstack([F_m, F_n])
        sc = StandardScaler().fit(F[idx_tr])
        Xtr, Xte = sc.transform(F[idx_tr]), sc.transform(F[idx_te])
        a1 = float(roc_auc_score(y_mia[idx_te], LogisticRegression(max_iter=500).fit(Xtr, y_mia[idx_tr]).predict_proba(Xte)[:, 1]))
        a2 = float(roc_auc_score(y_mia[idx_te], RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(Xtr, y_mia[idx_tr]).predict_proba(Xte)[:, 1]))
        return max(a1, a2)

    def stats(V, p0):
        return np.hstack([np.abs(p0[:, None] - 0.5), p0[:, None], np.linalg.norm(V, axis=1, keepdims=True), np.var(V, axis=1, keepdims=True), V])

    rng = np.random.default_rng(555)
    H_mem_dp = H_mem + rng.normal(0.0, 3.0e-4, size=H_mem.shape)
    H_non_dp = H_non + rng.normal(0.0, 3.0e-4, size=H_non.shape)
    P_mem_dp = np.clip(P_mem[:, 0] + rng.normal(0.0, 0.05, size=N_MIA), 0, 1)
    P_non_dp = np.clip(P_non[:, 0] + rng.normal(0.0, 0.05, size=N_MIA), 0, 1)

    mia_grad = eval_mia(stats(G_mem, P_mem[:, 0]), stats(G_non, P_non[:, 0]))
    mia_clean = eval_mia(stats(H_mem, P_mem[:, 0]), stats(H_non, P_non[:, 0]))
    mia_dp = eval_mia(stats(H_mem_dp, P_mem_dp), stats(H_non_dp, P_non_dp))
    print(f"  MIA AUROC (0.50 = random): ExactGrad={mia_grad:.4f} | Coalition HSIC Clean={mia_clean:.4f} | Coalition HSIC+DP={mia_dp:.4f}")

    # 3. Attribute Inversion Attack
    print("\n[3/3] Attack 3: Attribute Inversion Attack (Plaintext Server Hidden vs Returned Coalition HSIC)...")
    with torch.no_grad():
        def get_hidden(X_np):
            h = torch.tensor(X_np, dtype=torch.float32)
            for lin, act in zip(model.linears, model.acts):
                h = act(lin(h))
            return h.numpy()
        H_srv_tr, H_srv_te = get_hidden(X_mem), get_hidden(X_non)

    XAI_tr, XAI_te = np.hstack([H_mem[:, mut], P_mem[:, 0:1]]), np.hstack([H_non[:, mut], P_non[:, 0:1]])
    XAI_tr_dp, XAI_te_dp = np.hstack([H_mem_dp[:, mut], P_mem_dp[:, None]]), np.hstack([H_non_dp[:, mut], P_non_dp[:, None]])

    inv = {}
    for tname, ttype, tidx in [
        ("anchor_age", "continuous", feature_names.index("anchor_age")),
        ("gender_M", "binary", feature_names.index("gender_M")),
        ("race_group_White", "binary", feature_names.index("race_group_White")),
    ]:
        yt, yv = X_mem[:, tidx], X_non[:, tidx]
        row = {}
        for rname, Rtr_raw, Rte_raw in [
            ("plaintext_server_hidden", H_srv_tr, H_srv_te),
            ("returned_coalition_hsic_clean", XAI_tr, XAI_te),
            ("returned_coalition_hsic_dp", XAI_tr_dp, XAI_te_dp),
        ]:
            sc = StandardScaler().fit(Rtr_raw)
            Rtr, Rte = sc.transform(Rtr_raw), sc.transform(Rte_raw)
            if ttype == "continuous":
                eb = float(mean_absolute_error(yv, np.full_like(yv, np.mean(yt))))
                ea = float(mean_absolute_error(yv, MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42).fit(Rtr, yt).predict(Rte)))
                leak = max(0.0, (eb - ea) / (eb + 1e-12)) * 100.0
            else:
                ytc, yvc = (yt > 0.5).astype(int), (yv > 0.5).astype(int)
                ab = float(accuracy_score(yvc, DummyClassifier(strategy="most_frequent").fit(Rtr, ytc).predict(Rte)))
                aa = float(accuracy_score(yvc, MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42).fit(Rtr, ytc).predict(Rte)))
                leak = max(0.0, (aa - ab) / (1.0 - ab + 1e-12)) * 100.0
            row[rname] = round(leak, 2)
        inv[tname] = row
        print(f"  Attr={tname:16s} | Plaintext Server={row['plaintext_server_hidden']:5.1f}% | Coalition HSIC Clean={row['returned_coalition_hsic_clean']:5.1f}% | Coalition HSIC+DP={row['returned_coalition_hsic_dp']:5.1f}% | OpenFHE Server=0.0%")

    rep = {
        "experiment": "EXP-005D_security_reaudit_dpsgd_coalition",
        "dp_sgd_epsilon": ckpt["dp_sgd"]["epsilon_total_conservative"],
        "victim_auroc": victim_auroc,
        "attack1_model_extraction": extraction,
        "attack2_mia_auroc": {"exact_grad": mia_grad, "coalition_hsic_clean": mia_clean, "coalition_hsic_dp": mia_dp},
        "attack3_attribute_inversion_leak_pct": inv,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = OUT_DIR / "exp005d_security_reaudit_report.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\nSaved -> {out_p} ({rep['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
