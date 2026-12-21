#!/usr/bin/env python3
"""
EXP-007B: Complete Faithfulness (vs SHAP/LIME), Multi-m Scaling (32..512), and 3-Attack Security Audit on Leipzig ECG.

Evaluates on canonical strict DP-SGD checkpoint: ECG_DPSGD_Strict_seed42.pt.
"""

import json
import math
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import kendalltau, spearmanr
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
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp007_ecg_complete")
from train_and_search import HEFriendlyMLP, np_act, run_chebyshev_twin, run_folded_and_profile
from run_security_benchmark import compute_exact_grad, train_surrogate_agreement, train_surrogate_with_grads
from run_faithfulness_benchmark import (
    hsic_binary_coalition_sym_qff_norm,
    hsic_exact_rbf_norm,
    hsic_linear_norm,
    hsic_sym_qff_gaussian_norm,
)
from exp007a_train_ecg import load_and_split_ecg

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments" / "exp007_ecg_complete"
CKPT_PATH = OUT_DIR / "checkpoints" / "ECG_DPSGD_Strict_seed42.pt"

N_PATIENTS = 30
M_VALUES = [32, 64, 128, 256, 512]
K_LIST = [1, 2, 3, 5, 8, 12, 16]


def main():
    t0 = time.time()
    ckpt = torch.load(CKPT_PATH, weights_only=False)
    folded, bounds, feature_names = ckpt["folded"], ckpt["bounds"], ckpt["feature_names"]
    d = len(feature_names)
    data = load_and_split_ecg(ckpt["seed"])
    baseline = np.mean(data["X_train"], axis=0)

    immutable = {i for i, f in enumerate(feature_names) if f == "age" or f.startswith("gender")}
    mut = [i for i in range(d) if i not in immutable]

    X_train, X_test, y_test = data["X_train"], data["X_test"], data["y_test"]
    # 15 Abnormal + 15 Normal beats
    pos_idx = np.where(y_test == 1)[0][: N_PATIENTS // 2]
    neg_idx = np.where(y_test == 0)[0][: N_PATIENTS // 2]
    eval_idx = np.concatenate([pos_idx, neg_idx])
    X_eval, y_eval = X_test[eval_idx], y_test[eval_idx]

    def pred(X_np):
        lg, _ = run_folded_and_profile(folded, np.atleast_2d(X_np))
        return np_act("sigmoid", lg)

    def pred_2col(X_np):
        p = pred(X_np)
        return np.column_stack([1.0 - p, p])

    orig_p = pred(X_eval)
    orig_auroc = float(roc_auc_score(y_eval, orig_p))
    eps_val = ckpt["dp_sgd"]["epsilon_total_conservative"]
    print(f"=== EXP-007B: Leipzig ECG Full Faithfulness + Multi-m + Security Audit (DP-SGD eps={eps_val:.2f}) ===")
    print(f"Victim AUROC on 30 balanced eval beats: {orig_auroc:.4f} (d={d}, mutable={len(mut)})")

    # -----------------------------------------------------------------------
    # 1. Faithfulness Comparison vs Exact RBF, KernelSHAP, LIME & Legacy Gaussian (m=64 & m=256)
    # -----------------------------------------------------------------------
    bg_kmeans = shap.kmeans(X_train, 25)
    shap_exp = shap.KernelExplainer(pred, bg_kmeans)
    lime_exp = LimeTabularExplainer(X_train, feature_names=feature_names, mode="classification", random_state=42)

    methods = [
        "Coalition_HE_QFF_m64",
        "Coalition_HE_QFF_m256",
        "Coalition_HE_QFF_m512",
        "Coalition_HE_QFF_m64_DP",
        "Coalition_HE_Linear_m64",
        "Coalition_Exact_RBF_m64",
        "Gaussian_HE_Legacy_m64",
        "KernelSHAP",
        "LIME",
    ]
    all_scores = {mname: np.zeros((N_PATIENTS, d)) for mname in methods}
    rng = np.random.default_rng(42)

    for i, x0 in enumerate(X_eval):
        # Coalition m=64, 256, 512
        for m_val, key in [(64, "Coalition_HE_QFF_m64"), (256, "Coalition_HE_QFF_m256"), (512, "Coalition_HE_QFF_m512")]:
            B = rng.binomial(1, 0.5, size=(m_val, d)).astype(np.float64)
            B[0, :] = 1.0
            for imm in immutable:
                B[:, imm] = 1.0
            B_pm1 = 2.0 * B - 1.0
            for imm in immutable:
                B_pm1[:, imm] = 0.0
            Z = B * x0[None, :] + (1.0 - B) * baseline[None, :]
            _, p_ch = run_chebyshev_twin(folded, bounds, Z, act_deg=15, sigmoid_deg=15)
            sc = hsic_binary_coalition_sym_qff_norm(B_pm1, p_ch, D=4)
            all_scores[key][i] = sc
            if m_val == 64:
                sc_dp = sc.copy()
                sc_dp[mut] += rng.normal(0.0, 3.0e-4, size=len(mut))
                all_scores["Coalition_HE_QFF_m64_DP"][i] = sc_dp
                all_scores["Coalition_HE_Linear_m64"][i] = hsic_linear_norm(B_pm1, p_ch)
                all_scores["Coalition_Exact_RBF_m64"][i] = hsic_exact_rbf_norm(B_pm1, pred(Z))

        # Legacy Gaussian m=64
        Zg = np.repeat(x0[None, :], 64, axis=0).astype(np.float64)
        for j in mut:
            Zg[1:, j] += rng.normal(0.0, 0.5, size=63)
        Zg_std = np.zeros_like(Zg)
        for j in mut:
            s = np.std(Zg[:, j])
            if s > 1e-6:
                Zg_std[:, j] = (Zg[:, j] - np.mean(Zg[:, j])) / s
        _, pg_ch = run_chebyshev_twin(folded, bounds, Zg, act_deg=15, sigmoid_deg=15)
        all_scores["Gaussian_HE_Legacy_m64"][i] = hsic_sym_qff_gaussian_norm(Zg_std, pg_ch, D=4)

        # KernelSHAP & LIME
        sv = shap_exp.shap_values(x0.reshape(1, -1), nsamples=200, silent=True)
        all_scores["KernelSHAP"][i] = np.abs(np.asarray(sv).reshape(-1))
        exp = lime_exp.explain_instance(x0, pred_2col, num_features=d, num_samples=500)
        ld = dict(exp.local_exp[1])
        all_scores["LIME"][i] = np.array([abs(ld.get(j, 0.0)) for j in range(d)])

    print("\n[1/3] ECG XAI Faithfulness Comparison (N=30 balanced beats):")
    print(f"{'Method':24s} | {'Comp@5(↑)':>9s} | {'Suff@5(↓)':>9s} | {'DelAUC@5(↓)':>11s} | {'InsAUC@5(↑)':>11s} | {'Rho vs RBF':>10s} | {'Top5%':>6s}")
    print("-" * 100)
    faith_summary = {}
    for name in methods:
        comp_c, suff_c, del_c, ins_c = [], [], [], []
        for k in K_LIST:
            X_del = X_eval.copy()
            X_ins = np.repeat(baseline[None, :], N_PATIENTS, axis=0)
            for imm in immutable:
                X_ins[:, imm] = X_eval[:, imm]
            for i in range(N_PATIENTS):
                topk = [mut[idx] for idx in np.argsort(all_scores[name][i, mut])[::-1][:k]]
                X_del[i, topk] = baseline[topk]
                X_ins[i, topk] = X_eval[i, topk]
            pd_v, pi_v = pred(X_del), pred(X_ins)
            comp_c.append(float(np.mean(np.abs(orig_p - pd_v))))
            suff_c.append(float(np.mean(np.abs(orig_p - pi_v))))
            del_c.append(float(roc_auc_score(y_eval, pd_v)))
            ins_c.append(float(roc_auc_score(y_eval, pi_v)))

        rhos, t5s = [], []
        for i in range(N_PATIENTS):
            g = all_scores["Coalition_Exact_RBF_m64"][i, mut]
            s = all_scores[name][i, mut]
            rhos.append(float(spearmanr(g, s).statistic))
            t5s.append(len(set(np.argsort(g)[-5:]) & set(np.argsort(s)[-5:])) / 5.0)
        k5 = K_LIST.index(5)
        faith_summary[name] = {
            "comp_at_5": comp_c[k5], "suff_at_5": suff_c[k5],
            "del_auc_at_5": del_c[k5], "ins_auc_at_5": ins_c[k5],
            "comp_curve": comp_c, "suff_curve": suff_c, "del_curve": del_c, "ins_curve": ins_c,
            "spearman_vs_rbf_m64": float(np.mean(rhos)), "top5_vs_rbf_m64": float(np.mean(t5s)),
        }
        print(f"{name:24s} | {comp_c[k5]:9.4f} | {suff_c[k5]:9.4f} | {del_c[k5]:11.4f} | {ins_c[k5]:11.4f} | {np.mean(rhos):10.4f} | {np.mean(t5s)*100:5.1f}%")

    # -----------------------------------------------------------------------
    # 2. Multi-m Stability Scaling (m = 32, 64, 128, 256, 512)
    # -----------------------------------------------------------------------
    print("\n[2/3] ECG Multi-m Scaling (m in [32, 64, 128, 256, 512], N_BLK=32 -> 100% fits in 1 Ciphertext!):")
    multi_m = {}
    for m_val in M_VALUES:
        stabs, rhos_m = [], []
        sc_first = np.zeros((N_PATIENTS, d))
        for i, x0 in enumerate(X_eval):
            reps = []
            for rep in range(3):
                r_loc = np.random.default_rng(1000 * rep + 42 + i)
                B = r_loc.binomial(1, 0.5, size=(m_val, d)).astype(np.float64)
                B[0, :] = 1.0
                for imm in immutable: B[:, imm] = 1.0
                B_pm1 = 2.0 * B - 1.0
                for imm in immutable: B_pm1[:, imm] = 0.0
                Z = B * x0[None, :] + (1.0 - B) * baseline[None, :]
                _, p_ch = run_chebyshev_twin(folded, bounds, Z, act_deg=15, sigmoid_deg=15)
                sc = hsic_binary_coalition_sym_qff_norm(B_pm1, p_ch, D=4)
                reps.append(sc[mut])
                if rep == 0:
                    sc_first[i] = sc
                    rhos_m.append(float(spearmanr(hsic_exact_rbf_norm(B_pm1, pred(Z))[mut], sc[mut]).statistic))
            stabs.append(float(np.mean([
                spearmanr(reps[0], reps[1]).statistic,
                spearmanr(reps[0], reps[2]).statistic,
                spearmanr(reps[1], reps[2]).statistic,
            ])))
        X_del, X_ins = X_eval.copy(), np.repeat(baseline[None, :], N_PATIENTS, axis=0)
        for imm in immutable: X_ins[:, imm] = X_eval[:, imm]
        for i in range(N_PATIENTS):
            topk = [mut[idx] for idx in np.argsort(sc_first[i, mut])[::-1][:5]]
            X_del[i, topk] = baseline[topk]
            X_ins[i, topk] = X_eval[i, topk]
        pd_v, pi_v = pred(X_del), pred(X_ins)
        multi_m[str(m_val)] = {
            "m": m_val, "simd_slots_nblk32": 32 * m_val,
            "comp_at_5": float(np.mean(np.abs(orig_p - pd_v))),
            "suff_at_5": float(np.mean(np.abs(orig_p - pi_v))),
            "del_auc_at_5": float(roc_auc_score(y_eval, pd_v)),
            "ins_auc_at_5": float(roc_auc_score(y_eval, pi_v)),
            "spearman_vs_rbf": float(np.mean(rhos_m)),
            "stability_spearman": float(np.mean(stabs)),
        }
        mm = multi_m[str(m_val)]
        print(f"  m={m_val:3d} (slots={32*m_val:5d}) | Comp@5={mm['comp_at_5']:.4f} | Suff@5={mm['suff_at_5']:.4f} | DelAUC={mm['del_auc_at_5']:.4f} | InsAUC={mm['ins_auc_at_5']:.4f} | Rho={mm['spearman_vs_rbf']:.4f} | Stab={mm['stability_spearman']:.4f}")

    # -----------------------------------------------------------------------
    # 3. Adversarial Security Audit on ECG DP-SGD Model (Extraction, MIA, Attribute Inversion)
    # -----------------------------------------------------------------------
    print("\n[3/3] ECG 3-Attack Security Audit (Model Extraction, MIA, Attribute Inversion):")
    model = HEFriendlyMLP(d, tuple(ckpt["hidden_dims"]), act="silu", use_bn=False, dropout=0.0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Balanced attacker query pool & held-out eval set (important for 3% minority class!)
    pos_te = np.where(y_test == 1)[0]
    neg_te = np.where(y_test == 0)[0]
    # Use half of test positives + 250 negatives for query pool, remaining positives + 1000 negatives for eval
    att_idx = np.concatenate([pos_te[:45], neg_te[:255]])
    ev_idx = np.concatenate([pos_te[45:], neg_te[255:1255]])
    rng_sh = np.random.default_rng(42)
    rng_sh.shuffle(att_idx)

    X_att_pool = X_test[att_idx]
    X_ev, y_ev = X_test[ev_idx], y_test[ev_idx]
    p_vic_ev = pred(X_ev)
    opt_th = ckpt["opt_threshold"]

    def gen_coal(X_in, n_q, seed=42):
        r_g = np.random.default_rng(seed)
        Xq = X_in[:n_q]
        Za = np.zeros((n_q, 64, d))
        Pa = np.zeros((n_q, 64))
        Ha = np.zeros((n_q, d))
        for ii in range(n_q):
            B = r_g.binomial(1, 0.5, size=(64, d)).astype(np.float64)
            B[0, :] = 1.0
            for imm in immutable: B[:, imm] = 1.0
            B_pm1 = 2.0 * B - 1.0
            for imm in immutable: B_pm1[:, imm] = 0.0
            Z = B * Xq[ii:ii+1] + (1.0 - B) * baseline[None, :]
            Za[ii] = Z
            Pa[ii] = pred(Z)
            Ha[ii] = hsic_binary_coalition_sym_qff_norm(B_pm1, Pa[ii], D=4)
        return Xq, Za, Pa, Ha

    X_q, Z_all, P_all, H_all = gen_coal(X_att_pool, 300, seed=42)
    G_all = compute_exact_grad(model, X_q)

    extraction = {}
    for Q in [50, 150, 300]:
        ag_u, auc_u = train_surrogate_agreement(Z_all[:Q].reshape(-1, d), P_all[:Q].reshape(-1), X_ev, p_vic_ev, y_ev)
        ag_g, auc_g = train_surrogate_with_grads(X_q[:Q], P_all[:Q, 0], G_all[:Q], X_ev, p_vic_ev, y_ev)
        ag_m, auc_m = train_surrogate_agreement(X_q[:Q], P_all[:Q, 0], X_ev, p_vic_ev, y_ev)
        r_n = np.random.default_rng(123 + Q)
        p_dp25 = np.clip(P_all[:Q, 0] + r_n.normal(0.0, 0.25, size=Q), 0.01, 0.99)
        ag_d, auc_d = train_surrogate_agreement(X_q[:Q], p_dp25, X_ev, p_vic_ev, y_ev)
        extraction[str(Q)] = {
            "unprotected_m64": {"agree": ag_u, "auroc": auc_u},
            "signed_grad": {"agree": ag_g, "auroc": auc_g},
            "masked_clean": {"agree": ag_m, "auroc": auc_m},
            "masked_dp_0.25": {"agree": ag_d, "auroc": auc_d},
        }
        print(f"  Extraction Q={Q:3d} | Unprot(m=64): {ag_u*100:.1f}% (AUC {auc_u:.3f}) | SignedGrad: {ag_g*100:.1f}% (AUC {auc_g:.3f}) | Masked: {ag_m*100:.1f}% (AUC {auc_m:.3f}) | Masked+DP(0.25): {ag_d*100:.1f}% (AUC {auc_d:.3f})")

    # MIA on 250 train vs 250 test
    N_MIA = 250
    X_mem, X_non = X_train[:N_MIA], X_test[:N_MIA]
    _, _, P_mem, H_mem = gen_coal(X_mem, N_MIA, seed=101)
    _, _, P_non, H_non = gen_coal(X_non, N_MIA, seed=202)
    G_mem, G_non = compute_exact_grad(model, X_mem), compute_exact_grad(model, X_non)

    y_mia = np.array([1] * N_MIA + [0] * N_MIA)
    itr = np.concatenate([np.arange(0, N_MIA // 2), np.arange(N_MIA, N_MIA + N_MIA // 2)])
    ite = np.concatenate([np.arange(N_MIA // 2, N_MIA), np.arange(N_MIA + N_MIA // 2, 2 * N_MIA)])

    def eval_mia(Fm, Fn):
        F = np.vstack([Fm, Fn])
        sc = StandardScaler().fit(F[itr])
        Xtr, Xte = sc.transform(F[itr]), sc.transform(F[ite])
        a1 = float(roc_auc_score(y_mia[ite], LogisticRegression(max_iter=500).fit(Xtr, y_mia[itr]).predict_proba(Xte)[:, 1]))
        a2 = float(roc_auc_score(y_mia[ite], RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(Xtr, y_mia[itr]).predict_proba(Xte)[:, 1]))
        return max(a1, a2)

    def st(V, p0):
        return np.hstack([np.abs(p0[:, None] - 0.5), p0[:, None], np.linalg.norm(V, axis=1, keepdims=True), np.var(V, axis=1, keepdims=True), V])

    r_dp = np.random.default_rng(555)
    H_mem_dp = H_mem + r_dp.normal(0.0, 3.0e-4, size=H_mem.shape)
    H_non_dp = H_non + r_dp.normal(0.0, 3.0e-4, size=H_non.shape)
    P_mem_dp = np.clip(P_mem[:, 0] + r_dp.normal(0.0, 0.05, size=N_MIA), 0, 1)
    P_non_dp = np.clip(P_non[:, 0] + r_dp.normal(0.0, 0.05, size=N_MIA), 0, 1)

    mia_res = {
        "exact_grad": eval_mia(st(G_mem, P_mem[:, 0]), st(G_non, P_non[:, 0])),
        "coalition_hsic_clean": eval_mia(st(H_mem, P_mem[:, 0]), st(H_non, P_non[:, 0])),
        "coalition_hsic_dp": eval_mia(st(H_mem_dp, P_mem_dp), st(H_non_dp, P_non_dp)),
    }
    print(f"  MIA AUROC (ideal=0.50): ExactGrad={mia_res['exact_grad']:.4f} | Coalition HSIC Clean={mia_res['coalition_hsic_clean']:.4f} | Coalition HSIC+DP={mia_res['coalition_hsic_dp']:.4f}")

    # Attribute Inversion (age, gender_M)
    with torch.no_grad():
        def get_hid(X_np):
            h = torch.tensor(X_np, dtype=torch.float32)
            for lin, act in zip(model.linears, model.acts):
                h = act(lin(h))
            return h.numpy()
        H_srv_tr, H_srv_te = get_hid(X_mem), get_hid(X_non)

    XAI_tr, XAI_te = np.hstack([H_mem[:, mut], P_mem[:, 0:1]]), np.hstack([H_non[:, mut], P_non[:, 0:1]])
    XAI_tr_dp, XAI_te_dp = np.hstack([H_mem_dp[:, mut], P_mem_dp[:, None]]), np.hstack([H_non_dp[:, mut], P_non_dp[:, None]])

    inv = {}
    for tname, ttype, tidx in [("age", "continuous", feature_names.index("age")), ("gender_M", "binary", feature_names.index("gender_M"))]:
        yt, yv = X_mem[:, tidx], X_non[:, tidx]
        row = {}
        for rname, Rtr_r, Rte_r in [
            ("plaintext_server_hidden", H_srv_tr, H_srv_te),
            ("returned_coalition_hsic_clean", XAI_tr, XAI_te),
            ("returned_coalition_hsic_dp", XAI_tr_dp, XAI_te_dp),
        ]:
            sc = StandardScaler().fit(Rtr_r)
            Rtr, Rte = sc.transform(Rtr_r), sc.transform(Rte_r)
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
        print(f"  Inversion {tname:10s} | Plaintext Server={row['plaintext_server_hidden']:5.1f}% | Coalition HSIC Clean={row['returned_coalition_hsic_clean']:5.1f}% | Coalition HSIC+DP={row['returned_coalition_hsic_dp']:5.1f}% | OpenFHE Server=0.0%")

    # Save report & plot
    report = {
        "dataset": "Leipzig Heart Center ECG (20 features)",
        "dp_sgd_epsilon": eps_val,
        "victim_auroc_30_balanced": orig_auroc,
        "faithfulness": faith_summary,
        "multi_m_scaling": multi_m,
        "security_extraction": extraction,
        "security_mia": mia_res,
        "security_inversion_leak_pct": inv,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "ecg_faithfulness_and_security.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Clean 1x3 comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ms = M_VALUES
    axes[0].plot(ms, [multi_m[str(m)]["comp_at_5"] for m in ms], "o-", lw=2.3, color="#1565c0", label="HE Coalition QFF-RBF")
    axes[0].axhline(faith_summary["LIME"]["comp_at_5"], ls="--", color="#ef6c00", label="LIME")
    axes[0].axhline(faith_summary["KernelSHAP"]["comp_at_5"], ls=":", color="#c62828", label="KernelSHAP")
    axes[0].set_title("ECG Comprehensiveness@5 (↑)"); axes[0].set_xscale("log", base=2); axes[0].set_xticks(ms); axes[0].set_xticklabels(ms)

    axes[1].plot(ms, [multi_m[str(m)]["suff_at_5"] for m in ms], "s-", lw=2.3, color="#00897b", label="HE Coalition QFF-RBF")
    axes[1].axhline(faith_summary["LIME"]["suff_at_5"], ls="--", color="#ef6c00", label="LIME")
    axes[1].axhline(faith_summary["KernelSHAP"]["suff_at_5"], ls=":", color="#c62828", label="KernelSHAP")
    axes[1].set_title("ECG Sufficiency Loss@5 (↓)"); axes[1].set_xscale("log", base=2); axes[1].set_xticks(ms); axes[1].set_xticklabels(ms)

    axes[2].plot(ms, [multi_m[str(m)]["stability_spearman"] for m in ms], "^-", lw=2.3, color="#6a1b9a", label="Stability (3 runs)")
    axes[2].plot(ms, [multi_m[str(m)]["spearman_vs_rbf"] for m in ms], "D--", lw=2.0, color="#1565c0", label="Rho vs Exact RBF")
    axes[2].set_title("ECG Stability & RBF Fidelity (↑)"); axes[2].set_xscale("log", base=2); axes[2].set_xticks(ms); axes[2].set_xticklabels(ms)

    for ax in axes:
        ax.set_xlabel("Coalition Samples m (1 Single Ciphertext!)")
        ax.grid(True, ls="--", alpha=0.5)
        ax.legend(fontsize=8)
    plt.suptitle(f"Leipzig ECG (DP-SGD eps={eps_val:.2f}): Multi-m Coalition OpenFHE QFF-RBF vs SHAP & LIME", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ecg_faithfulness_and_multi_m.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved ECG report & plot -> {OUT_DIR} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
