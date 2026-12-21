#!/usr/bin/env python3
"""
EXP-010B: Complete XAI Faithfulness (vs Exact RBF, KernelSHAP, LIME, Legacy Gaussian),
Multi-m Scaling (32..512 + 3-Run Stability), and 4-Layer Security Audit
(MIA, Attribute Inversion on sex/race/age, Model Extraction Q=50/150/300)
on UCI Adult Census Income (DP-SGD Strict, seed=42).
"""

import json
import math
import sys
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
from numpy.polynomial.chebyshev import chebfit, chebval
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp003_security_attacks")
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp004_xai_faithfulness")
sys.path.insert(0, "/home/antigravity/hsic-he-research/experiments/exp010_adult_complete")
from run_security_benchmark import train_surrogate_agreement
from run_faithfulness_benchmark import hsic_sym_qff_gaussian_norm
from exp010a_train_adult import load_adult_leakfree

OUT_DIR = Path("/home/antigravity/hsic-he-research/experiments/exp010_adult_complete")
CKPT_PATH = OUT_DIR / "checkpoints" / "Adult_DPSGD_Strict_seed42.pt"

N_PATIENTS = 30
M_VALUES = [32, 64, 128, 256, 512]


def silu_np(z):
    return z / (1.0 + np.exp(-np.clip(z, -50, 50)))


def sig_np(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def forward_exact(layers, X):
    h1 = silu_np(X @ layers[0]["W"].T + layers[0]["b"])
    h2 = silu_np(h1 @ layers[1]["W"].T + layers[1]["b"])
    lg = (h2 @ layers[2]["W"].T + layers[2]["b"]).squeeze(-1)
    return sig_np(lg), h1, h2, lg


def build_cheb_twin(layers, bounds, deg=15):
    def fit(fn, a, b):
        k = np.arange(deg + 1)
        u = np.cos((2 * k + 1) * np.pi / (2 * (deg + 1)))
        return chebfit(u, fn(0.5 * (b - a) * u + 0.5 * (a + b)), deg)

    c0 = fit(silu_np, bounds[0]["safe_a"], bounds[0]["safe_b"])
    c1 = fit(silu_np, bounds[1]["safe_a"], bounds[1]["safe_b"])
    cs = fit(sig_np, bounds[2]["safe_a"], bounds[2]["safe_b"])

    def eval_fn(X):
        p0 = X @ layers[0]["W"].T + layers[0]["b"]
        a0, b0 = bounds[0]["safe_a"], bounds[0]["safe_b"]
        h1 = chebval(np.clip((2 * p0 - (a0 + b0)) / (b0 - a0), -1, 1), c0)
        p1 = h1 @ layers[1]["W"].T + layers[1]["b"]
        a1, b1 = bounds[1]["safe_a"], bounds[1]["safe_b"]
        h2 = chebval(np.clip((2 * p1 - (a1 + b1)) / (b1 - a1), -1, 1), c1)
        lg = (h2 @ layers[2]["W"].T + layers[2]["b"]).squeeze(-1)
        as_, bs_ = bounds[2]["safe_a"], bounds[2]["safe_b"]
        return np.clip(chebval(np.clip((2 * lg - (as_ + bs_)) / (bs_ - as_), -1, 1), cs), 0.0, 1.0)

    return eval_fn


def hsic_exact_rbf_norm(B_pm1, p, sz=1.0, sp=0.40):
    m = len(p)
    H = np.eye(m) - np.ones((m, m)) / m
    L = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2 * sp * sp))
    HLH = H @ L @ H
    return np.array([
        np.sum(np.exp(-cdist(B_pm1[:, j : j + 1], B_pm1[:, j : j + 1], "sqeuclidean") / (2 * sz * sz)) * HLH) / ((m - 1) ** 2)
        for j in range(B_pm1.shape[1])
    ])


def hsic_binary_sym_qff_norm(B_pm1, p, D=4, sz=1.0, sp=0.40):
    m = len(p)
    c1 = 0.5 * (1.0 - math.exp(-2.0 / (sz * sz)))
    gh_x, gh_w = np.polynomial.hermite.hermgauss(D)
    pos = gh_x > 0
    omegas = math.sqrt(2.0) * gh_x[pos] / sp
    wts = np.sqrt((gh_w[pos] * 2.0) / math.sqrt(math.pi))
    scores = np.zeros(B_pm1.shape[1], dtype=np.float64)
    scale = math.sqrt(c1) / float(m * (m - 1))
    B_scaled = B_pm1 * scale
    for w, wt in zip(omegas, wts):
        for fn in (np.cos, np.sin):
            f = wt * fn(w * p)
            fc = m * f - np.sum(f)
            dots = fc @ B_scaled
            scores += dots * dots
    return scores


def hsic_linear_norm(B_pm1, p):
    m = len(p)
    pc = p - np.mean(p)
    dots = pc @ B_pm1
    return (dots * dots) / ((m - 1) ** 2)


def eval_faithfulness(scores_mat, X_eval, y_eval, orig_p, baseline, pred_fn, mut_idx, k=5):
    comps, suffs = [], []
    del_p, ins_p = [], []
    for i, x0 in enumerate(X_eval):
        sc = scores_mat[i].copy()
        rank_mut = sorted(mut_idx, key=lambda j: abs(sc[j]), reverse=True)
        topk = rank_mut[:k]
        # Deletion: mask top-k to baseline
        x_del = x0.copy()
        x_del[topk] = baseline[topk]
        p_del = float(pred_fn(x_del[None, :])[0])
        # Insertion: start from baseline, keep immutable + top-k
        x_ins = baseline.copy()
        for j in range(len(x0)):
            if j not in mut_idx:
                x_ins[j] = x0[j]
        x_ins[topk] = x0[topk]
        p_ins = float(pred_fn(x_ins[None, :])[0])
        comps.append(abs(orig_p[i] - p_del))
        suffs.append(abs(orig_p[i] - p_ins))
        del_p.append(p_del)
        ins_p.append(p_ins)
    return {
        "comp_at_5": float(np.mean(comps)),
        "suff_at_5": float(np.mean(suffs)),
        "del_auc_at_5": float(roc_auc_score(y_eval, del_p)),
        "ins_auc_at_5": float(roc_auc_score(y_eval, ins_p)),
    }


def compute_exact_grad(layers, X):
    xt = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    W0, b0 = torch.tensor(layers[0]["W"], dtype=torch.float32), torch.tensor(layers[0]["b"], dtype=torch.float32)
    W1, b1 = torch.tensor(layers[1]["W"], dtype=torch.float32), torch.tensor(layers[1]["b"], dtype=torch.float32)
    W2, b2 = torch.tensor(layers[2]["W"], dtype=torch.float32), torch.tensor(layers[2]["b"], dtype=torch.float32)
    h1 = torch.nn.functional.silu(xt @ W0.T + b0)
    h2 = torch.nn.functional.silu(h1 @ W1.T + b1)
    p = torch.sigmoid((h2 @ W2.T + b2).squeeze(-1))
    p.sum().backward()
    return xt.grad.detach().numpy()


def main():
    t0 = time.time()
    ckpt = torch.load(CKPT_PATH, weights_only=False)
    layers, bounds, fnames = ckpt["layers"], ckpt["bounds"], ckpt["feature_names"]
    eps = float(ckpt["epsilon"])
    d = len(fnames)
    data = load_adult_leakfree(ckpt["seed"])
    baseline = np.mean(data["X_train"], axis=0)

    immutable = {i for i, f in enumerate(fnames) if f == "age" or f.startswith("sex_") or f.startswith("race_")}
    mut = [i for i in range(d) if i not in immutable]

    X_tr, y_tr = data["X_train"], data["y_train"]
    X_te, y_te = data["X_test"], data["y_test"]
    pos_i = np.where(y_te == 1)[0][: N_PATIENTS // 2]
    neg_i = np.where(y_te == 0)[0][: N_PATIENTS // 2]
    eval_idx = np.concatenate([pos_i, neg_i])
    X_eval, y_eval = X_te[eval_idx], y_te[eval_idx]

    pred_exact = lambda X: forward_exact(layers, np.atleast_2d(X))[0]
    pred_cheb = build_cheb_twin(layers, bounds, deg=15)
    orig_p = pred_exact(X_eval)
    print(f"=== EXP-010B: Adult Income (eps={eps:.2f}, d={d}, mutable={len(mut)}, Eval AUROC={roc_auc_score(y_eval, orig_p):.4f}) ===", flush=True)

    # 1. Faithfulness vs Exact RBF, KernelSHAP, LIME & Legacy Gaussian
    bg_km = shap.kmeans(X_tr, 25)
    shap_exp = shap.KernelExplainer(pred_exact, bg_km)
    lime_exp = LimeTabularExplainer(X_tr, feature_names=fnames, mode="classification", random_state=42)

    methods = [
        "Coalition_HE_QFF_m64", "Coalition_HE_QFF_m256", "Coalition_HE_QFF_m512",
        "Coalition_HE_QFF_m64_DP", "Coalition_Exact_RBF_m64", "Gaussian_HE_Legacy_m64",
        "KernelSHAP", "LIME",
    ]
    scores = {k: np.zeros((N_PATIENTS, d)) for k in methods}
    rng = np.random.default_rng(42)

    for i, x0 in enumerate(X_eval):
        for m_val, key in [(64, "Coalition_HE_QFF_m64"), (256, "Coalition_HE_QFF_m256"), (512, "Coalition_HE_QFF_m512")]:
            B = rng.binomial(1, 0.5, size=(m_val, d)).astype(np.float64)
            B[0, :] = 1.0
            for imm in immutable: B[:, imm] = 1.0
            B_pm1 = 2.0 * B - 1.0
            for imm in immutable: B_pm1[:, imm] = 0.0
            Z = B * x0[None, :] + (1.0 - B) * baseline[None, :]
            p_ch = pred_cheb(Z)
            sc = hsic_binary_sym_qff_norm(B_pm1, p_ch, D=4)
            scores[key][i] = sc
            if m_val == 64:
                scores["Coalition_HE_QFF_m64_DP"][i] = sc + rng.normal(0.0, 3.0e-4, size=d)
                scores["Coalition_Exact_RBF_m64"][i] = hsic_exact_rbf_norm(B_pm1, pred_exact(Z))
        # Unified Legacy Gaussian local perturbation (Sym-QFF D=4, row 0 = x0, immutable untouched)
        Zg = np.repeat(x0[None, :], 64, axis=0).astype(np.float64)
        for j in mut:
            Zg[1:, j] += rng.normal(0.0, 0.5, size=63)
        Zg_std = np.zeros_like(Zg)
        for j in mut:
            s = np.std(Zg[:, j])
            if s > 1e-6:
                Zg_std[:, j] = (Zg[:, j] - np.mean(Zg[:, j])) / s
        scores["Gaussian_HE_Legacy_m64"][i] = hsic_sym_qff_gaussian_norm(Zg_std, pred_cheb(Zg), D=4)
        # SHAP (nsamples=200 unified with MIMIC/ECG) & LIME
        sv = shap_exp.shap_values(x0, nsamples=200, silent=True)
        scores["KernelSHAP"][i] = np.abs(np.asarray(sv).reshape(-1))
        le = lime_exp.explain_instance(x0, lambda arr: np.column_stack([1 - pred_exact(arr), pred_exact(arr)]), num_features=d, num_samples=500)
        lm = dict(le.local_exp[1])
        scores["LIME"][i] = np.array([abs(lm.get(j, 0.0)) for j in range(d)])

    faith_res = {}
    for k in methods:
        m = eval_faithfulness(scores[k], X_eval, y_eval, orig_p, baseline, pred_exact, mut, k=5)
        if k.startswith("Coalition_HE_QFF_m64"):
            rhos = [spearmanr(scores["Coalition_Exact_RBF_m64"][i, mut], scores[k][i, mut]).statistic for i in range(N_PATIENTS)]
            m["spearman_vs_rbf"] = float(np.mean(rhos))
        faith_res[k] = m
        print(f"  [Faithfulness {k:24s}] Comp@5={m['comp_at_5']:.4f} | Suff@5={m['suff_at_5']:.4f} | DelAUC={m['del_auc_at_5']:.4f} | InsAUC={m['ins_auc_at_5']:.4f}", flush=True)

    # 2. Multi-m Scaling (32..512) + 3-Run Stability
    multi_m = {}
    for m_val in M_VALUES:
        run_scores = []
        rhos_rbf, t5_rbf = [], []
        for r_seed in [101, 202, 303]:
            r_rng = np.random.default_rng(r_seed + m_val)
            rs = np.zeros((N_PATIENTS, d))
            for i, x0 in enumerate(X_eval):
                B = r_rng.binomial(1, 0.5, size=(m_val, d)).astype(np.float64)
                B[0, :] = 1.0
                for imm in immutable: B[:, imm] = 1.0
                B_pm1 = 2.0 * B - 1.0
                for imm in immutable: B_pm1[:, imm] = 0.0
                Z = B * x0[None, :] + (1.0 - B) * baseline[None, :]
                sc = hsic_binary_sym_qff_norm(B_pm1, pred_cheb(Z), D=4)
                rs[i] = sc
                if r_seed == 101:
                    g = hsic_exact_rbf_norm(B_pm1, pred_exact(Z))
                    rhos_rbf.append(spearmanr(g[mut], sc[mut]).statistic)
                    t5_rbf.append(len(set(np.argsort(g[mut])[-5:]) & set(np.argsort(sc[mut])[-5:])) / 5.0)
            run_scores.append(rs)
        fm = eval_faithfulness(run_scores[0], X_eval, y_eval, orig_p, baseline, pred_exact, mut, k=5)
        stabs = []
        for i in range(N_PATIENTS):
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                stabs.append(spearmanr(run_scores[a][i, mut], run_scores[b][i, mut]).statistic)
        fm["spearman_vs_rbf"] = float(np.mean(rhos_rbf))
        fm["top5_vs_rbf"] = float(np.mean(t5_rbf))
        fm["stability_spearman"] = float(np.mean(stabs))
        multi_m[str(m_val)] = fm
        print(f"  [Multi-m={m_val:3d}] Comp={fm['comp_at_5']:.4f} Suff={fm['suff_at_5']:.4f} InsAUC={fm['ins_auc_at_5']:.4f} Rho={fm['spearman_vs_rbf']:.4f} Stab={fm['stability_spearman']:.3f}", flush=True)

    # 3. 4-Layer Security Audit (MIA + Attribute Inversion + Model Extraction)
    N_SEC = 400
    X_m_in, y_m_in = X_tr[:N_SEC], y_tr[:N_SEC]
    X_m_out, y_m_out = X_te[:N_SEC], y_te[:N_SEC]
    p_in, h1_in, h2_in, _ = forward_exact(layers, X_m_in)
    p_out, h1_out, h2_out, _ = forward_exact(layers, X_m_out)
    g_in = compute_exact_grad(layers, X_m_in)
    g_out = compute_exact_grad(layers, X_m_out)

    # 3A. MIA (Loss + Confidence + GradNorm + Unified Coalition-HSIC LR/RF MIA!)
    bce_fn = lambda p, y: -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1 - 1e-6)))
    y_mem = np.concatenate([np.ones(N_SEC), np.zeros(N_SEC)])
    loss_sc = np.concatenate([-bce_fn(p_in, y_m_in), -bce_fn(p_out, y_m_out)])
    conf_sc = np.concatenate([np.abs(p_in - 0.5), np.abs(p_out - 0.5)])
    grad_sc = np.concatenate([-np.linalg.norm(g_in, axis=1), -np.linalg.norm(g_out, axis=1)])

    N_MIA = 250
    def _coal_hp(X_in, sd):
        r_loc = np.random.default_rng(sd)
        H_arr = np.zeros((len(X_in), d)); P0_arr = np.zeros(len(X_in))
        for ii in range(len(X_in)):
            Bm = r_loc.binomial(1, 0.5, size=(64, d)).astype(np.float64); Bm[0, :] = 1.0
            for imm in immutable: Bm[:, imm] = 1.0
            Bpm = 2.0 * Bm - 1.0
            for imm in immutable: Bpm[:, imm] = 0.0
            Zm = Bm * X_in[ii : ii + 1] + (1.0 - Bm) * baseline[None, :]
            pz = pred_exact(Zm); P0_arr[ii] = pz[0]; H_arr[ii] = hsic_binary_sym_qff_norm(Bpm, pz, D=4)
        return H_arr, P0_arr
    Hm_in, Pm_in = _coal_hp(X_tr[:N_MIA], 101)
    Hm_out, Pm_out = _coal_hp(X_te[:N_MIA], 202)
    def _mia_feat(V, p0):
        return np.hstack([np.abs(p0[:, None] - 0.5), p0[:, None], np.linalg.norm(V, axis=1, keepdims=True), np.var(V, axis=1, keepdims=True), V])
    F_mia = np.vstack([_mia_feat(Hm_in, Pm_in), _mia_feat(Hm_out, Pm_out)])
    ym250 = np.array([1] * N_MIA + [0] * N_MIA)
    itr250 = np.concatenate([np.arange(0, N_MIA // 2), np.arange(N_MIA, N_MIA + N_MIA // 2)])
    ite250 = np.concatenate([np.arange(N_MIA // 2, N_MIA), np.arange(N_MIA + N_MIA // 2, 2 * N_MIA)])
    sc_mia = StandardScaler().fit(F_mia[itr250])
    a_lr = float(roc_auc_score(ym250[ite250], LogisticRegression(max_iter=500).fit(sc_mia.transform(F_mia[itr250]), ym250[itr250]).predict_proba(sc_mia.transform(F_mia[ite250]))[:, 1]))
    a_rf = float(roc_auc_score(ym250[ite250], RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(sc_mia.transform(F_mia[itr250]), ym250[itr250]).predict_proba(sc_mia.transform(F_mia[ite250]))[:, 1]))
    mia_res = {
        "coalition_hsic_clean": max(a_lr, a_rf),
        "coalition_hsic_lr": a_lr,
        "coalition_hsic_rf": a_rf,
        "loss_mia_auroc": float(roc_auc_score(y_mem, loss_sc)),
        "conf_mia_auroc": float(roc_auc_score(y_mem, conf_sc)),
        "exact_grad_mia_auroc": float(roc_auc_score(y_mem, grad_sc)),
    }
    print(f"  [MIA Audit] CoalitionHSIC={mia_res['coalition_hsic_clean']:.4f} | Loss={mia_res['loss_mia_auroc']:.4f} | Conf={mia_res['conf_mia_auroc']:.4f} | ExactGrad={mia_res['exact_grad_mia_auroc']:.4f}", flush=True)

    # 3B. Attribute Inversion (Plaintext Server h1/h2 vs Encrypted Server 0% vs Returned HSIC+DP)
    p_s, h1_s, h2_s, _ = forward_exact(layers, X_te[:400])
    hsic_400 = np.zeros((400, d))
    B64 = rng.binomial(1, 0.5, size=(64, d)).astype(np.float64)
    B64[0, :] = 1.0
    for imm in immutable: B64[:, imm] = 1.0
    B64_pm1 = 2.0 * B64 - 1.0
    for imm in immutable: B64_pm1[:, imm] = 0.0
    for i in range(400):
        Z = B64 * X_te[i : i + 1] + (1.0 - B64) * baseline[None, :]
        hsic_400[i] = hsic_binary_sym_qff_norm(B64_pm1, pred_exact(Z), D=4) + rng.normal(0.0, 3.0e-4, size=d)
    p_400_dp = p_s + rng.normal(0.0, 0.05, size=400)
    out_feat = np.hstack([p_400_dp[:, None], hsic_400])
    srv_feat = np.hstack([h1_s, h2_s])

    inv_res = {}
    for attr_name, target_arr in [
        ("sex_male", data["sens_test"]["sex"][:400]),
        ("race_white", data["sens_test"]["race"][:400]),
        ("age_gt_40", (data["sens_test"]["age"][:400] > 40).astype(int)),
    ]:
        maj = max(np.mean(target_arr[200:] == 1), np.mean(target_arr[200:] == 0))
        sc_srv = StandardScaler().fit(srv_feat[:200])
        clf_srv = LogisticRegression(max_iter=500).fit(sc_srv.transform(srv_feat[:200]), target_arr[:200])
        srv_acc = float(accuracy_score(target_arr[200:], clf_srv.predict(sc_srv.transform(srv_feat[200:]))))
        srv_auc = float(roc_auc_score(target_arr[200:], clf_srv.predict_proba(sc_srv.transform(srv_feat[200:]))[:, 1]))
        norm_leak = float(max(0.0, (srv_acc - maj) / (1.0 - maj + 1e-12)) * 100.0)

        sc_out = StandardScaler().fit(out_feat[:200])
        clf_out = LogisticRegression(max_iter=500).fit(sc_out.transform(out_feat[:200]), target_arr[:200])
        out_auc = float(roc_auc_score(target_arr[200:], clf_out.predict_proba(sc_out.transform(out_feat[200:]))[:, 1]))
        inv_res[attr_name] = {
            "majority_baseline": float(maj),
            "plaintext_server_acc": srv_acc, "plaintext_server_auroc": srv_auc,
            "plaintext_server_advantage": float(max(0.0, srv_acc - maj)),
            "plaintext_server_norm_leak_pct": round(norm_leak, 2),
            "encrypted_server_leakage": 0.0,
            "returned_hsic_dp_auroc": out_auc,
        }
        print(f"  [Attr Inversion {attr_name:10s}] Plaintext Server Acc={srv_acc*100:.1f}% (NormLeak={norm_leak:.1f}%, AUC={srv_auc:.3f}) | Encrypted Server=0.0% | Returned HSIC+DP AUC={out_auc:.3f}", flush=True)

    # 3C. Unified Soft-Label PyTorch Model Extraction (Q = 50, 150, 300 — identical to MIMIC & ECG!)
    X_pool = X_te[400:1000]
    X_hold = X_te[1000:2000]
    y_hold_true = y_te[1000:2000]
    p_hold_vic = pred_exact(X_hold)
    ext_res = {}
    for Q in [50, 150, 300]:
        Xq = X_pool[:Q]
        pq = pred_exact(Xq)
        X_leak, p_leak = [], []
        r_ext = np.random.default_rng(42)
        for i in range(Q):
            Bm = r_ext.binomial(1, 0.5, size=(64, d)).astype(np.float64); Bm[0, :] = 1.0
            for imm in immutable: Bm[:, imm] = 1.0
            Z = Bm * Xq[i : i + 1] + (1.0 - Bm) * baseline[None, :]
            X_leak.append(Z); p_leak.append(pred_exact(Z))
        ag_u, auc_u = train_surrogate_agreement(np.vstack(X_leak), np.concatenate(p_leak), X_hold, p_hold_vic, y_hold_true)
        ag_m, auc_m = train_surrogate_agreement(Xq, pq, X_hold, p_hold_vic, y_hold_true)
        r_n = np.random.default_rng(123 + Q)
        pq_dp = np.clip(pq + r_n.normal(0.0, 0.25, size=Q), 0.01, 0.99)
        ag_d, auc_d = train_surrogate_agreement(Xq, pq_dp, X_hold, p_hold_vic, y_hold_true)

        ext_res[f"Q={Q}"] = {
            "unprotected_m64_leaked": {"agreement": ag_u, "auroc": auc_u},
            "masked_1pt_clean": {"agreement": ag_m, "auroc": auc_m},
            "masked_1pt_dp": {"agreement": ag_d, "auroc": auc_d},
        }
        print(f"  [Model Extraction Q={Q:3d}] Leaked(64x): {ag_u*100:.1f}% (AUC {auc_u:.3f}) -> Masked: {ag_m*100:.1f}% (AUC {auc_m:.3f}) -> Masked+OptNoise(0.25): {ag_d*100:.1f}% (AUC {auc_d:.3f})", flush=True)

    # 4. Plot Adult Faithfulness + Multi-m figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    bar_m = ["Gaussian_HE_Legacy_m64", "LIME", "KernelSHAP", "Coalition_HE_QFF_m64", "Coalition_HE_QFF_m512"]
    bar_l = ["Old Gauss\nHSIC", "LIME", "KernelSHAP", "Crypto-HSIC\n(m=64)", "Crypto-HSIC\n(m=512)"]
    x = np.arange(len(bar_m))
    w = 0.35
    ax1.bar(x - w / 2, [faith_res[k]["comp_at_5"] for k in bar_m], w, label="Comprehensiveness@5 (↑)", color="#4E79A7")
    ax1.bar(x + w / 2, [faith_res[k]["suff_at_5"] for k in bar_m], w, label="Sufficiency Loss@5 (↓)", color="#E15759")
    ax1.set_xticks(x); ax1.set_xticklabels(bar_l, fontsize=9)
    ax1.set_title("Adult Income (DP-SGD eps={:.2f}): Faithfulness vs SHAP & LIME".format(eps), fontweight="bold")
    ax1.legend(); ax1.grid(axis="y", alpha=0.25)

    ms = M_VALUES
    ax2.plot(ms, [multi_m[str(m)]["spearman_vs_rbf"] for m in ms], "o-", lw=2.2, label="Spearman vs Exact RBF (↑)", color="#59A14F")
    ax2.plot(ms, [multi_m[str(m)]["stability_spearman"] for m in ms], "s-", lw=2.2, label="3-Run Stability (↑)", color="#F28E2B")
    ax2.plot(ms, [multi_m[str(m)]["ins_auc_at_5"] for m in ms], "^--", lw=2.0, label="Insertion AUC@5 (↑)", color="#4E79A7")
    ax2.set_xscale("log", base=2); ax2.set_xticks(ms); ax2.set_xticklabels([str(m) for m in ms])
    ax2.set_xlabel("Coalition Size m (1 Ciphertext SIMD)"); ax2.set_ylim(0, 1.05)
    ax2.set_title("Adult Multi-m Scaling & Ranking Stability (32 → 512)", fontweight="bold")
    ax2.legend(); ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "adult_faithfulness_and_multi_m.png", dpi=160)

    out = {
        "dataset": "UCI Adult Census Income (OpenML 48K, 45,222 clean, 41 features)",
        "dp_sgd_epsilon": eps,
        "faithfulness": faith_res,
        "multi_m": multi_m,
        "security_audit": {"mia": mia_res, "attribute_inversion": inv_res, "model_extraction": ext_res},
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(OUT_DIR / "adult_faithfulness_and_security.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nEXP-010B COMPLETE in {out['runtime_sec']}s -> adult_faithfulness_and_security.json")


if __name__ == "__main__":
    main()
