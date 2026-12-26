#!/usr/bin/env python3
"""
EXP-019C: Major Revision Suite — Part C
Covers:
  - MC5 + Table 13 #9: Empirical Error Decomposition (E_quad, E_act, E_trig, E_CKKS),
         empirical verification of Ranking Preservation Theorem (h_k - h_l > 2E),
         and pure-XOR vs asymmetric interaction boundary test.
  - MC9 + Table 13 #20: Attribute Inference Decomposition into:
         from_x0_minus_sens, from_plaintext_hidden, prediction_only (p0),
         hsic_only (h), and prediction_plus_hsic (p0, h).
  - MC9 + Table 13 #21: Model Extraction Attack exploiting FULL explanation (p0, HSIC)
         via gradient-aligned multi-task surrogate MLP + output noise sigma_out trade-off
         quantifying BOTH extraction defense AND prediction/explanation utility loss.
  - Table 13 #25, #26, #27: Multi-case study (High / Mid / Low / Failure-tail cases)
         with explicit normalized |KernelSHAP| vs Crypto-HSIC, plus full list of
         30 initial and 18 selected Leipzig ECG waveform features for Appendix B.
"""

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.polynomial.chebyshev import chebfit, chebinterpolate, chebval
from scipy.spatial.distance import cdist
from scipy.stats import qmc, spearmanr
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp019_major_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/exp018_round5_kernelshap_audit"))
sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))
sys.path.insert(0, str(ROOT / "experiments/exp017_round3_final_audit"))

from ks_matrix import ks_masks, ks_matrix
import exp016c_full_plaintext_audit as e16
import exp017a_part1_ecg18_train_cv_xai as p1


def gen_sobol_antithetic(d: int, m: int, seed: int = 42) -> np.ndarray:
    n_pairs = (m - 2) // 2
    pow2 = 1
    while pow2 < max(1, n_pairs):
        pow2 *= 2
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    half = (sampler.random(n=pow2)[:n_pairs] >= 0.5).astype(np.float64)
    S = np.zeros((m, d), dtype=np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    S[2 : 2 + 2 * n_pairs : 2] = half
    S[3 : 2 + 2 * n_pairs : 2] = 1.0 - half
    return S


def exact_rbf_hsic(S01: np.ndarray, p: np.ndarray, sp: float = 0.40) -> np.ndarray:
    m = len(p)
    c_x = math.exp(-2.0)
    Kp = np.exp(-cdist(p[:, None], p[:, None], "sqeuclidean") / (2.0 * sp * sp))
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    return (2.0 * (1.0 - c_x) / float((m - 1) ** 2)) * np.einsum("mi,mn,ni->i", S_bar, Kp, S_bar)


def qff_hsic(S01: np.ndarray, p: np.ndarray, sp: float = 0.40, d_qff: int = 4, cheb_trig_deg: int | None = None) -> np.ndarray:
    m = len(p)
    c_x = math.exp(-2.0)
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    xi, w_gh = np.polynomial.hermite.hermgauss(d_qff)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / sp
    a_j = w_gh[pos] / math.sqrt(math.pi)
    scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    sc = np.zeros(S01.shape[1], dtype=np.float64)
    for om, aj in zip(omegas, a_j):
        if cheb_trig_deg is None:
            cv = np.cos(om * p)
            sv = np.sin(om * p)
        else:
            a, b = -0.1, 1.1
            cc = chebinterpolate(lambda u, w=om: np.cos(w * (0.5 * (b - a) * u + 0.5 * (a + b))), cheb_trig_deg)
            cs = chebinterpolate(lambda u, w=om: np.sin(w * (0.5 * (b - a) * u + 0.5 * (a + b))), cheb_trig_deg)
            u = (2.0 * p - (a + b)) / (b - a)
            cv = chebval(u, cc)
            sv = chebval(u, cs)
        sc += 2.0 * float(aj) * ((S_bar.T @ cv) ** 2 + (S_bar.T @ sv) ** 2)
    return scale * sc


def eval_cheb_mlp_exact_bounds(layers, bounds, X: np.ndarray, deg: int = 15) -> np.ndarray:
    silu = lambda z: z / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    h = np.atleast_2d(X).astype(np.float64)
    for li in range(len(layers) - 1):
        pre = h @ layers[li]["W"].T + layers[li]["b"]
        a, b = bounds[li]["safe_a"], bounds[li]["safe_b"]
        c = chebinterpolate(lambda u: silu(0.5 * (b - a) * u + 0.5 * (a + b)), deg)
        h = chebval((2.0 * pre - (a + b)) / (b - a), c)
    lg = (h @ layers[-1]["W"].T + layers[-1]["b"]).squeeze(-1)
    a, b = bounds[-1]["safe_a"], bounds[-1]["safe_b"]
    cs = chebinterpolate(lambda u: sig(0.5 * (b - a) * u + 0.5 * (a + b)), deg)
    return np.atleast_1d(chebval((2.0 * lg - (a + b)) / (b - a), cs))


def train_explanation_surrogate(
    X_q: np.ndarray, p_q: np.ndarray, hsic_q: np.ndarray | None, X_te: np.ndarray, y_target_test: np.ndarray, lam_exp: float = 0.0, seed: int = 42
):
    """
    Trains a PyTorch surrogate MLP (32->16->1) on attacker queries (X_q, p_q).
    When hsic_q is provided and lam_exp > 0, ALSO aligns the normalized input-gradient magnitude
    |d f_sur / d x| with sqrt(HSIC(x)) — faithfully modeling an adversary exploiting the FULL
    returned explanation (p0, HSIC) per Major Comment 9 & Table 13 #21!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = X_q.shape[1]
    model = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    Xt = torch.tensor(X_q, dtype=torch.float32)
    pt = torch.tensor(np.clip(p_q, 1e-5, 1.0 - 1e-5), dtype=torch.float32)
    ht = None
    if hsic_q is not None and lam_exp > 0:
        # Target normalized importance profile sqrt(max(hsic, 0))
        h_norm = np.sqrt(np.maximum(hsic_q, 0.0))
        h_norm = h_norm / (np.linalg.norm(h_norm, axis=1, keepdims=True) + 1e-8)
        ht = torch.tensor(h_norm, dtype=torch.float32)

    for _ in range(120):
        opt.zero_grad()
        if ht is not None:
            Xt_req = Xt.detach().clone().requires_grad_(True)
            logits = model(Xt_req).squeeze(-1)
            probs = torch.sigmoid(logits)
            loss_p = nn.functional.binary_cross_entropy(probs.clamp(1e-6, 1 - 1e-6), pt)
            grads = torch.autograd.grad(probs.sum(), Xt_req, create_graph=True)[0]
            g_abs = torch.abs(grads)
            g_norm = g_abs / (torch.norm(g_abs, dim=1, keepdim=True) + 1e-8)
            loss_exp = 1.0 - (g_norm * ht).sum(dim=1).mean()  # cosine alignment loss
            loss = loss_p + lam_exp * loss_exp
        else:
            logits = model(Xt).squeeze(-1)
            probs = torch.sigmoid(logits)
            loss = nn.functional.binary_cross_entropy(probs.clamp(1e-6, 1 - 1e-6), pt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        p_te = torch.sigmoid(model(torch.tensor(X_te, dtype=torch.float32)).squeeze(-1)).numpy()
    agr = float(accuracy_score(y_target_test, (p_te >= 0.5).astype(int)) * 100.0)
    auc = float(roc_auc_score(y_target_test, p_te)) if len(np.unique(y_target_test)) > 1 else 0.5
    return round(agr, 1), round(auc, 4)


def main():
    t_all = time.time()
    print("=== EXP-019C: MC5 ERROR DECOMP + MC9 SECURITY DECOMP + CASES + ECG FEATURES ===", flush=True)

    all_ds = e16.load_all_4_datasets()
    bundle_dir = ROOT / "experiments/exp016_round2_clean_datasets/openfhe_a5_eval_bundle"
    bmeta = json.loads((bundle_dir / "bundle_meta.json").read_text())

    # Load ECG-18f cleanly
    df_ecg = pd.read_csv(p1.ECG_CSV)
    wave_cols = [c for c in df_ecg.columns if c not in p1.META_COLS]
    p1_json = json.loads((ROOT / "experiments/exp017_round3_final_audit/ecg18/part1_train_cv_xai.json").read_text())
    cols18 = p1_json["outer_18waveform_features"]
    sp_ecg = p1_json["outer_split"]
    df_e_tr = df_ecg[df_ecg["subject_id"].isin(sp_ecg["train_subjects"])].reset_index(drop=True)
    df_e_va = df_ecg[df_ecg["subject_id"].isin(sp_ecg["val_subjects"])].reset_index(drop=True)
    df_e_te = df_ecg[df_ecg["subject_id"].isin(sp_ecg["test_subjects"])].reset_index(drop=True)
    ecg_fd = p1.fit_transform_18(df_e_tr, df_e_va, df_e_te, cols18)

    # Recompute exact ExtraTrees Gini importances on train split to document all 30 initial vs 18 selected features!
    sub_counts = df_e_tr["subject_id"].value_counts()
    w_et = df_e_tr["subject_id"].map(lambda s: 1.0 / sub_counts[s]).values.astype(np.float64)
    w_et = w_et * (len(w_et) / w_et.sum())
    et = ExtraTreesClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    et.fit(df_e_tr[wave_cols].values.astype(np.float32), df_e_tr["Target_Abnormal"].values.astype(np.int64), sample_weight=w_et)
    order_et = np.argsort(et.feature_importances_)[::-1]
    ecg_feature_inventory = {
        "n_initial_waveform_features": len(wave_cols),
        "n_selected_features": len(cols18),
        "all_30_ranked": [
            {
                "rank": int(r + 1),
                "feature": wave_cols[idx],
                "gini_importance": round(float(et.feature_importances_[idx]), 5),
                "selected": wave_cols[idx] in cols18,
            }
            for r, idx in enumerate(order_et)
        ],
        "selected_18_exact": cols18,
    }
    print(f"  [ECG Feature Inventory] Total={len(wave_cols)}, Selected={len(cols18)}", flush=True)

    # =========================================================================
    # PART 1: MC5 — EMPIRICAL ERROR DECOMPOSITION & RANKING-PRESERVATION VERIFICATION
    # =========================================================================
    print("\n--- PART 1: MC5 ERROR DECOMPOSITION & RANKING PRESERVATION THEOREM ---", flush=True)
    mc5_res = {}
    ds_map = [("MIMIC-IV", "mimic"), ("Leipzig ECG", "ecg"), ("UCI Adult", "adult"), ("FICO HELOC", "heloc")]
    for ds_name, bkey in ds_map:
        arr = np.load(bundle_dir / f"{bkey}_bundle.npz")
        layers = [
            {"W": arr["W0"], "b": arr["b0"]},
            {"W": arr["W1"], "b": arr["b1"]},
            {"W": arr["W2"], "b": arr["b2"]},
        ]
        bounds = bmeta[bkey]["bounds"]
        baseline = arr["baseline"].astype(np.float64)
        X_ev = arr["X_eval"].astype(np.float64)  # exact 20 encrypted queries
        d = int(arr["W0"].shape[1])
        S = gen_sobol_antithetic(d, 512, seed=42)
        c_x = math.exp(-2.0)

        def pred_exact(X):
            h = X
            for li in range(2):
                pre = h @ layers[li]["W"].T + layers[li]["b"]
                h = pre / (1.0 + np.exp(-np.clip(pre, -50.0, 50.0)))
            lg = (h @ layers[2]["W"].T + layers[2]["b"]).squeeze(-1)
            return 1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0)))

        e_quad_list, e_act_list, e_trig_list, e_tot_pt_list = [], [], [], []
        bound_quad_list, eta_emp_list, max_dp_list = [], [], []
        pairs_above_2E = 0
        pairs_above_2E_preserved = 0
        total_pairs = 0
        total_flipped = 0
        flipped_below_2E = 0
        rhos_pt_poly = []

        for qi in range(len(X_ev)):
            x0 = X_ev[qi]
            X_pert = S * x0[None, :] + (1.0 - S) * baseline[None, :]
            p_ex = pred_exact(X_pert)
            p_ch = eval_cheb_mlp_exact_bounds(layers, bounds, X_pert, deg=15)

            h_exact = exact_rbf_hsic(S, p_ex, sp=0.40)
            h_qff = qff_hsic(S, p_ex, sp=0.40, d_qff=4, cheb_trig_deg=None)
            h_act = qff_hsic(S, p_ch, sp=0.40, d_qff=4, cheb_trig_deg=None)
            h_trig = qff_hsic(S, p_ch, sp=0.40, d_qff=4, cheb_trig_deg=13)

            # Empirical max kernel error eta = max_{i,j} |K_ij - K_hat_ij| on this query's actual p_ex!
            dp_max = float(np.max(p_ex) - np.min(p_ex))
            max_dp_list.append(dp_max)
            Kp_ex = np.exp(-cdist(p_ex[:, None], p_ex[:, None], "sqeuclidean") / (2.0 * 0.40 * 0.40))
            xi, w_gh = np.polynomial.hermite.hermgauss(4)
            pos = xi > 0
            oms = (math.sqrt(2.0) * xi[pos]) / 0.40
            ajs = w_gh[pos] / math.sqrt(math.pi)
            Kp_hat = np.zeros_like(Kp_ex)
            for om, aj in zip(oms, ajs):
                Kp_hat += 2.0 * float(aj) * (np.outer(np.cos(om * p_ex), np.cos(om * p_ex)) + np.outer(np.sin(om * p_ex), np.sin(om * p_ex)))
            eta_q = float(np.max(np.abs(Kp_ex - Kp_hat)))
            eta_emp_list.append(eta_q)
            theo_bound_q = ((1.0 - c_x) * (512.0 ** 2) / (2.0 * (511.0 ** 2))) * eta_q
            bound_quad_list.append(theo_bound_q)

            eq = float(np.max(np.abs(h_exact - h_qff)))
            ea = float(np.max(np.abs(h_qff - h_act)))
            et_v = float(np.max(np.abs(h_act - h_trig)))
            etot = float(np.max(np.abs(h_exact - h_trig)))
            e_quad_list.append(eq)
            e_act_list.append(ea)
            e_trig_list.append(et_v)
            e_tot_pt_list.append(etot)
            rhos_pt_poly.append(float(spearmanr(h_exact, h_trig).statistic))

            # Verify Ranking-Preservation Theorem (Eq. 16): h_k - h_l > 2E => h_tilde_k > h_tilde_l
            E_q = etot
            for k in range(d):
                for l in range(k + 1, d):
                    diff_true = h_exact[k] - h_exact[l]
                    diff_approx = h_trig[k] - h_trig[l]
                    total_pairs += 1
                    preserved = (diff_true * diff_approx) >= 0.0
                    if abs(diff_true) > 2.0 * E_q:
                        pairs_above_2E += 1
                        if preserved:
                            pairs_above_2E_preserved += 1
                    if not preserved:
                        total_flipped += 1
                        if abs(diff_true) <= 2.0 * E_q:
                            flipped_below_2E += 1

        mc5_res[ds_name] = {
            "n_queries": int(len(X_ev)),
            "max_delta_p_mean": round(float(np.mean(max_dp_list)), 4),
            "max_delta_p_max": round(float(np.max(max_dp_list)), 4),
            "eta_kernel_err_mean": float(f"{np.mean(eta_emp_list):.3e}"),
            "eta_kernel_err_max": float(f"{np.max(eta_emp_list):.3e}"),
            "theo_quad_bound_mean": float(f"{np.mean(bound_quad_list):.3e}"),
            "E_quad_emp_mean": float(f"{np.mean(e_quad_list):.3e}"),
            "E_quad_emp_max": float(f"{np.max(e_quad_list):.3e}"),
            "E_act_emp_mean": float(f"{np.mean(e_act_list):.3e}"),
            "E_act_emp_max": float(f"{np.max(e_act_list):.3e}"),
            "E_trig_emp_mean": float(f"{np.mean(e_trig_list):.3e}"),
            "E_trig_emp_max": float(f"{np.max(e_trig_list):.3e}"),
            "E_total_plaintext_mean": float(f"{np.mean(e_tot_pt_list):.3e}"),
            "E_total_plaintext_max": float(f"{np.max(e_tot_pt_list):.3e}"),
            "rho_exact_vs_poly_mean": round(float(np.mean(rhos_pt_poly)), 5),
            "ranking_theorem_verification": {
                "total_pairs": int(total_pairs),
                "pairs_margin_gt_2E": int(pairs_above_2E),
                "preserved_when_gt_2E_pct": round(100.0 * pairs_above_2E_preserved / max(1, pairs_above_2E), 2),
                "total_flipped_pairs": int(total_flipped),
                "flipped_explained_by_margin_le_2E_pct": round(100.0 * flipped_below_2E / max(1, total_flipped), 2) if total_flipped > 0 else 100.0,
            },
        }
        print(
            f"  [{ds_name:11s}] E_quad={mc5_res[ds_name]['E_quad_emp_mean']:.2e}, E_act={mc5_res[ds_name]['E_act_emp_mean']:.2e}, E_trig={mc5_res[ds_name]['E_trig_emp_mean']:.2e} | Theorem preserved={mc5_res[ds_name]['ranking_theorem_verification']['preserved_when_gt_2E_pct']}% ({pairs_above_2E_preserved}/{pairs_above_2E})",
            flush=True,
        )

    # Pure XOR vs Asymmetric AND interaction check (Table 13 #9)
    S_xor = gen_sobol_antithetic(4, 512, seed=42)
    # Pure symmetric XOR on balanced {0,1} masks -> p = s0 XOR s1
    p_xor = ((S_xor[:, 0].astype(int) ^ S_xor[:, 1].astype(int))).astype(np.float64)
    # Asymmetric AND interaction -> p = s0 * s1
    p_and = (S_xor[:, 0] * S_xor[:, 1]).astype(np.float64)
    mc5_res["xor_boundary_verification"] = {
        "pure_symmetric_xor_hsic": [float(f"{v:.3e}") for v in exact_rbf_hsic(S_xor, p_xor)],
        "asymmetric_and_hsic": [float(f"{v:.3e}") for v in exact_rbf_hsic(S_xor, p_and)],
        "note": "With balanced binary masks, pure symmetric XOR yields exact marginal HSIC ~ 0 on x1, x2 (confirming marginal HSIC limitation), whereas asymmetric interaction (AND) yields strong non-zero HSIC.",
    }

    # =========================================================================
    # PART 2: MC9 + TABLE 13 #20 — ATTRIBUTE INFERENCE DECOMPOSITION
    # =========================================================================
    print("\n--- PART 2: MC9 ATTRIBUTE INFERENCE DECOMPOSITION (p0-only vs HSIC-only vs p0+HSIC) ---", flush=True)
    attr_decomp = {}
    for name in ["MIMIC-IV", "UCI Adult", "FICO HELOC"]:
        ds = all_ds[name]
        pred_dp, hidden_dp = e16.make_mlp_predict(ds["layers_dp"])
        X_tr, X_te = ds["X_train"], ds["X_test"]
        fnames = ds["feature_names"]
        d = len(fnames)
        baseline = X_tr.mean(axis=0).astype(np.float64)

        rng_a = np.random.default_rng(42)
        picks = rng_a.choice(len(X_te), size=min(500, len(X_te)), replace=False)
        X_a = X_te[picks]
        H_a = hidden_dp(X_a)
        S512 = gen_sobol_antithetic(d, 512, seed=42)
        p_a = pred_dp(X_a).reshape(-1, 1)
        HSIC_a = np.zeros((len(X_a), d), dtype=np.float64)
        for i in range(len(X_a)):
            sc = qff_hsic(S512, pred_dp(S512 * X_a[i][None, :] + (1.0 - S512) * baseline[None, :]))
            HSIC_a[i] = sc / (np.sum(sc) + 1e-12)
        BOTH_a = np.hstack([p_a, HSIC_a])

        ds_attr = {}
        for attr_name, y_full in ds["sens_test"].items():
            y_a = y_full[picks]
            maj = max(float(y_a.mean()), float(1.0 - y_a.mean()))
            drop_cols = set(ds["sens_drop_cols"][attr_name])
            keep_idx = [j for j, fn in enumerate(fnames) if fn not in drop_cols]
            X_proxy = X_a[:, keep_idx]

            def eval_att(F_mat):
                tr_i, te_i = train_test_split(np.arange(len(y_a)), test_size=0.30, random_state=42, stratify=y_a)
                c1 = LogisticRegression(max_iter=400).fit(F_mat[tr_i], y_a[tr_i])
                c2 = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).fit(F_mat[tr_i], y_a[tr_i])
                p1_v, p2_v = c1.predict_proba(F_mat[te_i])[:, 1], c2.predict_proba(F_mat[te_i])[:, 1]
                acc = max(accuracy_score(y_a[te_i], p1_v >= 0.5), accuracy_score(y_a[te_i], p2_v >= 0.5))
                auc = max(roc_auc_score(y_a[te_i], p1_v), roc_auc_score(y_a[te_i], p2_v))
                adv = max(0.0, (acc - maj) / max(1.0 - maj, 1e-6)) * 100.0
                return {"adv_pct": round(float(adv), 1), "acc_pct": round(float(acc * 100.0), 1), "auroc": round(float(auc), 3)}

            ds_attr[attr_name] = {
                "majority_pct": round(maj * 100.0, 1),
                "from_x0_minus_sens": eval_att(X_proxy),
                "from_plaintext_hidden": eval_att(H_a),
                "prediction_only": eval_att(p_a),
                "hsic_only": eval_att(HSIC_a),
                "prediction_plus_hsic": eval_att(BOTH_a),
            }
            r = ds_attr[attr_name]
            print(
                f"  [{name:10s} | {attr_name:20s}] Hidden={r['from_plaintext_hidden']['adv_pct']:4.1f}% | p0-only={r['prediction_only']['adv_pct']:4.1f}% | HSIC-only={r['hsic_only']['adv_pct']:4.1f}% | p0+HSIC={r['prediction_plus_hsic']['adv_pct']:4.1f}%",
                flush=True,
            )
        attr_decomp[name] = ds_attr

    # =========================================================================
    # PART 3: MC9 + TABLE 13 #21 — MODEL EXTRACTION WITH FULL EXPLANATION (p0, HSIC) + SIGMA_OUT TRADE-OFF
    # =========================================================================
    print("\n--- PART 3: MC9 MODEL EXTRACTION WITH FULL EXPLANATION (p0, HSIC) + SIGMA_OUT TRADE-OFF ---", flush=True)
    ext_results = {}
    for name in ["MIMIC-IV", "Leipzig ECG", "UCI Adult", "FICO HELOC"]:
        if name == "Leipzig ECG":
            X_tr, X_va, X_te, y_te = ecg_fd["X_train"], ecg_fd["X_val"], ecg_fd["X_test"], ecg_fd["y_test"]
            arr = np.load(bundle_dir / "ecg_bundle.npz")
            p_np = (arr["W0"], arr["b0"], arr["W1"], arr["b1"], arr["W2"], arr["b2"])
            pred_dp = lambda X, _p=p_np: np.atleast_1d(p1.forward_np(_p, np.atleast_2d(X).astype(np.float32), act="silu")[-1]).astype(np.float64)
        else:
            ds = all_ds[name]
            X_tr, X_va, X_te, y_te = ds["X_train"], ds["X_val"], ds["X_test"], ds["y_test"]
            pred_dp, _ = e16.make_mlp_predict(ds["layers_dp"])

        d = X_tr.shape[1]
        baseline = X_tr.mean(axis=0).astype(np.float64)
        S512 = gen_sobol_antithetic(d, 512, seed=42)
        rng_e = np.random.default_rng(42)

        X_pool = X_va if len(X_va) >= 1000 else np.vstack([X_va, X_tr[:2000]])
        p_te_clean = pred_dp(X_te)
        y_target_test = (p_te_clean >= 0.5).astype(int)
        clean_auroc = float(roc_auc_score(y_te, p_te_clean))
        clean_brier = float(brier_score_loss(y_te, np.clip(p_te_clean, 0.0, 1.0)))

        # Sample Q=50 and Q=500 queries
        q500_idx = rng_e.choice(len(X_pool), size=500, replace=False)
        X_q500 = X_pool[q500_idx].astype(np.float64)
        p_q500 = pred_dp(X_q500)
        hsic_q500 = np.zeros((500, d), dtype=np.float64)
        for i in range(500):
            hsic_q500[i] = qff_hsic(S512, pred_dp(S512 * X_q500[i][None, :] + (1.0 - S512) * baseline[None, :]))

        X_q50, p_q50, hsic_q50 = X_q500[:50], p_q500[:50], hsic_q500[:50]

        # Leaked 64 perturbed predictions on Q=50 (3200 pairs)
        S64 = gen_sobol_antithetic(d, 64, seed=42)
        X_leak = np.vstack([S64 * x[None, :] + (1.0 - S64) * baseline[None, :] for x in X_q50])
        p_leak = pred_dp(X_leak)

        agr_leak, auc_leak = train_explanation_surrogate(X_leak, p_leak, None, X_te, y_target_test, lam_exp=0.0)
        agr_q50_p0, auc_q50_p0 = train_explanation_surrogate(X_q50, p_q50, None, X_te, y_target_test, lam_exp=0.0)
        agr_q50_exp, auc_q50_exp = train_explanation_surrogate(X_q50, p_q50, hsic_q50, X_te, y_target_test, lam_exp=0.5)
        agr_q500_p0, auc_q500_p0 = train_explanation_surrogate(X_q500, p_q500, None, X_te, y_target_test, lam_exp=0.0)
        agr_q500_exp, auc_q500_exp = train_explanation_surrogate(X_q500, p_q500, hsic_q500, X_te, y_target_test, lam_exp=0.5)

        # Output noise trade-off sweep: sigma_out in {0.02, 0.05, 0.10, 0.25} on p0 AND proportional noise on HSIC
        noise_sweep = {}
        for sig_out in [0.02, 0.05, 0.10, 0.25]:
            rng_n = np.random.default_rng(100 + int(sig_out * 1000))
            p_q50_n = np.clip(p_q50 + rng_n.normal(0.0, sig_out, size=len(p_q50)), 0.0, 1.0)
            p_q500_n = np.clip(p_q500 + rng_n.normal(0.0, sig_out, size=len(p_q500)), 0.0, 1.0)
            # Proportional noise on normalized HSIC vector (scaled by sig_out * mean_norm)
            h_scale = np.maximum(np.max(hsic_q500, axis=1, keepdims=True), 1e-8)
            hsic_q500_n = np.maximum(0.0, hsic_q500 + rng_n.normal(0.0, sig_out * 0.25, size=hsic_q500.shape) * h_scale)
            hsic_q50_n = hsic_q500_n[:50]

            a50, u50 = train_explanation_surrogate(X_q50, p_q50_n, hsic_q50_n, X_te, y_target_test, lam_exp=0.5)
            a500, u500 = train_explanation_surrogate(X_q500, p_q500_n, hsic_q500_n, X_te, y_target_test, lam_exp=0.5)

            # Utility cost on test set predictions + explanation fidelity on 100 queries
            p_te_n = np.clip(p_te_clean + rng_n.normal(0.0, sig_out, size=len(p_te_clean)), 0.0, 1.0)
            noisy_auroc = float(roc_auc_score(y_te, p_te_n))
            noisy_brier = float(brier_score_loss(y_te, p_te_n))
            rhos_n, t5_n = [], []
            for i in range(100):
                rv = spearmanr(hsic_q500[i], hsic_q500_n[i]).statistic
                if np.isfinite(rv):
                    rhos_n.append(float(rv))
                t5_n.append(len(set(np.argsort(hsic_q500[i])[-5:]) & set(np.argsort(hsic_q500_n[i])[-5:])) / 5.0 * 100.0)

            noise_sweep[str(sig_out)] = {
                "q50_exp_agr_pct": a50, "q50_exp_auc": u50,
                "q500_exp_agr_pct": a500, "q500_exp_auc": u500,
                "utility_auroc": round(noisy_auroc, 4),
                "utility_auroc_delta": round(noisy_auroc - clean_auroc, 4),
                "utility_brier": round(noisy_brier, 4),
                "utility_brier_delta": round(noisy_brier - clean_brier, 4),
                "exp_rho_mean": round(float(np.mean(rhos_n)), 4),
                "exp_top5_overlap_pct": round(float(np.mean(t5_n)), 1),
            }

        ext_results[name] = {
            "clean_auroc": round(clean_auroc, 4),
            "clean_brier": round(clean_brier, 4),
            "q50_leaked64": {"agr_pct": agr_leak, "auc": auc_leak},
            "q50_p0_only": {"agr_pct": agr_q50_p0, "auc": auc_q50_p0},
            "q50_p0_plus_hsic": {"agr_pct": agr_q50_exp, "auc": auc_q50_exp},
            "q500_p0_only": {"agr_pct": agr_q500_p0, "auc": auc_q500_p0},
            "q500_p0_plus_hsic": {"agr_pct": agr_q500_exp, "auc": auc_q500_exp},
            "sigma_out_tradeoff": noise_sweep,
        }
        print(
            f"  [{name:11s}] Leak64={agr_leak}% | Q50 p0={agr_q50_p0}% vs p0+HSIC={agr_q50_exp}% | Q500 p0={agr_q500_p0}% vs p0+HSIC={agr_q500_exp}% | sig=0.10: Q500={noise_sweep['0.1']['q500_exp_agr_pct']}% (dAUC={noise_sweep['0.1']['utility_auroc_delta']}, Top5={noise_sweep['0.1']['exp_top5_overlap_pct']}%)",
            flush=True,
        )

    # =========================================================================
    # PART 4: TABLE 13 #25, #26 — MULTI-CASE STUDY DATA (HIGH, MID, LOW, TAIL-FAILURE)
    # =========================================================================
    print("\n--- PART 4: MULTI-CASE STUDY (HIGH / MID / LOW / TAIL-FAILURE) ---", flush=True)
    # Use MIMIC-IV test set + eval bundle to select 3 clear risk regimes (High, Mid, Low)
    # and UCI Adult low-prob tail-flip case!
    cases = {}
    for ds_name, bkey, regimes in [
        ("MIMIC-IV", "mimic", [("high_risk", 0.70, 1.01), ("mid_risk", 0.30, 0.65), ("low_risk", 0.0, 0.08)]),
        ("UCI Adult", "adult", [("tail_failure", 0.0, 0.015)]),
    ]:
        arr = np.load(bundle_dir / f"{bkey}_bundle.npz")
        layers = [{"W": arr["W0"], "b": arr["b0"]}, {"W": arr["W1"], "b": arr["b1"]}, {"W": arr["W2"], "b": arr["b2"]}]
        bounds = bmeta[bkey]["bounds"]
        fnames = all_ds[ds_name]["feature_names"]
        baseline = arr["baseline"].astype(np.float64)
        X_ev = arr["X_eval"].astype(np.float64)
        y_ev = arr["y_eval"]
        d = len(fnames)
        S = gen_sobol_antithetic(d, 512, seed=42)
        Z = ks_masks(d, 512, seed=42, antithetic=True)
        M = ks_matrix(Z)

        def pred_exact(X):
            h = np.atleast_2d(X)
            for li in range(2):
                pre = h @ layers[li]["W"].T + layers[li]["b"]
                h = pre / (1.0 + np.exp(-np.clip(pre, -50.0, 50.0)))
            lg = (h @ layers[2]["W"].T + layers[2]["b"]).squeeze(-1)
            return np.atleast_1d(1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0))))

        p_ev = pred_exact(X_ev)
        # Also pull encrypted rho from exp017_single_machine_results.json if available
        e17_path = ROOT / "experiments/exp017_round3_final_audit/openfhe_single_machine/exp017_single_machine_results.json"
        e17 = json.loads(e17_path.read_text()) if e17_path.exists() else {}
        per_q_he = e17.get("base_all4", {}).get(bkey, {}).get("per_query", [])

        for rname, lo, hi in regimes:
            cands = [i for i in range(len(X_ev)) if lo <= p_ev[i] <= hi]
            if not cands:
                # Fallback: pick closest to midpoint
                mid = 0.5 * (lo + hi)
                cands = [int(np.argmin(np.abs(p_ev - mid)))]
            if rname == "tail_failure" and per_q_he:
                # Pick query with lowest encrypted rho in low-prob regime
                pick_i = min(cands, key=lambda idx: per_q_he[idx]["rho"] if idx < len(per_q_he) else 1.0)
            elif rname == "high_risk":
                pick_i = max(cands, key=lambda idx: p_ev[idx])
            elif rname == "low_risk":
                pick_i = min(cands, key=lambda idx: p_ev[idx])
            else:
                pick_i = min(cands, key=lambda idx: abs(p_ev[idx] - 0.5))

            x0 = X_ev[pick_i]
            p_pert_ex = pred_exact(S * x0[None, :] + (1.0 - S) * baseline[None, :])
            p_pert_ch = eval_cheb_mlp_exact_bounds(layers, bounds, S * x0[None, :] + (1.0 - S) * baseline[None, :], deg=15)
            h_exact = exact_rbf_hsic(S, p_pert_ex)
            h_poly = qff_hsic(S, p_pert_ch, d_qff=4, cheb_trig_deg=13)
            ks_abs = np.abs(M @ pred_exact(Z * x0[None, :] + (1.0 - Z) * baseline[None, :]))

            # Normalized importance (Table 13 #25: explicit L1-normalized importance!)
            h_ex_norm = h_exact / (np.sum(h_exact) + 1e-12)
            h_poly_norm = np.maximum(h_poly, 0.0) / (np.sum(np.maximum(h_poly, 0.0)) + 1e-12)
            ks_norm = ks_abs / (np.sum(ks_abs) + 1e-12)

            top8 = np.argsort(h_ex_norm)[::-1][:8]
            he_rec = per_q_he[pick_i] if pick_i < len(per_q_he) else {}
            cases[f"{ds_name}__{rname}"] = {
                "dataset": ds_name,
                "regime": rname,
                "eval_idx": int(pick_i),
                "y_true": int(y_ev[pick_i]),
                "p0_exact": round(float(p_ev[pick_i]), 5),
                "he_rho_exp017": he_rec.get("rho"),
                "he_top5_exp017": he_rec.get("top5_pct"),
                "poly_rho": round(float(spearmanr(h_exact, h_poly).statistic), 4),
                "top8_features": [
                    {
                        "feature": fnames[j],
                        "hsic_exact_norm": round(float(h_ex_norm[j]), 4),
                        "hsic_poly_norm": round(float(h_poly_norm[j]), 4),
                        "kernelshap_abs_norm": round(float(ks_norm[j]), 4),
                        "hsic_raw": float(f"{h_exact[j]:.3e}"),
                    }
                    for j in top8
                ],
                "top5_hsic_vs_ks_overlap_pct": round(
                    len(set(np.argsort(h_ex_norm)[-5:]) & set(np.argsort(ks_norm)[-5:])) / 5.0 * 100.0, 1
                ),
            }
            print(f"  [Case {ds_name} {rname}] idx={pick_i}, p0={p_ev[pick_i]:.4f}, he_rho={he_rec.get('rho')}, top3={[fnames[j] for j in top8[:3]]}", flush=True)

    out = {
        "mc5_error_decomposition_and_theorem": mc5_res,
        "mc9_attribute_inference_decomposition": attr_decomp,
        "mc9_model_extraction_full_explanation": ext_results,
        "multi_case_study": cases,
        "ecg_feature_inventory": ecg_feature_inventory,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    out_path = OUT_DIR / "exp019c_security_error_decomp_and_cases.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== EXP-019C COMPLETE in {out['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
