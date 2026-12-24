#!/usr/bin/env python3
"""
EXP-018A (Fast Complete Run — ~2.5 min):
Computes exact Table 6 plaintext metrics, exact Wilcoxon + 16-comparison Holm-Bonferroni p-values
(Crypto_HSIC vs Gaussian_HSIC, LIME, KernelSHAP_OldRidge, KernelSHAP_Linear across all 4 datasets),
exact directional p-values (KernelSHAP_Linear vs Crypto_HSIC), m=512 rank stability, and
leak-free Val->Test 5-seed ROAR across all 4 datasets (MIMIC-IV, Leipzig ECG, UCI Adult, FICO HELOC).
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp018_round5_kernelshap_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))
sys.path.insert(0, str(ROOT / "experiments/exp017_round3_final_audit"))

from ks_matrix import ks_masks, ks_matrix
import exp016c_full_plaintext_audit as e16
import exp017a_part1_ecg18_train_cv_xai as p1


def holm_adjust(raw_p_dict: dict[str, float]) -> dict[str, float]:
    keys = list(raw_p_dict.keys())
    pvals = np.array([raw_p_dict[k] for k in keys], dtype=np.float64)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return {keys[i]: float(adj[i]) for i in range(m)}


def explain_ks_linear(x0: np.ndarray, predict_fn, baseline: np.ndarray, Z: np.ndarray, M: np.ndarray) -> np.ndarray:
    X_pert = Z * x0[None, :] + (1.0 - Z) * baseline[None, :]
    p = predict_fn(X_pert)
    return np.abs(M @ p)


def main():
    t0 = time.time()
    all_ds = e16.load_all_4_datasets()

    results = {
        "datasets": {},
        "stability_512_ks_linear": {},
        "roar_val_to_test": {},
        "shap054_reference_from_full_run": {
            "MIMIC-IV": {"comp_mean": 0.0436, "comp_ci": [0.0352, 0.0532], "suff_mean": 0.0355, "suff_ci": [0.0286, 0.0437]},
            "UCI Adult": {"comp_mean": 0.2164, "comp_ci": [0.1864, 0.2492], "suff_mean": 0.0569, "suff_ci": [0.0480, 0.0671]},
            "FICO HELOC": {"comp_mean": 0.2986, "comp_ci": [0.2794, 0.3190], "suff_mean": 0.0653, "suff_ci": [0.0566, 0.0737]},
            "Leipzig ECG": {"comp_mean": 0.3160, "comp_ci": [0.2736, 0.3585], "suff_mean": 0.0916, "suff_ci": [0.0676, 0.1227]},
        },
    }
    raw_p_16 = {"comp": {}, "suff": {}}

    # =========================================================================
    # 1. MIMIC-IV, UCI Adult, FICO HELOC (exact n=500 X_ev)
    # =========================================================================
    for name in ["MIMIC-IV", "UCI Adult", "FICO HELOC"]:
        t_ds = time.time()
        ds = all_ds[name]
        predict_dp, _ = e16.make_mlp_predict(ds["layers_dp"])
        X_tr, y_tr = ds["X_train"], ds["y_train"]
        X_va, y_va = ds["X_val"], ds["y_val"]
        X_te, y_te = ds["X_test"], ds["y_test"]
        fnames = ds["feature_names"]
        d = len(fnames)
        baseline = X_tr.mean(axis=0).astype(np.float64)
        X_tr_std = np.maximum(X_tr.std(axis=0).astype(np.float64), 1e-3)

        idx_eval, _ = train_test_split(np.arange(len(X_te)), train_size=500, random_state=42, stratify=y_te)
        X_ev = X_te[idx_eval]

        rng = np.random.default_rng(42)
        S512 = rng.binomial(1, 0.5, size=(512, d)).astype(np.float64)
        S512[0, :] = 1.0
        Z512 = ks_masks(d, 512, seed=42, antithetic=True)
        M512 = ks_matrix(Z512)

        methods = ["Gaussian_HSIC", "LIME", "KernelSHAP_OldRidge", "KernelSHAP_Linear", "Crypto_HSIC"]
        comp_arr = {m: np.zeros(500) for m in methods}
        suff_arr = {m: np.zeros(500) for m in methods}

        for i in range(500):
            x0 = X_ev[i].astype(np.float64)
            sc_ch, _ = e16.explain_crypto_hsic(x0, predict_dp, baseline, S512)
            sc_ks_old = e16.explain_kernelshap_equal_budget(x0, predict_dp, baseline, n_samples=512, rng=rng)
            sc_lm = e16.explain_lime_equal_budget(x0, predict_dp, X_tr_std, n_samples=512, rng=rng)
            sc_gh = e16.explain_gaussian_hsic(x0, predict_dp, m=512, rng=rng)
            sc_ks_lin = explain_ks_linear(x0, predict_dp, baseline, Z512, M512)
            for mname, sc in [
                ("Gaussian_HSIC", sc_gh),
                ("LIME", sc_lm),
                ("KernelSHAP_OldRidge", sc_ks_old),
                ("KernelSHAP_Linear", sc_ks_lin),
                ("Crypto_HSIC", sc_ch),
            ]:
                c5, s5 = e16.eval_comp_suff(x0, sc, predict_dp, baseline, k=5)
                comp_arr[mname][i] = c5
                suff_arr[mname][i] = s5

        ds_out = {"methods": {}, "raw_p_vs_hsic": {}}
        for mname in methods:
            cm, cl, ch = e16.bootstrap_ci(comp_arr[mname])
            sm, sl, sh = e16.bootstrap_ci(suff_arr[mname])
            ds_out["methods"][mname] = {
                "comp_mean": round(cm, 4), "comp_ci": [round(cl, 4), round(ch, 4)],
                "suff_mean": round(sm, 4), "suff_ci": [round(sl, 4), round(sh, 4)],
            }
        for base_m in ["Gaussian_HSIC", "LIME", "KernelSHAP_OldRidge", "KernelSHAP_Linear"]:
            p_c = float(wilcoxon(comp_arr["Crypto_HSIC"], comp_arr[base_m], zero_method="wilcox").pvalue)
            p_s = float(wilcoxon(suff_arr["Crypto_HSIC"], suff_arr[base_m], zero_method="wilcox").pvalue)
            ds_out["raw_p_vs_hsic"][base_m] = {
                "comp": p_c, "suff": p_s,
                "comp_diff_hsic_minus_base": round(float(np.mean(comp_arr["Crypto_HSIC"] - comp_arr[base_m])), 4),
                "suff_diff_hsic_minus_base": round(float(np.mean(suff_arr["Crypto_HSIC"] - suff_arr[base_m])), 4),
            }
            raw_p_16["comp"][f"{name}__{base_m}"] = p_c
            raw_p_16["suff"][f"{name}__{base_m}"] = p_s
        results["datasets"][name] = ds_out

        # Stability m=512 (3 draws, n=50)
        Z_draws = [ks_masks(d, 512, seed=sd + 512, antithetic=True) for sd in [101, 202, 303]]
        M_draws = [ks_matrix(zd) for zd in Z_draws]
        rhos_lin = []
        for i in range(50):
            x0 = X_ev[i].astype(np.float64)
            scs = [explain_ks_linear(x0, predict_dp, baseline, Z_draws[j], M_draws[j]) for j in range(3)]
            for a_i in range(3):
                for b_i in range(a_i + 1, 3):
                    rv = spearmanr(scs[a_i], scs[b_i]).statistic
                    if np.isfinite(rv):
                        rhos_lin.append(float(rv))
        results["stability_512_ks_linear"][name] = {
            "mean": round(float(np.mean(rhos_lin)), 4),
            "std": round(float(np.std(rhos_lin, ddof=1)), 4),
        }

        # A5: Leak-free ROAR (Top-5 selected strictly on X_val, AUROC evaluated on X_test)
        n_val_r = min(500, len(X_va))
        if len(X_va) > n_val_r:
            idx_vr, _ = train_test_split(np.arange(len(X_va)), train_size=n_val_r, random_state=42, stratify=y_va)
        else:
            idx_vr = np.arange(len(X_va))
        X_va_r = X_va[idx_vr]
        rng_v = np.random.default_rng(123)
        roar_methods = ["Crypto_HSIC", "KernelSHAP_Linear", "KernelSHAP_OldRidge", "LIME"]
        val_imp = {m: np.zeros(d, dtype=np.float64) for m in roar_methods}
        for i in range(len(X_va_r)):
            x0 = X_va_r[i].astype(np.float64)
            val_imp["Crypto_HSIC"] += e16.explain_crypto_hsic(x0, predict_dp, baseline, S512)[0]
            val_imp["KernelSHAP_Linear"] += explain_ks_linear(x0, predict_dp, baseline, Z512, M512)
            val_imp["KernelSHAP_OldRidge"] += e16.explain_kernelshap_equal_budget(x0, predict_dp, baseline, n_samples=512, rng=rng_v)
            val_imp["LIME"] += e16.explain_lime_equal_budget(x0, predict_dp, X_tr_std, n_samples=512, rng=rng_v)
        top5 = {m: [int(j) for j in np.argsort(val_imp[m])[::-1][:5]] for m in roar_methods}

        if len(X_tr) > 20000:
            sub_idx, _ = train_test_split(np.arange(len(X_tr)), train_size=20000, random_state=42, stratify=y_tr)
            X_rtr, y_rtr = X_tr[sub_idx], y_tr[sub_idx]
        else:
            X_rtr, y_rtr = X_tr, y_tr

        base_aucs = []
        for sd in [42, 43, 44, 45, 46]:
            clf = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", batch_size=512, max_iter=35, random_state=sd)
            clf.fit(X_rtr, y_rtr)
            base_aucs.append(float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])))

        drops_out, cache = {}, {}
        for m in roar_methods:
            key = tuple(sorted(top5[m]))
            if key not in cache:
                keep = [j for j in range(d) if j not in top5[m]]
                ds5 = []
                for si, sd in enumerate([42, 43, 44, 45, 46]):
                    clf = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", batch_size=512, max_iter=35, random_state=sd)
                    clf.fit(X_rtr[:, keep], y_rtr)
                    ds5.append(base_aucs[si] - float(roc_auc_score(y_te, clf.predict_proba(X_te[:, keep])[:, 1])))
                cache[key] = {"mean": round(float(np.mean(ds5)), 4), "std": round(float(np.std(ds5, ddof=1)), 4)}
            drops_out[m] = cache[key]

        rand_d = []
        rng_r = np.random.default_rng(777)
        for si, sd in enumerate([42, 43, 44, 45, 46]):
            rem = list(rng_r.choice(d, size=5, replace=False))
            keep = [j for j in range(d) if j not in rem]
            clf = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", batch_size=512, max_iter=35, random_state=sd)
            clf.fit(X_rtr[:, keep], y_rtr)
            rand_d.append(base_aucs[si] - float(roc_auc_score(y_te, clf.predict_proba(X_te[:, keep])[:, 1])))
        drops_out["Random_5"] = {"mean": round(float(np.mean(rand_d)), 4), "std": round(float(np.std(rand_d, ddof=1)), 4)}
        results["roar_val_to_test"][name] = {
            "n_val_selected": int(len(X_va_r)),
            "top5_names": {m: [fnames[j] for j in idx] for m, idx in top5.items()},
            "drops": drops_out,
        }
        print(f"[{name}] done in {time.time()-t_ds:.1f}s | KS_Lin Comp={ds_out['methods']['KernelSHAP_Linear']['comp_mean']} Suff={ds_out['methods']['KernelSHAP_Linear']['suff_mean']} | ROAR={drops_out}", flush=True)

    # =========================================================================
    # 2. Leipzig ECG (39 patients, 585 beats + Val->Test ROAR)
    # =========================================================================
    t_ecg = time.time()
    df_ecg = pd.read_csv(p1.ECG_CSV)
    wave_cols = [c for c in df_ecg.columns if c not in p1.META_COLS]
    folds5 = p1.make_stratified_subject_folds(df_ecg, n_folds=5)
    Z_ecg = ks_masks(18, 512, seed=42, antithetic=True)
    M_ecg = ks_matrix(Z_ecg)

    ecg_methods = ["Gaussian_HSIC", "LIME", "KernelSHAP_OldRidge", "KernelSHAP_Linear", "Crypto_HSIC"]
    pat_comp = {m: {} for m in ecg_methods}
    pat_suff = {m: {} for m in ecg_methods}

    for f in range(5):
        te_s = folds5[f]
        va_s = folds5[(f + 1) % 5]
        tr_s = [s for k in range(5) if k not in (f, (f + 1) % 5) for s in folds5[k]]
        df_f_tr = df_ecg[df_ecg["subject_id"].isin(tr_s)].reset_index(drop=True)
        df_f_va = df_ecg[df_ecg["subject_id"].isin(va_s)].reset_index(drop=True)
        df_f_te = df_ecg[df_ecg["subject_id"].isin(te_s)].reset_index(drop=True)
        f_cols18 = p1.select_top18_waveform(df_f_tr, wave_cols, seed=42 + f)
        fd = p1.fit_transform_18(df_f_tr, df_f_va, df_f_te, f_cols18)
        r_dp = p1.train_mlp_18(fd, act="silu", noise_mult=1.15, seed=42 + f, epochs=18, batch_size=512, lr=3.5e-3, use_proj=True)
        p_dp = r_dp["params_np"]
        xb = fd["X_train"].mean(axis=0).astype(np.float64)
        pred_fn = lambda X, _p=p_dp: p1.forward_np(_p, X.astype(np.float32), act="silu")[-1].astype(np.float64)

        for sid in sorted(te_s):
            s_mask = np.where(fd["subj_test"] == sid)[0]
            rng_s = np.random.default_rng(1000 + int(sid))
            ys = fd["y_test"][s_mask]
            if len(np.unique(ys)) == 2 and (ys == 0).sum() >= 3 and (ys == 1).sum() >= 3:
                i0, i1 = s_mask[ys == 0], s_mask[ys == 1]
                n0 = min(len(i0), max(3, int(round(15 * len(i0) / len(s_mask)))))
                n1 = min(len(i1), 15 - n0)
                pick = np.concatenate([rng_s.choice(i0, n0, replace=False), rng_s.choice(i1, n1, replace=False)])
            else:
                pick = rng_s.choice(s_mask, size=min(15, len(s_mask)), replace=False)

            c_acc = {m: [] for m in ecg_methods}
            s_acc = {m: [] for m in ecg_methods}
            for bi, idx_b in enumerate(pick):
                x0 = fd["X_test"][idx_b].astype(np.float64)
                sd = 5000 + int(sid) * 100 + bi
                sc_ch = p1.explain_crypto_hsic(pred_fn, x0, xb, m=512, seed=sd)
                sc_gh = p1.explain_gaussian_hsic(pred_fn, x0, m=512, seed=sd)
                sc_lm = p1.explain_lime(pred_fn, x0, xb, m=512, seed=sd)
                sc_ks_old = p1.explain_kernelshap(pred_fn, x0, xb, m=512, seed=sd)
                sc_ks_lin = explain_ks_linear(x0, pred_fn, xb, Z_ecg, M_ecg)
                for mname, sc in [
                    ("Gaussian_HSIC", sc_gh),
                    ("LIME", sc_lm),
                    ("KernelSHAP_OldRidge", sc_ks_old),
                    ("KernelSHAP_Linear", sc_ks_lin),
                    ("Crypto_HSIC", sc_ch),
                ]:
                    cc_v, sf_v = p1.comp_suff_at_k(pred_fn, x0, xb, sc, k=5)
                    c_acc[mname].append(cc_v)
                    s_acc[mname].append(sf_v)
            for mname in ecg_methods:
                pat_comp[mname][int(sid)] = float(np.mean(c_acc[mname]))
                pat_suff[mname][int(sid)] = float(np.mean(s_acc[mname]))

    sids_39 = sorted(pat_comp["Crypto_HSIC"].keys())
    ecg_out = {"n_patients": len(sids_39), "total_beats": len(sids_39) * 15, "methods": {}, "raw_p_vs_hsic": {}}
    ch_c39 = np.array([pat_comp["Crypto_HSIC"][s] for s in sids_39])
    ch_s39 = np.array([pat_suff["Crypto_HSIC"][s] for s in sids_39])
    for mname in ecg_methods:
        vc = np.array([pat_comp[mname][s] for s in sids_39])
        vs = np.array([pat_suff[mname][s] for s in sids_39])
        ecg_out["methods"][mname] = {
            "comp_mean": round(float(vc.mean()), 4), "comp_ci": p1.cluster_bootstrap_ci(vc),
            "suff_mean": round(float(vs.mean()), 4), "suff_ci": p1.cluster_bootstrap_ci(vs),
        }
        if mname != "Crypto_HSIC":
            p_c = float(wilcoxon(ch_c39, vc).pvalue)
            p_s = float(wilcoxon(ch_s39, vs).pvalue)
            ecg_out["raw_p_vs_hsic"][mname] = {
                "comp": p_c, "suff": p_s,
                "comp_diff_hsic_minus_base": round(float(np.mean(ch_c39 - vc)), 4),
                "suff_diff_hsic_minus_base": round(float(np.mean(ch_s39 - vs)), 4),
            }
            raw_p_16["comp"][f"Leipzig ECG__{mname}"] = p_c
            raw_p_16["suff"][f"Leipzig ECG__{mname}"] = p_s
    results["datasets"]["Leipzig ECG"] = ecg_out

    # ECG stability & A5 leak-free Val->Test ROAR
    ck_dp = torch.load(ROOT / "experiments/exp017_round3_final_audit/ecg18/ecg18_dp_seed42.pt", weights_only=False)
    cols18 = ck_dp["feature_names"]
    xb_outer = np.asarray(ck_dp["x_base"], dtype=np.float64)
    df_tr = df_ecg[df_ecg["subject_id"].isin(ck_dp["train_subjects"])].reset_index(drop=True)
    df_va = df_ecg[df_ecg["subject_id"].isin(ck_dp["val_subjects"])].reset_index(drop=True)
    df_te = df_ecg[df_ecg["subject_id"].isin(ck_dp["test_subjects"])].reset_index(drop=True)
    data18 = p1.fit_transform_18(df_tr, df_va, df_te, cols18)
    pred_outer = lambda X: p1.forward_np(ck_dp["params_np"], X.astype(np.float32), act="silu")[-1].astype(np.float64)

    idx50 = np.random.default_rng(42).choice(len(data18["X_test"]), size=50, replace=False)
    X50_e = data18["X_test"][idx50].astype(np.float64)
    Z_e_draws = [ks_masks(18, 512, seed=sd + 512, antithetic=True) for sd in [101, 202, 303]]
    M_e_draws = [ks_matrix(zd) for zd in Z_e_draws]
    rhos_e = []
    for i in range(50):
        scs = [explain_ks_linear(X50_e[i], pred_outer, xb_outer, Z_e_draws[j], M_e_draws[j]) for j in range(3)]
        for a_i in range(3):
            for b_i in range(a_i + 1, 3):
                rv = spearmanr(scs[a_i], scs[b_i]).statistic
                if np.isfinite(rv):
                    rhos_e.append(float(rv))
    results["stability_512_ks_linear"]["Leipzig ECG"] = {
        "mean": round(float(np.mean(rhos_e)), 4),
        "std": round(float(np.std(rhos_e, ddof=1)), 4),
    }

    rng_rv = np.random.default_rng(42)
    idx_val_ecg = rng_rv.choice(len(data18["X_val"]), size=300, replace=False)
    roar_methods = ["Crypto_HSIC", "KernelSHAP_Linear", "KernelSHAP_OldRidge", "LIME"]
    val_scores_ecg = {m: np.zeros(18, dtype=np.float64) for m in roar_methods}
    for i, bi in enumerate(idx_val_ecg):
        x0 = data18["X_val"][bi].astype(np.float64)
        val_scores_ecg["Crypto_HSIC"] += p1.explain_crypto_hsic(pred_outer, x0, xb_outer, m=512, seed=42 + i)
        val_scores_ecg["KernelSHAP_Linear"] += explain_ks_linear(x0, pred_outer, xb_outer, Z_ecg, M_ecg)
        val_scores_ecg["KernelSHAP_OldRidge"] += p1.explain_kernelshap(pred_outer, x0, xb_outer, m=512, seed=42 + i)
        val_scores_ecg["LIME"] += p1.explain_lime(pred_outer, x0, xb_outer, m=512, seed=42 + i)
    top5_ecg = {m: [int(j) for j in np.argsort(val_scores_ecg[m])[::-1][:5]] for m in roar_methods}

    seeds5 = [42, 102, 202, 302, 402]
    base_aucs_e = [p1.train_mlp_18(data18, act="silu", noise_mult=0.0, seed=s, epochs=15, batch_size=512, lr=2.5e-3, use_proj=True)["exact_auroc"] for s in seeds5]
    roar_ecg_drops, cache_e = {}, {}
    for m in roar_methods:
        key = tuple(sorted(top5_ecg[m]))
        if key not in cache_e:
            keep = [j for j in range(18) if j not in top5_ecg[m]]
            d_drop = dict(data18)
            d_drop["X_train"] = data18["X_train"][:, keep]
            d_drop["X_val"] = data18["X_val"][:, keep]
            d_drop["X_test"] = data18["X_test"][:, keep]
            ds5 = [base_aucs_e[si] - p1.train_mlp_18(d_drop, act="silu", noise_mult=0.0, seed=s, epochs=15, batch_size=512, lr=2.5e-3, use_proj=True)["exact_auroc"]
                   for si, s in enumerate(seeds5)]
            cache_e[key] = {"mean": round(float(np.mean(ds5)), 4), "std": round(float(np.std(ds5, ddof=1)), 4)}
        roar_ecg_drops[m] = cache_e[key]

    rand_e = []
    for si, s in enumerate(seeds5):
        rc = np.random.default_rng(700 + si).choice(18, size=5, replace=False).tolist()
        keep = [j for j in range(18) if j not in rc]
        d_drop = dict(data18)
        d_drop["X_train"] = data18["X_train"][:, keep]
        d_drop["X_val"] = data18["X_val"][:, keep]
        d_drop["X_test"] = data18["X_test"][:, keep]
        rand_e.append(base_aucs_e[si] - p1.train_mlp_18(d_drop, act="silu", noise_mult=0.0, seed=s, epochs=15, batch_size=512, lr=2.5e-3, use_proj=True)["exact_auroc"])
    roar_ecg_drops["Random_5"] = {"mean": round(float(np.mean(rand_e)), 4), "std": round(float(np.std(rand_e, ddof=1)), 4)}
    results["roar_val_to_test"]["Leipzig ECG"] = {
        "n_val_selected": 300,
        "val_subjects": ck_dp["val_subjects"],
        "test_subjects": ck_dp["test_subjects"],
        "top5_names": {m: [cols18[j] for j in idx] for m, idx in top5_ecg.items()},
        "drops": roar_ecg_drops,
    }
    print(f"[Leipzig ECG] done in {time.time()-t_ecg:.1f}s | ROAR={roar_ecg_drops}", flush=True)

    # Global 16-comparison Holm-Bonferroni
    results["holm_16"] = {
        "comp": holm_adjust(raw_p_16["comp"]),
        "suff": holm_adjust(raw_p_16["suff"]),
    }
    results["elapsed_s"] = round(time.time() - t0, 1)

    out_path = OUT_DIR / "exp018a_a2_a5_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n=== SAVED {out_path} in {results['elapsed_s']}s ===", flush=True)
    print("\n=== DECISION RULE SUMMARY: Crypto_HSIC vs KernelSHAP_Linear (Holm-16) ===")
    for ds in ["MIMIC-IV", "Leipzig ECG", "UCI Adult", "FICO HELOC"]:
        m_ch = results["datasets"][ds]["methods"]["Crypto_HSIC"]
        m_kl = results["datasets"][ds]["methods"]["KernelSHAP_Linear"]
        pc = results["holm_16"]["comp"][f"{ds}__KernelSHAP_Linear"]
        ps = results["holm_16"]["suff"][f"{ds}__KernelSHAP_Linear"]
        print(f"  {ds:12s} | Comp: HSIC={m_ch['comp_mean']:.4f} vs KS_Lin={m_kl['comp_mean']:.4f} (P_Holm={pc:.3g}) | Suff: HSIC={m_ch['suff_mean']:.4f} vs KS_Lin={m_kl['suff_mean']:.4f} (P_Holm={ps:.3g})")


if __name__ == "__main__":
    main()
