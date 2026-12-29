#!/usr/bin/env python3
"""
EXP-018A: Round-5 Plaintext Audit (A1, A2, A5).
1. Evaluates fixed-matrix Linear KernelSHAP (M = ks_matrix(Z), phi = M @ p, CKKS-ready)
   AND official shap==0.54.1 KernelExplainer (default l1_reg="auto") on the exact same
   evaluation sets as Table 6:
     - MIMIC-IV (n=500 stratified test)
     - UCI Adult (n=500 stratified test)
     - FICO HELOC (n=500 stratified test)
     - Leipzig ECG 18-waveform (39 patients, 15 beats/patient = 585 beats, patient-level bootstrap & Wilcoxon)
2. Computes exact Wilcoxon signed-rank tests + Holm-Bonferroni correction across 16 comparisons
   (4 datasets x 4 baselines: Gaussian_HSIC, LIME, KernelSHAP_shap054, KernelSHAP_Linear)
   as well as vs the existing custom Ridge KernelSHAP.
3. Measures m=512 rank stability (3 independent mask draws, n=50 queries per dataset) for Linear KernelSHAP.
4. Re-runs leak-free 5-seed ROAR (A5) on all 4 datasets: global Top-5 selected STRICTLY on X_val
   (300 beats from the 6 validation patients on ECG; 500 stratified val samples on MIMIC/Adult/HELOC),
   and retrained AUROC drop evaluated strictly on X_test.
"""

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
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
    phi = M @ p
    return np.abs(phi)


def explain_shap_lib(x0: np.ndarray, predict_fn, baseline: np.ndarray, nsamples: int = 512, l1_reg: str = "auto") -> np.ndarray:
    expl = shap.KernelExplainer(predict_fn, baseline[None, :])
    vals = expl.shap_values(x0[None, :], nsamples=nsamples, l1_reg=l1_reg, silent=True)
    return np.abs(np.asarray(vals, dtype=np.float64).reshape(-1))


def main():
    t0 = time.time()
    print(f"=== EXP-018A: Plaintext A2 (Linear KernelSHAP + shap {shap.__version__}) & A5 (Leak-free Val->Test ROAR) ===", flush=True)

    # -------------------------------------------------------------------------
    # Verify ks_matrix algebra first
    # -------------------------------------------------------------------------
    for d_chk in [18, 23, 42, 64]:
        Zc = ks_masks(d_chk, 512, seed=42)
        Mc = ks_matrix(Zc)
        rc = np.random.default_rng(0)
        pc = rc.uniform(0.0, 1.0, size=512)
        eff = abs((Mc @ pc).sum() - (pc[0] - pc[1]))
        print(f"  [ks_matrix check] d={d_chk:2d}: eff_err={eff:.2e}, max|M|={np.max(np.abs(Mc)):.4f}", flush=True)

    # Load MIMIC-IV, UCI Adult, FICO HELOC via exp016c loader
    all_ds = e16.load_all_4_datasets()

    results = {
        "shap_version": shap.__version__,
        "datasets": {},
        "stability_512_ks_linear": {},
        "roar_val_to_test": {},
    }

    # Store raw Wilcoxon p-values for 16-comparison Holm adjustment:
    # Baselines: Gaussian_HSIC, LIME, KernelSHAP_OldRidge, KernelSHAP_Linear (4 per dataset x 4 datasets = 16)
    # Also compute a second 16-comparison set replacing OldRidge with KernelSHAP_shap054!
    raw_p_16_with_old = {"comp": {}, "suff": {}}
    raw_p_16_with_shaplib = {"comp": {}, "suff": {}}

    # =========================================================================
    # PART 1: MIMIC-IV, UCI Adult, FICO HELOC (exact same n=500 X_ev as Table 6)
    # =========================================================================
    for name in ["MIMIC-IV", "UCI Adult", "FICO HELOC"]:
        ds = all_ds[name]
        t_ds = time.time()
        print(f"\n--- [{name}] A2 Faithfulness (n=500), Stability (n=50), A5 Val->Test ROAR ---", flush=True)
        predict_dp, _ = e16.make_mlp_predict(ds["layers_dp"])
        X_tr, y_tr = ds["X_train"], ds["y_train"]
        X_va, y_va = ds["X_val"], ds["y_val"]
        X_te, y_te = ds["X_test"], ds["y_test"]
        fnames = ds["feature_names"]
        d = len(fnames)
        baseline = X_tr.mean(axis=0).astype(np.float64)
        X_tr_std = np.maximum(X_tr.std(axis=0).astype(np.float64), 1e-3)

        # Exact same n=500 stratified test sample as exp016c!
        idx_eval, _ = train_test_split(np.arange(len(X_te)), train_size=500, random_state=42, stratify=y_te)
        X_ev = X_te[idx_eval]

        rng = np.random.default_rng(42)
        S512 = rng.binomial(1, 0.5, size=(512, d)).astype(np.float64)
        S512[0, :] = 1.0

        # Fixed Z and precomputed M for Linear KernelSHAP (CKKS-ready)
        Z512 = ks_masks(d, 512, seed=42, antithetic=True)
        M512 = ks_matrix(Z512)

        methods = ["Gaussian_HSIC", "LIME", "KernelSHAP_OldRidge", "KernelSHAP_Linear", "KernelSHAP_shap054", "Crypto_HSIC"]
        comp_arr = {m: np.zeros(500) for m in methods}
        suff_arr = {m: np.zeros(500) for m in methods}

        # Reuse exact rng sequence for original 4 methods so Crypto_HSIC/OldRidge/LIME/Gaussian match Table 6 identically!
        np.random.seed(42)
        for i in range(500):
            x0 = X_ev[i].astype(np.float64)
            sc_ch, _ = e16.explain_crypto_hsic(x0, predict_dp, baseline, S512)
            sc_ks_old = e16.explain_kernelshap_equal_budget(x0, predict_dp, baseline, n_samples=512, rng=rng)
            sc_lm = e16.explain_lime_equal_budget(x0, predict_dp, X_tr_std, n_samples=512, rng=rng)
            sc_gh = e16.explain_gaussian_hsic(x0, predict_dp, m=512, rng=rng)
            sc_ks_lin = explain_ks_linear(x0, predict_dp, baseline, Z512, M512)
            sc_ks_lib = explain_shap_lib(x0, predict_dp, baseline, nsamples=512, l1_reg="auto")

            for mname, sc in [
                ("Gaussian_HSIC", sc_gh),
                ("LIME", sc_lm),
                ("KernelSHAP_OldRidge", sc_ks_old),
                ("KernelSHAP_Linear", sc_ks_lin),
                ("KernelSHAP_shap054", sc_ks_lib),
                ("Crypto_HSIC", sc_ch),
            ]:
                c5, s5 = e16.eval_comp_suff(x0, sc, predict_dp, baseline, k=5)
                comp_arr[mname][i] = c5
                suff_arr[mname][i] = s5

        ds_out = {"methods": {}, "raw_p_vs_hsic": {}, "raw_p_ks_lin_vs_hsic": {}}
        for mname in methods:
            cm, cl, ch = e16.bootstrap_ci(comp_arr[mname])
            sm, sl, sh = e16.bootstrap_ci(suff_arr[mname])
            ds_out["methods"][mname] = {
                "comp_mean": round(cm, 4), "comp_ci": [round(cl, 4), round(ch, 4)],
                "suff_mean": round(sm, 4), "suff_ci": [round(sl, 4), round(sh, 4)],
            }
            print(f"  {mname:20s}: Comp={cm:.4f} [{cl:.4f}, {ch:.4f}] | Suff={sm:.4f} [{sl:.4f}, {sh:.4f}]", flush=True)

        for base_m in ["Gaussian_HSIC", "LIME", "KernelSHAP_OldRidge", "KernelSHAP_Linear", "KernelSHAP_shap054"]:
            p_c = float(wilcoxon(comp_arr["Crypto_HSIC"], comp_arr[base_m], zero_method="wilcox").pvalue)
            p_s = float(wilcoxon(suff_arr["Crypto_HSIC"], suff_arr[base_m], zero_method="wilcox").pvalue)
            ds_out["raw_p_vs_hsic"][base_m] = {"comp": p_c, "suff": p_s}
            if base_m in ["Gaussian_HSIC", "LIME", "KernelSHAP_OldRidge", "KernelSHAP_Linear"]:
                raw_p_16_with_old["comp"][f"{name}__{base_m}"] = p_c
                raw_p_16_with_old["suff"][f"{name}__{base_m}"] = p_s
            if base_m in ["Gaussian_HSIC", "LIME", "KernelSHAP_shap054", "KernelSHAP_Linear"]:
                raw_p_16_with_shaplib["comp"][f"{name}__{base_m}"] = p_c
                raw_p_16_with_shaplib["suff"][f"{name}__{base_m}"] = p_s

        results["datasets"][name] = ds_out

        # Rank Stability at m=512 (3 independent draws of Z, exact same first 50 queries of X_ev)
        Z_draws = [ks_masks(d, 512, seed=101 + 512, antithetic=True),
                   ks_masks(d, 512, seed=202 + 512, antithetic=True),
                   ks_masks(d, 512, seed=303 + 512, antithetic=True)]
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
        print(f"  [Stability m=512] KernelSHAP_Linear={results['stability_512_ks_linear'][name]}", flush=True)

        # A5: Leak-free ROAR (select global Top-5 STRICTLY on X_val, evaluate retrained AUROC drop on X_test!)
        n_val_roar = min(500, len(X_va))
        if len(X_va) > n_val_roar:
            idx_val_r, _ = train_test_split(np.arange(len(X_va)), train_size=n_val_roar, random_state=42, stratify=y_va)
        else:
            idx_val_r = np.arange(len(X_va))
        X_va_r = X_va[idx_val_r]
        rng_v = np.random.default_rng(123)
        roar_methods = ["Crypto_HSIC", "KernelSHAP_Linear", "KernelSHAP_OldRidge", "LIME"]
        val_mean_imp = {m: np.zeros(d, dtype=np.float64) for m in roar_methods}
        for i in range(len(X_va_r)):
            x0 = X_va_r[i].astype(np.float64)
            val_mean_imp["Crypto_HSIC"] += e16.explain_crypto_hsic(x0, predict_dp, baseline, S512)[0]
            val_mean_imp["KernelSHAP_Linear"] += explain_ks_linear(x0, predict_dp, baseline, Z512, M512)
            val_mean_imp["KernelSHAP_OldRidge"] += e16.explain_kernelshap_equal_budget(x0, predict_dp, baseline, n_samples=512, rng=rng_v)
            val_mean_imp["LIME"] += e16.explain_lime_equal_budget(x0, predict_dp, X_tr_std, n_samples=512, rng=rng_v)
        global_top5 = {m: [int(j) for j in np.argsort(val_mean_imp[m])[::-1][:5]] for m in roar_methods}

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

        roar_drops = {}
        cache_drop = {}
        for m in roar_methods:
            key = tuple(sorted(global_top5[m]))
            if key not in cache_drop:
                keep = [j for j in range(d) if j not in global_top5[m]]
                drops = []
                for si, sd in enumerate([42, 43, 44, 45, 46]):
                    clf = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", batch_size=512, max_iter=35, random_state=sd)
                    clf.fit(X_rtr[:, keep], y_rtr)
                    auc_k = float(roc_auc_score(y_te, clf.predict_proba(X_te[:, keep])[:, 1]))
                    drops.append(base_aucs[si] - auc_k)
                cache_drop[key] = {"mean": round(float(np.mean(drops)), 4), "std": round(float(np.std(drops, ddof=1)), 4)}
            roar_drops[m] = cache_drop[key]

        rand_drops = []
        rng_r = np.random.default_rng(777)
        for si, sd in enumerate([42, 43, 44, 45, 46]):
            rem = list(rng_r.choice(d, size=5, replace=False))
            keep = [j for j in range(d) if j not in rem]
            clf = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", batch_size=512, max_iter=35, random_state=sd)
            clf.fit(X_rtr[:, keep], y_rtr)
            auc_k = float(roc_auc_score(y_te, clf.predict_proba(X_te[:, keep])[:, 1]))
            rand_drops.append(base_aucs[si] - auc_k)
        roar_drops["Random_5"] = {"mean": round(float(np.mean(rand_drops)), 4), "std": round(float(np.std(rand_drops, ddof=1)), 4)}
        results["roar_val_to_test"][name] = {
            "n_val_selected": int(len(X_va_r)),
            "top5_names": {m: [fnames[j] for j in idx] for m, idx in global_top5.items()},
            "drops": roar_drops,
        }
        print(f"  [ROAR Val->Test] {roar_drops} (elapsed {time.time()-t_ds:.1f}s)", flush=True)

    # =========================================================================
    # PART 2: Leipzig ECG 18-waveform (exact 39 patients, 585 beats + Val->Test ROAR)
    # =========================================================================
    t_ecg = time.time()
    print("\n--- [Leipzig ECG] A2 Faithfulness (39 patients, 585 beats), Stability (n=50), A5 Val->Test ROAR ---", flush=True)
    df_ecg = pd.read_csv(p1.ECG_CSV)
    wave_cols = [c for c in df_ecg.columns if c not in p1.META_COLS]
    folds5 = p1.make_stratified_subject_folds(df_ecg, n_folds=5)

    Z_ecg = ks_masks(18, 512, seed=42, antithetic=True)
    M_ecg = ks_matrix(Z_ecg)

    ecg_methods = ["Gaussian_HSIC", "LIME", "KernelSHAP_OldRidge", "KernelSHAP_Linear", "KernelSHAP_shap054", "Crypto_HSIC"]
    pat_comp = {m: {} for m in ecg_methods}
    pat_suff = {m: {} for m in ecg_methods}

    np.random.seed(42)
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
                sc_ks_lib = explain_shap_lib(x0, pred_fn, xb, nsamples=512, l1_reg="auto")

                for mname, sc in [
                    ("Gaussian_HSIC", sc_gh),
                    ("LIME", sc_lm),
                    ("KernelSHAP_OldRidge", sc_ks_old),
                    ("KernelSHAP_Linear", sc_ks_lin),
                    ("KernelSHAP_shap054", sc_ks_lib),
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
        c_ci = p1.cluster_bootstrap_ci(vc)
        s_ci = p1.cluster_bootstrap_ci(vs)
        ecg_out["methods"][mname] = {
            "comp_mean": round(float(vc.mean()), 4), "comp_ci": c_ci,
            "suff_mean": round(float(vs.mean()), 4), "suff_ci": s_ci,
        }
        print(f"  {mname:20s}: Comp={vc.mean():.4f} {c_ci} | Suff={vs.mean():.4f} {s_ci}", flush=True)
        if mname != "Crypto_HSIC":
            p_c = float(wilcoxon(ch_c39, vc).pvalue)
            p_s = float(wilcoxon(ch_s39, vs).pvalue)
            ecg_out["raw_p_vs_hsic"][mname] = {"comp": p_c, "suff": p_s}
            if mname in ["Gaussian_HSIC", "LIME", "KernelSHAP_OldRidge", "KernelSHAP_Linear"]:
                raw_p_16_with_old["comp"][f"Leipzig ECG__{mname}"] = p_c
                raw_p_16_with_old["suff"][f"Leipzig ECG__{mname}"] = p_s
            if mname in ["Gaussian_HSIC", "LIME", "KernelSHAP_shap054", "KernelSHAP_Linear"]:
                raw_p_16_with_shaplib["comp"][f"Leipzig ECG__{mname}"] = p_c
                raw_p_16_with_shaplib["suff"][f"Leipzig ECG__{mname}"] = p_s
    results["datasets"]["Leipzig ECG"] = ecg_out

    # ECG Stability (n=50 from outer test, exact same as part2) + A5 Leak-free ROAR (300 beats from VAL patients!)
    ck_dp = torch.load(ROOT / "experiments/exp017_round3_final_audit/ecg18/ecg18_dp_seed42.pt", weights_only=False)
    cols18 = ck_dp["feature_names"]
    xb_outer = np.asarray(ck_dp["x_base"], dtype=np.float64)
    df_tr = df_ecg[df_ecg["subject_id"].isin(ck_dp["train_subjects"])].reset_index(drop=True)
    df_va = df_ecg[df_ecg["subject_id"].isin(ck_dp["val_subjects"])].reset_index(drop=True)
    df_te = df_ecg[df_ecg["subject_id"].isin(ck_dp["test_subjects"])].reset_index(drop=True)
    data18 = p1.fit_transform_18(df_tr, df_va, df_te, cols18)
    pred_outer = lambda X: p1.forward_np(ck_dp["params_np"], X.astype(np.float32), act="silu")[-1].astype(np.float64)

    # Stability on exact same 50 beats of outer test
    idx50 = np.random.default_rng(42).choice(len(data18["X_test"]), size=50, replace=False)
    X50_e = data18["X_test"][idx50].astype(np.float64)
    Z_e_draws = [ks_masks(18, 512, seed=101 + 512, antithetic=True),
                 ks_masks(18, 512, seed=202 + 512, antithetic=True),
                 ks_masks(18, 512, seed=303 + 512, antithetic=True)]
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
    print(f"  [Stability m=512] ECG KernelSHAP_Linear={results['stability_512_ks_linear']['Leipzig ECG']}", flush=True)

    # A5 Leak-free ROAR on ECG: select global Top-5 on 300 beats from VALIDATION patients (6 val subjects), eval AUROC on TEST patients (6 test subjects)!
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
    roar_ecg_drops = {}
    cache_e = {}
    for m in roar_methods:
        key = tuple(sorted(top5_ecg[m]))
        if key not in cache_e:
            keep = [j for j in range(18) if j not in top5_ecg[m]]
            d_drop = dict(data18)
            d_drop["X_train"] = data18["X_train"][:, keep]
            d_drop["X_val"] = data18["X_val"][:, keep]
            d_drop["X_test"] = data18["X_test"][:, keep]
            drops = [base_aucs_e[si] - p1.train_mlp_18(d_drop, act="silu", noise_mult=0.0, seed=s, epochs=15, batch_size=512, lr=2.5e-3, use_proj=True)["exact_auroc"]
                     for si, s in enumerate(seeds5)]
            cache_e[key] = {"mean": round(float(np.mean(drops)), 4), "std": round(float(np.std(drops, ddof=1)), 4)}
        roar_ecg_drops[m] = cache_e[key]

    rand_e = []
    for si, s in enumerate(seeds5):
        rc = np.random.default_rng(700 + si).choice(18, size=5, replace=False).tolist()
        keep = [j for j in range(18) if j not in rc]
        d_drop = dict(data18)
        d_drop["X_train"] = data18["X_train"][:, keep]
        d_drop["X_val"] = data18["X_val"][:, keep]
        d_drop["X_test"] = data18["X_test"][:, keep]
        r1 = p1.train_mlp_18(d_drop, act="silu", noise_mult=0.0, seed=s, epochs=15, batch_size=512, lr=2.5e-3, use_proj=True)
        rand_e.append(base_aucs_e[si] - r1["exact_auroc"])
    roar_ecg_drops["Random_5"] = {"mean": round(float(np.mean(rand_e)), 4), "std": round(float(np.std(rand_e, ddof=1)), 4)}
    results["roar_val_to_test"]["Leipzig ECG"] = {
        "n_val_selected": 300,
        "val_subjects": ck_dp["val_subjects"],
        "test_subjects": ck_dp["test_subjects"],
        "top5_names": {m: [cols18[j] for j in idx] for m, idx in top5_ecg.items()},
        "drops": roar_ecg_drops,
    }
    print(f"  [ECG ROAR Val->Test] {roar_ecg_drops} (elapsed {time.time()-t_ecg:.1f}s)", flush=True)

    # =========================================================================
    # PART 3: Global 16-Comparison Holm-Bonferroni Adjustments
    # =========================================================================
    results["holm_16_with_old_ridge"] = {
        "comp": holm_adjust(raw_p_16_with_old["comp"]),
        "suff": holm_adjust(raw_p_16_with_old["suff"]),
    }
    results["holm_16_with_shap054"] = {
        "comp": holm_adjust(raw_p_16_with_shaplib["comp"]),
        "suff": holm_adjust(raw_p_16_with_shaplib["suff"]),
    }
    results["elapsed_s"] = round(time.time() - t0, 1)

    out_path = OUT_DIR / "exp018a_a2_a5_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n=== DONE in {results['elapsed_s']}s! Saved to {out_path} ===", flush=True)
    print("\n=== HOLM-16 (with KernelSHAP_OldRidge + KernelSHAP_Linear) ===")
    for metric in ["comp", "suff"]:
        print(f"  [{metric.upper()}]")
        for k, v in sorted(results["holm_16_with_old_ridge"][metric].items()):
            if "KernelSHAP" in k:
                print(f"    {k:38s}: P_Holm = {v:.4g}")
    print("\n=== HOLM-16 (with shap 0.54.1 + KernelSHAP_Linear) ===")
    for metric in ["comp", "suff"]:
        print(f"  [{metric.upper()}]")
        for k, v in sorted(results["holm_16_with_shap054"][metric].items()):
            if "KernelSHAP" in k:
                print(f"    {k:38s}: P_Holm = {v:.4g}")


if __name__ == "__main__":
    main()
