#!/usr/bin/env python3
"""
EXP-017A Part 2 (ROAR 5-Seed, 10-Seed MIA, Uniform Extraction on ECG-18f + B1 Stability Baselines
for KernelSHAP & LIME across ALL 4 datasets + Exact 12-Test Holm-Bonferroni Update).
Runs cleanly in ~3 minutes while Kaggle single-machine OpenFHE kernel runs in cloud.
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
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
EXP16 = ROOT / "experiments/exp016_round2_clean_datasets"
EXP17 = ROOT / "experiments/exp017_round3_final_audit"
OUT_DIR = EXP17 / "ecg18"

sys.path.insert(0, str(EXP17))
sys.path.insert(0, str(EXP16))
import exp017a_part1_ecg18_train_cv_xai as p1
from exp016c_full_plaintext_audit import load_all_4_datasets, make_mlp_predict


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, pv) in enumerate(items):
        val = min(1.0, pv * (m - i))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def main():
    t0 = time.time()
    part1 = json.loads((OUT_DIR / "part1_train_cv_xai.json").read_text())
    ck_dp = torch.load(OUT_DIR / "ecg18_dp_seed42.pt", weights_only=False)
    ck_nd = torch.load(OUT_DIR / "ecg18_nondp_seed42.pt", weights_only=False)
    cols18 = ck_dp["feature_names"]
    xb_outer = np.asarray(ck_dp["x_base"], dtype=np.float64)

    df = pd.read_csv(p1.ECG_CSV)
    df_tr = df[df["subject_id"].isin(ck_dp["train_subjects"])].reset_index(drop=True)
    df_va = df[df["subject_id"].isin(ck_dp["val_subjects"])].reset_index(drop=True)
    df_te = df[df["subject_id"].isin(ck_dp["test_subjects"])].reset_index(drop=True)
    data18 = p1.fit_transform_18(df_tr, df_va, df_te, cols18)

    p_dp = ck_dp["params_np"]
    p_nd = ck_nd["params_np"]
    pred_dp = lambda X: p1.forward_np(p_dp, X.astype(np.float32), act="silu")[-1].astype(np.float64)
    pred_nd = lambda X: p1.forward_np(p_nd, X.astype(np.float32), act="silu")[-1].astype(np.float64)

    # -------------------------------------------------------------------------
    # 1. 5-Seed ROAR Top-5 on 18-Waveform ECG (shared base runs -> 2x faster!)
    # -------------------------------------------------------------------------
    print("\n--- 1. 5-Seed ROAR Top-5 (ECG-18f) ---", flush=True)
    rng_r = np.random.default_rng(42)
    idx_roar = rng_r.choice(len(data18["X_test"]), size=300, replace=False)
    mean_scores = {m: np.zeros(18) for m in ["Crypto_HSIC", "KernelSHAP", "LIME"]}
    for i, bi in enumerate(idx_roar):
        x0 = data18["X_test"][bi].astype(np.float64)
        mean_scores["Crypto_HSIC"] += p1.explain_crypto_hsic(pred_dp, x0, xb_outer, m=512, seed=42 + i)
        mean_scores["KernelSHAP"] += p1.explain_kernelshap(pred_dp, x0, xb_outer, m=512, seed=42 + i)
        mean_scores["LIME"] += p1.explain_lime(pred_dp, x0, xb_outer, m=512, seed=42 + i)
    top5_map = {m: np.argsort(v)[::-1][:5].tolist() for m, v in mean_scores.items()}
    top5_names = {m: [cols18[j] for j in idxs] for m, idxs in top5_map.items()}
    overlap_ch_ks = len(set(top5_map["Crypto_HSIC"]) & set(top5_map["KernelSHAP"]))

    seeds5 = [42, 102, 202, 302, 402]
    base_aucs = [p1.train_mlp_18(data18, act="silu", noise_mult=0.0, seed=s, epochs=15, batch_size=512, lr=2.5e-3, use_proj=True)["exact_auroc"] for s in seeds5]

    roar_drops = {}
    cache_drop = {}
    for m in ["Crypto_HSIC", "KernelSHAP", "LIME"]:
        key = tuple(sorted(top5_map[m]))
        if key not in cache_drop:
            keep = [j for j in range(18) if j not in top5_map[m]]
            d_drop = dict(data18)
            d_drop["X_train"] = data18["X_train"][:, keep]
            d_drop["X_val"] = data18["X_val"][:, keep]
            d_drop["X_test"] = data18["X_test"][:, keep]
            drops = [base_aucs[si] - p1.train_mlp_18(d_drop, act="silu", noise_mult=0.0, seed=s, epochs=15, batch_size=512, lr=2.5e-3, use_proj=True)["exact_auroc"]
                     for si, s in enumerate(seeds5)]
            cache_drop[key] = {"mean": round(float(np.mean(drops)), 4), "std": round(float(np.std(drops, ddof=1)), 4)}
        roar_drops[m] = cache_drop[key]

    rand_drops = []
    for si, s in enumerate(seeds5):
        rc = np.random.default_rng(700 + si).choice(18, size=5, replace=False).tolist()
        keep = [j for j in range(18) if j not in rc]
        d_drop = dict(data18)
        d_drop["X_train"] = data18["X_train"][:, keep]
        d_drop["X_val"] = data18["X_val"][:, keep]
        d_drop["X_test"] = data18["X_test"][:, keep]
        r1 = p1.train_mlp_18(d_drop, act="silu", noise_mult=0.0, seed=s, epochs=15, batch_size=512, lr=2.5e-3, use_proj=True)
        rand_drops.append(base_aucs[si] - r1["exact_auroc"])
    roar_drops["Random_5"] = {"mean": round(float(np.mean(rand_drops)), 4), "std": round(float(np.std(rand_drops, ddof=1)), 4)}
    print("  ROAR Top-5:", top5_names, "overlap:", overlap_ch_ks, "drops:", roar_drops, flush=True)

    # -------------------------------------------------------------------------
    # 2. 10-Seed Subject-Disjoint MIA (Non-DP vs DP-SGD on ECG-18f)
    # -------------------------------------------------------------------------
    print("\n--- 2. 10-Seed Subject-Disjoint MIA (ECG-18f) ---", flush=True)
    d_ref = {
        "X_train": data18["X_val"], "y_train": data18["y_val"], "subj_train": data18["subj_val"],
        "X_val": data18["X_val"], "y_val": data18["y_val"], "subj_val": data18["subj_val"],
        "X_test": data18["X_test"], "y_test": data18["y_test"], "subj_test": data18["subj_test"],
        "aux_test": data18["aux_test"], "feature_names": cols18,
    }
    ref_m = p1.train_mlp_18(d_ref, act="silu", noise_mult=0.0, seed=99, epochs=15, batch_size=256, lr=2.5e-3, use_proj=True)
    ref_p_fn = lambda X: p1.forward_np(ref_m["params_np"], X.astype(np.float32), act="silu")[-1].astype(np.float64)

    def bce_vec(pv, yv):
        pc = np.clip(pv, 1e-7, 1.0 - 1e-7)
        return -(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc))

    mia_res = {}
    for label, pfn in [("NonDP", pred_nd), ("DPSGD", pred_dp)]:
        aucs_loss, aucs_ref, aucs_out = [], [], []
        for si in range(10):
            rng_m = np.random.default_rng(1000 + si)
            i_in = rng_m.choice(len(data18["X_train"]), size=400, replace=False)
            i_out = rng_m.choice(len(data18["X_test"]), size=400, replace=False)
            Xm = np.vstack([data18["X_train"][i_in], data18["X_test"][i_out]])
            ym = np.concatenate([data18["y_train"][i_in], data18["y_test"][i_out]])
            gm = np.concatenate([data18["subj_train"][i_in], data18["subj_test"][i_out]])
            mem = np.array([1] * 400 + [0] * 400)
            pm = pfn(Xm)
            lm = bce_vec(pm, ym)
            lref = bce_vec(ref_p_fn(Xm), ym)
            aucs_loss.append(float(roc_auc_score(mem, -lm)))
            aucs_ref.append(float(roc_auc_score(mem, lref - lm)))
            feats = np.zeros((800, 19))
            feats[:, 0] = pm
            for k_i in range(800):
                feats[k_i, 1:] = p1.explain_crypto_hsic(pfn, Xm[k_i].astype(np.float64), xb_outer, m=128, seed=2000 + si * 1000 + k_i)
            oof_m = np.zeros(800)
            sgkf = StratifiedGroupKFold(n_splits=5)
            for tr_i, te_i in sgkf.split(feats, mem, groups=gm):
                sc = StandardScaler().fit(feats[tr_i])
                clf = LogisticRegression(max_iter=500, C=0.5).fit(sc.transform(feats[tr_i]), mem[tr_i])
                oof_m[te_i] = clf.predict_proba(sc.transform(feats[te_i]))[:, 1]
            aucs_out.append(float(roc_auc_score(mem, oof_m)))

        def summ(arr):
            m_v, s_v = float(np.mean(arr)), float(np.std(arr, ddof=1))
            se = s_v / math.sqrt(len(arr))
            return {"mean": round(m_v, 4), "std": round(s_v, 4), "ci95": [round(m_v - 1.96 * se, 4), round(m_v + 1.96 * se, 4)]}

        mia_res[label] = {"loss": summ(aucs_loss), "reference": summ(aucs_ref), "output_p0_hsic": summ(aucs_out)}
    print("  MIA 10-seed:", json.dumps(mia_res), flush=True)

    # -------------------------------------------------------------------------
    # 3. Uniform Model Extraction (exact exp016d MLPRegressor + tau* protocol!)
    # -------------------------------------------------------------------------
    print("\n--- 3. Uniform Model Extraction (ECG-18f, exact exp016d protocol) ---", flush=True)
    X_va, y_va = data18["X_val"], data18["y_val"]
    X_te = data18["X_test"]
    p_va = pred_dp(X_va)
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.85, 81):
        f1v = f1_score(y_va, (p_va >= th).astype(int))
        if f1v > best_f1:
            best_f1, best_th = f1v, float(th)
    p_te_target = pred_dp(X_te)
    y_te_target = (p_te_target >= best_th).astype(int)
    rng_e = np.random.default_rng(42)

    def fit_surr(X_q, p_q):
        reg = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=120, random_state=42)
        reg.fit(X_q, p_q)
        p_hat = np.clip(reg.predict(X_te), 0.0, 1.0)
        return {
            "agree_pct": round(float(accuracy_score(y_te_target, (p_hat >= best_th).astype(int)) * 100.0), 1),
            "auroc": round(float(roc_auc_score(y_te_target, p_hat)), 4),
        }

    q50_idx = rng_e.choice(len(X_va), size=50, replace=False)
    X50 = X_va[q50_idx]
    S64 = rng_e.binomial(1, 0.5, size=(64, 18)).astype(np.float64); S64[0, :] = 1.0
    X_leak = np.vstack([S64 * x[None, :] + (1.0 - S64) * xb_outer[None, :] for x in X50])
    p_leak = pred_dp(X_leak)
    p50 = pred_dp(X50)
    p50_noisy = np.clip(p50 + rng_e.normal(0.0, 0.25, size=50), 0.0, 1.0)
    p50_avg50 = np.clip(p50 + rng_e.normal(0.0, 0.25 / math.sqrt(50.0), size=50), 0.0, 1.0)
    q3200_idx = rng_e.choice(len(X_va), size=3200, replace=False)
    X3200 = X_va[q3200_idx]
    p3200 = pred_dp(X3200)
    p3200_noisy = np.clip(p3200 + rng_e.normal(0.0, 0.25, size=3200), 0.0, 1.0)
    ext_res = {
        "tau_star": round(best_th, 3), "target_pos_frac_pct": round(float(y_te_target.mean() * 100.0), 1),
        "q50_leaked64": fit_surr(X_leak, p_leak),
        "q50_only_p0": fit_surr(X50, p50),
        "q50_noisy_025": fit_surr(X50, p50_noisy),
        "q50_repeat50x_avg": fit_surr(X50, p50_avg50),
        "q3200_only_p0": fit_surr(X3200, p3200),
        "q3200_noisy_025": fit_surr(X3200, p3200_noisy),
    }
    print("  Extraction:", json.dumps(ext_res), flush=True)

    # -------------------------------------------------------------------------
    # 4. B1 Stability Baselines (KernelSHAP 512 & LIME 512 on ALL 4 datasets + Crypto-HSIC sweep on ECG-18f!)
    # -------------------------------------------------------------------------
    print("\n--- 4. B1 Stability Baselines (n=50, 3 independent draws, ALL 4 datasets) ---", flush=True)
    datasets = load_all_4_datasets()
    c16 = json.loads((EXP16 / "exp016c_full_plaintext_audit.json").read_text())
    stab_all = {}

    def eval_stab_method(fn_one, X_ev, seeds=(101, 202, 303)):
        rhos = []
        for i in range(50):
            x0 = X_ev[i].astype(np.float64)
            scs = [fn_one(x0, sd + i * 17) for sd in seeds]
            for a_i in range(3):
                for b_i in range(a_i + 1, 3):
                    rv = spearmanr(scs[a_i], scs[b_i]).statistic
                    if np.isfinite(rv):
                        rhos.append(float(rv))
        return {"mean": round(float(np.mean(rhos)), 4), "std": round(float(np.std(rhos, ddof=1)), 4)}

    for name in ["MIMIC-IV", "UCI Adult", "FICO HELOC"]:
        ds = datasets[name]
        pfn, _ = make_mlp_predict(ds["layers_dp"])
        xb = ds["X_train"].mean(axis=0).astype(np.float64)
        rng_s = np.random.default_rng(42)
        idx50 = rng_s.choice(len(ds["X_test"]), size=50, replace=False)
        X50_s = ds["X_test"][idx50]
        ks_st = eval_stab_method(lambda x, s, _f=pfn, _b=xb: p1.explain_kernelshap(_f, x, _b, m=512, seed=s), X50_s)
        lm_st = eval_stab_method(lambda x, s, _f=pfn, _b=xb: p1.explain_lime(_f, x, _b, m=512, seed=s), X50_s)
        stab_all[name] = {
            "Crypto_HSIC": c16["datasets"][name]["stability"],
            "KernelSHAP_512": ks_st,
            "LIME_512": lm_st,
        }
        print(f"  [{name:12s}] CH(512)={stab_all[name]['Crypto_HSIC']['512']['mean']:.4f} | KS(512)={ks_st['mean']:.4f}±{ks_st['std']:.4f} | LIME(512)={lm_st['mean']:.4f}±{lm_st['std']:.4f}", flush=True)

    # ECG-18f: full Crypto-HSIC sweep m=32..1024 + KernelSHAP(512) + LIME(512)
    rng_es = np.random.default_rng(42)
    X50_e = data18["X_test"][rng_es.choice(len(data18["X_test"]), size=50, replace=False)]
    ecg_ch_sweep = {}
    for mv in [32, 64, 128, 256, 512, 1024]:
        ecg_ch_sweep[str(mv)] = eval_stab_method(lambda x, s, _m=mv: p1.explain_crypto_hsic(pred_dp, x, xb_outer, m=_m, seed=s + _m), X50_e)
    ecg_ks_st = eval_stab_method(lambda x, s: p1.explain_kernelshap(pred_dp, x, xb_outer, m=512, seed=s), X50_e)
    ecg_lm_st = eval_stab_method(lambda x, s: p1.explain_lime(pred_dp, x, xb_outer, m=512, seed=s), X50_e)
    stab_all["Leipzig ECG"] = {"Crypto_HSIC": ecg_ch_sweep, "KernelSHAP_512": ecg_ks_st, "LIME_512": ecg_lm_st}
    print(f"  [Leipzig ECG ] CH(512)={ecg_ch_sweep['512']['mean']:.4f} | KS(512)={ecg_ks_st['mean']:.4f}±{ecg_ks_st['std']:.4f} | LIME(512)={ecg_lm_st['mean']:.4f}±{ecg_lm_st['std']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # 5. Exact 12-Test Holm-Bonferroni combining MIMIC/Adult/HELOC (n=500) + ECG-18f (n=39 patients)
    # -------------------------------------------------------------------------
    raw_comp, raw_suff = {}, {}
    for name in ["MIMIC-IV", "UCI Adult", "FICO HELOC"]:
        rp = c16["datasets"][name]["faithfulness"]["raw_p"]
        for bm in ["Gaussian_HSIC", "LIME", "KernelSHAP"]:
            raw_comp[f"{name}__{bm}"] = rp[bm]["comp"]
            raw_suff[f"{name}__{bm}"] = rp[bm]["suff"]
    rp_ecg = part1["faithfulness_39patients"]["raw_p"]
    for bm in ["Gaussian_HSIC", "LIME", "KernelSHAP"]:
        raw_comp[f"Leipzig ECG__{bm}"] = rp_ecg[bm]["comp"]
        raw_suff[f"Leipzig ECG__{bm}"] = rp_ecg[bm]["suff"]

    holm_comp = holm_bonferroni(raw_comp)
    holm_suff = holm_bonferroni(raw_suff)
    print("\n--- 5. Exact 12-Test Holm-Bonferroni (Updated with 39-Patient ECG-18f) ---", flush=True)
    for k in sorted(holm_comp.keys()):
        print(f"  {k:28s}: comp_holm={holm_comp[k]:.3e} | suff_holm={holm_suff[k]:.3e}", flush=True)

    out = {
        "roar_5seed_ecg18": {"top5_names": top5_names, "overlap_ch_ks": overlap_ch_ks, "drops": roar_drops},
        "mia_10seed_ecg18": mia_res,
        "extraction_uniform_ecg18": ext_res,
        "stability_all4_with_baselines": stab_all,
        "holm_bonferroni_12tests": {"comp": holm_comp, "suff": holm_suff},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "part2_roar_sec_stab_holm.json").write_text(json.dumps(out, indent=2))
    print(f"=== PART 2 COMPLETE in {out['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
