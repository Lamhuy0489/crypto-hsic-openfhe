#!/usr/bin/env python3
"""
EXP-020B (Part B2 + Table 13 #17 + A3 + A4):
Multi-seed (5 independent mask draws) Fair XAI Comparison (Table 8) & Leak-Free Val->Test Global ROAR (Table 9)
using pure binarized scrambled Sobol masks (m=512, S[0]=1, S[1]=0):
  1. For each query (n=500 on MIMIC-IV, Adult, HELOC; n=39 patients / 585 beats across 5 subject-disjoint folds on ECG),
     evaluates Comp@5 and Suff@5 across 5 independent mask draws (seeds 42, 101, 202, 303, 404), then averages per query
     before running paired Wilcoxon, Holm-Bonferroni (20 tests), paired bootstrap 95% CI of mean difference (Table 13 #17),
     count of non-zero paired differences n_nz/n (A3), signed rank-biserial r_rb, and Wilcoxon-TOST at margins 0.005 & 0.010.
  2. Global ROAR (Table 9): averages Val attributions across 5 mask seeds on n_val=500 stratified validation queries,
     removes Top-5 global features, retrains unified sklearn MLPClassifier (5 seeds) on Train (<=20k), and evaluates
     AUROC drop on held-out Test.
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
from scipy.stats import qmc, rankdata, t as student_t, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/hsic-he-research")
OUT_DIR = ROOT / "experiments/exp020_final_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/exp018_round5_kernelshap_audit"))
sys.path.insert(0, str(ROOT / "experiments/exp016_round2_clean_datasets"))
sys.path.insert(0, str(ROOT / "experiments/exp017_round3_final_audit"))

from ks_matrix import ks_masks, ks_matrix
import exp016c_full_plaintext_audit as e16
import exp017a_part1_ecg18_train_cv_xai as p1


def gen_bernoulli(d: int, m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    S = rng.binomial(1, 0.5, size=(m, d)).astype(np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    return S


def gen_sobol_pure(d: int, m: int, seed: int) -> np.ndarray:
    pow2 = 1
    while pow2 < m:
        pow2 *= 2
    pts = qmc.Sobol(d=d, scramble=True, seed=seed).random(n=pow2)[:m]
    S = (pts >= 0.5).astype(np.float64)
    S[0, :] = 1.0
    S[1, :] = 0.0
    return S


def hsic_qff(S01: np.ndarray, p: np.ndarray, sp: float = 0.40) -> np.ndarray:
    m = len(p)
    c_x = math.exp(-2.0)
    S_bar = S01 - S01.mean(axis=0, keepdims=True)
    xi, w_gh = np.polynomial.hermite.hermgauss(4)
    pos = xi > 0
    omegas = (math.sqrt(2.0) * xi[pos]) / sp
    a_j = w_gh[pos] / math.sqrt(math.pi)
    scale = 2.0 * (1.0 - c_x) / float((m - 1) ** 2)
    sc = np.zeros(S01.shape[1], dtype=np.float64)
    for om, aj in zip(omegas, a_j):
        sc += 2.0 * float(aj) * ((S_bar.T @ np.cos(om * p)) ** 2 + (S_bar.T @ np.sin(om * p)) ** 2)
    return scale * sc


def binary_lime(S01: np.ndarray, p: np.ndarray) -> np.ndarray:
    d = S01.shape[1]
    dist = np.sqrt(np.sum((1.0 - S01) ** 2, axis=1))
    kw = 0.75 * math.sqrt(d)
    w = np.exp(-(dist ** 2) / (kw ** 2))
    reg = Ridge(alpha=1.0, fit_intercept=True)
    reg.fit(S01, p, sample_weight=w)
    return np.abs(reg.coef_)


def bootstrap_ci_1d(vals: np.ndarray, n_boot: int = 2000, seed: int = 42):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_stats_full(a: np.ndarray, b: np.ndarray, higher_is_better: bool = True, margins=(0.005, 0.010)):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    d_mean, d_lo, d_hi = bootstrap_ci_1d(diff, n_boot=2000, seed=42)
    d_std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = d_std / math.sqrt(n) if n > 1 else 1e-12
    cohen_dz = float(d_mean / d_std) if d_std > 1e-12 else 0.0
    nz = diff[np.abs(diff) > 1e-12]
    n_nz = int(len(nz))
    if n_nz >= 2:
        p_wilcox = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
        ranks = rankdata(np.abs(nz))
        w_plus = float(ranks[nz > 0].sum())
        w_minus = float(ranks[nz < 0].sum())
        r_rb = (w_plus - w_minus) / (w_plus + w_minus) if (w_plus + w_minus) > 0 else 0.0
    else:
        p_wilcox, r_rb = 1.0, 0.0

    tost = {}
    for mg in margins:
        df = max(1, n - 1)
        if se > 1e-12:
            p_u = float(1.0 - student_t.cdf((d_mean + mg) / se, df))
            p_l = float(student_t.cdf((d_mean - mg) / se, df))
        else:
            p_u = 0.0 if d_mean > -mg else 1.0
            p_l = 0.0 if d_mean < mg else 1.0
        try:
            pw_u = float(wilcoxon(diff + mg, alternative="greater").pvalue)
            pw_l = float(wilcoxon(diff - mg, alternative="less").pvalue)
        except Exception:
            pw_u, pw_l = p_u, p_l
        tost[f"margin_{mg:.3f}"] = {
            "p_tost_wilcox": max(pw_u, pw_l),
            "p_noninf_wilcox": pw_u if higher_is_better else pw_l,
            "p_tost_t": max(p_u, p_l),
            "p_noninf_t": p_u if higher_is_better else p_l,
        }
    return {
        "n": n,
        "n_nonzero": n_nz,
        "diff_mean": round(d_mean, 5),
        "diff_ci95": [round(d_lo, 5), round(d_hi, 5)],
        "cohen_dz": round(cohen_dz, 4),
        "rank_biserial_r": round(r_rb, 4),
        "p_wilcox": p_wilcox,
        "tost": tost,
    }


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


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["1", "2", "all"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    print(f"=== EXP-020B (part={args.part}): B2 5-SEED FAIR XAI (PURE SOBOL) + PAIRED CI + GLOBAL ROAR ===", flush=True)
    out_path = OUT_DIR / "exp020b_b2_multiseed_fair_xai_roar.json"
    prev = json.loads(out_path.read_text()) if out_path.exists() else {}
    all_ds = e16.load_all_4_datasets()
    bundle_dir = ROOT / "experiments/exp019_major_revision/openfhe_v3_eval_bundle"

    seeds5 = [42, 101, 202, 303, 404]
    fair_methods = [
        "Crypto_HSIC_Sobol",
        "Crypto_HSIC_Bernoulli",
        "Binary_Mask_LIME_Sobol",
        "KernelSHAP",
        "Gaussian_LIME",
        "Gaussian_HSIC",
        "Random_Attribution",
    ]
    baselines = ["Gaussian_HSIC", "Binary_Mask_LIME_Sobol", "Gaussian_LIME", "KernelSHAP", "Random_Attribution"]

    def make_pred_from_bundle(bkey):
        arr = np.load(bundle_dir / f"{bkey}_bundle.npz")
        W0, b0 = arr["W0"].astype(np.float64), arr["b0"].astype(np.float64)
        W1, b1 = arr["W1"].astype(np.float64), arr["b1"].astype(np.float64)
        W2, b2 = arr["W2"].astype(np.float64), arr["b2"].astype(np.float64)
        base = arr["baseline"].astype(np.float64)
        def pred(X):
            X2 = np.atleast_2d(X).astype(np.float64)
            h1 = X2 @ W0.T + b0; h1 = h1 / (1.0 + np.exp(-np.clip(h1, -50.0, 50.0)))
            h2 = h1 @ W1.T + b1; h2 = h2 / (1.0 + np.exp(-np.clip(h2, -50.0, 50.0)))
            lg = (h2 @ W2.T + b2).squeeze(-1)
            return np.atleast_1d(1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0))))
        return pred, base

    mc6_res = prev.get("mc6_fair_xai_5seed_sobol", {})
    raw_p = prev.get("_raw_p", {"comp": {}, "suff": {}})

    # 1. MIMIC-IV, UCI Adult, FICO HELOC (n=500 stratified queries x 5 mask seeds!)
    if args.part in ("1", "all"):
      for name, bkey in [("MIMIC-IV", "mimic"), ("UCI Adult", "adult"), ("FICO HELOC", "heloc")]:
        t_ds = time.time()
        ds = all_ds[name]
        X_te, y_te = ds["X_test"], ds["y_test"]
        X_tr = ds["X_train"]
        idx_ev, _ = train_test_split(np.arange(len(X_te)), train_size=500, random_state=42, stratify=y_te)
        X_ev = X_te[idx_ev].astype(np.float64)
        d = X_ev.shape[1]
        std = np.maximum(X_tr.std(axis=0).astype(np.float64), 1e-3)
        pred_fn, base = make_pred_from_bundle(bkey)

        S_sobol_5 = [gen_sobol_pure(d, 512, sd) for sd in seeds5]
        S_bern_5 = [gen_bernoulli(d, 512, sd) for sd in seeds5]
        Z_ks_5 = [ks_masks(d, 512, seed=sd, antithetic=True) for sd in seeds5]
        M_ks_5 = [ks_matrix(Z) for Z in Z_ks_5]

        comp_arr = {m: np.zeros(500) for m in fair_methods}
        suff_arr = {m: np.zeros(500) for m in fair_methods}

        for i in range(500):
            x0 = X_ev[i]
            c_acc = {m: 0.0 for m in fair_methods}
            s_acc = {m: 0.0 for m in fair_methods}
            for si, sd in enumerate(seeds5):
                rng_g = np.random.default_rng(sd * 10000 + i)
                # Shared Sobol evaluations for HSIC_Sobol & Binary_Mask_LIME_Sobol (exact same p!)
                p_sob = pred_fn(S_sobol_5[si] * x0[None, :] + (1.0 - S_sobol_5[si]) * base[None, :])
                p_brn = pred_fn(S_bern_5[si] * x0[None, :] + (1.0 - S_bern_5[si]) * base[None, :])
                p_ks = pred_fn(Z_ks_5[si] * x0[None, :] + (1.0 - Z_ks_5[si]) * base[None, :])
                scs = {
                    "Crypto_HSIC_Sobol": hsic_qff(S_sobol_5[si], p_sob),
                    "Crypto_HSIC_Bernoulli": hsic_qff(S_bern_5[si], p_brn),
                    "Binary_Mask_LIME_Sobol": binary_lime(S_sobol_5[si], p_sob),
                    "KernelSHAP": np.abs(M_ks_5[si] @ p_ks),
                    "Gaussian_LIME": e16.explain_lime_equal_budget(x0, pred_fn, std, n_samples=512, rng=rng_g),
                    "Gaussian_HSIC": e16.explain_gaussian_hsic(x0, pred_fn, m=512, rng=rng_g),
                    "Random_Attribution": rng_g.random(d),
                }
                for mname, sc in scs.items():
                    c5, s5 = e16.eval_comp_suff(x0, sc, pred_fn, base, k=5)
                    c_acc[mname] += c5
                    s_acc[mname] += s5
            for mname in fair_methods:
                comp_arr[mname][i] = c_acc[mname] / len(seeds5)
                suff_arr[mname][i] = s_acc[mname] / len(seeds5)

        ds_out = {"n_eval": 500, "n_mask_seeds": 5, "unit": "queries", "methods": {}, "paired_vs_hsic_sobol": {}}
        for mname in fair_methods:
            cm, cl, ch = bootstrap_ci_1d(comp_arr[mname])
            sm, sl, sh = bootstrap_ci_1d(suff_arr[mname])
            ds_out["methods"][mname] = {
                "comp_mean": round(cm, 4), "comp_ci95": [round(cl, 4), round(ch, 4)],
                "suff_mean": round(sm, 4), "suff_ci95": [round(sl, 4), round(sh, 4)],
            }
        for bm in baselines:
            stc = paired_stats_full(comp_arr["Crypto_HSIC_Sobol"], comp_arr[bm], higher_is_better=True)
            sts = paired_stats_full(suff_arr["Crypto_HSIC_Sobol"], suff_arr[bm], higher_is_better=False)
            ds_out["paired_vs_hsic_sobol"][bm] = {"comp": stc, "suff": sts}
            raw_p["comp"][f"{name}__{bm}"] = stc["p_wilcox"]
            raw_p["suff"][f"{name}__{bm}"] = sts["p_wilcox"]
        ds_out["sobol_vs_bernoulli"] = {
            "comp": paired_stats_full(comp_arr["Crypto_HSIC_Sobol"], comp_arr["Crypto_HSIC_Bernoulli"], higher_is_better=True),
            "suff": paired_stats_full(suff_arr["Crypto_HSIC_Sobol"], suff_arr["Crypto_HSIC_Bernoulli"], higher_is_better=False),
        }
        mc6_res[name] = ds_out
        print(f"  [{name}] 5-seed Fair XAI done in {time.time() - t_ds:.1f}s", flush=True)
        out_path.write_text(json.dumps({"mc6_fair_xai_5seed_sobol": mc6_res, "_raw_p": raw_p}, indent=2))
      if args.part == "1":
          print(f"=== EXP-020B PART 1 SAVED in {time.time() - t0:.1f}s ===", flush=True)
          return

    # 2. Leipzig ECG (39 patients x 15 beats across 5 subject-disjoint folds x 5 mask seeds!)
    t_ecg = time.time()
    df_ecg = pd.read_csv(p1.ECG_CSV)
    wave_cols = [c for c in df_ecg.columns if c not in p1.META_COLS]
    folds5 = p1.make_stratified_subject_folds(df_ecg, n_folds=5)
    S_sobol_e = [gen_sobol_pure(18, 512, sd) for sd in seeds5]
    S_bern_e = [gen_bernoulli(18, 512, sd) for sd in seeds5]
    Z_ks_e = [ks_masks(18, 512, seed=sd, antithetic=True) for sd in seeds5]
    M_ks_e = [ks_matrix(Z) for Z in Z_ks_e]

    pat_comp = {m: {} for m in fair_methods}
    pat_suff = {m: {} for m in fair_methods}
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
        xstd = np.maximum(fd["X_train"].std(axis=0).astype(np.float64), 1e-3)
        pred_fn = lambda X, _p=p_dp: np.atleast_1d(p1.forward_np(_p, np.atleast_2d(X).astype(np.float32), act="silu")[-1]).astype(np.float64)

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

            c_pat = {m: [] for m in fair_methods}
            s_pat = {m: [] for m in fair_methods}
            for bi, idx_b in enumerate(pick):
                x0 = fd["X_test"][idx_b].astype(np.float64)
                c_b = {m: 0.0 for m in fair_methods}
                s_b = {m: 0.0 for m in fair_methods}
                for si, sd in enumerate(seeds5):
                    rng_b = np.random.default_rng(sd * 10000 + int(sid) * 37 + bi)
                    p_sob = pred_fn(S_sobol_e[si] * x0[None, :] + (1.0 - S_sobol_e[si]) * xb[None, :])
                    p_brn = pred_fn(S_bern_e[si] * x0[None, :] + (1.0 - S_bern_e[si]) * xb[None, :])
                    p_ks = pred_fn(Z_ks_e[si] * x0[None, :] + (1.0 - Z_ks_e[si]) * xb[None, :])
                    scs = {
                        "Crypto_HSIC_Sobol": hsic_qff(S_sobol_e[si], p_sob),
                        "Crypto_HSIC_Bernoulli": hsic_qff(S_bern_e[si], p_brn),
                        "Binary_Mask_LIME_Sobol": binary_lime(S_sobol_e[si], p_sob),
                        "KernelSHAP": np.abs(M_ks_e[si] @ p_ks),
                        "Gaussian_LIME": e16.explain_lime_equal_budget(x0, pred_fn, xstd, n_samples=512, rng=rng_b),
                        "Gaussian_HSIC": e16.explain_gaussian_hsic(x0, pred_fn, m=512, rng=rng_b),
                        "Random_Attribution": rng_b.random(18),
                    }
                    for mname, sc in scs.items():
                        c5, s5 = e16.eval_comp_suff(x0, sc, pred_fn, xb, k=5)
                        c_b[mname] += c5
                        s_b[mname] += s5
                for mname in fair_methods:
                    c_pat[mname].append(c_b[mname] / len(seeds5))
                    s_pat[mname].append(s_b[mname] / len(seeds5))
            for mname in fair_methods:
                pat_comp[mname][int(sid)] = float(np.mean(c_pat[mname]))
                pat_suff[mname][int(sid)] = float(np.mean(s_pat[mname]))

    sids = sorted(pat_comp["Crypto_HSIC_Sobol"].keys())
    ecg_out = {"n_eval": len(sids), "n_beats": len(sids) * 15, "n_mask_seeds": 5, "unit": "patients", "methods": {}, "paired_vs_hsic_sobol": {}}
    for mname in fair_methods:
        ca = np.array([pat_comp[mname][s] for s in sids])
        sa = np.array([pat_suff[mname][s] for s in sids])
        cm, cl, ch = bootstrap_ci_1d(ca)
        sm, sl, sh = bootstrap_ci_1d(sa)
        ecg_out["methods"][mname] = {
            "comp_mean": round(cm, 4), "comp_ci95": [round(cl, 4), round(ch, 4)],
            "suff_mean": round(sm, 4), "suff_ci95": [round(sl, 4), round(sh, 4)],
        }
    ca_s = np.array([pat_comp["Crypto_HSIC_Sobol"][s] for s in sids])
    sa_s = np.array([pat_suff["Crypto_HSIC_Sobol"][s] for s in sids])
    for bm in baselines:
        cb = np.array([pat_comp[bm][s] for s in sids])
        sb = np.array([pat_suff[bm][s] for s in sids])
        stc = paired_stats_full(ca_s, cb, higher_is_better=True)
        sts = paired_stats_full(sa_s, sb, higher_is_better=False)
        ecg_out["paired_vs_hsic_sobol"][bm] = {"comp": stc, "suff": sts}
        raw_p["comp"][f"Leipzig ECG__{bm}"] = stc["p_wilcox"]
        raw_p["suff"][f"Leipzig ECG__{bm}"] = sts["p_wilcox"]
    ecg_out["sobol_vs_bernoulli"] = {
        "comp": paired_stats_full(ca_s, np.array([pat_comp["Crypto_HSIC_Bernoulli"][s] for s in sids]), higher_is_better=True),
        "suff": paired_stats_full(sa_s, np.array([pat_suff["Crypto_HSIC_Bernoulli"][s] for s in sids]), higher_is_better=False),
    }
    mc6_res["Leipzig ECG"] = ecg_out
    print(f"  [Leipzig ECG 39 patients] 5-seed Fair XAI done in {time.time() - t_ecg:.1f}s", flush=True)

    holm_20 = {"comp": holm_adjust(raw_p["comp"]), "suff": holm_adjust(raw_p["suff"])}

    # 3. Leak-free Global ROAR (5 mask seeds aggregated on n_val=500 -> 5 retraining seeds on held-out Test)
    print("\n--- PART 2: 5-SEED GLOBAL ROAR (UNIFIED MLP RETRAINING ACROSS ALL 4 DATASETS) ---", flush=True)
    p1_json = json.loads((ROOT / "experiments/exp017_round3_final_audit/ecg18/part1_train_cv_xai.json").read_text())
    cols18 = p1_json["outer_18waveform_features"]
    sp_ecg = p1_json["outer_split"]
    ecg_fd = p1.fit_transform_18(
        df_ecg[df_ecg["subject_id"].isin(sp_ecg["train_subjects"])].reset_index(drop=True),
        df_ecg[df_ecg["subject_id"].isin(sp_ecg["val_subjects"])].reset_index(drop=True),
        df_ecg[df_ecg["subject_id"].isin(sp_ecg["test_subjects"])].reset_index(drop=True),
        cols18,
    )
    roar_methods = ["Crypto_HSIC_Sobol", "Crypto_HSIC_Bernoulli", "KernelSHAP", "Binary_Mask_LIME_Sobol", "Gaussian_LIME"]
    roar_out = {}

    for name, bkey in [("MIMIC-IV", "mimic"), ("Leipzig ECG", "ecg"), ("UCI Adult", "adult"), ("FICO HELOC", "heloc")]:
        t_r = time.time()
        if name == "Leipzig ECG":
            X_tr, y_tr, X_va, y_va, X_te, y_te = ecg_fd["X_train"], ecg_fd["y_train"], ecg_fd["X_val"], ecg_fd["y_val"], ecg_fd["X_test"], ecg_fd["y_test"]
            fnames = cols18
        else:
            ds = all_ds[name]
            X_tr, y_tr, X_va, y_va, X_te, y_te = ds["X_train"], ds["y_train"], ds["X_val"], ds["y_val"], ds["X_test"], ds["y_test"]
            fnames = ds["feature_names"]
        d = X_tr.shape[1]
        std = np.maximum(X_tr.std(axis=0).astype(np.float64), 1e-3)
        pred_fn, base = make_pred_from_bundle(bkey)

        n_val_r = min(500, len(X_va))
        idx_vr, _ = train_test_split(np.arange(len(X_va)), train_size=n_val_r, random_state=42, stratify=y_va)
        X_va_r = X_va[idx_vr].astype(np.float64)

        S_sob_5 = [gen_sobol_pure(d, 512, sd) for sd in seeds5]
        S_brn_5 = [gen_bernoulli(d, 512, sd) for sd in seeds5]
        Z_ks_5 = [ks_masks(d, 512, seed=sd, antithetic=True) for sd in seeds5]
        M_ks_5 = [ks_matrix(Z) for Z in Z_ks_5]

        val_imp = {m: np.zeros(d, dtype=np.float64) for m in roar_methods}
        for i in range(n_val_r):
            x0 = X_va_r[i]
            for si, sd in enumerate(seeds5):
                rng_v = np.random.default_rng(sd * 5000 + i)
                p_sob = pred_fn(S_sob_5[si] * x0[None, :] + (1.0 - S_sob_5[si]) * base[None, :])
                p_brn = pred_fn(S_brn_5[si] * x0[None, :] + (1.0 - S_brn_5[si]) * base[None, :])
                p_ks = pred_fn(Z_ks_5[si] * x0[None, :] + (1.0 - Z_ks_5[si]) * base[None, :])
                val_imp["Crypto_HSIC_Sobol"] += hsic_qff(S_sob_5[si], p_sob)
                val_imp["Crypto_HSIC_Bernoulli"] += hsic_qff(S_brn_5[si], p_brn)
                val_imp["KernelSHAP"] += np.abs(M_ks_5[si] @ p_ks)
                val_imp["Binary_Mask_LIME_Sobol"] += binary_lime(S_sob_5[si], p_sob)
                val_imp["Gaussian_LIME"] += e16.explain_lime_equal_budget(x0, pred_fn, std, n_samples=512, rng=rng_v)

        top5 = {m: [int(j) for j in np.argsort(val_imp[m])[::-1][:5]] for m in roar_methods}

        if len(X_tr) > 20000:
            sub_idx, _ = train_test_split(np.arange(len(X_tr)), train_size=20000, random_state=42, stratify=y_tr)
            X_rtr, y_rtr = X_tr[sub_idx], y_tr[sub_idx]
        else:
            X_rtr, y_rtr = X_tr, y_tr

        hidden = (32, 16) if name == "Leipzig ECG" else (48, 24)
        retrain_seeds = [42, 43, 44, 45, 46]
        base_aucs = []
        for sd in retrain_seeds:
            clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", batch_size=512, max_iter=35, random_state=sd)
            clf.fit(X_rtr, y_rtr)
            base_aucs.append(float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])))

        drops_out, cache = {}, {}
        for m in roar_methods:
            key = tuple(sorted(top5[m]))
            if key not in cache:
                keep = [j for j in range(d) if j not in top5[m]]
                ds5 = []
                for si, sd in enumerate(retrain_seeds):
                    clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", batch_size=512, max_iter=35, random_state=sd)
                    clf.fit(X_rtr[:, keep], y_rtr)
                    ds5.append(base_aucs[si] - float(roc_auc_score(y_te, clf.predict_proba(X_te[:, keep])[:, 1])))
                cache[key] = {"mean": round(float(np.mean(ds5)), 4), "std": round(float(np.std(ds5, ddof=1)), 4)}
            drops_out[m] = cache[key]

        rand_d = []
        rng_r = np.random.default_rng(777)
        for si, sd in enumerate(retrain_seeds):
            rem = list(rng_r.choice(d, size=5, replace=False))
            keep = [j for j in range(d) if j not in rem]
            clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", batch_size=512, max_iter=35, random_state=sd)
            clf.fit(X_rtr[:, keep], y_rtr)
            rand_d.append(base_aucs[si] - float(roc_auc_score(y_te, clf.predict_proba(X_te[:, keep])[:, 1])))
        drops_out["Random_5"] = {"mean": round(float(np.mean(rand_d)), 4), "std": round(float(np.std(rand_d, ddof=1)), 4)}

        roar_out[name] = {
            "n_val_selected": int(n_val_r),
            "n_mask_seeds": 5,
            "retrain_model": f"sklearn.MLPClassifier(hidden={hidden}, relu, max_iter=35, train_n={len(X_rtr)})",
            "top5_names": {m: [fnames[j] for j in idx] for m, idx in top5.items()},
            "drops": drops_out,
        }
        print(f"  [{name}] 5-seed ROAR done in {time.time() - t_r:.1f}s | {drops_out}", flush=True)

    out = {
        "mc6_fair_xai_5seed_sobol": mc6_res,
        "mc6_holm_20tests": holm_20,
        "mc6_global_roar_5seed_sobol": roar_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "exp020b_b2_multiseed_fair_xai_roar.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== EXP-020B SAVED to {out_path} in {out['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
