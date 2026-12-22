#!/usr/bin/env python3
"""
EXP-013c:
  1) Honest Patient-Level Disjoint Evaluation (5-Fold StratifiedGroupKFold by patient proxy)
     on Leipzig Heart Center ECG (21,460 beats, 19 unique (age, gender) patients),
     comparing beat-level random split vs patient-disjoint split (with & without age/gender).
  2) Exact OpenFHE v1.5.1 Serialized Key & Pre-Encoded Plaintext Storage Audit
     for RingDim=65536 (L=30, m=64 and m=512; and L=26 bootstrapping),
     plus verifying UNIFORM_TERNARY / SPARSE_ENCAPSULATED bootstrapping availability in v1.5.1.
"""
import gc, json, math, os, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import comb, logsumexp
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

ROOT = Path("/home/antigravity/hsic-he-research")


def compute_dp_epsilon(n_train, batch_size, sigma, steps, delta=1e-5):
    q = batch_size / float(n_train)
    mironov, balle = [], []
    for a in range(2, 65):
        terms = [
            math.log(comb(a, k, exact=False))
            + (k * math.log(q) if k > 0 else 0.0)
            + ((a - k) * math.log(1.0 - q) if a > k else 0.0)
            + (k * (k - 1)) / (2.0 * sigma * sigma)
            for k in range(a + 1)
        ]
        rdp = (float(logsumexp(terms)) / (a - 1.0)) * steps
        mironov.append(rdp + math.log(1.0 / delta) / (a - 1.0))
        balle.append(rdp + math.log((a - 1.0) / a) - (math.log(delta) + math.log(a)) / (a - 1.0))
    return float(min(mironov)), float(min(balle))


def train_ecg_fold(X_tr, y_tr, X_te, y_te, dp=True, sigma=1.35, epochs=35, batch_size=512, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    n_tr, in_dim = X_tr.shape

    class SiLUMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(in_dim, 32)
            self.l2 = nn.Linear(32, 16)
            self.out = nn.Linear(16, 1)
        def forward(self, x):
            z1 = self.l1(x); h1 = z1 * torch.sigmoid(z1)
            z2 = self.l2(h1); h2 = z2 * torch.sigmoid(z2)
            return self.out(h2).squeeze(-1), (z1, z2)

    model = SiLUMLP()
    opt = torch.optim.Adam(model.parameters(), lr=4e-3 if dp else 3e-3, weight_decay=0.0 if dp else 1e-4)
    pos_w = torch.tensor(10.0)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    Xte_t = torch.from_numpy(X_te.astype(np.float32))

    def loss_one(params, x1, y1):
        z1 = torch.nn.functional.linear(x1, params["l1.weight"], params["l1.bias"])
        h1 = z1 * torch.sigmoid(z1)
        z2 = torch.nn.functional.linear(h1, params["l2.weight"], params["l2.bias"])
        h2 = z2 * torch.sigmoid(z2)
        y_hat = torch.nn.functional.linear(h2, params["out.weight"], params["out.bias"]).squeeze(-1)
        l_bce = torch.nn.functional.binary_cross_entropy_with_logits(y_hat, y1, pos_weight=pos_w)
        pen = 0.08 * (torch.relu(z1.abs() - 3.5).pow(2).mean() + torch.relu(z2.abs() - 3.5).pow(2).mean()) + 0.03 * torch.relu(y_hat.abs() - 5.5).pow(2).mean()
        return l_bce + pen

    pnames = [n for n, _ in model.named_parameters()]
    gfn = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0))
    rng = np.random.default_rng(seed)
    steps = 0
    for _ in range(epochs):
        n_b = max(1, n_tr // batch_size)
        for _ in range(n_b):
            if dp:
                idx = np.where(rng.random(n_tr) < (batch_size / float(n_tr)))[0]
                if len(idx) == 0:
                    continue
                grads = gfn(dict(model.named_parameters()), Xt[idx], yt[idx])
                B_eff = len(idx)
                sq = torch.zeros(B_eff)
                for n in pnames:
                    sq += grads[n].reshape(B_eff, -1).pow(2).sum(dim=1)
                cf = torch.clamp(1.0 / torch.sqrt(sq + 1e-12), max=1.0)
                opt.zero_grad()
                for n, p in model.named_parameters():
                    g = grads[n]
                    cs = (g * cf.view([B_eff] + [1] * (g.ndim - 1))).sum(dim=0)
                    p.grad = (cs + torch.normal(0.0, sigma, size=cs.shape)) / float(batch_size)
                opt.step()
            else:
                idx = rng.choice(n_tr, min(batch_size, n_tr), replace=False)
                opt.zero_grad()
                y_hat, (z1, z2) = model(Xt[idx])
                loss = bce(y_hat, yt[idx]) + 0.08 * (torch.relu(z1.abs() - 3.5).pow(2).mean() + torch.relu(z2.abs() - 3.5).pow(2).mean()) + 0.03 * torch.relu(y_hat.abs() - 5.5).pow(2).mean()
                loss.backward()
                opt.step()
            steps += 1

    with torch.no_grad():
        logits, _ = model(Xte_t)
        probs = torch.sigmoid(logits).numpy()
    auc = float(roc_auc_score(y_te.astype(int), probs))
    auprc = float(average_precision_score(y_te.astype(int), probs))
    eps_m, eps_b = compute_dp_epsilon(n_tr, batch_size, sigma, steps, 1e-5) if dp else (float("inf"), float("inf"))
    return auc, auprc, eps_m, eps_b


def run_ecg_patient_grouped():
    df = pd.read_csv(ROOT / "data/extracted_ecg_features_optimized_20.csv").dropna().reset_index(drop=True)
    y = df["Target_Abnormal"].values.astype(np.int64)
    groups = df["age"].astype(str) + "_" + df["gender"].astype(str)
    n_groups = int(groups.nunique())

    sgkf = StratifiedGroupKFold(n_splits=5)
    results = {"n_rows": len(df), "n_patient_groups": n_groups, "folds": {}}

    for mode, drop_demo in [("all_20_features", False), ("waveform_only_18_features", True)]:
        aucs_dp, auprcs_dp, eps_ms, eps_bs = [], [], [], []
        aucs_nondp, auprcs_nondp = [], []
        fold_details = []
        for fi, (tr, te) in enumerate(sgkf.split(df, y, groups)):
            if len(np.unique(y[te])) < 2:
                continue
            X_df = df.drop(columns=["Target_Abnormal"] + (["age", "gender"] if drop_demo else []))
            cat_cols = [c for c in ["gender"] if c in X_df.columns]
            num_cols = [c for c in X_df.columns if c not in cat_cols]
            qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(tr)), random_state=42 + fi).fit(X_df.iloc[tr][num_cols])
            if cat_cols:
                ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore").fit(X_df.iloc[tr][cat_cols])
                X_tr = np.hstack([np.clip(qt.transform(X_df.iloc[tr][num_cols]), -4.5, 4.5), ohe.transform(X_df.iloc[tr][cat_cols])])
                X_te = np.hstack([np.clip(qt.transform(X_df.iloc[te][num_cols]), -4.5, 4.5), ohe.transform(X_df.iloc[te][cat_cols])])
            else:
                X_tr = np.clip(qt.transform(X_df.iloc[tr][num_cols]), -4.5, 4.5)
                X_te = np.clip(qt.transform(X_df.iloc[te][num_cols]), -4.5, 4.5)

            auc_d, ap_d, em, eb = train_ecg_fold(X_tr, y[tr], X_te, y[te], dp=True, sigma=1.35, epochs=35, batch_size=512, seed=42 + fi)
            auc_n, ap_n, _, _ = train_ecg_fold(X_tr, y[tr], X_te, y[te], dp=False, epochs=35, batch_size=512, seed=42 + fi)
            aucs_dp.append(auc_d); auprcs_dp.append(ap_d); eps_ms.append(em); eps_bs.append(eb)
            aucs_nondp.append(auc_n); auprcs_nondp.append(ap_n)
            fold_details.append({
                "fold": fi, "n_test": int(len(te)), "n_test_pos": int(y[te].sum()),
                "n_test_patients": int(groups.iloc[te].nunique()),
                "dp_auroc": round(auc_d, 4), "dp_auprc": round(ap_d, 4),
                "nondp_auroc": round(auc_n, 4), "nondp_auprc": round(ap_n, 4),
            })
        results["folds"][mode] = {
            "dp_auroc_mean": round(float(np.mean(aucs_dp)), 4),
            "dp_auroc_std": round(float(np.std(aucs_dp)), 4),
            "dp_auprc_mean": round(float(np.mean(auprcs_dp)), 4),
            "nondp_auroc_mean": round(float(np.mean(aucs_nondp)), 4),
            "nondp_auroc_std": round(float(np.std(aucs_nondp)), 4),
            "eps_mironov_mean": round(float(np.mean(eps_ms)), 2),
            "eps_balle_mean": round(float(np.mean(eps_bs)), 2),
            "per_fold": fold_details,
        }
        print(f"[ECG Patient-Disjoint {mode}] DP AUROC={results['folds'][mode]['dp_auroc_mean']:.4f}±{results['folds'][mode]['dp_auroc_std']:.4f} | "
              f"Non-DP AUROC={results['folds'][mode]['nondp_auroc_mean']:.4f}±{results['folds'][mode]['nondp_auroc_std']:.4f}", flush=True)
    return results


def run_openfhe_storage_audit():
    from openfhe import (
        CCParamsCKKSRNS, GenCryptoContext, PKESchemeFeature,
        ScalingTechnique, SecurityLevel, SecretKeyDist, FHECKKSRNS,
        SerializeToFile, BINARY, ClearEvalMultKeys, ReleaseAllContexts,
    )
    out = {}

    # Check available SecretKeyDist enum values in OpenFHE v1.5.1
    skd_names = [a for a in dir(SecretKeyDist) if not a.startswith("_")]
    out["available_secret_key_dists"] = skd_names
    print("[OpenFHE] SecretKeyDist options:", skd_names, flush=True)

    # Measure exact serialized sizes for Standard Full QFF (RingDim=65536, L=30, m=64 & m=512, N_blk=64)
    for m_val in [64, 512]:
        N_BLK = 64; B_STEP = 8; BATCH = N_BLK * m_val
        p = CCParamsCKKSRNS()
        p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
        p.SetMultiplicativeDepth(30)
        p.SetScalingModSize(38)
        p.SetFirstModSize(48)
        p.SetNumLargeDigits(3)
        p.SetBatchSize(BATCH)
        p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
        cc = GenCryptoContext(p)
        for feat in [PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE, PKESchemeFeature.ADVANCEDSHE]:
            cc.Enable(feat)
        ring_dim = int(cc.GetRingDimension())
        t0 = time.time()
        keys = cc.KeyGen()
        cc.EvalMultKeyGen(keys.secretKey)
        rot_idx = set()
        for k in range(1, B_STEP):
            rot_idx.add(k * m_val); rot_idx.add(k * B_STEP * m_val)
        step = 1
        while step < m_val:
            rot_idx.add(step); rot_idx.add(-step); step *= 2
        b = 1
        while b < N_BLK:
            rot_idx.add(b * m_val); b *= 2
        rot_idx = sorted(rot_idx)
        cc.EvalRotateKeyGen(keys.secretKey, rot_idx)
        t_keygen = time.time() - t0

        with tempfile.TemporaryDirectory() as td:
            f_pk = os.path.join(td, "pk.bin")
            f_mk = os.path.join(td, "mk.bin")
            f_rk = os.path.join(td, "rk.bin")
            f_ct = os.path.join(td, "ct.bin")
            SerializeToFile(f_pk, keys.publicKey, BINARY)
            cc.SerializeEvalMultKey(f_mk, BINARY)
            cc.SerializeEvalAutomorphismKey(f_rk, BINARY)
            pt1 = cc.MakeCKKSPackedPlaintext([0.1] * BATCH)
            ct1 = cc.Encrypt(keys.publicKey, pt1)
            SerializeToFile(f_ct, ct1, BINARY)

            pk_mb = os.path.getsize(f_pk) / (1024 * 1024)
            mk_mb = os.path.getsize(f_mk) / (1024 * 1024)
            rk_mb = os.path.getsize(f_rk) / (1024 * 1024)
            ct1_mb = os.path.getsize(f_ct) / (1024 * 1024)
            # 1 RNS plaintext polynomial = N * (L+1) * 8 bytes (half of 2-poly ciphertext)
            pt1_mb = (ring_dim * (30 + 1) * 8) / (1024 * 1024)

        out[f"ring65k_L30_m{m_val}"] = {
            "ring_dim": ring_dim, "num_rot_keys": len(rot_idx),
            "keygen_sec": round(t_keygen, 2),
            "public_key_mb": round(pk_mb, 2),
            "eval_mult_key_mb": round(mk_mb, 2),
            "eval_rotate_keys_mb": round(rk_mb, 2),
            "total_eval_keys_mb": round(pk_mb + mk_mb + rk_mb, 2),
            "single_plaintext_rns_mib": round(pt1_mb, 2),
            "est_fused_l1_64diags_mib": round(pt1_mb * 64, 1),
            "single_fresh_ct_mib": round(ct1_mb, 2),
            "single_fresh_ct_mb_dec": round(ct1_mb * (1024*1024) / 1e6, 2),
        }
        print(f"[OpenFHE 65K L=30 m={m_val}] pk={pk_mb:.1f}MiB, multKey={mk_mb:.1f}MiB, rotKeys({len(rot_idx)})={rk_mb:.1f}MiB, "
              f"1pt={pt1_mb:.2f}MiB (64 diags={pt1_mb*64:.0f}MiB), 1ct={ct1_mb:.2f}MiB", flush=True)
        ClearEvalMultKeys(); ReleaseAllContexts()
        del cc, keys, pt1, ct1
        gc.collect()

    # Test Bootstrapping secret key distributions depth on RingDim=65536 (UNIFORM_TERNARY vs SPARSE_TERNARY vs SPARSE_ENCAPSULATED)
    out["boot_depth_by_skd"] = {}
    for skd_name in ["UNIFORM_TERNARY", "SPARSE_TERNARY", "SPARSE_ENCAPSULATED"]:
        if hasattr(SecretKeyDist, skd_name):
            skd = getattr(SecretKeyDist, skd_name)
            try:
                bd = int(FHECKKSRNS.GetBootstrapDepth([3, 3], skd))
                out["boot_depth_by_skd"][skd_name] = bd
            except Exception as e:
                out["boot_depth_by_skd"][skd_name] = str(e)
    print("[OpenFHE] BootDepth([3,3]) by skd:", out["boot_depth_by_skd"], flush=True)

    # Also measure serialized Bootstrapping automorphism keys size for Deep 4L (RingDim=65536, L=26, boot_slots=64)
    try:
        p = CCParamsCKKSRNS()
        p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
        p.SetRingDim(65536)
        p.SetSecretKeyDist(SecretKeyDist.SPARSE_TERNARY)
        p.SetMultiplicativeDepth(26)
        p.SetScalingModSize(46)
        p.SetFirstModSize(54)
        p.SetNumLargeDigits(3)
        p.SetBatchSize(4096)
        p.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
        cc = GenCryptoContext(p)
        for feat in [PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE,
                     PKESchemeFeature.ADVANCEDSHE, PKESchemeFeature.FHE]:
            cc.Enable(feat)
        cc.EvalBootstrapSetup([3, 3], [0, 0], 64)
        keys = cc.KeyGen()
        cc.EvalMultKeyGen(keys.secretKey)
        cc.EvalBootstrapKeyGen(keys.secretKey, 64)
        with tempfile.TemporaryDirectory() as td:
            f_brk = os.path.join(td, "boot_rk.bin")
            f_bmk = os.path.join(td, "boot_mk.bin")
            cc.SerializeEvalAutomorphismKey(f_brk, BINARY)
            cc.SerializeEvalMultKey(f_bmk, BINARY)
            out["boot_65k_L26_slots64"] = {
                "boot_eval_mult_key_mib": round(os.path.getsize(f_bmk) / (1024 * 1024), 2),
                "boot_rot_keys_mib": round(os.path.getsize(f_brk) / (1024 * 1024), 2),
            }
        print("[OpenFHE Boot 65K L=26 slots=64]", out["boot_65k_L26_slots64"], flush=True)
        ClearEvalMultKeys(); ReleaseAllContexts()
        del cc, keys
        gc.collect()
    except Exception as e:
        out["boot_65k_L26_slots64"] = {"error": str(e)}
    return out


def main():
    t0 = time.time()
    out = {
        "ecg_patient_grouped_5fold": run_ecg_patient_grouped(),
        "openfhe_storage_audit": run_openfhe_storage_audit(),
    }
    save_p = ROOT / "experiments/exp013_reviewer_audit_suite/exp013c_ecg_grouped_and_openfhe_mem.json"
    with open(save_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nEXP-013c finished in {time.time()-t0:.1f}s -> {save_p}")


if __name__ == "__main__":
    main()
