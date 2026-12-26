#!/usr/bin/env python3
"""
Deterministic parser & LaTeX table formatter for Kaggle EXP-019 K1 & K2 JSON outputs.
Prints exact verification summaries and LaTeX row blocks so zero numbers are manually transcribed.
"""
import json
from pathlib import Path

ROOT = Path("/home/antigravity/hsic-he-research")
EXP19 = ROOT / "experiments/exp019_major_revision"
K1_PATH = EXP19 / "openfhe_k1_results/exp019_k1_baselines_ablation.json"
K2_PATH = EXP19 / "openfhe_k2_results/exp019_k2_scale_flood_deep.json"


def sci_tex(val: float) -> str:
    if val is None:
        return "---"
    if val == 0:
        return "$0$"
    s = f"{val:.2e}"
    mant, exp = s.split("e")
    return f"${mant}{{\\times}}10^{{{int(exp)}}}$"


def fmt_k1():
    if not K1_PATH.exists():
        print("K1 JSON NOT FOUND YET.")
        return
    k1 = json.loads(K1_PATH.read_text())
    print("=" * 80)
    print("EXP-019-K1 SUMMARY")
    print("=" * 80)

    p1 = k1.get("part1_mc2_encrypted_baselines", {})
    print("\n--- PART 1: MC2 Direct Encrypted Baselines (n=20) ---")
    for ds, label in [("mimic", "MIMIC-IV"), ("ecg", "ECG"), ("adult", "Adult"), ("heloc", "HELOC")]:
        print(f"Dataset: {label}")
        for pref, mname in [("hsic_full", "Crypto-HSIC (L=30)"), ("ks_L30", "KS-CKKS (L=30)"), ("ks_L24", "KS-CKKS (L=24)")]:
            r = p1.get(f"{pref}_{ds}")
            if not r:
                continue
            rot = r["rotations"]["total"]
            print(
                f"  {mname:20s} | tot={r['total_s_mean']:.2f} ({r['total_s_median']:.2f}/{r['total_s_p95']:.2f}) "
                f"| score={r['score_s_mean']:.2f} | lvl={r['used_levels']} | rot={rot} "
                f"| ram={r['peak_ram_gb']:.2f} | ct={r['comm_total_mb']:.2f} "
                f"| rho={r['rho_mean']:.3f} (med {r['rho_median']:.3f}) | top5={r['top5_mean_pct']:.1f}% "
                f"| e_ckks={r.get('e_ckks_mean')}"
            )

    p2 = k1.get("part2_mc7_encrypted_ablation", {})
    print("\n--- PART 2: MC7 Encrypted Circuit Ablations (MIMIC-IV, n=10) ---")
    for k, r in p2.items():
        rot = r["rotations"]["total"]
        print(
            f"  {k:28s} | lvl={r['used_levels']}/{r['spec'].get('depth', 30)} | rot={rot} "
            f"| tot={r['total_s_mean']:.2f} (med {r['total_s_median']:.2f}) | score={r['score_s_mean']:.2f} "
            f"| ram={r['peak_ram_gb']:.2f} | rho={r['rho_mean']:.3f} (med {r['rho_median']:.3f}) | top5={r['top5_mean_pct']:.1f}%"
        )

    p3 = k1.get("part3_lite_decoupled_ablation", {})
    print("\n--- PART 3: Lite Decoupled Ablation (MIMIC-IV, n=5) ---")
    for k, r in p3.items():
        rot = r["rotations"]["total"]
        print(
            f"  {k:28s} | lvl={r['used_levels']}/{r['spec'].get('depth', 30)} | rot={rot} "
            f"| tot={r['total_s_mean']:.2f} | score={r['score_s_mean']:.2f} "
            f"| ram={r['peak_ram_gb']:.2f} | rho={r['rho_mean']:.3f} (med {r['rho_median']:.3f}) | top5={r['top5_mean_pct']:.1f}%"
        )

    p4 = k1.get("part4_mc10_scalability_sweep", {})
    print("\n--- PART 4: MC10 Scalability Sweep (MIMIC-IV, n=5) ---")
    for k, r in p4.items():
        rot = r["rotations"]["total"]
        print(
            f"  {k:28s} | tot={r['total_s_mean']:.2f} (med {r['total_s_median']:.2f}) | nn={r['nn_s_mean']:.2f} "
            f"| score={r['score_s_mean']:.2f} | rot={rot} | ram={r['peak_ram_gb']:.2f} "
            f"| rho={r['rho_mean']:.3f} | top5={r['top5_mean_pct']:.1f}%"
        )


def fmt_k2():
    if not K2_PATH.exists():
        print("K2 JSON NOT FOUND YET.")
        return
    k2 = json.loads(K2_PATH.read_text())
    print("\n" + "=" * 80)
    print("EXP-019-K2 SUMMARY")
    print("=" * 80)
    for sec in ["base_n50_all4", "flood_n20", "deep_n20", "deep_flood_n5_appendix"]:
        blk = k2.get(sec, {})
        print(f"\n--- {sec} ---")
        for ds, r in blk.items():
            ks = r.get("key_sizes") or {}
            print(
                f"  {ds:8s} | n={r['spec']['n_queries']:2d} | N={r['ring_dim']} "
                f"| tot={r['total_s_mean']:.2f}±{r['total_s_std']:.2f} (med {r['total_s_median']:.2f}, P95 {r['total_s_p95']:.2f}) "
                f"| off={r['offline_setup_s']:.1f} enc={r['client_enc_s_mean']:.3f} srv={r['server_eval_s_mean']:.2f} dec={r['client_dec_s_mean']:.3f} "
                f"| comm={r['comm_ct_in_mb']:.2f}+{r['comm_ct_out_mb']:.2f}={r['comm_total_mb']:.2f}MB "
                f"| keys={ks} | ram={r['peak_ram_gb']:.2f}GB "
                f"| rho={r['rho_mean']:.3f}±{r['rho_std']:.3f} (med {r['rho_median']:.3f}) | top5={r['top5_mean_pct']:.1f}%"
            )
            if "by_quintile" in r:
                q_str = ", ".join(
                    f"{qk}(p0={qv['p0_mean']:.3f},rho={qv['rho_mean']:.3f},t5={qv['top5_mean_pct']:.0f}%)"
                    for qk, qv in r["by_quintile"].items()
                )
                print(f"    Quintiles: {q_str}")


if __name__ == "__main__":
    fmt_k1()
    fmt_k2()
