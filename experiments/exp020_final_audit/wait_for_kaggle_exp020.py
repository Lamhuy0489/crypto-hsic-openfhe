#!/usr/bin/env python3
"""Safely polls Kaggle for EXP-020 K1a, K1b, K2a, K2b and auto-downloads outputs upon completion."""
import argparse
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/antigravity/hsic-he-research")
KAGGLE = str(ROOT / ".venv/bin/kaggle")
EXP20 = ROOT / "experiments/exp020_final_audit"

KERNELS = [
    ("K1a", "lamhuy8904/crypto-hsic-exp-020-k1a-pure-sobol-mc2-baselines", EXP20 / "openfhe_k1a_results", "exp020_k1a_mc2_baselines.json"),
    ("K1b", "lamhuy8904/crypto-hsic-exp-020-k1b-pure-sobol-ablation-scale", EXP20 / "openfhe_k1b_results", "exp020_k1b_ablation_scale.json"),
    ("K2a", "lamhuy8904/crypto-hsic-exp-020-k2a-pure-sobol-base-n50", EXP20 / "openfhe_k2a_results", "exp020_k2a_base50.json"),
    ("K2b", "lamhuy8904/crypto-hsic-exp-020-k2b-pure-sobol-flood-deep", EXP20 / "openfhe_k2b_results", "exp020_k2b_flood_deep.json"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=int, default=520)
    ap.add_argument("--interval", type=int, default=160)
    args = ap.parse_args()

    for _, _, d, _ in KERNELS:
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    while True:
        all_done = True
        newly = []
        for label, slug, out_dir, exp_json in KERNELS:
            if (out_dir / exp_json).exists():
                print(f"[{label}] ALREADY_DOWNLOADED ({exp_json})", flush=True)
                continue
            r = subprocess.run([KAGGLE, "kernels", "status", slug], capture_output=True, text=True)
            txt = (r.stdout + " " + r.stderr).strip().replace("\n", " | ")
            print(f"[{time.time() - t0:5.0f}s] [{label}] {txt}", flush=True)
            up = txt.upper()
            if "COMPLETE" in up or "ERROR" in up or "CANCEL" in up:
                subprocess.run([KAGGLE, "kernels", "output", slug, "-p", str(out_dir)], check=False)
                print(f"  -> Downloaded {label} to {out_dir}", flush=True)
                newly.append((label, "ERROR" if "ERROR" in up else "COMPLETE"))
            else:
                all_done = False

        if all_done:
            print("STATUS: ALL_DONE", flush=True)
            return
        if newly:
            print(f"STATUS: NEWLY_FINISHED {newly}", flush=True)
            return
        if time.time() - t0 + args.interval > args.max_seconds:
            rem = max(0, int(args.max_seconds - (time.time() - t0)))
            if rem > 5:
                time.sleep(rem)
            print("STATUS: STILL_RUNNING", flush=True)
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
