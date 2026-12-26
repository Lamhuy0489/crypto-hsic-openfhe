#!/usr/bin/env python3
"""Polls Kaggle for EXP-019 K1 and K2 safely within the VM command timeout and auto-downloads outputs."""
import argparse
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/antigravity/hsic-he-research")
KAGGLE = str(ROOT / ".venv/bin/kaggle")
OUT_K1 = ROOT / "experiments/exp019_major_revision/openfhe_k1_results"
OUT_K2 = ROOT / "experiments/exp019_major_revision/openfhe_k2_results"
OUT_K1.mkdir(parents=True, exist_ok=True)
OUT_K2.mkdir(parents=True, exist_ok=True)

KERNELS = [
    ("K1", "lamhuy8904/crypto-hsic-exp019-k1-baselines-ablation", OUT_K1, "exp019_k1_baselines_ablation.json"),
    ("K2", "lamhuy8904/crypto-hsic-exp019-k2-scale-flood-deep", OUT_K2, "exp019_k2_scale_flood_deep.json"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=int, default=480)
    ap.add_argument("--interval", type=int, default=120)
    args = ap.parse_args()

    t0 = time.time()
    while True:
        all_done = True
        newly_finished = []
        for label, slug, out_dir, expected_json in KERNELS:
            if (out_dir / expected_json).exists():
                print(f"[{label}] ALREADY_DOWNLOADED ({expected_json})", flush=True)
                continue
            r = subprocess.run([KAGGLE, "kernels", "status", slug], capture_output=True, text=True)
            txt = (r.stdout + " " + r.stderr).strip().replace("\n", " | ")
            elapsed = time.time() - t0
            print(f"[{elapsed:5.0f}s] [{label}] {txt}", flush=True)
            up = txt.upper()
            if "COMPLETE" in up or "ERROR" in up or "CANCEL" in up:
                subprocess.run([KAGGLE, "kernels", "output", slug, "-p", str(out_dir)], check=False)
                print(f"  -> Downloaded {label} outputs to {out_dir}", flush=True)
                newly_finished.append((label, up))
            else:
                all_done = False

        if all_done:
            print("STATUS: ALL_DONE", flush=True)
            return
        if newly_finished:
            print(f"STATUS: NEWLY_FINISHED {newly_finished}", flush=True)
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
