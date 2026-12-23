#!/usr/bin/env python3
"""Idempotently wait for K1, K2, K3 Kaggle OpenFHE kernels and download outputs as each finishes."""
import os
import subprocess
import time
from pathlib import Path

os.environ["KAGGLE_CONFIG_DIR"] = "/home/antigravity/upload"
KCLI = "/home/antigravity/heart + HSIC/.venv/bin/kaggle"
OUT_BASE = Path("/home/antigravity/hsic-he-research/experiments/exp016_round2_clean_datasets/openfhe_a5_results")
OUT_BASE.mkdir(parents=True, exist_ok=True)

KERNELS = {
    "k1": ("lamhuy8904/crypto-hsic-exp016k1-base-lite-clinical", "exp016k1_ecg_done.json"),
    "k2": ("lamhuy8904/crypto-hsic-exp016k2-base-lite-tabular", "exp016k2_base_lite_tabular.json"),
    "k3": ("lamhuy8904/crypto-hsic-exp016k3-flood-deep", "exp016k3_flood_deep.json"),
}


def get_status(slug):
    p = subprocess.run([KCLI, "kernels", "status", slug], capture_output=True, text=True)
    txt = (p.stdout + p.stderr).strip()
    for line in reversed(txt.splitlines()):
        if "status" in line.lower():
            return line
    return txt


done = {}
for tag, (slug, jname) in KERNELS.items():
    if (OUT_BASE / tag / jname).exists():
        done[tag] = "ALREADY_DOWNLOADED"
        print(f"[init] {tag}: already downloaded ({jname})", flush=True)

t0 = time.time()
while len(done) < len(KERNELS):
    for tag, (slug, jname) in KERNELS.items():
        if tag in done:
            continue
        st = get_status(slug)
        print(f"[{(time.time()-t0)/60:.1f}m] {tag}: {st}", flush=True)
        if "COMPLETE" in st or "ERROR" in st or "CANCEL" in st:
            done[tag] = st
            d_dir = OUT_BASE / tag
            d_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run([KCLI, "kernels", "output", slug, "-p", str(d_dir)], check=False)
            files = [f.name for f in d_dir.glob("*")]
            print(f"  -> downloaded {tag}: files={files}", flush=True)
    if len(done) < len(KERNELS):
        time.sleep(90)

print("\n=== ALL 3 KAGGLE KERNELS FINISHED ===", flush=True)
for tag, st in done.items():
    files = [f.name for f in (OUT_BASE / tag).glob("*")]
    print(f"  {tag}: {st} | files={files}", flush=True)
