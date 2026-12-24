#!/usr/bin/env python3
"""Idempotent watcher for EXP-017 single-machine Kaggle OpenFHE kernel."""
import os
import subprocess
import time
from pathlib import Path

KCLI = "/home/antigravity/heart + HSIC/.venv/bin/kaggle"
SLUG = "lamhuy8904/crypto-hsic-exp017-single-machine"
OUT_DIR = Path("/home/antigravity/hsic-he-research/experiments/exp017_round3_final_audit/openfhe_single_machine")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ENV = {**os.environ, "KAGGLE_CONFIG_DIR": "/home/antigravity/upload"}

t0 = time.time()
while True:
    st = subprocess.run([KCLI, "kernels", "status", SLUG], env=ENV, capture_output=True, text=True).stdout.strip()
    print(f"[{int(time.time()-t0):4d}s] {st}", flush=True)
    if "COMPLETE" in st:
        subprocess.run([KCLI, "kernels", "output", SLUG, "-p", str(OUT_DIR)], env=ENV, check=True)
        print("DOWNLOADED OUTPUT TO", OUT_DIR, flush=True)
        break
    if "ERROR" in st or "CANCEL" in st:
        subprocess.run([KCLI, "kernels", "output", SLUG, "-p", str(OUT_DIR)], env=ENV)
        raise SystemExit(f"Kernel failed: {st}")
    time.sleep(60)
