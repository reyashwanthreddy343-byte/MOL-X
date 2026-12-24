"""
scripts/run_all.py
==================
End-to-end reproducible pipeline runner (fixed seeds, saves to scripts/results_v2/).

Order:
  1. scripts/preprocess_pdbbind_v2.py
  2. scripts/prepare_receptors.py
  3. scripts/train_scorer_v2.py
  4. scripts/train_vae_v3.py
  5. scripts/evaluate_baselines.py
  6. scripts/interpolation_benchmark.py
  7. scripts/statistical_analysis.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    "scripts/preprocess_pdbbind_v2.py",
    "scripts/prepare_receptors.py",
    "scripts/train_scorer_v2.py",
    "scripts/train_vae_v3.py",
    "scripts/evaluate_baselines.py",
    "scripts/interpolation_benchmark.py",
    "scripts/statistical_analysis.py",
]


def main() -> None:
    t0 = time.time()
    for step in STEPS:
        script_path = ROOT / step
        print(f"\n{'=' * 70}\nRUNNING: {step}\n{'=' * 70}", flush=True)
        res = subprocess.run([sys.executable, "-u", str(script_path)], cwd=str(ROOT))
        if res.returncode != 0:
            print(f"[FAILED] {step} exited with code {res.returncode}", flush=True)
            sys.exit(res.returncode)
    print(f"\nAll {len(STEPS)} pipeline steps completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
