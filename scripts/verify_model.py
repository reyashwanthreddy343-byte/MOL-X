"""
scripts/verify_model.py
=======================
Quick environment and artifact verification script (replaces broken
legacy diffusion_simulator import).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check(label: str, ok: bool, detail: str = "") -> None:
    icon = "OK" if ok else "MISSING"
    print(f"[{icon:<7}] {label}{(': ' + detail) if detail else ''}")


def main() -> None:
    print("=" * 60)
    print("MOL-X Environment & v2/v3 Artifact Verification")
    print("=" * 60)

    for pkg in ("torch", "rdkit", "sklearn", "scipy", "pandas", "numpy", "selfies", "meeko"):
        try:
            m = __import__(pkg)
            check(f"package {pkg}", True, getattr(m, "__version__", "installed"))
        except ImportError:
            check(f"package {pkg}", False, "not installed")

    artifacts = [
        ROOT / "backend" / "app" / "data" / "processed_v2" / "split_report.json",
        ROOT / "backend" / "app" / "data" / "receptors" / "receptors_config.json",
        ROOT / "tools" / "vina" / "vina.exe",
        ROOT / "scripts" / "results_v2" / "redocking.json",
        ROOT / "scripts" / "results_v2" / "scorer.json",
        ROOT / "scripts" / "results_v2" / "generator_v3.json",
        ROOT / "scripts" / "results_v2" / "vae_v3_seed0.pt",
    ]
    for p in artifacts:
        check(str(p.relative_to(ROOT).as_posix()), p.exists())

    sr = ROOT / "backend" / "app" / "data" / "processed_v2" / "split_report.json"
    if sr.exists():
        rep = json.loads(sr.read_text(encoding="utf-8"))
        check("processed_v2 leakage check passed", bool(rep["leakage_check"]["passed"]))

    sys.exit(0)


if __name__ == "__main__":
    main()
