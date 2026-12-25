"""
scripts/generate_figures_and_fcd.py
===================================
Fast runner that:
1. Generates the 6 300-dpi matplotlib figures in docs/figures/ using
   compute_standard_metrics.try_generate_figures().
2. Computes FCD (if fcd_torch works with installed deps and ChemNet weights)
   for VAE v3 final, v1_collapsed (SELFIES-LM), and STONED-style (3 seeds),
   and updates scripts/results_v2/standard_metrics.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import compute_standard_metrics as csm  # noqa: E402

DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"
RES_DIR = ROOT / "scripts" / "results_v2"
STD_JSON = RES_DIR / "standard_metrics.json"
SEEDS = [0, 1, 2]


def canonical_valid(smiles_list):
    out = []
    for s in smiles_list:
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is not None and m.GetNumAtoms() > 0:
            out.append(Chem.MolToSmiles(m, canonical=True))
    return out


def compute_all_fcd(gen_train_smiles, v3_lists, v1_lists, st_lists):
    try:
        from fcd_torch import FCD
    except Exception as e:
        return None, f"fcd_torch import failed: {e}"

    try:
        fcd = FCD(device="cpu", n_jobs=1)
        ref_canon = canonical_valid(gen_train_smiles)
        pref = fcd.precalc(ref_canon)
    except Exception as e:
        return None, f"fcd_torch initialization/precalc failed: {e}"

    def filter_for_fcd(smiles_list):
        from fcd_torch.utils import SmilesDataset
        kept = []
        dropped = 0
        ds = SmilesDataset(smiles_list)
        for i, s in enumerate(smiles_list):
            try:
                _ = ds[i]
                kept.append(s)
            except Exception:
                dropped += 1
        return kept, dropped

    def run_group(name, lists):
        vals = []
        dropped_counts = []
        for i, smis in enumerate(lists):
            c = canonical_valid(smis)
            c_ok, n_drop = filter_for_fcd(c)
            dropped_counts.append(n_drop)
            score = float(fcd(gen=c_ok, pref=pref))
            vals.append(round(score, 4))
            print(f"  [FCD {name} seed {i}] {score:.4f} (dropped {n_drop} untokenizable)", flush=True)
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
            "per_seed": vals,
            "dropped_untokenizable_per_seed": dropped_counts,
        }

    return {
        "vae_v3_final": run_group("VAE v3", v3_lists),
        "selfies_lm_v1_collapsed": run_group("v1_collapsed", v1_lists),
        "stoned_style_baseline": run_group("STONED-style", st_lists),
    }, None


def main() -> None:
    t0 = time.time()
    fp_gen = GetMorganGenerator(radius=2, fpSize=2048)

    gen_df = pd.read_csv(DATA_DIR / "generator_smiles.csv")
    gen_train_smiles = gen_df[gen_df["split"] == "train"]["smiles"].tolist()

    v3_lists = [
        pd.read_csv(RES_DIR / f"generated_v3_seed{sd}.csv")["smiles"].fillna("").tolist()
        for sd in SEEDS
    ]
    v1_lists = [
        pd.read_csv(RES_DIR / "v1_collapsed" / f"generated_seed{sd}.csv")["smiles"].fillna("").tolist()
        for sd in SEEDS
    ]
    st_lists = [csm.stoned_mutate_selfies(gen_train_smiles, 10_000, seed=sd) for sd in SEEDS]

    if "--fcd-only" in sys.argv:
        existing = json.loads(STD_JSON.read_text(encoding="utf-8"))
        figs = existing.get("figures_generated", [])
        if not figs:
            figs = [f"docs/figures/{p.name}" for p in sorted((ROOT / "docs" / "figures").glob("*.png"))]
        print(f"[--fcd-only] Reusing {len(figs)} existing figures.", flush=True)
    else:
        print("Generating 6 300-dpi figures into docs/figures/...", flush=True)
        figs = csm.try_generate_figures(gen_train_smiles, v3_lists[0], st_lists[0], fp_gen)
        print(f"Generated {len(figs)} figures: {figs}", flush=True)

    print("Attempting FCD computation (fcd_torch)...", flush=True)
    fcd_res, fcd_err = compute_all_fcd(gen_train_smiles, v3_lists, v1_lists, st_lists)

    data = json.loads(STD_JSON.read_text(encoding="utf-8"))
    data["figures_generated"] = figs

    if fcd_res is not None:
        data["note"] = (
            "Computed on unique valid molecules from actual generated CSVs "
            "(or regenerated STONED-style with identical seeds 0-2). "
            "FCD computed against generator_smiles.csv train split via fcd_torch."
        )
        for key, res in fcd_res.items():
            data["models"][key]["summary_mean_std"]["fcd"] = {
                "mean": res["mean"],
                "std": res["std"],
                "dropped_untokenizable_per_seed": res["dropped_untokenizable_per_seed"],
            }
            for i, val in enumerate(res["per_seed"]):
                data["models"][key]["per_seed"][i]["fcd"] = val
                data["models"][key]["per_seed"][i]["fcd_dropped_untokenizable"] = res["dropped_untokenizable_per_seed"][i]
        print(f"FCD succeeded: {fcd_res}", flush=True)
    else:
        print(f"[INFO] FCD not computed: {fcd_err}", flush=True)
        data["fcd_status"] = f"not computed ({fcd_err})"

    STD_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Updated {STD_JSON} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
