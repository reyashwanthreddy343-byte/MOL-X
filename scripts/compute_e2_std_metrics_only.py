"""Fast runner: computes standard_metrics.json + FCD on already-saved E2 standardized CSVs."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.ensemble import RandomForestRegressor

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import compute_standard_metrics as csm  # noqa: E402
import train_scorer_v2 as ts2  # noqa: E402

DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v3_std"
OUT_DIR = ROOT / "scripts" / "results_v3" / "standardized"
SEEDS = [0, 1, 2]


def main() -> None:
    t0 = time.time()
    fp_gen = GetMorganGenerator(radius=2, fpSize=2048)
    pains_cat, brenk_cat = csm.build_filter_catalogs()
    gen_df = pd.read_csv(DATA_DIR / "generator_smiles.csv")
    gen_train_smiles = gen_df[gen_df["split"] == "train"]["smiles"].tolist()
    train_fps = [fp_gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in gen_train_smiles if Chem.MolFromSmiles(s) is not None]

    sc_json = json.loads((OUT_DIR / "scorer.json").read_text(encoding="utf-8"))
    rf_params = sc_json["models"]["random_forest"]["selected_params"]
    sc_train = pd.read_csv(DATA_DIR / "train.csv")
    X_sc = ts2.featurize_smiles(sc_train["smiles"].tolist())
    y_sc = sc_train["pAff"].to_numpy(dtype=np.float32)
    rf_model = RandomForestRegressor(random_state=42, n_jobs=-1, **rf_params)
    rf_model.fit(X_sc, y_sc)

    v3_runs, st_runs = [], []
    v3_lists, st_lists = [], []
    for sd in SEEDS:
        smis = pd.read_csv(OUT_DIR / f"generated_v3_seed{sd}.csv")["smiles"].fillna("").tolist()
        v3_lists.append(smis)
        r = csm.compute_metrics_for_smiles(smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, sd)
        v3_runs.append(r)
        print(f"  [std VAE seed {sd}] Lip={r['pass_rates']['lipinski_ro5']:.3f} Veb={r['pass_rates']['veber']:.3f} PAINS={r['pass_rates']['pains_abc_clean']:.3f} Brenk={r['pass_rates']['brenk_clean']:.3f} SNN={r['snn_mean_max_tanimoto_to_train']:.3f}", flush=True)

        st_smis = csm.stoned_mutate_selfies(gen_train_smiles, 10_000, seed=sd)
        st_lists.append(st_smis)
        rs = csm.compute_metrics_for_smiles(st_smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, sd)
        st_runs.append(rs)
        print(f"  [std STONED seed {sd}] Lip={rs['pass_rates']['lipinski_ro5']:.3f} Veb={rs['pass_rates']['veber']:.3f} PAINS={rs['pass_rates']['pains_abc_clean']:.3f} Brenk={rs['pass_rates']['brenk_clean']:.3f} SNN={rs['snn_mean_max_tanimoto_to_train']:.3f}", flush=True)

    ref_smis = random.Random(42).choices(gen_train_smiles, k=10_000)
    ref_res = csm.compute_metrics_for_smiles(ref_smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, 42)
    print(f"  [std Train ref] Lip={ref_res['pass_rates']['lipinski_ro5']:.3f} Veb={ref_res['pass_rates']['veber']:.3f} PAINS={ref_res['pass_rates']['pains_abc_clean']:.3f} Brenk={ref_res['pass_rates']['brenk_clean']:.3f} SNN={ref_res['snn_mean_max_tanimoto_to_train']:.3f}", flush=True)

    try:
        from fcd_torch import FCD
        from fcd_torch.utils import SmilesDataset
        fcd = FCD(device="cpu", n_jobs=1)

        def canon_ok(lst):
            cs = []
            for s in lst:
                if not s:
                    continue
                m = Chem.MolFromSmiles(s)
                if m is not None and m.GetNumAtoms() > 0:
                    cs.append(Chem.MolToSmiles(m, canonical=True))
            ds = SmilesDataset(cs)
            kept, drop = [], 0
            for i, s in enumerate(cs):
                try:
                    _ = ds[i]
                    kept.append(s)
                except Exception:
                    drop += 1
            return kept, drop

        ref_ok, _ = canon_ok(gen_train_smiles)
        pref = fcd.precalc(ref_ok)
        for tag, runs, lsts in (("VAE", v3_runs, v3_lists), ("STONED", st_runs, st_lists)):
            for i, smis in enumerate(lsts):
                c_ok, nd = canon_ok(smis)
                val = round(float(fcd(gen=c_ok, pref=pref)), 4)
                runs[i]["fcd"] = val
                runs[i]["fcd_dropped_untokenizable"] = nd
                print(f"  [FCD {tag} seed {i}] {val:.4f} (dropped {nd})", flush=True)
        fcd_ok = True
    except Exception as e:
        fcd_ok = False
        print(f"[WARN] FCD failed: {e}", flush=True)

    def agg(runs):
        out = csm.aggregate_seeds(runs)
        if fcd_ok:
            arr = np.array([r["fcd"] for r in runs], dtype=np.float64)
            out["fcd"] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4)}
        return out

    payload = {
        "experiment": "E2_standardized_metrics",
        "elapsed_seconds": round(time.time() - t0, 1),
        "fcd_computed": fcd_ok,
        "models": {
            "vae_v3_standardized": {"summary_mean_std": agg(v3_runs), "per_seed": v3_runs},
            "stoned_style_standardized": {"summary_mean_std": agg(st_runs), "per_seed": st_runs},
            "train_reference_standardized": ref_res,
        },
    }
    out_path = OUT_DIR / "standard_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {out_path} ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
