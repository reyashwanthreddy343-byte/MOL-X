"""
scripts/run_e2_scorer_and_metrics_v3.py
=======================================
Experiment E2 Step 2 (additive only; does NOT modify results_v2/ or manuscript_v2*.md).

Runs on backend/app/data/processed_v3_std/:
  1. Standardized pAff scorer (train-mean, RF, ligand-only MLP; val-only tuning,
     5 test seeds 0-4) -> scripts/results_v3/standardized/scorer.json
  2. (Only when --with-vae is passed, because 3 seeds take ~40-48 min on CPU):
     - SELFIES GRU VAE v3 final (exact same hyperparams as v3 final, no tuning, 3 seeds)
     - STONED-style baseline (3 seeds)
     - Standard metrics (Lipinski, Veber, PAINS, Brenk, descriptors, SNN, weak-RF pAff, FCD)
     -> scripts/results_v3/standardized/generator_v3.json & standard_metrics.json
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import selfies as sf
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.ensemble import RandomForestRegressor

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_scorer_v2 as ts2  # noqa: E402
import train_vae_v3 as tv3  # noqa: E402
import compute_standard_metrics as csm  # noqa: E402

DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v3_std"
OUT_DIR = ROOT / "scripts" / "results_v3" / "standardized"

SCORER_SEEDS = [0, 1, 2, 3, 4]
VAE_SEEDS = [0, 1, 2]


def run_scorer() -> Dict:
    t0 = time.time()
    tr = pd.read_csv(DATA_DIR / "train.csv")
    va = pd.read_csv(DATA_DIR / "val.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")

    X_tr = ts2.featurize_smiles(tr["smiles"].tolist())
    X_va = ts2.featurize_smiles(va["smiles"].tolist())
    X_te = ts2.featurize_smiles(te["smiles"].tolist())
    y_tr = tr["pAff"].to_numpy(dtype=np.float32)
    y_va = va["pAff"].to_numpy(dtype=np.float32)
    y_te = te["pAff"].to_numpy(dtype=np.float32)

    tm_pred = np.full_like(y_te, float(y_tr.mean()))
    tm_metrics = ts2.regression_metrics(y_te, tm_pred)

    # Same val-only grid as E1 / scorer_v2
    rf_grid = [
        {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 0.3},
    ]
    best_rf_p, best_rf_rmse = rf_grid[0], float("inf")
    for p in rf_grid:
        m = RandomForestRegressor(random_state=0, n_jobs=-1, **p)
        m.fit(X_tr, y_tr)
        val_rmse = ts2.regression_metrics(y_va, m.predict(X_va))["rmse"]
        if val_rmse < best_rf_rmse:
            best_rf_rmse, best_rf_p = val_rmse, p
    rf_seeds = []
    for sd in SCORER_SEEDS:
        m = RandomForestRegressor(random_state=sd, n_jobs=-1, **best_rf_p)
        m.fit(X_tr, y_tr)
        rf_seeds.append(ts2.regression_metrics(y_te, m.predict(X_te)))
    rf_sum = ts2.summarize_seeds(rf_seeds)
    print(f"[E2 RF] r={rf_sum['pearson_r']['mean']:.4f}±{rf_sum['pearson_r']['std']:.4f}, RMSE={rf_sum['rmse']['mean']:.4f}", flush=True)

    mlp_grid = [
        {"hidden": 512, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4},
        {"hidden": 256, "dropout": 0.4, "lr": 5e-4, "weight_decay": 5e-4},
    ]
    best_mlp_p, best_mlp_rmse = mlp_grid[0], float("inf")
    for p in mlp_grid:
        _, val_rmse, _ = ts2.train_mlp_one(X_tr, y_tr, X_va, y_va, seed=0, max_epochs=40, **p)
        if val_rmse < best_mlp_rmse:
            best_mlp_rmse, best_mlp_p = val_rmse, p
    mlp_seeds = []
    for sd in SCORER_SEEDS:
        model, _, _ = ts2.train_mlp_one(X_tr, y_tr, X_va, y_va, seed=sd, max_epochs=40, **best_mlp_p)
        preds = ts2.predict_mlp(model, X_te)
        mlp_seeds.append(ts2.regression_metrics(y_te, preds))
    mlp_sum = ts2.summarize_seeds(mlp_seeds)
    print(f"[E2 MLP] r={mlp_sum['pearson_r']['mean']:.4f}±{mlp_sum['pearson_r']['std']:.4f}, RMSE={mlp_sum['rmse']['mean']:.4f}", flush=True)

    out = {
        "experiment": "E2_standardized_scorer",
        "counts": {"train": len(tr), "val": len(va), "test": len(te)},
        "elapsed_seconds": round(time.time() - t0, 1),
        "models": {
            "train_mean_baseline": {"test_metrics": tm_metrics},
            "random_forest": {"selected_params": best_rf_p, "test_summary": rf_sum},
            "ligand_only_mlp": {"selected_params": best_mlp_p, "test_summary": mlp_sum},
        },
    }
    (OUT_DIR / "scorer.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--skip-scorer" not in sys.argv:
        run_scorer()
    if "--with-vae" not in sys.argv:
        print("[INFO] Skipping 3-seed standardized VAE training (~40-48 min on CPU). Pass --with-vae after user approval.", flush=True)
        return

    # Override ALL train_vae_v3 path constants so it reads processed_v3_std/ and writes strictly under scripts/results_v3/standardized/
    tv3.DATA_DIR = DATA_DIR
    tv3.GEN_CSV = DATA_DIR / "generator_smiles.csv"
    tv3.OUT_DIR = OUT_DIR
    tv3.OUT_JSON = OUT_DIR / "generator_v3.json"
    tv3.CKPT_SEED0 = OUT_DIR / "vae_v3_seed0.pt"
    assert "processed_v3_std" in str(tv3.GEN_CSV), f"Unsafe GEN_CSV: {tv3.GEN_CSV}"
    assert "results_v3" in str(tv3.OUT_DIR) and "results_v3" in str(tv3.OUT_JSON) and "results_v3" in str(tv3.CKPT_SEED0), (
        f"Unsafe output paths: {tv3.OUT_DIR} / {tv3.OUT_JSON} / {tv3.CKPT_SEED0}"
    )
    print(f"[E2 VAE] GEN_CSV={tv3.GEN_CSV} | OUT_DIR={tv3.OUT_DIR}", flush=True)
    tv3.main()

    # Standard metrics + FCD on standardized generated CSVs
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
    for sd in VAE_SEEDS:
        smis = pd.read_csv(OUT_DIR / f"generated_v3_seed{sd}.csv")["smiles"].fillna("").tolist()
        v3_lists.append(smis)
        v3_runs.append(csm.compute_metrics_for_smiles(smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, sd))
        st_smis = csm.stoned_mutate_selfies(gen_train_smiles, 10_000, seed=sd)
        st_lists.append(st_smis)
        st_runs.append(csm.compute_metrics_for_smiles(st_smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, sd))

    ref_smis = random.Random(42).choices(gen_train_smiles, k=10_000)
    ref_res = csm.compute_metrics_for_smiles(ref_smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, 42)

    # FCD
    try:
        from fcd_torch import FCD
        from fcd_torch.utils import SmilesDataset
        fcd = FCD(device="cpu", n_jobs=1)
        def canon_ok(lst):
            cs = [Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True) for s in lst if s and Chem.MolFromSmiles(s)]
            ds = SmilesDataset(cs)
            kept = []
            for i, s in enumerate(cs):
                try:
                    _ = ds[i]
                    kept.append(s)
                except Exception:
                    pass
            return kept
        pref = fcd.precalc(canon_ok(gen_train_smiles))
        for runs, lsts in ((v3_runs, v3_lists), (st_runs, st_lists)):
            for i, smis in enumerate(lsts):
                runs[i]["fcd"] = round(float(fcd(gen=canon_ok(smis), pref=pref)), 4)
        fcd_ok = True
    except Exception as e:
        fcd_ok = False
        print(f"[WARN] FCD skipped: {e}", flush=True)

    def agg(runs):
        out = csm.aggregate_seeds(runs)
        if fcd_ok:
            arr = np.array([r["fcd"] for r in runs], dtype=np.float64)
            out["fcd"] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4)}
        return out

    payload = {
        "experiment": "E2_standardized_metrics",
        "fcd_computed": fcd_ok,
        "models": {
            "vae_v3_standardized": {"summary_mean_std": agg(v3_runs), "per_seed": v3_runs},
            "stoned_style_standardized": {"summary_mean_std": agg(st_runs), "per_seed": st_runs},
            "train_reference_standardized": ref_res,
        },
    }
    (OUT_DIR / "standard_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_DIR / 'standard_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
