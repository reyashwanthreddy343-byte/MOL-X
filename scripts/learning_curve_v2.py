"""
scripts/learning_curve_v2.py
============================
Scaffold-split learning curve for the ligand-based experimental pAff scorers
(RandomForest and PocketConditionedNet MLP) on
  backend/app/data/processed_v2/{train,val,test}.csv.

Fractions of train: 25%, 50%, 100%
Seeds: 0, 1, 2, 3, 4 (5 seeds each)
Uses the best val-selected hyperparameters recorded in scripts/results_v2/scorer.json.
Saves results to scripts/results_v2/learning_curve.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_scorer_v2 as sc  # noqa: E402

DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"
SCORER_JSON = ROOT / "scripts" / "results_v2" / "scorer.json"
OUT_JSON = ROOT / "scripts" / "results_v2" / "learning_curve.json"

FRACTIONS = [0.25, 0.50, 1.00]
SEEDS = [0, 1, 2, 3, 4]


def main() -> None:
    t0 = time.time()
    scorer_cfg = json.loads(SCORER_JSON.read_text(encoding="utf-8"))
    rf_params = scorer_cfg["models"]["random_forest"]["selected_params"]
    mlp_params = scorer_cfg["models"]["pocket_conditioned_mlp_ligand_only"]["selected_params"]

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    print(f"Learning curve: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"RF params : {rf_params}")
    print(f"MLP params: {mlp_params}")

    X_tr_all = sc.featurize_smiles(train_df["smiles"].tolist())
    X_va = sc.featurize_smiles(val_df["smiles"].tolist())
    X_te = sc.featurize_smiles(test_df["smiles"].tolist())
    y_tr_all = train_df["pAff"].to_numpy(dtype=np.float32)
    y_va = val_df["pAff"].to_numpy(dtype=np.float32)
    y_te = test_df["pAff"].to_numpy(dtype=np.float32)

    from sklearn.ensemble import RandomForestRegressor

    results = {"random_forest": {}, "pocket_conditioned_mlp_ligand_only": {}}

    for frac in FRACTIONS:
        n_sub = int(round(len(train_df) * frac))
        key = f"{int(frac * 100)}pct"
        print(f"\n=== Fraction {key} ({n_sub} train rows) ===", flush=True)

        rf_runs, mlp_runs = [], []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            if frac < 1.0:
                idx = rng.choice(len(train_df), size=n_sub, replace=False)
            else:
                idx = np.arange(len(train_df))
            X_tr = X_tr_all[idx]
            y_tr = y_tr_all[idx]

            # RandomForest
            rf = RandomForestRegressor(random_state=sd, n_jobs=-1, **rf_params)
            rf.fit(X_tr, y_tr)
            rf_m = sc.regression_metrics(y_te, rf.predict(X_te))
            rf_runs.append(rf_m)

            # PocketConditionedNet MLP (ligand-only)
            mdl, _, bep = sc.train_mlp_one(X_tr, y_tr, X_va, y_va, seed=sd, **mlp_params)
            mlp_m = sc.regression_metrics(y_te, sc.predict_mlp(mdl, X_te))
            mlp_m["best_epoch"] = bep
            mlp_runs.append(mlp_m)

            print(
                f"  seed {sd} | RF r={rf_m['pearson_r']:.4f} RMSE={rf_m['rmse']:.4f} | "
                f"MLP r={mlp_m['pearson_r']:.4f} RMSE={mlp_m['rmse']:.4f} (ep={bep})",
                flush=True,
            )

        results["random_forest"][key] = {
            "n_train": n_sub,
            "summary": sc.summarize_seeds(rf_runs),
            "per_seed": rf_runs,
        }
        results["pocket_conditioned_mlp_ligand_only"][key] = {
            "n_train": n_sub,
            "summary": sc.summarize_seeds(mlp_runs),
            "per_seed": mlp_runs,
        }

    payload = {
        "split": "Bemis-Murcko scaffold split unchanged (val=997, test=992)",
        "fractions": FRACTIONS,
        "seeds": SEEDS,
        "rf_params": rf_params,
        "mlp_params": mlp_params,
        "runtime_seconds": round(time.time() - t0, 1),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON} ({payload['runtime_seconds']}s)")


if __name__ == "__main__":
    main()
