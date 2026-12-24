"""
scripts/statistical_analysis.py
===============================
Bootstrap 95% confidence intervals (and molecule-level paired absolute-error
test — NOT tests on bootstrap resamples!) on the Murcko-scaffold-split
experimental pAff dataset (backend/app/data/processed_v2/).

Replaces legacy p=0.0 bootstrap-resample pseudo-replication tests.
Saves results to scripts/results_v2/statistical_analysis_v2.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy.stats import pearsonr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"
OUT_JSON = ROOT / "scripts" / "results_v2" / "statistical_analysis_v2.json"

SEED = 42
N_BOOTSTRAP = 1000


def featurize(smiles_list):
    gen = GetMorganGenerator(radius=2, fpSize=2048)
    X = np.zeros((len(smiles_list), 2048), dtype=np.float32)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            X[i] = gen.GetFingerprintAsNumPy(m).astype(np.float32)
    return X


def main() -> None:
    tr = pd.read_csv(DATA_DIR / "train.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")

    X_tr = featurize(tr["smiles"].tolist())
    X_te = featurize(te["smiles"].tolist())
    y_tr = tr["pAff"].to_numpy(dtype=np.float32)
    y_te = te["pAff"].to_numpy(dtype=np.float32)

    # Fit RF (best val-tuned config from train_scorer_v2.py) vs train-mean baseline
    rf = RandomForestRegressor(
        n_estimators=200, max_depth=None, min_samples_leaf=2, max_features="sqrt",
        random_state=SEED, n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)
    pred_rf = rf.predict(X_te)
    pred_mean = np.full_like(y_te, float(y_tr.mean()))

    # Bootstrap 95% CIs on test molecules (no p-values computed on bootstrap samples!)
    rng = np.random.default_rng(SEED)
    n = len(y_te)
    boot_rmse, boot_r = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_te[idx], pred_rf[idx]
        boot_rmse.append(math.sqrt(mean_squared_error(yt, yp)))
        boot_r.append(float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0)

    # Valid molecule-level paired Wilcoxon test on |y - pred| (RF vs train-mean baseline)
    err_rf = np.abs(y_te - pred_rf)
    err_mean = np.abs(y_te - pred_mean)
    w_stat, w_p = wilcoxon(err_rf, err_mean)

    payload = {
        "note": "Bootstrap 95% CIs only for uncertainty. Hypothesis test is a single molecule-level paired Wilcoxon test on held-out test absolute errors (NOT on bootstrap resamples).",
        "seed": SEED,
        "n_test_molecules": int(n),
        "n_bootstrap": N_BOOTSTRAP,
        "rf_test_metrics": {
            "rmse": round(math.sqrt(mean_squared_error(y_te, pred_rf)), 4),
            "mae": round(float(mean_absolute_error(y_te, pred_rf)), 4),
            "pearson_r": round(float(pearsonr(y_te, pred_rf)[0]), 4),
        },
        "train_mean_baseline_test": {
            "rmse": round(math.sqrt(mean_squared_error(y_te, pred_mean)), 4),
            "mae": round(float(mean_absolute_error(y_te, pred_mean)), 4),
        },
        "bootstrap_95_ci_rf": {
            "rmse": [round(float(np.percentile(boot_rmse, 2.5)), 4), round(float(np.percentile(boot_rmse, 97.5)), 4)],
            "pearson_r": [round(float(np.percentile(boot_r, 2.5)), 4), round(float(np.percentile(boot_r, 97.5)), 4)],
        },
        "paired_wilcoxon_abs_error_rf_vs_mean": {
            "n_pairs": int(n),
            "statistic": round(float(w_stat), 4),
            "p_value": float(f"{w_p:.3e}"),
            "median_err_rf": round(float(np.median(err_rf)), 4),
            "median_err_mean": round(float(np.median(err_mean)), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
