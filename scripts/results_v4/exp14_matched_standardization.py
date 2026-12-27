"""
T4 / EXP-14: Matched Standardization Control.
Trains and evaluates original-SMILES RF and standardized-SMILES RF on the
IDENTICAL pdb_id train/val/test partitions (the standardized partition in
backend/app/data/processed_v3_std/), 5 model seeds (0-4).
Computes paired delta r, RMSE, MAE with 1,000-resample cluster-bootstrap 95% CIs
(resampling scaffold groups on test), plus paired Wilcoxon signed-rank on |error|
explicitly stating direction (std_abs_err - orig_abs_err).

Writes strictly to scripts/results_v4/exp14_matched_standardization.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_scorer_v2 as ts2  # noqa: E402

V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
STD_DATA = ROOT / "backend" / "app" / "data" / "processed_v3_std"
OUT_DIR = ROOT / "scripts" / "results_v4"
SEEDS = [0, 1, 2, 3, 4]
RF_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"}


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "pearson_r": float(pearsonr(y_true, y_pred)[0]),
        "spearman_rho": float(spearmanr(y_true, y_pred)[0]),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def cluster_bootstrap_paired(
    y: np.ndarray,
    pred_orig: np.ndarray,
    pred_std: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict:
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    c_to_idx = {c: np.where(clusters == c)[0] for c in uniq}
    dr, drmse, dmae = [], [], []
    for _ in range(n_boot):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in picked])
        yt, po, ps = y[idx], pred_orig[idx], pred_std[idx]
        if np.std(yt) > 1e-12 and np.std(po) > 1e-12 and np.std(ps) > 1e-12:
            dr.append(float(pearsonr(yt, ps)[0] - pearsonr(yt, po)[0]))
        drmse.append(float(math.sqrt(mean_squared_error(yt, ps)) - math.sqrt(mean_squared_error(yt, po))))
        dmae.append(float(mean_absolute_error(yt, ps) - mean_absolute_error(yt, po)))
    return {
        "bootstrap_type": "cluster_bootstrap_on_test_scaffolds",
        "n_clusters": int(len(uniq)),
        "n_resamples": n_boot,
        "delta_r_std_minus_orig_95ci": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)],
        "delta_rmse_std_minus_orig_95ci": [round(float(np.percentile(drmse, 2.5)), 4), round(float(np.percentile(drmse, 97.5)), 4)],
        "delta_mae_std_minus_orig_95ci": [round(float(np.percentile(dmae, 2.5)), 4), round(float(np.percentile(dmae, 97.5)), 4)],
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load all original rows indexed by pdb_id
    orig_all = pd.concat([
        pd.read_csv(V2_DATA / "train.csv"),
        pd.read_csv(V2_DATA / "val.csv"),
        pd.read_csv(V2_DATA / "test.csv"),
    ], ignore_index=True)
    orig_smi_map = dict(zip(orig_all["pdb_id"], orig_all["smiles"]))
    orig_paff_map = dict(zip(orig_all["pdb_id"], orig_all["pAff"]))

    # Load standardized partition (identical pdb_id sets for BOTH models!)
    std_tr = pd.read_csv(STD_DATA / "train.csv")
    std_te = pd.read_csv(STD_DATA / "test.csv")
    std_tr["scaffold"] = std_tr["scaffold"].fillna("")
    std_te["scaffold"] = std_te["scaffold"].fillna("")

    # Attach exact matched original SMILES and assert identical pdb_id & pAff
    std_tr["orig_smiles"] = std_tr["pdb_id"].map(orig_smi_map)
    std_te["orig_smiles"] = std_te["pdb_id"].map(orig_smi_map)
    assert std_tr["orig_smiles"].notna().all(), "Missing original train SMILES"
    assert std_te["orig_smiles"].notna().all(), "Missing original test SMILES"
    assert np.allclose(std_te["pAff"].to_numpy(), std_te["pdb_id"].map(orig_paff_map).to_numpy()), "pAff mismatch!"

    y_tr = std_tr["pAff"].to_numpy(dtype=np.float32)
    y_te = std_te["pAff"].to_numpy(dtype=np.float32)
    scaf_te = std_te["scaffold"].to_numpy()

    print(f"Matched partition: train={len(std_tr)}, test={len(std_te)} (identical pdb_id sets)", flush=True)
    X_orig_tr = ts2.featurize_smiles(std_tr["orig_smiles"].tolist())
    X_orig_te = ts2.featurize_smiles(std_te["orig_smiles"].tolist())
    X_std_tr = ts2.featurize_smiles(std_tr["smiles"].tolist())
    X_std_te = ts2.featurize_smiles(std_te["smiles"].tolist())

    res_orig, res_std = [], []
    preds_orig, preds_std = [], []
    for sd in SEEDS:
        rf_o = RandomForestRegressor(random_state=sd, n_jobs=-1, **RF_PARAMS)
        rf_o.fit(X_orig_tr, y_tr)
        po = rf_o.predict(X_orig_te)
        preds_orig.append(po)
        res_orig.append(metrics(y_te, po))

        rf_s = RandomForestRegressor(random_state=sd, n_jobs=-1, **RF_PARAMS)
        rf_s.fit(X_std_tr, y_tr)
        ps = rf_s.predict(X_std_te)
        preds_std.append(ps)
        res_std.append(metrics(y_te, ps))

    mp_orig = np.mean(preds_orig, axis=0)
    mp_std = np.mean(preds_std, axis=0)

    def summarize(lst):
        return {
            k: {
                "mean": round(float(np.mean([x[k] for x in lst])), 4),
                "std": round(float(np.std([x[k] for x in lst], ddof=1)), 4),
            }
            for k in ("pearson_r", "spearman_rho", "rmse", "mae")
        }

    s_orig = summarize(res_orig)
    s_std = summarize(res_std)
    ae_orig = np.abs(y_te - mp_orig)
    ae_std = np.abs(y_te - mp_std)
    diff_ae = ae_std - ae_orig  # negative means standardized has SMALLER |error|
    w_stat, p_val = wilcoxon(ae_std, ae_orig)
    ci = cluster_bootstrap_paired(y_te, mp_orig, mp_std, scaf_te, n_boot=1000, seed=42)

    direction = "standardized lower |error| (improved)" if np.mean(diff_ae) < 0 else "original lower |error|"

    payload = {
        "experiment": "EXP-14_matched_standardization_control",
        "partition": "backend/app/data/processed_v3_std/{train,test}.csv (identical pdb_id sets for BOTH models)",
        "counts": {"train": int(len(std_tr)), "test": int(len(std_te))},
        "n_smiles_changed_in_train": int((std_tr["smiles"] != std_tr["orig_smiles"]).sum()),
        "n_smiles_changed_in_test": int((std_te["smiles"] != std_te["orig_smiles"]).sum()),
        "seeds": SEEDS,
        "rf_params": RF_PARAMS,
        "original_smiles_rf": s_orig,
        "standardized_smiles_rf": s_std,
        "delta_std_minus_orig_mean_seed": {
            k: round(s_std[k]["mean"] - s_orig[k]["mean"], 4)
            for k in ("pearson_r", "spearman_rho", "rmse", "mae")
        },
        "cluster_bootstrap_95ci": ci,
        "wilcoxon_abs_error_mean_pred": {
            "statistic_W": round(float(w_stat), 2),
            "p_value": round(float(p_val), 5),
            "mean_abs_err_orig": round(float(np.mean(ae_orig)), 4),
            "mean_abs_err_std": round(float(np.mean(ae_std)), 4),
            "mean_diff_std_minus_orig": round(float(np.mean(diff_ae)), 4),
            "median_diff_std_minus_orig": round(float(np.median(diff_ae)), 4),
            "direction": direction,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp14_matched_standardization.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"EXP-14 done ({payload['elapsed_seconds']}s): orig r={s_orig['pearson_r']['mean']} vs std r={s_std['pearson_r']['mean']} | dRMSE={payload['delta_std_minus_orig_mean_seed']['rmse']} | Wilcoxon p={p_val:.5f} ({direction})", flush=True)


if __name__ == "__main__":
    main()
