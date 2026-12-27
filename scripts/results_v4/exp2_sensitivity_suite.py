"""
EXP-2: Paired Standardization, Outlier Sensitivity (pAff > 12), and IC50 External Rank Probe.
Writes strictly to scripts/results_v4/sensitivity_suite.{json,md}.
Does NOT modify scripts/results_v2/ or scripts/results_v3/.
"""

from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_scorer_v2 as ts2  # noqa: E402

V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
STD_DATA = ROOT / "backend" / "app" / "data" / "processed_v3_std"
RES_V2 = ROOT / "scripts" / "results_v2"
RES_V3_STD = ROOT / "scripts" / "results_v3" / "standardized"
OUT_DIR = ROOT / "scripts" / "results_v4"

SEEDS = [0, 1, 2, 3, 4]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "n": int(len(y_true)),
        "pearson_r": round(float(pearsonr(y_true, y_pred)[0]), 4),
        "spearman_rho": round(float(spearmanr(y_true, y_pred)[0]), 4),
        "rmse": round(float(math.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load exact datasets
    tr_orig = pd.read_csv(V2_DATA / "train.csv")
    te_orig = pd.read_csv(V2_DATA / "test.csv")
    tr_std = pd.read_csv(STD_DATA / "train.csv")
    te_std = pd.read_csv(STD_DATA / "test.csv")

    rf_params_orig = json.loads((RES_V2 / "scorer.json").read_text(encoding="utf-8"))["models"]["random_forest"]["selected_params"]
    rf_params_std = json.loads((RES_V3_STD / "scorer.json").read_text(encoding="utf-8"))["models"]["random_forest"]["selected_params"]

    # Precompute features
    X_tr_orig = ts2.featurize_smiles(tr_orig["smiles"].tolist())
    y_tr_orig = tr_orig["pAff"].to_numpy(dtype=np.float32)
    X_te_orig_all = ts2.featurize_smiles(te_orig["smiles"].tolist())
    y_te_orig_all = te_orig["pAff"].to_numpy(dtype=np.float32)

    X_tr_std = ts2.featurize_smiles(tr_std["smiles"].tolist())
    y_tr_std = tr_std["pAff"].to_numpy(dtype=np.float32)

    # === PART A: Paired standardization on EXACT shared pdb_id test records ===
    shared_ids = sorted(set(te_orig["pdb_id"]) & set(te_std["pdb_id"]))
    orig_shared = te_orig.set_index("pdb_id").loc[shared_ids].reset_index()
    std_shared = te_std.set_index("pdb_id").loc[shared_ids].reset_index()
    assert (orig_shared["pdb_id"].values == std_shared["pdb_id"].values).all()
    assert np.allclose(orig_shared["pAff"].values, std_shared["pAff"].values)

    X_orig_sh = ts2.featurize_smiles(orig_shared["smiles"].tolist())
    X_std_sh = ts2.featurize_smiles(std_shared["smiles"].tolist())
    y_sh = orig_shared["pAff"].to_numpy(dtype=np.float32)

    preds_orig_seeds, preds_std_seeds = [], []
    m_orig_seeds, m_std_seeds = [], []
    for sd in SEEDS:
        m_o = RandomForestRegressor(random_state=sd, n_jobs=-1, **rf_params_orig)
        m_o.fit(X_tr_orig, y_tr_orig)
        p_o = m_o.predict(X_orig_sh)
        preds_orig_seeds.append(p_o)
        m_orig_seeds.append(metrics(y_sh, p_o))

        m_s = RandomForestRegressor(random_state=sd, n_jobs=-1, **rf_params_std)
        m_s.fit(X_tr_std, y_tr_std)
        p_s = m_s.predict(X_std_sh)
        preds_std_seeds.append(p_s)
        m_std_seeds.append(metrics(y_sh, p_s))

    mean_p_orig = np.mean(preds_orig_seeds, axis=0)
    mean_p_std = np.mean(preds_std_seeds, axis=0)
    ae_orig = np.abs(y_sh - mean_p_orig)
    ae_std = np.abs(y_sh - mean_p_std)
    w_stat, w_p = wilcoxon(ae_orig, ae_std)

    def summarize(lst):
        return {
            k: {"mean": round(float(np.mean([x[k] for x in lst])), 4),
                "std": round(float(np.std([x[k] for x in lst], ddof=1)), 4)}
            for k in ("pearson_r", "spearman_rho", "rmse", "mae")
        }

    s_orig = summarize(m_orig_seeds)
    s_std = summarize(m_std_seeds)
    part_a = {
        "n_shared_test_pdb_ids": len(shared_ids),
        "original_rf_params": rf_params_orig,
        "standardized_rf_params": rf_params_std,
        "original_on_shared": s_orig,
        "standardized_on_shared": s_std,
        "delta_std_minus_orig": {k: round(s_std[k]["mean"] - s_orig[k]["mean"], 4) for k in ("pearson_r", "spearman_rho", "rmse", "mae")},
        "paired_wilcoxon_abs_error_mean_pred": {
            "statistic_W": round(float(w_stat), 2),
            "p_value": float(f"{w_p:.4e}"),
            "mean_abs_err_orig": round(float(ae_orig.mean()), 4),
            "mean_abs_err_std": round(float(ae_std.mean()), 4),
        },
    }
    print(f"[PART A] n={len(shared_ids)} | orig r={s_orig['pearson_r']['mean']} vs std r={s_std['pearson_r']['mean']} | Wilcoxon p={w_p:.4e}", flush=True)

    # === PART B: Outlier sensitivity (pAff > 12.0) ===
    va_orig = pd.read_csv(V2_DATA / "val.csv")
    n_out_tr = int((tr_orig["pAff"] > 12.0).sum())
    n_out_va = int((va_orig["pAff"] > 12.0).sum())
    n_out_te = int((te_orig["pAff"] > 12.0).sum())

    mask_tr_keep = tr_orig["pAff"] <= 12.0
    mask_te_keep = te_orig["pAff"] <= 12.0
    X_tr_no = X_tr_orig[mask_tr_keep.to_numpy()]
    y_tr_no = y_tr_orig[mask_tr_keep.to_numpy()]

    full_on_full, full_on_no, no_on_full, no_on_no = [], [], [], []
    for sd in SEEDS:
        m_full = RandomForestRegressor(random_state=sd, n_jobs=-1, **rf_params_orig)
        m_full.fit(X_tr_orig, y_tr_orig)
        pf = m_full.predict(X_te_orig_all)
        full_on_full.append(metrics(y_te_orig_all, pf))
        full_on_no.append(metrics(y_te_orig_all[mask_te_keep.to_numpy()], pf[mask_te_keep.to_numpy()]))

        m_no = RandomForestRegressor(random_state=sd, n_jobs=-1, **rf_params_orig)
        m_no.fit(X_tr_no, y_tr_no)
        pn = m_no.predict(X_te_orig_all)
        no_on_full.append(metrics(y_te_orig_all, pn))
        no_on_no.append(metrics(y_te_orig_all[mask_te_keep.to_numpy()], pn[mask_te_keep.to_numpy()]))

    part_b = {
        "outlier_counts_pAff_gt_12": {"train": n_out_tr, "val": n_out_va, "test": n_out_te, "total": n_out_tr + n_out_va + n_out_te},
        "train_full_test_full": summarize(full_on_full),
        "train_full_test_no_outliers": summarize(full_on_no),
        "train_no_outliers_test_full": summarize(no_on_full),
        "train_no_outliers_test_no_outliers": summarize(no_on_no),
    }
    print(f"[PART B] pAff>12 counts={part_b['outlier_counts_pAff_gt_12']} | full RMSE={part_b['train_full_test_full']['rmse']['mean']} vs no-out={part_b['train_no_outliers_test_no_outliers']['rmse']['mean']}", flush=True)

    # === PART C: Frozen Kd/Ki RF external rank probe on zero-overlap IC50 cohort ===
    ic50 = pd.read_csv(V2_DATA / "ic50_data.csv")
    tr_smis = set(tr_orig["smiles"])
    tr_scafs = {s for s in tr_orig["scaffold"].fillna("") if s}
    ic_clean = ic50[
        (~ic50["smiles"].isin(tr_smis))
        & (~ic50["scaffold"].fillna("").isin(tr_scafs))
    ].reset_index(drop=True)
    # Keep only cyclic or non-overlapping
    assert len(set(ic_clean["smiles"]) & tr_smis) == 0
    assert len({s for s in ic_clean["scaffold"].fillna("") if s} & tr_scafs) == 0

    X_ic = ts2.featurize_smiles(ic_clean["smiles"].tolist())
    y_ic = ic_clean["pAff"].to_numpy(dtype=np.float32)
    ic_seeds = []
    for sd in SEEDS:
        m_f = RandomForestRegressor(random_state=sd, n_jobs=-1, **rf_params_orig)
        m_f.fit(X_tr_orig, y_tr_orig)
        ic_seeds.append(metrics(y_ic, m_f.predict(X_ic)))
    ic_sum = summarize(ic_seeds)
    part_c = {
        "ic50_total_rows": len(ic50),
        "ic50_zero_overlap_rows_evaluated": len(ic_clean),
        "ic50_excluded_overlap_rows": len(ic50) - len(ic_clean),
        "frozen_kd_ki_rf_metrics": ic_sum,
        "assay_caveat": "IC50 is assay-dependent (Cheng-Prusoff: IC50 = Ki*(1+[S]/Km)) and not interchangeable with Kd or Ki; Spearman rank rho is the primary metric.",
    }
    print(f"[PART C] IC50 clean n={len(ic_clean)}/{len(ic50)} | rho={ic_sum['spearman_rho']['mean']}±{ic_sum['spearman_rho']['std']} | r={ic_sum['pearson_r']['mean']}", flush=True)

    payload = {
        "experiment": "EXP-2_sensitivity_suite",
        "environment": {"os": platform.platform(), "python": sys.version.split()[0], "rdkit": rdkit.__version__},
        "seeds": SEEDS,
        "elapsed_seconds": round(time.time() - t0, 2),
        "part_a_paired_standardization": part_a,
        "part_b_outlier_sensitivity_pAff_gt_12": part_b,
        "part_c_ic50_external_rank_probe": part_c,
    }
    (OUT_DIR / "sensitivity_suite.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# EXP-2 — Paired Standardization, Outlier Sensitivity, and IC50 Rank Probe",
        "",
        f"**Runtime:** {payload['elapsed_seconds']}s | **Seeds:** `{SEEDS}`",
        "",
        "## Part A — Paired Standardization on Shared Test Records (`n = 835`)",
        "| Condition | Pearson `r` | Spearman `ρ` | RMSE | MAE |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Original RF on shared `n={len(shared_ids)}` | {s_orig['pearson_r']['mean']} ± {s_orig['pearson_r']['std']} | {s_orig['spearman_rho']['mean']} ± {s_orig['spearman_rho']['std']} | {s_orig['rmse']['mean']} ± {s_orig['rmse']['std']} | {s_orig['mae']['mean']} ± {s_orig['mae']['std']} |",
        f"| Standardized RF on shared `n={len(shared_ids)}` | {s_std['pearson_r']['mean']} ± {s_std['pearson_r']['std']} | {s_std['spearman_rho']['mean']} ± {s_std['spearman_rho']['std']} | {s_std['rmse']['mean']} ± {s_std['rmse']['std']} | {s_std['mae']['mean']} ± {s_std['mae']['std']} |",
        f"| Δ (Std − Orig) | {part_a['delta_std_minus_orig']['pearson_r']} | {part_a['delta_std_minus_orig']['spearman_rho']} | {part_a['delta_std_minus_orig']['rmse']} | {part_a['delta_std_minus_orig']['mae']} |",
        "",
        f"- **Paired Wilcoxon on molecule-level |error|:** `W = {part_a['paired_wilcoxon_abs_error_mean_pred']['statistic_W']}`, `p = {part_a['paired_wilcoxon_abs_error_mean_pred']['p_value']}`.",
        "",
        "## Part B — Outlier Sensitivity (`pAff > 12.0`)",
        f"- **Counts:** train `{n_out_tr}`, val `{n_out_va}`, test `{n_out_te}`, total `{n_out_tr + n_out_va + n_out_te}`.",
        "| Train / Test | Pearson `r` | Spearman `ρ` | RMSE | MAE |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Full / Full | {part_b['train_full_test_full']['pearson_r']['mean']} ± {part_b['train_full_test_full']['pearson_r']['std']} | {part_b['train_full_test_full']['spearman_rho']['mean']} | {part_b['train_full_test_full']['rmse']['mean']} | {part_b['train_full_test_full']['mae']['mean']} |",
        f"| Full / No outliers | {part_b['train_full_test_no_outliers']['pearson_r']['mean']} ± {part_b['train_full_test_no_outliers']['pearson_r']['std']} | {part_b['train_full_test_no_outliers']['spearman_rho']['mean']} | {part_b['train_full_test_no_outliers']['rmse']['mean']} | {part_b['train_full_test_no_outliers']['mae']['mean']} |",
        f"| No outliers / Full | {part_b['train_no_outliers_test_full']['pearson_r']['mean']} ± {part_b['train_no_outliers_test_full']['pearson_r']['std']} | {part_b['train_no_outliers_test_full']['spearman_rho']['mean']} | {part_b['train_no_outliers_test_full']['rmse']['mean']} | {part_b['train_no_outliers_test_full']['mae']['mean']} |",
        f"| No outliers / No outliers | {part_b['train_no_outliers_test_no_outliers']['pearson_r']['mean']} ± {part_b['train_no_outliers_test_no_outliers']['pearson_r']['std']} | {part_b['train_no_outliers_test_no_outliers']['spearman_rho']['mean']} | {part_b['train_no_outliers_test_no_outliers']['rmse']['mean']} | {part_b['train_no_outliers_test_no_outliers']['mae']['mean']} |",
        "",
        "## Part C — External Rank Probe on Zero-Overlap `IC50` Cohort",
        f"- **IC50 total:** `{len(ic50)}` | **Zero-overlap evaluated:** `{len(ic_clean)}` | **Excluded overlap:** `{len(ic50) - len(ic_clean)}`.",
        f"- **Frozen Kd/Ki RF:** Spearman `ρ = {ic_sum['spearman_rho']['mean']} ± {ic_sum['spearman_rho']['std']}`, Pearson `r = {ic_sum['pearson_r']['mean']} ± {ic_sum['pearson_r']['std']}`, RMSE `{ic_sum['rmse']['mean']}`, MAE `{ic_sum['mae']['mean']}`.",
        f"- **Assay note:** {part_c['assay_caveat']}",
    ]
    (OUT_DIR / "sensitivity_suite.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"EXP-2 DONE in {payload['elapsed_seconds']}s -> {OUT_DIR / 'sensitivity_suite.json'}")


if __name__ == "__main__":
    main()
