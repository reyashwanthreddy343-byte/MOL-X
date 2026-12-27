"""
EXP-7: Multi-Split-Seed Robustness (split seeds 42, 43, 44).
Repeats E1 RandomForest comparison across random row, Murcko scaffold,
and protein-cluster proxy (3-mer Jaccard >= 0.15) splits.

Writes strictly to scripts/results_v4/e1_multisplit.{json,md}.
Does NOT modify scripts/results_v2/ or scripts/results_v3/.
"""

from __future__ import annotations

import json
import math
import platform
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import rdkit
from rdkit import RDLogger
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_scorer_v2 as ts2  # noqa: E402
import run_e1_split_comparison_v3 as e1  # noqa: E402

V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
OUT_DIR = ROOT / "scripts" / "results_v4"

SPLIT_SEEDS = [42, 43, 44]
RF_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"}


def eval_rf(X_tr, y_tr, X_te, y_te, seed: int) -> Dict[str, float]:
    rf = RandomForestRegressor(random_state=seed, n_jobs=-1, **RF_PARAMS)
    rf.fit(X_tr, y_tr)
    p = rf.predict(X_te)
    return {
        "pearson_r": round(float(pearsonr(y_te, p)[0]), 4),
        "spearman_rho": round(float(spearmanr(y_te, p)[0]), 4),
        "rmse": round(float(math.sqrt(mean_squared_error(y_te, p))), 4),
        "mae": round(float(mean_absolute_error(y_te, p)), 4),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_df = pd.concat([
        pd.read_csv(V2_DATA / "train.csv"),
        pd.read_csv(V2_DATA / "val.csv"),
        pd.read_csv(V2_DATA / "test.csv"),
    ], ignore_index=True)

    uniq_smis = all_df["smiles"].unique().tolist()
    X_uniq = ts2.featurize_smiles(uniq_smis)
    X_map = {s: X_uniq[i] for i, s in enumerate(uniq_smis)}

    # Precompute protein proxy clusters once (deterministic)
    seqs = [e1.extract_longest_chain_seq(e1.find_protein_pdb(pid)) for pid in all_df["pdb_id"]]
    seq_to_cid, n_clusters = e1.cluster_sequences_kmer_jaccard(seqs, k=3, thresh=0.15)
    all_df["protein_cluster"] = [seq_to_cid.get(s, -(i + 1)) for i, s in enumerate(seqs)]
    all_df["scaffold_group"] = all_df["scaffold"].fillna("")

    per_seed_results = []
    for sd in SPLIT_SEEDS:
        # Random row
        idx = list(range(len(all_df)))
        random.Random(sd).shuffle(idx)
        n1, n2 = int(0.8 * len(all_df)), int(0.9 * len(all_df))
        tr_r = all_df.iloc[idx[:n1]].reset_index(drop=True)
        te_r = all_df.iloc[idx[n2:]].reset_index(drop=True)

        # Murcko scaffold
        tr_s, _, te_s = e1.assign_groups_80_10_10(all_df, "scaffold_group", seed=sd)

        # Protein-cluster proxy
        tr_p, _, te_p = e1.assign_groups_80_10_10(all_df, "protein_cluster", seed=sd)

        row_res = {"split_seed": sd, "splits": {}}
        for sname, tr_d, te_d in (("random_row", tr_r, te_r), ("murcko_scaffold", tr_s, te_s), ("protein_cluster_proxy", tr_p, te_p)):
            X_tr = np.vstack([X_map[s] for s in tr_d["smiles"]])
            X_te = np.vstack([X_map[s] for s in te_d["smiles"]])
            y_tr = tr_d["pAff"].to_numpy(dtype=np.float32)
            y_te = te_d["pAff"].to_numpy(dtype=np.float32)
            ov = e1.overlap_stats(tr_d, te_d)
            met = eval_rf(X_tr, y_tr, X_te, y_te, seed=sd)
            row_res["splits"][sname] = {"counts": {"train": len(tr_d), "test": len(te_d)}, "overlap": ov, "rf_metrics": met}
            print(f"  [seed {sd} | {sname}] r={met['pearson_r']} rho={met['spearman_rho']} RMSE={met['rmse']} smi_ov={ov['unique_smiles_overlap']}", flush=True)

        row_res["inflation_pearson_r"] = {
            "random_minus_scaffold": round(row_res["splits"]["random_row"]["rf_metrics"]["pearson_r"] - row_res["splits"]["murcko_scaffold"]["rf_metrics"]["pearson_r"], 4),
            "scaffold_minus_protein": round(row_res["splits"]["murcko_scaffold"]["rf_metrics"]["pearson_r"] - row_res["splits"]["protein_cluster_proxy"]["rf_metrics"]["pearson_r"], 4),
            "random_minus_protein": round(row_res["splits"]["random_row"]["rf_metrics"]["pearson_r"] - row_res["splits"]["protein_cluster_proxy"]["rf_metrics"]["pearson_r"], 4),
        }
        per_seed_results.append(row_res)

    # Aggregate mean ± std
    summary = {}
    for sname in ("random_row", "murcko_scaffold", "protein_cluster_proxy"):
        summary[sname] = {}
        for k in ("pearson_r", "spearman_rho", "rmse", "mae"):
            vals = np.array([r["splits"][sname]["rf_metrics"][k] for r in per_seed_results], dtype=np.float64)
            summary[sname][k] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)), 4)}

    inf_summary = {}
    for k in ("random_minus_scaffold", "scaffold_minus_protein", "random_minus_protein"):
        vals = np.array([r["inflation_pearson_r"][k] for r in per_seed_results], dtype=np.float64)
        inf_summary[k] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)), 4)}

    payload = {
        "experiment": "EXP-7_multi_split_seed_robustness",
        "environment": {"os": platform.platform(), "python": sys.version.split()[0], "rdkit": rdkit.__version__},
        "split_seeds": SPLIT_SEEDS,
        "rf_params": RF_PARAMS,
        "protein_proxy_clusters": n_clusters,
        "elapsed_seconds": round(time.time() - t0, 2),
        "per_seed": per_seed_results,
        "summary_mean_std": summary,
        "inflation_pearson_r_mean_std": inf_summary,
        "caveat": "Protein-cluster split is a greedy 3-mer Jaccard >= 0.15 proxy, NOT an alignment-based sequence-identity split.",
    }
    (OUT_DIR / "e1_multisplit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# EXP-7 — Multi-Split-Seed Robustness (Seeds `42, 43, 44`)",
        "",
        f"**Runtime:** `{payload['elapsed_seconds']}s` | **RF settings:** `{RF_PARAMS}`",
        "",
        "| Split | Pearson `r` (mean ± std) | Spearman `ρ` (mean ± std) | RMSE (mean ± std) | MAE (mean ± std) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for sname in ("random_row", "murcko_scaffold", "protein_cluster_proxy"):
        sm = summary[sname]
        md.append(f"| `{sname}` | {sm['pearson_r']['mean']} ± {sm['pearson_r']['std']} | {sm['spearman_rho']['mean']} ± {sm['spearman_rho']['std']} | {sm['rmse']['mean']} ± {sm['rmse']['std']} | {sm['mae']['mean']} ± {sm['mae']['std']} |")
    md += [
        "",
        "## Leakage Inflation (Pearson `r` Difference, Mean ± Std Across 3 Split Seeds)",
        f"- **Random − Scaffold:** `{inf_summary['random_minus_scaffold']['mean']} ± {inf_summary['random_minus_scaffold']['std']}`",
        f"- **Scaffold − Protein-proxy:** `{inf_summary['scaffold_minus_protein']['mean']} ± {inf_summary['scaffold_minus_protein']['std']}`",
        f"- **Random − Protein-proxy:** `{inf_summary['random_minus_protein']['mean']} ± {inf_summary['random_minus_protein']['std']}`",
        "",
        f"> **Caveat:** {payload['caveat']}",
    ]
    (OUT_DIR / "e1_multisplit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"EXP-7 DONE in {payload['elapsed_seconds']}s -> {OUT_DIR / 'e1_multisplit.json'}")


if __name__ == "__main__":
    main()
