"""
scripts/run_e1_split_comparison_v3.py
=====================================
Experiment E1 (additive only; does NOT modify scripts/results_v2/ or manuscript_v2*.md).

Builds three ~80/10/10 splits of the SAME 9,960 Kd/Ki rows from processed_v2/ (seed=42):
  (a) random row split
  (b) Bemis-Murcko scaffold split (reused directly from processed_v2/{train,val,test}.csv)
  (c) protein-level split: longest-chain SEQRES sequence from *_protein.pdb
      (fallback to CA ATOM residues), deduplicated, clustered via pure-Python
      greedy clustering using an inverted 3-mer index (3-mer Jaccard >= 0.15;
      documented proxy since mmseqs/cd-hit/blastp are not installed locally),
      whole clusters assigned to train/val/test (~80/10/10, seed=42).

For each split:
  - Reports row, canonical-SMILES, and Murcko-scaffold overlap (train vs test).
  - Trains RandomForestRegressor and ligand-only MLP (Morgan FP 2048, r=2),
    hyperparameters tuned on val ONLY (seed=0), evaluated on test across 5 seeds (0-4).
  - Computes leakage-inflation table: random - scaffold, scaffold - protein, random - protein.

Saves:
  - scripts/results_v3/split_comparison.json
  - docs/figures_v3/split_comparison.png
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger
from sklearn.ensemble import RandomForestRegressor

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_scorer_v2 as ts2  # reuse exact featurizer, metrics, MLP, and seeding

DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"
PDB_BASE = ROOT / "backend" / "app" / "data" / "pdbbind" / "general-set"
BUCKETS = [PDB_BASE / "1981-2000", PDB_BASE / "2001-2010", PDB_BASE / "2011-2019"]

OUT_DIR = ROOT / "scripts" / "results_v3"
FIG_DIR = ROOT / "docs" / "figures_v3"
OUT_JSON = OUT_DIR / "split_comparison.json"
OUT_PNG = FIG_DIR / "split_comparison.png"

SEED = 42
SEEDS = [0, 1, 2, 3, 4]
KMER_K = 3
JACCARD_THRESH = 0.15

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def find_protein_pdb(pdb_id: str) -> Path | None:
    for b in BUCKETS:
        p = b / pdb_id / f"{pdb_id}_protein.pdb"
        if p.exists():
            return p
    return None


def extract_longest_chain_seq(pdb_path: Path | None) -> str:
    if pdb_path is None:
        return ""
    seqres_chains: Dict[str, List[str]] = defaultdict(list)
    ca_chains: Dict[str, List[str]] = defaultdict(list)
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("SEQRES"):
                ch = line[11:12]
                for res in line[19:].split():
                    seqres_chains[ch].append(AA3_TO_1.get(res, "X"))
            elif line.startswith("ATOM") and line[12:16].strip() == "CA":
                ch = line[21:22]
                res = line[17:20].strip()
                ca_chains[ch].append(AA3_TO_1.get(res, "X"))
    if seqres_chains:
        best = max(seqres_chains.values(), key=len)
        return "".join(best)
    if ca_chains:
        best = max(ca_chains.values(), key=len)
        return "".join(best)
    return ""


def cluster_sequences_kmer_jaccard(seqs: List[str], k: int = KMER_K, thresh: float = JACCARD_THRESH) -> Tuple[Dict[str, int], int]:
    """Greedy clustering of unique sequences using an inverted k-mer index."""
    uniq = sorted({s for s in seqs if len(s) >= k}, key=len, reverse=True)
    seq_to_cluster: Dict[str, int] = {}
    rep_kmers: List[Set[str]] = []
    inverted: Dict[str, List[int]] = defaultdict(list)

    for s in uniq:
        km = {s[i:i + k] for i in range(len(s) - k + 1)}
        if not km:
            continue
        counts: Dict[int, int] = defaultdict(int)
        for g in km:
            for cid in inverted.get(g, ()):
                counts[cid] += 1
        best_cid = -1
        best_j = thresh
        for cid, inter in counts.items():
            union = len(km) + len(rep_kmers[cid]) - inter
            if union > 0:
                j = inter / union
                if j >= best_j:
                    best_j = j
                    best_cid = cid
        if best_cid >= 0:
            seq_to_cluster[s] = best_cid
        else:
            cid = len(rep_kmers)
            rep_kmers.append(km)
            for g in km:
                inverted[g].append(cid)
            seq_to_cluster[s] = cid

    return seq_to_cluster, len(rep_kmers)


def assign_groups_80_10_10(df: pd.DataFrame, group_col: str, seed: int = SEED) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = random.Random(seed)
    groups = df[group_col].unique().tolist()
    rng.shuffle(groups)
    n_tot = len(df)
    tr_target = int(0.8 * n_tot)
    va_target = int(0.9 * n_tot)
    sizes = df.groupby(group_col).size().to_dict()
    tr_g, va_g, te_g = set(), set(), set()
    cum = 0
    for g in groups:
        if cum < tr_target:
            tr_g.add(g)
        elif cum < va_target:
            va_g.add(g)
        else:
            te_g.add(g)
        cum += sizes[g]
    return (
        df[df[group_col].isin(tr_g)].reset_index(drop=True),
        df[df[group_col].isin(va_g)].reset_index(drop=True),
        df[df[group_col].isin(te_g)].reset_index(drop=True),
    )


def overlap_stats(tr: pd.DataFrame, te: pd.DataFrame) -> Dict[str, int]:
    tr_smi, te_smi = set(tr["smiles"]), set(te["smiles"])
    tr_scaf = {s for s in tr["scaffold"].fillna("") if s}
    te_scaf = {s for s in te["scaffold"].fillna("") if s}
    return {
        "row_overlap_pdb_id": len(set(tr["pdb_id"]) & set(te["pdb_id"])),
        "unique_smiles_overlap": len(tr_smi & te_smi),
        "test_rows_with_smiles_in_train": int(te["smiles"].isin(tr_smi).sum()),
        "unique_nonempty_scaffold_overlap": len(tr_scaf & te_scaf),
        "test_rows_with_nonempty_scaffold_in_train": int(te["scaffold"].fillna("").isin(tr_scaf).sum()),
    }


def run_split_benchmark(name: str, tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, X_map: Dict[str, np.ndarray]) -> Dict:
    print(f"\n--- Split: {name} (train={len(tr)}, val={len(va)}, test={len(te)}) ---", flush=True)
    ov = overlap_stats(tr, te)
    print(f"  Overlap train<->test: {ov}", flush=True)

    X_tr = np.vstack([X_map[s] for s in tr["smiles"]])
    X_va = np.vstack([X_map[s] for s in va["smiles"]])
    X_te = np.vstack([X_map[s] for s in te["smiles"]])
    y_tr = tr["pAff"].to_numpy(dtype=np.float32)
    y_va = va["pAff"].to_numpy(dtype=np.float32)
    y_te = te["pAff"].to_numpy(dtype=np.float32)

    # 1. Train-mean baseline
    tm_pred = np.full_like(y_te, float(y_tr.mean()))
    tm_metrics = ts2.regression_metrics(y_te, tm_pred)

    # 2. RandomForest (tune on val ONLY, seed=0)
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
    rf_test_seeds = []
    for sd in SEEDS:
        m = RandomForestRegressor(random_state=sd, n_jobs=-1, **best_rf_p)
        m.fit(X_tr, y_tr)
        rf_test_seeds.append(ts2.regression_metrics(y_te, m.predict(X_te)))
    rf_sum = ts2.summarize_seeds(rf_test_seeds)
    print(f"  RF test (5 seeds): r={rf_sum['pearson_r']['mean']:.4f}±{rf_sum['pearson_r']['std']:.4f}, rho={rf_sum['spearman_rho']['mean']:.4f}, RMSE={rf_sum['rmse']['mean']:.4f}, MAE={rf_sum['mae']['mean']:.4f}", flush=True)

    # 3. Ligand-only MLP (tune on val ONLY, seed=0)
    mlp_grid = [
        {"hidden": 512, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4},
        {"hidden": 256, "dropout": 0.4, "lr": 5e-4, "weight_decay": 5e-4},
    ]
    best_mlp_p, best_mlp_rmse = mlp_grid[0], float("inf")
    for p in mlp_grid:
        _, val_rmse, _ = ts2.train_mlp_one(X_tr, y_tr, X_va, y_va, seed=0, max_epochs=40, **p)
        if val_rmse < best_mlp_rmse:
            best_mlp_rmse, best_mlp_p = val_rmse, p
    mlp_test_seeds = []
    for sd in SEEDS:
        model, _, _ = ts2.train_mlp_one(X_tr, y_tr, X_va, y_va, seed=sd, max_epochs=40, **best_mlp_p)
        preds = ts2.predict_mlp(model, X_te)
        mlp_test_seeds.append(ts2.regression_metrics(y_te, preds))
    mlp_sum = ts2.summarize_seeds(mlp_test_seeds)
    print(f"  MLP test (5 seeds): r={mlp_sum['pearson_r']['mean']:.4f}±{mlp_sum['pearson_r']['std']:.4f}, rho={mlp_sum['spearman_rho']['mean']:.4f}, RMSE={mlp_sum['rmse']['mean']:.4f}, MAE={mlp_sum['mae']['mean']:.4f}", flush=True)

    return {
        "counts": {"train": len(tr), "val": len(va), "test": len(te)},
        "train_test_overlap": ov,
        "train_mean_baseline": tm_metrics,
        "random_forest": {"selected_params": best_rf_p, "test_summary": rf_sum},
        "ligand_only_mlp": {"selected_params": best_mlp_p, "test_summary": mlp_sum},
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    tr_scaf = pd.read_csv(DATA_DIR / "train.csv")
    va_scaf = pd.read_csv(DATA_DIR / "val.csv")
    te_scaf = pd.read_csv(DATA_DIR / "test.csv")
    all_df = pd.concat([tr_scaf, va_scaf, te_scaf], ignore_index=True)
    print(f"Loaded {len(all_df)} Kd/Ki rows from processed_v2/.", flush=True)

    # Precompute Morgan FP map once for all unique SMILES
    uniq_smis = all_df["smiles"].unique().tolist()
    X_uniq = ts2.featurize_smiles(uniq_smis)
    X_map = {s: X_uniq[i] for i, s in enumerate(uniq_smis)}

    # (a) Random row split (seed=42, 80/10/10)
    idx = list(range(len(all_df)))
    random.Random(SEED).shuffle(idx)
    n1, n2 = int(0.8 * len(all_df)), int(0.9 * len(all_df))
    tr_rand = all_df.iloc[idx[:n1]].reset_index(drop=True)
    va_rand = all_df.iloc[idx[n1:n2]].reset_index(drop=True)
    te_rand = all_df.iloc[idx[n2:]].reset_index(drop=True)

    # (c) Protein-level split via SEQRES 3-mer Jaccard greedy clustering
    print("Extracting SEQRES sequences from *_protein.pdb...", flush=True)
    seqs = [extract_longest_chain_seq(find_protein_pdb(pid)) for pid in all_df["pdb_id"]]
    n_missing = sum(1 for s in seqs if len(s) < KMER_K)
    seq_to_cid, n_clusters = cluster_sequences_kmer_jaccard(seqs, k=KMER_K, thresh=JACCARD_THRESH)
    cids = [seq_to_cid.get(s, -(i + 1)) for i, s in enumerate(seqs)]
    all_prot = all_df.copy()
    all_prot["protein_cluster"] = cids
    print(f"Protein clustering: {len(set(seqs))} unique seqs -> {n_clusters} clusters (k={KMER_K}, Jaccard>={JACCARD_THRESH}; {n_missing} short/missing seqs assigned singleton clusters).", flush=True)
    tr_prot, va_prot, te_prot = assign_groups_80_10_10(all_prot, "protein_cluster", seed=SEED)

    res_rand = run_split_benchmark("random_row", tr_rand, va_rand, te_rand, X_map)
    res_scaf = run_split_benchmark("murcko_scaffold", tr_scaf, va_scaf, te_scaf, X_map)
    res_prot = run_split_benchmark("protein_cluster_3mer_jaccard", tr_prot, va_prot, te_prot, X_map)

    # Leakage-inflation table
    inflation = {}
    for mdl in ("random_forest", "ligand_only_mlp"):
        inflation[mdl] = {}
        for met in ("pearson_r", "spearman_rho", "rmse", "mae"):
            r_v = res_rand[mdl]["test_summary"][met]["mean"]
            s_v = res_scaf[mdl]["test_summary"][met]["mean"]
            p_v = res_prot[mdl]["test_summary"][met]["mean"]
            inflation[mdl][met] = {
                "random_minus_scaffold": round(r_v - s_v, 4),
                "scaffold_minus_protein": round(s_v - p_v, 4),
                "random_minus_protein": round(r_v - p_v, 4),
            }

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = [("Random row", res_rand), ("Murcko scaffold", res_scaf), ("Protein cluster\n(3-mer J≥0.15)", res_prot)]
    x = np.arange(len(splits))
    w = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, met, ylab in ((ax1, "pearson_r", "Test Pearson r"), (ax2, "rmse", "Test RMSE (pAff)")):
        rf_m = [s[1]["random_forest"]["test_summary"][met]["mean"] for s in splits]
        rf_s = [s[1]["random_forest"]["test_summary"][met]["std"] for s in splits]
        ml_m = [s[1]["ligand_only_mlp"]["test_summary"][met]["mean"] for s in splits]
        ml_s = [s[1]["ligand_only_mlp"]["test_summary"][met]["std"] for s in splits]
        ax.bar(x - w / 2, rf_m, w, yerr=rf_s, capsize=4, label="RandomForest")
        ax.bar(x + w / 2, ml_m, w, yerr=ml_s, capsize=4, label="Ligand-only MLP")
        ax.set_xticks(x)
        ax.set_xticklabels([s[0] for s in splits])
        ax.set_ylabel(ylab)
        ax.set_title(f"{ylab} Across Splits (5 seeds)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)

    payload = {
        "experiment": "E1_split_comparison",
        "dataset": "processed_v2 exact Kd/Ki (n=9,960)",
        "seed": SEED,
        "model_seeds": SEEDS,
        "protein_clustering_method": {
            "tool": "pure-Python greedy clustering (no mmseqs/cd-hit/blastp installed locally)",
            "sequence_source": "longest chain SEQRES from *_protein.pdb (fallback: CA ATOM residues)",
            "kmer_k": KMER_K,
            "jaccard_threshold": JACCARD_THRESH,
            "n_unique_sequences": len(set(seqs)),
            "n_clusters": n_clusters,
            "n_missing_or_short_seqs": n_missing,
        },
        "elapsed_seconds": round(time.time() - t0, 1),
        "splits": {
            "random_row": res_rand,
            "murcko_scaffold": res_scaf,
            "protein_cluster_3mer_jaccard": res_prot,
        },
        "leakage_inflation": inflation,
        "figure": "docs/figures_v3/split_comparison.png",
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} and {OUT_PNG} in {payload['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
