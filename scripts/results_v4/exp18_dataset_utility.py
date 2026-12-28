"""
EXP-18: External Dataset Utility Comparison (MOL-X Curated & Generated vs. Approved Open-Source Datasets)
===========================================================================================================
Compares MOL-X datasets against approved open-source benchmarks:
  - MOSES (ZINC Clean Leads; approved generative benchmark)
  - MoleculeNet BACE (pIC50; approved binding-affinity benchmark)

Part A: Chemical Quality & Diversity (matched n=9,288, seed=42)
  - MOSES train sample (approved)
  - MOL-X generator_smiles.csv train (curated PDBbind ligands)
  - MOL-X generated_v3_seed0.csv (SELFIES GRU VAE outputs)

Part B: Same Model (Morgan FP 2048 r=2 + RandomForest, 5 seeds 0-4)
  1. Within-dataset Murcko scaffold split (80/10/10):
       - Approved MoleculeNet BACE (pIC50, single-target BACE-1)
       - MOL-X PDBbind Kd/Ki (pAff, multi-target)
       - MOL-X PDBbind IC50 (pIC50, multi-target)
  2. Cross-dataset ZERO-OVERLAP external transfer onto MoleculeNet BACE (pIC50):
       - Frozen RF trained on MOL-X Kd/Ki (all rows)
       - Frozen RF trained on MOL-X IC50 (all rows)
       - In-domain reference: RF trained on BACE train (evaluated on BACE zero-overlap test)

Saves strictly to scripts/results_v4/exp18_dataset_utility.json.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RDLogger.DisableLog("rdApp.*")

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
V2_RES = ROOT / "scripts" / "results_v2"
EXT_DIR = ROOT / "scripts" / "results_v4" / "external_datasets"
OUT_PATH = ROOT / "scripts" / "results_v4" / "exp18_dataset_utility.json"

FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
RF_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "n_jobs": 4}
SEEDS = [0, 1, 2, 3, 4]

_pains_p = FilterCatalog.FilterCatalogParams()
_pains_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS = FilterCatalog.FilterCatalog(_pains_p)

_brenk_p = FilterCatalog.FilterCatalogParams()
_brenk_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK = FilterCatalog.FilterCatalog(_brenk_p)


def canon_and_scaffold(smi: str) -> Tuple[str | None, str]:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None, ""
    cs = Chem.MolToSmiles(m, canonical=True)
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        sc = ""
    return cs, sc


def chemical_profile(smiles_list: List[str], label: str, n_intdiv: int = 500, seed: int = 42) -> Dict:
    mols = []
    scafs = set()
    mws, logps, qeds, sas = [], [], [], []
    lip_ok = pains_ok = brenk_ok = 0
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        mols.append(m)
        mw = Descriptors.MolWt(m)
        lp = Descriptors.MolLogP(m)
        hbd = Descriptors.NumHDonors(m)
        hba = Descriptors.NumHAcceptors(m)
        mws.append(mw)
        logps.append(lp)
        qeds.append(float(QED.qed(m)))
        sas.append(float(sascorer.calculateScore(m)))
        lip_ok += int(mw <= 500 and lp <= 5 and hbd <= 5 and hba <= 10)
        pains_ok += int(not PAINS.HasMatch(m))
        brenk_ok += int(not BRENK.HasMatch(m))
        try:
            scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            pass

    rng = random.Random(seed)
    sub = rng.sample(mols, min(n_intdiv, len(mols)))
    fps = [FP_GEN.GetFingerprint(m) for m in sub]
    sims = []
    for i in range(len(fps)):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]))
    intdiv = float(1.0 - np.mean(sims)) if sims else 0.0
    n = max(len(mols), 1)
    return {
        "label": label,
        "n_valid": len(mols),
        "unique_scaffolds": len(scafs),
        "mw_mean": round(float(np.mean(mws)), 2),
        "mw_std": round(float(np.std(mws)), 2),
        "logp_mean": round(float(np.mean(logps)), 3),
        "qed_mean": round(float(np.mean(qeds)), 4),
        "sa_mean": round(float(np.mean(sas)), 4),
        "lipinski_pass": round(lip_ok / n, 4),
        "pains_clean": round(pains_ok / n, 4),
        "brenk_clean": round(brenk_ok / n, 4),
        "intdiv_500": round(intdiv, 4),
    }


def featurize(smiles_list: List[str]) -> np.ndarray:
    arr = np.zeros((len(smiles_list), 2048), dtype=np.float32)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(str(s))
        if m is not None:
            arr[i] = FP_GEN.GetFingerprintAsNumPy(m)
    return arr


def scaffold_split(df: pd.DataFrame, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups: Dict[str, List[int]] = {}
    for i, sc in enumerate(df["scaffold"].fillna("")):
        groups.setdefault(sc, []).append(i)
    # Put empty scaffold in train like processed_v2
    tr = list(groups.pop("", []))
    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n = len(df)
    va, te = [], []
    for k in keys:
        idxs = groups[k]
        if len(tr) + len(idxs) <= int(0.8 * n):
            tr.extend(idxs)
        elif len(va) + len(idxs) <= int(0.1 * n):
            va.extend(idxs)
        else:
            te.extend(idxs)
    return np.array(tr, dtype=int), np.array(va, dtype=int), np.array(te, dtype=int)


def eval_rf_5seed(X_tr, y_tr, X_te, y_te, label: str) -> Dict:
    rs, rhos, rmses, maes = [], [], [], []
    for s in SEEDS:
        m = RandomForestRegressor(**RF_PARAMS, random_state=s).fit(X_tr, y_tr)
        p = m.predict(X_te)
        rs.append(float(pearsonr(y_te, p)[0]))
        rhos.append(float(spearmanr(y_te, p)[0]))
        rmses.append(float(math.sqrt(mean_squared_error(y_te, p))))
        maes.append(float(mean_absolute_error(y_te, p)))
    return {
        "label": label,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "pearson_r_mean": round(statistics.mean(rs), 4),
        "pearson_r_std": round(statistics.stdev(rs), 4),
        "spearman_rho_mean": round(statistics.mean(rhos), 4),
        "spearman_rho_std": round(statistics.stdev(rhos), 4),
        "rmse_mean": round(statistics.mean(rmses), 4),
        "rmse_std": round(statistics.stdev(rmses), 4),
        "mae_mean": round(statistics.mean(maes), 4),
        "mae_std": round(statistics.stdev(maes), 4),
    }


def main():
    t0 = time.time()
    print("=== Part A: Chemical Quality & Diversity (n=9,288 matched) ===", flush=True)
    gen_pool = pd.read_csv(V2_DATA / "generator_smiles.csv")
    molx_tr_smi = gen_pool[gen_pool["split"] == "train"]["smiles"].tolist()
    n_match = len(molx_tr_smi)

    moses_df = pd.read_csv(EXT_DIR / "moses_dataset_v1.csv")
    moses_tr = moses_df[moses_df["SPLIT"] == "train"]["SMILES"].tolist()
    rng = random.Random(42)
    moses_sample = rng.sample(moses_tr, n_match)

    gen_v3_df = pd.read_csv(V2_RES / "generated_v3_seed0.csv")
    smi_col = "smiles" if "smiles" in gen_v3_df.columns else gen_v3_df.columns[0]
    seen_v3 = []
    seen_set = set()
    for s in gen_v3_df[smi_col].dropna().tolist():
        cs, _ = canon_and_scaffold(s)
        if cs and cs not in seen_set:
            seen_set.add(cs)
            seen_v3.append(cs)
        if len(seen_v3) >= n_match:
            break

    part_a = [
        chemical_profile(moses_sample, "MOSES (approved ZINC Clean Leads)"),
        chemical_profile(molx_tr_smi, "MOL-X PDBbind ligands (curated train)"),
        chemical_profile(seen_v3, "MOL-X generated_v3 (SELFIES GRU VAE)"),
    ]
    for r in part_a:
        print(f"  {r['label']}: n={r['n_valid']} scaf={r['unique_scaffolds']} QED={r['qed_mean']} SA={r['sa_mean']} Lip={r['lipinski_pass']} Brenk={r['brenk_clean']} PAINS={r['pains_clean']} IntDiv={r['intdiv_500']}", flush=True)

    print("\n=== Part B: Downstream RF Utility (5 seeds, Morgan FP 2048 r=2) ===", flush=True)
    # 1. Load MOL-X Kd/Ki (exact processed_v2 scaffold split)
    tr_kd = pd.read_csv(V2_DATA / "train.csv")
    va_kd = pd.read_csv(V2_DATA / "val.csv")
    te_kd = pd.read_csv(V2_DATA / "test.csv")
    df_kd = pd.concat([tr_kd, va_kd, te_kd], ignore_index=True)

    # 2. Load MOL-X IC50
    df_ic50 = pd.read_csv(V2_DATA / "ic50_data.csv")
    if "scaffold" not in df_ic50.columns:
        cs_sc = [canon_and_scaffold(s) for s in df_ic50["smiles"]]
        df_ic50["smiles"] = [c for c, _ in cs_sc]
        df_ic50["scaffold"] = [sc for _, sc in cs_sc]
        df_ic50 = df_ic50.dropna(subset=["smiles"]).reset_index(drop=True)
    ic_tr, _, ic_te = scaffold_split(df_ic50, seed=42)

    # 3. Load approved MoleculeNet BACE (pIC50)
    bace_raw = pd.read_csv(EXT_DIR / "bace.csv")
    bace_smi_col = "mol" if "mol" in bace_raw.columns else "smiles"
    bace_y_col = "pIC50"
    b_rows = []
    for s, yv in zip(bace_raw[bace_smi_col], bace_raw[bace_y_col]):
        cs, sc = canon_and_scaffold(s)
        if cs is not None and pd.notna(yv):
            b_rows.append({"smiles": cs, "scaffold": sc, "pAff": float(yv)})
    df_bace = pd.DataFrame(b_rows)
    b_tr, _, b_te = scaffold_split(df_bace, seed=42)

    X_kd_tr, y_kd_tr = featurize(tr_kd["smiles"].tolist()), tr_kd["pAff"].to_numpy(dtype=np.float32)
    X_kd_te, y_kd_te = featurize(te_kd["smiles"].tolist()), te_kd["pAff"].to_numpy(dtype=np.float32)
    X_kd_all, y_kd_all = featurize(df_kd["smiles"].tolist()), df_kd["pAff"].to_numpy(dtype=np.float32)

    X_ic_all, y_ic_all = featurize(df_ic50["smiles"].tolist()), df_ic50["pAff"].to_numpy(dtype=np.float32)
    X_bace_all, y_bace_all = featurize(df_bace["smiles"].tolist()), df_bace["pAff"].to_numpy(dtype=np.float32)

    within = [
        eval_rf_5seed(X_bace_all[b_tr], y_bace_all[b_tr], X_bace_all[b_te], y_bace_all[b_te], "Approved MoleculeNet BACE (pIC50, scaffold)"),
        eval_rf_5seed(X_kd_tr, y_kd_tr, X_kd_te, y_kd_te, "MOL-X PDBbind Kd/Ki (pAff, scaffold)"),
        eval_rf_5seed(X_ic_all[ic_tr], y_ic_all[ic_tr], X_ic_all[ic_te], y_ic_all[ic_te], "MOL-X PDBbind IC50 (pIC50, scaffold)"),
    ]

    # Cross-dataset zero-overlap external transfer onto MoleculeNet BACE
    molx_smi_all = set(df_kd["smiles"]).union(set(df_ic50["smiles"]))
    molx_scaf_all = set(df_kd["scaffold"].dropna()).union(set(df_ic50["scaffold"].dropna())) - {""}
    zero_mask = np.array([
        (s not in molx_smi_all) and (sc == "" or sc not in molx_scaf_all)
        for s, sc in zip(df_bace["smiles"], df_bace["scaffold"])
    ])
    X_bace_zero, y_bace_zero = X_bace_all[zero_mask], y_bace_all[zero_mask]
    # Also evaluate BACE-train model on the zero-overlap subset of BACE-test for reference
    b_te_zero_idx = [i for i in b_te if zero_mask[i]]

    cross = [
        eval_rf_5seed(X_kd_all, y_kd_all, X_bace_zero, y_bace_zero, "Train: MOL-X Kd/Ki -> Test: Zero-overlap BACE (pIC50)"),
        eval_rf_5seed(X_ic_all, y_ic_all, X_bace_zero, y_bace_zero, "Train: MOL-X IC50  -> Test: Zero-overlap BACE (pIC50)"),
        eval_rf_5seed(X_bace_all[b_tr], y_bace_all[b_tr], X_bace_all[b_te_zero_idx], y_bace_all[b_te_zero_idx], "In-domain ref: BACE train -> BACE zero-overlap test"),
    ]

    for r in within + cross:
        print(f"  {r['label']}: n_tr={r['n_train']} n_te={r['n_test']} r={r['pearson_r_mean']}±{r['pearson_r_std']} rho={r['spearman_rho_mean']}±{r['spearman_rho_std']} RMSE={r['rmse_mean']}±{r['rmse_std']}", flush=True)

    out = {
        "experiment": "EXP-18_dataset_utility_vs_approved_benchmarks",
        "approved_benchmarks": {
            "MOSES": "https://media.githubusercontent.com/media/molecularsets/moses/master/data/dataset_v1.csv",
            "MoleculeNet_BACE": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv",
        },
        "part_a_chemical_quality": part_a,
        "part_b_within_dataset_scaffold": within,
        "part_b_cross_dataset_zero_overlap_bace": {
            "bace_total_rows": int(len(df_bace)),
            "bace_zero_overlap_rows": int(zero_mask.sum()),
            "bace_overlap_removed_rows": int((~zero_mask).sum()),
            "results": cross,
        },
        "caveat": "BACE is a single-target human BACE-1 pIC50 benchmark, whereas PDBbind Kd/Ki and IC50 are multi-target datasets; cross-dataset transfer tests out-of-distribution generalization across both target and assay protocol.",
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nEXP-18 complete -> {OUT_PATH} ({out['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
