"""
EXP-4: Protein-Pocket-Aware Affinity Baseline (RF-Score-style element-pair counts within 12 A).
Compares:
  1. Ligand-only RandomForest (Morgan FP 2048, r=2)
  2. Pocket-only interaction-feature RandomForest (36 element-pair counts <= 12 A)
  3. Combined ligand FP + pocket interaction-feature RandomForest
Evaluated across BOTH Bemis-Murcko scaffold split and protein-cluster proxy split (5 seeds each),
with 1,000-resample bootstrap 95% CIs and molecule-level paired Wilcoxon tests.

Writes strictly to scripts/results_v4/rfscore_baseline.{json,md}.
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
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_scorer_v2 as ts2  # noqa: E402
import run_e1_split_comparison_v3 as e1  # noqa: E402

V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
PDB_BASE = ROOT / "backend" / "app" / "data" / "pdbbind" / "general-set"
BUCKETS = [PDB_BASE / "1981-2000", PDB_BASE / "2001-2010", PDB_BASE / "2011-2019"]
OUT_DIR = ROOT / "scripts" / "results_v4"

# Standard RF-Score v1 element-pair sets (Ballester & Mitchell, 2010 style: 9 ligand x 4 protein = 36 features)
LIG_ELS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
PROT_ELS = ["C", "N", "O", "S"]
CUTOFF = 12.0
SEEDS = [0, 1, 2, 3, 4]
RF_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"}


def find_complex_paths(pdb_id: str) -> Tuple[Path | None, Path | None]:
    for b in BUCKETS:
        pp = b / pdb_id / f"{pdb_id}_protein.pdb"
        lp = b / pdb_id / f"{pdb_id}_ligand.sdf"
        if pp.exists() and lp.exists():
            return pp, lp
    return None, None


def extract_rfscore_features(pdb_id: str) -> Tuple[np.ndarray | None, str | None]:
    pp, lp = find_complex_paths(pdb_id)
    if pp is None or lp is None:
        return None, "missing_file"
    mol = Chem.MolFromMolFile(str(lp), removeHs=True, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None, "invalid_ligand_sdf"
    conf = mol.GetConformer()
    lig_coords = {el: [] for el in LIG_ELS}
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if sym in lig_coords:
            p = conf.GetAtomPosition(a.GetIdx())
            lig_coords[sym].append([p.x, p.y, p.z])

    prot_coords = {el: [] for el in PROT_ELS}
    with pp.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("ATOM"):
                el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
                if el in prot_coords:
                    prot_coords[el].append([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ])
    if all(len(v) == 0 for v in prot_coords.values()):
        return None, "no_valid_protein_atoms"

    feat = np.zeros(len(LIG_ELS) * len(PROT_ELS), dtype=np.float32)
    idx = 0
    for le in LIG_ELS:
        lc = lig_coords[le]
        if not lc:
            idx += len(PROT_ELS)
            continue
        la = np.asarray(lc, dtype=np.float32)
        for pe in PROT_ELS:
            pc = prot_coords[pe]
            if pc:
                pa = np.asarray(pc, dtype=np.float32)
                d = cdist(la, pa)
                feat[idx] = float((d <= CUTOFF).sum())
            idx += 1
    return feat, None


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "pearson_r": round(float(pearsonr(y_true, y_pred)[0]), 4),
        "spearman_rho": round(float(spearmanr(y_true, y_pred)[0]), 4),
        "rmse": round(float(math.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rs, rmses = [], []
    for _ in range(n_boot):
        ii = rng.integers(0, n, size=n)
        yt, yp = y_true[ii], y_pred[ii]
        if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
            rs.append(float(pearsonr(yt, yp)[0]))
        rmses.append(float(math.sqrt(mean_squared_error(yt, yp))))
    return {
        "pearson_r_95ci": [round(float(np.percentile(rs, 2.5)), 4), round(float(np.percentile(rs, 97.5)), 4)],
        "rmse_95ci": [round(float(np.percentile(rmses, 2.5)), 4), round(float(np.percentile(rmses, 97.5)), 4)],
    }


def eval_split(name: str, tr_idx: np.ndarray, te_idx: np.ndarray, X_lig: np.ndarray, X_poc: np.ndarray, y: np.ndarray) -> Dict:
    X_comb = np.hstack([X_lig, X_poc])
    out = {"counts": {"train": int(len(tr_idx)), "test": int(len(te_idx))}, "models": {}}
    mean_preds = {}
    for mname, X in (("ligand_only_rf", X_lig), ("pocket_only_rf", X_poc), ("combined_lig_pocket_rf", X_comb)):
        seed_m, seed_p = [], []
        for sd in SEEDS:
            rf = RandomForestRegressor(random_state=sd, n_jobs=-1, **RF_PARAMS)
            rf.fit(X[tr_idx], y[tr_idx])
            p = rf.predict(X[te_idx])
            seed_p.append(p)
            seed_m.append(metrics(y[te_idx], p))
        mp = np.mean(seed_p, axis=0)
        mean_preds[mname] = mp
        summ = {
            k: {"mean": round(float(np.mean([x[k] for x in seed_m])), 4),
                "std": round(float(np.std([x[k] for x in seed_m], ddof=1)), 4)}
            for k in ("pearson_r", "spearman_rho", "rmse", "mae")
        }
        out["models"][mname] = {
            "test_summary": summ,
            "bootstrap_95ci_mean_pred": bootstrap_ci(y[te_idx], mp),
        }
        print(f"  [{name} | {mname}] r={summ['pearson_r']['mean']}±{summ['pearson_r']['std']} rho={summ['spearman_rho']['mean']} RMSE={summ['rmse']['mean']}", flush=True)

    # Paired Wilcoxon tests vs ligand-only RF on mean-over-seed absolute errors
    ae_lig = np.abs(y[te_idx] - mean_preds["ligand_only_rf"])
    ae_poc = np.abs(y[te_idx] - mean_preds["pocket_only_rf"])
    ae_cmb = np.abs(y[te_idx] - mean_preds["combined_lig_pocket_rf"])
    w_pl, p_pl = wilcoxon(ae_lig, ae_poc)
    w_cl, p_cl = wilcoxon(ae_lig, ae_cmb)
    out["paired_wilcoxon_vs_ligand_only"] = {
        "pocket_only_vs_ligand_only": {"W": round(float(w_pl), 2), "p_value": float(f"{p_pl:.4e}")},
        "combined_vs_ligand_only": {"W": round(float(w_cl), 2), "p_value": float(f"{p_cl:.4e}")},
    }
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(V2_DATA / "train.csv")
    va_df = pd.read_csv(V2_DATA / "val.csv")
    te_df = pd.read_csv(V2_DATA / "test.csv")
    tr_df["orig_split"] = "train"
    va_df["orig_split"] = "val"
    te_df["orig_split"] = "test"
    all_df = pd.concat([tr_df, va_df, te_df], ignore_index=True)

    print(f"Extracting 36 RF-Score element-pair features (cutoff={CUTOFF} A) for {len(all_df)} complexes...", flush=True)
    poc_feats = []
    valid_mask = []
    fail_reasons: Dict[str, int] = {}
    for i, pid in enumerate(all_df["pdb_id"], start=1):
        if i % 1500 == 0:
            print(f"  extracted {i}/{len(all_df)} ({time.time()-t0:.1f}s)", flush=True)
        fv, err = extract_rfscore_features(pid)
        if fv is None:
            fail_reasons[err or "unknown"] = fail_reasons.get(err or "unknown", 0) + 1
            valid_mask.append(False)
        else:
            poc_feats.append(fv)
            valid_mask.append(True)

    valid_mask_arr = np.asarray(valid_mask, dtype=bool)
    df_v = all_df[valid_mask_arr].reset_index(drop=True)
    X_poc = np.vstack(poc_feats)
    X_lig = ts2.featurize_smiles(df_v["smiles"].tolist())
    y = df_v["pAff"].to_numpy(dtype=np.float32)
    print(f"Coverage: {len(df_v)}/{len(all_df)} valid | failures={fail_reasons} ({time.time()-t0:.1f}s)", flush=True)

    # 1. Murcko scaffold split (reuse exact processed_v2 assignment)
    scaf_tr = np.where(df_v["orig_split"] == "train")[0]
    scaf_te = np.where(df_v["orig_split"] == "test")[0]
    res_scaf = eval_split("murcko_scaffold", scaf_tr, scaf_te, X_lig, X_poc, y)

    # 2. Protein-cluster proxy split (same SEQRES 3-mer Jaccard >= 0.15 method as E1)
    seqs = [e1.extract_longest_chain_seq(e1.find_protein_pdb(pid)) for pid in df_v["pdb_id"]]
    seq_to_cid, n_clusters = e1.cluster_sequences_kmer_jaccard(seqs, k=3, thresh=0.15)
    df_v["protein_cluster"] = [seq_to_cid.get(s, -(i + 1)) for i, s in enumerate(seqs)]
    p_tr_df, _, p_te_df = e1.assign_groups_80_10_10(df_v.reset_index().rename(columns={"index": "row_idx"}), "protein_cluster", seed=42)
    prot_tr = p_tr_df["row_idx"].to_numpy()
    prot_te = p_te_df["row_idx"].to_numpy()
    res_prot = eval_split("protein_cluster_proxy", prot_tr, prot_te, X_lig, X_poc, y)

    payload = {
        "experiment": "EXP-4_rfscore_pocket_aware_baseline",
        "environment": {"os": platform.platform(), "python": sys.version.split()[0], "rdkit": rdkit.__version__},
        "cutoff_angstrom": CUTOFF,
        "ligand_elements": LIG_ELS,
        "protein_elements": PROT_ELS,
        "n_pocket_features": X_poc.shape[1],
        "rf_params": RF_PARAMS,
        "seeds": SEEDS,
        "coverage": {"valid_complexes": len(df_v), "total_complexes": len(all_df), "failures": fail_reasons},
        "protein_proxy_clusters": n_clusters,
        "elapsed_seconds": round(time.time() - t0, 2),
        "splits": {"murcko_scaffold": res_scaf, "protein_cluster_proxy": res_prot},
        "caveat": (
            "Pocket-cluster split uses a greedy 3-mer Jaccard >= 0.15 proxy (not alignment-based 30% sequence identity). "
            "Including pocket element-pair counts does NOT by itself establish a validated structure-based predictor."
        ),
    }
    (OUT_DIR / "rfscore_baseline.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# EXP-4 — RF-Score-Style Protein-Pocket-Aware Affinity Baseline",
        "",
        f"**Coverage:** `{len(df_v)}/{len(all_df)}` valid complexes | **Failures:** `{fail_reasons}` | **Runtime:** `{payload['elapsed_seconds']}s`",
        f"**Features:** `36` heavy-atom pair counts (`{LIG_ELS}` × `{PROT_ELS}`, cutoff `{CUTOFF} Å`) | **Seeds:** `{SEEDS}`",
        "",
        "| Split | Model | Pearson `r` (95% CI) | Spearman `ρ` | RMSE (95% CI) | MAE |",
        "| --- | --- | --- | ---: | --- | ---: |",
    ]
    for sp_lbl, sp_res in (("Murcko scaffold", res_scaf), ("Protein-cluster proxy", res_prot)):
        for mname, mr in sp_res["models"].items():
            ts = mr["test_summary"]
            ci = mr["bootstrap_95ci_mean_pred"]
            md.append(f"| {sp_lbl} | `{mname}` | {ts['pearson_r']['mean']} ± {ts['pearson_r']['std']} {ci['pearson_r_95ci']} | {ts['spearman_rho']['mean']} | {ts['rmse']['mean']} ± {ts['rmse']['std']} {ci['rmse_95ci']} | {ts['mae']['mean']} |")
    md += [
        "",
        "## Paired Wilcoxon vs. Ligand-Only RF",
        f"- **Scaffold:** pocket-only `p = {res_scaf['paired_wilcoxon_vs_ligand_only']['pocket_only_vs_ligand_only']['p_value']}`, combined `p = {res_scaf['paired_wilcoxon_vs_ligand_only']['combined_vs_ligand_only']['p_value']}`.",
        f"- **Protein-cluster proxy:** pocket-only `p = {res_prot['paired_wilcoxon_vs_ligand_only']['pocket_only_vs_ligand_only']['p_value']}`, combined `p = {res_prot['paired_wilcoxon_vs_ligand_only']['combined_vs_ligand_only']['p_value']}`.",
        "",
        f"> **Caveat:** {payload['caveat']}",
    ]
    (OUT_DIR / "rfscore_baseline.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"EXP-4 DONE in {payload['elapsed_seconds']}s -> {OUT_DIR / 'rfscore_baseline.json'}")


if __name__ == "__main__":
    main()
