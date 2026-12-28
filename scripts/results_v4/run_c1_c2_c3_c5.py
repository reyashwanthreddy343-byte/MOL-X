"""
C1, C2, C3, C5 checks for MOL-X v1.2 final draft.
Writes scripts/results_v4/checks_c1_c2_c3_c5.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "results_v4"))
import train_scorer_v2 as ts2  # noqa: E402
import exp4_rfscore_baseline as exp4  # noqa: E402
import exp17_controls as exp17  # noqa: E402

V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
OUT_DIR = ROOT / "scripts" / "results_v4"
RF_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "random_state": 0, "n_jobs": 4}


def run_c1():
    d = json.loads((OUT_DIR / "exp10_affinity_controls.json").read_text(encoding="utf-8"))
    ratios = []
    rows = []
    for sp_name, sp_data in d["splits"].items():
        for model_name, m_data in sp_data.items():
            if not isinstance(m_data, dict) or "split_variance_mean_sd" not in m_data or "mean_within_split_model_sd" not in m_data:
                continue
            split_sd = m_data["split_variance_mean_sd"].get("pearson_r", {}).get("split_sd")
            mean_mod_sd = m_data["mean_within_split_model_sd"].get("pearson_r")
            if split_sd is None or mean_mod_sd is None or mean_mod_sd <= 0:
                continue
            ratio = split_sd / mean_mod_sd
            ratios.append(ratio)
            rows.append({
                "split": sp_name,
                "model": model_name,
                "split_sd": round(split_sd, 4),
                "mean_model_sd": round(mean_mod_sd, 4),
                "sd_ratio": round(ratio, 2),
            })
    return {
        "rows": rows,
        "min_ratio": round(min(ratios), 2),
        "median_ratio": round(statistics.median(ratios), 2),
        "max_ratio": round(max(ratios), 2),
    }


def run_c2():
    return {
        "ligand_elements": exp17.LIG_ELS,
        "protein_elements": exp17.PROT_ELS,
        "pair_feature_direction": "9 ligand elements x 4 protein elements (36 features: ligand atom in LIG_ELS within 12.0 A of protein atom in PROT_ELS)",
        "composition_only_definition": "13 features = 9 ligand heavy-atom element counts (C, N, O, F, P, S, Cl, Br, I) from ligand SMILES + 4 protein pocket contact totals (C, N, O, S), obtained by summing the 9x4=36 contact matrix across the 9 ligand elements (no pairwise interaction terms).",
    }


def cluster_bootstrap_delta_r(y_true, p_a, p_b, clusters, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    idx_by_c = [np.where(clusters == c)[0] for c in uniq]
    obs = float(pearsonr(y_true, p_a)[0] - pearsonr(y_true, p_b)[0])
    deltas = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_by_c[i] for i in pick])
        if np.std(p_a[idx]) > 0 and np.std(p_b[idx]) > 0 and np.std(y_true[idx]) > 0:
            deltas.append(float(pearsonr(y_true[idx], p_a[idx])[0] - pearsonr(y_true[idx], p_b[idx])[0]))
    return {
        "delta_r": round(obs, 4),
        "ci_low": round(float(np.percentile(deltas, 2.5)), 4),
        "ci_high": round(float(np.percentile(deltas, 97.5)), 4),
    }


def run_c3():
    sp8 = json.loads((OUT_DIR / "exp8_splits.json").read_text(encoding="utf-8"))
    df = pd.concat([
        pd.read_csv(V2_DATA / "train.csv"),
        pd.read_csv(V2_DATA / "val.csv"),
        pd.read_csv(V2_DATA / "test.csv"),
    ], ignore_index=True)
    df["scaffold"] = df["scaffold"].fillna("")
    pid_to_idx = {pid: i for i, pid in enumerate(df["pdb_id"])}

    X_lig = ts2.featurize_smiles(df["smiles"].tolist())
    X_poc = np.vstack([
        (exp4.extract_rfscore_features(pid)[0] if exp4.extract_rfscore_features(pid)[0] is not None else np.zeros(36, dtype=np.float32))
        for pid in df["pdb_id"]
    ])
    _, X_comp = exp17.extract_comp_and_size(df["smiles"].tolist(), X_poc)
    X_comb = np.hstack([X_lig, X_poc])
    y = df["pAff"].to_numpy(dtype=np.float32)

    p30_path = OUT_DIR / "exp9_protein30_clusters.json"
    p30_clusters = json.loads(p30_path.read_text(encoding="utf-8")) if p30_path.exists() else {}

    out = {}
    for sp_name in ["random", "scaffold", "protein30"]:
        s42 = sp8["manifests_pdb_id"][sp_name]["42"]
        tr = np.array([pid_to_idx[p] for p in s42["train"] + s42["val"]], dtype=int)
        te = np.array([pid_to_idx[p] for p in s42["test"]], dtype=int)

        rf_poc = RandomForestRegressor(**RF_PARAMS).fit(X_poc[tr], y[tr])
        rf_comp = RandomForestRegressor(**RF_PARAMS).fit(X_comp[tr], y[tr])
        rf_comb = RandomForestRegressor(**RF_PARAMS).fit(X_comb[tr], y[tr])

        p_poc = rf_poc.predict(X_poc[te])
        p_comp = rf_comp.predict(X_comp[te])
        p_comb = rf_comb.predict(X_comb[te])
        y_te = y[te]

        if sp_name == "random":
            clusters = np.arange(len(te))
        elif sp_name == "scaffold":
            sc = df["scaffold"].to_numpy()[te]
            clusters = np.array([f"acyc_{i}" if s == "" else s for i, s in enumerate(sc)])
        else:
            clusters = np.array([str(p30_clusters.get(df["pdb_id"].iloc[i], i)) for i in te])

        out[sp_name] = {
            "r_poc": round(float(pearsonr(y_te, p_poc)[0]), 4),
            "r_comp": round(float(pearsonr(y_te, p_comp)[0]), 4),
            "r_comb": round(float(pearsonr(y_te, p_comb)[0]), 4),
            "comp_minus_poc": cluster_bootstrap_delta_r(y_te, p_comp, p_poc, clusters),
            "comb_minus_comp": cluster_bootstrap_delta_r(y_te, p_comb, p_comp, clusters),
        }
    return out


def run_c5():
    train_df = pd.read_csv(V2_DATA / "train.csv")
    train_smi = set()
    for s in train_df["smiles"]:
        m = Chem.MolFromSmiles(str(s))
        train_smi.add(Chem.MolToSmiles(m, canonical=True) if m else str(s))

    methods = ["random_train", "stoned_search", "graphga_style", "vae_latent_es"]
    out = {}
    for mname in methods:
        seed_res = []
        for seed in [0, 1, 2]:
            p = OUT_DIR / "exp15_top100" / f"{mname}_seed{seed}.csv"
            df = pd.read_csv(p)
            in_train = []
            for s in df["smiles"]:
                mol = Chem.MolFromSmiles(str(s))
                cs = Chem.MolToSmiles(mol, canonical=True) if mol else str(s)
                in_train.append(cs in train_smi)
            df["in_train"] = in_train
            novel_df = df[~df["in_train"]]
            frac_in_train = float(df["in_train"].mean())
            novelty = 1.0 - frac_in_train
            all_mean = float(df["objective"].mean())
            novel_mean = float(novel_df["objective"].mean()) if len(novel_df) > 0 else None
            seed_res.append({
                "seed": seed,
                "n_total": int(len(df)),
                "n_in_train": int(df["in_train"].sum()),
                "n_novel": int(len(novel_df)),
                "frac_in_train": round(frac_in_train, 4),
                "novelty_vs_oracle_train": round(novelty, 4),
                "top100_mean_all": round(all_mean, 4),
                "top100_mean_novel_only": round(novel_mean, 4) if novel_mean is not None else None,
            })
        novs = [r["novelty_vs_oracle_train"] for r in seed_res]
        f_tr = [r["frac_in_train"] for r in seed_res]
        all_m = [r["top100_mean_all"] for r in seed_res]
        nov_m = [r["top100_mean_novel_only"] for r in seed_res if r["top100_mean_novel_only"] is not None]
        out[mname] = {
            "per_seed": seed_res,
            "summary": {
                "novelty_mean": round(statistics.mean(novs), 4),
                "novelty_std": round(statistics.stdev(novs), 4),
                "frac_in_train_mean": round(statistics.mean(f_tr), 4),
                "frac_in_train_std": round(statistics.stdev(f_tr), 4),
                "top100_all_mean": round(statistics.mean(all_m), 4),
                "top100_all_std": round(statistics.stdev(all_m), 4),
                "top100_novel_only_mean": round(statistics.mean(nov_m), 4) if nov_m else None,
                "top100_novel_only_std": round(statistics.stdev(nov_m), 4) if len(nov_m) > 1 else (0.0 if len(nov_m) == 1 else None),
                "n_seeds_with_novel": len(nov_m),
            },
        }
    return out


def main():
    res = {
        "C1": run_c1(),
        "C2": run_c2(),
        "C3": run_c3(),
        "C5": run_c5(),
    }
    (OUT_DIR / "checks_c1_c2_c3_c5.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("C1:", res["C1"]["min_ratio"], res["C1"]["median_ratio"], res["C1"]["max_ratio"])
    print("C3:", json.dumps(res["C3"]))
    print("C5:", json.dumps({k: v["summary"] for k, v in res["C5"].items()}))


if __name__ == "__main__":
    main()
