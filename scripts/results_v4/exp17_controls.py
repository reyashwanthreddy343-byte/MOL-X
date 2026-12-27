"""
A3 / EXP-17: Additional Controls on Canonical Splits (seeds 42-46) + Redocking Reconciliation.
  (a) composition_only_rf: 9 ligand element counts + 4 protein pocket element counts (<=12 A, no pair terms)
  (b) quintile_shuffled_pocket_rf: 36 pocket pair counts shuffled WITHIN ligand heavy-atom-count quintiles
  (c) size_only vs ligand_only paired delta-r with 1,000-resample cluster-bootstrap 95% CI (seed 42)
  (d) partial correlation of Vina score vs pAff controlling heavy-atom count on EXP-11 (n=94)
  (e) redocking reconciliation table: results_v2/redocking.json vs EXP-1R (cause for diff > 0.1 A)

Writes strictly to scripts/results_v4/exp17_controls.json.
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "results_v4"))
import train_scorer_v2 as ts2  # noqa: E402
import exp4_rfscore_baseline as exp4  # noqa: E402

V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
OUT_DIR = ROOT / "scripts" / "results_v4"
RF_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"}
LIG_ELS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
PROT_ELS = ["C", "N", "O", "S"]
MODEL_SEEDS = [0, 1, 2]


def metrics(y_true, y_pred):
    return {
        "pearson_r": float(pearsonr(y_true, y_pred)[0]),
        "spearman_rho": float(spearmanr(y_true, y_pred)[0]),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def partial_corr(x, y, z):
    """Pearson partial correlation r(x, y | z) via OLS residualization."""
    def resid(v, c):
        b, a = np.polyfit(c, v, 1)
        return v - (a + b * c)
    rx, ry = resid(x, z), resid(y, z)
    r, p = pearsonr(rx, ry)
    rho, sp = spearmanr(rx, ry)
    return {"pearson_r": round(float(r), 4), "pearson_p": float(f"{p:.4e}"), "spearman_rho": round(float(rho), 4), "spearman_p": float(f"{sp:.4e}")}


def extract_comp_and_size(smiles_list: List[str], X_poc_36: np.ndarray):
    X_size = np.zeros((len(smiles_list), 4), dtype=np.float32)
    X_lig_el = np.zeros((len(smiles_list), len(LIG_ELS)), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            X_size[i, 0] = float(m.GetNumHeavyAtoms())
            X_size[i, 1] = float(Descriptors.MolWt(m))
            X_size[i, 2] = float(Descriptors.NumRotatableBonds(m))
            X_size[i, 3] = float(Descriptors.TPSA(m))
            for a in m.GetAtoms():
                sym = a.GetSymbol()
                if sym in LIG_ELS:
                    X_lig_el[i, LIG_ELS.index(sym)] += 1.0
    # Marginals of the 9x4 = 36 contact matrix give pocket element contact totals (4 features, no pair interaction)
    X_prot_el = X_poc_36.reshape(-1, len(LIG_ELS), len(PROT_ELS)).sum(axis=1)
    X_comp = np.hstack([X_lig_el, X_prot_el])
    return X_size, X_comp


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp8 = json.loads((OUT_DIR / "exp8_splits.json").read_text(encoding="utf-8"))
    split_seeds = [str(s) for s in sp8["seeds"]]

    df = pd.concat([
        pd.read_csv(V2_DATA / "train.csv"),
        pd.read_csv(V2_DATA / "val.csv"),
        pd.read_csv(V2_DATA / "test.csv"),
    ], ignore_index=True)
    df["scaffold"] = df["scaffold"].fillna("")
    pid_to_idx = {pid: i for i, pid in enumerate(df["pdb_id"])}

    print(f"EXP-17: extracting features for {len(df)} complexes...", flush=True)
    X_lig = ts2.featurize_smiles(df["smiles"].tolist())
    X_poc = np.vstack([
        (exp4.extract_rfscore_features(pid)[0] if exp4.extract_rfscore_features(pid)[0] is not None else np.zeros(36, dtype=np.float32))
        for pid in df["pdb_id"]
    ])
    X_size, X_comp = extract_comp_and_size(df["smiles"].tolist(), X_poc)
    ha = X_size[:, 0]
    y = df["pAff"].to_numpy(dtype=np.float32)
    scaffolds = df["scaffold"].to_numpy()

    # Load EXP-11 partial correlation (d)
    d11_path = OUT_DIR / "exp11_docked_checkpoints.jsonl"
    d11_rows = [json.loads(ln) for ln in d11_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    d11_ok = [r for r in d11_rows if r.get("status") == "ok"]
    vs = np.array([r["vina_score"] for r in d11_ok], dtype=np.float64)
    yp = np.array([r["pAff"] for r in d11_ok], dtype=np.float64)
    hap = np.array([ha[pid_to_idx[r["pdb_id"]]] for r in d11_ok], dtype=np.float64)
    vina_uncond_r, vina_uncond_p = pearsonr(vs, yp)
    vina_partial = partial_corr(vs, yp, hap)
    vina_ha_r, _ = pearsonr(vs, hap)

    # Canonical split controls (a, b, c)
    splits_out = {}
    for sp_name in ("random", "scaffold", "protein30"):
        print(f"  EXP-17 split={sp_name}", flush=True)
        comp_rs, qshuf_rs, size_rs, lig_rs = [], [], [], []
        ci_size_vs_lig = None
        for ss in split_seeds:
            man = sp8["manifests_pdb_id"][sp_name][ss]
            tr = np.array([pid_to_idx[p] for p in man["train"]])
            te = np.array([pid_to_idx[p] for p in man["test"]])
            # Heavy-atom quintiles on train
            q_tr = pd.qcut(ha[tr], q=5, labels=False, duplicates="drop")

            cm, qm, sm, lm = [], [], [], []
            pl_s42, ps_s42 = [], []
            for ms in MODEL_SEEDS:
                rf_c = RandomForestRegressor(random_state=ms, n_jobs=8, **RF_PARAMS).fit(X_comp[tr], y[tr])
                cm.append(metrics(y[te], rf_c.predict(X_comp[te]))["pearson_r"])

                # Quintile-stratified shuffle of pocket features across train rows
                rng = np.random.default_rng(2000 * int(ss) + ms)
                Xp_sh = X_poc[tr].copy()
                for qv in np.unique(q_tr):
                    qi = np.where(q_tr == qv)[0]
                    Xp_sh[qi] = Xp_sh[rng.permutation(qi)]
                rf_q = RandomForestRegressor(random_state=ms, n_jobs=8, **RF_PARAMS).fit(Xp_sh, y[tr])
                qm.append(metrics(y[te], rf_q.predict(X_poc[te]))["pearson_r"])

                if ss == "42":
                    rf_l = RandomForestRegressor(random_state=ms, n_jobs=8, **RF_PARAMS).fit(X_lig[tr], y[tr])
                    rf_s = RandomForestRegressor(random_state=ms, n_jobs=8, **RF_PARAMS).fit(X_size[tr], y[tr])
                    pl = rf_l.predict(X_lig[te])
                    ps = rf_s.predict(X_size[te])
                    pl_s42.append(pl); ps_s42.append(ps)
                    lm.append(metrics(y[te], pl)["pearson_r"])
                    sm.append(metrics(y[te], ps)["pearson_r"])

            comp_rs.append(float(np.mean(cm)))
            qshuf_rs.append(float(np.mean(qm)))
            if ss == "42":
                # Paired cluster-bootstrap CI: size_only minus ligand_only on seed 42
                mp_l, mp_s = np.mean(pl_s42, axis=0), np.mean(ps_s42, axis=0)
                cl = scaffolds[te] if sp_name == "scaffold" else (np.arange(len(te)) if sp_name == "random" else scaffolds[te])
                uniq = np.unique(cl)
                c2i = {c: np.where(cl == c)[0] for c in uniq}
                rng_b = np.random.default_rng(42)
                drs = []
                for _ in range(1000):
                    pk = rng_b.choice(uniq, size=len(uniq), replace=True)
                    ii = np.concatenate([c2i[c] for c in pk])
                    yt, a, b = y[te][ii], mp_s[ii], mp_l[ii]
                    if np.std(yt) > 1e-12 and np.std(a) > 1e-12 and np.std(b) > 1e-12:
                        drs.append(float(pearsonr(yt, a)[0] - pearsonr(yt, b)[0]))
                ci_size_vs_lig = {
                    "seed42_size_minus_ligand_delta_r": round(float(pearsonr(y[te], mp_s)[0] - pearsonr(y[te], mp_l)[0]), 4),
                    "cluster_bootstrap_95ci": [round(float(np.percentile(drs, 2.5)), 4), round(float(np.percentile(drs, 97.5)), 4)],
                    "cluster_unit": "rows" if sp_name == "random" else "scaffold_groups",
                }

        splits_out[sp_name] = {
            "composition_only_rf_pearson_r": {"mean": round(float(np.mean(comp_rs)), 4), "split_sd": round(float(np.std(comp_rs, ddof=1)), 4), "per_seed": [round(x, 4) for x in comp_rs]},
            "quintile_shuffled_pocket_rf_pearson_r": {"mean": round(float(np.mean(qshuf_rs)), 4), "split_sd": round(float(np.std(qshuf_rs, ddof=1)), 4), "per_seed": [round(x, 4) for x in qshuf_rs]},
            "size_vs_ligand_paired_seed42": ci_size_vs_lig,
        }

    # (e) Redocking reconciliation table
    v2_rd = {r["pdb_id"]: r for r in json.loads((ROOT / "scripts/results_v2/redocking.json").read_text())["results"]}
    rep_rd = {r["pdb_id"]: r for r in json.loads((OUT_DIR / "exp1r_docking_repair.json").read_text())["results"]}
    reconcile = []
    for pid in ("1X70", "1IEP", "2B8L", "1HVR"):
        ov, rv = v2_rd[pid], rep_rd[pid]
        diff = round(rv["rmsd_angstrom"] - ov["element_aware_hungarian_rmsd_angstrom"], 4)
        cause = "Within 0.1 A (minor conformer/mapping variation)" if abs(diff) <= 0.1 else (
            "Meeko macrocycle glue pseudo-atoms (G0:2, CG0:2) + legacy Hungarian allowed cross-symmetry atom swaps; exact rdMolAlign.CalcRMS enforces bond connectivity"
            if pid == "1HVR" else "Independent Vina seed-42 re-dock + exact connectivity CalcRMS vs legacy element-only Hungarian matching"
        )
        reconcile.append({
            "pdb_id": pid,
            "v2_hungarian_rmsd": ov["element_aware_hungarian_rmsd_angstrom"],
            "exp1r_calcrms": rv["rmsd_angstrom"],
            "diff_angstrom": diff,
            "crystal_docked_ha_v2": f"{ov['crystal_heavy_atoms']}/{ov['docked_heavy_atoms']}",
            "crystal_docked_ha_exp1r": f"{rv['crystal_heavy_atoms']}/{rv['docked_heavy_atoms_clean']}",
            "cause": cause,
        })
    reconcile.append({
        "pdb_id": "6LU7",
        "v2_hungarian_rmsd": v2_rd["6LU7"]["element_aware_hungarian_rmsd_angstrom"],
        "exp1r_calcrms": None,
        "diff_angstrom": None,
        "crystal_docked_ha_v2": f"{v2_rd['6LU7']['crystal_heavy_atoms']}/{v2_rd['6LU7']['docked_heavy_atoms']}",
        "crystal_docked_ha_exp1r": "excluded (covalent)",
        "cause": "Excluded from non-covalent summary: verified covalent LINK SG CYS A 145 --- C20 PJE C 5 (~1.79 A)",
    })

    payload = {
        "experiment": "EXP-17_additional_controls_and_reconciliation",
        "elapsed_seconds": round(time.time() - t0, 2),
        "composition_feature_note": "9 ligand element counts + 4 protein pocket element contact totals (marginals of the 36-pair matrix, no pair terms)",
        "splits": splits_out,
        "exp11_vina_size_controlled": {
            "n": len(d11_ok),
            "unconditional_vina_vs_pAff_r": round(float(vina_uncond_r), 4),
            "unconditional_vina_vs_pAff_p": float(f"{vina_uncond_p:.4e}"),
            "vina_vs_heavy_atoms_r": round(float(vina_ha_r), 4),
            "partial_vina_vs_pAff_given_ha": vina_partial,
        },
        "redocking_reconciliation": reconcile,
    }
    (OUT_DIR / "exp17_controls.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"EXP-17 done ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
