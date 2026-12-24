"""
scripts/evaluate_baselines.py
=============================
Evaluates the ACTUAL generated SMILES produced by the SELFIES GRU VAE v3
(scripts/results_v2/generated_v3_seed{0,1,2}.csv) against the train/val/test
sets of backend/app/data/processed_v2/generator_smiles.csv.

Removes all legacy sampling of training_smiles as "generated".
Saves results to scripts/results_v2/evaluate_baselines_v2.json.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import Descriptors, QED
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

RDLogger.DisableLog("rdApp.*")

SA_DIR = Path(RDConfig.RDContribDir) / "SA_Score"
sys.path.insert(0, str(SA_DIR))
import sascorer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "backend" / "app" / "data" / "processed_v2" / "generator_smiles.csv"
RES_DIR = ROOT / "scripts" / "results_v2"
OUT_JSON = RES_DIR / "evaluate_baselines_v2.json"

SEEDS = [0, 1, 2]
INTDIV_SAMPLE = 500


def kl_1d(p: np.ndarray, q: np.ndarray, bins: int = 50) -> float:
    combined = np.concatenate([p, q])
    lo, hi = float(combined.min()), float(combined.max())
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    ph, _ = np.histogram(p, bins=edges)
    qh, _ = np.histogram(q, bins=edges)
    eps = 1e-8
    ph = (ph + eps) / (ph.sum() + eps * bins)
    qh = (qh + eps) / (qh.sum() + eps * bins)
    return float(np.sum(ph * np.log(ph / qh)))


def evaluate_file(
    gen_csv: Path,
    train_canon: set,
    valtest_canon: set,
    train_scafs: set,
    train_props: Dict[str, np.ndarray],
    seed: int,
) -> Dict:
    raw = pd.read_csv(gen_csv)["smiles"].fillna("").tolist()
    n_total = len(raw)
    valid_canon, valid_mols = [], []
    in_ha = 0
    for s in raw:
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() == 0:
            continue
        c = Chem.MolToSmiles(m, canonical=True)
        valid_canon.append(c)
        valid_mols.append(m)
        if 5 <= m.GetNumHeavyAtoms() <= 60:
            in_ha += 1

    uniq_map: Dict[str, Chem.Mol] = {}
    for c, m in zip(valid_canon, valid_mols):
        if c not in uniq_map:
            uniq_map[c] = m
    uniq = list(uniq_map.keys())
    scafs = set()
    qeds, sas, mws, lps = [], [], [], []
    for s in uniq:
        m = uniq_map[s]
        scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        qeds.append(float(QED.qed(m)))
        mws.append(float(Descriptors.MolWt(m)))
        lps.append(float(Descriptors.MolLogP(m)))
        sas.append(float(sascorer.calculateScore(m)))

    rng = random.Random(seed)
    sub = uniq if len(uniq) <= INTDIV_SAMPLE else rng.sample(uniq, INTDIV_SAMPLE)
    fpgen = GetMorganGenerator(radius=2, fpSize=2048)
    fps = [fpgen.GetFingerprint(uniq_map[s]) for s in sub]
    dists = []
    for i in range(len(fps) - 1):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        dists.extend([1.0 - x for x in sims])

    return {
        "source_file": str(gen_csv.relative_to(ROOT).as_posix()),
        "seed": seed,
        "n_generated": n_total,
        "n_valid": len(valid_canon),
        "n_unique": len(uniq),
        "validity": round(len(valid_canon) / max(1, n_total), 4),
        "uniqueness": round(len(uniq) / max(1, len(valid_canon)), 4),
        "novelty_vs_train": round(sum(1 for s in uniq if s not in train_canon) / max(1, len(uniq)), 4),
        "novelty_vs_val_test": round(sum(1 for s in uniq if s not in valtest_canon) / max(1, len(uniq)), 4),
        "scaffold_novelty": round(sum(1 for sc in scafs if sc not in train_scafs) / max(1, len(scafs)), 4),
        "internal_diversity": round(float(np.mean(dists)) if dists else 0.0, 4),
        "mean_qed": round(float(np.mean(qeds)), 4),
        "mean_sa": round(float(np.mean(sas)), 4),
        "frac_5_to_60_heavy_atoms": round(in_ha / max(1, len(valid_canon)), 4),
        "property_kl_vs_train": {
            "mw": round(kl_1d(np.array(mws), train_props["mw"]), 4),
            "logp": round(kl_1d(np.array(lps), train_props["logp"]), 4),
            "qed": round(kl_1d(np.array(qeds), train_props["qed"]), 4),
        },
        "fcd": "not computed",
    }


def main() -> None:
    df = pd.read_csv(DATA_CSV)
    tr_df = df[df["split"] == "train"]
    train_smiles = tr_df["smiles"].tolist()
    train_canon = set(train_smiles)
    valtest_canon = set(df[df["split"].isin(["val", "test"])]["smiles"].tolist())
    train_scafs = set(tr_df["scaffold"].dropna().tolist())

    tr_mw, tr_lp, tr_qed = [], [], []
    for s in train_smiles:
        m = Chem.MolFromSmiles(s)
        if m:
            tr_mw.append(float(Descriptors.MolWt(m)))
            tr_lp.append(float(Descriptors.MolLogP(m)))
            tr_qed.append(float(QED.qed(m)))
    train_props = {"mw": np.array(tr_mw), "logp": np.array(tr_lp), "qed": np.array(tr_qed)}

    per_seed = []
    for sd in SEEDS:
        gen_csv = RES_DIR / f"generated_v3_seed{sd}.csv"
        if not gen_csv.exists():
            raise FileNotFoundError(f"Missing generated file: {gen_csv}. Run scripts/train_vae_v3.py first.")
        res = evaluate_file(gen_csv, train_canon, valtest_canon, train_scafs, train_props, sd)
        per_seed.append(res)
        print(f"seed {sd}: val={res['validity']:.4f} uniq={res['uniqueness']:.4f} nov_tr={res['novelty_vs_train']:.4f} scaf_nov={res['scaffold_novelty']:.4f} intdiv={res['internal_diversity']:.4f} QED={res['mean_qed']} SA={res['mean_sa']}")

    summary = {}
    for k in ("validity", "uniqueness", "novelty_vs_train", "novelty_vs_val_test", "scaffold_novelty", "internal_diversity", "mean_qed", "mean_sa", "frac_5_to_60_heavy_atoms"):
        vals = np.array([r[k] for r in per_seed], dtype=np.float64)
        summary[k] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)), 4)}
    summary["fcd"] = "not computed"

    payload = {
        "note": "Evaluates actual SELFIES GRU VAE v3 generated SMILES (generated_v3_seed{0,1,2}.csv); never samples training_smiles as generated.",
        "summary_mean_std": summary,
        "per_seed": per_seed,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
