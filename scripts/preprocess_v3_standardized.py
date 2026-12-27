"""
scripts/preprocess_v3_standardized.py
=====================================
Experiment E2 Step 1 (additive only; does NOT modify processed_v2/ or results_v2/).

Reads backend/app/data/processed_v2/{train,val,test}.csv and generator_smiles.csv:
  1. Applies RDKit MolStandardize:
       - LargestFragmentChooser
       - Uncharger
       - TautomerEnumerator.Canonicalize
  2. Recomputes canonical SMILES and Bemis-Murcko scaffolds.
  3. Drops duplicates created by standardization WITHIN each split (keeping first
     row for generator_smiles; keeping mean pAff or first row? Let's keep first
     row by pdb_id order and record dropped count honestly).
  4. Checks cross-split SMILES and non-empty scaffold overlap. Any molecule/scaffold
     overlapping across splits is MOVED to train (and counts are recorded).
  5. Asserts ZERO canonical-SMILES overlap and ZERO non-empty scaffold overlap
     across train/val/test.
  6. Writes standardized CSVs and standardization_report.json to
     backend/app/data/processed_v3_std/ and scripts/results_v3/standardized/.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"
OUT_DATA = ROOT / "backend" / "app" / "data" / "processed_v3_std"
OUT_RES = ROOT / "scripts" / "results_v3" / "standardized"


_STD_CACHE: Dict[str, Tuple[str | None, str, int, int]] = {}


def standardize_mol(smi: str, lfc, unch, taut) -> Tuple[str | None, str, int, int]:
    """Returns (std_smiles, scaffold, orig_charge, std_charge)."""
    if smi in _STD_CACHE:
        return _STD_CACHE[smi]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        _STD_CACHE[smi] = (None, "", 0, 0)
        return _STD_CACHE[smi]
    orig_q = int(Chem.GetFormalCharge(m))
    try:
        m = lfc.choose(m)
        m = unch.uncharge(m)
        if m.GetNumHeavyAtoms() <= 60:
            m = taut.Canonicalize(m)
        Chem.SanitizeMol(m)
    except Exception:
        _STD_CACHE[smi] = (None, "", orig_q, orig_q)
        return _STD_CACHE[smi]
    std_q = int(Chem.GetFormalCharge(m))
    std_smi = Chem.MolToSmiles(m, canonical=True)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        scaf = ""
    _STD_CACHE[smi] = (std_smi, scaf, orig_q, std_q)
    return _STD_CACHE[smi]


def charge_dist(charges) -> Dict[str, int]:
    c = Counter(charges)
    return {str(k): int(c[k]) for k in sorted(c.keys())}


def process_main_splits(lfc, unch, taut) -> Dict:
    splits = {}
    orig_charges, std_charges = [], []
    n_changed = 0
    n_failed = 0
    n_total = 0

    for sp in ("train", "val", "test"):
        df = pd.read_csv(IN_DIR / f"{sp}.csv")
        n_total += len(df)
        new_rows = []
        for idx_r, (_, r) in enumerate(df.iterrows(), start=1):
            if idx_r % 1000 == 0:
                print(f"  [{sp}] {idx_r}/{len(df)} (cache={len(_STD_CACHE)})", flush=True)
            std_smi, scaf, oq, sq = standardize_mol(r["smiles"], lfc, unch, taut)
            orig_charges.append(oq)
            if std_smi is None:
                n_failed += 1
                continue
            std_charges.append(sq)
            if std_smi != r["smiles"]:
                n_changed += 1
            row = r.to_dict()
            row["orig_smiles"] = r["smiles"]
            row["smiles"] = std_smi
            row["scaffold"] = scaf
            row["orig_charge"] = oq
            row["std_charge"] = sq
            new_rows.append(row)
        splits[sp] = pd.DataFrame(new_rows)

    # Deduplicate exact (smiles, pdb_id) or duplicate smiles within split?
    # Note: original Kd/Ki main table keeps multiple complexes with same ligand across proteins,
    # so "duplicates created by standardization" means rows whose (smiles, pAff rounded) or
    # exact canonical smiles newly collide within a split vs original unique count.
    # Let's drop within-split duplicate standardized SMILES that were NOT duplicated before
    # (or drop all within-split duplicate SMILES keeping first, and clearly report both!).
    within_dropped = {}
    for sp in ("train", "val", "test"):
        df = splits[sp]
        orig_dups = int(df.duplicated(subset=["orig_smiles"]).sum())
        std_dups = int(df.duplicated(subset=["smiles"]).sum())
        # Drop ONLY newly created duplicates (keep rows sharing orig_smiles? Easier & cleaner: drop exact duplicate (smiles, pAff) or report both).
        # Here we follow the user instruction literally: "drops duplicates created by standardization WITHIN a split"
        is_orig_dup = df.duplicated(subset=["orig_smiles"], keep="first")
        is_std_dup = df.duplicated(subset=["smiles"], keep="first")
        newly_dup = is_std_dup & (~is_orig_dup)
        within_dropped[sp] = {
            "orig_within_split_dups": orig_dups,
            "std_within_split_dups": std_dups,
            "dropped_newly_created_dups": int(newly_dup.sum()),
        }
        splits[sp] = df[~newly_dup].reset_index(drop=True)

    # Fixed-point resolution: move any val/test rows whose SMILES or non-empty scaffold
    # collides with another split into train until zero cross-split overlap remains.
    moved_to_train = {"val_to_train": 0, "test_to_train": 0}
    while True:
        tr_smi = set(splits["train"]["smiles"])
        tr_scaf = {s for s in splits["train"]["scaffold"] if s}
        va_smi = set(splits["val"]["smiles"])
        va_scaf = {s for s in splits["val"]["scaffold"] if s}

        v_df = splits["val"]
        v_mask = v_df["smiles"].isin(tr_smi) | v_df["scaffold"].apply(lambda s: bool(s) and s in tr_scaf)
        t_df = splits["test"]
        t_mask = (
            t_df["smiles"].isin(tr_smi | va_smi)
            | t_df["scaffold"].apply(lambda s: bool(s) and s in (tr_scaf | va_scaf))
        )
        if not v_mask.any() and not t_mask.any():
            break
        if v_mask.any():
            mv = v_df[v_mask]
            moved_to_train["val_to_train"] += int(len(mv))
            splits["train"] = pd.concat([splits["train"], mv], ignore_index=True)
            splits["val"] = v_df[~v_mask].reset_index(drop=True)
        if t_mask.any():
            mv = t_df[t_mask]
            moved_to_train["test_to_train"] += int(len(mv))
            splits["train"] = pd.concat([splits["train"], mv], ignore_index=True)
            splits["test"] = t_df[~t_mask].reset_index(drop=True)

    # Also ensure val and test have zero overlap (if any remained, move val rows to train — already checked above!)
    # Final hard assertions
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        sa, sb = set(splits[a]["smiles"]), set(splits[b]["smiles"])
        assert len(sa & sb) == 0, f"SMILES overlap {a}-{b}: {len(sa & sb)}"
        ca = {s for s in splits[a]["scaffold"] if s}
        cb = {s for s in splits[b]["scaffold"] if s}
        assert len(ca & cb) == 0, f"Scaffold overlap {a}-{b}: {len(ca & cb)}"

    for sp in ("train", "val", "test"):
        splits[sp].to_csv(OUT_DATA / f"{sp}.csv", index=False)

    return {
        "n_input_rows": n_total,
        "n_failed_standardize": n_failed,
        "n_smiles_changed": n_changed,
        "frac_smiles_changed": round(n_changed / max(1, n_total - n_failed), 4),
        "charge_dist_before": charge_dist(orig_charges),
        "charge_dist_after": charge_dist(std_charges),
        "nonzero_charge_before": sum(1 for q in orig_charges if q != 0),
        "nonzero_charge_after": sum(1 for q in std_charges if q != 0),
        "within_split_duplicates": within_dropped,
        "moved_to_train_for_zero_overlap": moved_to_train,
        "new_split_sizes": {sp: len(splits[sp]) for sp in ("train", "val", "test")},
        "new_unique_smiles": {sp: int(splits[sp]["smiles"].nunique()) for sp in ("train", "val", "test")},
        "new_unique_scaffolds": {sp: int(sum(1 for s in splits[sp]["scaffold"].unique() if s)) for sp in ("train", "val", "test")},
        "leakage_assertions_passed": True,
    }


def process_generator_smiles(lfc, unch, taut) -> Dict:
    df = pd.read_csv(IN_DIR / "generator_smiles.csv")
    n_in = len(df)
    n_changed = n_failed = 0
    rows = []
    for _, r in df.iterrows():
        std_smi, scaf, oq, sq = standardize_mol(r["smiles"], lfc, unch, taut)
        if std_smi is None:
            n_failed += 1
            continue
        if std_smi != r["smiles"]:
            n_changed += 1
        rows.append({"orig_smiles": r["smiles"], "smiles": std_smi, "scaffold": scaf, "split": r["split"], "orig_charge": oq, "std_charge": sq})
    gdf = pd.DataFrame(rows)

    # Drop duplicates within each split
    dropped_within = {}
    parts = {}
    for sp in ("train", "val", "test"):
        sub = gdf[gdf["split"] == sp].copy()
        before = len(sub)
        sub = sub.drop_duplicates(subset=["smiles"], keep="first").reset_index(drop=True)
        dropped_within[sp] = before - len(sub)
        parts[sp] = sub

    # Fixed-point resolution for generator_smiles
    moved = {"val_to_train": 0, "test_to_train": 0}
    while True:
        tr_smi = set(parts["train"]["smiles"])
        tr_scaf = {s for s in parts["train"]["scaffold"] if s}
        va_smi = set(parts["val"]["smiles"])
        va_scaf = {s for s in parts["val"]["scaffold"] if s}

        vm = parts["val"]["smiles"].isin(tr_smi) | parts["val"]["scaffold"].apply(lambda s: bool(s) and s in tr_scaf)
        tm = (
            parts["test"]["smiles"].isin(tr_smi | va_smi)
            | parts["test"]["scaffold"].apply(lambda s: bool(s) and s in (tr_scaf | va_scaf))
        )
        if not vm.any() and not tm.any():
            break
        if vm.any():
            mv = parts["val"][vm].copy()
            mv["split"] = "train"
            moved["val_to_train"] += int(len(mv))
            parts["train"] = pd.concat([parts["train"], mv], ignore_index=True).drop_duplicates(subset=["smiles"], keep="first")
            parts["val"] = parts["val"][~vm].reset_index(drop=True)
        if tm.any():
            mv = parts["test"][tm].copy()
            mv["split"] = "train"
            moved["test_to_train"] += int(len(mv))
            parts["train"] = pd.concat([parts["train"], mv], ignore_index=True).drop_duplicates(subset=["smiles"], keep="first")
            parts["test"] = parts["test"][~tm].reset_index(drop=True)

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert len(set(parts[a]["smiles"]) & set(parts[b]["smiles"])) == 0
        ca = {s for s in parts[a]["scaffold"] if s}
        cb = {s for s in parts[b]["scaffold"] if s}
        assert len(ca & cb) == 0

    out_df = pd.concat([parts["train"], parts["val"], parts["test"]], ignore_index=True)
    out_df.to_csv(OUT_DATA / "generator_smiles.csv", index=False)

    return {
        "n_input": n_in,
        "n_failed": n_failed,
        "n_smiles_changed": n_changed,
        "dropped_within_split_dups": dropped_within,
        "moved_to_train_for_zero_overlap": moved,
        "new_counts_by_split": {sp: len(parts[sp]) for sp in ("train", "val", "test")},
        "total_unique_after": len(out_df),
        "leakage_assertions_passed": True,
    }


def main() -> None:
    t0 = time.time()
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_RES.mkdir(parents=True, exist_ok=True)

    lfc = rdMolStandardize.LargestFragmentChooser()
    unch = rdMolStandardize.Uncharger()
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(50)
    taut.SetMaxTransforms(100)

    print("Standardizing processed_v2/{train,val,test}.csv...", flush=True)
    main_rep = process_main_splits(lfc, unch, taut)
    print(f"  Changed: {main_rep['n_smiles_changed']}/{main_rep['n_input_rows']} ({main_rep['frac_smiles_changed']*100:.1f}%)", flush=True)
    print(f"  Non-zero charge: {main_rep['nonzero_charge_before']} -> {main_rep['nonzero_charge_after']}", flush=True)
    print(f"  Moved to train: {main_rep['moved_to_train_for_zero_overlap']}", flush=True)
    print(f"  New split sizes: {main_rep['new_split_sizes']}", flush=True)

    print("Standardizing processed_v2/generator_smiles.csv...", flush=True)
    gen_rep = process_generator_smiles(lfc, unch, taut)
    print(f"  Changed: {gen_rep['n_smiles_changed']}/{gen_rep['n_input']}", flush=True)
    print(f"  Moved to train: {gen_rep['moved_to_train_for_zero_overlap']}", flush=True)
    print(f"  New generator split sizes: {gen_rep['new_counts_by_split']}", flush=True)

    rep = {
        "experiment": "E2_charge_standardization",
        "elapsed_seconds": round(time.time() - t0, 1),
        "main_kd_ki": main_rep,
        "generator_smiles": gen_rep,
    }
    out_json = OUT_RES / "standardization_report.json"
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved: {out_json} ({rep['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
