"""
scripts/preprocess_pdbbind_v2.py
================================
Clean, leakage-free PDBbind v2020R1 preprocessor.

Reads:
  backend/app/data/pdbbind/index/INDEX_general_PL.2020R1.lst
  backend/app/data/pdbbind/general-set/<year>/<pdb_id>/<pdb_id>_ligand.sdf

Writes ONLY to backend/app/data/processed_v2/:
  - train.csv              (Kd/Ki exact '=' only, Murcko scaffold split 80%)
  - val.csv                (Kd/Ki exact '=' only, Murcko scaffold split 10%)
  - test.csv               (Kd/Ki exact '=' only, Murcko scaffold split 10%)
  - ic50_data.csv          (IC50 exact '=' only, kept strictly separate)
  - generator_smiles.csv   (unique canonical SMILES, 5 <= heavy atoms <= 60,
                            no affinity label, aligned scaffold split)
  - dropped_entries.csv    (every dropped index entry with exact reason)
  - split_report.json      (stage counts, split counts, unique SMILES/scaffolds,
                            automated zero-leakage verification results)

Does NOT modify scripts/preprocess_pdbbind.py or the legacy training_data.csv.
Does NOT compute any heuristic binding_affinity_approx column.
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = ROOT / "backend" / "app" / "data" / "pdbbind" / "index" / "INDEX_general_PL.2020R1.lst"
GENERAL_SET_DIR = ROOT / "backend" / "app" / "data" / "pdbbind" / "general-set"
OUTPUT_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"

SEED = 42
TRAIN_FRAC = 0.80
VAL_FRAC = 0.10
TEST_FRAC = 0.10

MIN_HEAVY_ATOMS = 5
MAX_HEAVY_ATOMS = 60

UNIT_TO_MOLAR: Dict[str, float] = {
    "mM": 1e-3,
    "uM": 1e-6,
    "nM": 1e-9,
    "pM": 1e-12,
    "fM": 1e-15,
}

AFF_REGEX = re.compile(
    r"^([A-Za-z0-9]+)(<=|>=|=|<|>|~)([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)([a-zA-Z]+)$"
)

MAIN_COLUMNS = [
    "pdb_id",
    "smiles",
    "scaffold",
    "pAff",
    "affinity_type",
    "resolution",
    "year",
]


def build_pdb_folder_map(general_set_dir: Path) -> Dict[str, Path]:
    """Map lower-case PDB code -> complex directory under general-set/*/."""
    folder_map: Dict[str, Path] = {}
    if not general_set_dir.exists():
        raise FileNotFoundError(f"Missing PDBbind general-set dir: {general_set_dir}")
    for year_dir in sorted(general_set_dir.iterdir()):
        if not year_dir.is_dir():
            continue
        for complex_dir in sorted(year_dir.iterdir()):
            if complex_dir.is_dir():
                folder_map[complex_dir.name.lower()] = complex_dir
    return folder_map


def parse_index_line(line: str) -> Tuple[Optional[dict], Optional[str]]:
    """Parse one non-comment line from INDEX_general_PL.2020R1.lst."""
    parts = line.split("//", 1)
    left = parts[0].strip()
    comment = parts[1].strip() if len(parts) > 1 else ""
    tokens = left.split()
    if len(tokens) < 4:
        return None, "malformed_index_line"

    pdb_id = tokens[0].lower()
    resolution = tokens[1]
    year_str = tokens[2]
    binding_str = tokens[3]

    try:
        year = int(year_str)
    except ValueError:
        return None, "invalid_year"

    m = AFF_REGEX.match(binding_str)
    if not m:
        return None, f"unparsed_binding_string:{binding_str}"

    aff_type, operator, val_str, unit = m.group(1), m.group(2), m.group(3), m.group(4)

    return {
        "pdb_id": pdb_id,
        "resolution": resolution,
        "year": year,
        "binding_str": binding_str,
        "aff_type": aff_type,
        "operator": operator,
        "value": val_str,
        "unit": unit,
        "comment": comment,
    }, None


def convert_to_paff(value_str: str, unit: str) -> Tuple[Optional[float], Optional[str]]:
    """Convert affinity value + unit to pAff = -log10(molar)."""
    if unit not in UNIT_TO_MOLAR:
        return None, f"unsupported_unit:{unit}"
    try:
        val = float(value_str)
    except ValueError:
        return None, f"invalid_affinity_value:{value_str}"
    if val <= 0.0 or not math.isfinite(val):
        return None, f"non_positive_affinity_value:{value_str}"
    molar = val * UNIT_TO_MOLAR[unit]
    if molar <= 0.0 or not math.isfinite(molar):
        return None, f"invalid_molar_value:{molar}"
    return -math.log10(molar), None


def load_and_sanitize_ligand(sdf_path: Path) -> Tuple[Optional[Chem.Mol], Optional[str]]:
    """Read ligand .sdf with RDKit (removeHs=True) and sanitize."""
    if not sdf_path.exists():
        return None, "missing_ligand_sdf"
    if sdf_path.stat().st_size == 0:
        return None, "empty_ligand_sdf"

    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)
        mol = next(iter(suppl), None)
    except Exception:
        return None, "rdkit_sdf_exception"

    if mol is None:
        return None, "rdkit_parse_or_sanitize_failed"

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None, "rdkit_sanitize_failed"

    if mol.GetNumAtoms() == 0:
        return None, "zero_atom_molecule"

    return mol, None


def canonical_and_scaffold(mol: Chem.Mol) -> Tuple[Optional[str], Optional[str], int]:
    """Return (canonical_smiles, murcko_scaffold_smiles, num_heavy_atoms)."""
    try:
        canon_smi = Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None, None, 0

    canon_mol = Chem.MolFromSmiles(canon_smi)
    if canon_mol is None:
        return None, None, 0

    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=canon_mol)
    except Exception:
        return None, None, 0

    heavy_atoms = int(canon_mol.GetNumHeavyAtoms())
    return canon_smi, scaffold, heavy_atoms


def assign_scaffold_splits(
    rows: List[dict],
    seed: int = SEED,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> Tuple[Dict[str, List[dict]], Dict[str, str]]:
    """
    Group rows by Murcko scaffold and assign whole scaffold groups to
    train/val/test (~80/10/10) using a fixed random seed.

    Acyclic molecules (empty scaffold '') are kept together in a single
    group and never split across partitions.
    """
    groups: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        groups[row["scaffold"]].append(row)

    scaffolds = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(scaffolds)

    total = len(rows)
    target_train = total * train_frac
    target_val = total * val_frac

    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    scaffold_to_split: Dict[str, str] = {}

    for scaf in scaffolds:
        grp = groups[scaf]
        n_tr = len(splits["train"])
        n_va = len(splits["val"])
        # Assign whole scaffold group greedily while filling train -> val -> test
        if n_tr < target_train:
            dest = "train"
        elif n_va < target_val:
            dest = "val"
        else:
            dest = "test"
        splits[dest].extend(grp)
        scaffold_to_split[scaf] = dest

    return splits, scaffold_to_split


def verify_zero_leakage(
    splits: Dict[str, List[dict]],
    generator_rows: Optional[List[dict]] = None,
) -> dict:
    """Assert zero canonical-SMILES and zero scaffold overlap across splits."""
    names = ["train", "val", "test"]
    smi_sets = {n: {r["smiles"] for r in splits[n]} for n in names}
    scaf_sets = {n: {r["scaffold"] for r in splits[n]} for n in names}

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    smiles_overlaps = {}
    scaffold_overlaps = {}

    for a, b in pairs:
        smi_ov = smi_sets[a] & smi_sets[b]
        scaf_ov = scaf_sets[a] & scaf_sets[b]
        smiles_overlaps[f"{a}_vs_{b}"] = len(smi_ov)
        scaffold_overlaps[f"{a}_vs_{b}"] = len(scaf_ov)
        assert len(smi_ov) == 0, (
            f"LEAKAGE DETECTED: {len(smi_ov)} overlapping canonical SMILES "
            f"between {a} and {b}! Example: {sorted(smi_ov)[:5]}"
        )
        assert len(scaf_ov) == 0, (
            f"LEAKAGE DETECTED: {len(scaf_ov)} overlapping Murcko scaffolds "
            f"between {a} and {b}! Example: {sorted(scaf_ov)[:5]}"
        )

    gen_check = None
    if generator_rows is not None:
        g_smi = {n: {r["smiles"] for r in generator_rows if r["split"] == n} for n in names}
        g_scaf = {n: {r["scaffold"] for r in generator_rows if r["split"] == n} for n in names}
        gen_scaf_ov = {}
        gen_vs_main_ov = {}
        for a, b in pairs:
            ov = g_scaf[a] & g_scaf[b]
            gen_scaf_ov[f"{a}_vs_{b}"] = len(ov)
            assert len(ov) == 0, (
                f"GENERATOR LEAKAGE: {len(ov)} overlapping scaffolds between "
                f"generator {a} and {b}!"
            )
            smi_ov_g = g_smi[a] & g_smi[b]
            assert len(smi_ov_g) == 0, (
                f"GENERATOR LEAKAGE: {len(smi_ov_g)} overlapping canonical SMILES "
                f"between generator {a} and {b}!"
            )
        # Explicitly confirm no main val/test scaffold or SMILES appears in generator train
        for heldout in ("val", "test"):
            sc_ov = g_scaf["train"] & scaf_sets[heldout]
            sm_ov = g_smi["train"] & smi_sets[heldout]
            gen_vs_main_ov[f"gen_train_scaffolds_in_main_{heldout}"] = len(sc_ov)
            gen_vs_main_ov[f"gen_train_smiles_in_main_{heldout}"] = len(sm_ov)
            assert len(sc_ov) == 0, (
                f"GENERATOR LEAKAGE: {len(sc_ov)} main {heldout} scaffolds found in generator train!"
            )
            assert len(sm_ov) == 0, (
                f"GENERATOR LEAKAGE: {len(sm_ov)} main {heldout} SMILES found in generator train!"
            )
        gen_check = {
            "passed": True,
            "scaffold_overlaps": gen_scaf_ov,
            "generator_train_vs_main_heldout": gen_vs_main_ov,
        }

    return {
        "passed": True,
        "canonical_smiles_overlaps": smiles_overlaps,
        "scaffold_overlaps": scaffold_overlaps,
        "generator_leakage_check": gen_check,
    }


def write_csv(path: Path, rows: List[dict], columns: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    print("=" * 70)
    print("MOL-X PDBbind v2020R1 Preprocessor (v2 — Experimental pAff + Scaffold Split)")
    print("=" * 70)
    print(f"Index : {INDEX_PATH}")
    print(f"Data  : {GENERAL_SET_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Seed  : {SEED}")

    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"Index file not found: {INDEX_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Indexing PDBbind general-set complex directories...")
    folder_map = build_pdb_folder_map(GENERAL_SET_DIR)
    print(f"  Found {len(folder_map)} complex folders on disk.")

    print("\n[2/5] Parsing index and validating ligands with RDKit...")
    stage_counts: Counter = Counter()
    drop_reasons: Counter = Counter()
    dropped_rows: List[dict] = []
    main_rows: List[dict] = []   # Kd / Ki exact '='
    ic50_rows: List[dict] = []   # IC50 exact '=' (separate)
    all_valid_ligands: List[dict] = []  # for generator_smiles.csv pool

    def record_drop(pdb_id: str, binding_str: str, reason: str, comment: str = "") -> None:
        drop_reasons[reason] += 1
        dropped_rows.append({
            "pdb_id": pdb_id,
            "binding_data": binding_str,
            "reason": reason,
            "comment": comment,
        })

    raw_lines = INDEX_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in raw_lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        stage_counts["index_data_lines"] += 1

        parsed, err = parse_index_line(s)
        if err or parsed is None:
            record_drop("UNKNOWN", s[:40], err or "parse_error")
            continue

        pdb_id = parsed["pdb_id"]
        binding_str = parsed["binding_str"]
        comment = parsed["comment"]
        comment_lc = comment.lower()

        # Rule 2: Exact '=' only
        if parsed["operator"] != "=":
            record_drop(pdb_id, binding_str, f"non_exact_operator:{parsed['operator']}", comment)
            continue
        stage_counts["after_exact_operator_filter"] += 1

        # Rule 3: Drop covalent / incomplete ligand structure
        if "covalent" in comment_lc:
            record_drop(pdb_id, binding_str, "comment_covalent", comment)
            continue
        if "incomplete ligand structure" in comment_lc:
            record_drop(pdb_id, binding_str, "comment_incomplete_ligand_structure", comment)
            continue
        stage_counts["after_comment_quality_filter"] += 1

        # Convert affinity to pAff
        paff, conv_err = convert_to_paff(parsed["value"], parsed["unit"])
        if conv_err or paff is None:
            record_drop(pdb_id, binding_str, conv_err or "paff_conversion_failed", comment)
            continue

        # Check affinity type
        aff_type = parsed["aff_type"]
        if aff_type not in ("Kd", "Ki", "IC50"):
            record_drop(pdb_id, binding_str, f"unsupported_affinity_type:{aff_type}", comment)
            continue

        # Rule 4: Match PDB code to general-set/*/ folder
        complex_dir = folder_map.get(pdb_id)
        if complex_dir is None:
            record_drop(pdb_id, binding_str, "folder_not_found_in_general_set", comment)
            continue
        stage_counts["matched_folder_on_disk"] += 1

        sdf_path = complex_dir / f"{pdb_id}_ligand.sdf"
        mol, mol_err = load_and_sanitize_ligand(sdf_path)
        if mol_err or mol is None:
            record_drop(pdb_id, binding_str, mol_err or "ligand_load_failed", comment)
            continue

        # Rule 5: Canonical SMILES + Murcko scaffold (NO heuristic affinity column)
        canon_smi, scaffold, heavy_atoms = canonical_and_scaffold(mol)
        if canon_smi is None or scaffold is None:
            record_drop(pdb_id, binding_str, "canonical_or_scaffold_failed", comment)
            continue
        stage_counts["valid_sanitized_ligands"] += 1

        rec = {
            "pdb_id": pdb_id,
            "smiles": canon_smi,
            "scaffold": scaffold,
            "pAff": round(float(paff), 4),
            "affinity_type": aff_type,
            "resolution": parsed["resolution"],
            "year": parsed["year"],
        }

        all_valid_ligands.append({
            "smiles": canon_smi,
            "scaffold": scaffold,
            "heavy_atoms": heavy_atoms,
        })

        if aff_type in ("Kd", "Ki"):
            main_rows.append(rec)
        else:
            ic50_rows.append(rec)

    stage_counts["main_kd_ki_rows"] = len(main_rows)
    stage_counts["ic50_separate_rows"] = len(ic50_rows)
    stage_counts["total_dropped_rows"] = len(dropped_rows)

    print(f"  Index entries parsed       : {stage_counts['index_data_lines']}")
    print(f"  After exact '=' filter     : {stage_counts['after_exact_operator_filter']}")
    print(f"  After comment filter       : {stage_counts['after_comment_quality_filter']}")
    print(f"  Matched folder on disk     : {stage_counts['matched_folder_on_disk']}")
    print(f"  Valid sanitized ligands    : {stage_counts['valid_sanitized_ligands']}")
    print(f"  Main Kd/Ki dataset         : {stage_counts['main_kd_ki_rows']}")
    print(f"  Separate IC50 dataset      : {stage_counts['ic50_separate_rows']}")
    print(f"  Dropped entries            : {stage_counts['total_dropped_rows']}")

    # Sanity check: ensure no duplicate pdb_id in main_rows
    main_pdb_ids = [r["pdb_id"] for r in main_rows]
    assert len(main_pdb_ids) == len(set(main_pdb_ids)), "Duplicate pdb_id detected in main Kd/Ki set!"

    print("\n[3/5] Running Murcko scaffold split (80/10/10, seed=42) on Kd/Ki set...")
    splits, scaffold_to_split = assign_scaffold_splits(
        main_rows, seed=SEED, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC
    )

    # Sort rows deterministically inside each split
    for split_name in ("train", "val", "test"):
        splits[split_name].sort(key=lambda r: r["pdb_id"])
    ic50_rows.sort(key=lambda r: r["pdb_id"])

    # Build deduplicated generator_smiles.csv (5 <= heavy_atoms <= 60, no label)
    # Aligned to the exact same scaffold assignment from the main Kd/Ki split!
    print("\n[4/5] Building deduplicated generator_smiles.csv (5 <= heavy atoms <= 60)...")
    unique_gen: Dict[str, dict] = {}
    filtered_out_ha = 0
    for item in all_valid_ligands:
        ha = item["heavy_atoms"]
        if ha < MIN_HEAVY_ATOMS or ha > MAX_HEAVY_ATOMS:
            filtered_out_ha += 1
            continue
        smi = item["smiles"]
        if smi not in unique_gen:
            unique_gen[smi] = {
                "smiles": smi,
                "scaffold": item["scaffold"],
                "heavy_atoms": ha,
            }

    # For scaffolds already assigned in the main Kd/Ki split, keep EXACTLY that assignment.
    # For IC50-only scaffolds not in Kd/Ki, assign them deterministically (80/10/10) by scaffold group.
    unassigned_by_scaf: Dict[str, List[dict]] = defaultdict(list)
    generator_rows: List[dict] = []
    for smi in sorted(unique_gen.keys()):
        item = unique_gen[smi]
        scaf = item["scaffold"]
        if scaf in scaffold_to_split:
            generator_rows.append({
                "smiles": smi,
                "scaffold": scaf,
                "split": scaffold_to_split[scaf],
            })
        else:
            unassigned_by_scaf[scaf].append(item)

    if unassigned_by_scaf:
        extra_scafs = sorted(unassigned_by_scaf.keys())
        rng_extra = random.Random(SEED + 1)
        rng_extra.shuffle(extra_scafs)
        total_extra = sum(len(v) for v in unassigned_by_scaf.values())
        extra_counts = {"train": 0, "val": 0, "test": 0}
        for scaf in extra_scafs:
            grp = unassigned_by_scaf[scaf]
            if extra_counts["train"] < total_extra * TRAIN_FRAC:
                dest = "train"
            elif extra_counts["val"] < total_extra * VAL_FRAC:
                dest = "val"
            else:
                dest = "test"
            extra_counts[dest] += len(grp)
            for item in grp:
                generator_rows.append({
                    "smiles": item["smiles"],
                    "scaffold": scaf,
                    "split": dest,
                })

    generator_rows.sort(key=lambda r: (r["split"], r["smiles"]))
    stage_counts["generator_unique_smiles_5_to_60_ha"] = len(generator_rows)
    stage_counts["generator_entries_filtered_heavy_atoms"] = filtered_out_ha

    # Verify zero leakage — MUST FAIL LOUDLY if anything overlaps!
    print("\n[5/5] Running automated zero-leakage verification assertions...")
    leakage_report = verify_zero_leakage(splits, generator_rows=generator_rows)
    print("  [PASS] ZERO canonical-SMILES overlap across train/val/test.")
    print("  [PASS] ZERO Murcko-scaffold overlap across train/val/test.")
    print("  [PASS] ZERO generator scaffold/SMILES leakage into held-out val/test.")

    # Save outputs
    write_csv(OUTPUT_DIR / "train.csv", splits["train"], MAIN_COLUMNS)
    write_csv(OUTPUT_DIR / "val.csv", splits["val"], MAIN_COLUMNS)
    write_csv(OUTPUT_DIR / "test.csv", splits["test"], MAIN_COLUMNS)
    write_csv(OUTPUT_DIR / "ic50_data.csv", ic50_rows, MAIN_COLUMNS)
    write_csv(OUTPUT_DIR / "generator_smiles.csv", generator_rows, ["smiles", "scaffold", "split"])
    write_csv(OUTPUT_DIR / "dropped_entries.csv", dropped_rows, ["pdb_id", "binding_data", "reason", "comment"])

    # Compute detailed split summary
    split_stats = {}
    for split_name in ("train", "val", "test"):
        rs = splits[split_name]
        paffs = [r["pAff"] for r in rs]
        aff_types = dict(Counter(r["affinity_type"] for r in rs))
        n_acyclic = sum(1 for r in rs if r["scaffold"] == "")
        split_stats[split_name] = {
            "count": len(rs),
            "fraction": round(len(rs) / max(len(main_rows), 1), 4),
            "unique_smiles": len({r["smiles"] for r in rs}),
            "unique_scaffolds": len({r["scaffold"] for r in rs}),
            "acyclic_empty_scaffold_rows": n_acyclic,
            "affinity_types": aff_types,
            "pAff_mean": round(sum(paffs) / max(len(paffs), 1), 4),
            "pAff_min": round(min(paffs), 4) if paffs else None,
            "pAff_max": round(max(paffs), 4) if paffs else None,
        }

    gen_split_counts = dict(Counter(r["split"] for r in generator_rows))
    gen_scaf_counts = {
        n: len({r["scaffold"] for r in generator_rows if r["split"] == n})
        for n in ("train", "val", "test")
    }

    report = {
        "index_file": str(INDEX_PATH.relative_to(ROOT).as_posix()),
        "general_set_dir": str(GENERAL_SET_DIR.relative_to(ROOT).as_posix()),
        "output_dir": str(OUTPUT_DIR.relative_to(ROOT).as_posix()),
        "seed": SEED,
        "split_strategy": "Bemis-Murcko scaffold split (80/10/10 target, whole scaffold groups)",
        "stage_counts": dict(stage_counts),
        "drop_reasons": dict(sorted(drop_reasons.items(), key=lambda kv: (-kv[1], kv[0]))),
        "splits": split_stats,
        "ic50_separate": {
            "count": len(ic50_rows),
            "unique_smiles": len({r["smiles"] for r in ic50_rows}),
            "unique_scaffolds": len({r["scaffold"] for r in ic50_rows}),
        },
        "generator_smiles": {
            "heavy_atom_range": [MIN_HEAVY_ATOMS, MAX_HEAVY_ATOMS],
            "total_unique_smiles": len(generator_rows),
            "counts_by_split": gen_split_counts,
            "unique_scaffolds_by_split": gen_scaf_counts,
        },
        "leakage_check": leakage_report,
    }

    report_path = OUTPUT_DIR / "split_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    for split_name in ("train", "val", "test"):
        st = split_stats[split_name]
        print(
            f"  {split_name:<5}: {st['count']:>5} rows ({st['fraction']*100:>5.1f}%) | "
            f"{st['unique_smiles']:>5} unique SMILES | {st['unique_scaffolds']:>5} scaffolds | "
            f"pAff mean={st['pAff_mean']:.3f} [{st['pAff_min']:.2f}, {st['pAff_max']:.2f}]"
        )
    print(f"  IC50 : {len(ic50_rows):>5} rows (stored separately in ic50_data.csv)")
    print(f"  Gen  : {len(generator_rows):>5} unique SMILES (5-60 HA) -> {gen_split_counts}")
    print(f"  Drop : {len(dropped_rows):>5} rows logged in dropped_entries.csv")
    print(f"  Report saved to: {report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
