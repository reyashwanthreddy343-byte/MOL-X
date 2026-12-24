"""
scripts/prepare_receptors.py
============================
Prepares REAL AutoDock Vina receptor PDBQTs using meeko (mk_prepare_receptor)
ONLY from local files (no RCSB downloads):
  - 1HVR (HIV-1 Protease)          <- backend/app/data/pdbbind/general-set/1981-2000/1hvr/
  - 1IEP (ABL1 kinase / imatinib)  <- backend/app/data/pdbbind/general-set/2001-2010/1iep/
  - 1X70 (DPP-4)                   <- backend/app/data/pdbbind/general-set/2001-2010/1x70/
  - 2B8L (BACE1)                   <- backend/app/data/pdbbind/general-set/2001-2010/2b8l/
  - 6LU7 (SARS-CoV-2 Mpro / N3)    <- dataset/_uploaded/extracted/pdbfiles/6LU7.pdb

Outputs:
  - backend/app/data/receptors/<PDB>_receptor.pdbqt  (5 unique, meeko-prepared)
  - backend/app/data/receptors/receptors_config.json (co-crystal centers, boxes, SHA-256)
  - scripts/results_v2/redocking.json                (fresh-conformer element-aware RMSD)

Removes stale fake 1HVR copies for 1J3I, 2NSD, 7LI3 (leaves them explicitly unprepared).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
RECEPTOR_DIR = ROOT / "backend" / "app" / "data" / "receptors"
CONFIG_PATH = RECEPTOR_DIR / "receptors_config.json"
VINA_EXE = ROOT / "tools" / "vina" / "vina.exe"
RESULTS_V2 = ROOT / "scripts" / "results_v2"
REDOCK_JSON = RESULTS_V2 / "redocking.json"

GENERAL_SET = ROOT / "backend" / "app" / "data" / "pdbbind" / "general-set"
LOCAL_6LU7_PDB = ROOT / "dataset" / "_uploaded" / "extracted" / "pdbfiles" / "6LU7.pdb"

UNPREPARED_TO_REMOVE = ["1J3I", "2NSD", "7LI3"]

# Canonical N3 inhibitor SMILES (6LU7 chain C; covalent peptidomimetic inhibitor)
# Used only as a fallback for fresh-conformer redocking if PDB bond-order inference fails.
N3_SMILES = "CCOC(=O)/C=C/[C@H](C[C@@H]1CCNC1=O)NC(=O)[C@H](CC(C)C)NC(=O)[C@H](C(C)C)NC(=O)[C@H](C)NC(=O)c1cc(C)on1"

TARGETS = [
    {
        "target_key": "hiv",
        "pdb_id": "1HVR",
        "name": "HIV-1 Protease",
        "protein_pdb": GENERAL_SET / "1981-2000" / "1hvr" / "1hvr_protein.pdb",
        "ligand_sdf": GENERAL_SET / "1981-2000" / "1hvr" / "1hvr_ligand.sdf",
        "ligand_chain": None,
        "keep_chains": None,
    },
    {
        "target_key": "cancer",
        "pdb_id": "1IEP",
        "name": "ABL1 kinase (imatinib)",
        "protein_pdb": GENERAL_SET / "2001-2010" / "1iep" / "1iep_protein.pdb",
        "ligand_sdf": GENERAL_SET / "2001-2010" / "1iep" / "1iep_ligand.sdf",
        "ligand_chain": None,
        "keep_chains": ["A"],  # single kinase chain A (avoids homodimer ambiguity in meeko)
    },
    {
        "target_key": "diabetes",
        "pdb_id": "1X70",
        "name": "DPP-4 (Type 2 Diabetes)",
        "protein_pdb": GENERAL_SET / "2001-2010" / "1x70" / "1x70_protein.pdb",
        "ligand_sdf": GENERAL_SET / "2001-2010" / "1x70" / "1x70_ligand.sdf",
        "ligand_chain": None,
        "keep_chains": None,
    },
    {
        "target_key": "alzheimers",
        "pdb_id": "2B8L",
        "name": "BACE1 Protease (Alzheimer's)",
        "protein_pdb": GENERAL_SET / "2001-2010" / "2b8l" / "2b8l_protein.pdb",
        "ligand_sdf": GENERAL_SET / "2001-2010" / "2b8l" / "2b8l_ligand.sdf",
        "ligand_chain": None,
        "keep_chains": None,
    },
    {
        "target_key": "covid",
        "pdb_id": "6LU7",
        "name": "SARS-CoV-2 Mpro (COVID-19)",
        "protein_pdb": LOCAL_6LU7_PDB,
        "ligand_sdf": None,
        "ligand_chain": "C",  # N3 inhibitor = chain C (02J-ALA-VAL-LEU-PJE-010)
        "keep_chains": ["A"],
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_protein_pdb(
    src_pdb: Path,
    dst_pdb: Path,
    keep_chains: Optional[List[str]] = None,
    strip_chain: Optional[str] = None,
) -> int:
    """Keep ATOM records only (strip waters, HETATM ligands, CONECT, ANISOU)."""
    kept = 0
    out_lines = []
    with src_pdb.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            rec = line[:6]
            if rec == "ATOM  ":
                ch = line[21].strip()
                if strip_chain and ch == strip_chain:
                    continue
                if keep_chains is not None and ch not in keep_chains:
                    continue
                out_lines.append(line)
                kept += 1
            elif rec == "TER   ":
                out_lines.append(line)
    out_lines.append("END\n")
    dst_pdb.write_text("".join(out_lines), encoding="utf-8")
    return kept


def extract_chain_ligand_coords(src_pdb: Path, chain: str) -> Tuple[np.ndarray, List[str]]:
    """Extract heavy-atom coordinates and elements for a ligand chain (e.g. 6LU7 chain C = N3)."""
    coords = []
    elems = []
    with src_pdb.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line[:6] in ("ATOM  ", "HETATM") and line[21].strip() == chain:
                el = line[76:78].strip() if len(line) >= 78 else ""
                if not el:
                    aname = line[12:16].strip().lstrip("0123456789")
                    el = aname[0].upper() if aname else "C"
                if el.upper() == "H":
                    continue
                coords.append([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ])
                elems.append(el.capitalize())
    if not coords:
        raise RuntimeError(f"No atoms found in chain {chain} of {src_pdb}")
    return np.array(coords, dtype=float), elems


def extract_sdf_ligand(sdf_path: Path) -> Tuple[Chem.Mol, np.ndarray, List[str]]:
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise RuntimeError(f"Failed to parse crystal SDF: {sdf_path}")
    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
    elems = [a.GetSymbol().capitalize() for a in mol.GetAtoms()]
    return mol, coords, elems


def compute_box(coords: np.ndarray, padding: float = 10.0, min_size: float = 20.0) -> Tuple[List[float], List[float]]:
    center = coords.mean(axis=0)
    span = coords.max(axis=0) - coords.min(axis=0)
    size = np.maximum(span + padding, min_size)
    return [round(float(x), 3) for x in center], [round(float(x), 3) for x in size]


def run_mk_prepare_receptor(clean_pdb: Path, out_basename: Path, center: List[float], size: List[float]) -> Path:
    mk_exe = shutil.which("mk_prepare_receptor")
    if not mk_exe:
        raise RuntimeError("mk_prepare_receptor not found on PATH.")
    cmd = [
        mk_exe,
        "--read_pdb", str(clean_pdb),
        "-o", str(out_basename),
        "-p",
        "--default_altloc", "A",
        "-x",  # delete residues not matching standard templates (e.g. non-standard modified residues)
        "--box_center", str(center[0]), str(center[1]), str(center[2]),
        "--box_size", str(size[0]), str(size[1]), str(size[2]),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    out_pdbqt = out_basename.with_suffix(".pdbqt")
    if not out_pdbqt.exists():
        # Some versions append _rigid.pdbqt
        alt = out_basename.parent / f"{out_basename.name}_rigid.pdbqt"
        if alt.exists():
            alt.rename(out_pdbqt)
    if res.returncode != 0 or not out_pdbqt.exists():
        raise RuntimeError(
            f"mk_prepare_receptor failed (rc={res.returncode}):\nSTDOUT: {res.stdout[-800:]}\nSTDERR: {res.stderr[-800:]}"
        )
    return out_pdbqt


def prepare_fresh_ligand_pdbqt(mol_template: Chem.Mol, out_path: Path, seed: int = 42) -> bool:
    """
    Generate a FRESH 3D conformer from SMILES (NOT crystal coordinates!)
    and convert to PDBQT with meeko.
    """
    smi = Chem.MolToSmiles(mol_template, canonical=True)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    rc = AllChem.EmbedMolecule(mol, params)
    if rc != 0:
        params2 = AllChem.ETKDGv3()
        params2.randomSeed = seed
        params2.useRandomCoords = True
        rc = AllChem.EmbedMolecule(mol, params2)
        if rc != 0:
            return False
    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(mol)
        except Exception:
            pass
    prep = MoleculePreparation()
    setups = prep.prepare(mol)
    if not setups:
        return False
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not is_ok:
        return False
    out_path.write_text(pdbqt_str, encoding="utf-8")
    return True


def parse_vina_pose_heavy(pdbqt_path: Path) -> Tuple[np.ndarray, List[str]]:
    """Parse MODEL 1 heavy atoms (coords + inferred element symbol) from Vina output PDBQT."""
    coords = []
    elems = []
    in_m1 = False
    saw_model = False
    with pdbqt_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("MODEL"):
                saw_model = True
                parts = line.split()
                in_m1 = (len(parts) >= 2 and parts[1] == "1")
                continue
            if line.startswith("ENDMDL"):
                if in_m1 or not saw_model:
                    break
                continue
            if (in_m1 or not saw_model) and line[:6] in ("ATOM  ", "HETATM"):
                ad4 = line[77:79].strip() if len(line) >= 79 else ""
                if ad4.upper() in ("H", "HD"):
                    continue
                # Map AD4 atom type -> element symbol
                el_map = {
                    "C": "C", "A": "C",
                    "N": "N", "NA": "N", "NS": "N",
                    "O": "O", "OA": "O", "OS": "O",
                    "S": "S", "SA": "S",
                    "P": "P", "F": "F",
                    "CL": "Cl", "BR": "Br", "I": "I",
                }
                el = el_map.get(ad4.upper())
                if not el:
                    aname = line[12:16].strip().lstrip("0123456789")
                    el = aname[0].upper() if aname else "C"
                coords.append([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ])
                elems.append(el)
    return np.array(coords, dtype=float), elems


def element_aware_hungarian_rmsd(
    ref_coords: np.ndarray,
    ref_elems: List[str],
    dock_coords: np.ndarray,
    dock_elems: List[str],
) -> Dict:
    """
    Compute element-aware Hungarian optimal heavy-atom RMSD (unaligned in receptor frame):
    only atoms of the same element can match each other.
    """
    common_elems = sorted(set(ref_elems) & set(dock_elems))
    sq_dists = []
    matched_atoms = 0
    unmatched_ref = 0
    unmatched_dock = 0

    for el in sorted(set(ref_elems) | set(dock_elems)):
        r_idx = [i for i, e in enumerate(ref_elems) if e == el]
        d_idx = [i for i, e in enumerate(dock_elems) if e == el]
        if not r_idx:
            unmatched_dock += len(d_idx)
            continue
        if not d_idx:
            unmatched_ref += len(r_idx)
            continue
        dm = cdist(ref_coords[r_idx], dock_coords[d_idx], metric="euclidean")
        ri, ci = linear_sum_assignment(dm)
        sq_dists.extend((dm[ri, ci] ** 2).tolist())
        matched_atoms += len(ri)
        unmatched_ref += len(r_idx) - len(ri)
        unmatched_dock += len(d_idx) - len(ci)

    rmsd = float(np.sqrt(np.mean(sq_dists))) if sq_dists else None
    centroid_disp = float(np.linalg.norm(ref_coords.mean(axis=0) - dock_coords.mean(axis=0)))
    return {
        "element_aware_hungarian_rmsd_angstrom": round(rmsd, 4) if rmsd is not None else None,
        "centroid_displacement_angstrom": round(centroid_disp, 4),
        "crystal_heavy_atoms": int(len(ref_coords)),
        "docked_heavy_atoms": int(len(dock_coords)),
        "matched_heavy_atoms": int(matched_atoms),
        "unmatched_crystal_atoms": int(unmatched_ref),
        "unmatched_docked_atoms": int(unmatched_dock),
        "exact_atom_count_match": bool(len(ref_coords) == len(dock_coords) and unmatched_ref == 0 and unmatched_dock == 0),
    }


def redock_one(
    pdb_id: str,
    receptor_pdbqt: Path,
    mol_template: Chem.Mol,
    ref_coords: np.ndarray,
    ref_elems: List[str],
    center: List[float],
    size: List[float],
    exhaustiveness: int = 8,
    seed: int = 42,
) -> Dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        lig_pdbqt = tmp / "ligand.pdbqt"
        out_pdbqt = tmp / "out.pdbqt"

        ok = prepare_fresh_ligand_pdbqt(mol_template, lig_pdbqt, seed=seed)
        if not ok:
            return {"pdb_id": pdb_id, "status": "failed_ligand_prep", "passed_under_2A": False}

        cmd = [
            str(VINA_EXE),
            "--receptor", str(receptor_pdbqt),
            "--ligand", str(lig_pdbqt),
            "--out", str(out_pdbqt),
            "--center_x", str(center[0]),
            "--center_y", str(center[1]),
            "--center_z", str(center[2]),
            "--size_x", str(size[0]),
            "--size_y", str(size[1]),
            "--size_z", str(size[2]),
            "--exhaustiveness", str(exhaustiveness),
            "--num_modes", "5",
            "--seed", str(seed),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        score = None
        for line in res.stdout.splitlines():
            if line.strip().startswith("1 "):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        score = float(parts[1])
                        break
                    except ValueError:
                        pass

        if score is None or not out_pdbqt.exists():
            return {
                "pdb_id": pdb_id,
                "status": "vina_failed",
                "stderr_tail": res.stderr[-400:],
                "passed_under_2A": False,
            }

        dock_coords, dock_elems = parse_vina_pose_heavy(out_pdbqt)
        if len(dock_coords) == 0:
            return {"pdb_id": pdb_id, "status": "pose_parse_failed", "passed_under_2A": False}

        rmsd_info = element_aware_hungarian_rmsd(ref_coords, ref_elems, dock_coords, dock_elems)
        rmsd_val = rmsd_info["element_aware_hungarian_rmsd_angstrom"]
        passed = (rmsd_val is not None) and (rmsd_val < 2.0)

        return {
            "pdb_id": pdb_id,
            "status": "ok",
            "vina_score_kcal_mol": score,
            "exhaustiveness": exhaustiveness,
            "seed": seed,
            "ligand_start": "fresh_RDKit_ETKDGv3_from_canonical_SMILES",
            "box_center": center,
            "box_size": size,
            **rmsd_info,
            "threshold_angstrom": 2.0,
            "passed_under_2A": passed,
        }


def main() -> None:
    RECEPTOR_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_V2.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MOL-X Real Receptor Preparation (meeko) + Fresh-Conformer Redocking")
    print("=" * 70)

    # 1. Remove fake 1HVR copies for unprepared targets
    for pid in UNPREPARED_TO_REMOVE:
        fake = RECEPTOR_DIR / f"{pid}_receptor.pdbqt"
        if fake.exists():
            fake.unlink()
            print(f"[REMOVED FAKE COPY] {fake}")

    config: Dict[str, dict] = {
        "schema_version": 1,
        "prepared_with": "meeko mk_prepare_receptor (local PDB files only; no RCSB downloads)",
        "unprepared_pdb_ids": UNPREPARED_TO_REMOVE,
        "receptors": {},
    }
    redock_results = []
    sha_map: Dict[str, str] = {}

    for t in TARGETS:
        pid = t["pdb_id"]
        src_pdb = t["protein_pdb"]
        print(f"\n--- Preparing {pid} ({t['name']}) ---")
        if not src_pdb.exists():
            raise FileNotFoundError(f"Missing source protein PDB: {src_pdb}")

        # Get crystal ligand coordinates & template molecule
        if t["ligand_sdf"] is not None:
            mol_template, ref_coords, ref_elems = extract_sdf_ligand(t["ligand_sdf"])
            lig_source = str(t["ligand_sdf"].relative_to(ROOT).as_posix())
        else:
            # 6LU7 chain C (N3)
            ref_coords, ref_elems = extract_chain_ligand_coords(src_pdb, t["ligand_chain"])
            mol_template = Chem.MolFromSmiles(N3_SMILES)
            if mol_template is None:
                raise RuntimeError("Failed to parse N3_SMILES")
            lig_source = f"{src_pdb.relative_to(ROOT).as_posix()} (chain {t['ligand_chain']} N3; covalent complex)"

        center, size = compute_box(ref_coords, padding=10.0, min_size=20.0)
        print(f"  Co-crystal box center={center}, size={size} ({len(ref_coords)} heavy atoms)")

        # Clean PDB -> run mk_prepare_receptor in temp dir -> copy to final path
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            clean_pdb = tmp / f"{pid}_clean.pdb"
            n_atoms = clean_protein_pdb(
                src_pdb,
                clean_pdb,
                keep_chains=t["keep_chains"],
                strip_chain=t["ligand_chain"],
            )
            print(f"  Cleaned PDB: {n_atoms} ATOM lines (HETATM/HOH stripped)")
            out_base = tmp / f"{pid}_receptor"
            prepared_tmp = run_mk_prepare_receptor(clean_pdb, out_base, center, size)
            final_pdbqt = RECEPTOR_DIR / f"{pid}_receptor.pdbqt"
            shutil.copy2(prepared_tmp, final_pdbqt)

        digest = sha256_file(final_pdbqt)
        fsize = final_pdbqt.stat().st_size
        print(f"  Saved: {final_pdbqt.name} ({fsize:,} B, sha256={digest[:16]})")

        if digest in sha_map:
            raise RuntimeError(f"DUPLICATE RECEPTOR SHA-256! {pid} matches {sha_map[digest]}")
        sha_map[digest] = pid

        config["receptors"][pid] = {
            "target_key": t["target_key"],
            "name": t["name"],
            "pdbqt_file": final_pdbqt.name,
            "source_protein_pdb": str(src_pdb.relative_to(ROOT).as_posix()),
            "ligand_box_source": lig_source,
            "keep_chains": t["keep_chains"],
            "box_center": center,
            "box_size": size,
            "size_bytes": fsize,
            "sha256": digest,
        }

        # Run fresh-conformer element-aware redocking
        print(f"  Redocking native ligand from fresh RDKit ETKDGv3 conformer...")
        rd = redock_one(
            pid,
            final_pdbqt,
            mol_template,
            ref_coords,
            ref_elems,
            center,
            size,
            exhaustiveness=8,
            seed=42,
        )
        if pid == "6LU7":
            rd["note"] = "6LU7 co-crystal ligand N3 is covalently bound in the crystal structure; non-covalent Vina redocking cannot reproduce covalent geometry."
        print(
            f"  Redock {pid}: status={rd['status']}, score={rd.get('vina_score_kcal_mol')}, "
            f"RMSD={rd.get('element_aware_hungarian_rmsd_angstrom')} A, "
            f"centroid={rd.get('centroid_displacement_angstrom')} A, "
            f"<2A={rd.get('passed_under_2A')}"
        )
        redock_results.append(rd)

    # Assert all 5 unique SHA-256
    assert len(sha_map) == len(TARGETS), f"Expected {len(TARGETS)} unique SHA-256s, got {len(sha_map)}"
    print(f"\n[PASS] All {len(sha_map)} receptor PDBQTs have unique SHA-256 hashes.")

    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved receptor config: {CONFIG_PATH}")

    redock_payload = {
        "protocol": "Fresh RDKit ETKDGv3 3D embed from canonical SMILES (no crystal coords) -> meeko PDBQT -> AutoDock Vina v1.2.7 (exhaustiveness=8, seed=42) -> element-aware Hungarian heavy-atom RMSD (unaligned in receptor frame).",
        "threshold_angstrom": 2.0,
        "vina_binary": str(VINA_EXE),
        "n_targets": len(redock_results),
        "n_passed_under_2A": sum(1 for r in redock_results if r.get("passed_under_2A")),
        "results": redock_results,
    }
    REDOCK_JSON.write_text(json.dumps(redock_payload, indent=2), encoding="utf-8")
    print(f"Saved redocking report: {REDOCK_JSON}")


if __name__ == "__main__":
    main()
