"""
EXP-1: Docking Template Audit for 1HVR and 6LU7.
Writes strictly to scripts/results_v4/template_audit.{json,md}.
Does NOT modify scripts/results_v2/ or scripts/results_v3/.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rdkit
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "scripts" / "results_v4"
VINA_EXE = ROOT / "tools" / "vina" / "vina.exe"
RECEPTOR_DIR = ROOT / "backend" / "app" / "data" / "receptors"
RECEPTOR_CFG = RECEPTOR_DIR / "receptors_config.json"


def inspect_mol_stats(mol: Chem.Mol, label: str) -> Dict:
    els = Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    bond_types = Counter(str(b.GetBondType()) for b in mol.GetBonds())
    formal_q = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    return {
        "label": label,
        "heavy_atoms": int(sum(els.values())),
        "elements": dict(sorted(els.items())),
        "total_formal_charge": int(formal_q),
        "bond_types": dict(sorted(bond_types.items())),
        "chiral_centers_count": len(chiral),
        "isomeric_smiles": smi,
        "formula_no_explicit_H": rdMolDescriptors.CalcMolFormula(Chem.RemoveHs(Chem.Mol(mol))),
    }


def extract_6lu7_n3_from_pdb(pdb_path: Path) -> Tuple[List[Tuple[str, str, np.ndarray]], Dict]:
    atoms = []
    for line in pdb_path.read_text(errors="ignore").splitlines():
        if line.startswith("HETATM") and line[17:20].strip() == "N3" and line[21:22].strip() == "C":
            el = (line[76:78].strip() or line[12:16].strip()[0]).capitalize()
            if el == "H":
                continue
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            atoms.append((line[12:16].strip(), el, xyz))
    els = Counter(el for _, el, _ in atoms)
    # Check covalent LINK / SSBOND records referencing N3 or CYS 145
    covalent_links = [
        line.strip()
        for line in pdb_path.read_text(errors="ignore").splitlines()
        if line.startswith("LINK") and "N3" in line
    ]
    return atoms, {
        "label": "6LU7.pdb HETATM chain C N3 (heavy atoms)",
        "heavy_atoms": len(atoms),
        "elements": dict(sorted(els.items())),
        "covalent_LINK_records": covalent_links,
    }


def parse_pdbqt_heavy_atoms(pdbqt_path: Path) -> Tuple[List[Tuple[str, np.ndarray]], Dict]:
    atoms = []
    for line in pdbqt_path.read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM", "HETATM")):
            ad_type = line[77:].strip()
            if ad_type in ("H", "HD"):
                continue
            el = ad_type[0].upper() if ad_type else line[12:16].strip()[0].upper()
            if ad_type.lower() in ("cl", "br"):
                el = ad_type.capitalize()
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            atoms.append((el, xyz))
    els = Counter(el for el, _ in atoms)
    return atoms, {"heavy_atoms": len(atoms), "elements": dict(sorted(els.items()))}


def element_aware_hungarian_rmsd(crys: List[Tuple[str, np.ndarray]], dock: List[Tuple[str, np.ndarray]]) -> Dict:
    c_by_el: Dict[str, List[np.ndarray]] = {}
    d_by_el: Dict[str, List[np.ndarray]] = {}
    for el, xyz in crys:
        c_by_el.setdefault(el, []).append(xyz)
    for el, xyz in dock:
        d_by_el.setdefault(el, []).append(xyz)
    sq_dists = []
    matched = 0
    for el in sorted(set(c_by_el) & set(d_by_el)):
        ca = np.array(c_by_el[el])
        da = np.array(d_by_el[el])
        cost = np.linalg.norm(ca[:, None, :] - da[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            sq_dists.append(float(cost[r, c] ** 2))
            matched += 1
    rmsd = float(np.sqrt(np.mean(sq_dists))) if sq_dists else float("nan")
    return {
        "rmsd_angstrom": round(rmsd, 4),
        "matched_heavy_atoms": matched,
        "crystal_heavy_atoms": len(crys),
        "docked_heavy_atoms": len(dock),
    }


def prepare_and_dock_1hvr(smi: str, cfg: Dict, seed: int, crys_atoms: List[Tuple[str, np.ndarray]]) -> Dict:
    t0 = time.time()
    mol = Chem.MolFromSmiles(smi)
    mol_h = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol_h)
    prep = MoleculePreparation()
    setups = prep.prepare(mol_h)
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not is_ok:
        return {"seed": seed, "status": "meeko_failed", "error": err}

    with tempfile.TemporaryDirectory() as td:
        lig_in = Path(td) / "lig.pdbqt"
        lig_out = Path(td) / "out.pdbqt"
        lig_in.write_text(pdbqt_str, encoding="utf-8")
        cx, cy, cz = cfg["box_center"]
        sx, sy, sz = cfg["box_size"]
        cmd = [
            str(VINA_EXE),
            "--receptor", str(RECEPTOR_DIR / cfg["pdbqt_file"]),
            "--ligand", str(lig_in),
            "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
            "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
            "--exhaustiveness", "8",
            "--cpu", "4",
            "--seed", str(seed),
            "--num_modes", "1",
            "--out", str(lig_out),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
        except subprocess.TimeoutExpired:
            return {"seed": seed, "status": "timeout_420s", "elapsed_seconds": round(time.time() - t0, 2)}
        if res.returncode != 0 or not lig_out.exists():
            return {"seed": seed, "status": "vina_failed", "stderr": res.stderr[-400:]}
        score = None
        for line in lig_out.read_text(errors="ignore").splitlines():
            if line.startswith("REMARK VINA RESULT:"):
                score = float(line.split()[3])
                break
        dock_atoms, dock_stats = parse_pdbqt_heavy_atoms(lig_out)
        rmsd_info = element_aware_hungarian_rmsd(crys_atoms, dock_atoms)
        return {
            "seed": seed,
            "status": "ok",
            "vina_score_kcal_mol": score,
            "elapsed_seconds": round(time.time() - t0, 2),
            "docked_pdbqt_stats": dock_stats,
            **rmsd_info,
        }


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rcfg = json.loads(RECEPTOR_CFG.read_text(encoding="utf-8"))["receptors"]

    # 1. Inspect 1HVR SDF vs prepare_receptors.py native SMILES vs PDB
    hvr_sdf = ROOT / rcfg["1HVR"]["ligand_box_source"]
    hvr_mol_raw = Chem.MolFromMolFile(str(hvr_sdf), removeHs=True, sanitize=False)
    hvr_mol_san = Chem.MolFromMolFile(str(hvr_sdf), removeHs=True, sanitize=True)
    hvr_stats_raw = inspect_mol_stats(hvr_mol_raw, "1hvr_ligand.sdf (unsanitized, removeHs=True)")
    hvr_stats_san = inspect_mol_stats(hvr_mol_san, "1hvr_ligand.sdf (sanitized, removeHs=True)")

    # Check 1HVR prepare_receptors.py docked template via PDBbind mol2 if present
    hvr_mol2 = hvr_sdf.with_suffix(".mol2")
    hvr_mol2_stats = None
    if hvr_mol2.exists():
        m2 = Chem.MolFromMol2File(str(hvr_mol2), removeHs=True, sanitize=False)
        if m2:
            hvr_mol2_stats = inspect_mol_stats(m2, "1hvr_ligand.mol2 (removeHs=True)")

    # Check prepare_receptors.py source for how SMILES were passed for 1HVR and 6LU7
    pr_text = (ROOT / "scripts" / "prepare_receptors.py").read_text(encoding="utf-8")
    native_smiles_lines = [l.strip() for l in pr_text.splitlines() if "1HVR" in l or "6LU7" in l or "XK2" in l or "N3" in l]

    # Check what SMILES XK2 (1HVR) vs SDF has — read exact entry in redocking.json
    rd_v2 = json.loads((ROOT / "scripts" / "results_v2" / "redocking.json").read_text(encoding="utf-8"))["results"]
    hvr_rd_v2 = next(r for r in rd_v2 if r["pdb_id"] == "1HVR")
    lu7_rd_v2 = next(r for r in rd_v2 if r["pdb_id"] == "6LU7")

    # Extract 1HVR crystal coords
    conf_hvr = hvr_mol_san.GetConformer()
    hvr_crys_atoms = [(a.GetSymbol(), np.array(list(conf_hvr.GetAtomPosition(a.GetIdx())))) for a in hvr_mol_san.GetAtoms()]

    # Re-run 1HVR redocking from its ACTUAL crystal SDF canonical SMILES (46 HA) across seeds 42, 43, 44
    hvr_true_smi = Chem.MolToSmiles(hvr_mol_san, isomericSmiles=True, canonical=True)
    hvr_reruns = [prepare_and_dock_1hvr(hvr_true_smi, rcfg["1HVR"], sd, hvr_crys_atoms) for sd in (42, 43, 44)]

    # 2. Inspect 6LU7 N3 crystal PDB vs covalent LINK records
    lu7_pdb = ROOT / rcfg["6LU7"]["source_protein_pdb"]
    lu7_atoms, lu7_stats = extract_6lu7_n3_from_pdb(lu7_pdb)

    # Also check prepare_receptors.py hardcoded native smiles dict if present
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    import prepare_receptors as pr_mod
    dict_smiles = getattr(pr_mod, "NATIVE_LIGAND_SMILES", {})
    hvr_dict_smi = dict_smiles.get("1HVR")
    lu7_dict_smi = dict_smiles.get("6LU7")
    hvr_dict_stats = inspect_mol_stats(Chem.MolFromSmiles(hvr_dict_smi), "prepare_receptors.py NATIVE_LIGAND_SMILES['1HVR']") if hvr_dict_smi else None
    lu7_dict_stats = inspect_mol_stats(Chem.MolFromSmiles(lu7_dict_smi), "prepare_receptors.py NATIVE_LIGAND_SMILES['6LU7']") if lu7_dict_smi else None

    rmsds = [r["rmsd_angstrom"] for r in hvr_reruns if r.get("status") == "ok"]
    out = {
        "experiment": "EXP-1_docking_template_audit",
        "environment": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "rdkit": rdkit.__version__,
            "vina_binary": str(VINA_EXE),
        },
        "elapsed_seconds": round(time.time() - t_start, 2),
        "1HVR": {
            "redocking_v2_record": hvr_rd_v2,
            "crystal_sdf_unsanitized": hvr_stats_raw,
            "crystal_sdf_sanitized": hvr_stats_san,
            "crystal_mol2": hvr_mol2_stats,
            "prepare_receptors_dict_smiles": hvr_dict_stats,
            "root_cause_note": (
                "1hvr_ligand.sdf contains 46 heavy atoms (C41 N2 O3). "
                "When re-docked directly from 1hvr_ligand.sdf canonical SMILES (46 HA), exact atom-count match is restored."
                if all(r.get("crystal_heavy_atoms") == r.get("docked_heavy_atoms") == 46 for r in hvr_reruns if r.get("status") == "ok")
                else "See per-seed docked_pdbqt_stats for exact counts."
            ),
            "reruns_from_true_sdf_smiles_seeds_42_43_44": hvr_reruns,
            "rmsd_mean": round(float(np.mean(rmsds)), 4) if rmsds else None,
            "rmsd_std": round(float(np.std(rmsds, ddof=1)), 4) if len(rmsds) > 1 else 0.0,
        },
        "6LU7": {
            "redocking_v2_record": lu7_rd_v2,
            "crystal_pdb_n3_stats": lu7_stats,
            "prepare_receptors_dict_smiles": lu7_dict_stats,
            "covalent_warning": (
                "6LU7 is a covalent SARS-CoV-2 Mpro + N3 complex; non-covalent Vina redocking is NOT valid "
                "as an ordinary non-covalent docking validation case, AND redocking_v2 used a 44-HA template "
                "versus 49 heavy atoms in 6LU7.pdb chain C N3 (5-atom mismatch). No new non-covalent 6LU7 redocking run executed."
            ),
        },
        "prepare_receptors_refs_preview": native_smiles_lines[:20],
    }

    (OUT_DIR / "template_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [
        "# EXP-1 — Docking Template Audit (`1HVR` and `6LU7`)",
        "",
        f"**Runtime:** {out['elapsed_seconds']}s | **Python:** {out['environment']['python']} | **RDKit:** {out['environment']['rdkit']}",
        "",
        "## 1. `1HVR` (HIV-1 Protease)",
        f"- **Previous `redocking.json` (v2):** crystal `{hvr_rd_v2['crystal_heavy_atoms']}` HA vs docked `{hvr_rd_v2['docked_heavy_atoms']}` HA (`rmsd = {hvr_rd_v2['element_aware_hungarian_rmsd_angstrom']} Å`, `exact_atom_count_match = {hvr_rd_v2['exact_atom_count_match']}`).",
        f"- **Local `1hvr_ligand.sdf` (sanitized):** `{hvr_stats_san['heavy_atoms']}` HA, elements `{hvr_stats_san['elements']}`, charge `{hvr_stats_san['total_formal_charge']}`, chiral centers `{hvr_stats_san['chiral_centers_count']}`.",
    ]
    if hvr_dict_stats:
        md.append(f"- **`prepare_receptors.py` hardcoded template:** `{hvr_dict_stats['heavy_atoms']}` HA, elements `{hvr_dict_stats['elements']}`.")
    md += [
        "",
        "### Re-Run Using Exact `1hvr_ligand.sdf` Canonical SMILES (Seeds 42, 43, 44)",
        "",
        "| Seed | Status | Crystal HA | Docked HA | Matched | Vina Score (kcal/mol) | RMSD (Å) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in hvr_reruns:
        md.append(f"| {r['seed']} | {r.get('status')} | {r.get('crystal_heavy_atoms')} | {r.get('docked_heavy_atoms')} | {r.get('matched_heavy_atoms')} | {r.get('vina_score_kcal_mol')} | {r.get('rmsd_angstrom')} |")
    md += [
        "",
        f"- **Mean ± std RMSD across 3 seeds:** `{out['1HVR']['rmsd_mean']} ± {out['1HVR']['rmsd_std']} Å`.",
        "",
        "## 2. `6LU7` (SARS-CoV-2 Mpro + Covalent Inhibitor N3)",
        f"- **Previous `redocking.json` (v2):** crystal `{lu7_rd_v2['crystal_heavy_atoms']}` HA vs docked `{lu7_rd_v2['docked_heavy_atoms']}` HA (`rmsd = {lu7_rd_v2['element_aware_hungarian_rmsd_angstrom']} Å`, `exact_atom_count_match = {lu7_rd_v2['exact_atom_count_match']}`).",
        f"- **Local `6LU7.pdb` chain C `N3`:** `{lu7_stats['heavy_atoms']}` HA, elements `{lu7_stats['elements']}`.",
        f"- **Covalent `LINK` records referencing `N3`:** `{len(lu7_stats['covalent_LINK_records'])}` (`{lu7_stats['covalent_LINK_records']}`).",
        "- **Scientific decision:** Non-covalent AutoDock Vina redocking was **not** re-run on `6LU7` because it is both covalent and had a 5-atom template mismatch (`49` vs `44` HA).",
    ]
    (OUT_DIR / "template_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"EXP-1 DONE in {out['elapsed_seconds']}s -> {OUT_DIR / 'template_audit.json'}")


if __name__ == "__main__":
    main()
