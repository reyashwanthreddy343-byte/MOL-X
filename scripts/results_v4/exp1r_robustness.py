"""
C4: Docking Robustness Check for 1X70, 1IEP, 2B8L, 1HVR (6LU7 excluded as covalent).
Exhaustiveness=32, num_modes=9, seeds=42,43,44, fresh ETKDGv3 conformer per seed, same box.
Reports top-ranked-mode (mode 1) and best-of-9 CalcRMS, Vina score, whether any mode < 2 A.
For 1HVR also reports CalcRMS with and without symmetry handling.
Saves pose SDFs for seed 42 into scripts/results_v4/docking_poses/ for visualization.
Writes scripts/results_v4/exp1r_robustness.json.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from meeko import MoleculePreparation, PDBQTMolecule, PDBQTWriterLegacy, RDKitMolCreate
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "scripts" / "results_v4"
POSE_DIR = OUT_DIR / "docking_poses"
RECEPTOR_DIR = ROOT / "backend" / "app" / "data" / "receptors"
RECEPTOR_CFG = RECEPTOR_DIR / "receptors_config.json"
VINA_EXE = ROOT / "tools" / "vina" / "vina.exe"
TARGETS = ["1X70", "1IEP", "2B8L", "1HVR"]
SEEDS = [42, 43, 44]


def load_crystal_sdf_heavy(sdf_path: Path) -> Chem.Mol:
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=True)
    if mol is None:
        mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=False)
        mol.UpdatePropertyCache(strict=False)
    return mol


def clean_dock_mol(mol: Chem.Mol) -> Chem.Mol:
    dock_mol = Chem.RemoveHs(mol)
    rw = Chem.RWMol(dock_mol)
    dummy_idxs = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
    for di in sorted(dummy_idxs, reverse=True):
        rw.RemoveAtom(di)
    clean = rw.GetMol()
    Chem.SanitizeMol(clean)
    return clean


def direct_no_symm_rmsd(dock_mol: Chem.Mol, crys_mol: Chem.Mol) -> float | None:
    """Compute coordinate RMSD using the first deterministic GetSubstructMatch (no symmetry permutation)."""
    match = dock_mol.GetSubstructMatch(crys_mol)
    if not match or len(match) != crys_mol.GetNumHeavyAtoms():
        return None
    c_pos = crys_mol.GetConformer().GetPositions()
    d_pos = dock_mol.GetConformer().GetPositions()[list(match)]
    diff = d_pos - c_pos
    return float(math.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def symm_calc_rms(dock_mol: Chem.Mol, crys_mol: Chem.Mol) -> float:
    match = dock_mol.GetSubstructMatch(crys_mol)
    if match and len(match) == crys_mol.GetNumHeavyAtoms() and dock_mol.GetNumHeavyAtoms() == crys_mol.GetNumHeavyAtoms():
        reord = Chem.RenumberAtoms(dock_mol, list(match))
        return float(rdMolAlign.CalcRMS(reord, crys_mol))
    return float(rdMolAlign.CalcRMS(dock_mol, crys_mol))


def run_one(pdb_id: str, cfg: Dict, seed: int) -> Dict:
    t0 = time.time()
    sdf_path = ROOT / cfg["ligand_box_source"]
    crys_mol = load_crystal_sdf_heavy(sdf_path)
    smi = Chem.MolToSmiles(crys_mol, canonical=True)

    lig_template = Chem.MolFromSmiles(smi)
    lig_h = Chem.AddHs(lig_template)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    AllChem.EmbedMolecule(lig_h, params)
    AllChem.MMFFOptimizeMolecule(lig_h)

    prep = MoleculePreparation()
    setups = prep.prepare(lig_h)
    lig_pdbqt_str, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        return {"pdb_id": pdb_id, "seed": seed, "status": "meeko_failed", "error": err}

    with tempfile.TemporaryDirectory() as td:
        lig_in = Path(td) / f"{pdb_id}_in.pdbqt"
        lig_out = Path(td) / f"{pdb_id}_out.pdbqt"
        lig_in.write_text(lig_pdbqt_str, encoding="utf-8")
        cx, cy, cz = cfg["box_center"]
        sx, sy, sz = cfg["box_size"]
        cmd = [
            str(VINA_EXE),
            "--receptor", str(RECEPTOR_DIR / cfg["pdbqt_file"]),
            "--ligand", str(lig_in),
            "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
            "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
            "--exhaustiveness", "32",
            "--cpu", "4",
            "--seed", str(seed),
            "--num_modes", "9",
            "--out", str(lig_out),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return {"pdb_id": pdb_id, "seed": seed, "status": "timeout_600s", "elapsed_seconds": round(time.time() - t0, 2)}
        if res.returncode != 0 or not lig_out.exists():
            return {"pdb_id": pdb_id, "seed": seed, "status": "vina_failed", "stderr": res.stderr[-300:]}

        out_text = lig_out.read_text(encoding="utf-8", errors="ignore")
        scores = []
        for line in out_text.splitlines():
            if line.startswith("REMARK VINA RESULT:"):
                scores.append(float(line.split()[3]))

        pdbqt_mol = PDBQTMolecule(out_text, is_dlg=False, skip_typing=True)
        rdkit_mols = RDKitMolCreate.from_pdbqt_mol(pdbqt_mol)
        if not rdkit_mols or rdkit_mols[0] is None:
            return {"pdb_id": pdb_id, "seed": seed, "status": "meeko_rdkit_recreate_failed"}

        # RDKitMolCreate returns a single Mol with multiple conformers (1 per mode)
        base_mol = clean_dock_mol(rdkit_mols[0])
        n_modes = base_mol.GetNumConformers()
        mode_rmsds_symm = []
        mode_rmsds_nosymm = []
        for cid in range(n_modes):
            m_single = Chem.Mol(base_mol)
            m_single.RemoveAllConformers()
            m_single.AddConformer(base_mol.GetConformer(cid), assignId=True)
            mode_rmsds_symm.append(round(symm_calc_rms(m_single, crys_mol), 4))
            ns = direct_no_symm_rmsd(m_single, crys_mol)
            mode_rmsds_nosymm.append(round(ns, 4) if ns is not None else None)

        if seed == 42:
            POSE_DIR.mkdir(parents=True, exist_ok=True)
            m_top = Chem.Mol(base_mol)
            m_top.RemoveAllConformers()
            m_top.AddConformer(base_mol.GetConformer(0), assignId=True)
            Chem.MolToMolFile(m_top, str(POSE_DIR / f"{pdb_id}_mode1.sdf"))

        top1 = mode_rmsds_symm[0] if mode_rmsds_symm else None
        best9 = min(mode_rmsds_symm) if mode_rmsds_symm else None
        top1_nosymm = mode_rmsds_nosymm[0] if mode_rmsds_nosymm else None
        best9_nosymm = min([x for x in mode_rmsds_nosymm if x is not None], default=None)

        return {
            "pdb_id": pdb_id,
            "seed": seed,
            "status": "ok",
            "n_modes": n_modes,
            "top_vina_score": scores[0] if scores else None,
            "top1_calcrms_symm": top1,
            "best_of_9_calcrms_symm": best9,
            "any_mode_lt_2A": bool(best9 is not None and best9 < 2.0),
            "top1_nosymm": top1_nosymm,
            "best_of_9_nosymm": best9_nosymm,
            "all_mode_rmsds_symm": mode_rmsds_symm,
            "elapsed_seconds": round(time.time() - t0, 2),
        }


def main():
    t0 = time.time()
    cfg_all = json.loads(RECEPTOR_CFG.read_text(encoding="utf-8"))["receptors"]
    runs = []
    for pdb_id in TARGETS:
        for seed in SEEDS:
            r = run_one(pdb_id, cfg_all[pdb_id], seed)
            runs.append(r)
            print(f"[{pdb_id} s={seed}] {r['status']} top1={r.get('top1_calcrms_symm')} best9={r.get('best_of_9_calcrms_symm')} score={r.get('top_vina_score')} ({r.get('elapsed_seconds')}s)", flush=True)

    summary = {}
    for pdb_id in TARGETS:
        sub = [r for r in runs if r["pdb_id"] == pdb_id and r["status"] == "ok"]
        summary[pdb_id] = {
            "n_ok": len(sub),
            "top1_rmsds": [r["top1_calcrms_symm"] for r in sub],
            "best9_rmsds": [r["best_of_9_calcrms_symm"] for r in sub],
            "top_scores": [r["top_vina_score"] for r in sub],
            "any_mode_lt_2A_count": sum(1 for r in sub if r["any_mode_lt_2A"]),
            "top1_nosymm": [r["top1_nosymm"] for r in sub],
            "best9_nosymm": [r["best_of_9_nosymm"] for r in sub],
        }

    out = {
        "experiment": "EXP-1R_docking_robustness_exh32",
        "exhaustiveness": 32,
        "num_modes": 9,
        "seeds": SEEDS,
        "excluded": {"6LU7": "covalent LINK SG CYS A 145 -- C20 PJE C 5 (~1.79 A)"},
        "summary": summary,
        "runs": runs,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp1r_robustness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"EXP-1R robustness complete ({out['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
