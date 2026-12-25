"""
scripts/scoring_power.py
========================
AutoDock Vina scoring-power check on 30 random test-split complexes from
backend/app/data/processed_v2/test.csv that exist locally in
backend/app/data/pdbbind/general-set/ (seed=42).

For each complex:
  1. Prepare receptor PDBQT with meeko (mk_prepare_receptor)
  2. Compute docking box from co-crystal ligand (span + 10 A, min 20 A)
  3. Dock crystal ligand's canonical SMILES from a FRESH RDKit ETKDGv3 conformer
     (exhaustiveness=8, seed=42)
  4. Incrementally write results to scripts/results_v2/scoring_power.json
     after every complex so progress is preserved.

Reports Pearson r and Spearman rho between Vina score (kcal/mol) and
experimental pAff (more negative Vina score should correlate with higher pAff,
so expected correlation is negative).
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.stats import pearsonr, spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "backend" / "app" / "data" / "processed_v2" / "test.csv"
GENERAL_SET = ROOT / "backend" / "app" / "data" / "pdbbind" / "general-set"
VINA_EXE = ROOT / "tools" / "vina" / "vina.exe"
OUT_JSON = ROOT / "scripts" / "results_v2" / "scoring_power.json"

N_SAMPLE = 30
SEED = 42
EXHAUSTIVENESS = 8


def build_folder_map() -> Dict[str, Path]:
    fmap: Dict[str, Path] = {}
    for ydir in sorted(GENERAL_SET.iterdir()):
        if not ydir.is_dir():
            continue
        for cdir in ydir.iterdir():
            if cdir.is_dir():
                fmap[cdir.name.lower()] = cdir
    return fmap


def clean_pdb(src: Path, dst: Path) -> int:
    kept = 0
    lines = []
    with src.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            rec = line[:6]
            if rec == "ATOM  ":
                lines.append(line)
                kept += 1
            elif rec == "TER   ":
                lines.append(line)
    lines.append("END\n")
    dst.write_text("".join(lines), encoding="utf-8")
    return kept


def prepare_ligand_fresh(smiles: str, out_path: Path, seed: int = SEED) -> bool:
    mol = Chem.MolFromSmiles(smiles)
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
        if AllChem.EmbedMolecule(mol, params2) != 0:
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
    pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(setups[0])
    if not is_ok:
        return False
    out_path.write_text(pdbqt_str, encoding="utf-8")
    return True


def write_summary(out_path: Path, results: List[dict], failures: List[dict], total_selected: int, t0: float, status: str) -> None:
    ok_scores = [r["vina_score_kcal_mol"] for r in results]
    ok_paffs = [r["pAff"] for r in results]
    if len(ok_scores) >= 3 and np.std(ok_scores) > 1e-12 and np.std(ok_paffs) > 1e-12:
        pr, pp = pearsonr(ok_scores, ok_paffs)
        sr, sp = spearmanr(ok_scores, ok_paffs)
        corr = {
            "pearson_r": round(float(pr), 4),
            "pearson_p": float(f"{pp:.3e}"),
            "spearman_rho": round(float(sr), 4),
            "spearman_p": float(f"{sp:.3e}"),
            "note": "More negative Vina score corresponds to tighter predicted binding, so negative correlation with pAff indicates positive scoring power.",
        }
    else:
        corr = {"pearson_r": None, "spearman_rho": None, "note": "Insufficient completed complexes (<3)."}

    payload = {
        "status": status,
        "seed": SEED,
        "n_requested": total_selected,
        "n_finished": len(results),
        "n_failed": len(failures),
        "exhaustiveness": EXHAUSTIVENESS,
        "elapsed_seconds": round(time.time() - t0, 1),
        "correlation_vina_vs_pAff": corr,
        "results": results,
        "failures": failures,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    mk_exe = shutil.which("mk_prepare_receptor")
    if not mk_exe or not VINA_EXE.exists():
        raise RuntimeError(f"Missing required tool: mk_prepare_receptor={mk_exe}, vina={VINA_EXE.exists()}")

    fmap = build_folder_map()
    test_df = pd.read_csv(TEST_CSV)

    # Filter to complexes with both _protein.pdb and _ligand.sdf locally
    candidates = []
    for _, r in test_df.iterrows():
        pid = str(r["pdb_id"]).lower()
        cdir = fmap.get(pid)
        if cdir is None:
            continue
        prot = cdir / f"{pid}_protein.pdb"
        sdf = cdir / f"{pid}_ligand.sdf"
        if prot.exists() and sdf.exists():
            candidates.append({
                "pdb_id": pid,
                "smiles": str(r["smiles"]),
                "pAff": float(r["pAff"]),
                "affinity_type": str(r["affinity_type"]),
                "protein_pdb": prot,
                "ligand_sdf": sdf,
            })

    rng = random.Random(SEED)
    selected = rng.sample(candidates, min(N_SAMPLE, len(candidates)))
    print(f"Selected {len(selected)} local test complexes (from {len(candidates)} eligible).", flush=True)

    results: List[dict] = []
    failures: List[dict] = []
    write_summary(OUT_JSON, results, failures, len(selected), t0, "running")

    for i, item in enumerate(selected, 1):
        pid = item["pdb_id"]
        print(f"[{i:02d}/{len(selected)}] {pid.upper()} (pAff={item['pAff']:.3f})...", flush=True)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                # Box from crystal SDF coordinates
                mol_crys = next((m for m in Chem.SDMolSupplier(str(item["ligand_sdf"]), removeHs=True, sanitize=True) if m is not None), None)
                if mol_crys is None or mol_crys.GetNumConformers() == 0:
                    raise RuntimeError("crystal_sdf_parse_failed")
                pos = mol_crys.GetConformer().GetPositions()
                center = [round(float(x), 3) for x in pos.mean(axis=0)]
                size = [round(float(x), 3) for x in np.maximum((pos.max(axis=0) - pos.min(axis=0)) + 10.0, 20.0)]

                # Clean protein and prepare receptor with meeko
                c_pdb = tmp / f"{pid}_clean.pdb"
                n_atoms = clean_pdb(item["protein_pdb"], c_pdb)
                if n_atoms == 0:
                    raise RuntimeError("empty_cleaned_protein_pdb")

                out_base = tmp / f"{pid}_rec"
                mk_res = subprocess.run(
                    [
                        mk_exe,
                        "--read_pdb", str(c_pdb),
                        "-o", str(out_base),
                        "-p",
                        "--default_altloc", "A",
                        "-x",
                        "--box_center", str(center[0]), str(center[1]), str(center[2]),
                        "--box_size", str(size[0]), str(size[1]), str(size[2]),
                    ],
                    capture_output=True, text=True, timeout=180,
                )
                rec_pdbqt = out_base.with_suffix(".pdbqt")
                if not rec_pdbqt.exists():
                    alt = tmp / f"{pid}_rec_rigid.pdbqt"
                    if alt.exists():
                        alt.rename(rec_pdbqt)
                if mk_res.returncode != 0 or not rec_pdbqt.exists():
                    raise RuntimeError("meeko_receptor_prep_failed")

                # Prepare fresh ligand conformer
                lig_pdbqt = tmp / "lig.pdbqt"
                if not prepare_ligand_fresh(item["smiles"], lig_pdbqt, seed=SEED):
                    raise RuntimeError("fresh_ligand_prep_failed")

                # Dock with AutoDock Vina
                out_pdbqt = tmp / "out.pdbqt"
                v_res = subprocess.run(
                    [
                        str(VINA_EXE),
                        "--receptor", str(rec_pdbqt),
                        "--ligand", str(lig_pdbqt),
                        "--out", str(out_pdbqt),
                        "--center_x", str(center[0]), "--center_y", str(center[1]), "--center_z", str(center[2]),
                        "--size_x", str(size[0]), "--size_y", str(size[1]), "--size_z", str(size[2]),
                        "--exhaustiveness", str(EXHAUSTIVENESS),
                        "--num_modes", "3",
                        "--seed", str(SEED),
                    ],
                    capture_output=True, text=True, timeout=300,
                )
                score = None
                for line in v_res.stdout.splitlines():
                    if line.strip().startswith("1 "):
                        parts = line.split()
                        if len(parts) >= 2:
                            try:
                                score = float(parts[1])
                                break
                            except ValueError:
                                pass
                if score is None:
                    raise RuntimeError("vina_score_parse_failed")

                results.append({
                    "pdb_id": pid,
                    "pAff": item["pAff"],
                    "affinity_type": item["affinity_type"],
                    "vina_score_kcal_mol": score,
                    "box_center": center,
                    "box_size": size,
                })
                print(f"    -> OK vina={score:.3f} kcal/mol", flush=True)
        except subprocess.TimeoutExpired:
            failures.append({"pdb_id": pid, "reason": "timeout"})
            print("    -> FAIL timeout", flush=True)
        except Exception as e:
            failures.append({"pdb_id": pid, "reason": str(e)[:120]})
            print(f"    -> FAIL {str(e)[:80]}", flush=True)

        write_summary(OUT_JSON, results, failures, len(selected), t0, "running")

    write_summary(OUT_JSON, results, failures, len(selected), t0, "complete")
    print(f"\nDONE: finished={len(results)}, failed={len(failures)}, saved={OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
