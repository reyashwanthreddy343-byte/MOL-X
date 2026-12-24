"""
scripts/vina_score.py
======================
GAP 2 — AutoDock Vina Integration Interface
Provides a subprocess wrapper for AutoDock Vina docking scoring.

Architecture:
  1. VinaScoringInterface — wraps the Vina binary via subprocess
  2. RDKitFallbackScorer — used when Vina binary is unavailable
     (transparently documented as an approximation)

INSTALLATION:
  Download Vina from: https://github.com/ccsb-scripps/AutoDock-Vina/releases
  Place vina.exe (Windows) in tools/vina/vina.exe OR add to PATH.

Usage:
  from scripts.vina_score import get_scorer
  scorer = get_scorer()
  result = scorer.score_smiles("CC(=O)Nc1ccc(O)cc1", target="cancer")
  print(result)  # {"vina_score": -7.2, "source": "vina", ...}

Run standalone:
  python scripts/vina_score.py --smiles "CC(=O)Nc1ccc(O)cc1" --target cancer
"""

import sys, os, subprocess, tempfile, json, argparse, shutil
from pathlib import Path
from typing import Optional, Dict

ROOT = Path(__file__).parent.parent

# ── RDKit ──────────────────────────────────────────────────────────
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    RDKIT_OK = True
except ImportError:
    RDKIT_OK = False

try:
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    MEEKO_OK = True
except ImportError:
    MEEKO_OK = False

# ── Protein Target Configs (loaded from receptors_config.json) ──────
RECEPTOR_CONFIG_PATH = ROOT / "backend" / "app" / "data" / "receptors" / "receptors_config.json"

TARGET_TO_PDB = {
    "cancer":       "1IEP",
    "alzheimers":   "2B8L",
    "diabetes":     "1X70",
    "covid":        "6LU7",
    "hiv":          "1HVR",
    "tb":           "2NSD",
    "tuberculosis": "2NSD",
    "malaria":      "1J3I",
    "parkinsons":   "7LI3",
}


def load_protein_targets() -> Dict[str, Dict]:
    """Load real co-crystal docking boxes from receptors_config.json."""
    cfg_receptors = {}
    if RECEPTOR_CONFIG_PATH.exists():
        try:
            raw = json.loads(RECEPTOR_CONFIG_PATH.read_text(encoding="utf-8"))
            cfg_receptors = raw.get("receptors", {})
        except Exception:
            cfg_receptors = {}

    targets: Dict[str, Dict] = {}
    for key, pdb_id in TARGET_TO_PDB.items():
        if pdb_id in cfg_receptors:
            entry = cfg_receptors[pdb_id]
            targets[key] = {
                "pdb_id": pdb_id,
                "name": entry.get("name", pdb_id),
                "box_center": tuple(entry["box_center"]),
                "box_size": tuple(entry["box_size"]),
                "prepared": True,
            }
        else:
            targets[key] = {
                "pdb_id": pdb_id,
                "name": pdb_id,
                "box_center": None,
                "box_size": None,
                "prepared": False,
            }
    return targets


PROTEIN_TARGETS = load_protein_targets()


class RDKitFallbackScorer:
    """
    Fallback binding affinity estimator using RDKit descriptors.

    IMPORTANT DISCLOSURE (for paper Section III.B):
    This is an empirical heuristic, NOT a physics-based docking score.
    Formula: ΔG_approx = -0.5*(MW/100) - 0.8*logp + 0.6*ring_count - 3.5
    Calibrated to approximate Vina range [-12, -4] kcal/mol.

    Reference methodology: similar to AutoQSAR-type scoring.
    True Vina docking requires the binary and receptor PDBQT files.
    """

    def score_smiles(self, smiles: str, target: str = "cancer") -> Dict:
        if not RDKIT_OK:
            return {"error": "rdkit not available", "source": "error"}
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return {"error": "Invalid SMILES", "source": "error"}

            mw     = Descriptors.ExactMolWt(mol)
            logp   = Descriptors.MolLogP(mol)
            rings  = mol.GetRingInfo().NumRings()
            hbd    = Descriptors.NumHDonors(mol)
            hba    = Descriptors.NumHAcceptors(mol)
            tpsa   = Descriptors.TPSA(mol)

            # Empirical scoring function (documented approximation)
            score = -0.5 * (mw / 100) - 0.8 * logp + 0.6 * rings - 3.5
            score += -0.1 * hbd - 0.05 * hba
            score = max(-14.0, min(-2.0, score))  # clip to realistic range

            return {
                "smiles": smiles,
                "target": target,
                "vina_score_approx": round(float(score), 3),
                "source": "rdkit_empirical_heuristic",
                "disclosure": (
                    "This score is an empirical RDKit-derived approximation. "
                    "NOT equivalent to AutoDock Vina docking. See paper Section III.B."
                ),
                "mw": round(mw, 2),
                "logp": round(logp, 2),
                "rings": rings
            }
        except Exception as e:
            return {"error": str(e), "source": "error"}


class VinaScoringInterface:
    """
    AutoDock Vina subprocess wrapper.
    Requires:
      - vina binary at tools/vina/vina.exe (Windows) or in PATH
      - receptor PDBQT files at backend/app/data/receptors/<pdb_id>_receptor.pdbqt
    """

    def __init__(self):
        self.vina_path = self._find_vina()
        self.receptor_dir = ROOT / "backend" / "app" / "data" / "receptors"
        self.receptor_dir.mkdir(parents=True, exist_ok=True)

    def _find_vina(self) -> Optional[str]:
        """Locate vina binary."""
        # Check tools/vina/
        local = ROOT / "tools" / "vina" / "vina.exe"
        if local.exists():
            return str(local)
        # Check PATH
        vina = shutil.which("vina") or shutil.which("vina_1.2.5_linux_x86_64")
        return vina

    @property
    def available(self) -> bool:
        return self.vina_path is not None

    def smiles_to_pdbqt(self, smiles: str, out_path: str) -> bool:
        """Convert SMILES to 3D PDBQT via meeko (Scripps AutoDock) or OpenBabel."""
        if not RDKIT_OK:
            return False
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return False
            mol = Chem.AddHs(mol)
            res = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            if res != 0:
                res = AllChem.EmbedMolecule(mol, AllChem.ETKDG())
                if res != 0:
                    AllChem.Compute2DCoords(mol)
            try:
                AllChem.UFFOptimizeMolecule(mol)
            except Exception:
                pass

            # Primary: meeko MoleculePreparation (Scripps standard for Vina 1.2+)
            if MEEKO_OK:
                try:
                    preparator = MoleculePreparation()
                    mol_setups = preparator.prepare(mol)
                    for setup in mol_setups:
                        pdbqt_string, is_ok, err_msg = PDBQTWriterLegacy.write_string(setup)
                        if is_ok:
                            with open(out_path, "w", encoding="utf-8") as f:
                                f.write(pdbqt_string)
                            return Path(out_path).exists()
                except Exception:
                    pass

            # Fallback: OpenBabel
            sdf_path = out_path.replace(".pdbqt", ".sdf")
            writer = Chem.SDWriter(sdf_path)
            writer.write(mol)
            writer.close()

            obabel = shutil.which("obabel")
            if obabel:
                subprocess.run(
                    [obabel, sdf_path, "-O", out_path, "--partialcharge", "gasteiger"],
                    capture_output=True, timeout=30
                )
                return Path(out_path).exists()
            return False
        except Exception:
            return False

    def score_smiles(self, smiles: str, target: str = "cancer") -> Dict:
        if not self.available:
            return {"error": "Vina binary not found", "source": "error",
                    "install_guide": "https://github.com/ccsb-scripps/AutoDock-Vina/releases"}

        # Reload config dynamically so freshly prepared receptors are picked up
        targets = load_protein_targets()
        if target not in targets:
            return {"error": f"Unknown target: {target}", "source": "error"}

        cfg = targets[target]
        receptor_pdbqt = self.receptor_dir / f"{cfg['pdb_id']}_receptor.pdbqt"

        if not cfg.get("prepared") or cfg.get("box_center") is None or not receptor_pdbqt.exists():
            raise RuntimeError(
                f"receptor_not_prepared: target '{target}' ({cfg['pdb_id']}) has no prepared receptor PDBQT/box config."
            )

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                ligand_pdbqt = os.path.join(tmpdir, "ligand.pdbqt")
                out_pdbqt    = os.path.join(tmpdir, "out.pdbqt")
                out_log      = os.path.join(tmpdir, "out.log")

                if not self.smiles_to_pdbqt(smiles, ligand_pdbqt):
                    return {"error": "SMILES to PDBQT conversion failed", "source": "error"}

                cx, cy, cz = cfg["box_center"]
                sx, sy, sz = cfg["box_size"]

                cmd = [
                    self.vina_path,
                    "--receptor", str(receptor_pdbqt),
                    "--ligand",   ligand_pdbqt,
                    "--out",      out_pdbqt,
                    "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
                    "--size_x",   str(sx), "--size_y",   str(sy), "--size_z",   str(sz),
                    "--exhaustiveness", "8",
                    "--num_modes", "3"
                ]

                result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

                # Parse score from stdout
                score = None
                for line in result.stdout.splitlines():
                    if line.strip().startswith("1 "):
                        parts = line.split()
                        if len(parts) >= 2:
                            try:
                                score = float(parts[1])
                                break
                            except ValueError:
                                pass

                if score is None:
                    return {
                        "error": "Could not parse Vina score",
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                        "source": "vina"
                    }

                return {
                    "smiles": smiles,
                    "target": target,
                    "pdb_id": cfg["pdb_id"],
                    "vina_score_kcal_mol": score,
                    "score": score,
                    "source": "autodock_vina",
                    "vina_version": self.vina_path
                }

        except subprocess.TimeoutExpired:
            return {"error": "Vina timed out (>120s)", "source": "error"}
        except Exception as e:
            return {"error": str(e), "source": "error"}


def get_scorer():
    """
    Returns the best available scorer:
      - VinaScoringInterface if Vina binary is found
      - RDKitFallbackScorer otherwise (with documented disclosure)
    """
    vina = VinaScoringInterface()
    if vina.available:
        print(f"[OK] AutoDock Vina found: {vina.vina_path}")
        return vina
    else:
        print("! Vina binary not found. Using RDKit empirical fallback scorer.")
        print("  To install Vina: https://github.com/ccsb-scripps/AutoDock-Vina/releases")
        return RDKitFallbackScorer()


def main():
    parser = argparse.ArgumentParser(description="GAP 2 — Vina Scoring Interface")
    parser.add_argument("--smiles", type=str, default="CC(=O)Nc1ccc(O)cc1",
                        help="SMILES to score (default: Paracetamol)")
    parser.add_argument("--target", type=str, default="cancer",
                        choices=list(PROTEIN_TARGETS.keys()))
    args = parser.parse_args()

    print("=" * 65)
    print("MOL-X — GAP 2: Vina Scoring Interface")
    print("=" * 65)

    scorer = get_scorer()
    result = scorer.score_smiles(args.smiles, args.target)
    print(f"\nSMILES:  {args.smiles}")
    print(f"Target:  {args.target}")
    print(f"Result:  {json.dumps(result, indent=2)}")

    print("\nAvailable targets:")
    for t, cfg in PROTEIN_TARGETS.items():
        print(f"  {t:<12} -> PDB: {cfg['pdb_id']}")


if __name__ == "__main__":
    main()
