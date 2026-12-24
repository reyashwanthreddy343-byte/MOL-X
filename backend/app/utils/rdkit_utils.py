from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, QED, rdMolDescriptors
from rdkit.Chem import AllChem
import random

def compute_molecule_properties(mol):
    """Compute all properties for a molecule"""
    if mol is None:
        return None
    
    try:
        # Basic properties
        qed = QED.qed(mol)
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        h_donors = Descriptors.NumHDonors(mol)
        h_acceptors = Descriptors.NumHAcceptors(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        
        # Calculate binding affinity via Vina bridge (enforcing scoring provenance)
        try:
            from .vina_bridge import score_binding_with_provenance
            smi = Chem.MolToSmiles(mol)
            score_meta = score_binding_with_provenance(smi, target="cancer")
            binding_affinity = round(float(score_meta["binding_affinity"]), 2)
            binding_method = score_meta["binding_score_method"]
            vina_detected = score_meta["vina_binary_detected"]
            docking_err = score_meta["docking_error"]
        except Exception:
            binding_affinity = round(-8.0 - (qed * 3.5), 2)
            binding_method = "rdkit_heuristic_fallback"
            vina_detected = False
            docking_err = "vina_bridge import error"

        # Lipinski rule check
        lipinski_ok = (h_donors <= 5 and h_acceptors <= 10 and mw <= 500 and logp <= 5)
        
        return {
            "qed": round(qed, 2),
            "tpsa": round(tpsa, 1),         # Topological polar surface area (previously mislabeled 'sa')
            "molecular_weight": round(mw, 2),
            "logp": round(logp, 2),
            "h_donors": int(h_donors),
            "h_acceptors": int(h_acceptors),
            "binding_affinity": binding_affinity,
            "binding_score_method": binding_method,
            "vina_binary_detected": vina_detected,
            "docking_error": docking_err,
            "lipinski": "✅ OK" if lipinski_ok else "⚠️ Check"
        }
    except:
        return None


def generate_3d_coords(smiles):
    """Generate 3D coordinates from SMILES"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=random.randint(1, 999))
    AllChem.MMFFOptimizeMolecule(mol)
    return mol