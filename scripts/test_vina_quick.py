"""Quick test: score 5 neutral drug-like molecules via Vina, confirm vina_docking method."""
import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'backend')

from scripts.vina_score import VinaScoringInterface

v = VinaScoringInterface()
print("[OK] VinaScoringInterface initialized")
print(f"[OK] Vina path: {v.vina_path}")

test_smiles = [
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",   # Ibuprofen
    "CC(=O)Nc1ccc(O)cc1",            # Paracetamol
    "Cc1ccccc1",                     # Toluene
    "O=C(O)c1ccccc1O",              # Salicylic acid
    "c1ccc2ccccc2c1",                # Naphthalene
]

for smi in test_smiles:
    res = v.score_smiles(smi, target='hiv')
    src = res.get('source', '?').upper()[:4]
    score = res.get('score', None)
    err = res.get('error', None)
    if err:
        print(f"  [FAIL/{src}] {smi[:40]}  -> ERR: {err[:80]}")
        if 'stdout' in res:
            print(f"             Stdout: {res['stdout'][:200]}")
        if 'stderr' in res:
            print(f"             Stderr: {res['stderr'][:200]}")
    else:
        print(f"  [PASS/{src}] {smi[:40]}  -> score={score}")
