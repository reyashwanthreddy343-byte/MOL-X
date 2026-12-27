"""Layer A API regression tests (FastAPI TestClient)."""
import base64
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from rdkit import Chem

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app.main import app  # noqa: E402

client = TestClient(app)
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def test_similarity_aspirin_non_empty():
    r = client.get(f"/similarity/{ASPIRIN}?top_n=5")
    assert r.status_code == 200
    data = r.json()
    assert len(data["matches"]) > 0, f"Expected non-empty matches, got {data}"
    assert data["matches"][0]["tanimoto"] == 1.0


def test_diffusion_stages_valid_smiles_and_relabeled():
    b64 = base64.urlsafe_b64encode(ASPIRIN.encode()).decode().rstrip("=")
    r = client.get(f"/diffusion-stages/{b64}")
    assert r.status_code == 200
    data = r.json()
    assert data.get("illustrative_only") is True
    for stage in data["stages"]:
        assert "EGNN reconstructing" not in stage["description"]
        mol = Chem.MolFromSmiles(stage["smiles"])
        assert mol is not None, f"Invalid SMILES in stage {stage['stage']}: {stage['smiles']}"


def test_admet_aspirin():
    r = client.get(f"/admet/{ASPIRIN}")
    assert r.status_code == 200
    data = r.json()
    assert data["smiles"] == ASPIRIN
    assert "endpoints" in data and len(data["endpoints"]) >= 3
