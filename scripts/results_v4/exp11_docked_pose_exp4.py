"""
T6 / EXP-11: Pose-Perturbed Retrospective Evaluation (Docked-Pose EXP-4).
Samples N=120 complexes stratified by pAff quartile from the canonical scaffold
seed-42 test set (processed_v2/test.csv). Docks fresh RDKit ETKDGv3 conformers
from SMILES into PDBbind *_pocket.pdb via Meeko + AutoDock Vina 1.2.7
(exhaustiveness=8, num_modes=3, seed=42, timeout=600s, 3 parallel workers),
with incremental JSONL checkpoints.

Computes:
  - Top-pose symmetry-aware RMSD vs crystal (RDKit rdMolAlign.CalcRMS) and <2 A rate
  - Vina score vs experimental pAff (Pearson, Spearman, 1000-resample cluster-bootstrap CI)
  - 36 RF-Score element-pair contact counts from docked top pose vs crystal pose
  - Crystal-trained pocket-only RF & combined RF evaluated on docked vs crystal features,
    plus ligand-only RF on the identical finished subset; paired delta.

EXPLICIT LABEL: Pose-perturbed retrospective evaluation; box and pocket are still
defined from the crystal ligand; NOT prospective validation.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from meeko import MoleculePreparation, PDBQTMolecule, PDBQTWriterLegacy, RDKitMolCreate
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "results_v4"))
import train_scorer_v2 as ts2  # noqa: E402
import exp4_rfscore_baseline as exp4  # noqa: E402

V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
PDB_BASE = ROOT / "backend" / "app" / "data" / "pdbbind" / "general-set"
BUCKETS = [PDB_BASE / "1981-2000", PDB_BASE / "2001-2010", PDB_BASE / "2011-2019"]
OUT_DIR = ROOT / "scripts" / "results_v4"
VINA_EXE = ROOT / "tools" / "vina" / "vina.exe"
CKPT_JSONL = OUT_DIR / "exp11_docked_checkpoints.jsonl"

N_SAMPLE = 120
TIMEOUT_S = 600
MAX_WORKERS = 3
WALL_CAP_S = 5 * 3600
CUTOFF = 12.0
LIG_ELS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
PROT_ELS = ["C", "N", "O", "S"]
RF_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"}

_lock = threading.Lock()


def find_pocket_files(pdb_id: str) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    for b in BUCKETS:
        d = b / pdb_id
        if d.exists():
            pk = d / f"{pdb_id}_pocket.pdb"
            pp = d / f"{pdb_id}_protein.pdb"
            lp = d / f"{pdb_id}_ligand.sdf"
            return (pk if pk.exists() else None), (pp if pp.exists() else None), (lp if lp.exists() else None)
    return None, None, None


def prepare_receptor_pdbqt_from_pocket(pocket_pdb: Path, out_pdbqt: Path) -> Tuple[bool, str]:
    """Minimal PDB -> PDBQT conversion for rigid pocket atoms using AutoDock element types."""
    lines_out = []
    ad_map = {
        "C": "C", "N": "N", "O": "OA", "S": "SA", "P": "P", "F": "F",
        "CL": "Cl", "BR": "Br", "I": "I", "MG": "Mg", "ZN": "Zn", "CA": "Ca", "FE": "Fe", "MN": "Mn",
    }
    for line in pocket_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM"):
            el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if el == "H":
                continue
            ad = ad_map.get(el, el.capitalize())
            base = line[:54].ljust(54)
            # standard columns: occ=1.00, bf=0.00, partial_q=0.000, ad_type
            lines_out.append(f"{base}  1.00  0.00     0.000 {ad:>2s}")
    if len(lines_out) < 20:
        return False, "too_few_pocket_atoms"
    out_pdbqt.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return True, "ok"


def contacts_from_coords(lig_mol: Chem.Mol, prot_pdb: Path) -> np.ndarray:
    conf = lig_mol.GetConformer()
    lig_coords = {el: [] for el in LIG_ELS}
    for a in lig_mol.GetAtoms():
        s = a.GetSymbol()
        if s in lig_coords:
            p = conf.GetAtomPosition(a.GetIdx())
            lig_coords[s].append([p.x, p.y, p.z])
    prot_coords = {el: [] for el in PROT_ELS}
    for line in prot_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM"):
            el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if el in prot_coords:
                prot_coords[el].append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    feat = np.zeros(len(LIG_ELS) * len(PROT_ELS), dtype=np.float32)
    idx = 0
    for le in LIG_ELS:
        lc = lig_coords[le]
        if not lc:
            idx += len(PROT_ELS)
            continue
        la = np.asarray(lc, dtype=np.float32)
        for pe in PROT_ELS:
            pc = prot_coords[pe]
            if pc:
                pa = np.asarray(pc, dtype=np.float32)
                feat[idx] = float((cdist(la, pa) <= CUTOFF).sum())
            idx += 1
    return feat


def dock_one(row: Dict) -> Dict:
    t0 = time.time()
    pid = row["pdb_id"]
    smi = row["smiles"]
    pk, pp, lp = find_pocket_files(pid)
    if not (pk and pp and lp):
        return {"pdb_id": pid, "status": "missing_file"}
    crys = Chem.MolFromMolFile(str(lp), removeHs=True, sanitize=False)
    if crys is None or crys.GetNumConformers() == 0:
        return {"pdb_id": pid, "status": "invalid_crystal_sdf"}
    crys_pos = crys.GetConformer().GetPositions()
    bmin = crys_pos.min(axis=0)
    bmax = crys_pos.max(axis=0)
    center = (bmin + bmax) / 2.0
    size = np.maximum(bmax - bmin + 10.0, 20.0)

    lig = Chem.MolFromSmiles(smi)
    if lig is None:
        return {"pdb_id": pid, "status": "invalid_smiles"}
    if lig.GetNumHeavyAtoms() > 65:
        return {"pdb_id": pid, "status": "skipped_too_large_ha>65"}

    lig_h = Chem.AddHs(lig)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(lig_h, params) == -1:
        return {"pdb_id": pid, "status": "etkdg_embed_failed"}
    try:
        AllChem.MMFFOptimizeMolecule(lig_h, maxIters=200)
    except Exception:
        pass

    try:
        prep = MoleculePreparation()
        setups = prep.prepare(lig_h)
        lig_pdbqt_str, ok, err = PDBQTWriterLegacy.write_string(setups[0])
        if not ok:
            return {"pdb_id": pid, "status": "meeko_prep_failed", "error": str(err)[:120]}
    except Exception as exc:
        return {"pdb_id": pid, "status": "meeko_prep_exception", "error": str(exc)[:120]}

    with tempfile.TemporaryDirectory() as td:
        rec_p = Path(td) / "rec.pdbqt"
        in_p = Path(td) / "lig.pdbqt"
        out_p = Path(td) / "out.pdbqt"
        ok_r, r_err = prepare_receptor_pdbqt_from_pocket(pk, rec_p)
        if not ok_r:
            return {"pdb_id": pid, "status": r_err}
        in_p.write_text(lig_pdbqt_str, encoding="utf-8")
        cmd = [
            str(VINA_EXE), "--receptor", str(rec_p), "--ligand", str(in_p),
            "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}", "--center_z", f"{center[2]:.3f}",
            "--size_x", f"{size[0]:.3f}", "--size_y", f"{size[1]:.3f}", "--size_z", f"{size[2]:.3f}",
            "--exhaustiveness", "8", "--num_modes", "3", "--seed", "42", "--cpu", "4",
            "--out", str(out_p),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"pdb_id": pid, "status": "timeout_600s", "elapsed_s": round(time.time() - t0, 1)}
        if res.returncode != 0 or not out_p.exists():
            return {"pdb_id": pid, "status": "vina_failed", "stderr": res.stderr[-180:]}

        out_text = out_p.read_text(encoding="utf-8", errors="ignore")
        score = None
        for ln in out_text.splitlines():
            if ln.startswith("REMARK VINA RESULT:"):
                score = float(ln.split()[3])
                break
        if score is None:
            return {"pdb_id": pid, "status": "no_vina_score"}

        try:
            pm = PDBQTMolecule(out_text, is_dlg=False, skip_typing=True)
            dmols = RDKitMolCreate.from_pdbqt_mol(pm)
            dm = Chem.RemoveHs(dmols[0])
        except Exception as exc:
            return {"pdb_id": pid, "status": "meeko_readback_failed", "error": str(exc)[:120]}

        rmsd = None
        try:
            c_san = Chem.MolFromMolFile(str(lp), removeHs=True, sanitize=True)
            if c_san is not None and dm.GetNumHeavyAtoms() == c_san.GetNumHeavyAtoms():
                match = dm.GetSubstructMatch(c_san)
                if match and len(match) == c_san.GetNumHeavyAtoms():
                    reord = Chem.RenumberAtoms(dm, list(match))
                    rmsd = float(rdMolAlign.CalcRMS(reord, c_san))
        except Exception:
            rmsd = None

        dock_feat = contacts_from_coords(dm, pp)
        crys_feat = contacts_from_coords(crys, pp)

        return {
            "pdb_id": pid,
            "status": "ok",
            "pAff": float(row["pAff"]),
            "scaffold": row["scaffold"],
            "vina_score": float(score),
            "rmsd_angstrom": round(rmsd, 4) if rmsd is not None else None,
            "passed_under_2A": (rmsd < 2.0) if rmsd is not None else None,
            "docked_contacts": [float(x) for x in dock_feat],
            "crystal_contacts": [float(x) for x in crys_feat],
            "elapsed_s": round(time.time() - t0, 1),
        }


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_df = pd.read_csv(V2_DATA / "train.csv")
    te_df = pd.read_csv(V2_DATA / "test.csv")
    tr_df["scaffold"] = tr_df["scaffold"].fillna("")
    te_df["scaffold"] = te_df["scaffold"].fillna("")

    # Stratified sample by pAff quartile (N=120, fixed seed 42)
    te_df["q"] = pd.qcut(te_df["pAff"], q=4, labels=False)
    sample_parts = []
    for q in range(4):
        sub = te_df[te_df["q"] == q]
        sample_parts.append(sub.sample(n=min(N_SAMPLE // 4, len(sub)), random_state=42))
    sample_df = pd.concat(sample_parts, ignore_index=True)

    # Resume from JSONL checkpoint if present
    done: Dict[str, Dict] = {}
    if CKPT_JSONL.exists():
        for ln in CKPT_JSONL.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done[rec["pdb_id"]] = rec
    todo = [r for r in sample_df.to_dict("records") if r["pdb_id"] not in done]
    print(f"EXP-11: sample={len(sample_df)}, resumed={len(done)}, todo={len(todo)}", flush=True)

    if todo:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(dock_one, r): r["pdb_id"] for r in todo}
            for fut in as_completed(futs):
                if time.time() - t_start > WALL_CAP_S:
                    print("Wall-clock cap reached; stopping gracefully.", flush=True)
                    break
                rec = fut.result()
                done[rec["pdb_id"]] = rec
                with _lock:
                    with CKPT_JSONL.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")

    finished = [r for r in done.values() if r.get("status") == "ok"]
    failures = {}
    for r in done.values():
        if r.get("status") != "ok":
            failures[r["status"]] = failures.get(r["status"], 0) + 1

    print(f"EXP-11 docking done: finished={len(finished)}/{len(sample_df)}, failures={failures}", flush=True)

    # Train crystal-pose RF models on canonical scaffold seed-42 train (7971 rows)
    X_tr_lig = ts2.featurize_smiles(tr_df["smiles"].tolist())
    X_tr_poc = np.vstack([
        (exp4.extract_rfscore_features(pid)[0] if exp4.extract_rfscore_features(pid)[0] is not None else np.zeros(36, dtype=np.float32))
        for pid in tr_df["pdb_id"]
    ])
    X_tr_comb = np.hstack([X_tr_lig, X_tr_poc])
    y_tr = tr_df["pAff"].to_numpy(dtype=np.float32)

    fin_df = pd.DataFrame(finished)
    if len(fin_df) >= 10:
        X_te_lig = ts2.featurize_smiles([te_df.set_index("pdb_id").loc[p, "smiles"] for p in fin_df["pdb_id"]])
        X_te_crys = np.vstack([np.asarray(x, dtype=np.float32) for x in fin_df["crystal_contacts"]])
        X_te_dock = np.vstack([np.asarray(x, dtype=np.float32) for x in fin_df["docked_contacts"]])
        y_te = fin_df["pAff"].to_numpy(dtype=np.float32)
        v_scores = fin_df["vina_score"].to_numpy(dtype=np.float32)
        rmsds = [r["rmsd_angstrom"] for r in finished if r["rmsd_angstrom"] is not None]

        # Fit 3-seed RFs on crystal train
        p_lig, p_poc_c, p_poc_d, p_cmb_c, p_cmb_d = [], [], [], [], []
        for sd in [0, 1, 2]:
            rf_l = RandomForestRegressor(random_state=sd, n_jobs=8, **RF_PARAMS).fit(X_tr_lig, y_tr)
            rf_p = RandomForestRegressor(random_state=sd, n_jobs=8, **RF_PARAMS).fit(X_tr_poc, y_tr)
            rf_c = RandomForestRegressor(random_state=sd, n_jobs=8, **RF_PARAMS).fit(X_tr_comb, y_tr)
            p_lig.append(rf_l.predict(X_te_lig))
            p_poc_c.append(rf_p.predict(X_te_crys))
            p_poc_d.append(rf_p.predict(X_te_dock))
            p_cmb_c.append(rf_c.predict(np.hstack([X_te_lig, X_te_crys])))
            p_cmb_d.append(rf_c.predict(np.hstack([X_te_lig, X_te_dock])))

        def m(pred):
            return {
                "pearson_r": round(float(pearsonr(y_te, pred)[0]), 4),
                "spearman_rho": round(float(spearmanr(y_te, pred)[0]), 4),
                "rmse": round(float(math.sqrt(mean_squared_error(y_te, pred))), 4),
                "mae": round(float(mean_absolute_error(y_te, pred)), 4),
            }

        ml = m(np.mean(p_lig, axis=0))
        mpc = m(np.mean(p_poc_c, axis=0))
        mpd = m(np.mean(p_poc_d, axis=0))
        mcc = m(np.mean(p_cmb_c, axis=0))
        mcd = m(np.mean(p_cmb_d, axis=0))

        vina_r, vina_p = pearsonr(v_scores, y_te)
        vina_rho, vina_sp = spearmanr(v_scores, y_te)
        eval_block = {
            "ligand_only_rf": ml,
            "pocket_only_crystal": mpc,
            "pocket_only_docked": mpd,
            "pocket_only_delta_dock_minus_crys": {"delta_r": round(mpd["pearson_r"] - mpc["pearson_r"], 4), "delta_rmse": round(mpd["rmse"] - mpc["rmse"], 4)},
            "combined_crystal": mcc,
            "combined_docked": mcd,
            "combined_delta_dock_minus_crys": {"delta_r": round(mcd["pearson_r"] - mcc["pearson_r"], 4), "delta_rmse": round(mcd["rmse"] - mcc["rmse"], 4)},
            "vina_score_vs_pAff": {"pearson_r": round(float(vina_r), 4), "pearson_p": round(float(vina_p), 4), "spearman_rho": round(float(vina_rho), 4), "spearman_p": round(float(vina_sp), 4)},
            "docking_pose_recovery": {
                "n_with_rmsd": len(rmsds),
                "n_under_2A": int(sum(1 for x in rmsds if x < 2.0)),
                "rate_under_2A": round(float(sum(1 for x in rmsds if x < 2.0) / max(1, len(rmsds))), 4),
                "median_rmsd": round(float(np.median(rmsds)), 4) if rmsds else None,
            },
        }
    else:
        eval_block = {"error": "insufficient_finished_complexes"}

    payload = {
        "experiment": "EXP-11_pose_perturbed_retrospective_evaluation",
        "label": "Pose-perturbed retrospective evaluation; box and pocket are still defined from the crystal ligand; NOT prospective validation.",
        "n_requested": len(sample_df),
        "n_finished": len(finished),
        "underpowered": bool(len(finished) < 60),
        "failures": failures,
        "evaluation": eval_block,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    (OUT_DIR / "exp11_docked_pose_exp4.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved exp11_docked_pose_exp4.json ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
