"""
scripts/train_scorer_v2.py
==========================
Predicts REAL experimental pAff = -log10(Kd or Ki in M) from ligand SMILES ONLY.
Uses ONLY backend/app/data/processed_v2/{train,val,test}.csv (Murcko scaffold split).

Models:
  1. predict-train-mean baseline
  2. Morgan FP (2048 bits, radius=2) + RandomForestRegressor
  3. Existing PocketConditionedNet MLP architecture adapted to Morgan FP (2048-dim)
     with constant zero pocket vector (ligand-only evaluation, exact same hidden/dropout layers)

Protocol:
  - Tune hyperparameters on val ONLY.
  - Evaluate chosen config on test ONCE per seed (5 seeds: 0, 1, 2, 3, 4).
  - Report mean +/- std of Pearson r, Spearman rho, RMSE, MAE on test.
  - List all rows with pAff > 12 in train/val/test for review.
  - Save to scripts/results_v2/scorer.json (does NOT touch old results).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.models import PocketConditionedNet  # reuse existing MLP architecture directly

DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"
OUT_DIR = ROOT / "scripts" / "results_v2"
OUT_JSON = OUT_DIR / "scorer.json"

SEEDS = [0, 1, 2, 3, 4]
FP_RADIUS = 2
FP_BITS = 2048
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def featurize_smiles(smiles_list: List[str], radius: int = FP_RADIUS, n_bits: int = FP_BITS) -> np.ndarray:
    gen = GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fps[i] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    return fps


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        pr = 0.0
        sr = 0.0
    else:
        pr = float(pearsonr(y_true, y_pred)[0])
        sr = float(spearmanr(y_true, y_pred)[0])
    return {
        "pearson_r": round(pr, 4),
        "spearman_rho": round(sr, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }


def summarize_seeds(seed_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for k in ("pearson_r", "spearman_rho", "rmse", "mae"):
        vals = np.array([m[k] for m in seed_metrics], dtype=np.float64)
        out[k] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
            "per_seed": [round(float(v), 4) for v in vals],
        }
    return out


def train_mlp_one(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    hidden: int = 512,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 60,
    patience: int = 10,
    batch_size: int = 128,
) -> Tuple[PocketConditionedNet, float, int]:
    set_seed(seed)
    model = PocketConditionedNet(
        pocket_dim=8,
        mol_dim=FP_BITS,
        hidden=hidden,
        output_dim=1,
        dropout=dropout,
    ).to(DEVICE)

    p_tr = torch.zeros((len(X_tr), 8), dtype=torch.float32)
    p_va = torch.zeros((len(X_va), 8), dtype=torch.float32, device=DEVICE)

    ds_tr = TensorDataset(
        p_tr,
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
    y_va_t = torch.tensor(y_va, dtype=torch.float32, device=DEVICE).unsqueeze(1)

    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    crit = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        for pb, xb, yb in dl_tr:
            pb, xb, yb = pb.to(DEVICE), xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred = model(pb, xb)
            loss = crit(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(p_va, X_va_t)
            val_rmse = float(torch.sqrt(crit(val_pred, y_va_t)).item())

        if val_rmse < best_val_rmse - 1e-5:
            best_val_rmse = val_rmse
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, best_val_rmse, best_epoch


def predict_mlp(model: PocketConditionedNet, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        p = torch.zeros((len(X), 8), dtype=torch.float32, device=DEVICE)
        Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        preds = model(p, Xt).squeeze(1).cpu().numpy()
    return preds


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MOL-X Scorer v2: Experimental pAff Prediction (Murcko Scaffold Split)")
    print(f"Device: {DEVICE} | Seeds: {SEEDS} | Morgan FP: radius={FP_RADIUS}, nBits={FP_BITS}")
    print("=" * 70)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    print(f"Loaded train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # Audit pAff > 12 rows across all splits
    high_paff_rows = []
    for split_name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        sub = df[df["pAff"] > 12.0]
        for _, r in sub.iterrows():
            high_paff_rows.append({
                "split": split_name,
                "pdb_id": str(r["pdb_id"]),
                "pAff": float(r["pAff"]),
                "affinity_type": str(r["affinity_type"]),
                "resolution": str(r["resolution"]),
                "year": int(r["year"]),
                "smiles": str(r["smiles"]),
            })
    print(f"\n[REVIEW] Rows with pAff > 12.0 across train/val/test: {len(high_paff_rows)}")
    for row in high_paff_rows:
        print(f"  {row['split']:<5} | {row['pdb_id']} | pAff={row['pAff']:.4f} ({row['affinity_type']}) | res={row['resolution']} | {row['year']} | {row['smiles'][:60]}")

    # Featurize ligands (Morgan 2048 r=2)
    print("\nComputing Morgan fingerprints (2048 bits, r=2)...")
    X_tr = featurize_smiles(train_df["smiles"].tolist())
    X_va = featurize_smiles(val_df["smiles"].tolist())
    X_te = featurize_smiles(test_df["smiles"].tolist())

    y_tr = train_df["pAff"].to_numpy(dtype=np.float32)
    y_va = val_df["pAff"].to_numpy(dtype=np.float32)
    y_te = test_df["pAff"].to_numpy(dtype=np.float32)

    # ── Model 1: Predict-train-mean baseline ────────────────────────
    print("\n[1/3] Evaluating predict-train-mean baseline...")
    mean_val = float(y_tr.mean())
    mean_pred_va = np.full_like(y_va, mean_val)
    mean_pred_te = np.full_like(y_te, mean_val)
    mean_va_m = regression_metrics(y_va, mean_pred_va)
    mean_te_m = regression_metrics(y_te, mean_pred_te)
    print(f"  val  : {mean_va_m}")
    print(f"  test : {mean_te_m}")

    # ── Model 2: RandomForest on Morgan FP (tune on val ONLY) ───────
    print("\n[2/3] Tuning RandomForest on val (seed=0)...")
    rf_grid = [
        {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1, "max_features": 0.3},
    ]
    rf_tuning_log = []
    best_rf_cfg = None
    best_rf_val_rmse = float("inf")
    for cfg in rf_grid:
        rf = RandomForestRegressor(random_state=0, n_jobs=-1, **cfg)
        rf.fit(X_tr, y_tr)
        vm = regression_metrics(y_va, rf.predict(X_va))
        rf_tuning_log.append({"params": cfg, "val_metrics": vm})
        print(f"  RF cfg={cfg} -> val RMSE={vm['rmse']:.4f}, r={vm['pearson_r']:.4f}")
        if vm["rmse"] < best_rf_val_rmse:
            best_rf_val_rmse = vm["rmse"]
            best_rf_cfg = cfg

    print(f"  Best RF config (val): {best_rf_cfg}. Evaluating 5 seeds {SEEDS} on test...")
    rf_val_runs, rf_test_runs = [], []
    for sd in SEEDS:
        rf = RandomForestRegressor(random_state=sd, n_jobs=-1, **best_rf_cfg)
        rf.fit(X_tr, y_tr)
        rf_val_runs.append(regression_metrics(y_va, rf.predict(X_va)))
        rf_test_runs.append(regression_metrics(y_te, rf.predict(X_te)))
    rf_summary = summarize_seeds(rf_test_runs)
    print(f"  RF test mean±std: r={rf_summary['pearson_r']['mean']:.4f}±{rf_summary['pearson_r']['std']:.4f}, "
          f"rho={rf_summary['spearman_rho']['mean']:.4f}±{rf_summary['spearman_rho']['std']:.4f}, "
          f"RMSE={rf_summary['rmse']['mean']:.4f}±{rf_summary['rmse']['std']:.4f}, "
          f"MAE={rf_summary['mae']['mean']:.4f}±{rf_summary['mae']['std']:.4f}")

    # ── Model 3: Existing PocketConditionedNet MLP (tune on val ONLY) ─
    print("\n[3/3] Tuning PocketConditionedNet MLP (ligand-only, zero pocket vec) on val (seed=0)...")
    mlp_grid = [
        {"hidden": 512, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4},
        {"hidden": 512, "dropout": 0.4, "lr": 5e-4, "weight_decay": 1e-3},
        {"hidden": 256, "dropout": 0.4, "lr": 5e-4, "weight_decay": 1e-3},
    ]
    mlp_tuning_log = []
    best_mlp_cfg = None
    best_mlp_val_rmse = float("inf")
    for cfg in mlp_grid:
        mdl, vrmse, bep = train_mlp_one(X_tr, y_tr, X_va, y_va, seed=0, **cfg)
        vm = regression_metrics(y_va, predict_mlp(mdl, X_va))
        mlp_tuning_log.append({"params": cfg, "best_epoch": bep, "val_metrics": vm})
        print(f"  MLP cfg={cfg} (ep={bep}) -> val RMSE={vm['rmse']:.4f}, r={vm['pearson_r']:.4f}")
        if vm["rmse"] < best_mlp_val_rmse:
            best_mlp_val_rmse = vm["rmse"]
            best_mlp_cfg = cfg

    print(f"  Best MLP config (val): {best_mlp_cfg}. Evaluating 5 seeds {SEEDS} on test...")
    mlp_val_runs, mlp_test_runs, mlp_epochs = [], [], []
    for sd in SEEDS:
        mdl, vrmse, bep = train_mlp_one(X_tr, y_tr, X_va, y_va, seed=sd, **best_mlp_cfg)
        mlp_epochs.append(bep)
        mlp_val_runs.append(regression_metrics(y_va, predict_mlp(mdl, X_va)))
        mlp_test_runs.append(regression_metrics(y_te, predict_mlp(mdl, X_te)))
    mlp_summary = summarize_seeds(mlp_test_runs)
    print(f"  MLP test mean±std: r={mlp_summary['pearson_r']['mean']:.4f}±{mlp_summary['pearson_r']['std']:.4f}, "
          f"rho={mlp_summary['spearman_rho']['mean']:.4f}±{mlp_summary['spearman_rho']['std']:.4f}, "
          f"RMSE={mlp_summary['rmse']['mean']:.4f}±{mlp_summary['rmse']['std']:.4f}, "
          f"MAE={mlp_summary['mae']['mean']:.4f}±{mlp_summary['mae']['std']:.4f}")

    payload = {
        "task": "Predict experimental pAff (-log10 molar Kd/Ki) from ligand SMILES only",
        "dataset": {
            "dir": "backend/app/data/processed_v2",
            "split": "Bemis-Murcko scaffold split (80/10/10, seed=42, zero overlap)",
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
        },
        "features": {
            "type": "Morgan Fingerprint",
            "radius": FP_RADIUS,
            "n_bits": FP_BITS,
        },
        "seeds": SEEDS,
        "device": str(DEVICE),
        "runtime_seconds": round(time.time() - t0, 1),
        "models": {
            "train_mean_baseline": {
                "train_mean_pAff": round(mean_val, 4),
                "val_metrics": mean_va_m,
                "test_metrics": mean_te_m,
            },
            "random_forest": {
                "selected_params": best_rf_cfg,
                "tuning_log_val_only": rf_tuning_log,
                "val_per_seed": rf_val_runs,
                "test_summary": rf_summary,
                "test_per_seed": rf_test_runs,
            },
            "pocket_conditioned_mlp_ligand_only": {
                "architecture": "PocketConditionedNet(pocket_dim=8 [zeros], mol_dim=2048, output_dim=1)",
                "selected_params": best_mlp_cfg,
                "best_epochs_per_seed": mlp_epochs,
                "tuning_log_val_only": mlp_tuning_log,
                "val_per_seed": mlp_val_runs,
                "test_summary": mlp_summary,
                "test_per_seed": mlp_test_runs,
            },
        },
        "high_pAff_gt_12_review": {
            "count": len(high_paff_rows),
            "rows": high_paff_rows,
        },
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON} ({payload['runtime_seconds']}s)")


if __name__ == "__main__":
    main()
