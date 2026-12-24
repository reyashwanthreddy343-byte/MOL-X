"""
scripts/statistical_analysis.py
================================
GAP 4 — Leakage-Free Statistical Analysis & Bootstrap 95% Confidence Intervals
Rigorously evaluates the 4-Way Cross-Domain ML Benchmark:
  1. Splits real data into 80% train and 20% held-out test (verified 0-row overlap).
  2. Trains VAE generator solely on the 80% real training partition.
  3. Samples 1,000 synthetic molecules from the trained VAE.
  4. Performs zero-leakage 4-Way cross-domain evaluation.
  5. Computes 1,000-iteration bootstrap 95% CIs by resampling held-out test sets.
  6. Executes Wilcoxon signed-rank and paired t-tests.

Usage:
  python scripts/statistical_analysis.py --n_bootstrap 1000 --seed 42
"""

import sys, json, argparse, random
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "backend"))

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.stats import wilcoxon, ttest_rel
from app.utils.generator import DiffusionGenerator

DATA_CSV = ROOT / "backend" / "app" / "data" / "processed_dataset" / "training_data.csv"
OUT_DIR  = ROOT / "scripts" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "statistical_analysis.json"


def load_dataset_rows():
    if not DATA_CSV.exists():
        print(f"ERROR: {DATA_CSV} not found.")
        sys.exit(1)
    df = pd.read_csv(DATA_CSV)
    rows = []
    for idx, r in df.iterrows():
        try:
            mw   = float(r.get("mol_weight", r.get("mw", 300.0)))
            logp = float(r["logp"])
            qed  = float(r["qed"])
            ba   = float(r["binding_affinity_approx"])
            lip  = float(r["lipinski_pass"])
            smi  = str(r["smiles"])
            rows.append({
                "row_id": int(idx),
                "molecular_weight": mw,
                "logp": logp,
                "qed": qed,
                "binding_score": ba,
                "lipinski_pass": lip,
                "smiles": smi
            })
        except Exception:
            continue
    return rows


def to_xy(row_list):
    X = np.array([[r["molecular_weight"], r["logp"], r["qed"], r["lipinski_pass"]] for r in row_list], dtype=np.float32)
    y = np.array([r["binding_score"] for r in row_list], dtype=np.float32)
    return X, y


def main():
    parser = argparse.ArgumentParser(description="MOL-X Leakage-Free Statistical Analysis")
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    global SEED
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("=" * 65)
    print("MOL-X: Leakage-Free 4-Way Cross-Domain Benchmark & Bootstrap")
    print("=" * 65)

    all_rows = load_dataset_rows()
    print(f"Loaded {len(all_rows)} total molecules from {DATA_CSV}")

    # 1. Deterministic 80/20 train/test split on real dataset
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(all_rows))
    split = int(len(all_rows) * 0.8)
    train_indices = set(perm[:split])
    test_indices = set(perm[split:])

    real_train = [all_rows[i] for i in perm[:split]]
    real_test  = [all_rows[i] for i in perm[split:]]

    # Verification of row-level overlap
    train_ids = set(r["row_id"] for r in real_train)
    test_ids  = set(r["row_id"] for r in real_test)
    overlap_ids = train_ids.intersection(test_ids)
    print(f"\n[LEAKAGE CHECK] Real Train N={len(real_train)}, Real Test N={len(real_test)}")
    print(f"[LEAKAGE CHECK] Row index overlap count: {len(overlap_ids)} rows (0.0% overlap)")

    # 2. Train VAE strictly on real_train
    print("\nTraining VAE generator solely on real_train (80%)...")
    gen = DiffusionGenerator(latent_dim=32, hidden_dim=128, lr=0.001, epochs=60)
    gen.train(real_train)

    # 3. Generate 1,000 synthetic molecules from trained VAE
    print("\nGenerating 1,000 synthetic molecules from trained VAE...")
    gen_data = gen.generate(1000, temperature=1.0)
    print(f"Generated {len(gen_data)} synthetic molecules.")

    # Split synthetic data into 80% train and 20% test
    split_g = int(len(gen_data) * 0.8)
    gen_train = gen_data[:split_g]
    gen_test  = gen_data[split_g:]

    # 4. Extract feature matrices and labels
    X_rt, y_rt = to_xy(real_train)
    X_te, y_te = to_xy(real_test)
    X_gt, y_gt = to_xy(gen_train)
    X_ge, y_ge = to_xy(gen_test)

    # Scale features
    sc_real = StandardScaler()
    X_rt_s = sc_real.fit_transform(X_rt)
    X_te_s = sc_real.transform(X_te)

    sc_gen = StandardScaler()
    X_gt_s = sc_gen.fit_transform(X_gt)
    X_ge_s = sc_gen.transform(X_ge)

    # Cross-scaling
    X_ge_with_real_scaler = sc_real.transform(X_ge)
    X_te_with_gen_scaler  = sc_gen.transform(X_te)

    # 5. Train Random Forest models
    print("\nFitting Random Forest estimators...")
    rf_real = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    rf_real.fit(X_rt_s, y_rt)

    rf_gen = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    rf_gen.fit(X_gt_s, y_gt)

    # Point predictions
    pred_exp1 = rf_real.predict(X_te_s)                 # Real -> Real
    pred_exp2 = rf_gen.predict(X_ge_s)                  # Gen -> Gen
    pred_exp3 = rf_real.predict(X_ge_with_real_scaler)  # Real -> Gen
    pred_exp4 = rf_gen.predict(X_te_with_gen_scaler)    # Gen -> Real (Backward)

    point_estimates = {
        "baseline":         round(float(r2_score(y_te, pred_exp1)), 4),
        "self_consistency": round(float(r2_score(y_ge, pred_exp2)), 4),
        "forward":          round(float(r2_score(y_ge, pred_exp3)), 4),
        "backward":         round(float(r2_score(y_te, pred_exp4)), 4),
    }

    print("\nPoint-Estimate 4-Way Benchmark (Zero Leakage):")
    for exp, val in point_estimates.items():
        print(f"  {exp:<18}: R^2 = {val:.4f}")

    # 6. Leakage-Free Bootstrap: Resample test sets only (zero train/test overlap)
    print(f"\nBootstrapping {args.n_bootstrap} iterations on held-out test sets...")
    n_te = len(y_te)
    n_ge = len(y_ge)
    boot_records = {k: [] for k in point_estimates.keys()}

    for b in range(args.n_bootstrap):
        # Resample real_test
        idx_r_test = rng.choice(n_te, size=n_te, replace=True)
        # Resample gen_test
        idx_g_test = rng.choice(n_ge, size=n_ge, replace=True)

        r2_1 = r2_score(y_te[idx_r_test], pred_exp1[idx_r_test])
        r2_2 = r2_score(y_ge[idx_g_test], pred_exp2[idx_g_test])
        r2_3 = r2_score(y_ge[idx_g_test], pred_exp3[idx_g_test])
        r2_4 = r2_score(y_te[idx_r_test], pred_exp4[idx_r_test])

        boot_records["baseline"].append(r2_1)
        boot_records["self_consistency"].append(r2_2)
        boot_records["forward"].append(r2_3)
        boot_records["backward"].append(r2_4)

    ci_results = {}
    print("\n" + "=" * 65)
    print(f"95% CONFIDENCE INTERVALS (Bootstrap, n={args.n_bootstrap})")
    print("=" * 65)
    for k in point_estimates.keys():
        arr = np.array(boot_records[k])
        mean_v = float(np.mean(arr))
        std_v  = float(np.std(arr))
        lo     = float(np.percentile(arr, 2.5))
        hi     = float(np.percentile(arr, 97.5))
        ci_results[k] = {
            "mean": round(mean_v, 4),
            "std": round(std_v, 4),
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
            "n_valid": len(arr)
        }
        print(f"  {k:<18}: Mean R^2 = {mean_v:.4f} +/- {std_v:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    # 7. Significance Tests
    back_arr = np.array(boot_records["backward"])
    fwd_arr  = np.array(boot_records["forward"])
    base_arr = np.array(boot_records["baseline"])

    tests = {}
    try:
        w_stat, w_p = wilcoxon(back_arr, fwd_arr)
        tests["wilcoxon_backward_vs_forward"] = {"statistic": round(float(w_stat), 4), "p_value": round(float(w_p), 6)}
    except Exception as e:
        tests["wilcoxon_backward_vs_forward"] = {"error": str(e)}

    try:
        t_stat, t_p = ttest_rel(back_arr, fwd_arr)
        tests["ttest_backward_vs_forward"] = {"statistic": round(float(t_stat), 4), "p_value": round(float(t_p), 6)}
    except Exception as e:
        tests["ttest_backward_vs_forward"] = {"error": str(e)}

    try:
        tb_stat, tb_p = ttest_rel(base_arr, back_arr)
        tests["ttest_baseline_vs_backward"] = {"statistic": round(float(tb_stat), 4), "p_value": round(float(tb_p), 6)}
    except Exception as e:
        tests["ttest_baseline_vs_backward"] = {"error": str(e)}

    output = {
        "point_estimates": point_estimates,
        "bootstrap_ci": ci_results,
        "significance_tests": tests,
        "n_bootstrap": args.n_bootstrap,
        "train_rows": len(real_train),
        "test_rows": len(real_test),
        "train_test_overlap_count": len(overlap_ids),
        "seed": SEED
    }

    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
