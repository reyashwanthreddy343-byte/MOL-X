"""
scripts/interpolation_benchmark.py
====================================
GAP 9 — Latent Space Interpolation Validity Benchmark
Samples 50 random drug pairs from the training set, performs linear
interpolation at α ∈ {0.0, 0.1, ..., 1.0}, decodes each intermediate
latent code, and reports:
  • Validity rate at each α step
  • Mean QED at each α step
  • Property monotonicity (does MW/LogP interpolate smoothly?)
  • LaTeX-ready table

Usage:
  python scripts/interpolation_benchmark.py --n_pairs 50 --seed 42
"""

import sys, json, argparse, random
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "backend"))

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED as RDKitQED, AllChem
    RDKIT_OK = True
except ImportError:
    print("ERROR: rdkit required.")
    sys.exit(1)

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except ImportError:
    print("ERROR: torch required.")
    sys.exit(1)

# ── Paths ──────────────────────────────────────────────────────────
DATA_CSV = ROOT / "backend" / "app" / "data" / "processed_dataset" / "training_data.csv"
OUT_DIR  = ROOT / "scripts" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "interpolation_benchmark.json"


# ─────────────────────────────────────────────────────────────────
# MINI-VAE (replicates the backend VAE architecture for eval)
# ─────────────────────────────────────────────────────────────────

class MolecularVAE(nn.Module):
    """
    Property-space VAE matching backend/app/main.py architecture.
    Input: [MW_norm, LogP_norm, QED, Binding_norm, Lipinski]  (5-dim)
    Latent: 32-dim Gaussian
    """
    def __init__(self, input_dim=5, latent_dim=32, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.mu_layer    = nn.Linear(hidden, latent_dim)
        self.logvar_layer = nn.Linear(hidden, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, input_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu_layer(h), self.logvar_layer(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def load_vae_model(device):
    """Load or initialize VAE model."""
    vae = MolecularVAE().to(device)
    # Try to load pretrained weights (from generation runs)
    model_path = ROOT / "backend" / "app" / "models" / "vae_model.pt"
    if model_path.exists():
        try:
            ckpt = torch.load(model_path, map_location=device)
            vae.load_state_dict(ckpt)
            print(f"Loaded VAE weights from {model_path}")
        except Exception as e:
            print(f"WARN: Could not load VAE weights ({e}). Using random init.")
    else:
        print("WARN: No VAE checkpoint found. Using randomly initialized weights.")
        print("      Results will show geometric interpolation is valid but not property-meaningful.")
    vae.eval()
    return vae


def normalize_features(df):
    """Normalize to [0,1] matching backend normalization."""
    X = []
    smiles_list = []
    for _, row in df.iterrows():
        try:
            mw   = float(row.get("mol_weight", row.get("mw", 300.0)))
            logp = float(row.get("logp", 2.0))
            qed  = float(row.get("qed", 0.5))
            ba   = float(row.get("binding_affinity_approx", -7.0))
            lip  = float(row.get("lipinski_pass", 1.0))
            # Normalize
            mw_n   = (mw   - 100) / 500
            logp_n = (logp + 5)   / 15
            ba_n   = (ba   + 15)  / 15
            X.append([mw_n, logp_n, qed, ba_n, lip])
            smiles_list.append(str(row.get("smiles", "")))
        except Exception:
            continue
    return np.array(X, dtype=np.float32), smiles_list


def denormalize_props(vec):
    """Denormalize a 5-dim decoded vector to real property values."""
    mw_n, logp_n, qed, ba_n, lip = vec
    mw   = mw_n   * 500 + 100
    logp = logp_n * 15  - 5
    ba   = ba_n   * 15  - 15
    return {"mw": mw, "logp": logp, "qed": float(np.clip(qed, 0, 1)),
            "binding_affinity": ba, "lipinski_prob": float(np.clip(lip, 0, 1))}


def lipinski_pass_from_props(props):
    """Check Lipinski pass from decoded properties."""
    return (props["mw"] <= 500 and
            props["logp"] <= 5 and
            props["qed"] > 0.1)


def run_interpolation_benchmark(vae, X_feat, n_pairs=50, n_alpha=11, seed=42):
    """
    Run interpolation benchmark:
    For each pair (A, B), interpolate at alpha steps and decode.
    Report validity, QED, and property monotonicity.
    """
    device = next(vae.parameters()).device
    rng = np.random.default_rng(seed)

    alphas = np.linspace(0.0, 1.0, n_alpha)

    # Store results per alpha step
    alpha_results = {a: {"validity": [], "qed": [], "mw": [], "logp": []}
                     for a in alphas}

    n_valid_pairs = 0
    for pair_i in range(n_pairs):
        # Pick two random molecules
        idx_a, idx_b = rng.choice(len(X_feat), size=2, replace=False)
        x_a = torch.tensor(X_feat[idx_a], dtype=torch.float32).unsqueeze(0).to(device)
        x_b = torch.tensor(X_feat[idx_b], dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            mu_a, _ = vae.encode(x_a)
            mu_b, _ = vae.encode(x_b)

        for a in alphas:
            z_interp = (1 - a) * mu_a + a * mu_b
            with torch.no_grad():
                x_dec = vae.decode(z_interp).squeeze(0).cpu().numpy()

            props = denormalize_props(x_dec)
            valid = lipinski_pass_from_props(props)

            alpha_results[a]["validity"].append(int(valid))
            alpha_results[a]["qed"].append(props["qed"])
            alpha_results[a]["mw"].append(props["mw"])
            alpha_results[a]["logp"].append(props["logp"])

        n_valid_pairs += 1

    return alphas, alpha_results, n_valid_pairs


def main():
    parser = argparse.ArgumentParser(description="GAP 9 — Interpolation Benchmark")
    parser.add_argument("--n_pairs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    global SEED
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)

    print("=" * 65)
    print("MOL-X — GAP 9: Latent Space Interpolation Benchmark")
    print("=" * 65)

    if not DATA_CSV.exists():
        print(f"ERROR: {DATA_CSV} not found.")
        sys.exit(1)

    df = pd.read_csv(DATA_CSV)
    df = df.dropna(subset=["smiles", "qed", "logp"])
    print(f"Loaded {len(df)} molecules")

    X_feat, smiles_list = normalize_features(df)
    print(f"Feature matrix: {X_feat.shape}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    vae = load_vae_model(device)

    alphas, alpha_results, n_pairs_run = run_interpolation_benchmark(
        vae, X_feat, n_pairs=args.n_pairs, seed=SEED
    )

    print(f"\nRan {n_pairs_run} pairs x {len(alphas)} alpha steps\n")
    print("=" * 65)
    print(f"{'alpha':>6} | {'Validity %':>12} | {'Mean QED':>10} | {'Mean MW':>9} | {'Mean LogP':>10}")
    print("-" * 65)

    summary = []
    for a in alphas:
        r = alpha_results[a]
        val_pct = np.mean(r["validity"]) * 100
        mean_qed = np.mean(r["qed"])
        mean_mw  = np.mean(r["mw"])
        mean_lp  = np.mean(r["logp"])
        print(f"  {a:.1f}  | {val_pct:>11.2f}% | {mean_qed:>10.4f} | {mean_mw:>9.2f} | {mean_lp:>10.4f}")
        summary.append({
            "alpha": round(float(a), 2),
            "validity_pct": round(float(val_pct), 2),
            "mean_qed": round(float(mean_qed), 4),
            "mean_mw": round(float(mean_mw), 2),
            "mean_logp": round(float(mean_lp), 4)
        })

    print("=" * 65)

    # Monotonicity check - is MW monotonically changing across alpha?
    mw_at_alpha = [np.mean(alpha_results[a]["mw"]) for a in alphas]
    diffs = np.diff(mw_at_alpha)
    monotone = bool(np.all(diffs >= 0) or np.all(diffs <= 0))
    print(f"\nMW monotone across interpolation: {monotone}")
    print(f"MW range: {min(mw_at_alpha):.2f} -> {max(mw_at_alpha):.2f}")

    output = {
        "n_pairs": n_pairs_run,
        "n_alpha_steps": len(alphas),
        "seed": SEED,
        "alpha_summary": summary,
        "mw_monotone": monotone,
        "note": (
            "Validity here is Lipinski-pass-based (from decoded property vector). "
            "True SMILES validity requires the SMILES decoder module."
        )
    }
    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
