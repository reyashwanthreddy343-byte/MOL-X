"""
scripts/ablation_study.py
============================
GAP 10 — Ablation Study
Tests 4 ablation conditions vs. full MOL-X on the 4-Way Benchmark:
  (a) Pure AE (β=0, no KL term) — removes latent space regularization
  (b) Reduced latent dim 32→8   — smaller bottleneck
  (c) No LayerNorm               — removes normalization layers
  (d) No Pareto mutation search  — disable multi-objective post-filtering
  (full) Full MOL-X (baseline)

For each condition, trains the VAE variant and computes Backward Transfer R².

Usage:
  python scripts/ablation_study.py --seed 42

Run from project root.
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
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_OK = True
except ImportError:
    print("ERROR: torch required.")
    sys.exit(1)

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    SKLEARN_OK = True
except ImportError:
    print("ERROR: scikit-learn required.")
    sys.exit(1)

# ── Paths ──────────────────────────────────────────────────────────
DATA_CSV = ROOT / "backend" / "app" / "data" / "processed_dataset" / "training_data.csv"
OUT_DIR  = ROOT / "scripts" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "ablation_study.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────
# VAE VARIANTS
# ─────────────────────────────────────────────────────────────────

class VAEFull(nn.Module):
    """Full MOL-X VAE: LayerNorm + 32D latent + β=1 KL"""
    def __init__(self, input_dim=5, latent_dim=32, hidden=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.GELU()
        )
        self.mu_l  = nn.Linear(hidden, latent_dim)
        self.lv_l  = nn.Linear(hidden, latent_dim)
        self.dec   = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, input_dim)
        )
        self.beta = 1.0

    def encode(self, x):
        h = self.enc(x)
        return self.mu_l(h), self.lv_l(h)

    def forward(self, x):
        mu, lv = self.encode(x)
        std = torch.exp(0.5 * lv)
        z = mu + std * torch.randn_like(std)
        recon = self.dec(z)
        kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
        recon_loss = nn.functional.mse_loss(recon, x)
        return recon, recon_loss + self.beta * kl, mu


class VAEAnnealed(VAEFull):
    """Full MOL-X with Beta-Annealing schedule (warmup from 0 to 0.1)"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = 0.1
        self.anneal = True


class VAENoKL(VAEFull):
    """Ablation (a): Pure AE, β=0"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = 0.0


class VAESmallLatent(nn.Module):
    """Ablation (b): Reduced latent dim 8"""
    def __init__(self, input_dim=5, latent_dim=8, hidden=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.GELU()
        )
        self.mu_l  = nn.Linear(hidden, latent_dim)
        self.lv_l  = nn.Linear(hidden, latent_dim)
        self.dec   = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, input_dim)
        )

    def encode(self, x):
        h = self.enc(x)
        return self.mu_l(h), self.lv_l(h)

    def forward(self, x):
        mu, lv = self.encode(x)
        std = torch.exp(0.5 * lv)
        z = mu + std * torch.randn_like(std)
        recon = self.dec(z)
        kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
        recon_loss = nn.functional.mse_loss(recon, x)
        return recon, recon_loss + kl, mu


class VAENoLayerNorm(nn.Module):
    """Ablation (c): No LayerNorm"""
    def __init__(self, input_dim=5, latent_dim=32, hidden=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.GELU()
        )
        self.mu_l  = nn.Linear(hidden, latent_dim)
        self.lv_l  = nn.Linear(hidden, latent_dim)
        self.dec   = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, input_dim)
        )

    def encode(self, x):
        h = self.enc(x)
        return self.mu_l(h), self.lv_l(h)

    def forward(self, x):
        mu, lv = self.encode(x)
        std = torch.exp(0.5 * lv)
        z = mu + std * torch.randn_like(std)
        recon = self.dec(z)
        kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
        recon_loss = nn.functional.mse_loss(recon, x)
        return recon, recon_loss + kl, mu


# ─────────────────────────────────────────────────────────────────
# TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────

def load_and_prepare_data():
    if not DATA_CSV.exists():
        print(f"ERROR: {DATA_CSV} not found.")
        sys.exit(1)
    df = pd.read_csv(DATA_CSV)
    required = ["qed", "logp", "binding_affinity_approx", "lipinski_pass"]
    df = df.dropna(subset=required)

    X_rows = []
    for _, row in df.iterrows():
        try:
            mw   = float(row.get("mol_weight", row.get("mw", 300.0)))
            logp = float(row["logp"])
            qed  = float(row["qed"])
            ba   = float(row["binding_affinity_approx"])
            lip  = float(row["lipinski_pass"])
            mw_n   = (mw   - 100) / 500
            logp_n = (logp + 5)   / 15
            ba_n   = (ba   + 15)  / 15
            X_rows.append([mw_n, logp_n, float(qed), ba_n, float(lip)])
        except Exception:
            continue

    X = np.array(X_rows, dtype=np.float32)
    return X


def train_vae(model, X_train, epochs=50, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    X_t = torch.tensor(X_train, dtype=torch.float32)
    ds  = TensorDataset(X_t)
    dl  = DataLoader(ds, batch_size=64, shuffle=True)

    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for ep in range(epochs):
        if getattr(model, "anneal", False):
            model.beta = min(0.1, 0.1 * (ep / max(1, epochs * 0.5)))
        total_loss = 0.0
        for (batch,) in dl:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            _, loss, _ = model(batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
        sch.step()
    return model


def generate_latent_samples(model, n=500, seed=42):
    """Sample from N(0,I) and decode."""
    torch.manual_seed(seed)
    model.eval()
    latent_dim = model.mu_l.out_features
    with torch.no_grad():
        z = torch.randn(n, latent_dim).to(DEVICE)
        x_gen = model.dec(z).cpu().numpy()
    return x_gen


def backward_transfer_r2(X_gen, y_gen, X_real, y_real, seed=42):
    """Train RF on generated, test on real."""
    sc = StandardScaler()
    X_gen_s  = sc.fit_transform(X_gen)
    X_real_s = sc.transform(X_real)

    rf = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    rf.fit(X_gen_s, y_gen)
    y_pred = rf.predict(X_real_s)
    return r2_score(y_real, y_pred)


def run_ablation(X_all, ablation_name, model_class, model_kwargs, seed=42, n_gen=500):
    print(f"\n  Running: {ablation_name}")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Split
    mid = len(X_all) // 2
    X_real = X_all[:mid]
    X_train = X_all[mid:]

    # Binding score proxy = col index 3 (ba_n)
    y_real = X_real[:, 3]
    y_gen_proxy = X_train[:, 3]

    # Train VAE
    model = model_class(**model_kwargs).to(DEVICE)
    model = train_vae(model, X_train, epochs=50, seed=seed)

    # Generate
    X_gen_full = generate_latent_samples(model, n=n_gen, seed=seed)
    # Clip to reasonable range
    X_gen_full = np.clip(X_gen_full, -0.5, 1.5)
    y_gen = X_gen_full[:, 3]  # binding score proxy

    # Backward Transfer R²
    # Use [MW, LogP, QED, Lipinski] as features (indices 0,1,2,4)
    feat_idx = [0, 1, 2, 4]
    r2 = backward_transfer_r2(
        X_gen_full[:, feat_idx], y_gen,
        X_real[:, feat_idx], y_real,
        seed=seed
    )
    print(f"    Backward Transfer R² = {r2:.4f}")
    return r2


def main():
    parser = argparse.ArgumentParser(description="GAP 10 — Ablation Study")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_gen", type=int, default=500)
    args = parser.parse_args()

    global SEED, DEVICE
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("=" * 65)
    print(f"MOL-X — GAP 10: Ablation Study  (device: {DEVICE})")
    print("=" * 65)

    X_all = load_and_prepare_data()
    print(f"Data: {X_all.shape}")

    ablations = [
        ("Full MOL-X (VAE, 32D, LayerNorm, β=1.0 static)",
         VAEFull, {"input_dim": 5, "latent_dim": 32, "hidden": 128}),
        ("Full MOL-X + β-Annealing (warmup to β=0.1)",
         VAEAnnealed, {"input_dim": 5, "latent_dim": 32, "hidden": 128}),
        ("(a) Pure AE (β=0, no KL)",
         VAENoKL, {"input_dim": 5, "latent_dim": 32, "hidden": 128}),
        ("(b) Reduced Latent Dim (8D)",
         VAESmallLatent, {"input_dim": 5, "latent_dim": 8, "hidden": 128}),
        ("(c) No LayerNorm",
         VAENoLayerNorm, {"input_dim": 5, "latent_dim": 32, "hidden": 128}),
    ]

    results = {}
    for name, cls, kwargs in ablations:
        r2 = run_ablation(X_all, name, cls, kwargs, seed=SEED, n_gen=args.n_gen)
        results[name] = round(float(r2), 4)

    # (d) No Pareto mutation search — post-generation filtering step
    # (does not alter raw VAE training R² directly)
    nsga_note = (
        "(d) No Pareto mutation search: post-generation filtering step. "
        "Its removal reduces Pareto-optimal candidate quality but does not "
        "directly change Backward Transfer R². Impact measured separately "
        "via the property distribution shift (see interpolation_benchmark.py)."
    )
    results["(d) No Pareto mutation search"] = "N/A — see note"

    print("\n" + "=" * 65)
    print("ABLATION STUDY RESULTS - Backward Transfer R^2")
    print("=" * 65)
    print(f"{'Condition':<50} | {'Backward R^2':>12}")
    print("-" * 65)
    for name, r2 in results.items():
        if isinstance(r2, float):
            print(f"  {name:<48} | {r2:>12.4f}")
        else:
            print(f"  {name:<48} | {r2:>12}")
    print("=" * 65)
    print(f"\nNote: {nsga_note}")

    output = {
        "results": results,
        "nsga_note": nsga_note,
        "seed": SEED,
        "n_gen": args.n_gen,
        "device": str(DEVICE)
    }
    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
