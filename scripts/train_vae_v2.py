"""
scripts/train_vae_v2.py
=======================
SELFIES token-level GRU Variational Autoencoder (latent_dim=64, CPU-friendly).
Trained ONLY on the `train` scaffold group of
  backend/app/data/processed_v2/generator_smiles.csv
(cross-checked against backend/app/data/processed_v2/split_report.json).

Seeds: 0, 1, 2
Generated samples per seed: 10,000
Baselines:
  (a) STONED-style random SELFIES mutation of train molecules (seeds 0-2, 10,000 each)
  (b) Random train-set subsample, labeled "reference only" (10,000, with replacement
      since train has 9,288 unique SMILES)

Additional:
  - Sampling-temperature table (T = 0.8, 1.0, 1.2) for seed 0 only.
  - FCD written as "not computed" (fcd_torch not installed).
  - Raw generated SMILES saved to scripts/results_v2/generated_seed{N}.csv.
  - Metrics saved to scripts/results_v2/generator.json.
  - Does NOT modify the old generator or backend.
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import selfies as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import QED
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

RDLogger.DisableLog("rdApp.*")

# RDKit Contrib SA_Score
SA_DIR = Path(RDConfig.RDContribDir) / "SA_Score"
sys.path.insert(0, str(SA_DIR))
import sascorer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"
GEN_CSV = DATA_DIR / "generator_smiles.csv"
SPLIT_REPORT = DATA_DIR / "split_report.json"
OUT_DIR = ROOT / "scripts" / "results_v2"
OUT_JSON = OUT_DIR / "generator.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters (chosen for CPU budget well under 20 min/seed)
SEEDS = [0, 1, 2]
N_GENERATE = 10_000
MAX_TOKENS = 100          # covers 99.4% of train SELFIES
EMB_DIM = 64
HIDDEN_DIM = 192
LATENT_DIM = 64
BATCH_SIZE = 128
EPOCHS = 15               # ~1.5-3 min/seed on CPU
LR = 2e-3
KL_BETA_MAX = 0.05
KL_WARMUP_EPOCHS = 8
TEMPERATURES_SEED0 = [0.8, 1.0, 1.2]
INTDIV_SAMPLE = 500       # deterministic subsample of unique valid molecules for pairwise IntDiv

PAD_TOK = "<pad>"
BOS_TOK = "<bos>"
EOS_TOK = "<eos>"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SelfiesVocab:
    def __init__(self, tokens: List[str]):
        specials = [PAD_TOK, BOS_TOK, EOS_TOK]
        uniq = sorted(set(tokens) - set(specials))
        self.itos = specials + uniq
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOK]
        self.bos_id = self.stoi[BOS_TOK]
        self.eos_id = self.stoi[EOS_TOK]
        self.size = len(self.itos)
        self.chem_ids = [i for i in range(len(specials), self.size)]

    def encode(self, toks: List[str]) -> List[int]:
        return [self.bos_id] + [self.stoi[t] for t in toks] + [self.eos_id]

    def decode_ids(self, ids: List[int]) -> str:
        toks = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id):
                continue
            toks.append(self.itos[idx])
        return "".join(toks)


class SelfiesGRUVAE(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, latent_dim: int, pad_id: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.pad_id = pad_id

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.enc_gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.z_to_h = nn.Linear(latent_dim, hidden_dim)
        # Concatenate z to token embedding at every decoder step to mitigate posterior collapse
        self.dec_gru = nn.GRU(emb_dim + latent_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e = self.emb(x)
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.enc_gru(packed)
        h = h.squeeze(0)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode_teacher_forced(self, x_in: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B, T = x_in.shape
        e = self.emb(x_in)
        z_rep = z.unsqueeze(1).expand(B, T, -1)
        dec_in = torch.cat([e, z_rep], dim=-1)
        h0 = torch.tanh(self.z_to_h(z)).unsqueeze(0)
        out, _ = self.dec_gru(dec_in, h0)
        return self.fc_out(out)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, lengths)
        z = self.reparameterize(mu, logvar)
        logits = self.decode_teacher_forced(x[:, :-1], z)
        return logits, mu, logvar

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        bos_id: int,
        eos_id: int,
        max_len: int = MAX_TOKENS + 2,
        temperature: float = 1.0,
        batch_size: int = 256,
    ) -> List[List[int]]:
        self.eval()
        all_seqs: List[List[int]] = []
        remaining = n_samples
        while remaining > 0:
            B = min(batch_size, remaining)
            z = torch.randn(B, self.latent_dim, device=DEVICE)
            h = torch.tanh(self.z_to_h(z)).unsqueeze(0)
            cur = torch.full((B, 1), bos_id, dtype=torch.long, device=DEVICE)
            finished = torch.zeros(B, dtype=torch.bool, device=DEVICE)
            seqs = [[] for _ in range(B)]

            for _ in range(max_len):
                e = self.emb(cur)
                dec_in = torch.cat([e, z.unsqueeze(1)], dim=-1)
                out, h = self.dec_gru(dec_in, h)
                logits = self.fc_out(out.squeeze(1)) / max(temperature, 1e-4)
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)  # [B, 1]
                nxt_ids = nxt.squeeze(1).tolist()
                for i, tid in enumerate(nxt_ids):
                    if not finished[i]:
                        if tid == eos_id:
                            finished[i] = True
                        else:
                            seqs[i].append(tid)
                if finished.all():
                    break
                cur = nxt

            all_seqs.extend(seqs)
            remaining -= B
        return all_seqs


def make_batches(encoded: List[List[int]], batch_size: int, pad_id: int, rng: random.Random):
    """Length-grouped mini-batches with dynamic padding for fast CPU training."""
    indices = list(range(len(encoded)))
    rng.shuffle(indices)
    # Sort within megabatches to minimize padding overhead while keeping stochasticity
    mega = batch_size * 16
    for mstart in range(0, len(indices), mega):
        chunk = indices[mstart:mstart + mega]
        chunk.sort(key=lambda i: len(encoded[i]))
        batches = [chunk[b:b + batch_size] for b in range(0, len(chunk), batch_size)]
        rng.shuffle(batches)
        for batch in batches:
            seqs = [encoded[i] for i in batch]
            lens = [len(s) for s in seqs]
            max_l = max(lens)
            x = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
            for r, s in enumerate(seqs):
                x[r, :len(s)] = torch.tensor(s, dtype=torch.long)
            yield x, torch.tensor(lens, dtype=torch.long)


def train_vae_seed(
    seed: int,
    encoded: List[List[int]],
    vocab: SelfiesVocab,
) -> Tuple[SelfiesGRUVAE, Dict]:
    set_seed(seed)
    rng = random.Random(seed)
    model = SelfiesGRUVAE(
        vocab_size=vocab.size,
        emb_dim=EMB_DIM,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        pad_id=vocab.pad_id,
    ).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)

    history = []
    t_start = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_t0 = time.time()
        beta = KL_BETA_MAX * min(1.0, ep / max(1, KL_WARMUP_EPOCHS))
        sum_recon = 0.0
        sum_kl = 0.0
        sum_total = 0.0
        n_batches = 0

        for x, lens in make_batches(encoded, BATCH_SIZE, vocab.pad_id, rng):
            x = x.to(DEVICE)
            opt.zero_grad()
            logits, mu, logvar = model(x, lens)
            targets = x[:, 1:]
            recon = F.cross_entropy(
                logits.reshape(-1, vocab.size),
                targets.reshape(-1),
                ignore_index=vocab.pad_id,
                reduction="mean",
            )
            kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
            loss = recon + beta * kl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            sum_recon += float(recon.item())
            sum_kl += float(kl.item())
            sum_total += float(loss.item())
            n_batches += 1

        avg_recon = sum_recon / max(1, n_batches)
        avg_kl = sum_kl / max(1, n_batches)
        avg_total = sum_total / max(1, n_batches)
        ep_sec = time.time() - ep_t0
        history.append({
            "epoch": ep,
            "beta": round(beta, 5),
            "total_loss": round(avg_total, 4),
            "recon_loss": round(avg_recon, 4),
            "kl_loss": round(avg_kl, 4),
            "seconds": round(ep_sec, 1),
        })
        if ep == 1 or ep % 5 == 0 or ep == EPOCHS:
            print(f"    [seed {seed}] ep {ep:2d}/{EPOCHS} | loss={avg_total:.4f} (recon={avg_recon:.4f}, kl={avg_kl:.4f}, beta={beta:.4f}) | {ep_sec:.1f}s")

    total_sec = time.time() - t_start
    last = history[-1]
    return model, {
        "seed": seed,
        "epochs": EPOCHS,
        "train_seconds": round(total_sec, 1),
        "final_total_loss": last["total_loss"],
        "final_recon_loss": last["recon_loss"],
        "final_kl_loss": last["kl_loss"],
        "final_beta": last["beta"],
        "history": history,
    }


def stoned_mutate_selfies(
    train_selfies_tokens: List[List[str]],
    vocab: SelfiesVocab,
    n_samples: int,
    seed: int,
) -> List[str]:
    """STONED-style random token mutation (1-3 edits) in SELFIES space."""
    rng = random.Random(seed + 1000)
    chem_tokens = [vocab.itos[i] for i in vocab.chem_ids]
    out_smiles: List[str] = []
    for _ in range(n_samples):
        base = list(rng.choice(train_selfies_tokens))
        n_mut = rng.randint(1, 3)
        for _ in range(n_mut):
            op = rng.random()
            if op < 0.50 and base:
                # substitute
                pos = rng.randrange(len(base))
                base[pos] = rng.choice(chem_tokens)
            elif op < 0.75:
                # insert
                pos = rng.randrange(len(base) + 1)
                base.insert(pos, rng.choice(chem_tokens))
            elif len(base) > 2:
                # delete
                pos = rng.randrange(len(base))
                base.pop(pos)
        sf_str = "".join(base)
        try:
            smi = sf.decoder(sf_str)
            out_smiles.append(smi if smi else "")
        except Exception:
            out_smiles.append("")
    return out_smiles


def evaluate_generated(
    raw_smiles: List[str],
    train_canon: set,
    valtest_canon: set,
    seed: int = 0,
) -> Dict:
    n_total = len(raw_smiles)
    valid_canon: List[str] = []
    valid_mols: List[Chem.Mol] = []
    in_ha_range = 0

    for smi in raw_smiles:
        if not smi:
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0:
                continue
            canon = Chem.MolToSmiles(mol, canonical=True)
            valid_canon.append(canon)
            valid_mols.append(mol)
            ha = mol.GetNumHeavyAtoms()
            if 5 <= ha <= 60:
                in_ha_range += 1
        except Exception:
            continue

    n_valid = len(valid_canon)
    validity = n_valid / max(1, n_total)
    ha_frac = in_ha_range / max(1, n_valid)

    # Deduplicate for uniqueness, novelty, QED, SA, IntDiv
    unique_map: Dict[str, Chem.Mol] = {}
    for c, m in zip(valid_canon, valid_mols):
        if c not in unique_map:
            unique_map[c] = m
    unique_smiles = list(unique_map.keys())
    n_unique = len(unique_smiles)
    uniqueness = n_unique / max(1, n_valid)

    novel_train = sum(1 for s in unique_smiles if s not in train_canon)
    novel_valtest = sum(1 for s in unique_smiles if s not in valtest_canon)
    novelty_vs_train = novel_train / max(1, n_unique)
    novelty_vs_valtest = novel_valtest / max(1, n_unique)

    # QED & SA on unique valid molecules
    qeds = []
    sas = []
    for s in unique_smiles:
        m = unique_map[s]
        try:
            qeds.append(float(QED.qed(m)))
        except Exception:
            pass
        try:
            sas.append(float(sascorer.calculateScore(m)))
        except Exception:
            pass

    # Internal diversity (mean pairwise 1 - Tanimoto) on deterministic subsample
    rng = random.Random(seed)
    sub_smiles = unique_smiles if len(unique_smiles) <= INTDIV_SAMPLE else rng.sample(unique_smiles, INTDIV_SAMPLE)
    fpgen = GetMorganGenerator(radius=2, fpSize=2048)
    fps = [fpgen.GetFingerprint(unique_map[s]) for s in sub_smiles]
    intdiv = 0.0
    if len(fps) >= 2:
        dists = []
        for i in range(len(fps) - 1):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
            dists.extend([1.0 - x for x in sims])
        intdiv = float(np.mean(dists))

    return {
        "n_generated": n_total,
        "n_valid": n_valid,
        "n_unique": n_unique,
        "validity": round(validity, 4),
        "uniqueness": round(uniqueness, 4),
        "novelty_vs_train": round(novelty_vs_train, 4),
        "novelty_vs_val_test": round(novelty_vs_valtest, 4),
        "internal_diversity": round(intdiv, 4),
        "mean_qed": round(float(np.mean(qeds)), 4) if qeds else None,
        "mean_sa": round(float(np.mean(sas)), 4) if sas else None,
        "frac_5_to_60_heavy_atoms": round(ha_frac, 4),
        "fcd": "not computed",
    }


def summarize_metrics(runs: List[Dict]) -> Dict:
    keys = [
        "validity",
        "uniqueness",
        "novelty_vs_train",
        "novelty_vs_val_test",
        "internal_diversity",
        "mean_qed",
        "mean_sa",
        "frac_5_to_60_heavy_atoms",
    ]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in runs if r[k] is not None], dtype=np.float64)
        out[k] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
            "per_seed": [round(float(v), 4) for v in vals],
        }
    out["fcd"] = "not computed"
    return out


def save_generated_csv(path: Path, smiles_list: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["smiles"])
        for s in smiles_list:
            w.writerow([s])


def main() -> None:
    t0_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MOL-X SELFIES GRU VAE v2 (latent=64, 3 seeds, 10,000 samples/seed)")
    print(f"Device: {DEVICE} | Epochs: {EPOCHS} | Batch: {BATCH_SIZE} | LR: {LR}")
    print(f"KL annealing: beta 0 -> {KL_BETA_MAX} over {KL_WARMUP_EPOCHS} epochs")
    print("=" * 70)

    # Verify split_report.json leakage status first
    split_rep = json.loads(SPLIT_REPORT.read_text(encoding="utf-8"))
    assert split_rep["leakage_check"]["passed"] is True, "split_report.json leakage check did not pass!"

    df = pd.read_csv(GEN_CSV)
    train_smiles = df[df["split"] == "train"]["smiles"].tolist()
    val_smiles = df[df["split"] == "val"]["smiles"].tolist()
    test_smiles = df[df["split"] == "test"]["smiles"].tolist()

    train_canon = set(train_smiles)
    valtest_canon = set(val_smiles) | set(test_smiles)
    # Extra runtime assertion: zero scaffold overlap with val/test
    tr_scaf = set(df[df["split"] == "train"]["scaffold"].dropna())
    vt_scaf = set(df[df["split"].isin(["val", "test"])]["scaffold"].dropna())
    assert len(tr_scaf & vt_scaf) == 0, "Scaffold overlap detected in generator_smiles.csv!"
    print(f"Loaded train={len(train_smiles)}, val={len(val_smiles)}, test={len(test_smiles)} (0 scaffold overlap verified)")

    # Encode train SMILES to SELFIES
    print("Encoding train SMILES to SELFIES...")
    train_tokens: List[List[str]] = []
    all_toks: List[str] = []
    skipped_len = 0
    for s in train_smiles:
        try:
            sf_s = sf.encoder(s)
            toks = list(sf.split_selfies(sf_s))
            if len(toks) > MAX_TOKENS:
                skipped_len += 1
                continue
            train_tokens.append(toks)
            all_toks.extend(toks)
        except Exception:
            continue

    vocab = SelfiesVocab(all_toks)
    encoded_train = [vocab.encode(t) for t in train_tokens]
    print(f"Encoded {len(encoded_train)} train molecules (skipped >{MAX_TOKENS} toks: {skipped_len}) | vocab={vocab.size}")

    # ── 1. Train & sample SELFIES GRU VAE across 3 seeds ────────────
    vae_runs = []
    vae_train_logs = []
    temp_table_seed0 = {}

    for sd in SEEDS:
        print(f"\n[VAE] Training seed {sd}...")
        model, log = train_vae_seed(sd, encoded_train, vocab)
        vae_train_logs.append(log)

        print(f"  Sampling {N_GENERATE} molecules at T=1.0...")
        t_samp = time.time()
        set_seed(sd + 500)
        id_seqs = model.sample(N_GENERATE, vocab.bos_id, vocab.eos_id, temperature=1.0)
        gen_smiles = []
        for ids in id_seqs:
            sf_s = vocab.decode_ids(ids)
            try:
                smi = sf.decoder(sf_s)
                gen_smiles.append(smi if smi else "")
            except Exception:
                gen_smiles.append("")

        out_csv = OUT_DIR / f"generated_seed{sd}.csv"
        save_generated_csv(out_csv, gen_smiles)
        metrics = evaluate_generated(gen_smiles, train_canon, valtest_canon, seed=sd)
        metrics["sample_seconds"] = round(time.time() - t_samp, 1)
        vae_runs.append(metrics)
        print(
            f"  [VAE seed {sd}] val={metrics['validity']:.4f} uniq={metrics['uniqueness']:.4f} "
            f"nov_tr={metrics['novelty_vs_train']:.4f} nov_vt={metrics['novelty_vs_val_test']:.4f} "
            f"intdiv={metrics['internal_diversity']:.4f} QED={metrics['mean_qed']} SA={metrics['mean_sa']} "
            f"HA[5-60]={metrics['frac_5_to_60_heavy_atoms']:.4f}"
        )

        # Temperature sweep for seed 0 only
        if sd == 0:
            print("\n  [Seed 0 Temperature Sweep: T = 0.8, 1.0, 1.2]")
            for temp in TEMPERATURES_SEED0:
                if temp == 1.0:
                    temp_table_seed0[f"T={temp}"] = metrics
                    continue
                set_seed(sd + int(temp * 1000))
                t_seqs = model.sample(N_GENERATE, vocab.bos_id, vocab.eos_id, temperature=temp)
                t_smi = []
                for ids in t_seqs:
                    try:
                        smi = sf.decoder(vocab.decode_ids(ids))
                        t_smi.append(smi if smi else "")
                    except Exception:
                        t_smi.append("")
                tm = evaluate_generated(t_smi, train_canon, valtest_canon, seed=sd)
                temp_table_seed0[f"T={temp}"] = tm
                print(
                    f"    T={temp}: val={tm['validity']:.4f} uniq={tm['uniqueness']:.4f} "
                    f"nov_tr={tm['novelty_vs_train']:.4f} intdiv={tm['internal_diversity']:.4f} "
                    f"QED={tm['mean_qed']} SA={tm['mean_sa']} HA[5-60]={tm['frac_5_to_60_heavy_atoms']:.4f}"
                )

    # ── 2. Baseline (a): STONED-style random SELFIES mutation ───────
    print("\n[Baseline A] STONED-style random SELFIES mutation (seeds 0-2)...")
    stoned_runs = []
    for sd in SEEDS:
        mut_smi = stoned_mutate_selfies(train_tokens, vocab, N_GENERATE, seed=sd)
        sm = evaluate_generated(mut_smi, train_canon, valtest_canon, seed=sd)
        stoned_runs.append(sm)
        print(
            f"  [STONED seed {sd}] val={sm['validity']:.4f} uniq={sm['uniqueness']:.4f} "
            f"nov_tr={sm['novelty_vs_train']:.4f} intdiv={sm['internal_diversity']:.4f} "
            f"QED={sm['mean_qed']} SA={sm['mean_sa']} HA[5-60]={sm['frac_5_to_60_heavy_atoms']:.4f}"
        )

    # ── 3. Baseline (b): Random train-set subsample ("reference only")
    print("\n[Baseline B] Train-set subsample (reference only, with replacement)...")
    rng_ref = random.Random(42)
    ref_smi = rng_ref.choices(train_smiles, k=N_GENERATE)
    ref_metrics = evaluate_generated(ref_smi, train_canon, valtest_canon, seed=42)
    ref_metrics["label"] = "reference only"
    ref_metrics["sampling"] = f"random.choices with replacement (train_size={len(train_smiles)}, n={N_GENERATE})"
    print(
        f"  [REF] val={ref_metrics['validity']:.4f} uniq={ref_metrics['uniqueness']:.4f} "
        f"nov_tr={ref_metrics['novelty_vs_train']:.4f} intdiv={ref_metrics['internal_diversity']:.4f} "
        f"QED={ref_metrics['mean_qed']} SA={ref_metrics['mean_sa']} HA[5-60]={ref_metrics['frac_5_to_60_heavy_atoms']:.4f}"
    )

    payload = {
        "model": "SELFIES token-level GRU VAE (latent_dim=64)",
        "architecture": {
            "vocab_size": vocab.size,
            "emb_dim": EMB_DIM,
            "hidden_dim": HIDDEN_DIM,
            "latent_dim": LATENT_DIM,
            "max_tokens": MAX_TOKENS,
            "decoder_conditioning": "z -> h0 + concatenated to token embeddings at every step",
        },
        "training": {
            "dataset": "backend/app/data/processed_v2/generator_smiles.csv (train split only)",
            "n_train_total": len(train_smiles),
            "n_train_used": len(encoded_train),
            "skipped_over_max_tokens": skipped_len,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "kl_beta_max": KL_BETA_MAX,
            "kl_warmup_epochs": KL_WARMUP_EPOCHS,
            "device": str(DEVICE),
            "seeds": SEEDS,
            "per_seed_logs": vae_train_logs,
        },
        "evaluation": {
            "n_generate_per_seed": N_GENERATE,
            "intdiv_subsample_size": INTDIV_SAMPLE,
            "fcd": "not computed",
        },
        "results": {
            "selfies_gru_vae": {
                "summary_mean_std": summarize_metrics(vae_runs),
                "per_seed": vae_runs,
            },
            "baseline_stoned_mutation": {
                "summary_mean_std": summarize_metrics(stoned_runs),
                "per_seed": stoned_runs,
            },
            "baseline_train_subsample_reference_only": ref_metrics,
        },
        "temperature_sweep_seed0": temp_table_seed0,
        "total_runtime_seconds": round(time.time() - t0_all, 1),
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON} (total runtime: {payload['total_runtime_seconds']}s)")


if __name__ == "__main__":
    main()
