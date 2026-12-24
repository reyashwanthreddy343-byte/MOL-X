"""
scripts/train_vae_v3.py
=======================
Anti-collapse SELFIES token-level GRU Variational Autoencoder (latent_dim=64).

Changes vs train_vae_v2.py (archived in scripts/results_v2/v1_collapsed/):
  - Free-bits: 0.15 nats per latent dimension (Kingma et al., 2016)
  - KL warmup: linear 0.0 -> beta=0.1 over 15 epochs
  - Decoder input-token dropout: 50% of non-<pad>/<bos> tokens replaced with <unk>
  - Epochs: 30 (~14 min/seed on CPU; under the 20 min/seed cap)

Additional diagnostics:
  (a) Unweighted raw KL per epoch logged in history
  (b) Latent-usage check: reconstruction token accuracy with encoded z (mu)
      vs z ~ N(0, I) prior on 500 deterministic train molecules
  (c) Property-distribution KL divergence (MW, LogP, QED) vs train set
  (d) Scaffold novelty (unique generated Murcko scaffolds not in train)
  (e) 20-pair latent interpolation along alpha in [0.0, 0.25, 0.5, 0.75, 1.0]

Saves:
  - scripts/results_v2/generated_v3_seed{0,1,2}.csv
  - scripts/results_v2/generator_v3.json
  - scripts/results_v2/vae_v3_seed0.pt  (for downstream interpolation benchmark)

Does NOT modify the old generator, backend, or v1_collapsed outputs.
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import selfies as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import Descriptors, QED
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

RDLogger.DisableLog("rdApp.*")

SA_DIR = Path(RDConfig.RDContribDir) / "SA_Score"
sys.path.insert(0, str(SA_DIR))
import sascorer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"
GEN_CSV = DATA_DIR / "generator_smiles.csv"
SPLIT_REPORT = DATA_DIR / "split_report.json"
OUT_DIR = ROOT / "scripts" / "results_v2"
OUT_JSON = OUT_DIR / "generator_v3.json"
CKPT_SEED0 = OUT_DIR / "vae_v3_seed0.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters (CPU-friendly; ~14 min/seed at 30 epochs)
SEEDS = [0, 1, 2]
N_GENERATE = 10_000
MAX_TOKENS = 100
EMB_DIM = 64
HIDDEN_DIM = 192
LATENT_DIM = 64
BATCH_SIZE = 128
EPOCHS = 30
LR = 2e-3
KL_BETA_MAX = 0.1
KL_WARMUP_EPOCHS = 15
FREE_BITS_PER_DIM = 0.15
WORD_DROPOUT = 0.50
TEMPERATURES_SEED0 = [0.8, 1.0, 1.2]
INTDIV_SAMPLE = 500
LATENT_CHECK_SAMPLE = 500
INTERP_PAIRS = 20
INTERP_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]

PAD_TOK = "<pad>"
BOS_TOK = "<bos>"
EOS_TOK = "<eos>"
UNK_TOK = "<unk>"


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
        specials = [PAD_TOK, BOS_TOK, EOS_TOK, UNK_TOK]
        uniq = sorted(set(tokens) - set(specials))
        self.itos = specials + uniq
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOK]
        self.bos_id = self.stoi[BOS_TOK]
        self.eos_id = self.stoi[EOS_TOK]
        self.unk_id = self.stoi[UNK_TOK]
        self.size = len(self.itos)
        self.chem_ids = [i for i in range(len(specials), self.size)]

    def encode(self, toks: List[str]) -> List[int]:
        return [self.bos_id] + [self.stoi.get(t, self.unk_id) for t in toks] + [self.eos_id]

    def decode_ids(self, ids: List[int]) -> str:
        toks = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id, self.unk_id):
                continue
            toks.append(self.itos[idx])
        return "".join(toks)


class SelfiesGRUVAE(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, latent_dim: int, pad_id: int, unk_id: int, bos_id: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.pad_id = pad_id
        self.unk_id = unk_id
        self.bos_id = bos_id

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.enc_gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.z_to_h = nn.Linear(latent_dim, hidden_dim)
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

    def apply_word_dropout(self, x_in: torch.Tensor, p: float) -> torch.Tensor:
        if p <= 0.0 or not self.training:
            return x_in
        mask = (torch.rand_like(x_in.float()) < p) & (x_in != self.pad_id) & (x_in != self.bos_id)
        x_drop = x_in.clone()
        x_drop[mask] = self.unk_id
        return x_drop

    def decode_teacher_forced(self, x_in: torch.Tensor, z: torch.Tensor, word_dropout: float = 0.0) -> torch.Tensor:
        x_in = self.apply_word_dropout(x_in, word_dropout)
        B, T = x_in.shape
        e = self.emb(x_in)
        z_rep = z.unsqueeze(1).expand(B, T, -1)
        dec_in = torch.cat([e, z_rep], dim=-1)
        h0 = torch.tanh(self.z_to_h(z)).unsqueeze(0)
        out, _ = self.dec_gru(dec_in, h0)
        return self.fc_out(out)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, word_dropout: float = WORD_DROPOUT):
        mu, logvar = self.encode(x, lengths)
        z = self.reparameterize(mu, logvar)
        logits = self.decode_teacher_forced(x[:, :-1], z, word_dropout=word_dropout)
        return logits, mu, logvar

    @torch.no_grad()
    def decode_from_z(
        self,
        z: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = MAX_TOKENS + 2,
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> List[List[int]]:
        self.eval()
        B = z.size(0)
        h = torch.tanh(self.z_to_h(z)).unsqueeze(0)
        cur = torch.full((B, 1), bos_id, dtype=torch.long, device=z.device)
        finished = torch.zeros(B, dtype=torch.bool, device=z.device)
        seqs = [[] for _ in range(B)]

        for _ in range(max_len):
            e = self.emb(cur)
            dec_in = torch.cat([e, z.unsqueeze(1)], dim=-1)
            out, h = self.dec_gru(dec_in, h)
            logits = self.fc_out(out.squeeze(1))
            if greedy:
                nxt = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / max(temperature, 1e-4), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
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
        return seqs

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
        all_seqs: List[List[int]] = []
        remaining = n_samples
        while remaining > 0:
            B = min(batch_size, remaining)
            z = torch.randn(B, self.latent_dim, device=DEVICE)
            all_seqs.extend(self.decode_from_z(z, bos_id, eos_id, max_len=max_len, temperature=temperature, greedy=False))
            remaining -= B
        return all_seqs


def make_batches(encoded: List[List[int]], batch_size: int, pad_id: int, rng: random.Random):
    indices = list(range(len(encoded)))
    rng.shuffle(indices)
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


def train_vae_seed(seed: int, encoded: List[List[int]], vocab: SelfiesVocab) -> Tuple[SelfiesGRUVAE, Dict]:
    set_seed(seed)
    rng = random.Random(seed)
    model = SelfiesGRUVAE(
        vocab_size=vocab.size,
        emb_dim=EMB_DIM,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        pad_id=vocab.pad_id,
        unk_id=vocab.unk_id,
        bos_id=vocab.bos_id,
    ).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)

    history = []
    t_start = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_t0 = time.time()
        beta = KL_BETA_MAX * min(1.0, ep / max(1, KL_WARMUP_EPOCHS))
        sum_recon = 0.0
        sum_raw_kl = 0.0
        sum_fb_kl = 0.0
        sum_total = 0.0
        n_batches = 0

        for x, lens in make_batches(encoded, BATCH_SIZE, vocab.pad_id, rng):
            x = x.to(DEVICE)
            opt.zero_grad()
            logits, mu, logvar = model(x, lens, word_dropout=WORD_DROPOUT)
            targets = x[:, 1:]
            recon = F.cross_entropy(
                logits.reshape(-1, vocab.size),
                targets.reshape(-1),
                ignore_index=vocab.pad_id,
                reduction="mean",
            )
            kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())  # [B, D]
            raw_kl = kl_per_dim.sum(dim=1).mean()
            fb_kl = torch.clamp(kl_per_dim.mean(dim=0), min=FREE_BITS_PER_DIM).sum()
            loss = recon + beta * fb_kl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            sum_recon += float(recon.item())
            sum_raw_kl += float(raw_kl.item())
            sum_fb_kl += float(fb_kl.item())
            sum_total += float(loss.item())
            n_batches += 1

        avg_recon = sum_recon / max(1, n_batches)
        avg_raw_kl = sum_raw_kl / max(1, n_batches)
        avg_fb_kl = sum_fb_kl / max(1, n_batches)
        avg_total = sum_total / max(1, n_batches)
        ep_sec = time.time() - ep_t0

        history.append({
            "epoch": ep,
            "beta": round(beta, 5),
            "total_loss": round(avg_total, 4),
            "recon_loss": round(avg_recon, 4),
            "raw_kl_unweighted": round(avg_raw_kl, 4),
            "free_bits_kl": round(avg_fb_kl, 4),
            "seconds": round(ep_sec, 1),
        })
        if ep == 1 or ep % 5 == 0 or ep == EPOCHS:
            print(
                f"    [seed {seed}] ep {ep:2d}/{EPOCHS} | loss={avg_total:.4f} "
                f"(recon={avg_recon:.4f}, raw_kl={avg_raw_kl:.4f}, fb_kl={avg_fb_kl:.4f}, beta={beta:.3f}) | {ep_sec:.1f}s"
            )

    last = history[-1]
    return model, {
        "seed": seed,
        "epochs": EPOCHS,
        "train_seconds": round(time.time() - t_start, 1),
        "final_total_loss": last["total_loss"],
        "final_recon_loss": last["recon_loss"],
        "final_raw_kl_unweighted": last["raw_kl_unweighted"],
        "final_free_bits_kl": last["free_bits_kl"],
        "final_beta": last["beta"],
        "history": history,
    }


@torch.no_grad()
def latent_usage_check(model: SelfiesGRUVAE, encoded: List[List[int]], vocab: SelfiesVocab, seed: int) -> Dict:
    """Compare teacher-forced token accuracy using encoded z=mu vs z~N(0,I)."""
    model.eval()
    rng = random.Random(seed + 77)
    sub = encoded if len(encoded) <= LATENT_CHECK_SAMPLE else rng.sample(encoded, LATENT_CHECK_SAMPLE)
    max_l = max(len(s) for s in sub)
    x = torch.full((len(sub), max_l), vocab.pad_id, dtype=torch.long, device=DEVICE)
    lens = torch.tensor([len(s) for s in sub], dtype=torch.long)
    for i, s in enumerate(sub):
        x[i, :len(s)] = torch.tensor(s, dtype=torch.long)

    mu, _ = model.encode(x, lens)
    torch.manual_seed(seed + 88)
    z_prior = torch.randn_like(mu)

    logits_enc = model.decode_teacher_forced(x[:, :-1], mu, word_dropout=0.0)
    logits_pri = model.decode_teacher_forced(x[:, :-1], z_prior, word_dropout=0.0)
    targets = x[:, 1:]
    mask = targets != vocab.pad_id

    acc_enc = float((logits_enc.argmax(dim=-1)[mask] == targets[mask]).float().mean().item())
    acc_pri = float((logits_pri.argmax(dim=-1)[mask] == targets[mask]).float().mean().item())
    return {
        "n_molecules": len(sub),
        "token_acc_encoded_mu": round(acc_enc, 4),
        "token_acc_prior_z": round(acc_pri, 4),
        "acc_gap_encoded_minus_prior": round(acc_enc - acc_pri, 4),
    }


@torch.no_grad()
def latent_interpolation_check(
    model: SelfiesGRUVAE,
    encoded: List[List[int]],
    vocab: SelfiesVocab,
    seed: int,
    n_pairs: int = INTERP_PAIRS,
) -> Dict:
    model.eval()
    rng = random.Random(seed + 99)
    chosen = rng.sample(encoded, min(n_pairs * 2, len(encoded)))
    pairs = [(chosen[2 * i], chosen[2 * i + 1]) for i in range(n_pairs)]

    alpha_stats = {a: {"valid": 0, "total": 0, "smiles": set()} for a in INTERP_ALPHAS}
    unique_paths = 0

    for seq_a, seq_b in pairs:
        xa = torch.tensor([seq_a], dtype=torch.long, device=DEVICE)
        xb = torch.tensor([seq_b], dtype=torch.long, device=DEVICE)
        la = torch.tensor([len(seq_a)], dtype=torch.long)
        lb = torch.tensor([len(seq_b)], dtype=torch.long)
        mu_a, _ = model.encode(xa, la)
        mu_b, _ = model.encode(xb, lb)

        path_smiles = []
        for a in INTERP_ALPHAS:
            z = (1.0 - a) * mu_a + a * mu_b
            ids = model.decode_from_z(z, vocab.bos_id, vocab.eos_id, greedy=True)[0]
            try:
                smi = sf.decoder(vocab.decode_ids(ids))
                mol = Chem.MolFromSmiles(smi) if smi else None
                if mol is not None and mol.GetNumAtoms() > 0:
                    c = Chem.MolToSmiles(mol, canonical=True)
                    alpha_stats[a]["valid"] += 1
                    alpha_stats[a]["smiles"].add(c)
                    path_smiles.append(c)
                else:
                    path_smiles.append("")
            except Exception:
                path_smiles.append("")
            alpha_stats[a]["total"] += 1
        if len({s for s in path_smiles if s}) > 1:
            unique_paths += 1

    by_alpha = []
    tot_v = tot_n = 0
    for a in INTERP_ALPHAS:
        st = alpha_stats[a]
        tot_v += st["valid"]
        tot_n += st["total"]
        by_alpha.append({
            "alpha": a,
            "validity": round(st["valid"] / max(1, st["total"]), 4),
            "unique_smiles": len(st["smiles"]),
        })
    return {
        "n_pairs": n_pairs,
        "decoding": "greedy",
        "overall_validity": round(tot_v / max(1, tot_n), 4),
        "pairs_with_changing_molecules": unique_paths,
        "by_alpha": by_alpha,
    }


def kl_1d(p: np.ndarray, q: np.ndarray, bins: int = 50) -> float:
    combined = np.concatenate([p, q])
    lo, hi = float(combined.min()), float(combined.max())
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    ph, _ = np.histogram(p, bins=edges)
    qh, _ = np.histogram(q, bins=edges)
    eps = 1e-8
    ph = (ph + eps) / (ph.sum() + eps * bins)
    qh = (qh + eps) / (qh.sum() + eps * bins)
    return float(np.sum(ph * np.log(ph / qh)))


def stoned_mutate_selfies(
    train_selfies_tokens: List[List[str]],
    vocab: SelfiesVocab,
    n_samples: int,
    seed: int,
) -> List[str]:
    rng = random.Random(seed + 1000)
    chem_tokens = [vocab.itos[i] for i in vocab.chem_ids]
    out_smiles: List[str] = []
    for _ in range(n_samples):
        base = list(rng.choice(train_selfies_tokens))
        n_mut = rng.randint(1, 3)
        for _ in range(n_mut):
            op = rng.random()
            if op < 0.50 and base:
                base[rng.randrange(len(base))] = rng.choice(chem_tokens)
            elif op < 0.75:
                base.insert(rng.randrange(len(base) + 1), rng.choice(chem_tokens))
            elif len(base) > 2:
                base.pop(rng.randrange(len(base)))
        try:
            smi = sf.decoder("".join(base))
            out_smiles.append(smi if smi else "")
        except Exception:
            out_smiles.append("")
    return out_smiles


def evaluate_generated(
    raw_smiles: List[str],
    train_canon: set,
    valtest_canon: set,
    train_scaffolds: set,
    train_props: Dict[str, np.ndarray],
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
            if 5 <= mol.GetNumHeavyAtoms() <= 60:
                in_ha_range += 1
        except Exception:
            continue

    n_valid = len(valid_canon)
    validity = n_valid / max(1, n_total)
    ha_frac = in_ha_range / max(1, n_valid)

    unique_map: Dict[str, Chem.Mol] = {}
    for c, m in zip(valid_canon, valid_mols):
        if c not in unique_map:
            unique_map[c] = m
    unique_smiles = list(unique_map.keys())
    n_unique = len(unique_smiles)
    uniqueness = n_unique / max(1, n_valid)

    novelty_vs_train = sum(1 for s in unique_smiles if s not in train_canon) / max(1, n_unique)
    novelty_vs_valtest = sum(1 for s in unique_smiles if s not in valtest_canon) / max(1, n_unique)

    # Scaffold novelty
    gen_scafs = set()
    qeds, sas, mws, logps = [], [], [], []
    for s in unique_smiles:
        m = unique_map[s]
        try:
            gen_scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            pass
        try:
            qeds.append(float(QED.qed(m)))
            mws.append(float(Descriptors.MolWt(m)))
            logps.append(float(Descriptors.MolLogP(m)))
        except Exception:
            pass
        try:
            sas.append(float(sascorer.calculateScore(m)))
        except Exception:
            pass

    scaf_novelty = sum(1 for sc in gen_scafs if sc not in train_scaffolds) / max(1, len(gen_scafs))

    prop_kl = {
        "mw": round(kl_1d(np.array(mws), train_props["mw"]), 4) if mws else None,
        "logp": round(kl_1d(np.array(logps), train_props["logp"]), 4) if logps else None,
        "qed": round(kl_1d(np.array(qeds), train_props["qed"]), 4) if qeds else None,
    }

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
        "n_unique_scaffolds": len(gen_scafs),
        "validity": round(validity, 4),
        "uniqueness": round(uniqueness, 4),
        "novelty_vs_train": round(novelty_vs_train, 4),
        "novelty_vs_val_test": round(novelty_vs_valtest, 4),
        "scaffold_novelty": round(scaf_novelty, 4),
        "internal_diversity": round(intdiv, 4),
        "mean_qed": round(float(np.mean(qeds)), 4) if qeds else None,
        "mean_sa": round(float(np.mean(sas)), 4) if sas else None,
        "frac_5_to_60_heavy_atoms": round(ha_frac, 4),
        "property_kl_vs_train": prop_kl,
        "fcd": "not computed",
    }


def summarize_metrics(runs: List[Dict]) -> Dict:
    keys = [
        "validity", "uniqueness", "novelty_vs_train", "novelty_vs_val_test",
        "scaffold_novelty", "internal_diversity", "mean_qed", "mean_sa",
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
    out["property_kl_vs_train"] = {}
    for pk in ("mw", "logp", "qed"):
        vals = np.array([r["property_kl_vs_train"][pk] for r in runs if r["property_kl_vs_train"][pk] is not None], dtype=np.float64)
        out["property_kl_vs_train"][pk] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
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
    print(f"MOL-X Anti-Collapse SELFIES GRU VAE v3 (latent={LATENT_DIM}, free-bits={FREE_BITS_PER_DIM}/dim)")
    print(f"Device: {DEVICE} | Epochs: {EPOCHS} | Beta: 0 -> {KL_BETA_MAX} over {KL_WARMUP_EPOCHS} ep | Word dropout: {WORD_DROPOUT}")
    print("=" * 70)

    split_rep = json.loads(SPLIT_REPORT.read_text(encoding="utf-8"))
    assert split_rep["leakage_check"]["passed"] is True

    df = pd.read_csv(GEN_CSV)
    train_df = df[df["split"] == "train"]
    train_smiles = train_df["smiles"].tolist()
    val_smiles = df[df["split"] == "val"]["smiles"].tolist()
    test_smiles = df[df["split"] == "test"]["smiles"].tolist()

    train_canon = set(train_smiles)
    valtest_canon = set(val_smiles) | set(test_smiles)
    train_scaffolds = set(train_df["scaffold"].dropna().tolist())
    vt_scafs = set(df[df["split"].isin(["val", "test"])]["scaffold"].dropna().tolist())
    assert len(train_scaffolds & vt_scafs) == 0

    # Precompute train property arrays for property-KL
    tr_mw, tr_lp, tr_qed = [], [], []
    for s in train_smiles:
        m = Chem.MolFromSmiles(s)
        if m:
            tr_mw.append(float(Descriptors.MolWt(m)))
            tr_lp.append(float(Descriptors.MolLogP(m)))
            tr_qed.append(float(QED.qed(m)))
    train_props = {"mw": np.array(tr_mw), "logp": np.array(tr_lp), "qed": np.array(tr_qed)}

    # Encode train SMILES
    train_tokens: List[List[str]] = []
    all_toks: List[str] = []
    skipped_len = 0
    for s in train_smiles:
        try:
            toks = list(sf.split_selfies(sf.encoder(s)))
            if len(toks) > MAX_TOKENS:
                skipped_len += 1
                continue
            train_tokens.append(toks)
            all_toks.extend(toks)
        except Exception:
            continue

    vocab = SelfiesVocab(all_toks)
    encoded_train = [vocab.encode(t) for t in train_tokens]
    print(f"Encoded {len(encoded_train)} train molecules (skipped >{MAX_TOKENS}: {skipped_len}) | vocab={vocab.size}")

    vae_runs, vae_train_logs, latent_checks, interp_checks = [], [], [], []
    temp_table_seed0 = {}

    for sd in SEEDS:
        print(f"\n[VAE v3] Training seed {sd}...")
        model, log = train_vae_seed(sd, encoded_train, vocab)
        vae_train_logs.append(log)

        if sd == 0:
            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab_itos": vocab.itos,
                "config": {
                    "vocab_size": vocab.size,
                    "emb_dim": EMB_DIM,
                    "hidden_dim": HIDDEN_DIM,
                    "latent_dim": LATENT_DIM,
                    "pad_id": vocab.pad_id,
                    "unk_id": vocab.unk_id,
                    "bos_id": vocab.bos_id,
                    "eos_id": vocab.eos_id,
                },
            }, CKPT_SEED0)
            print(f"  Saved seed-0 checkpoint: {CKPT_SEED0}")

        lc = latent_usage_check(model, encoded_train, vocab, seed=sd)
        latent_checks.append({"seed": sd, **lc})
        print(
            f"  [Latent check seed {sd}] raw_kl={log['final_raw_kl_unweighted']:.4f}, "
            f"acc_enc={lc['token_acc_encoded_mu']:.4f}, acc_prior={lc['token_acc_prior_z']:.4f}, "
            f"gap={lc['acc_gap_encoded_minus_prior']:.4f}",
            flush=True,
        )

        # Seed-0 gate (Option B last tuning attempt)
        if sd == 0:
            v3a_kl = 2.3571
            v3a_gap = 0.0283
            print(
                f"  [Compare vs v3a seed 0] raw_kl: {log['final_raw_kl_unweighted']:.4f} vs {v3a_kl:.4f} | "
                f"gap: {lc['acc_gap_encoded_minus_prior']:.4f} vs {v3a_gap:.4f}",
                flush=True,
            )
            if lc["acc_gap_encoded_minus_prior"] < 0.03:
                early_stop_payload = {
                    "stopped_after_seed": 0,
                    "reason": f"z-vs-prior acc gap {lc['acc_gap_encoded_minus_prior']:.4f} < 0.03 threshold",
                    "hyperparams": {
                        "KL_BETA_MAX": KL_BETA_MAX,
                        "FREE_BITS_PER_DIM": FREE_BITS_PER_DIM,
                        "WORD_DROPOUT": WORD_DROPOUT,
                        "EPOCHS": EPOCHS,
                        "LATENT_DIM": LATENT_DIM,
                    },
                    "seed0_log": log,
                    "seed0_latent_check": lc,
                    "comparison_vs_v3a": {
                        "v3a_raw_kl": v3a_kl,
                        "v3b_raw_kl": log["final_raw_kl_unweighted"],
                        "v3a_gap": v3a_gap,
                        "v3b_gap": lc["acc_gap_encoded_minus_prior"],
                    },
                    "collapse_fixed": False,
                }
                (OUT_DIR / "v3_seed0_early_stop.json").write_text(
                    json.dumps(early_stop_payload, indent=2), encoding="utf-8"
                )
                print(
                    f"\n[EARLY STOP] Seed 0 gap ({lc['acc_gap_encoded_minus_prior']:.4f}) < 0.03. "
                    f"Saved v3_seed0_early_stop.json and stopping as instructed.",
                    flush=True,
                )
                return

        ic = latent_interpolation_check(model, encoded_train, vocab, seed=sd, n_pairs=INTERP_PAIRS)
        interp_checks.append({"seed": sd, **ic})
        print(f"  [Interp 20 pairs seed {sd}] overall_val={ic['overall_validity']:.4f}, changing_paths={ic['pairs_with_changing_molecules']}/{INTERP_PAIRS}")

        print(f"  Sampling {N_GENERATE} molecules at T=1.0...")
        set_seed(sd + 500)
        id_seqs = model.sample(N_GENERATE, vocab.bos_id, vocab.eos_id, temperature=1.0)
        gen_smiles = []
        for ids in id_seqs:
            try:
                smi = sf.decoder(vocab.decode_ids(ids))
                gen_smiles.append(smi if smi else "")
            except Exception:
                gen_smiles.append("")

        save_generated_csv(OUT_DIR / f"generated_v3_seed{sd}.csv", gen_smiles)
        metrics = evaluate_generated(gen_smiles, train_canon, valtest_canon, train_scaffolds, train_props, seed=sd)
        vae_runs.append(metrics)
        print(
            f"  [VAE v3 seed {sd}] val={metrics['validity']:.4f} uniq={metrics['uniqueness']:.4f} "
            f"nov_tr={metrics['novelty_vs_train']:.4f} scaf_nov={metrics['scaffold_novelty']:.4f} "
            f"intdiv={metrics['internal_diversity']:.4f} QED={metrics['mean_qed']} SA={metrics['mean_sa']} "
            f"KL(MW/LP/QED)={metrics['property_kl_vs_train']}"
        )

        if sd == 0:
            print("  [Seed 0 Temperature Sweep: T = 0.8, 1.0, 1.2]")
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
                tm = evaluate_generated(t_smi, train_canon, valtest_canon, train_scaffolds, train_props, seed=sd)
                temp_table_seed0[f"T={temp}"] = tm

    # Baselines
    print("\n[Baseline A] STONED-style random SELFIES mutation (seeds 0-2)...")
    stoned_runs = []
    for sd in SEEDS:
        mut_smi = stoned_mutate_selfies(train_tokens, vocab, N_GENERATE, seed=sd)
        stoned_runs.append(evaluate_generated(mut_smi, train_canon, valtest_canon, train_scaffolds, train_props, seed=sd))

    print("[Baseline B] Train-set subsample (reference only)...")
    ref_smi = random.Random(42).choices(train_smiles, k=N_GENERATE)
    ref_metrics = evaluate_generated(ref_smi, train_canon, valtest_canon, train_scaffolds, train_props, seed=42)
    ref_metrics["label"] = "reference only"
    ref_metrics["sampling"] = f"random.choices with replacement (train_size={len(train_smiles)}, n={N_GENERATE})"

    # Collapse decision rule: KL > 0.5 and z-vs-prior gap > 0.05 (mean across seeds)
    mean_raw_kl = float(np.mean([l["final_raw_kl_unweighted"] for l in vae_train_logs]))
    mean_gap = float(np.mean([c["acc_gap_encoded_minus_prior"] for c in latent_checks]))
    collapse_fixed = bool(mean_raw_kl > 0.5 and mean_gap > 0.05)

    payload = {
        "model": "SELFIES token-level GRU VAE v3 (anti-collapse)",
        "architecture": {
            "vocab_size": vocab.size,
            "emb_dim": EMB_DIM,
            "hidden_dim": HIDDEN_DIM,
            "latent_dim": LATENT_DIM,
            "max_tokens": MAX_TOKENS,
            "free_bits_per_dim": FREE_BITS_PER_DIM,
            "kl_beta_max": KL_BETA_MAX,
            "kl_warmup_epochs": KL_WARMUP_EPOCHS,
            "decoder_word_dropout": WORD_DROPOUT,
        },
        "training": {
            "dataset": "backend/app/data/processed_v2/generator_smiles.csv (train split only)",
            "n_train_used": len(encoded_train),
            "skipped_over_max_tokens": skipped_len,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "device": str(DEVICE),
            "seeds": SEEDS,
            "per_seed_logs": vae_train_logs,
        },
        "collapse_diagnostic": {
            "mean_final_raw_kl_unweighted": round(mean_raw_kl, 4),
            "mean_z_vs_prior_acc_gap": round(mean_gap, 4),
            "criterion": "raw_kl > 0.5 AND z_vs_prior_acc_gap > 0.05",
            "collapse_fixed": collapse_fixed,
            "latent_usage_per_seed": latent_checks,
        },
        "interpolation_20_pairs_per_seed": interp_checks,
        "results": {
            "selfies_gru_vae_v3": {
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
    print(f"\n[COLLAPSE CHECK] mean_raw_kl={mean_raw_kl:.4f}, mean_z_vs_prior_gap={mean_gap:.4f} -> collapse_fixed={collapse_fixed}")
    print(f"Saved: {OUT_JSON} (total runtime: {payload['total_runtime_seconds']}s)")


if __name__ == "__main__":
    main()
