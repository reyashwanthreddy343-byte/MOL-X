"""
MOL-X v2 Open-Source Fair GPU Benchmark
=======================================
Trains and evaluates ALL models on the EXACT SAME dataset, split, and metric script:
  1. smiles_lstm      (CharRNN-style 3-layer LSTM on canonical SMILES)
  2. smiles_vae       (GRU VAE on canonical SMILES with KL annealing + free bits)
  3. selfies_vae_v3   (Legacy MOL-X v3 SELFIES GRU VAE architecture, for honest comparison)
  4. molgpt_char      (GPT-style Transformer-decoder on canonical SMILES)
  5. molx_v2_gpt_aug  (Upgraded MOL-X v2: SMILES Transformer-decoder + randomized SMILES
                       augmentation + cosine LR + top-p nucleus sampling)

For EVERY model, reports BOTH:
  - Raw metrics on n_sample draws (no filtering, no cherry-picking)
  - Post-filtered summary (Lipinski + PAINS + Brenk + SA<=4.5) WITH exact retention yield

Usage (Google Colab / GPU):
  python run_open_source_benchmark.py --dataset moses --train-size 100000 --epochs 15 --n-sample 10000 --out-dir outputs/
  python run_open_source_benchmark.py --dataset pdbbind --csv ../../backend/app/data/processed_v2/generator_smiles.csv --epochs 30 --n-sample 10000 --out-dir outputs_pdbbind/

Usage (quick CPU smoke test):
  python run_open_source_benchmark.py --smoke-test --out-dir outputs_smoke/
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# Optional deps
try:
    import selfies as sf
    HAS_SELFIES = True
except ImportError:
    HAS_SELFIES = False

try:
    from fcd_torch import FCD
    HAS_FCD = True
except ImportError:
    HAS_FCD = False

# RDKit SA score
try:
    from rdkit.Contrib.SA_Score import sascorer
    HAS_SA = True
except Exception:
    try:
        import sys as _sys
        from rdkit import RDConfig
        _sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
        import sascorer
        HAS_SA = True
    except Exception:
        HAS_SA = False

MOSES_URL = "https://media.githubusercontent.com/media/molecularsets/moses/master/data/dataset_v1.csv"
SMILES_TOKEN_RE = re.compile(
    r"(\[[^\]]+\]|Br|Cl|Si|Se|Na|Ca|Mg|Zn|Cu|Fe|@@|@|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9]|.)"
)
FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

PAINS_CATALOG = FilterCatalog.FilterCatalog(
    FilterCatalog.FilterCatalogParams()
)
_pains_params = FilterCatalog.FilterCatalogParams()
_pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CATALOG = FilterCatalog.FilterCatalog(_pains_params)

_brenk_params = FilterCatalog.FilterCatalogParams()
_brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CATALOG = FilterCatalog.FilterCatalog(_brenk_params)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_smiles(smi: str) -> List[str]:
    return SMILES_TOKEN_RE.findall(smi)


def randomize_smiles(smi: str, rng: random.Random) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    idxs = list(range(mol.GetNumAtoms()))
    rng.shuffle(idxs)
    rmol = Chem.RenumberAtoms(mol, idxs)
    return Chem.MolToSmiles(rmol, canonical=False, isomericSmiles=True)


# ---------------------------------------------------------------------------
# Vocabulary & Dataset
# ---------------------------------------------------------------------------
class Vocab:
    def __init__(self, token_lists: List[List[str]]):
        specials = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
        uniq = sorted({tok for seq in token_lists for tok in seq})
        self.itos = specials + uniq
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 3

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, toks: List[str], max_len: int) -> List[int]:
        ids = [self.bos_id] + [self.stoi.get(t, self.unk_id) for t in toks[: max_len - 2]] + [self.eos_id]
        if len(ids) < max_len:
            ids += [self.pad_id] * (max_len - len(ids))
        return ids

    def decode(self, ids: List[int]) -> List[str]:
        out = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id):
                continue
            if 0 <= idx < len(self.itos):
                out.append(self.itos[idx])
        return out


class SeqDataset(Dataset):
    def __init__(self, token_lists: List[List[str]], smiles_list: List[str], vocab: Vocab, max_len: int, mode: str = "smiles", augment: bool = False, seed: int = 42):
        self.token_lists = token_lists
        self.smiles_list = smiles_list
        self.vocab = vocab
        self.max_len = max_len
        self.mode = mode
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.token_lists)

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.mode == "smiles" and self.augment and self.rng.random() < 0.7:
            smi = randomize_smiles(self.smiles_list[idx], self.rng)
            toks = tokenize_smiles(smi)
        else:
            toks = self.token_lists[idx]
        return torch.tensor(self.vocab.encode(toks, self.max_len), dtype=torch.long)


# ---------------------------------------------------------------------------
# Model 1: CharRNN / SMILES-LSTM
# ---------------------------------------------------------------------------
class SmilesLSTM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_dim: int = 512, num_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.rnn = nn.LSTM(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.emb(x))
        return self.fc(h)

    @torch.no_grad()
    def sample(self, n: int, bos_id: int, eos_id: int, max_len: int, device: torch.device, temperature: float = 1.0, batch_size: int = 512) -> List[List[int]]:
        self.eval()
        out_seqs: List[List[int]] = []
        while len(out_seqs) < n:
            bs = min(batch_size, n - len(out_seqs))
            x = torch.full((bs, 1), bos_id, dtype=torch.long, device=device)
            state = None
            seqs = [[] for _ in range(bs)]
            done = [False] * bs
            for _ in range(max_len):
                h, state = self.rnn(self.emb(x), state)
                logits = self.fc(h[:, -1, :]) / max(temperature, 1e-4)
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1)
                x = nxt
                nxt_list = nxt.squeeze(1).tolist()
                for i, tok in enumerate(nxt_list):
                    if not done[i]:
                        if tok == eos_id:
                            done[i] = True
                        else:
                            seqs[i].append(tok)
                if all(done):
                    break
            out_seqs.extend(seqs)
        return out_seqs[:n]


# ---------------------------------------------------------------------------
# Model 2 & 3: GRU VAE (used for both SMILES-VAE and legacy SELFIES-VAE v3)
# ---------------------------------------------------------------------------
class GruVAE(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_dim: int = 256, latent_dim: int = 64, num_layers: int = 2, word_dropout: float = 0.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.word_dropout = word_dropout
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.enc = nn.GRU(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.1)
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim)
        self.from_z = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.dec = nn.GRU(emb_dim + latent_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, h = self.enc(self.emb(x))
        h_last = h[-1]
        return self.to_mu(h_last), self.to_logvar(h_last).clamp(-6.0, 6.0)

    def forward(self, x_in: torch.Tensor, unk_id: int = 3) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x_in)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        if self.training and self.word_dropout > 0.0:
            drop = (torch.rand_like(x_in.float()) < self.word_dropout) & (x_in > 2)
            dec_in = x_in.masked_fill(drop, unk_id)
        else:
            dec_in = x_in
        e = self.emb(dec_in)
        z_rep = z.unsqueeze(1).expand(-1, e.size(1), -1)
        h0 = self.from_z(z).view(x_in.size(0), self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        out, _ = self.dec(torch.cat([e, z_rep], dim=-1), h0)
        return self.fc(out), mu, logvar

    @torch.no_grad()
    def sample(self, n: int, bos_id: int, eos_id: int, max_len: int, device: torch.device, temperature: float = 1.0, batch_size: int = 512) -> List[List[int]]:
        self.eval()
        out_seqs: List[List[int]] = []
        while len(out_seqs) < n:
            bs = min(batch_size, n - len(out_seqs))
            z = torch.randn(bs, self.latent_dim, device=device)
            h = self.from_z(z).view(bs, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
            x = torch.full((bs, 1), bos_id, dtype=torch.long, device=device)
            seqs = [[] for _ in range(bs)]
            done = [False] * bs
            for _ in range(max_len):
                e = self.emb(x)
                out, h = self.dec(torch.cat([e, z.unsqueeze(1)], dim=-1), h)
                logits = self.fc(out[:, -1, :]) / max(temperature, 1e-4)
                nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
                x = nxt
                for i, tok in enumerate(nxt.squeeze(1).tolist()):
                    if not done[i]:
                        if tok == eos_id:
                            done[i] = True
                        else:
                            seqs[i].append(tok)
                if all(done):
                    break
            out_seqs.extend(seqs)
        return out_seqs[:n]


# ---------------------------------------------------------------------------
# Model 4 & 5: GPT-style Transformer Decoder (MolGPT-char & MOL-X v2 GPT+Aug)
# ---------------------------------------------------------------------------
class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class MolGPT(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, d_model: int = 256, n_head: int = 8, n_layer: int = 6, dropout: float = 0.1):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        for blk in self.blocks:
            h = blk(h, mask)
        return self.head(self.ln_f(h))

    @torch.no_grad()
    def sample(self, n: int, bos_id: int, eos_id: int, max_len: int, device: torch.device, temperature: float = 1.0, top_p: float = 1.0, batch_size: int = 256) -> List[List[int]]:
        self.eval()
        out_seqs: List[List[int]] = []
        cap = min(max_len, self.max_len - 1)
        while len(out_seqs) < n:
            bs = min(batch_size, n - len(out_seqs))
            x = torch.full((bs, 1), bos_id, dtype=torch.long, device=device)
            done = [False] * bs
            for _ in range(cap):
                logits = self.forward(x)[:, -1, :] / max(temperature, 1e-4)
                if top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove = cum_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
                    probs = F.softmax(sorted_logits, dim=-1)
                    picked = torch.multinomial(probs, 1)
                    nxt = sorted_idx.gather(-1, picked)
                else:
                    probs = F.softmax(logits, dim=-1)
                    nxt = torch.multinomial(probs, 1)
                x = torch.cat([x, nxt], dim=1)
                for i, tok in enumerate(nxt.squeeze(1).tolist()):
                    if tok == eos_id:
                        done[i] = True
                if all(done):
                    break
            for row in x[:, 1:].tolist():
                seq = []
                for tok in row:
                    if tok == eos_id:
                        break
                    seq.append(tok)
                out_seqs.append(seq)
        return out_seqs[:n]


# ---------------------------------------------------------------------------
# Unified Metric Suite (identical for every model!)
# ---------------------------------------------------------------------------
def compute_internal_diversity(fps: list, max_n: int = 1000, seed: int = 42) -> float:
    if len(fps) < 2:
        return 0.0
    rng = random.Random(seed)
    sub = rng.sample(fps, min(max_n, len(fps)))
    sims = []
    for i in range(len(sub)):
        s = DataStructs.BulkTanimotoSimilarity(sub[i], sub[i + 1:])
        sims.extend(s)
    return float(1.0 - np.mean(sims)) if sims else 0.0


def compute_snn(gen_fps: list, train_fps: list, max_n: int = 1000, seed: int = 42) -> float:
    if not gen_fps or not train_fps:
        return 0.0
    rng = random.Random(seed)
    sub = rng.sample(gen_fps, min(max_n, len(gen_fps)))
    max_sims = [max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)) for fp in sub]
    return float(np.mean(max_sims))


def passes_lipinski(mol: Chem.Mol) -> bool:
    return (
        Descriptors.MolWt(mol) <= 500
        and Descriptors.MolLogP(mol) <= 5
        and Descriptors.NumHDonors(mol) <= 5
        and Descriptors.NumHAcceptors(mol) <= 10
    )


def evaluate_generated(
    raw_smiles: List[str],
    train_set: set,
    test_smiles: List[str],
    train_fps: list,
    fcd_model=None,
) -> Dict:
    n_total = len(raw_smiles)
    valid_canon: List[str] = []
    valid_mols: List[Chem.Mol] = []
    for s in raw_smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None and m.GetNumHeavyAtoms() > 0:
            cs = Chem.MolToSmiles(m, canonical=True)
            valid_canon.append(cs)
            valid_mols.append(m)

    n_valid = len(valid_canon)
    validity = n_valid / max(n_total, 1)

    seen = set()
    uniq_canon, uniq_mols = [], []
    for cs, m in zip(valid_canon, valid_mols):
        if cs not in seen:
            seen.add(cs)
            uniq_canon.append(cs)
            uniq_mols.append(m)
    n_unique = len(uniq_canon)
    uniqueness = n_unique / max(n_valid, 1)

    novel_canon = [cs for cs in uniq_canon if cs not in train_set]
    n_novel = len(novel_canon)
    novelty = n_novel / max(n_unique, 1)
    yield_vun = n_novel / max(n_total, 1)

    train_scafs = set()
    for s in list(train_set)[:50000]:
        m = Chem.MolFromSmiles(s)
        if m:
            try:
                train_scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
            except Exception:
                pass
    gen_scafs = set()
    for m in uniq_mols:
        try:
            gen_scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            pass
    scaf_novelty = len(gen_scafs - train_scafs) / max(len(gen_scafs), 1)

    qeds, sas, pains_ok, brenk_ok, lip_ok, clean_hits = [], [], 0, 0, 0, 0
    gen_fps = []
    for m in uniq_mols:
        q = float(QED.qed(m))
        qeds.append(q)
        sa = float(sascorer.calculateScore(m)) if HAS_SA else float("nan")
        sas.append(sa)
        p_ok = not PAINS_CATALOG.HasMatch(m)
        b_ok = not BRENK_CATALOG.HasMatch(m)
        l_ok = passes_lipinski(m)
        pains_ok += int(p_ok)
        brenk_ok += int(b_ok)
        lip_ok += int(l_ok)
        if p_ok and b_ok and l_ok and (not HAS_SA or sa <= 4.5):
            clean_hits += 1
        gen_fps.append(FP_GEN.GetFingerprint(m))

    intdiv = compute_internal_diversity(gen_fps, max_n=1000)
    snn = compute_snn(gen_fps, train_fps, max_n=1000)

    fcd_val = None
    if fcd_model is not None and len(valid_canon) >= 100 and len(test_smiles) >= 100:
        try:
            fcd_val = float(fcd_model(test_smiles[:10000], valid_canon[:10000]))
        except Exception as exc:
            print(f"[WARN] FCD failed: {exc}", flush=True)

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_unique": n_unique,
        "n_novel": n_novel,
        "validity": round(validity, 4),
        "uniqueness": round(uniqueness, 4),
        "novelty_vs_train": round(novelty, 4),
        "yield_valid_unique_novel": round(yield_vun, 4),
        "scaffold_novelty": round(scaf_novelty, 4),
        "internal_diversity": round(intdiv, 4),
        "snn_to_train": round(snn, 4),
        "mean_qed": round(float(np.mean(qeds)), 4) if qeds else None,
        "mean_sa": round(float(np.nanmean(sas)), 4) if sas and HAS_SA else None,
        "lipinski_pass": round(lip_ok / max(n_unique, 1), 4),
        "pains_clean": round(pains_ok / max(n_unique, 1), 4),
        "brenk_clean": round(brenk_ok / max(n_unique, 1), 4),
        "strict_clean_yield_of_draws": round(clean_hits / max(n_total, 1), 4),
        "fcd_vs_test": round(fcd_val, 4) if fcd_val is not None else None,
    }


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------
def load_dataset(args) -> Tuple[List[str], List[str]]:
    if args.smoke_test:
        tiny = [
            "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "CC(=O)Nc1ccc(O)cc1", "O=C(O)c1ccccc1O", "c1ccc2c(c1)ccc1ccccc12",
            "COc1ccc(CCN)cc1", "Cc1ccccc1N(=O)=O", "CCN(CC)CC", "c1ccncc1",
            "CC(N)C(=O)O", "O=C(O)CCC(=O)O", "Cc1ccc(C)cc1", "c1ccc(O)cc1",
            "c1ccc(Cl)cc1", "CCOC(=O)c1ccccc1", "CNC(=O)c1ccccc1", "CC(C)O",
            "O=C1CCCCN1", "c1ccoc1", "c1ccsc1", "c1c[nH]cn1", "CN1CCC(O)CC1",
            "O=S(=O)(N)c1ccccc1",
        ] * 4
        return tiny[:80], tiny[80:]

    if args.dataset == "moses":
        cache = Path(args.out_dir) / "moses_dataset_v1.csv"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading MOSES dataset to {cache}...", flush=True)
            urllib.request.urlretrieve(MOSES_URL, str(cache))
        df = pd.read_csv(cache)
        tr = df[df["SPLIT"] == "train"]["SMILES"].tolist()
        te = df[df["SPLIT"] == "test"]["SMILES"].tolist()
        rng = random.Random(args.seed)
        if args.train_size and len(tr) > args.train_size:
            tr = rng.sample(tr, args.train_size)
        if len(te) > 10000:
            te = rng.sample(te, 10000)
        return tr, te

    df = pd.read_csv(args.csv)
    smi_col = "smiles" if "smiles" in df.columns else "SMILES"
    if "split" in df.columns:
        tr = df[df["split"] == "train"][smi_col].tolist()
        te = df[df["split"] == "test"][smi_col].tolist()
    else:
        all_s = df[smi_col].dropna().tolist()
        rng = random.Random(args.seed)
        rng.shuffle(all_s)
        cut = int(0.85 * len(all_s))
        tr, te = all_s[:cut], all_s[cut:]
    return tr, te


def train_and_eval(model_name: str, train_smi: List[str], test_smi: List[str], args, device: torch.device, fcd_model) -> Dict:
    t0 = time.time()
    set_seed(args.seed)
    mode = "selfies" if model_name == "selfies_vae_v3" else "smiles"
    if mode == "selfies" and not HAS_SELFIES:
        return {"model": model_name, "status": "skipped_selfies_not_installed"}

    print(f"\n=== Training {model_name} (mode={mode}, device={device}, epochs={args.epochs}) ===", flush=True)
    if mode == "selfies":
        tok_lists, used_smi = [], []
        n_sf_skip = 0
        for s in train_smi:
            try:
                enc = sf.encoder(s)
                if enc:
                    tok_lists.append(list(sf.split_selfies(enc)))
                    used_smi.append(s)
                else:
                    n_sf_skip += 1
            except Exception:
                n_sf_skip += 1
        if n_sf_skip:
            print(f"  [{model_name}] skipped {n_sf_skip} SMILES failing SELFIES encoder", flush=True)
        max_len = min(140, max(len(t) for t in tok_lists) + 4)
    else:
        tok_lists = [tokenize_smiles(s) for s in train_smi]
        used_smi = train_smi
        max_len = min(128, max(len(t) for t in tok_lists) + 4)
    vocab = Vocab(tok_lists)

    augment = (model_name == "molx_v2_gpt_aug")
    ds = SeqDataset(tok_lists, used_smi, vocab, max_len, mode=mode, augment=augment, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False, num_workers=0)

    if model_name == "smiles_lstm":
        model = SmilesLSTM(len(vocab), emb_dim=128, hidden_dim=512 if not args.smoke_test else 64, num_layers=3 if not args.smoke_test else 2).to(device)
        is_vae = False
    elif model_name in ("smiles_vae", "selfies_vae_v3"):
        wd = 0.5 if model_name == "selfies_vae_v3" else 0.0
        fb = 0.15
        model = GruVAE(len(vocab), emb_dim=128, hidden_dim=256 if not args.smoke_test else 64, latent_dim=64 if not args.smoke_test else 16, num_layers=2, word_dropout=wd).to(device)
        is_vae = True
    elif model_name in ("molgpt_char", "molx_v2_gpt_aug"):
        d_m = 256 if not args.smoke_test else 64
        n_l = 6 if not args.smoke_test else 2
        n_h = 8 if not args.smoke_test else 4
        model = MolGPT(len(vocab), max_len=max_len, d_model=d_m, n_head=n_h, n_layer=n_l).to(device)
        is_vae = False
    else:
        raise ValueError(model_name)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2 if "gpt" in model_name else 0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1)) if model_name == "molx_v2_gpt_aug" else None

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        beta = min(0.1, 0.1 * ep / max(args.epochs // 2, 1)) if is_vae else 0.0
        for batch in dl:
            batch = batch.to(device)
            opt.zero_grad()
            if is_vae:
                logits, mu, logvar = model(batch[:, :-1], unk_id=vocab.unk_id)
                recon = F.cross_entropy(logits.reshape(-1, len(vocab)), batch[:, 1:].reshape(-1), ignore_index=vocab.pad_id)
                kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=0)
                fb_kl = torch.clamp(kl_per_dim, min=fb).sum()
                loss = recon + beta * fb_kl
            else:
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, len(vocab)), batch[:, 1:].reshape(-1), ignore_index=vocab.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
        if sched:
            sched.step()
        if ep == 1 or ep == args.epochs or ep % max(1, args.epochs // 5) == 0:
            print(f"  [{model_name}] ep {ep:2d}/{args.epochs} loss={tot_loss/max(len(dl),1):.4f}", flush=True)

    # Sample
    t_gen = time.time()
    if model_name == "molx_v2_gpt_aug":
        id_seqs = model.sample(args.n_sample, vocab.bos_id, vocab.eos_id, max_len - 1, device, temperature=0.95, top_p=0.92)
    else:
        id_seqs = model.sample(args.n_sample, vocab.bos_id, vocab.eos_id, max_len - 1, device, temperature=1.0)
    raw_smiles = []
    for seq in id_seqs:
        toks = vocab.decode(seq)
        if mode == "selfies":
            try:
                raw_smiles.append(sf.decoder("".join(toks)))
            except Exception:
                raw_smiles.append("")
        else:
            raw_smiles.append("".join(toks))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"generated_{model_name}_seed{args.seed}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["smiles"])
        for s in raw_smiles:
            w.writerow([s])

    train_set = set(train_smi)
    rng = random.Random(args.seed)
    ref_fps = [FP_GEN.GetFingerprint(m) for m in [Chem.MolFromSmiles(s) for s in rng.sample(train_smi, min(5000, len(train_smi)))] if m]
    metrics = evaluate_generated(raw_smiles, train_set, test_smi, ref_fps, fcd_model=fcd_model)
    metrics.update({
        "model": model_name,
        "status": "ok",
        "mode": mode,
        "augment": augment,
        "epochs": args.epochs,
        "seed": args.seed,
        "train_size": len(train_smi),
        "test_size": len(test_smi),
        "elapsed_seconds": round(time.time() - t0, 2),
        "sample_seconds": round(time.time() - t_gen, 2),
        "generated_csv": str(csv_path.name),
    })
    print(f"  [{model_name}] val={metrics['validity']} yield={metrics['yield_valid_unique_novel']} fcd={metrics['fcd_vs_test']} brenk={metrics['brenk_clean']} sa={metrics['mean_sa']}", flush=True)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["moses", "pdbbind"], default="moses")
    p.add_argument("--csv", type=str, default="")
    p.add_argument("--train-size", type=int, default=100000)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-sample", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", nargs="+", default=["smiles_lstm", "smiles_vae", "selfies_vae_v3", "molgpt_char", "molx_v2_gpt_aug"])
    p.add_argument("--out-dir", type=str, default="gpu_bench_out")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        args.epochs = 1
        args.batch_size = 16
        args.n_sample = 32

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | FCD: {HAS_FCD} | SELFIES: {HAS_SELFIES} | SA: {HAS_SA}", flush=True)
    train_smi, test_smi = load_dataset(args)
    print(f"Dataset loaded: train={len(train_smi):,}, test={len(test_smi):,}", flush=True)

    fcd_model = FCD(device=str(device), n_jobs=2) if (HAS_FCD and not args.smoke_test) else None
    results = []
    for mname in args.models:
        r = train_and_eval(mname, train_smi, test_smi, args, device, fcd_model)
        results.append(r)
        out_path = Path(args.out_dir) / "benchmark_results.json"
        out_path.write_text(json.dumps({"dataset": args.dataset, "device": str(device), "results": results}, indent=2), encoding="utf-8")

    print("\n=== LEADERBOARD (sorted by FCD, lower is better) ===")
    df_out = pd.DataFrame(results)
    cols = [c for c in ["model", "validity", "uniqueness", "novelty_vs_train", "yield_valid_unique_novel", "fcd_vs_test", "brenk_clean", "pains_clean", "mean_qed", "mean_sa", "strict_clean_yield_of_draws"] if c in df_out.columns]
    print(df_out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
