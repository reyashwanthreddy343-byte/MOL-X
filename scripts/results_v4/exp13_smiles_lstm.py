"""
T7b / EXP-13: Character-Level SMILES-LSTM Baseline.
2-layer LSTM, hidden=256, trained on canonical SMILES of generator_smiles.csv
(train split only), 30 epochs, seeds 0-2, CPU (8 threads).
Samples 10,000 molecules per seed and computes validity, uniqueness, novelty vs train,
scaffold novelty, IntDiv (n=500), QED, SA, FCD (same train reference via fcd_torch),
Brenk clean, and SNN (mean max Tanimoto to train, n=2000).

Writes strictly to scripts/results_v4/exp13_smiles_lstm.json.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from fcd_torch import FCD

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(8)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import compute_standard_metrics as csm  # noqa: E402

V2_GEN = ROOT / "backend" / "app" / "data" / "processed_v2" / "generator_smiles.csv"
OUT_DIR = ROOT / "scripts" / "results_v4"
SEEDS = [0, 1, 2]
EPOCHS = 30
BATCH_SIZE = 128
HIDDEN = 256
LAYERS = 2
N_SAMPLE = 10000
MAX_LEN = 120
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class SmilesLSTM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        h, hidden = self.lstm(self.emb(x), hidden)
        return self.fc(h), hidden


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_df = pd.read_csv(V2_GEN)
    train_smiles = [s for s in gen_df[gen_df["split"] == "train"]["smiles"].tolist() if isinstance(s, str) and len(s) <= MAX_LEN]
    train_set = set(train_smiles)
    train_scafs = {MurckoScaffold.MurckoScaffoldSmiles(smi) for smi in train_smiles if Chem.MolFromSmiles(smi)}

    # Build character vocabulary
    chars = sorted({c for s in train_smiles for c in s})
    itos = ["<PAD>", "<BOS>", "<EOS>"] + chars
    stoi = {c: i for i, c in enumerate(itos)}
    vocab_size = len(itos)
    print(f"EXP-13 SMILES-LSTM: train={len(train_smiles)}, vocab={vocab_size}", flush=True)

    # Encode sequences
    encoded = []
    for s in train_smiles:
        seq = [1] + [stoi[c] for c in s] + [2]
        encoded.append(seq)

    # Precompute Brenk catalog & train FPs for SNN & FCD
    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)
    train_fps = [MORGAN_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in train_smiles[:2000] if Chem.MolFromSmiles(s)]
    fcd_calc = FCD(device="cpu", n_jobs=4)
    # SA scorer
    try:
        from rdkit.Chem import RDConfig
        sys.path.append(str(Path(RDConfig.RDContribDir) / "SA_Score"))
        import sascorer
    except Exception:
        sascorer = None

    per_seed = []
    for seed in SEEDS:
        ts = time.time()
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = SmilesLSTM(vocab_size, emb_dim=128, hidden_dim=HIDDEN, num_layers=LAYERS)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        crit = nn.CrossEntropyLoss(ignore_index=0)

        # Pad dataset matrix
        max_seq = max(len(x) for x in encoded)
        mat = np.zeros((len(encoded), max_seq), dtype=np.int64)
        for i, seq in enumerate(encoded):
            mat[i, :len(seq)] = seq

        for ep in range(EPOCHS):
            model.train()
            perm = np.random.permutation(len(mat))
            tot_loss = 0.0
            nb = 0
            for start in range(0, len(mat), BATCH_SIZE):
                batch = torch.from_numpy(mat[perm[start:start + BATCH_SIZE]])
                inp, tgt = batch[:, :-1], batch[:, 1:]
                opt.zero_grad()
                logits, _ = model(inp)
                loss = crit(logits.reshape(-1, vocab_size), tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_loss += float(loss.item())
                nb += 1
            if (ep + 1) in (1, 10, 20, 30):
                print(f"  [seed {seed}] ep {ep+1}/{EPOCHS} loss={tot_loss/max(1,nb):.4f} ({time.time()-ts:.1f}s)", flush=True)

        # Sample 10,000 SMILES in batches of 500
        model.eval()
        raw_gen: List[str] = []
        with torch.no_grad():
            for _ in range(N_SAMPLE // 500):
                cur = torch.full((500, 1), 1, dtype=torch.long)
                hidden = None
                finished = np.zeros(500, dtype=bool)
                out_chars = [[] for _ in range(500)]
                for _t in range(MAX_LEN + 2):
                    logits, hidden = model(cur, hidden)
                    probs = torch.softmax(logits[:, -1, :], dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                    nxt_np = nxt.squeeze(1).numpy()
                    for b in range(500):
                        if finished[b]:
                            continue
                        tok = int(nxt_np[b])
                        if tok in (0, 2):
                            finished[b] = True
                        elif tok > 2:
                            out_chars[b].append(itos[tok])
                    cur = nxt
                    if finished.all():
                        break
                raw_gen.extend("".join(cs) for cs in out_chars)

        valid_smi = []
        for s in raw_gen:
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None and m.GetNumHeavyAtoms() > 0:
                valid_smi.append(Chem.MolToSmiles(m, canonical=True))
        uniq_smi = list(dict.fromkeys(valid_smi))
        validity = len(valid_smi) / len(raw_gen)
        uniqueness = len(uniq_smi) / max(1, len(valid_smi))
        novel = [s for s in uniq_smi if s not in train_set]
        novelty = len(novel) / max(1, len(uniq_smi))
        gen_mols = [Chem.MolFromSmiles(s) for s in uniq_smi]
        gen_mols = [m for m in gen_mols if m is not None]
        scafs = {MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in gen_mols}
        scaf_nov = len([sc for sc in scafs if sc not in train_scafs]) / max(1, len(scafs))
        qeds = [QED.qed(m) for m in gen_mols]
        sas = [sascorer.calculateScore(m) for m in gen_mols] if sascorer else []
        brenk_clean = sum(1 for m in gen_mols if not brenk_cat.HasMatch(m)) / max(1, len(gen_mols))

        # IntDiv (n=500)
        sub_fps = [MORGAN_GEN.GetFingerprint(m) for m in gen_mols[:500]]
        sims = []
        for i in range(len(sub_fps)):
            for j in range(i + 1, len(sub_fps)):
                sims.append(DataStructs.TanimotoSimilarity(sub_fps[i], sub_fps[j]))
        intdiv = 1.0 - float(np.mean(sims)) if sims else 0.0

        # SNN (n=2000)
        snn_vals = []
        for m in gen_mols[:2000]:
            fp = MORGAN_GEN.GetFingerprint(m)
            snn_vals.append(max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)))
        snn = float(np.mean(snn_vals)) if snn_vals else 0.0

        # FCD against full train reference
        try:
            fcd_val = float(fcd_calc(train_smiles, uniq_smi[:5000]))
        except Exception:
            fcd_val = None

        rec = {
            "seed": seed,
            "train_seconds": round(time.time() - ts, 1),
            "n_generated": len(raw_gen),
            "n_valid": len(valid_smi),
            "n_unique": len(uniq_smi),
            "validity": round(validity, 4),
            "uniqueness": round(uniqueness, 4),
            "novelty_vs_train": round(novelty, 4),
            "scaffold_novelty": round(scaf_nov, 4),
            "internal_diversity": round(intdiv, 4),
            "mean_qed": round(float(np.mean(qeds)), 4),
            "mean_sa": round(float(np.mean(sas)), 4) if sas else None,
            "brenk_clean": round(brenk_clean, 4),
            "snn_to_train": round(snn, 4),
            "fcd": round(fcd_val, 4) if fcd_val is not None else None,
        }
        print(f"  [seed {seed}] DONE: val={rec['validity']} uniq={rec['uniqueness']} fcd={rec['fcd']} brenk={rec['brenk_clean']} qed={rec['mean_qed']}", flush=True)
        per_seed.append(rec)

    keys = ["validity", "uniqueness", "novelty_vs_train", "scaffold_novelty", "internal_diversity", "mean_qed", "mean_sa", "brenk_clean", "snn_to_train", "fcd"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in per_seed if r[k] is not None]
        if vals:
            summary[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0}

    payload = {
        "experiment": "EXP-13_smiles_lstm_baseline",
        "architecture": f"Char-level {LAYERS}-layer LSTM, emb=128, hidden={HIDDEN}, epochs={EPOCHS}",
        "seeds": SEEDS,
        "n_sample_per_seed": N_SAMPLE,
        "fcd_reference": "backend/app/data/processed_v2/generator_smiles.csv (train split; same as results_v2/standard_metrics.json)",
        "summary_mean_std": summary,
        "per_seed": per_seed,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp13_smiles_lstm.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved exp13_smiles_lstm.json ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
