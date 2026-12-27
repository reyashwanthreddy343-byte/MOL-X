"""
A2 / EXP-16: Matched SELFIES-LSTM Control.
Identical architecture, hyperparameters, epochs, sampling, and seeds (0-2) as
EXP-13 (SMILES-LSTM), trained on SELFIES tokens of the same train split.
Reports valid-only metrics AND per-sample yield (fraction of 10,000 draws that
are valid AND unique AND novel vs train), plus FCD on valid-only against the
identical generator_smiles.csv train reference.

Writes strictly to scripts/results_v4/exp16_selfies_lstm.json.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import selfies as sf
import torch
import torch.nn as nn
from fcd_torch import FCD
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(8)
sys.path.insert(0, str(Path(RDConfig.RDContribDir) / "SA_Score"))
import sascorer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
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


class SelfiesLSTM(nn.Module):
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
    train_smiles = [s for s in gen_df[gen_df["split"] == "train"]["smiles"].tolist() if isinstance(s, str)]
    train_set = set(train_smiles)
    train_scafs = set()
    for smi in train_smiles:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            try:
                train_scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
            except Exception:
                pass

    # Tokenize train SMILES -> SELFIES tokens
    tok_seqs = []
    all_toks = set()
    for s in train_smiles:
        try:
            enc = sf.encoder(s)
            if enc:
                tks = list(sf.split_selfies(enc))
                if 1 <= len(tks) <= MAX_LEN:
                    tok_seqs.append(tks)
                    all_toks.update(tks)
        except Exception:
            pass
    itos = ["<PAD>", "<BOS>", "<EOS>"] + sorted(all_toks)
    stoi = {t: i for i, t in enumerate(itos)}
    vocab_size = len(itos)
    encoded = [[1] + [stoi[t] for t in seq] + [2] for seq in tok_seqs]
    print(f"EXP-16 SELFIES-LSTM: train={len(encoded)}, vocab={vocab_size}", flush=True)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)
    train_fps = [MORGAN_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in train_smiles[:2000] if Chem.MolFromSmiles(s)]
    fcd_calc = FCD(device="cpu", n_jobs=4)

    max_seq = max(len(x) for x in encoded)
    mat = np.zeros((len(encoded), max_seq), dtype=np.int64)
    for i, seq in enumerate(encoded):
        mat[i, :len(seq)] = seq

    per_seed = []
    for seed in SEEDS:
        ts = time.time()
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = SelfiesLSTM(vocab_size, emb_dim=128, hidden_dim=HIDDEN, num_layers=LAYERS)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        crit = nn.CrossEntropyLoss(ignore_index=0)

        for ep in range(EPOCHS):
            model.train()
            perm = np.random.permutation(len(mat))
            tot_loss, nb = 0.0, 0
            for start in range(0, len(mat), BATCH_SIZE):
                batch = torch.from_numpy(mat[perm[start:start + BATCH_SIZE]])
                inp, tgt = batch[:, :-1], batch[:, 1:]
                opt.zero_grad()
                logits, _ = model(inp)
                loss = crit(logits.reshape(-1, vocab_size), tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_loss += float(loss.item()); nb += 1
            if (ep + 1) in (1, 10, 20, 30):
                print(f"  [seed {seed}] ep {ep+1}/{EPOCHS} loss={tot_loss/max(1,nb):.4f} ({time.time()-ts:.1f}s)", flush=True)

        # Sample 10,000 SELFIES strings in batches of 500
        model.eval()
        raw_smiles: List[str] = []
        with torch.no_grad():
            for _ in range(N_SAMPLE // 500):
                cur = torch.full((500, 1), 1, dtype=torch.long)
                hidden = None
                finished = np.zeros(500, dtype=bool)
                out_toks = [[] for _ in range(500)]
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
                            out_toks[b].append(itos[tok])
                    cur = nxt
                    if finished.all():
                        break
                for tks in out_toks:
                    try:
                        s = sf.decoder("".join(tks))
                        raw_smiles.append(s or "")
                    except Exception:
                        raw_smiles.append("")

        valid = []
        for s in raw_smiles:
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None and m.GetNumHeavyAtoms() > 0:
                valid.append(Chem.MolToSmiles(m, canonical=True))
        uniq = list(dict.fromkeys(valid))
        novel = [s for s in uniq if s not in train_set]
        mols = [Chem.MolFromSmiles(s) for s in uniq]
        mols = [m for m in mols if m is not None]
        scafs = set()
        n_scaf_fb = 0
        for m in mols:
            try:
                scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
            except Exception:
                n_scaf_fb += 1
                try:
                    fl = Chem.MolFromSmiles(Chem.MolToSmiles(m, isomericSmiles=False))
                    if fl is not None:
                        scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=fl))
                except Exception:
                    pass
        qeds = [QED.qed(m) for m in mols]
        sas = [sascorer.calculateScore(m) for m in mols]
        brenk_clean = sum(1 for m in mols if not brenk_cat.HasMatch(m)) / max(1, len(mols))
        sub_fps = [MORGAN_GEN.GetFingerprint(m) for m in mols[:500]]
        sims = [DataStructs.TanimotoSimilarity(sub_fps[i], sub_fps[j]) for i in range(len(sub_fps)) for j in range(i + 1, len(sub_fps))]
        intdiv = 1.0 - float(np.mean(sims)) if sims else 0.0
        snn = float(np.mean([max(DataStructs.BulkTanimotoSimilarity(MORGAN_GEN.GetFingerprint(m), train_fps)) for m in mols[:2000]]))
        try:
            fcd_val = float(fcd_calc(train_smiles, uniq[:5000]))
        except Exception:
            fcd_val = None

        rec = {
            "seed": seed, "train_seconds": round(time.time() - ts, 1),
            "n_generated": len(raw_smiles), "n_valid": len(valid), "n_unique": len(uniq), "n_novel": len(novel),
            "validity": round(len(valid) / max(1, len(raw_smiles)), 4),
            "uniqueness": round(len(uniq) / max(1, len(valid)), 4),
            "novelty_vs_train": round(len(novel) / max(1, len(uniq)), 4),
            "yield_valid_unique_novel": round(len(novel) / max(1, len(raw_smiles)), 4),
            "scaffold_novelty": round(len([sc for sc in scafs if sc not in train_scafs]) / max(1, len(scafs)), 4),
            "n_murcko_stereo_fallback": int(n_scaf_fb),
            "internal_diversity": round(intdiv, 4),
            "mean_qed": round(float(np.mean(qeds)), 4),
            "mean_sa": round(float(np.mean(sas)), 4),
            "brenk_clean": round(brenk_clean, 4),
            "snn_to_train": round(snn, 4),
            "fcd": round(fcd_val, 4) if fcd_val is not None else None,
        }
        print(f"  [seed {seed}] DONE: val={rec['validity']} yield={rec['yield_valid_unique_novel']} fcd={rec['fcd']} brenk={rec['brenk_clean']}", flush=True)
        per_seed.append(rec)

    keys = ["validity", "uniqueness", "novelty_vs_train", "yield_valid_unique_novel", "scaffold_novelty", "internal_diversity", "mean_qed", "mean_sa", "brenk_clean", "snn_to_train", "fcd"]
    summ = {k: {"mean": round(float(np.mean([r[k] for r in per_seed if r[k] is not None])), 4),
                "std": round(float(np.std([r[k] for r in per_seed if r[k] is not None], ddof=1)), 4)}
            for k in keys if any(r[k] is not None for r in per_seed)}

    payload = {
        "experiment": "EXP-16_selfies_lstm_matched_control",
        "architecture": f"SELFIES-token {LAYERS}-layer LSTM, emb=128, hidden={HIDDEN}, epochs={EPOCHS}",
        "seeds": SEEDS, "n_sample_per_seed": N_SAMPLE,
        "fcd_reference": "backend/app/data/processed_v2/generator_smiles.csv (train split; same as EXP-13 and results_v2/standard_metrics.json)",
        "summary_mean_std": summ, "per_seed": per_seed, "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp16_selfies_lstm.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved exp16_selfies_lstm.json ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
