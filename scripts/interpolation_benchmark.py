"""
scripts/interpolation_benchmark.py
==================================
Latent space interpolation benchmark using the TRAINED SELFIES GRU VAE v3
checkpoint (scripts/results_v2/vae_v3_seed0.pt).

Fails loudly if the checkpoint is missing (never falls back to random weights).
Saves results to scripts/results_v2/interpolation_v3.json.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import selfies as sf
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_vae_v3 as v3  # noqa: E402

CKPT_PATH = ROOT / "scripts" / "results_v2" / "vae_v3_seed0.pt"
DATA_CSV = ROOT / "backend" / "app" / "data" / "processed_v2" / "generator_smiles.csv"
OUT_JSON = ROOT / "scripts" / "results_v2" / "interpolation_v3.json"


def main() -> None:
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Missing trained checkpoint: {CKPT_PATH}. Run scripts/train_vae_v3.py first.")

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    cfg = ckpt["config"]
    vocab = v3.SelfiesVocab([])
    vocab.itos = ckpt["vocab_itos"]
    vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    vocab.pad_id = cfg["pad_id"]
    vocab.unk_id = cfg["unk_id"]
    vocab.bos_id = cfg["bos_id"]
    vocab.eos_id = cfg["eos_id"]
    vocab.size = cfg["vocab_size"]

    model = v3.SelfiesGRUVAE(
        cfg["vocab_size"], cfg["emb_dim"], cfg["hidden_dim"], cfg["latent_dim"],
        cfg["pad_id"], cfg["unk_id"], cfg["bos_id"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    df = pd.read_csv(DATA_CSV)
    train_smiles = df[df["split"] == "train"]["smiles"].tolist()
    enc = []
    for s in train_smiles:
        toks = list(sf.split_selfies(sf.encoder(s)))
        if len(toks) <= v3.MAX_TOKENS:
            enc.append(vocab.encode(toks))

    n_pairs = 20
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    rng = random.Random(42)
    chosen = rng.sample(enc, n_pairs * 2)

    alpha_buckets = {a: {"valid": 0, "total": 0, "mw": [], "logp": [], "qed": [], "uniq": set()} for a in alphas}
    changing = 0

    with torch.no_grad():
        for i in range(n_pairs):
            sa, sb = chosen[2 * i], chosen[2 * i + 1]
            mu_a, _ = model.encode(torch.tensor([sa]), torch.tensor([len(sa)]))
            mu_b, _ = model.encode(torch.tensor([sb]), torch.tensor([len(sb)]))
            path = []
            for a in alphas:
                z = (1.0 - a) * mu_a + a * mu_b
                ids = model.decode_from_z(z, vocab.bos_id, vocab.eos_id, greedy=True)[0]
                smi = sf.decoder(vocab.decode_ids(ids))
                m = Chem.MolFromSmiles(smi) if smi else None
                b = alpha_buckets[a]
                b["total"] += 1
                if m is not None and m.GetNumAtoms() > 0:
                    c = Chem.MolToSmiles(m, canonical=True)
                    b["valid"] += 1
                    b["uniq"].add(c)
                    b["mw"].append(float(Descriptors.MolWt(m)))
                    b["logp"].append(float(Descriptors.MolLogP(m)))
                    b["qed"].append(float(QED.qed(m)))
                    path.append(c)
                else:
                    path.append("")
            if len({x for x in path if x}) > 1:
                changing += 1

    rows = []
    tot_v = tot_n = 0
    for a in alphas:
        b = alpha_buckets[a]
        tot_v += b["valid"]
        tot_n += b["total"]
        rows.append({
            "alpha": a,
            "validity": round(b["valid"] / max(1, b["total"]), 4),
            "unique_smiles": len(b["uniq"]),
            "mean_mw": round(float(np.mean(b["mw"])), 2) if b["mw"] else None,
            "mean_logp": round(float(np.mean(b["logp"])), 4) if b["logp"] else None,
            "mean_qed": round(float(np.mean(b["qed"])), 4) if b["qed"] else None,
        })

    payload = {
        "checkpoint": str(CKPT_PATH.relative_to(ROOT).as_posix()),
        "n_pairs": n_pairs,
        "decoding": "greedy",
        "overall_validity": round(tot_v / max(1, tot_n), 4),
        "pairs_with_changing_molecules": changing,
        "by_alpha": rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"overall_validity={payload['overall_validity']:.4f}, changing_paths={changing}/{n_pairs}")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
