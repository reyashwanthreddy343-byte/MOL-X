"""
T7a / EXP-12: Controlled 2x2 VAE Ablation (Free Bits {0.0, 0.15} x Word Dropout {0.0, 0.5}).
KL warmup 0 -> 0.1 over 15 epochs, 30 epochs total, latent_dim=64 (identical to train_vae_v3.py).
Does NOT modify train_vae_v3.py or scripts/results_v2/.
Reuses existing v3 final (0.15, 0.5) from scripts/results_v2/{generator_v3,standard_metrics}.json.
Trains the 3 new cells with seeds 0-1, samples 10,000 molecules per seed, and computes
validity, uniqueness, novelty, scaffold novelty, IntDiv, QED, SA, FCD (same train ref),
Brenk clean, SNN, raw KL, and z-vs-prior token-accuracy gap.

Writes strictly to scripts/results_v4/exp12_vae_2x2.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from fcd_torch import FCD
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(8)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_vae_v3 as tv3  # noqa: E402

OUT_DIR = ROOT / "scripts" / "results_v4"
V2_DIR = ROOT / "scripts" / "results_v2"
SEEDS = [0, 1]
N_SAMPLE = 10000
CELLS = [
    ("fb0.0_wd0.0", 0.0, 0.0),
    ("fb0.0_wd0.5", 0.0, 0.5),
    ("fb0.15_wd0.0", 0.15, 0.0),
]
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def eval_generated(raw_smiles: List[str], train_smiles: List[str], train_set: set, train_scafs: set, brenk_cat, train_fps, fcd_calc) -> Dict:
    valid = []
    for s in raw_smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None and m.GetNumHeavyAtoms() > 0:
            valid.append(Chem.MolToSmiles(m, canonical=True))
    uniq = list(dict.fromkeys(valid))
    mols = [Chem.MolFromSmiles(s) for s in uniq]
    mols = [m for m in mols if m is not None]
    scafs = set()
    n_scaf_failed = 0
    for m in mols:
        try:
            scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            n_scaf_failed += 1
            try:
                flat = Chem.MolFromSmiles(Chem.MolToSmiles(m, isomericSmiles=False))
                if flat is not None:
                    scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=flat))
            except Exception:
                pass
    qeds = [QED.qed(m) for m in mols]
    sas = [tv3.sascorer.calculateScore(m) for m in mols]
    brenk_clean = sum(1 for m in mols if not brenk_cat.HasMatch(m)) / max(1, len(mols))

    sub_fps = [MORGAN_GEN.GetFingerprint(m) for m in mols[:500]]
    sims = [DataStructs.TanimotoSimilarity(sub_fps[i], sub_fps[j]) for i in range(len(sub_fps)) for j in range(i + 1, len(sub_fps))]
    intdiv = 1.0 - float(np.mean(sims)) if sims else 0.0

    snn_vals = [max(DataStructs.BulkTanimotoSimilarity(MORGAN_GEN.GetFingerprint(m), train_fps)) for m in mols[:2000]]
    snn = float(np.mean(snn_vals)) if snn_vals else 0.0

    try:
        fcd_val = float(fcd_calc(train_smiles, uniq[:5000]))
    except Exception:
        fcd_val = None

    return {
        "validity": round(len(valid) / max(1, len(raw_smiles)), 4),
        "uniqueness": round(len(uniq) / max(1, len(valid)), 4),
        "novelty_vs_train": round(sum(1 for s in uniq if s not in train_set) / max(1, len(uniq)), 4),
        "yield_valid_unique_novel": round(sum(1 for s in uniq if s not in train_set) / max(1, len(raw_smiles)), 4),
        "scaffold_novelty": round(sum(1 for sc in scafs if sc not in train_scafs) / max(1, len(scafs)), 4),
        "n_murcko_stereo_fallback": int(n_scaf_failed),
        "internal_diversity": round(intdiv, 4),
        "mean_qed": round(float(np.mean(qeds)), 4),
        "mean_sa": round(float(np.mean(sas)), 4),
        "brenk_clean": round(brenk_clean, 4),
        "snn_to_train": round(snn, 4),
        "fcd": round(fcd_val, 4) if fcd_val is not None else None,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Load dataset using train_vae_v3 conventions
    gen_df = pd.read_csv(tv3.GEN_CSV)
    train_smiles = gen_df[gen_df["split"] == "train"]["smiles"].tolist()
    train_set = set(train_smiles)
    train_scafs = {MurckoScaffold.MurckoScaffoldSmiles(smi) for smi in train_smiles if Chem.MolFromSmiles(smi)}

    # Encode SELFIES token sequences
    import selfies as sf
    tokenized = []
    all_toks = []
    for s in train_smiles:
        try:
            enc = sf.encoder(s)
            if enc:
                toks = list(sf.split_selfies(enc))
                if len(toks) <= tv3.MAX_TOKENS - 2:
                    tokenized.append(toks)
                    all_toks.extend(toks)
        except Exception:
            pass
    vocab = tv3.SelfiesVocab(all_toks)
    seqs = [vocab.encode(t) for t in tokenized]
    print(f"EXP-12: train_used={len(seqs)}/{len(train_smiles)}, vocab={vocab.size}", flush=True)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)
    train_fps = [MORGAN_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in train_smiles[:2000] if Chem.MolFromSmiles(s)]
    fcd_calc = FCD(device="cpu", n_jobs=4)

    cells_out = {}

    # Assert & import existing v3 final (fb=0.15, wd=0.5)
    g3 = json.loads((V2_DIR / "generator_v3.json").read_text(encoding="utf-8"))
    sm2 = json.loads((V2_DIR / "standard_metrics.json").read_text(encoding="utf-8"))
    v3_tr = g3["training"]
    assert int(v3_tr["epochs"]) == 30 and int(g3["architecture"]["latent_dim"]) == 64
    v3_s = g3["results"]["selfies_gru_vae_v3"]["summary_mean_std"]
    v3_sm = sm2["models"]["vae_v3_final"]["summary_mean_std"]
    cells_out["fb0.15_wd0.5_reused_v3_final"] = {
        "free_bits": 0.15, "word_dropout": 0.5, "seeds": [0, 1, 2], "reused": True,
        "summary_mean_std": {
            "raw_kl": {"mean": g3["collapse_diagnostic"]["mean_final_raw_kl_unweighted"], "std": None},
            "acc_gap": {"mean": g3["collapse_diagnostic"]["mean_z_vs_prior_acc_gap"], "std": None},
            "validity": {"mean": v3_s["validity"]["mean"], "std": v3_s["validity"]["std"]},
            "uniqueness": {"mean": v3_s["uniqueness"]["mean"], "std": v3_s["uniqueness"]["std"]},
            "novelty_vs_train": {"mean": v3_s["novelty_vs_train"]["mean"], "std": v3_s["novelty_vs_train"]["std"]},
            "scaffold_novelty": {"mean": v3_s["scaffold_novelty"]["mean"], "std": v3_s["scaffold_novelty"]["std"]},
            "internal_diversity": {"mean": v3_s["internal_diversity"]["mean"], "std": v3_s["internal_diversity"]["std"]},
            "mean_qed": {"mean": v3_s["mean_qed"]["mean"], "std": v3_s["mean_qed"]["std"]},
            "mean_sa": {"mean": v3_s["mean_sa"]["mean"], "std": v3_s["mean_sa"]["std"]},
            "brenk_clean": {"mean": v3_sm["pass_rates"]["brenk_clean"]["mean"], "std": v3_sm["pass_rates"]["brenk_clean"]["std"]},
            "snn_to_train": {"mean": v3_sm["snn_mean_max_tanimoto_to_train"]["mean"], "std": v3_sm["snn_mean_max_tanimoto_to_train"]["std"]},
            "fcd": {"mean": v3_sm["fcd"]["mean"], "std": v3_sm["fcd"]["std"]},
        },
    }

    # Train 3 new cells (seeds 0-1) using CLI-overridden globals in memory (file untouched!)
    for cname, fb, wd in CELLS:
        print(f"\n=== EXP-12 Cell {cname} (free_bits={fb}, word_dropout={wd}) ===", flush=True)
        tv3.FREE_BITS_PER_DIM = fb
        tv3.WORD_DROPOUT = wd
        per_seed = []
        for seed in SEEDS:
            ts = time.time()
            model, log = tv3.train_vae_seed(seed, seqs, vocab)
            raw_kl = log["history"][-1].get("raw_kl_unweighted", log["history"][-1].get("kl_raw", 0.0))
            lat_chk = tv3.latent_usage_check(model, seqs, vocab, seed)
            import selfies as sf
            gen_smi = []
            model.eval()
            with torch.no_grad():
                id_seqs = model.sample(N_SAMPLE, vocab.bos_id, vocab.eos_id, temperature=1.0)
                for ids in id_seqs:
                    sf_str = vocab.decode_ids(ids)
                    try:
                        s = sf.decoder(sf_str)
                        if s:
                            gen_smi.append(s)
                    except Exception:
                        pass
            ev = eval_generated(gen_smi, train_smiles, train_set, train_scafs, brenk_cat, train_fps, fcd_calc)
            ev.update({
                "seed": seed,
                "train_seconds": round(time.time() - ts, 1),
                "raw_kl": round(float(raw_kl), 4),
                "acc_gap": round(float(lat_chk["acc_gap_encoded_minus_prior"]), 4),
                "token_acc_encoded_mu": round(float(lat_chk["token_acc_encoded_mu"]), 4),
                "token_acc_prior_z": round(float(lat_chk["token_acc_prior_z"]), 4),
            })
            print(f"  [{cname} | seed {seed}] KL={ev['raw_kl']} gap={ev['acc_gap']} fcd={ev['fcd']} brenk={ev['brenk_clean']} ({ev['train_seconds']}s)", flush=True)
            per_seed.append(ev)

        mkeys = ["raw_kl", "acc_gap", "validity", "uniqueness", "novelty_vs_train", "scaffold_novelty", "internal_diversity", "mean_qed", "mean_sa", "brenk_clean", "snn_to_train", "fcd"]
        summ = {}
        for k in mkeys:
            vals = [r[k] for r in per_seed if r.get(k) is not None]
            if vals:
                summ[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0}
        cells_out[cname] = {"free_bits": fb, "word_dropout": wd, "seeds": SEEDS, "reused": False, "per_seed": per_seed, "summary_mean_std": summ}

        # Checkpoint after each cell
        partial = {"experiment": "EXP-12_vae_2x2_ablation", "status": "running", "cells": cells_out, "elapsed_seconds": round(time.time() - t0, 2)}
        (OUT_DIR / "exp12_vae_2x2.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")

    payload = {
        "experiment": "EXP-12_vae_2x2_ablation",
        "status": "completed",
        "fixed_hyperparams": {"kl_beta_max": 0.1, "kl_warmup_epochs": 15, "epochs": 30, "latent_dim": 64},
        "fcd_reference": "backend/app/data/processed_v2/generator_smiles.csv (train split; same as results_v2/standard_metrics.json)",
        "cells": cells_out,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp12_vae_2x2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nEXP-12 complete ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
