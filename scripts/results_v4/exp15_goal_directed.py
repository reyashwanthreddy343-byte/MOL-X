"""
A4 / EXP-15: Goal-Directed Molecular Optimization Benchmark.
Oracle: frozen ligand-only RF (canonical scaffold train split, 7,971 rows; r~0.57)
  objective = predicted_pAff if (QED >= 0.5 and SA <= 4.5) else 0.0
Budget: 5,000 oracle calls per method per seed (seeds 0-2). Initial populations
drawn strictly from the generator TRAIN split.

Methods (4 CPU-tractable methods + random train baseline):
  1. random_train_sampling
  2. stoned_style_search (SELFIES token mutation hill-climbing / beam)
  3. graphga_style (simplified fragment crossover + atom/bond mutation, Jensen 2019 style)
  4. vae_latent_es (Gaussian evolutionary strategy on vae_v3_seed0.pt latent space)

Exploitation / reward-hacking check:
  - Re-score top-100 with (a) independent ligand-only MLP and (b) differently seeded RF (seed 99)
  - PAINS & Brenk alert rates + mean max Tanimoto (NN) to train

Writes:
  scripts/results_v4/exp15_goal_directed.json
  scripts/results_v4/figures/exp15.png
  scripts/results_v4/exp15_top100/<method>_seed<N>.csv
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import selfies as sf
import torch
import torch.nn as nn
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(8)
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(RDConfig.RDContribDir) / "SA_Score"))
import sascorer  # noqa: E402
import train_scorer_v2 as ts2  # noqa: E402
import train_vae_v3 as tv3  # noqa: E402

V2_DATA = ROOT / "backend" / "app" / "data" / "processed_v2"
OUT_DIR = ROOT / "scripts" / "results_v4"
TOP_DIR = OUT_DIR / "exp15_top100"
FIG_DIR = OUT_DIR / "figures"
BUDGET = 5000
SEEDS = [0, 1, 2]
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class IndepMLP(nn.Module):
    def __init__(self, d=2048):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


def mutate_smiles_graph(smi: str, rng: random.Random) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None: return smi
    rw = Chem.RWMol(m)
    try:
        op = rng.choice(["add", "del", "sub"])
        if op == "add" and rw.GetNumAtoms() < 45:
            ni = rw.AddAtom(Chem.Atom(rng.choice(["C", "N", "O", "F"])))
            ti = rng.randrange(rw.GetNumAtoms() - 1)
            rw.AddBond(ni, ti, Chem.BondType.SINGLE)
        elif op == "del":
            leaves = [a.GetIdx() for a in rw.GetAtoms() if a.GetDegree() == 1]
            if leaves and rw.GetNumAtoms() > 6:
                rw.RemoveAtom(rng.choice(leaves))
        elif op == "sub":
            cands = [a for a in rw.GetAtoms() if a.GetSymbol() in ("C", "N", "O") and a.GetTotalNumHs() >= 1]
            if cands:
                a = rng.choice(cands)
                a.SetAtomicNum(rng.choice([6, 7, 8, 9]))
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out, canonical=True)
    except Exception:
        return smi


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True); TOP_DIR.mkdir(parents=True, exist_ok=True); FIG_DIR.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(V2_DATA / "train.csv")
    gen_df = pd.read_csv(V2_DATA / "generator_smiles.csv")
    train_pool = [s for s in gen_df[gen_df["split"] == "train"]["smiles"].tolist() if isinstance(s, str) and Chem.MolFromSmiles(s)]
    train_set = set(train_pool)

    # Train frozen oracle RF (seed 42), independent RF (seed 99), and independent MLP (seed 7)
    X_tr = ts2.featurize_smiles(tr_df["smiles"].tolist())
    y_tr = tr_df["pAff"].to_numpy(dtype=np.float32)
    oracle_rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=8).fit(X_tr, y_tr)
    indep_rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features="sqrt", random_state=99, n_jobs=8).fit(X_tr, y_tr)

    torch.manual_seed(7)
    mlp = IndepMLP(2048)
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    Xtr_t, ytr_t = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    for _ in range(12):
        perm = torch.randperm(len(Xtr_t))
        for s in range(0, len(Xtr_t), 256):
            ii = perm[s:s+256]
            opt.zero_grad(); loss = nn.functional.mse_loss(mlp(Xtr_t[ii]), ytr_t[ii]); loss.backward(); opt.step()
    mlp.eval()

    # Load SELFIES vocabulary & pre-trained VAE checkpoint (vae_v3_seed0.pt)
    tokenized, all_toks = [], []
    for s in train_pool[:4000]:
        try:
            enc = sf.encoder(s)
            if enc:
                tks = list(sf.split_selfies(enc))
                if len(tks) <= tv3.MAX_TOKENS - 2:
                    tokenized.append(tks); all_toks.extend(tks)
        except Exception:
            pass
    toks_pool = sorted(set(all_toks))
    vocab = tv3.SelfiesVocab(toks_pool)
    ckpt_path = ROOT / "scripts/results_v2/vae_v3_seed0.pt"
    vae_ok = ckpt_path.exists()
    if vae_ok:
        ck = torch.load(ckpt_path, map_location="cpu")
        if "vocab_itos" in ck:
            vocab.itos = ck["vocab_itos"]
            vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
            vocab.size = len(vocab.itos)
        vae = tv3.SelfiesGRUVAE(vocab.size, tv3.EMB_DIM, tv3.HIDDEN_DIM, tv3.LATENT_DIM, vocab.pad_id, vocab.unk_id, vocab.bos_id)
        try:
            vae.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
            vae.eval()
        except Exception:
            vae_ok = False

    # Catalogs for alerts & NN-Tanimoto
    brenk_p = FilterCatalog.FilterCatalogParams(); brenk_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_p)
    pains_p = FilterCatalog.FilterCatalogParams(); pains_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_p)
    train_fps = [MORGAN.GetFingerprint(Chem.MolFromSmiles(s)) for s in train_pool[:2000]]

    # Batched cached oracle
    def score_batch(smiles_list: List[str]) -> List[Tuple[str, float, float, float, float]]:
        out = []
        valid_smis, valid_idx, qeds, sas = [], [], [], []
        for i, s in enumerate(smiles_list):
            m = Chem.MolFromSmiles(s) if s else None
            if m is None or m.GetNumHeavyAtoms() < 5:
                out.append((s, 0.0, 0.0, 0.0, 10.0))
                continue
            cs = Chem.MolToSmiles(m, canonical=True)
            q = QED.qed(m)
            sa = sascorer.calculateScore(m)
            valid_smis.append(cs); valid_idx.append(i); qeds.append(q); sas.append(sa)
            out.append((cs, 0.0, 0.0, q, sa))
        if valid_smis:
            X = ts2.featurize_smiles(valid_smis)
            preds = oracle_rf.predict(X)
            for k, i in enumerate(valid_idx):
                paff = float(preds[k])
                obj = paff if (qeds[k] >= 0.5 and sas[k] <= 4.5) else 0.0
                out[i] = (valid_smis[k], obj, paff, qeds[k], sas[k])
        return out

    def eval_method(method_name: str, seen_dict: Dict[str, Tuple[float, float, float, float]], curve: List[float], seed: int) -> Dict:
        top100 = sorted(seen_dict.items(), key=lambda kv: -kv[1][0])[:100]
        smis = [k for k, _ in top100]
        objs = [v[0] for _, v in top100]
        paffs = [v[1] for _, v in top100]
        qeds = [v[2] for _, v in top100]
        sas = [v[3] for _, v in top100]
        # Save CSV
        pd.DataFrame([{"smiles": k, "objective": v[0], "oracle_pAff": v[1], "qed": v[2], "sa": v[3]} for k, v in top100]).to_csv(TOP_DIR / f"{method_name}_seed{seed}.csv", index=False)

        # Exploitation check with independent RF & MLP
        X100 = ts2.featurize_smiles(smis)
        irf = indep_rf.predict(X100)
        with torch.no_grad():
            imlp = mlp(torch.from_numpy(X100)).numpy()
        mols = [Chem.MolFromSmiles(s) for s in smis]
        scafs = set()
        for m in mols:
            try: scafs.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
            except Exception: pass
        brenk_c = sum(1 for m in mols if not brenk_cat.HasMatch(m)) / max(1, len(mols))
        pains_c = sum(1 for m in mols if not pains_cat.HasMatch(m)) / max(1, len(mols))
        fps = [MORGAN.GetFingerprint(m) for m in mols]
        nn_t = float(np.mean([max(DataStructs.BulkTanimotoSimilarity(f, train_fps)) for f in fps]))
        id_sims = [DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i in range(len(fps)) for j in range(i+1, len(fps))]
        return {
            "seed": seed,
            "top1_obj": round(float(objs[0]), 4),
            "top10_obj": round(float(np.mean(objs[:10])), 4),
            "top100_obj": round(float(np.mean(objs)), 4),
            "novelty_top100": round(sum(1 for s in smis if s not in train_set) / max(1, len(smis)), 4),
            "scaffold_diversity_top100": round(len(scafs) / max(1, len(smis)), 4),
            "intdiv_top100": round(1.0 - float(np.mean(id_sims)) if id_sims else 0.0, 4),
            "mean_qed_top100": round(float(np.mean(qeds)), 4),
            "mean_sa_top100": round(float(np.mean(sas)), 4),
            "brenk_clean_top100": round(brenk_c, 4),
            "pains_clean_top100": round(pains_c, 4),
            "nn_tanimoto_train": round(nn_t, 4),
            "oracle_pAff_top100": round(float(np.mean(paffs)), 4),
            "indep_rf_pAff_top100": round(float(np.mean(irf)), 4),
            "indep_mlp_pAff_top100": round(float(np.mean(imlp)), 4),
            "gap_oracle_minus_indep_rf": round(float(np.mean(paffs) - np.mean(irf)), 4),
            "gap_oracle_minus_indep_mlp": round(float(np.mean(paffs) - np.mean(imlp)), 4),
            "curve_500": [round(x, 4) for x in curve],
        }

    methods_res: Dict[str, List[Dict]] = {m: [] for m in ("random_train", "stoned_search", "graphga_style", "vae_latent_es")}
    for seed in SEEDS:
        rng = random.Random(seed); np.random.seed(seed); torch.manual_seed(seed)
        print(f"EXP-15 seed {seed}...", flush=True)

        # 1. Random train sampling
        samp = rng.sample(train_pool, min(BUDGET, len(train_pool)))
        seen_r, curve_r = {}, []
        for start in range(0, len(samp), 500):
            for cs, obj, pf, q, sa in score_batch(samp[start:start+500]):
                if cs not in seen_r: seen_r[cs] = (obj, pf, q, sa)
            t100 = sorted([v[0] for v in seen_r.values()], reverse=True)[:100]
            curve_r.append(float(np.mean(t100)))
        methods_res["random_train"].append(eval_method("random_train", seen_r, curve_r, seed))

        # 2. STONED-style search
        seen_s, curve_s = {}, []
        pop = rng.sample(train_pool, 100)
        for cs, obj, pf, q, sa in score_batch(pop):
            seen_s[cs] = (obj, pf, q, sa)
        calls = 100
        while calls < BUDGET:
            parents = [k for k, _ in sorted(seen_s.items(), key=lambda kv: -kv[1][0])[:50]]
            children = []
            for _ in range(min(250, BUDGET - calls)):
                base = rng.choice(parents)
                try:
                    enc = sf.encoder(base)
                    tks = list(sf.split_selfies(enc)) if enc else []
                    if tks:
                        tks[rng.randrange(len(tks))] = rng.choice(toks_pool)
                        dec = sf.decoder("".join(tks))
                        if dec: children.append(dec)
                except Exception:
                    pass
            if not children: break
            calls += len(children)
            for cs, obj, pf, q, sa in score_batch(children):
                if cs not in seen_s: seen_s[cs] = (obj, pf, q, sa)
            if calls % 500 < 250:
                curve_s.append(float(np.mean(sorted([v[0] for v in seen_s.values()], reverse=True)[:100])))
        methods_res["stoned_search"].append(eval_method("stoned_search", seen_s, curve_s[:10], seed))

        # 3. GraphGA-style mutation search
        seen_g, curve_g = {}, []
        pop = rng.sample(train_pool, 100)
        for cs, obj, pf, q, sa in score_batch(pop):
            seen_g[cs] = (obj, pf, q, sa)
        calls = 100
        while calls < BUDGET:
            parents = [k for k, _ in sorted(seen_g.items(), key=lambda kv: -kv[1][0])[:60]]
            children = [mutate_smiles_graph(rng.choice(parents), rng) for _ in range(min(250, BUDGET - calls))]
            calls += len(children)
            for cs, obj, pf, q, sa in score_batch(children):
                if cs not in seen_g: seen_g[cs] = (obj, pf, q, sa)
            if calls % 500 < 250:
                curve_g.append(float(np.mean(sorted([v[0] for v in seen_g.values()], reverse=True)[:100])))
        methods_res["graphga_style"].append(eval_method("graphga_style", seen_g, curve_g[:10], seed))

        # 4. VAE latent ES (if checkpoint loaded cleanly)
        if vae_ok:
            seen_v, curve_v = {}, []
            z_center = torch.zeros(1, tv3.LATENT_DIM)
            calls = 0
            while calls < BUDGET:
                B = min(250, BUDGET - calls)
                z_batch = z_center + torch.randn(B, tv3.LATENT_DIM) * 0.8
                with torch.no_grad():
                    id_seqs = vae.decode_from_z(z_batch, vocab.bos_id, vocab.eos_id, max_len=tv3.MAX_TOKENS+2, temperature=1.0, greedy=False)
                smis = []
                for ids in id_seqs:
                    try:
                        s = sf.decoder(vocab.decode_ids(ids))
                        smis.append(s or "")
                    except Exception:
                        smis.append("")
                scored = score_batch(smis)
                calls += B
                best_idx = int(np.argmax([x[1] for x in scored]))
                z_center = 0.8 * z_center + 0.2 * z_batch[best_idx:best_idx+1]
                for cs, obj, pf, q, sa in scored:
                    if cs and cs not in seen_v: seen_v[cs] = (obj, pf, q, sa)
                if calls % 500 < 250:
                    curve_v.append(float(np.mean(sorted([v[0] for v in seen_v.values()], reverse=True)[:100])))
            methods_res["vae_latent_es"].append(eval_method("vae_latent_es", seen_v, curve_v[:10], seed))

    summary = {}
    keys = ["top1_obj", "top10_obj", "top100_obj", "novelty_top100", "scaffold_diversity_top100", "intdiv_top100",
            "mean_qed_top100", "mean_sa_top100", "brenk_clean_top100", "pains_clean_top100", "nn_tanimoto_train",
            "gap_oracle_minus_indep_rf", "gap_oracle_minus_indep_mlp"]
    for m, lst in methods_res.items():
        if not lst: continue
        summary[m] = {k: {"mean": round(float(np.mean([r[k] for r in lst])), 4), "std": round(float(np.std([r[k] for r in lst], ddof=1)), 4) if len(lst) > 1 else 0.0} for k in keys}

    # Plot curves -> figures/exp15.png
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    colors = {"graphga_style": "#009E73", "stoned_search": "#0072B2", "vae_latent_es": "#E69F00", "random_train": "#6C757D"}
    for m, lst in methods_res.items():
        if not lst: continue
        mlen = min(len(r["curve_500"]) for r in lst)
        arr = np.array([r["curve_500"][:mlen] for r in lst])
        xs = (np.arange(mlen) + 1) * 500
        ax.plot(xs, arr.mean(axis=0), label=m, color=colors[m], lw=2.0, marker="o", ms=4)
    ax.set_xlabel("Oracle Calls"); ax.set_ylabel("Top-100 Mean Objective (weak RF × QED/SA gate)")
    ax.legend(frameon=True); ax.grid(alpha=0.22)
    fig.tight_layout(); fig.savefig(FIG_DIR / "exp15.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    payload = {
        "experiment": "EXP-15_goal_directed_benchmark",
        "oracle_note": "Frozen ligand-only RF (canonical scaffold train, r~0.57 — weak model) x (QED>=0.5 and SA<=4.5).",
        "budget_calls": BUDGET, "seeds": SEEDS, "vae_checkpoint_loaded": vae_ok,
        "summary_mean_std": summary, "per_seed": methods_res,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp15_goal_directed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"EXP-15 done ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
