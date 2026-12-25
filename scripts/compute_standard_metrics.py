"""
scripts/compute_standard_metrics.py
===================================
PHASE B2: Standard physicochemical, medicinal-chemistry filter, similarity
(SNN), and weak-RF-predicted pAff metrics across:
  1. VAE v3 final (scripts/results_v2/generated_v3_seed{0,1,2}.csv)
  2. SELFIES-LM / v1_collapsed (scripts/results_v2/v1_collapsed/generated_seed{0,1,2}.csv)
  3. STONED-style mutation baseline (regenerated with seeds 0, 1, 2, n=10,000)
  4. Train reference (random.choices from train split, n=10,000, seed=42)

Saves scripts/results_v2/standard_metrics.json.
If matplotlib is installed (or --plots is passed), also saves 6 300-dpi figures
to docs/figures/.
FCD is written as "not computed" (fcd_torch not installed).
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import selfies as sf
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.ensemble import RandomForestRegressor

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "backend" / "app" / "data" / "processed_v2"
RES_DIR = ROOT / "scripts" / "results_v2"
OUT_JSON = RES_DIR / "standard_metrics.json"
FIG_DIR = ROOT / "docs" / "figures"

SEEDS = [0, 1, 2]
N_REF = 10_000
SNN_SAMPLE = 2000  # deterministic subsample of unique valid molecules for exact max-Tanimoto to all train


def build_filter_catalogs() -> Tuple[FilterCatalog.FilterCatalog, FilterCatalog.FilterCatalog]:
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_A)
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_B)
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_C)
    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return (
        FilterCatalog.FilterCatalog(pains_params),
        FilterCatalog.FilterCatalog(brenk_params),
    )


def stoned_mutate_selfies(train_smiles: List[str], n_samples: int, seed: int) -> List[str]:
    train_tokens: List[List[str]] = []
    vocab_set = set()
    for s in train_smiles:
        try:
            toks = list(sf.split_selfies(sf.encoder(s)))
            if len(toks) <= 100:
                train_tokens.append(toks)
                vocab_set.update(toks)
        except Exception:
            continue
    chem_tokens = sorted(vocab_set)
    rng = random.Random(seed + 1000)
    out: List[str] = []
    for _ in range(n_samples):
        base = list(rng.choice(train_tokens))
        for _ in range(rng.randint(1, 3)):
            op = rng.random()
            if op < 0.50 and base:
                base[rng.randrange(len(base))] = rng.choice(chem_tokens)
            elif op < 0.75:
                base.insert(rng.randrange(len(base) + 1), rng.choice(chem_tokens))
            elif len(base) > 2:
                base.pop(rng.randrange(len(base)))
        try:
            smi = sf.decoder("".join(base))
            out.append(smi if smi else "")
        except Exception:
            out.append("")
    return out


def compute_metrics_for_smiles(
    raw_smiles: List[str],
    train_fps: list,
    pains_cat: FilterCatalog.FilterCatalog,
    brenk_cat: FilterCatalog.FilterCatalog,
    rf_model: RandomForestRegressor,
    fp_gen,
    seed: int,
) -> Dict:
    valid_mols: List[Chem.Mol] = []
    seen = set()
    for s in raw_smiles:
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() == 0:
            continue
        c = Chem.MolToSmiles(m, canonical=True)
        if c not in seen:
            seen.add(c)
            valid_mols.append(m)

    n = len(valid_mols)
    lip_pass = veber_pass = pains_pass = brenk_pass = 0
    mws, logps, tpsas, hbds, hbas, rotbs = [], [], [], [], [], []
    fps_all = []

    for m in valid_mols:
        mw = float(Descriptors.MolWt(m))
        lp = float(Descriptors.MolLogP(m))
        tpsa = float(rdMolDescriptors.CalcTPSA(m))
        hbd = int(Descriptors.NumHDonors(m))
        hba = int(Descriptors.NumHAcceptors(m))
        rotb = int(Descriptors.NumRotatableBonds(m))

        mws.append(mw)
        logps.append(lp)
        tpsas.append(tpsa)
        hbds.append(hbd)
        hbas.append(hba)
        rotbs.append(rotb)

        if mw <= 500 and lp <= 5 and hbd <= 5 and hba <= 10:
            lip_pass += 1
        if tpsa <= 140 and rotb <= 10:
            veber_pass += 1
        if not pains_cat.HasMatch(m):
            pains_pass += 1
        if not brenk_cat.HasMatch(m):
            brenk_pass += 1

        fps_all.append(fp_gen.GetFingerprint(m))

    # SNN (mean max Tanimoto to train)
    rng = random.Random(seed)
    idx_snn = list(range(n)) if n <= SNN_SAMPLE else rng.sample(range(n), SNN_SAMPLE)
    max_sims = []
    for i in idx_snn:
        sims = DataStructs.BulkTanimotoSimilarity(fps_all[i], train_fps)
        max_sims.append(max(sims) if sims else 0.0)
    snn = float(np.mean(max_sims)) if max_sims else 0.0

    # Scorer-predicted pAff (weak ligand-only RF, test r=0.5669 +/- 0.0034)
    X_gen = np.array([fp_gen.GetFingerprintAsNumPy(m) for m in valid_mols], dtype=np.float32)
    pred_paff = rf_model.predict(X_gen) if len(X_gen) else np.array([])

    def ms(arr):
        a = np.array(arr, dtype=np.float64)
        return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4)}

    return {
        "n_unique_valid": n,
        "pass_rates": {
            "lipinski_ro5": round(lip_pass / max(1, n), 4),
            "veber": round(veber_pass / max(1, n), 4),
            "pains_abc_clean": round(pains_pass / max(1, n), 4),
            "brenk_clean": round(brenk_pass / max(1, n), 4),
        },
        "properties": {
            "mw": ms(mws),
            "logp": ms(logps),
            "tpsa": ms(tpsas),
            "hbd": ms(hbds),
            "hba": ms(hbas),
            "rotatable_bonds": ms(rotbs),
        },
        "snn_mean_max_tanimoto_to_train": round(snn, 4),
        "snn_sample_size": len(idx_snn),
        "predicted_pAff_weak_rf": {
            "label": "predicted by a weak ligand-only model, r=0.57",
            "mean": round(float(pred_paff.mean()), 4) if len(pred_paff) else None,
            "std": round(float(pred_paff.std(ddof=1)), 4) if len(pred_paff) > 1 else 0.0,
        },
        "fcd": "not computed",
    }


def aggregate_seeds(runs: List[Dict]) -> Dict:
    def ms_list(vals):
        a = np.array(vals, dtype=np.float64)
        return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4)}

    return {
        "n_seeds": len(runs),
        "pass_rates": {
            k: ms_list([r["pass_rates"][k] for r in runs])
            for k in ("lipinski_ro5", "veber", "pains_abc_clean", "brenk_clean")
        },
        "properties": {
            k: {
                "mean_across_seeds": ms_list([r["properties"][k]["mean"] for r in runs]),
                "within_seed_std_mean": round(float(np.mean([r["properties"][k]["std"] for r in runs])), 4),
            }
            for k in ("mw", "logp", "tpsa", "hbd", "hba", "rotatable_bonds")
        },
        "snn_mean_max_tanimoto_to_train": ms_list([r["snn_mean_max_tanimoto_to_train"] for r in runs]),
        "predicted_pAff_weak_rf": {
            "label": "predicted by a weak ligand-only model, r=0.57",
            **ms_list([r["predicted_pAff_weak_rf"]["mean"] for r in runs]),
        },
        "fcd": "not computed",
    }


def try_generate_figures(
    train_smiles: List[str],
    vae_seed0_smiles: List[str],
    stoned_seed0_smiles: List[str],
    fp_gen,
) -> List[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] matplotlib not installed; skipping PNG figure generation.")
        return []

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    def calc_props(smis: List[str], limit: int = 3000):
        mws, lps, tpsas, hbds, hbas, rots = [], [], [], [], [], []
        for s in smis[:limit]:
            m = Chem.MolFromSmiles(s) if s else None
            if m is None:
                continue
            mws.append(float(Descriptors.MolWt(m)))
            lps.append(float(Descriptors.MolLogP(m)))
            tpsas.append(float(rdMolDescriptors.CalcTPSA(m)))
            hbds.append(int(Descriptors.NumHDonors(m)))
            hbas.append(int(Descriptors.NumHAcceptors(m)))
            rots.append(int(Descriptors.NumRotatableBonds(m)))
        return {"MW (Da)": mws, "LogP": lps, "TPSA (Å²)": tpsas, "HBD": hbds, "HBA": hbas, "RotBonds": rots}

    # 1. Property distributions
    p_tr = calc_props(train_smiles)
    p_v3 = calc_props(vae_seed0_smiles)
    p_st = calc_props(stoned_seed0_smiles)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, key in zip(axes.flat, p_tr.keys()):
        ax.hist(p_tr[key], bins=35, density=True, alpha=0.45, label="Train (PDBbind v2020R1)")
        ax.hist(p_v3[key], bins=35, density=True, alpha=0.45, label="SELFIES VAE v3")
        ax.hist(p_st[key], bins=35, density=True, alpha=0.35, label="STONED-style")
        ax.set_title(key)
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
    fig.tight_layout()
    f1 = FIG_DIR / "property_distributions.png"
    fig.savefig(f1, dpi=300)
    plt.close(fig)
    saved.append(str(f1.relative_to(ROOT).as_posix()))

    # 2. Chemical space t-SNE
    from sklearn.manifold import TSNE
    rng = random.Random(42)
    def sample_fps(smis, k=500):
        arr = []
        for s in rng.sample(smis, min(len(smis), k * 2)):
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None:
                arr.append(fp_gen.GetFingerprintAsNumPy(m))
            if len(arr) >= k:
                break
        return np.array(arr, dtype=np.float32)

    X_tr = sample_fps(train_smiles, 400)
    X_v3 = sample_fps(vae_seed0_smiles, 400)
    X_st = sample_fps(stoned_seed0_smiles, 400)
    X_all = np.vstack([X_tr, X_v3, X_st])
    emb = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(X_all)
    n1, n2 = len(X_tr), len(X_tr) + len(X_v3)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(emb[:n1, 0], emb[:n1, 1], s=10, alpha=0.55, label="Train")
    ax.scatter(emb[n1:n2, 0], emb[n1:n2, 1], s=10, alpha=0.55, label="SELFIES VAE v3")
    ax.scatter(emb[n2:, 0], emb[n2:, 1], s=10, alpha=0.45, label="STONED-style")
    ax.set_title("t-SNE of Morgan Fingerprints (2048-bit, r=2)")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend()
    fig.tight_layout()
    f2 = FIG_DIR / "chemical_space_tsne.png"
    fig.savefig(f2, dpi=300)
    plt.close(fig)
    saved.append(str(f2.relative_to(ROOT).as_posix()))

    # 3. Collapse ablation (KL & gap for v1, v3a, v3)
    v1 = json.loads((RES_DIR / "v1_collapsed" / "generator.json").read_text())
    v3a = json.loads((RES_DIR / "v3a_partial" / "v3a_diagnostics.json").read_text())
    v3f = json.loads((RES_DIR / "generator_v3.json").read_text())
    labels = ["v1_collapsed\n(β=0.05)", "v3a_partial\n(β=0.5, fb=0.05,\nwd=0.3, s=0)", "v3 final\n(β=0.1, fb=0.15,\nwd=0.5)"]
    kls = [
        float(np.mean([l["final_kl_loss"] for l in v1["training"]["per_seed_logs"]])),
        float(v3a["raw_kl_unweighted_500_train_mols"]),
        float(v3f["collapse_diagnostic"]["mean_final_raw_kl_unweighted"]),
    ]
    gaps = [0.0, float(v3a["latent_usage_check"]["acc_gap_encoded_minus_prior"]), float(v3f["collapse_diagnostic"]["mean_z_vs_prior_acc_gap"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4))
    ax1.bar(labels, kls, color=["#ef4444", "#f59e0b", "#10b981"])
    ax1.axhline(0.5, linestyle="--", color="black", linewidth=1, label="Threshold (0.5)")
    ax1.set_title("Unweighted Raw KL")
    ax1.set_ylabel("KL (nats)")
    ax1.legend()
    ax2.bar(labels, gaps, color=["#94a3b8", "#f59e0b", "#10b981"])
    ax2.axhline(0.05, linestyle="--", color="black", linewidth=1, label="Threshold (0.05)")
    ax2.set_title("z-vs-Prior Token Acc Gap\n(v1 not measured)")
    ax2.set_ylabel("Accuracy gap")
    ax2.legend()
    fig.tight_layout()
    f3 = FIG_DIR / "collapse_ablation.png"
    fig.savefig(f3, dpi=300)
    plt.close(fig)
    saved.append(str(f3.relative_to(ROOT).as_posix()))

    # 4. Scorer learning curve
    lc = json.loads((RES_DIR / "learning_curve.json").read_text())
    fracs = [25, 50, 100]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4))
    for mdl, lbl in (("random_forest", "RandomForest"), ("pocket_conditioned_mlp_ligand_only", "MLP (ligand-only)")):
        r_m = [lc["results"][mdl][f"{f}pct"]["summary"]["pearson_r"]["mean"] for f in fracs]
        r_s = [lc["results"][mdl][f"{f}pct"]["summary"]["pearson_r"]["std"] for f in fracs]
        e_m = [lc["results"][mdl][f"{f}pct"]["summary"]["rmse"]["mean"] for f in fracs]
        e_s = [lc["results"][mdl][f"{f}pct"]["summary"]["rmse"]["std"] for f in fracs]
        ax1.errorbar(fracs, r_m, yerr=r_s, marker="o", capsize=4, label=lbl)
        ax2.errorbar(fracs, e_m, yerr=e_s, marker="o", capsize=4, label=lbl)
    ax1.set_title("Test Pearson r vs. Train Size")
    ax1.set_xlabel("% of training set")
    ax1.set_ylabel("Pearson r")
    ax1.set_xticks(fracs)
    ax1.legend()
    ax2.set_title("Test RMSE vs. Train Size")
    ax2.set_xlabel("% of training set")
    ax2.set_ylabel("RMSE (pAff)")
    ax2.set_xticks(fracs)
    ax2.legend()
    fig.tight_layout()
    f4 = FIG_DIR / "scorer_learning_curve.png"
    fig.savefig(f4, dpi=300)
    plt.close(fig)
    saved.append(str(f4.relative_to(ROOT).as_posix()))

    # 5. Redocking RMSD bars
    rd = json.loads((RES_DIR / "redocking.json").read_text())["results"]
    pdbs = [r["pdb_id"] for r in rd]
    rmsds = [r["element_aware_hungarian_rmsd_angstrom"] for r in rd]
    colors = ["#10b981" if v < 2.0 else "#ef4444" for v in rmsds]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(pdbs, rmsds, color=colors)
    ax.axhline(2.0, linestyle="--", color="black", linewidth=1, label="2.0 Å threshold")
    ax.set_ylabel("Element-aware Hungarian RMSD (Å)")
    ax.set_title("Fresh-Conformer Native Redocking RMSD (Vina v1.2.7)")
    ax.legend()
    fig.tight_layout()
    f5 = FIG_DIR / "redocking_rmsd.png"
    fig.savefig(f5, dpi=300)
    plt.close(fig)
    saved.append(str(f5.relative_to(ROOT).as_posix()))

    # 6. Interpolation example (5 molecules across alpha 0..1)
    try:
        import torch
        from rdkit.Chem import Draw
        sys.path.insert(0, str(ROOT / "scripts"))
        import train_vae_v3 as v3
        ckpt = torch.load(RES_DIR / "vae_v3_seed0.pt", map_location="cpu")
        cfg = ckpt["config"]
        vocab = v3.SelfiesVocab([])
        vocab.itos = ckpt["vocab_itos"]
        vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
        vocab.pad_id, vocab.unk_id, vocab.bos_id, vocab.eos_id, vocab.size = cfg["pad_id"], cfg["unk_id"], cfg["bos_id"], cfg["eos_id"], cfg["vocab_size"]
        mdl = v3.SelfiesGRUVAE(cfg["vocab_size"], cfg["emb_dim"], cfg["hidden_dim"], cfg["latent_dim"], cfg["pad_id"], cfg["unk_id"], cfg["bos_id"])
        mdl.load_state_dict(ckpt["model_state_dict"])
        mdl.eval()
        s_a, s_b = train_smiles[0], train_smiles[10]
        enc_a = vocab.encode(list(sf.split_selfies(sf.encoder(s_a))))
        enc_b = vocab.encode(list(sf.split_selfies(sf.encoder(s_b))))
        with torch.no_grad():
            mu_a, _ = mdl.encode(torch.tensor([enc_a]), torch.tensor([len(enc_a)]))
            mu_b, _ = mdl.encode(torch.tensor([enc_b]), torch.tensor([len(enc_b)]))
            mols, legs = [], []
            for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
                ids = mdl.decode_from_z((1.0 - a) * mu_a + a * mu_b, vocab.bos_id, vocab.eos_id, greedy=True)[0]
                smi = sf.decoder(vocab.decode_ids(ids))
                mols.append(Chem.MolFromSmiles(smi))
                legs.append(f"α = {a:.2f}")
        img = Draw.MolsToGridImage(mols, molsPerRow=5, subImgSize=(320, 260), legends=legs)
        f6 = FIG_DIR / "interpolation_example.png"
        img.save(str(f6))
        saved.append(str(f6.relative_to(ROOT).as_posix()))
    except Exception as e:
        print(f"[WARN] Could not draw interpolation_example.png: {e}")

    return saved


def main() -> None:
    t0 = time.time()
    fp_gen = GetMorganGenerator(radius=2, fpSize=2048)
    pains_cat, brenk_cat = build_filter_catalogs()

    # Load generator train SMILES (for SNN & reference)
    gen_df = pd.read_csv(DATA_DIR / "generator_smiles.csv")
    gen_train_smiles = gen_df[gen_df["split"] == "train"]["smiles"].tolist()
    train_fps = []
    for s in gen_train_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            train_fps.append(fp_gen.GetFingerprint(m))

    # Fit RF scorer (same best val-selected params from scorer.json) on processed_v2/train.csv
    scorer_cfg = json.loads((RES_DIR / "scorer.json").read_text())
    rf_params = scorer_cfg["models"]["random_forest"]["selected_params"]
    sc_train = pd.read_csv(DATA_DIR / "train.csv")
    X_sc = np.array([fp_gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in sc_train["smiles"]], dtype=np.float32)
    y_sc = sc_train["pAff"].to_numpy(dtype=np.float32)
    rf_model = RandomForestRegressor(random_state=42, n_jobs=-1, **rf_params)
    rf_model.fit(X_sc, y_sc)

    print("Computing standard metrics (VAE v3, v1_collapsed, STONED-style, train reference)...", flush=True)

    # 1. VAE v3 final (3 seeds)
    v3_runs, v3_s0 = [], []
    for sd in SEEDS:
        smis = pd.read_csv(RES_DIR / f"generated_v3_seed{sd}.csv")["smiles"].fillna("").tolist()
        if sd == 0:
            v3_s0 = smis
        res = compute_metrics_for_smiles(smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, sd)
        v3_runs.append(res)
        print(f"  [VAE v3 seed {sd}] Lip={res['pass_rates']['lipinski_ro5']:.3f} Veb={res['pass_rates']['veber']:.3f} PAINS={res['pass_rates']['pains_abc_clean']:.3f} Brenk={res['pass_rates']['brenk_clean']:.3f} SNN={res['snn_mean_max_tanimoto_to_train']:.3f} pAff={res['predicted_pAff_weak_rf']['mean']:.3f}", flush=True)

    # 2. v1_collapsed (SELFIES-LM, 3 seeds)
    v1_runs = []
    for sd in SEEDS:
        smis = pd.read_csv(RES_DIR / "v1_collapsed" / f"generated_seed{sd}.csv")["smiles"].fillna("").tolist()
        res = compute_metrics_for_smiles(smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, sd)
        v1_runs.append(res)
        print(f"  [v1_collapsed seed {sd}] Lip={res['pass_rates']['lipinski_ro5']:.3f} Veb={res['pass_rates']['veber']:.3f} PAINS={res['pass_rates']['pains_abc_clean']:.3f} Brenk={res['pass_rates']['brenk_clean']:.3f} SNN={res['snn_mean_max_tanimoto_to_train']:.3f} pAff={res['predicted_pAff_weak_rf']['mean']:.3f}", flush=True)

    # 3. STONED-style mutation (regenerated with seeds 0, 1, 2)
    st_runs, st_s0 = [], []
    for sd in SEEDS:
        smis = stoned_mutate_selfies(gen_train_smiles, N_REF, seed=sd)
        if sd == 0:
            st_s0 = smis
        res = compute_metrics_for_smiles(smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, sd)
        st_runs.append(res)
        print(f"  [STONED seed {sd}] Lip={res['pass_rates']['lipinski_ro5']:.3f} Veb={res['pass_rates']['veber']:.3f} PAINS={res['pass_rates']['pains_abc_clean']:.3f} Brenk={res['pass_rates']['brenk_clean']:.3f} SNN={res['snn_mean_max_tanimoto_to_train']:.3f} pAff={res['predicted_pAff_weak_rf']['mean']:.3f}", flush=True)

    # 4. Train reference (random.choices, seed=42)
    ref_smis = random.Random(42).choices(gen_train_smiles, k=N_REF)
    ref_res = compute_metrics_for_smiles(ref_smis, train_fps, pains_cat, brenk_cat, rf_model, fp_gen, 42)
    ref_res["label"] = "reference only (train split subsample with replacement)"
    print(f"  [Train ref] Lip={ref_res['pass_rates']['lipinski_ro5']:.3f} Veb={ref_res['pass_rates']['veber']:.3f} PAINS={ref_res['pass_rates']['pains_abc_clean']:.3f} Brenk={ref_res['pass_rates']['brenk_clean']:.3f} SNN={ref_res['snn_mean_max_tanimoto_to_train']:.3f} pAff={ref_res['predicted_pAff_weak_rf']['mean']:.3f}", flush=True)

    figs = try_generate_figures(gen_train_smiles, v3_s0, st_s0, fp_gen)

    payload = {
        "note": "Computed on unique valid molecules from actual generated CSVs (or regenerated STONED-style with identical seeds 0-2). FCD not computed (fcd_torch not installed).",
        "snn_subsample_size": SNN_SAMPLE,
        "elapsed_seconds": round(time.time() - t0, 1),
        "figures_generated": figs,
        "models": {
            "vae_v3_final": {"summary_mean_std": aggregate_seeds(v3_runs), "per_seed": v3_runs},
            "selfies_lm_v1_collapsed": {"summary_mean_std": aggregate_seeds(v1_runs), "per_seed": v1_runs},
            "stoned_style_baseline": {"summary_mean_std": aggregate_seeds(st_runs), "per_seed": st_runs},
            "train_reference": ref_res,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_JSON} ({payload['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
