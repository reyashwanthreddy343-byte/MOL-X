# MOL-X: Scaffold-Split Benchmarking of a SELFIES VAE, Ligand-Based Affinity Scoring and Vina Redocking on PDBbind

[![Python](https://img.shields.io/badge/Python-3.14.3-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-orange)](https://pytorch.org)
[![RDKit](https://img.shields.io/badge/RDKit-2026.3.1-green)](https://www.rdkit.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Important Note — Web UI Demo vs. Benchmarked Pipeline:**  
> The live web UI's `backend/app/utils/generator.py` is **demo only** (a 30-scaffold tabular VAE) and is *not* the benchmarked model. All results below come from the standalone v2/v3 pipeline in `scripts/` saved under `scripts/results_v2/`.

MOL-X is a CPU-reproducible computational drug-discovery prototype evaluated on PDBbind v2020R1 using `9,960` exact `Kd`/`Ki` complexes split by Bemis–Murcko scaffold (`7,971`/`997`/`992`) with automated zero-overlap checks. It benchmarks a SELFIES token-level GRU VAE (`latent_dim = 64`), ligand-based Morgan-fingerprint `pAff` scoring baselines (RandomForest and ligand-only MLP), and local AutoDock Vina v1.2.7 receptor preparation and redocking with `meeko`. All scripts, raw JSON/CSV outputs, 300-dpi figures (`docs/figures/`), archived collapse ablations, and negative results are included in the repository.

---

## Authors & Affiliation

**Affiliation:** Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India

1. **Mandadi Yeshwanth Reddy** *(corresponding author; `reyashwanthreddy343@gmail.com`)*
2. **Madichetty Manoj Srivathsal**

**Supervisor:** Prof. Balarama Murthy *[designation TBD]*

**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X

---

## Key Verified Results (`scripts/results_v2/`)

All values below match `scripts/results_v2/*.json` and `backend/app/data/processed_v2/split_report.json` (Murcko scaffold split, seed `42`, zero SMILES/scaffold overlap):

### Dataset (`backend/app/data/processed_v2/split_report.json`)
- Source: PDBbind v2020R1 (`INDEX_general_PL.2020R1.lst`, `19,037` entries; exact `=` `Kd`/`Ki` only, covalent/incomplete dropped).
- Main `Kd`/`Ki` split: **train = `7,971`** (`6,213` unique SMILES, `3,111` scaffolds; `962` acyclic rows kept in train), **val = `997`**, **test = `992`**.
- Separate `IC50` file: **`5,865`** rows (`ic50_data.csv`, not mixed with `Kd`/`Ki`).
- Generator pool (`5–60` heavy atoms, aligned scaffold split): **`11,454`** unique canonical SMILES (**train = `9,288`**, val = `1,013`, test = `1,153`).

### Ligand-Based `pAff` Scorer (`scripts/results_v2/scorer.json`, 5 seeds `0–4`)
| Model (Morgan FP 2048, r=2) | Pearson `r` | Spearman `ρ` | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: |
| Train-mean baseline | N/A | N/A | `1.8659` | `1.5088` |
| RandomForest | `0.5669 ± 0.0034` | `0.5596 ± 0.0034` | `1.5407 ± 0.0041` | `1.2248 ± 0.0027` |
| Ligand-only MLP | `0.5218 ± 0.0077` | `0.4968 ± 0.0096` | `1.5930 ± 0.0174` | `1.2610 ± 0.0108` |

### SELFIES GRU VAE v3 (`generator_v3.json`, `standard_metrics.json`, 3 seeds `0–2`, `10,000` mols/seed)
- **Collapse criteria met** (heuristic thresholds `KL > 0.5` and `gap > 0.05`): mean raw KL `8.1492` nats, mean `z`-vs-prior accuracy gap `0.0910` (modest).
- Archived ablations: `scripts/results_v2/v1_collapsed/` (KL `0.0100–0.0114`, FCD `10.7208 ± 0.1837`, not met) and `scripts/results_v2/v3a_partial/` (KL `2.3571`, gap `0.0283`, not met).

| Method | Validity | Uniqueness | Scaffold Nov. | IntDiv (`n=500`) | QED | SA | FCD ↓ | Brenk Clean | SNN to Train |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VAE v3 final** | `0.9998 ± 0.0000` | `0.9918 ± 0.0022` | `0.9855 ± 0.0008` | `0.9189 ± 0.0021` | `0.4153 ± 0.0108` | `4.9313 ± 0.0196` | `13.4986 ± 0.1146` | `19.49%` | `0.2367 ± 0.0034` |
| **STONED-style** | `0.9883 ± 0.0006` | `0.9878 ± 0.0012` | `0.9081 ± 0.0026` | `0.9264 ± 0.0006` | `0.3887 ± 0.0017` | `4.9836 ± 0.0107` | `7.1995 ± 0.0425` | `15.95%` | `0.3776 ± 0.0063` |
| **Train subsample** *(ref)* | `1.0000` | `0.6195` | `0.0003` | `0.9031` | `0.4797` | `3.6335` | — | `56.09%` | `1.0000` |

### Local AutoDock Vina Redocking & Scoring Power (`redocking.json`, `scoring_power.json`)
- **Redocking (`< 2.0 Å`):** `1X70` `0.4770 Å` (pass), `1IEP` (ABL1 kinase / imatinib) `0.8593 Å` (pass), `2B8L` `1.1665 Å` (pass), `1HVR` `1.9828 Å` (pass; `46` vs `48` heavy atoms), `6LU7` (covalent N3) `4.0306 Å` (fail).
- **Unavailable locally:** `1J3I`, `2NSD`, `7LI3` explicitly raise `receptor_not_prepared`.
- **Scoring-power check (`24/30` finished, `6` timeouts):** Pearson `r = -0.3337` (`p = 0.1111`), Spearman `ρ = -0.1574` (`p = 0.4626`).

---

## Limitations

See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) and [`scripts/results_v2/limitations.json`](scripts/results_v2/limitations.json) for the full list of limitations and failure cases (including `6LU7` covalent redocking failure, weak/non-significant Vina scoring-power correlation, `60.0%` formally charged `train.csv` ligands, `962` acyclic ligands solely in `train`, ligand-only scorer, lower VAE quality/Brenk pass rate/higher FCD vs. real ligands and STONED-style mutation, and no wet-lab validation).

---

## Environment

- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **Python:** `3.14.3`
- **Dependencies:** pinned in [`backend/requirements.txt`](backend/requirements.txt)
- **Docking binary:** `tools/vina/vina.exe` is AutoDock Vina 1.2.7 (Apache-2.0), unmodified.

---

## Reproduce Results

Run these commands in order from the repository root (`MOL-X/`):

```bash
# 1. Install pinned Python dependencies
pip install -r backend/requirements.txt

# 2. Preprocess PDBbind v2020R1 (experimental pAff, Murcko scaffold split, zero-leakage checks)
python scripts/preprocess_pdbbind_v2.py

# 3. Prepare 5 local AutoDock Vina receptors with meeko and run fresh-conformer redocking
python scripts/prepare_receptors.py

# 4. Train & evaluate ligand-based pAff scorers (5 seeds: 0-4) and learning curve
python scripts/train_scorer_v2.py
python scripts/learning_curve_v2.py

# 5. Train & evaluate anti-collapse SELFIES GRU VAE v3 (3 seeds: 0-2, 10,000 samples/seed)
python scripts/train_vae_v3.py

# 6. Evaluate generated_v3_seed{0,1,2}.csv, interpolation, stats, standard metrics, and figures
python scripts/evaluate_baselines.py
python scripts/interpolation_benchmark.py
python scripts/statistical_analysis.py
python scripts/compute_standard_metrics.py

# Or run the full pipeline end-to-end:
python scripts/run_all.py
```

### Run the Interactive Web App (Demo UI Only)
```bash
# Backend (FastAPI)
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# Frontend (React + Vite)
cd frontend
npm install
npm run dev
```

---

## Author Contributions (CRediT)

- **Mandadi Yeshwanth Reddy:** Software, Methodology, Data curation, Formal analysis, Writing - original draft.
- **Madichetty Manoj Srivathsal:** Resources, Validation, Investigation, Writing - review and editing.

## Acknowledgments

We thank **Penda Rakshita Yadhav**, **Laksh Kumar**, and **Narepalem Preethi** for their support, and **Prof. Balarama Murthy** *[designation TBD]* for supervision.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
