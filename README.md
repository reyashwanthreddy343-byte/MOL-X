# MOL-X
**Open-Source Computational Drug Discovery Prototype (SELFIES GRU VAE + Experimental pAff Scorer + Local AutoDock Vina)**

[![Python](https://img.shields.io/badge/Python-3.14.3-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-orange)](https://pytorch.org)
[![RDKit](https://img.shields.io/badge/RDKit-2026.3.1-green)](https://www.rdkit.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Important Note on Backend Demo vs. Benchmarked Model:**  
> The live web UI's `backend/app/utils/generator.py` is a **demo-only** tabular VAE + 30-SMILES scaffold lookup (`demo only, not the benchmarked model`).  
> All reported benchmark results come from the standalone **v2/v3 pipeline** in `scripts/` saved under `scripts/results_v2/`.

---

<<<<<<< HEAD
## Authors & Affiliation
=======
##  Core Features
*    **Generative AI Pipeline:** A highly optimized VAE that maps chemical properties into a 32-D continuous latent space.
*    **The Hybrid Lab:** Mathematically interpolates between two existing FDA-approved drugs in vector space to create novel biological cross-breeds.
*    **Pareto Optimization (NSGA-II):** Evolutionary algorithm that balances maximum disease-killing efficacy with minimum human toxicity.
*    **4-Way ML Evaluation:** Scikit-Learn Random Forest models that run a Turing Test to prove the generated data mathematically mirrors real biological laws.
*    **Hardware-Accelerated 3D Analytics:** 60-FPS rendering of rotating molecular structures natively in the browser using WebGL and 3Dmol.js.
>>>>>>> origin/master

**Affiliation:** Keshav Memorial Engineering College, Hyderabad (Department: [TODO confirm])

1. **Mandadi Yeshwanth Reddy** *(corresponding author; `reyashwanthreddy343@gmail.com`)*
2. **Madichetty Manoj Srivathsal**

**Supervisor:** Prof. Balarama Murthy [designation TODO]

**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X

---

## Key Verified Results (`scripts/results_v2/`)

All results below are read directly from `scripts/results_v2/*.json` (Murcko scaffold split, seed 42, zero SMILES/scaffold overlap verified in `backend/app/data/processed_v2/split_report.json`):

### Dataset (`backend/app/data/processed_v2/split_report.json`)
- Source: PDBbind v2020R1 (`INDEX_general_PL.2020R1.lst`, 19,037 entries; exact `=` Kd/Ki only, covalent/incomplete dropped).
- Main Kd/Ki split: **train = 7,971** (6,213 unique SMILES, 3,111 scaffolds; 962 acyclic rows kept in train), **val = 997**, **test = 992**.
- Separate IC50 file: **5,865** rows (`ic50_data.csv`, not mixed with Kd/Ki).
- Generator pool (`5–60` heavy atoms, aligned scaffold split): **11,454** unique canonical SMILES (**train = 9,288**, val = 1,013, test = 1,153).

### Ligand-Based pAff Scorer (`scripts/results_v2/scorer.json`, 5 seeds `0–4`)
| Model (Morgan FP 2048, r=2) | Pearson r | Spearman ρ | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: |
| Train-mean baseline | N/A | N/A | 1.8659 | 1.5088 |
| RandomForest | 0.5669 ± 0.0034 | 0.5596 ± 0.0034 | 1.5407 ± 0.0041 | 1.2248 ± 0.0027 |
| PocketConditionedNet MLP (ligand-only) | 0.5218 ± 0.0077 | 0.4968 ± 0.0096 | 1.5930 ± 0.0174 | 1.2610 ± 0.0108 |

### SELFIES GRU VAE v3 (`scripts/results_v2/generator_v3.json`, 3 seeds `0–2`, 10,000 mols/seed)
- **Anti-collapse check:** `mean_raw_kl = 8.1492`, `mean_z_vs_prior_gap = 0.0910` → **`collapse_fixed = true`** (criterion: `KL > 0.5` and `gap > 0.05`).
- Archived ablations: `scripts/results_v2/v1_collapsed/` (`KL = 0.0100–0.0114`, collapsed) and `scripts/results_v2/v3a_partial/` (`KL = 2.3571`, `gap = 0.0283`, partial).

| Method | Validity | Uniqueness | Novelty vs train | Scaffold novelty | IntDiv (`n=500`) | QED | SA | FCD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **VAE v3 final** | 0.9998 ± 0.0000 | 0.9918 ± 0.0022 | 0.9976 ± 0.0006 | 0.9855 ± 0.0008 | 0.9189 ± 0.0021 | 0.4153 ± 0.0108 | 4.9313 ± 0.0196 | not computed |
| **STONED mutation** | 0.9883 ± 0.0006 | 0.9878 ± 0.0012 | 0.9797 ± 0.0021 | 0.9081 ± 0.0026 | 0.9264 ± 0.0006 | 0.3887 ± 0.0017 | 4.9836 ± 0.0107 | not computed |
| **Train subsample** *(ref)* | 1.0000 | 0.6195 | 0.0003 | 0.0003 | 0.9031 | 0.4797 | 3.6335 | not computed |

### Local AutoDock Vina Redocking (`scripts/results_v2/redocking.json`, fresh RDKit conformers)
- `1HVR`: 1.9828 Å (`< 2 Å`: True), `1IEP` (ABL1 kinase / imatinib): 0.8593 Å (True), `1X70`: 0.4770 Å (True), `2B8L`: 1.1665 Å (True), `6LU7` (covalent N3): 4.0306 Å (False).
- `1J3I`, `2NSD`, `7LI3` are **not available** locally (`receptor_not_prepared` error raised explicitly).

---

## Environment

- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **Python:** 3.14.3
- **Dependencies:** pinned in [`backend/requirements.txt`](backend/requirements.txt)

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

# 4. Train & evaluate ligand-based pAff scorers (5 seeds: 0-4)
python scripts/train_scorer_v2.py

# 5. Train & evaluate anti-collapse SELFIES GRU VAE v3 (3 seeds: 0-2, 10,000 samples/seed)
python scripts/train_vae_v3.py

# 6. Evaluate generated_v3_seed{0,1,2}.csv and run latent interpolation from vae_v3_seed0.pt
python scripts/evaluate_baselines.py
python scripts/interpolation_benchmark.py

# Or run the full pipeline end-to-end:
python scripts/run_all.py
```

### Run the Interactive Web App (Demo UI)
```bash
# Backend (FastAPI)
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# Frontend (React + Vite)
cd frontend
npm install
npm run dev
```

<<<<<<< HEAD
---

## Author Contributions (CRediT)
=======
## 📸 Screenshots
*   **Dashboard View:** `<img width="2560" height="1440" alt="Screenshot (450)" src="https://github.com/user-attachments/assets/289915db-0bd1-4f6b-8d53-1398d0818476" />
*   
`
*   **Generate Pipeline:** `<img width="2560" height="1440" alt="Screenshot (450)" src="https://github.com/user-attachments/assets/6864ad8b-a6fd-4171-a756-a37b3ada592f" />
*   
`
*   **Hybrid Lab:** `<img width="2560" height="1440" alt="Screenshot (459)" src="https://github.com/user-attachments/assets/e0d4cee8-f229-437b-ba22-a62dbfdedbbb" /><img width="2560" height="1440" alt="Screenshot (456)" src="https://github.com/user-attachments/assets/4412da5a-0855-428e-a6a4-29d0b58dfbd6" />
<img width="2560" height="1440" alt="Screenshot (455)" src="https://github.com/user-attachments/assets/56837b84-2154-4b35-af4e-0e954ac89552" />
<img width="2560" height="1440" alt="Screenshot (460)" src="https://github.com/user-attachments/assets/60980237-98fe-42c4-ab66-fcec16ce1124" />

`
>>>>>>> origin/master

- **Mandadi Yeshwanth Reddy:** Software, Methodology, Data curation, Formal analysis, Writing - original draft.
- **Madichetty Manoj Srivathsal:** Resources, Validation, Investigation, Writing - review and editing.

## Acknowledgments

We thank **Penda Rakshita Yadhav**, **Laksh Kumar**, and **Narepalem Preethi** for their support, and **Prof. Balarama Murthy** [designation TODO] for supervision.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
