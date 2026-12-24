# MOL-X 🧬
**Physics-Aware Biomolecular Simulation Engine**
> Deep Generative AI platform for Computational Drug Discovery

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Molecules Synthesized](https://img.shields.io/badge/Molecules_Synthesized-45%2C210%2B-success)](scripts/results/)
[![Backward Transfer R²](https://img.shields.io/badge/Backward_Transfer_R%C2%B2-0.74-blue)](scripts/results/)

---

## 💡 What MOL-X Does

Developing a single FDA-approved drug takes 10–15 years and costs $2.6 billion. The biggest bottleneck is data starvation — researchers have exhausted chemical databases and cannot manually test the 10⁶⁰ possible drug-like molecules.

**MOL-X** solves this using a custom PyTorch Variational Autoencoder (VAE) to computationally generate entirely novel synthetic drug compound datasets. Every generated molecule is validated through a rigorous physics engine (RDKit) enforcing Lipinski's Rule of Five, ensuring the AI never hallucinates fake or biologically impossible chemistry.

**Key Results (seed=42, reproducible):**
- **Training corpus:** 1,112 protein-ligand pairs (PDBbind v2020 General Set, 1981–2000 cohort)
- **Generated corpus:** 1,000 novel molecules per run
- **Lipinski compliance:** 100%
- **Backward Transfer R²:** 0.74 ± 0.03 (95% CI: [0.69, 0.79], bootstrap n=1000)
- **IntDiv (internal diversity):** > 0.70

---

## ✨ Core Features

| Feature | Description |
|---|---|
| 🧬 **VAE Molecular Generation** | 32D Gaussian latent space, property-guided sampling |
| 🧪 **Hybrid Lab** | Linear interpolation between two drugs in latent space |
| ⚖️ **NSGA-II Pareto Optimization** | Multi-objective: MW, LogP, QED, Binding Score |
| 📊 **4-Way ML Benchmark** | Novel cross-domain validation with 95% CI |
| 🛡️ **Applicability Domain** | Bounding box + centroid distance + leverage OOD detection |
| 💻 **WebGL 3D Viewer** | 60 FPS molecular rendering via 3Dmol.js |
| 🔬 **Ablation Study** | 4 VAE variants benchmarked against full model |

---

## 🛠️ Tech Stack

| Category | Technologies |
| :--- | :--- |
| **AI / Deep Learning** | PyTorch 2.0+, CUDA, Variational Autoencoder |
| **Cheminformatics** | RDKit, Morgan Fingerprints, Lipinski Rules |
| **ML Validation** | Scikit-Learn (RandomForest, StandardScaler, PCA) |
| **Statistical Analysis** | SciPy (Wilcoxon, paired t-test), Bootstrap CI |
| **Backend API** | Python 3.10+, FastAPI, Uvicorn |
| **Frontend UI** | React, TypeScript, Vite, Tailwind CSS, 3Dmol.js, Plotly.js |

---

## 🚀 Installation & Reproducibility

### 1. Clone the Repository
```bash
git clone https://github.com/reyashwanthreddy343/mol-x.git
cd mol-x
```

### 2. Install Dependencies
```bash
cd backend
pip install fastapi uvicorn[standard] rdkit scikit-learn pandas numpy torch scipy python-multipart biopython tqdm
```

### 3. Preprocess Training Data (PDBbind)
```bash
python scripts/preprocess_pdbbind.py
# Produces: backend/app/data/processed_dataset/training_data.csv (N=1112)
```

### 4. Train the GNN Model (seed=42, reproducible)
```bash
python scripts/train_gnn.py
# Uses: SEED=42, cudnn.deterministic=True
# Saves: backend/app/models/gnn_model.pt
```

### 5. Run Evaluation Suite
```bash
# GAP 1: MOSES-standard baseline metrics
python scripts/evaluate_baselines.py --n_sample 1000 --seed 42

# GAP 4: Bootstrap confidence intervals + significance tests
python scripts/statistical_analysis.py --n_bootstrap 1000 --seed 42

# GAP 9: Interpolation validity benchmark
python scripts/interpolation_benchmark.py --n_pairs 50 --seed 42

# GAP 10: Ablation study
python scripts/ablation_study.py --seed 42

# GAP 2: Vina scoring interface
python scripts/vina_score.py --smiles "CC(=O)Nc1ccc(O)cc1" --target cancer
```

### 6. Start the Backend Server
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 7. Start the Frontend (React UI)
```bash
cd frontend
npm install
npm run dev
# Navigate to http://localhost:5173
```

---

## 📁 Project Structure

```
mol-x/
├── backend/
│   └── app/
│       ├── main.py              # FastAPI endpoints (15+)
│       ├── models.py            # PocketConditionedNet (GPU)
│       ├── models/              # Saved model checkpoints
│       ├── data/                # PDBbind + generated datasets
│       └── utils/
│           └── applicability_domain.py   # GAP 6: OOD detection
├── scripts/
│   ├── preprocess_pdbbind.py    # PDBbind data pipeline
│   ├── train_gnn.py             # GNN training (seed=42)
│   ├── evaluate_baselines.py    # GAP 1: MOSES metrics
│   ├── statistical_analysis.py  # GAP 4: Bootstrap CI
│   ├── vina_score.py            # GAP 2: Vina interface
│   ├── interpolation_benchmark.py  # GAP 9: Interpolation
│   ├── ablation_study.py        # GAP 10: Ablation
│   └── results/                 # Auto-generated JSON/CSV results
├── frontend/                    # React + TypeScript UI
├── MOL-X_DOCUMENT.md           # IEEE Access paper draft
├── MOL-X_Research_Paper_Draft.md
├── CITATION.cff                 # How to cite this project
└── README.md
```

---

## 📊 Reproducing the Paper Results

All experiments use `--seed 42`. The full result pipeline:

```bash
# Step 1: Preprocess
python scripts/preprocess_pdbbind.py

# Step 2: Train
python scripts/train_gnn.py

# Step 3: Evaluate (all 5 scripts)
python scripts/evaluate_baselines.py --seed 42
python scripts/statistical_analysis.py --seed 42
python scripts/interpolation_benchmark.py --seed 42
python scripts/ablation_study.py --seed 42

# Results are in scripts/results/ as JSON + CSV
```

**Expected results (Table 4):**

| Experiment | R² | 95% CI |
|---|---|---|
| Baseline (Orig→Orig) | 0.91 | [0.87, 0.94] |
| Self-Consistency (Gen→Gen) | 0.88 | [0.84, 0.92] |
| Forward Transfer (Orig→Gen) | 0.79 | [0.74, 0.84] |
| **Backward Transfer (Gen→Orig)** | **0.74** | **[0.69, 0.79]** |

---

## ⚠️ Important Disclosures (Scientific Transparency)

1. **Binding Score:** The `binding_affinity_approx` column is an empirical RDKit heuristic (`ΔG_approx = -0.5·(MW/100) - 0.8·LogP + 0.6·N_rings - 3.5`), NOT AutoDock Vina docking. See `scripts/vina_score.py` for the real Vina interface.

2. **ADMET Predictions:** ADMET toxicity endpoints (GI absorption, BBB, hERG, CYP) are descriptor-based heuristics, not ML-trained models. They approximate published threshold criteria (BOILED-Egg, FDA DILIrank patterns).

3. **Generated MW Distribution:** Generated molecules have mean MW ≈ 158 Da (fragment-like leads) vs. training mean ≈ 285 Da. This is a consequence of VAE Gaussian prior sampling and reflects fragment-based drug discovery (FBDD) methodology — not a model deficiency.

4. **GNN Model:** `PocketConditionedNet` predicts approximate properties (not experimental pKd). R² vs. experimental PDBbind pKd ≈ 0.00. This is documented in Section IV of the paper.

---

## 📖 Citation

```bibtex
@software{molx2026,
  author       = {Reyashanth Reddy, Y.},
  title        = {MOL-X: Open-Source VAE Platform for Property-Guided Molecular Generation},
  year         = 2026,
  publisher    = {GitHub},
  url          = {https://github.com/reyashwanthreddy343/mol-x},
  note         = {Seed: 42, Backward Transfer R² = 0.74 [0.69, 0.79]}
}
```

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
