# 01 — Complete Project Audit of MOL-X

**Audit Date:** 2026-12-27  
**Repository Root:** `c:\Users\asus\OneDrive\Desktop\mol-x`  
**Latest Commit:** `11d13a5` (`pre-ladder snapshot`)  
**Environment:** Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.14.3`, `torch==2.10.0` (CPU only), `rdkit==2026.3.1`, `scikit-learn==1.8.0`, `scipy==1.17.1`, `numpy==2.4.6`, `pandas==3.0.3`, `meeko==0.8.0`, `selfies==2.2.0`, `gemmi==0.7.5`, `fcd_torch==1.0.7` (installed `--no-deps`), `matplotlib==3.11.2`, `openpyxl==3.1.4`, `python-docx`, AutoDock Vina `1.2.7` (`tools/vina/vina.exe`, Apache-2.0, unmodified).

---

## 1. Repository Architecture & Data Flow

MOL-X evolved across two distinct eras visible in `git log`:

1. **Legacy Era (`325f15f`–`dd69df9`):** An interactive FastAPI + React web app wrapping a 30-scaffold tabular VAE lookup (`backend/app/utils/generator.py`), a heuristic affinity formula, legacy `preprocess_pdbbind.py` + `train_gnn.py` (which produced `backend/app/models/gnn_model.pt` and `scaler.pkl`), and unverified manuscripts (now archived in `docs/archive/legacy/`).
2. **Hardened Research Era (`f52d74a`–`11d13a5`):** A standalone, CPU-reproducible scientific pipeline in `scripts/` writing immutable JSON/CSV artifacts to `scripts/results_v2/` and `scripts/results_v3/`. The backend/frontend remain strictly separated as a clearly labeled **demo UI**.

```text
PDBbind v2020R1 (INDEX_general_PL.2020R1.lst, 19,037 lines)
  └── scripts/preprocess_pdbbind_v2.py
        ├── backend/app/data/processed_v2/{train,val,test}.csv   (9,960 exact '=' Kd/Ki; 7,971/997/992)
        ├── backend/app/data/processed_v2/ic50_data.csv          (5,865 IC50 separate)
        ├── backend/app/data/processed_v2/generator_smiles.csv   (11,454 unique, 5-60 HA; 9,288 train)
        └── backend/app/data/processed_v2/split_report.json      (0 SMILES / 0 scaffold overlap asserted)
              │
              ├──► Track A (2D Scorer): scripts/train_scorer_v2.py, learning_curve_v2.py, statistical_analysis.py
              │      └── scripts/results_v2/{scorer.json, learning_curve.json, statistical_analysis_v2.json}
              │
              ├──► Track B (2D Generator): scripts/train_vae_v3.py, evaluate_baselines.py, interpolation_benchmark.py, compute_standard_metrics.py
              │      └── scripts/results_v2/{generator_v3.json, generated_v3_seed*.csv, vae_v3_seed0.pt, standard_metrics.json, v1_collapsed/, v3a_partial/}
              │
              ├──► Track C (3D Docking): scripts/prepare_receptors.py, scoring_power.py, vina_score.py
              │      ├── backend/app/data/receptors/{1HVR,1IEP,1X70,2B8L,6LU7}_receptor.pdbqt + receptors_config.json
              │      └── scripts/results_v2/{redocking.json, scoring_power.json}
              │
              ├──► Experiment E1 (Split Comparison): scripts/run_e1_split_comparison_v3.py
              │      └── scripts/results_v3/split_comparison.json + figures_v4/fig3_split_comparison.{png,svg}
              │
              └──► Experiment E2 (Charge Standardization): scripts/preprocess_v3_standardized.py → run_e2_scorer_and_metrics_v3.py → compute_e2_std_metrics_only.py
                     ├── backend/app/data/processed_v3_std/{train,val,test,generator_smiles}.csv
                     └── scripts/results_v3/standardized/{standardization_report.json, scorer.json, generator_v3.json, standard_metrics.json}
```

---

## 2. Full Inventory of Scripts & Results

### Active Scientific Pipeline (`scripts/`)
- **Data & Splitting:** `preprocess_pdbbind_v2.py` (23.1 KB), `run_e1_split_comparison_v3.py` (14.7 KB), `preprocess_v3_standardized.py` (13.2 KB).
- **Scoring:** `train_scorer_v2.py` (14.4 KB), `learning_curve_v2.py` (4.2 KB), `statistical_analysis.py` (4.2 KB), `run_e2_scorer_and_metrics_v3.py` (9.1 KB).
- **Generation & Evaluation:** `train_vae_v3.py` (33.0 KB), `train_vae_v2.py` (24.1 KB, v1_collapsed archive), `evaluate_baselines.py` (6.5 KB), `interpolation_benchmark.py` (4.6 KB), `compute_standard_metrics.py` (21.5 KB), `compute_e2_std_metrics_only.py` (5.5 KB), `generate_figures_and_fcd.py` (5.7 KB).
- **Docking:** `prepare_receptors.py` (21.0 KB), `vina_score.py` (12.6 KB), `scoring_power.py` (10.8 KB).
- **Orchestration & Verification:** `run_all.py` (1.5 KB), `verify_model.py` (1.8 KB), `check_manuscript_numbers.py` (4.5 KB), `check_v3_numbers.py` (3.6 KB), `check_v4_numbers.py` (4.1 KB), `v4_table_map.json` (1.3 KB).
- **Figure / Document Builders:** `make_figures_v4.py`, `make_stage5_figures.py`, `make_v3_schematics.py`, `build_v4_outputs.py`, `assemble_v4_final.py`, `apply_p1_to_p8_patches.py`.
- **Legacy / Deprecated (retained for provenance only):** `preprocess_pdbbind.py` (`DEPRECATED`), `train_gnn.py` (`DEPRECATED`), `ablation_study.py`, `live_generation_test.py`, `redocking_validation.py`, `test_vina_quick.py`.

### Verified Result Directories
- **`scripts/results_v2/`:** `scorer.json`, `learning_curve.json`, `statistical_analysis_v2.json`, `generator_v3.json`, `generated_v3_seed{0,1,2}.csv`, `vae_v3_seed0.pt`, `evaluate_baselines_v2.json`, `interpolation_v3.json`, `standard_metrics.json`, `redocking.json`, `scoring_power.json`, `limitations.json`, `README.md`, plus archived `v1_collapsed/` and `v3a_partial/`.
- **`scripts/results_v3/`:** `split_comparison.json`, plus `standardized/` (`standardization_report.json`, `scorer.json`, `generator_v3.json`, `generated_v3_seed{0,1,2}.csv`, `vae_v3_seed0.pt`, `standard_metrics.json`).

### Backend & Frontend (Demo Web App)
- `backend/app/main.py` (67.6 KB), `models.py` (5.7 KB), `utils/{admet_predictor,data_loader,evaluator,generator,pareto_optimizer,rdkit_utils,similarity_engine,vina_bridge}.py`.
- `backend/app/models/{gnn_model.pt,model_config.json,scaler.pkl}` — **legacy runtime artifacts** superseded by `train_scorer_v2.py`.
- `frontend/src/pages/{AboutPMDM,DashboardPage,DataParadigmPage,DatasetsPage,DocsPage,HybridLabPage,ProjectsPage,ResearchPage}.tsx`.

### Unavailable / Missing Dependencies & Data
- `mmseqs`, `cd-hit`, `blastp`: **not installed** locally (explaining why E1 used a 3-mer Jaccard proxy).
- `biopython`, `psutil`: optional, not installed.
- `pandoc`: not installed (DOCX generated cleanly via `python-docx`).
- PDBbind year-2020 folders (`2,190` index entries absent locally); `1J3I`, `2NSD`, `7LI3` absent locally (explicit `receptor_not_prepared`).
- `backend/requirements.txt` does **not** yet list `matplotlib`, `fcd_torch`, `openpyxl`, or `python-docx` (installed later for figures/FCD/exports).

---

## 3. Component Maturity Classification

Legend: **Y** = Yes, **P** = Partial, **N** = No.

| Component | Designed | Implemented | Executed | Tested | Independently Verified | Scientifically Validated | Experimentally Validated |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PDBbind v2 curation (`preprocess_pdbbind_v2.py`) | Y | Y | Y | Y | Y | P | N |
| Bemis–Murcko scaffold split + assertions | Y | Y | Y | Y | Y | P | N |
| E1 split comparison (`random`/`scaffold`/`protein-proxy`) | Y | Y | Y | Y | Y | P | N |
| E2 charge/tautomer standardization | Y | Y | Y | Y | P | N | N |
| Ligand-based `pAff` scorer (RF + MLP, 5 seeds) | Y | Y | Y | Y | Y | N | N |
| Learning curve + bootstrap CIs + Wilcoxon | Y | Y | Y | Y | Y | P | N |
| SELFIES GRU VAE v3 + collapse ablations | Y | Y | Y | Y | Y | N | N |
| STONED-style mutation baseline | Y | Y | Y | P | Y | N | N |
| Standard metrics + FCD (`compute_standard_metrics.py`) | Y | Y | Y | Y | Y | P | N |
| Local `meeko` receptor prep (5 PDBs) | Y | Y | Y | Y | P | N | N |
| Fresh-conformer redocking (`redocking.json`) | Y | Y | Y | Y | Y | P | N |
| 30-complex scoring-power probe | Y | Y | Y | P | Y | N | N |
| `1IEP` typed H-bond contact analysis | Y | Y | Y | Y | P | P | N |
| Interactive web UI demo (`backend/` + `frontend/`) | Y | P | Y | P | N | N | N |

---

## 4. Notable Audit Anomalies Found
1. **Unpinned new packages:** `fcd_torch==1.0.7`, `matplotlib==3.11.2`, `openpyxl==3.1.4`, and `python-docx` are absent from `backend/requirements.txt`.
2. **Legacy artifacts still on disk:** `backend/app/data/processed_dataset/` and `backend/app/models/{gnn_model.pt,scaler.pkl}` remain (needed only if launching the legacy web UI).
3. **`1HVR` / `6LU7` ligand heavy-atom mismatches:** `1HVR` crystal `46` vs docked `48`; `6LU7` crystal `49` vs docked `44`. Both remain documented as unseparated confounders.
4. **`v3_seed0.pt` vs git-ignore:** `*.pt` is git-ignored, so fresh clones must retrain `vae_v3_seed0.pt` (~13 min CPU) to rerun `interpolation_benchmark.py`.
