# MOL-X Pre-Submission Technical & Integrity Audit Report

**Audit Date:** 2026-12-24  
**Auditor Role:** Senior Reviewer (Computational Chemistry / ML, Q1/Q2 standard — *J. Cheminformatics*, *JCIM*)  
**Mode:** Strictly Read-Only Audit (no repository files modified, deleted, or installed; only this file created)

---

## Executive Summary (10 lines — Verdict First)

1. **VERDICT: DO NOT SUBMIT. Immediate desk-reject / research-integrity risk (severe).**
2. **The core "generative model" does not generate molecules.** `MolecularVAE` (`backend/app/utils/generator.py:42-95`) is a 5-feature tabular MLP (`[MW, LogP, QED, binding_score, lipinski_pass]`) whose output is mapped to a **hardcoded list of 30 drug SMILES** (`SCAFFOLD_POOL`, lines 104-135) via 1D MW difference plus random noise (`0-50 Da`, line 597).
3. **Every disease target docks against the same protein.** All 8 PDBQT files in `backend/app/data/receptors/` are byte-identical copies of HIV-1 protease `1HVR` (`119,259 B`, `sha256=7931dcd58bcb66e1`).
4. **Headline metrics are either fabricated, contradictory, or unbacked by raw logs.** Four documents report four different Backward Transfer R² values (`0.74`, `0.9910`, `0.9522`, `0.1961`); `0.9522`, `0.9685`, `0.9969`, `0.9971`, `0.9910`, `84%`, `45,210`, and Zenodo DOI `10.5281/zenodo.10845219` have **zero hits** in code or `scripts/results/`.
5. **The "MOSES baseline" evaluates the training set against itself.** `scripts/evaluate_baselines.py:178` returns `rng.choice(training_smiles, ...)`, and `baseline_metrics.json` ran on `n=100` (not `1,000`), yielding `novelty_pct = 0.0`.
6. **The interpolation benchmark runs on untrained random weights.** `backend/app/models/vae_model.pt` does not exist; `scripts/interpolation_benchmark.py:113-124` falls back to random init (`mean_qed: 0.0742-0.0876`, `validity_pct: 22-38%`), yet the paper cites those outputs as proof of smooth latent geometry.
7. **Train/test leakage is real despite "zero-leakage" claims.** `training_data.csv` has 1,111 rows but only 919 unique canonical SMILES; random row splitting leaks **55/223 (24.7%)** test rows in `statistical_analysis.py`, **82/555 (14.8%)** in `ablation_study.py`, and **47/167 (28.1%)** in `train_gnn.py`.
8. **Hardcoded/fake demo artifacts sit in the live API and UI:** `/train-model` hardcodes `"cuda:0 (NVIDIA GTX 1660 Ti)"` on CPU (`main.py:1348`), `/telemetry` simulates 70-95% GPU load (`main.py:994-999`), `DashboardPage.tsx:89-91` hardcodes `45210+` and `94%`, and `redocking_validation.json` falsely claims it started from fresh RDKit coords when `redocking_validation.py:61` kept crystal coords.
9. **`dataset/` (singular) IS actively used** (runtime outputs & uploads, including today's run `Project_MOLX_20261224_103635`). **`datasets/` (plural)** holds only an unreferenced 3.19 GB tarball (`P-L.tar.gz`).
10. **Bottom line:** Submitting any current draft risks a desk rejection—or worse, a retraction/misconduct inquiry over stray/unverifiable citations (e.g., an underwater acoustics paper in `MOL-X_DOCUMENT.md:319`), a likely fake DOI, and misdescribed methods.

---

## Part 1: Full Repo Map

Collected via `Get-ChildItem -Force`, `git status --short`, `git log -n 10 --stat --oneline`, `git ls-files --others --ignored --exclude-standard --directory`, and a recursive Python inventory script (`.git` excluded from size tally). Git has only **1 commit** (`325f15f Initial commit: MOL-X Source Code Only`).

| Path | Type | Contains / Purpose (1 line) | Files | Size (MB) | Last Modified (disk) | Git Date / Status | Classification |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| `.venv/` | DIR | Root Python venv (missing `uvicorn`) | 881 | 11.29 | 2026-05-07 13:28 | Ignored (`.gitignore:4`) | **JUNK** |
| `.vscode/` | DIR | VS Code `settings.json` (4 lines) | 1 | 0.00 | 2026-04-11 11:12 | 2026-05-24 (tracked) | SUPPORTING |
| `backend/` | DIR | FastAPI app (`app/`), `fda_drugs.json` (`data/`), `requirements.txt`, `.env` (empty), `.venv/` (1.01 GB), `app/data/` (13.4 GB PDBbind + receptors) | 100,412 | 14,441.58 | 2026-05-22 16:16 | 2026-05-24 (tracked; modified; `.venv`, `.env`, `app/data/`, `gnn_model.pt` ignored; `models/`, `applicability_domain.py`, `vina_bridge.py` untracked) | **CORE** (contains JUNK `.venv/`, DEAD utils) |
| `dataset/` | DIR | Live backend runtime outputs (`test_results/`, 65 run dirs) and uploaded ZIP/PDB staging (`_uploaded/`) | 13,975 | 17.68 | 2026-04-15 11:30 | Ignored (`.gitignore:13`) | **CORE (runtime storage)** |
| `datasets/` | DIR | Raw `pdbbind_raw/P-L.tar.gz` archive (already extracted to `backend/app/data/pdbbind/`) | 1 | 3,185.52 | 2026-04-09 14:51 | Ignored (`.gitignore:12`) | **DUPLICATE / ARCHIVE (unreferenced)** |
| `docs/` | DIR | `images/` with 5 unreferenced PNG screenshots (`media__*.png`) | 5 | 0.88 | 2026-05-31 20:42 | Untracked | **DEAD** (now holds this `AUDIT_REPORT.md`) |
| `frontend/` | DIR | React 19 + Vite 8 + TypeScript + Tailwind v4 UI (`src/`, `dist/`, `node_modules/`) | 11,608 | 160.74 | 2026-04-17 15:40 | 2026-05-24 (tracked; `dist/`, `node_modules/` ignored) | **CORE** |
| `pics/` | DIR | 17 desktop screenshots (`Screenshot (446).png` – `(462).png`) | 17 | 8.27 | 2026-09-21 19:22 | Untracked | SUPPORTING (unreferenced) |
| `real_model/` | DIR | Full git clone of upstream **DiffSBDD** repo (mostly `.git/objects/pack`, 113 MB); no checkpoint file | 77 | 114.59 | 2026-04-11 19:45 | Ignored (`.gitignore:10-11`) | **DEAD** |
| `scripts/` | DIR | Data preprocessing, training, evaluation, Vina wrappers, and `results/` JSON/CSV | 24 | 0.20 | 2026-09-22 15:38 | 2026-05-24 (tracked; `train_gnn.py` modified; 8 scripts + `results/` untracked) | **CORE** (benchmark/prep; `build_dataset.py` empty/dead) |
| `tools/` | DIR | Windows AutoDock Vina binary (`tools/vina/vina.exe`, v1.2.7) | 1 | 1.18 | 2026-09-22 12:18 | Untracked | **CORE** (local docking binary) |
| `.gitignore` | FILE | Git ignore rules (19 lines) | 1 | 0.00 | 2026-05-24 23:03 | 2026-05-24 (tracked) | CORE |
| `check_all.py` | FILE | Smoke test feeding random dummy dicts to `generator` & `evaluator` | 1 | 0.00 | 2026-04-14 14:30 | 2026-05-24 (tracked) | **JUNK / DEAD** |
| `check_gpu.py` | FILE | 10-line `torch.cuda.is_available()` check | 1 | 0.00 | 2026-05-09 12:31 | 2026-05-24 (tracked) | **JUNK / DEAD** |
| `CITATION.cff` | FILE | Citation metadata (placeholder ORCID `0000-...`, wrong author spelling `Reyashanth`) | 1 | 0.00 | 2026-09-21 20:01 | Untracked | SUPPORTING |
| `COVER_LETTER_JCHEMINF.md` | FILE | Cover letter draft to *J. Cheminformatics* (contradicts `README.md`, cites unbacked DOI/R²) | 1 | 0.01 | 2026-09-22 15:25 | Untracked | SUPPORTING |
| `JOURNAL_SUBMISSION_STRATEGY.md` | FILE | Journal tier plan (still quotes stale `R² = 0.9910`) | 1 | 0.01 | 2026-09-21 20:21 | Untracked | SUPPORTING |
| `manuscript_jcheminf.tex` | FILE | LaTeX draft for *J. Cheminformatics* (contains unbacked metrics, wrong data/method descriptions) | 1 | 0.02 | 2026-09-22 15:24 | Untracked | SUPPORTING |
| `MOL-X_DOCUMENT.md` | FILE | Older IEEE Access draft (reports `R² = 0.74`, cites underwater acoustics paper `[18]`) | 1 | 0.03 | 2026-10-08 14:45 | Untracked | **DUPLICATE / STALE** |
| `MOL-X_Research_Paper_Draft.md` | FILE | Markdown draft mirroring `manuscript_jcheminf.tex` | 1 | 0.04 | 2026-09-22 15:08 | Untracked | **DUPLICATE** (of `.tex`) |
| `pics.zip` | FILE | Compressed zip of `pics/` (18 entries: `pics/` + same 17 PNGs) | 1 | 7.16 | 2026-09-21 19:22 | Untracked | **DUPLICATE / JUNK** |
| `README.md` | FILE | Project README (reports stale `0.74`, hardcoded `45,210+`, `Reyashanth`) | 1 | 0.01 | 2026-09-21 20:02 | 2026-05-24 (tracked, modified) | SUPPORTING |
| `Samsung_SFT_Application_Answers.md` | FILE | Non-paper hackathon/competition application answers | 1 | 0.01 | 2026-05-31 20:56 | Untracked | **JUNK / UNRELATED** |
| `test_ibu.pdbqt` | FILE | Scratch ibuprofen ligand PDBQT from Vina debugging | 1 | 0.00 | 2026-09-22 15:43 | Untracked | **JUNK / DUPLICATE** |
| `test_ibuprofen.pdbqt` | FILE | Byte-identical copy of `test_ibu.pdbqt` | 1 | 0.00 | 2026-09-22 15:42 | Untracked | **JUNK / DUPLICATE** |
| `test_ibu_out.pdbqt` | FILE | Scratch Vina docked output for ibuprofen | 1 | 0.01 | 2026-09-22 15:43 | Untracked | **JUNK** |
| `test_pareto.py` | FILE | 21-line manual curl script hitting `127.0.0.1:8000/pareto` | 1 | 0.00 | 2026-05-07 19:17 | 2026-05-24 (tracked) | **JUNK / DEAD** |

### Sub-module Size Breakdown (`backend/`)
- `backend/.env`: 1 file, `0 B` (empty) — **JUNK**
- `backend/.venv/`: 33,463 files, `1,012.61 MB` (missing `meeko`, unused when running with system Python) — **JUNK / DUPLICATE**
- `backend/app/`: 66,946 files, `13,428.96 MB` (dominated by `backend/app/data/pdbbind/general-set/`)
- `backend/data/`: 1 file (`fda_drugs.json`, `479 B`) — **CORE** (used by `similarity_engine.py:26-82`)
- `backend/requirements.txt`: 1 file, 11 lines, unpinned, missing `meeko`, `gemmi`, `psutil` — **CORE (incomplete)**

### Proof for Files Classified DEAD / JUNK / DUPLICATE

Grep results across all source/doc files (excluding `.git`, `node_modules`, `.venv`, `__pycache__`, `pdbbind`, `dist`, `pics`, `dataset`, `datasets`, `real_model`, binary files):

| File / Folder | Classification | Grep / Hash Proof |
| --- | --- | --- |
| `test_ibu.pdbqt`, `test_ibuprofen.pdbqt`, `test_ibu_out.pdbqt` | JUNK / DUPLICATE | `GREP 'test_ibu': 0 hits`. SHA-256: `test_ibu.pdbqt` = `ac973b568fd2c8c6` == `test_ibuprofen.pdbqt` = `ac973b568fd2c8c6` (both `1,672 B`). |
| `check_all.py` | JUNK / DEAD | `GREP 'check_all': 0 hits`. Uses `random.uniform` dummy data (`check_all.py:18-24`). |
| `check_gpu.py` | JUNK / DEAD | `GREP 'check_gpu': 0 hits`. |
| `test_pareto.py` | JUNK / DEAD | `GREP 'test_pareto': 0 hits`. |
| `pics.zip` | DUPLICATE / JUNK | `GREP 'pics.zip': 0 hits`. Zip contains exact 17 PNG filenames matching `pics/`. |
| `Samsung_SFT_Application_Answers.md` | JUNK / UNRELATED | `GREP 'Samsung_SFT': 0 hits`. |
| `docs/images/media__*.png` (5 files) | DEAD | `0 hits` across `README.md`, `MOL-X_DOCUMENT.md`, `MOL-X_Research_Paper_Draft.md`, `manuscript_jcheminf.tex`, `Samsung_SFT_Application_Answers.md`. |
| `backend/app/data/zinc_sample.smi` | JUNK (0 B) | `0 B` empty file; `GREP 'zinc_sample': 0 hits`. |
| `scripts/build_dataset.py` | DEAD (0 B) | `0 B` empty file; `GREP 'build_dataset': 0 hits`. |
| `backend/app/utils/applicability_domain.py` | DEAD | `0 refs` in all `.py/.ts/.tsx/.js/.jsx` files (contradicting paper claims that AD is integrated into the live pipeline). |
| `backend/app/utils/dataset_builder.py` | DEAD | `0 refs` in code (superseded by `scripts/preprocess_pdbbind.py`). |
| `backend/app/utils/pdb_parser.py` | DEAD | `0 refs` in code (`main.py:173` defines its own `parse_pdb_content()`). |
| `backend/app/real_generate.py` | DEAD | `0 refs` in code. Points to missing `real_model/crossdocked_fullatom_cond.ckpt`. |
| `backend/app/utils/diffusion_simulator.py` | DEAD | Only referenced in `scripts/verify_model.py:74`, which tries `from diffusion_simulator import generate_molecules` — **that function does not exist** (file defines `simulate_diffusion_generation`). |
| `scripts/diffusion_simulator.py` | DEAD / UNINTEGRATED | File header says `"REPLACE your existing diffusion_simulator.py with this."` — never copied in. |
| `backend/app/models/scaler.pkl` | UNUSED AT INFERENCE | Saved by `scripts/train_gnn.py:237`; never loaded by `backend/app/models.py` (which uses hardcoded mock arrays at lines 124-125). |
| `real_model/` | DEAD | Only ref in code is dead `backend/app/real_generate.py:5`. It is a cloned DiffSBDD repo (`real_model/README.md:1-15`) with no `.ckpt` weights. |
| `datasets/pdbbind_raw/P-L.tar.gz` | DUPLICATE / ARCHIVE | `GREP 'P-L.tar.gz': 0 hits`, `GREP 'pdbbind_raw': 0 hits`. |
| `.venv/` (root) | JUNK | Missing `uvicorn` (`ModuleNotFoundError`); redundant with system Python and `backend/.venv/`. |
| `backend/.venv/` | JUNK / DUPLICATE | Missing `meeko` (`ModuleNotFoundError`); 1.01 GB. System Python 3.14.3 has all deps including `meeko`. |
| `backend/app/data/receptors/*.pdbqt` (7 non-1HVR copies) | **DUPLICATE / INTEGRITY BUG** | All 8 files (`1HVR`, `1IEP`, `1J3I`, `1X70`, `2B8L`, `2NSD`, `6LU7`, `7LI3`) are `119,259 B`, **`sha256=7931dcd58bcb66e1`**. Every disease target docks against HIV-1 protease `1HVR`. |

---

## Part 2: `dataset/` vs `datasets/`

**Verdict: OPPOSITE of your assumption.**
- **`dataset/` (singular): USED (actively read and written by the live FastAPI backend).**
- **`datasets/` (plural): NOT USED by any code in the repository.**

### 1. Full Contents & Sizes

**`dataset/` (13,975 files, `18,542,303 B` = `17.68 MB`, git-ignored):**
- `dataset/_uploaded/upload.zip` (`123,843 B`)
- `dataset/_uploaded/extracted/pdbfiles/5R7Y.pdb` (`265,923 B`), `6LU7.pdb` (`239,112 B`)
- `dataset/test_results/evaluation_results.json` (`2,683 B`), `generated_data.csv` (`10,886 B`)
- `dataset/test_results/`: **65 run directories** — 43 `Project_MOLX_*` dirs (2026-04-16 through **`Project_MOLX_20261224_103635`**, created today during the live run) and 22 `run_*` dirs (2026-04-14 to 2026-04-16). Each typically holds `original_dataset/{train,test,val}.csv`, `test_results/generated_data.csv`, `performance/evaluation_results.json`, and `3d_structures/` (~200 `.sdf` files). Total generated CSV rows across all 65 files: **13,850 rows**.

**`datasets/` (1 file, `3,340,256,670 B` = `3,185.52 MB` = `3.11 GiB`, git-ignored):**
- `datasets/pdbbind_raw/P-L.tar.gz` (`3,340,256,670 B`)

*(The actual preprocessed/raw training data read by scripts lives in a **third** location: `backend/app/data/pdbbind/general-set/` and `backend/app/data/processed_dataset/training_data.csv`.)*

### 2. Repo-Wide Grep Evidence for `dataset/` and `datasets/`

Command: Python regex scan over all non-binary, non-ignored repo files (`backend`, `scripts`, `tools`, `frontend`, docs, configs, `.env`, `README`, manuscripts).

```
Total path-style hits for dataset/ or datasets/: 11
  .gitignore:12: datasets/
  .gitignore:13: dataset/
  backend/app/main.py:938:  RESULTS_DIR = Path(os.path.dirname(__file__)).parent.parent / "dataset" / "test_results"
  backend/app/main.py:1183: tmp_dir = Path(os.path.dirname(__file__)).parent.parent / "dataset" / "_uploaded"
  backend/app/main.py:1241: tmp_dir = Path(os.path.dirname(__file__)).parent.parent / "dataset" / "_uploaded" / "raw"
  backend/app/main.py:1398: # Save to dataset/test_results/generated_data.csv
  backend/app/main.py:1546: """Download the generated_data.csv from dataset/test_results/."""
  (remaining 4 hits were frontend route name 'datasets' and dataset_summary.json)

GREP 'P-L.tar.gz':  0 hits -> []
GREP 'pdbbind_raw': 0 hits -> []
```

Path resolution check on `backend/app/main.py:938`:
- `__file__` = `mol-x/backend/app/main.py`
- `os.path.dirname(__file__)` = `mol-x/backend/app`
- `.parent` = `mol-x/backend`
- `.parent.parent` = **`mol-x/` (repo root)**
- So `RESULTS_DIR` resolves directly to **`mol-x/dataset/test_results`**.

### 3. Duplicate Check (`dataset/` vs `datasets/`)
**Zero file-level duplicates.** `datasets/` holds a single 3.34 GB `.tar.gz` archive (`P-L.tar.gz`). `dataset/` holds extracted/generated CSV, JSON, SDF, PDB, and a 124 KB `upload.zip`. (Full SHA-256 of the 3.34 GB tarball was skipped for speed; file type/size/purpose are disjoint.) However, `P-L.tar.gz` is functionally redundant with `backend/app/data/pdbbind/general-set/` (16,722 extracted PDBbind complex directories across `1981-2000` [1,111], `2001-2010` [5,691], and `2011-2019` [9,920]).

### 4. Deletion Safety & Paper Impact
- **Do NOT delete `dataset/`** blindly: it is actively written by `/generate-data`, `/evaluate`, `/upload-dataset`, `/upload-raw-files`, and read by `/list-runs`, `/project-mols`, `/project-file`, and `/download-results`. Deleting old run subfolders inside `dataset/test_results/` is safe (it only removes past runs from the UI Projects/Datasets history). Paper data/tables are **not** computed from `dataset/`.
- **`datasets/pdbbind_raw/P-L.tar.gz` (3.19 GB) is safe to delete** from the workspace if you have an external backup or don't plan to re-extract PDBbind. Zero code references it, and deleting it changes **nothing** in the pipeline, data section, or tables.

---

## Part 3: Pipeline Trace (End to End)

MOL-X actually has **two disconnected pipelines** inside `backend/app/main.py`, plus an offline benchmark suite. Critically, the React frontend **only calls Pipeline B** (never `/generate`, `/batch-generate`, `/upload`, `/targets`, `/download-dataset`, or `/molecule/*/properties`).

### Text Architecture Diagram

```
[OFFLINE PREP — scripts/]
  backend/app/data/pdbbind/general-set/1981-2000/ (1,111 of 16,722 complexes; 2001-2019 ignored)
        │  scripts/preprocess_pdbbind.py  (extracts 8 pocket floats + RDKit descriptors
        │                                  + HEURISTIC binding_affinity_approx, NOT pKd!)
        ▼
  backend/app/data/processed_dataset/training_data.csv (1,111 rows, 919 unique SMILES)
        │  scripts/train_gnn.py (2-branch MLP "PocketConditionedNet", NOT a GNN;
        │                        random 85/15 split, 28.1% SMILES val leakage)
        ▼
  backend/app/models/{gnn_model.pt, model_config.json, scaler.pkl [NEVER LOADED]}

[LIVE PIPELINE A — /generate, /batch-generate (NOT CALLED BY FRONTEND!)]
  Disease key ──► SCAFFOLDS[type] + random FUNCTIONAL_GROUPS string concat (main.py:322-375)
        │         (NO VAE! Falls back to 6 hardcoded approved drugs on sanitize error)
        ▼
  RDKit calculate_properties() (main.py:254)
        │
        ▼
  vina_bridge.score_binding_with_provenance(smiles, disease) (main.py:382-383)
        │  └─► tools/vina/vina.exe against backend/app/data/receptors/<PDB>_receptor.pdbqt
        │      [BUG: ALL 8 receptor PDBQTs are identical copies of 1HVR HIV-1 protease!]
        │      [FALLBACK: RDKit empirical formula on any Vina failure]
        ▼
  models.score_molecules_with_gpu(smiles_list, disease) (main.py:501-516)
        │  [MOCK: hash-derived fake pocket features + hardcoded mean/std, ignoring scaler.pkl!]
        │  Blends: final_aff = 0.7 * nn_aff + 0.3 * vina_or_fallback_aff
        ▼
  Sort by binding_affinity ──► random SA score (main.py:415) ──► JSON / CSV

[LIVE PIPELINE B — CALLED BY REACT FRONTEND (DataParadigmPage, HybridLabPage, etc.)]
  Upload ZIP/raw or /upload-dataset-demo ──► data_loader.load_dataset_folder()
        │  [SILENT FALLBACK: missing splits or PDB files filled with 20-drug pool + random.gauss(7.5, 2.0)!]
        ▼
  /train-model (main.py:1325) ──► asyncio.sleep(2.5) ──► DiffusionGenerator.train()
        │  MolecularVAE (5D tabular MLP, hidden=128, latent=32D, beta=1.0 sum-MSE+sum-KL, 80 ep)
        │  [FAKE GPU LABEL: hardcodes result["device"] = "cuda:0 (NVIDIA GTX 1660 Ti)" at main.py:1348!]
        ▼
  /generate-data (main.py:1363) ──► asyncio.sleep(2.0) ──► DiffusionGenerator.generate()
        │  z ~ N(0,I) -> decode 5 floats -> pick top-5 closest MW + uniform(0,50) noise
        │  from HARDCODED 30-SMILES SCAFFOLD_POOL (generator.py:104-135, 577-605)
        │  [PROPERTY MISMATCH: blends 0.6*RDKit(scaffold) + 0.4*VAE_float; keeps VAE binding_score!]
        ▼
  Saves dataset/test_results/generated_data.csv
        │
        ├─► /evaluate (main.py:1430) ──► evaluator.evaluate_datasets() (RF & GBR, 4-way split)
        │     Saves dataset/test_results/Project_MOLX_<ts>/ (+ 200 SDFs)
        ├─► /hybridize (main.py:1600) ──► Linear interp in 32D latent of 5D props -> same 30 SMILES
        ├─► /evolve (main.py:1628)    ──► Random Gaussian hill-climb (8 cand/step) -> same 30 SMILES
        ├─► /admet/{smiles}           ──► Rule-based BOILED-Egg/heuristic screening (admet_predictor.py)
        ├─► /similarity/{smiles}      ──► Tanimoto vs 6 hardcoded drugs in backend/data/fda_drugs.json
        └─► /pareto (main.py:1683)    ──► pareto_optimizer.optimize_payload()
              [NOT true NSGA-II: no crowding distance, no crossover, no rank sort beyond front 0]
              [Calls rdkit_utils.compute_molecule_properties(): HARDCODES target="cancer", labels TPSA as "sa"]
```

### Stage-by-Stage Audit Table

| Stage | File & Function/Class | Inputs | Outputs | Key Hyperparams | Data Files Read | Stubs / Fallbacks / Bugs |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Preprocessing | `scripts/preprocess_pdbbind.py:main()` | Raw PDBbind folders | `training_data.csv`, `dataset_summary.json` | Year folders `1981-2000`..`2011-2019` | `backend/app/data/pdbbind/general-set/` | **BUG:** Only `1981-2000` got processed (1,111 rows); `binding_affinity_approx = -5.0 - 4*QED - 0.5*min(logP,3)` (L137) is a heuristic, **NOT** experimental PDBbind pKd. |
| 2. GNN/Scorer Training | `scripts/train_gnn.py:PocketConditionedNet` | 8 pocket floats + 256-bit Morgan FP | `gnn_model.pt`, `model_config.json`, `scaler.pkl` | `hidden=512`, `dropout=0.3`, `lr=1e-3`, `epochs=80`, `patience=15`, `seed=42` | `training_data.csv` | **MISNOMER:** 2-branch MLP, **not a GNN**. Predicts RDKit descriptors + heuristic formula. Random 85/15 split leaks 28.1% val SMILES. |
| 3. Data Loading (API) | `backend/app/utils/data_loader.py:load_dataset_folder()` | Uploaded ZIP / raw files / `"__demo__"` | `{"train", "test", "val"}` dicts | Demo sizes: 200/50/50 | `dataset/_uploaded/` | **SILENT FAKE DATA:** Missing splits or PDB files auto-fill from 20-drug `DRUG_SMILES_POOL` with `binding_score = random.gauss(7.5, 2.0)` (L164, L190, L246). |
| 4. VAE (API) | `backend/app/utils/generator.py:MolecularVAE`, `DiffusionGenerator` | 5 floats `[MW, LogP, QED, BS, Lip]` | 5 decoded floats + scaffold-pool SMILES | `latent=32`, `hidden=128`, `lr=1e-3`, `epochs=80`, `batch<=64`, `beta=1.0` (sum) | In-memory `_paradigm_state` | **CRITICAL:** Not a molecular generator — picks from hardcoded 30-SMILES `SCAFFOLD_POOL` via 1D MW diff + `random.uniform(0,50)` (L597). Blends `0.6*RDKit + 0.4*VAE` so numbers don't match SMILES. Docstring falsely calls it "diffusion". No seed set. |
| 5. RDKit Filters | `backend/app/utils/rdkit_utils.py:compute_molecule_properties()` | RDKit `Mol` | Props dict | Ro5: `MW<=500, LogP<=5, HBD<=5, HBA<=10` | None | **MISLABELED:** `"sa": round(tpsa, 1)` (L42) stores TPSA as synthetic accessibility! Hardcodes `target="cancer"` (L25). Fallback `-8.0 - 3.5*QED` (L31). |
| 6. Pareto / "NSGA-II" | `backend/app/utils/pareto_optimizer.py:pareto_optimize()` | `seed_smiles` | `population`, `pareto_front`, `top_candidates` | `generations=12`, `pop_size=30`, mut rate `0.3` | None | **NOT NSGA-II:** Missing crowding distance, crossover, and multi-front ranking. Mutations are random add/remove single atom (C/N/O/F). Infeasible mols become `inf`. **No hypervolume/spread metrics.** |
| 7. "Physics-aware" Scoring | `backend/app/models.py:score_molecules_with_gpu()` | SMILES list, disease string | `nn_qed`, `nn_logp`, `nn_affinity`, `nn_lipinski_prob` | `0.7*nn + 0.3*vina` (`main.py:508`) | `gnn_model.pt` | **MOCK INPUT:** Invents pocket vector from `sum(ord(c) for c in disease)` (L112-121); ignores `scaler.pkl` (L124-125). Never called by frontend. |
| 8. Docking (Vina) | `backend/app/utils/vina_bridge.py` + `scripts/vina_score.py` | SMILES, target key | `binding_affinity`, `binding_score_method`, error | `exhaustiveness=8`, `num_modes=3`, timeout 120 s | `tools/vina/vina.exe`, `backend/app/data/receptors/*.pdbqt` | **CRITICAL:** All 8 receptor PDBQTs are identical copies of `1HVR`! `redocking_validation.py:99-103` assigns `+0.000` charge to all receptor atoms and strips all HETATM. `live_generation_test.json` shows `0/50 (0.0%)` Vina success (stale pre-meeko run). |
| 9. Evaluation (API) | `backend/app/utils/evaluator.py:evaluate_datasets()` | orig train/test, gen train | 4-way R²/RMSE/acc, PCA, adv clf, stats | RF(100, d=10), GBR(100), `seed=42` | In-memory | Splits `gen` sequentially `[:0.8]`/`[0.8:]` (L135-138). Predicts heuristic `binding_score`. |
| 10. ADMET & Similarity | `admet_predictor.py`, `similarity_engine.py` | Single SMILES | Rule flags / top-N Tanimoto | BOILED-Egg cutoffs; ECFP4 2048-bit | `backend/data/fda_drugs.json` (6 drugs!) | Rule-based heuristics only; FDA library has only **6 drugs** (`Aspirin`, `Paracetamol`, `Ibuprofen`, `Caffeine`, `Morphine`, `Metformin`). |
| 11. API (FastAPI) | `backend/app/main.py` | HTTP | JSON / CSV / SDF | Port 8000 | `dataset/test_results/` | **HARDCODED LIES:** `main.py:1348` overwrites `device` with `"cuda:0 (NVIDIA GTX 1660 Ti)"`; `/telemetry` (L994-999) fakes `70-95%` GPU load; `KNOWN_DRUGS` Lisinopril SMILES has `CCCl` alkylating group (L1569); `applicability_domain.py` is **never imported**. |
| 12. Frontend (React) | `frontend/src/pages/*.tsx` | User actions | Charts, 3Dmol, tables | Port 5173 | Fetches `127.0.0.1:8000` | `DashboardPage.tsx:89-91` hardcodes `45210+` molecules & `94%` accuracy. Never calls `/generate`, `/upload`, `/targets`, `/batch-generate`. |

---

## Part 4: Benchmark Inventory and Verification

### Existing Benchmarks (Code & Raw Files)
1. **4-Way Cross-Domain ML Benchmark** (`scripts/statistical_analysis.py` → `scripts/results/statistical_analysis.json`):
   - Model: `RandomForestRegressor(n_estimators=100, random_state=42)` (note: NOT 4 models — it's 1 model class trained/evaluated in 4 train→test directions: Real→Real, Gen→Gen, Real→Gen, Gen→Real).
   - Task: Predict heuristic `binding_affinity_approx` from `[MW, LogP, QED, lipinski_pass]`.
   - Split: 80/20 random row permutation (`seed=42`, `N_train=888`, `N_test=223`; **55/223 test rows share canonical SMILES with train!**).
   - Bootstrap: 1,000 resamples of test sets only. Significance tests (`wilcoxon`, `ttest_rel`) wrongly applied **to the 1,000 bootstrap samples** (pseudo-replication → `p_value: 0.0`).
2. **MOSES-style Generative Metrics** (`scripts/evaluate_baselines.py` → `scripts/results/baseline_metrics.{json,csv}`):
   - Computes Validity, Uniqueness, Novelty, Lipinski filter, IntDiv, Property-KL (MW, LogP, QED). **No FCD** (explicitly noted as missing). **No SA, no QED mean, no Scaffold Diversity, no SNN, no Frag.**
   - **FATAL BUG:** `evaluate_baselines.py:178` samples `training_smiles` directly instead of calling the generator!
3. **Ablation Study** (`scripts/ablation_study.py` → `scripts/results/ablation_study.json`):
   - Sequential 50/50 split (`seed=42`, `82/555` eval rows leak SMILES). Predicts continuous raw 5D VAE output `x[:, 3]` (no scaffold pool!). Uses `mean` MSE+KL loss, whereas production `generator.py` uses `sum`. `(d) No NSGA-II` is `"N/A — see note"`.
4. **Interpolation Benchmark** (`scripts/interpolation_benchmark.py` → `scripts/results/interpolation_benchmark.json`):
   - 50 pairs × 11 α steps (`seed=42`). **FATAL BUG:** `backend/app/models/vae_model.pt` does not exist — ran on **untrained random weights**.
5. **Vina Redocking Validation** (`scripts/redocking_validation.py` → `scripts/results/redocking_validation.json`):
   - Single complex (`1HVR` / `XK263`, `exhaustiveness=16`). Reports `vina_score_kcal_mol = -11.68`, `redocking_rmsd_hungarian_angstrom = 0.5238`, `centroid_displacement_angstrom = 0.1325`. **Bugs:** started from native crystal coords despite JSON note claiming fresh RDKit embed; `crystal_heavy_atoms=46` vs `docked_heavy_atoms=48`; Hungarian assignment ignores element types; receptor PDBQT has `+0.000` charge on every atom.
6. **Live 50-Molecule Vina Test** (`scripts/live_generation_test.py` → `scripts/results/live_generation_test.json`):
   - Shows `vina_docking_count = 0`, `rdkit_fallback_count = 50` (`0.0%` Vina success; stale run from prior to the `meeko` patch in `scripts/vina_score.py`).
7. **PocketConditionedNet Validation** (`scripts/train_gnn.py` → `backend/app/models/model_config.json`):
   - `QED R²=0.7385`, `LogP R²=0.7817`, `Binding Affinity (approx) R²=0.7865`, `Lipinski R²=0.6505`. Random 85/15 split leaks 28.1% val SMILES.
8. **Pareto / NSGA-II Quality Metrics:** **NONE.** No hypervolume, IGD, spread, or generational comparison exists.

### Verification Table: Paper Claims vs Raw Outputs

| Claim in Paper | Value in Paper | Value in Raw Logs / Code | Match? | Source File(s) |
| --- | --- | --- | --- | --- |
| Training set size | `N = 1,112` (README, CITATION, DOC); `N = 1,111` (`.tex`, Draft) | `1,111` rows (`919` unique SMILES) | **NO (inconsistent)** | `training_data.csv`, `dataset_summary.json` vs `README.md:20`, `MOL-X_DOCUMENT.md:97` |
| PDBbind subset | `"refined core set ... experimentally confirmed affinities"` (`.tex:130`) | **General Set `1981-2000`**; target is RDKit heuristic formula | **NO (false)** | `scripts/preprocess_pdbbind.py:26,137` vs `manuscript_jcheminf.tex:130` |
| Training mean MW | `285 Da` / `285.4 Da` | **`463.98 ± 305.91 Da`** (median `389.45`) | **NO** | `training_data.csv` vs `manuscript_jcheminf.tex:154`, `MOL-X_DOCUMENT.md:250`, `README.md:182` |
| Generated mean MW | `158.2 ± 18.4 Da` ("FBLD Rule of 3") | UNVERIFIED (no saved benchmark log reports `158.2`) | **UNVERIFIED** | `manuscript_jcheminf.tex:173`, `MOL-X_DOCUMENT.md:213` |
| Molecules synthesized | `45,210+` | `13,850` rows in `dataset/test_results/`; **`45210` is hardcoded in UI** | **NO (hardcoded)** | `DashboardPage.tsx:89` vs `README.md:9`, `Samsung_SFT_Application_Answers.md:24` |
| MOSES sample size | `n = 1,000` | **`n_generated = 100`** (sampled from training set!) | **NO** | `scripts/results/baseline_metrics.json:2` vs `manuscript_jcheminf.tex:133`, `Draft.md:198` |
| Validity / Uniqueness / IntDiv / KL | `100%`, `97.0%`, `0.8881`, `KL=0.1798/0.1911/0.2824` | Exact numbers exist in JSON — **but computed on training set itself!** | **MISLEADING** | `baseline_metrics.json` + `evaluate_baselines.py:178` |
| Novelty | `0.00%` (*"exceeds 84% vs expanded spaces"*) | `0.0` (`84%` has **0 hits** in code/logs) | **PARTIAL / FABRICATED (`84%`)** | `baseline_metrics.json:8` vs `MOL-X_Research_Paper_Draft.md:214` |
| Lipinski compliance | `100%` (README, DOC) / `55.67%` (Draft) | `55.67%` (`baseline_metrics.json`), `56.44%` (`training_data.csv`) | **NO (contradictory)** | `baseline_metrics.json:9` vs `README.md:22`, `MOL-X_DOCUMENT.md:23` |
| Exp 1: Real→Real R² | `0.9969 ± 0.0022` (`.tex`, Draft) / `0.91` (README, DOC) | **`0.9984 ± 0.0003`**, CI `[0.9977, 0.9989]` | **NO (0 hits for `0.9969`)** | `statistical_analysis.json:3,8-14` vs `manuscript_jcheminf.tex:140` |
| Exp 2: Gen→Gen R² | `0.9971 ± 0.0021` (`.tex`, Draft) / `0.88` (README, DOC) | **`0.8696`** (mean `0.8684 ± 0.0166`, CI `[0.8322, 0.8983]`) | **NO (0 hits for `0.9971`)** | `statistical_analysis.json:4,15-21` vs `manuscript_jcheminf.tex:141` |
| Exp 3: Forward R² | `-0.8811` (`.tex`, Draft, Cover) / `0.79` (README, DOC) | **`-0.8811`** (mean `-0.8959 ± 0.1413`, CI `[-1.1856, -0.6385]`) | **YES (`.tex`/Draft)** / NO (README/DOC) | `statistical_analysis.json:5,22-28` |
| Exp 4a: Backward (VAE manifold) | `0.9522` (mean `0.9685 ± 0.0050`, CI `[0.9580, 0.9779]`) | **NOT PRESENT IN ANY RAW FILE** (`0 hits`) | **NO (unbacked)** | `manuscript_jcheminf.tex:143`, `COVER_LETTER_JCHEMINF.md:34` |
| Exp 4b: Backward (deployed) | `0.1961` (mean `0.1819 ± 0.1215`, CI `[-0.0839, 0.3883]`) | **`0.1961`** (`0.1819 ± 0.1215`, CI `[-0.0839, 0.3883]`) | **YES** | `statistical_analysis.json:6,29-35` |
| Backward R² (legacy docs) | `0.74` (README, DOC) / `0.9910 ± 0.0042` (Strategy) | Neither exists in `scripts/results/` | **NO (stale)** | `README.md:23`, `JOURNAL_SUBMISSION_STRATEGY.md:33` |
| Statistical test reported | Wilcoxon BT(4a) vs Baseline, `p < 10^{-6}` | JSON runs **4b vs Forward** (`p=0.0`) & **Baseline vs 4b** (`p=0.0`) on bootstrap resamples | **NO (wrong pair & invalid test)** | `statistical_analysis.json:37-50` vs `manuscript_jcheminf.tex:152` |
| Ablation R² (β=1.0 / anneal / β=0 / 8D / noLN) | `0.3502 / 0.8850 / 0.8842 / 0.3437 / 0.2589` | Exact match in JSON | **YES** (note: leaky split, raw 5D floats) | `scripts/results/ablation_study.json:3-8` |
| Interpolation MW progression | `113.28 -> 116.64 Da`, strictly monotonic | Exact match in JSON — **from UNTRAINED RANDOM WEIGHTS!** | **YES (invalid science)** | `interpolation_benchmark.json` + lines 113-124 |
| Scaffold lookup method | `"cosine-similarity on 5 descriptors"` | 1D `abs(mw - target_mw) + uniform(0,50)` on hardcoded 30 SMILES | **NO (false)** | `generator.py:104-135, 597` vs `manuscript_jcheminf.tex:157` |
| Vina live docking rate | Not disclosed in `.tex`/Draft | `0/50 (0.0%)` in `live_generation_test.json` | **MISSING / STALE** | `scripts/results/live_generation_test.json:5-8` |
| Vina redocking RMSD | Not in `.tex`/Draft | `0.5238 Å` (centroid `0.1325 Å`), **crystal-coord start, atom count 46 vs 48** | **FLAWED** | `scripts/results/redocking_validation.json` |
| Validation accuracy (UI/SFT) | `94%` | Hardcoded literal `value: 94` | **NO (fabricated)** | `DashboardPage.tsx:91`, `Samsung_SFT_Application_Answers.md:24` |

### Missing Standard Baselines (Q2 Reviewer Expectations)

| Category | Exists? | Missing |
| --- | --- | --- |
| Generative model baselines | No | Random/prior sampling, SMILES RNN/LSTM, CharVAE/JT-VAE, REINVENT, MolGAN, GraphGA/STONED |
| Benchmark suites | Partial (buggy proxy) | True MOSES / GuacaMol run on *generated* molecules, FCD (`fcd_torch`), SA score (Ertl & Schuffenhauer `sascorer`), SNN, Frag, Scaff |
| Experimental target prediction | No | Real PDBbind pKd/Ki/IC50 labels (currently only predicting a trivial RDKit linear formula!) |
| Multi-objective optimization baselines | No | True NSGA-II (crowding distance + crossover), Random Search, BO, hypervolume / IGD / spread |
| Docking validation | Partial (flawed) | Proper target-specific prepared receptor PDBQTs (not 8 copies of `1HVR`), multi-target redocking from randomized 3D conformers, element-aware symmetry-corrected RMSD, enrichment factor / AUROC vs decoys (e.g., DUD-E) |
| Robustness & statistics | No | Multiple independent training seeds (mean ± std across ≥5 seeds; currently single `seed=42`), scaffold/temporal splits (currently random row split with SMILES leakage), valid paired test on held-out molecules (not bootstrap resamples) |
| Ablation completeness | Partial | Production-matching loss reduction (`sum` vs `mean`), scaffold-pool-included ablation, `(d) No NSGA-II` measured quantitatively |

---

## Part 5: Hallucination / Integrity Check

1. **Numbers/Claims with Zero Source in Code or Logs:**
   - Backward Transfer `0.9522` / `0.9685 ± 0.0050`, Exp 1 `0.9969`, Exp 2 `0.9971`, legacy `0.74`, legacy `0.9910`, `"novelty exceeds 84%"`, `"45,210+"` (UI literal only), `"94% ML accuracy"` (UI literal only), `"201 generated molecules"` (`MOL-X_DOCUMENT.md:275`), `"158.2 ± 18.4 Da"` and `"285 Da"` training mean MW.
   - **Zenodo DOI `10.5281/zenodo.10845219`** (`manuscript_jcheminf.tex:187`, `COVER_LETTER_JCHEMINF.md:45`, `MOL-X_Research_Paper_Draft.md:330`): `0` hits in code; `CITATION.cff:15` still has placeholder ORCID `0000-0000-0000-0000`. **UNVERIFIED** (network-off audit) — strongly appears fabricated/placeholder and MUST be verified or removed immediately.
   - **GitHub URL conflict:** `reyashwanthreddy343/mol-x` (`README.md:59`, `CITATION.cff:7`) vs `reyashwanthreddy343-byte/MOL-X` (`manuscript_jcheminf.tex:182`, `COVER_LETTER_JCHEMINF.md:44`, `Draft.md:323`).
   - **Author spelling conflict:** `"Reyashanth Reddy"` (`README.md:192`, `CITATION.cff:11`) vs `"Y. Reyashwanth Reddy"` (`manuscript_jcheminf.tex:23`, `COVER_LETTER_JCHEMINF.md:54`, `Draft.md:12`).

2. **Hardcoded / Fake / Simulated Values Presented as Real:**
   - `backend/app/main.py:1348`: `result["device"] = "cuda:0 (NVIDIA GTX 1660 Ti)"` — even though PyTorch is `2.10.0+cpu` (`torch.cuda.is_available() == False`)!
   - `backend/app/main.py:994-999`: `/telemetry` returns `random.uniform(70.0, 95.0)` GPU load and `30-60%` CPU load when `nvidia-smi` fails.
   - `backend/app/main.py:1344, 1378`: artificial `asyncio.sleep(2.5)` and `asyncio.sleep(2.0)` to fake compute duration for UI widgets.
   - `backend/app/models.py:112-125`: hash-derived fake pocket features (`sum(ord(c) for c in disease)`) and hardcoded scaling arrays.
   - `backend/app/utils/data_loader.py:164, 190, 246`: `random.gauss(7.5, 2.0)` / `random.uniform(4, 12)` binding scores on missing splits or PDB uploads.
   - `backend/app/main.py:415`: `sa_score` includes `+ random.uniform(0, 2)`.
   - `backend/app/utils/rdkit_utils.py:42`: `"sa": round(tpsa, 1)` (TPSA disguised as SA score).
   - `frontend/src/pages/DashboardPage.tsx:89, 91`: hardcoded `45210` molecules and `94%` validation accuracy.

3. **Unvalidated Molecules / Chemical Correctness Bugs:**
   - `generator.py:296-300` blends `0.6*RDKit + 0.4*VAE` — reported MW/LogP/QED **do not belong to the returned SMILES**.
   - `backend/app/main.py:1569`: demo `KNOWN_DRUGS` entry for **Lisinopril** contains `CCCl` (a reactive chloroethyl alkylating agent) instead of lysine!
   - `backend/app/utils/pareto_optimizer.py:59-61`: random `RWMol` single-atom bond attachment doesn't check valence before adding bonds (my quick test on benzene threw RDKit `Pre-condition Violation: attempt to add self-bond` on the Python prototype / unsanitized states rely on `try/except`).
   - `generator.py:104-135`: generates zero novel chemistry — strictly replays 30 hardcoded drug SMILES (100% lookup).
   - `main.py:338-340`: string concatenation (`scaffold + fg`) can silently fail RDKit sanitization and fall back to 6 hardcoded drugs (`main.py:364-371`).

4. **Data Leakage Risks (Measured Directly on `training_data.csv`):**
   - `1,111` rows, `1,111` unique `pdb_id`, **`919` unique canonical SMILES**, **`488` unique Murcko scaffolds**.
   - `scripts/statistical_analysis.py` (80/20 random row split, `seed=42`): `0` row-ID overlap, **`47` overlapping canonical SMILES affecting `55/223` (`24.7%`) test rows**, **`60` overlapping Murcko scaffolds**.
   - `scripts/ablation_study.py` (sequential 50/50 split): **`50` overlapping canonical SMILES affecting `82/555` (`14.8%`) eval rows**.
   - `scripts/train_gnn.py` (85/15 random split, `seed=42`): **`43` overlapping canonical SMILES affecting `47/167` (`28.1%`) val rows**.
   - **No scaffold split, no temporal split, no protein-family split.** Also **target leakage by construction**: predicting a deterministic formula of `MW`, `LogP`, `QED`, `rings` using `MW`, `LogP`, `QED`, `lipinski_pass` as inputs (hence `R² = 0.9984`).

5. **Reproducibility Audit:**
   - Environment observed: `Python 3.14.3`, `PyTorch 2.10.0+cpu` (`CUDA: False`), `RDKit 2026.03.1`, `scikit-learn 1.8.0`, `scipy 1.17.1`, `numpy 2.4.6`, `pandas 3.0.3`.
   - `backend/requirements.txt`: **zero pinned versions**, missing `meeko`, `gemmi`, `psutil`.
   - No `Dockerfile`, `conda environment.yml`, or `pyproject.toml`.
   - `backend/app/utils/generator.py` sets **no random seed**; `pareto_optimizer.py` sets **no seed**; `main.py:_run_generation` uses unseeded `random.sample`.
   - `backend/app/models/vae_model.pt` does not exist.
   - `scripts/verify_model.py:74` crashes importing missing `generate_molecules`.
   - A stranger cloning this repo **cannot** reproduce the paper numbers (also because `training_data.csv`, `gnn_model.pt`, `dataset/`, and `datasets/` are git-ignored!).

6. **"Physics-Aware" Claim vs Actual Code:**
   - **Claimed:** "Physics-Aware Biomolecular Simulation Engine", "diffusion-inspired", "AutoDock Vina physics-based docking", "GNN", "NSGA-II", "multi-tier Applicability Domain".
   - **Actually implemented:**
     - **Force field:** RDKit `ETKDGv3` + `UFFOptimizeMolecule` (in `vina_score.py:144-150`) and `MMFFOptimizeMolecule` (only in `/sdf` viewer `main.py:748` and `rdkit_utils.py:62`) — geometry embedding only, **no energy filtering or scoring**.
     - **Docking:** AutoDock Vina v1.2.7 binary works locally for simple ligands *after* the meeko fix, **but** all 8 target receptors are identical copies of `1HVR`, receptor PDBQTs have zero partial charges (`+0.000`), and `live_generation_test.json` still records `0/50` Vina hits.
     - **Binding score formulas (3 conflicting heuristics in repo!):**
       1. `scripts/preprocess_pdbbind.py:137`: `-5.0 - 4*QED - 0.5*min(logP, 3)`
       2. `scripts/vina_score.py:82-83`: `-0.5*(MW/100) - 0.8*logP + 0.6*rings - 3.5 - 0.1*HBD - 0.05*HBA`
       3. `manuscript_jcheminf.tex` Eq. (1): `γ0 + γ1*LogP + γ2*N_rings - γ3*(MW/100)`
     - **Overclaim verdict:** Calling this a "physics-aware biomolecular simulation engine" or "diffusion model" is **indefensible** at any peer-reviewed venue.

7. **Citations & References Integrity Check:**
   - **`MOL-X_DOCUMENT.md:319` [18] — BLATANTLY WRONG / STRAY:** *F. O. B. da Silva et al., "IARA: An underwater acoustic database," IEEE Access, vol. 13, pp. 120293–120306, 2025, doi: 10.1109/ACCESS.2025.3585467.* Underwater acoustics cited in a drug discovery paper!
   - **`MOL-X_DOCUMENT.md:339` [28]:** Alpaydin (1999) 5×2cv F-test (for classification comparison) — never used in MOL-X.
   - **Conflicting PDBbind citations:** `manuscript_jcheminf.tex:222` cites *Wang et al. 2004, J Med Chem 47(12):2977-2980*, while `MOL-X_DOCUMENT.md:341` cites *Wang et al. 2005, J Med Chem 48(12):4111-4119, doi:10.1021/jm048957q*. `CITATION.cff:44` pairs the 2005 DOI with the 2020 General Set.
   - **Zenodo DOI `10.5281/zenodo.10845219`:** **UNVERIFIED** (network disabled; zero evidence in repo it belongs to MOL-X; strong red flag alongside placeholder ORCID `0000-0000-0000-0000`).
   - **Other refs (`dimasi2016`, `polishchuk2013`, `kitchen2004`, `gomez2018`, `kingma2014`, `decao2018`, `zang2020`, `huang2024`, `schneuing2022`, `francoeur2020`, `polykovskiy2020`, `brown2019`, `bickerton2012`, `jaworska2005`, `congreve2003`):** **UNVERIFIED** offline for exact volume/issue/page/author details, though titles/venues look recognizable. Note: `schneuing2022` (DiffSBDD) was published in *Nature Computational Science* 2024 (`10.1038/s43588-024-00737-x`, visible in `real_model/README.md:5`), not just arXiv 2022.
   - **Cover letter editors (`Rajarshi Guha & Egon Willighagen`):** **UNVERIFIED** current Editors-in-Chief status offline.

---

## Part 6: Q2 Readiness Verdict (Brutal, No Softening)

### 1. Strongest 3 Contributions Genuinely Supported by Evidence
1. **End-to-end interactive full-stack prototype (FastAPI + React + Vite + 3Dmol.js):** Actually runs locally, integrates RDKit 3D SDF conversion, rule-based BOILED-Egg ADMET screening, run-history archiving (`dataset/test_results/`), and interactive UI pages.
2. **Working local AutoDock Vina v1.2.7 + `meeko` integration wrapper (`scripts/vina_score.py` + `backend/app/utils/vina_bridge.py`):** Includes explicit provenance tagging (`binding_score_method`) instead of silent fallback — *once* distinct real receptors are prepared and `live_generation_test.py` is re-run.
3. **Standalone `ApplicabilityDomain` module (`backend/app/utils/applicability_domain.py`) and honest disclosure of poor deployed backward transfer (`R² = 0.1961`, CI `[-0.0839, 0.3883]`) and negative forward transfer (`R² = -0.8811`):** Shows willingness to surface negative results (even though the repo currently buries them behind conflicting numbers in other drafts).

### 2. Weakest 5 Points a Reviewer Will Attack (Ranked by Severity)
1. **No actual molecular generation (Fatal):** A 5D tabular MLP + hardcoded 30-SMILES lookup with 60/40 blended properties cannot produce novel molecules. Calling it a generative drug-discovery engine fails basic scientific scrutiny.
2. **Integrity / fabrication red flags (Fatal):** Four conflicting headline R² numbers across docs, `0.9522`/`0.9969`/`0.9971`/`84%`/`45,210`/`94%` unbacked by raw logs, likely placeholder Zenodo DOI, underwater acoustics citation `[18]`, fake `"NVIDIA GTX 1660 Ti"` device string, simulated telemetry, 8 byte-identical `1HVR` receptor files, and false redocking protocol note.
3. **Circular / invalid evaluation & baselines (Fatal):** `evaluate_baselines.py` samples the training set itself; `interpolation_benchmark.py` runs on random untrained weights; the 4-way benchmark predicts a trivial linear RDKit formula (not experimental PDBbind pKd) with 24.7% SMILES leakage and invalid p-values on bootstrap resamples.
4. **Misrepresented algorithms & dead code (High):** "GNN" is a 2-branch MLP; "NSGA-II" lacks crowding distance, crossover, and multi-front ranking; "SA score" is TPSA (in `rdkit_utils.py`) or `random.uniform` noise (in `main.py`); `applicability_domain.py` is never called; "diffusion" is just VAE prior sampling.
5. **Reproducibility & target-data underutilization (Medium-High):** Only 1,111 of 16,722 PDBbind complexes used; unpinned/incomplete `requirements.txt`; no multi-seed runs; unseeded backend sampling; no comparison against any real generative baseline.

### 3. Novelty Assessment
- **Actually new:** Nothing algorithmically novel. Even the "4-way cross-domain benchmark" is standard synthetic-data utility testing (TSTR: Train-on-Synthetic-Test-on-Real, well known since Esteban et al. 2017 / MOSES / SynthCity), here applied to a trivial RDKit heuristic target.
- **Closest prior methods (all vastly stronger and truly generative):**
  - *SMILES/SELFIES VAEs & CLMs:* Gómez-Bombarelli et al. (2018), JT-VAE (Jin et al., 2018), SELFIES-VAE (Krenn et al., 2020), REINVENT (Olivecrona et al., 2017; Loeffler et al., 2024).
  - *Multi-objective / GA baselines:* GraphGA (Jensen, 2019), STONED (Nigam et al., 2021), GuacaMol (Brown et al., 2019), PMO benchmark (Gao et al., 2022).
  - *3D SBDD (already cloned in `real_model/`!):* DiffSBDD (Schneuing et al., 2024), PMDM (Huang et al., 2024), Pocket2Mol (Peng et al., 2022).
  - *Web-based cheminformatics tools:* SwissADME, MolOpt, Chemformer/REINVENT UIs.

### 4. Probability Estimates (Brutal & Calibrated)

| Outcome | Estimate | Reasoning |
| --- | --- | --- |
| **P(desk reject)** at *J. Cheminformatics* / *JCIM* | **~95–98%** | Zero real molecular generation, zero real baselines, conflicting/missing numbers, no experimental target, fake/unverified Zenodo DOI, software fails core claims upon trivial inspection of GitHub repo. |
| **P(accepted at a Q2 journal as-is)** | **< 1%** | Any competent computational chemistry reviewer opens the repo, reads `generator.py` (`SCAFFOLD_POOL`) and `evaluate_baselines.py` (`rng.choice(training_smiles)`), and recommends immediate rejection (and possibly editorial integrity flag). |
| **P(accepted at a Q2 journal after *this week's* cleanup fixes only)** | **~5–10%** | Removing lies/junk, fixing receptors, and reporting honest numbers eliminates misconduct risk, *but* a 30-SMILES lookup tool with no novel algorithm and no experimental affinity evaluation still lacks publishable Q2 substance. Reaching ~40–60% at Q2 requires **replacing the core generator** (e.g., real SELFIES/SMILES VAE or GraphGA/REINVENT) and evaluating on **real PDBbind pKd** with proper baselines. |
| **P(Q1)** (*J. Cheminformatics*, *JCIM*) | **< 1%** (as-is) / **< 5%** (after 1-week fixes) | Q1 demands real generative novelty or a rigorous, bug-free open-source software tool with benchmarked real-world utility, proper docking, and reproducible comparisons vs strong prior methods. |

### 5. Is the Current Target Journal Realistic?
**No.** *Journal of Cheminformatics* (Q1, IF listed as 8.6 in `JOURNAL_SUBMISSION_STRATEGY.md` — unverified current IF offline) and *JCIM* (Q1) are completely unrealistic for this repo in its current form. Even *BMC Bioinformatics* (Q2) and *Molecular Informatics* (Q2) will reject it unless the generator and evaluation are genuinely rebuilt.

**Ranked list of realistic venues (ordered from best fit *after* fixing integrity + rebuilding/scoping honestly):**
1. **JOSS (*Journal of Open Source Software*)** — Best fit *only* if reframed strictly as a transparent educational/prototyping web platform with clean tests, pinned deps, fixed receptors, and zero overclaims (requires solid software engineering, not novel ML theory).
2. **ChemRxiv / Zenodo preprint (first!)** — Appropriate for sharing an early working prototype and obtaining community feedback before attempting peer review.
3. **IEEE/ACM student or regional bioinformatics/software engineering conference** — Realistic venue for an undergraduate full-stack cheminformatics prototype once all fake/hardcoded claims are removed.
4. ***Journal of Cheminformatics* (Software Note) or *BMC Bioinformatics*** — *Only* realistic **after** replacing the 30-SMILES lookup with a genuine generative model (e.g., SELFIES-VAE / CharRNN / GraphGA), switching to real PDBbind pKd labels, preparing real target receptors, and running real baselines (3–6 weeks of real ML work, not 1 week).
5. ***Molecular Informatics* / *SAR and QSAR in Environmental Research*** — Fallback Q2/Q3 options only after full experimental/benchmark rebuild.

### 6. Prioritized To-Do List (This Week ONLY)

| # | Task | Effort (hrs) | Acceptance / Integrity Impact |
| --- | --- | ---: | --- |
| 1 | **Stop all submissions immediately.** Do not send `COVER_LETTER_JCHEMINF.md` or `manuscript_jcheminf.tex` anywhere. | 0.1 | **High** (prevents permanent reputational/retraction harm) |
| 2 | **Purge fake/hardcoded demo hacks in backend & UI:** Remove `result["device"] = "cuda:0 (NVIDIA GTX 1660 Ti)"` (`main.py:1348`), fake telemetry (`main.py:994-999`), `asyncio.sleep` delays (`main.py:1344, 1378`), hardcoded `45210`/`94%` (`DashboardPage.tsx:89, 91`), and fix Lisinopril SMILES (`main.py:1569`). | 2 | **High** |
| 3 | **Fix/remove broken receptor copies:** Delete the 7 byte-identical copies of `1HVR_receptor.pdbqt` (`1IEP`, `1J3I`, `1X70`, `2B8L`, `2NSD`, `6LU7`, `7LI3`); either download & properly prepare each real PDB receptor with `meeko`/Gasteiger charges or restrict Vina docking exclusively to `1HVR`. | 3 | **High** |
| 4 | **Reconcile ALL documents & purge hallucinated claims/citations:** Delete `MOL-X_DOCUMENT.md` (with underwater acoustics ref `[18]`), `JOURNAL_SUBMISSION_STRATEGY.md` (stale `0.9910`), `MOL-X_Research_Paper_Draft.md` (duplicate). Remove unverified DOI `10.5281/zenodo.10845219` and placeholder ORCID, fix author spelling & GitHub URL consistently, and delete every metric not backed by a checked-in JSON/CSV. | 3 | **High** |
| 5 | **Fix `preprocess_pdbbind.py` to extract REAL experimental pKd/pKi/Kd** from PDBbind's `INDEX_general_PL_data.*` (and process more than `1981-2000` if desired), deduplicate by canonical SMILES, and implement **Murcko scaffold split** (`seed`ed). | 4 | **High** |
| 6 | **Fix broken benchmark scripts:** (a) Make `evaluate_baselines.py` evaluate actual generated molecules (not `training_smiles`), (b) save & load a real trained `vae_model.pt` in `interpolation_benchmark.py`, (c) fix `redocking_validation.py` to start from a fresh RDKit 3D embed with element-matched RMSD, (d) replace bootstrap-resampled p-values in `statistical_analysis.py` with molecule-level paired tests, (e) re-run `live_generation_test.py` after receptor fix. | 6 | **High** |
| 7 | **Replace misleading labels in code:** Rename `"GNN"` → `PocketConditionedMLP`, `"SA"` in `rdkit_utils.py:42` → `"tpsa"` (or call RDKit `sascorer`), `"NSGA-II"` → `"Pareto mutation filter"` (or add crowding distance + crossover), `"Diffusion"` → `"VAE"`. Wire `applicability_domain.py` into `/generate-data` or remove claims of integration. | 3 | **Med** |
| 8 | **Clean dead/junk files & fix reproducibility:** Delete `test_ibu*.pdbqt`, `pics.zip`, `check_all.py`, `check_gpu.py`, `test_pareto.py`, `Samsung_SFT_Application_Answers.md`, `docs/images/`, `real_model/`, `scripts/build_dataset.py`, `backend/app/data/zinc_sample.smi`, root `.venv/`, `backend/.venv/` (after confirming system env), and optionally `datasets/pdbbind_raw/P-L.tar.gz` (3.19 GB, keep external backup). Pin `backend/requirements.txt` (add `meeko`, `gemmi`, `psutil`). | 2 | **Med** |
| 9 | **Fix `scripts/verify_model.py:74` & `backend/app/models.py`:** Remove dead `diffusion_simulator.generate_molecules` call; load `scaler.pkl` in `models.py` and replace mock disease-hash pocket features. | 2 | **Low-Med** |

*(Total estimated time for Week 1 cleanup & honesty audit: ~25 hours. Note: replacing the 30-SMILES lookup with a genuine molecular generator and benchmarking against REINVENT/GraphGA/JT-VAE is a multi-week Phase 2 required before targeting any Q1/Q2 journal.)*

---

*End of Audit Report — Generated strictly from read-only repository inspection on 2026-12-24.*
