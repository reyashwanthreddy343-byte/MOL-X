# MOL-X Loophole Hunt & Hostile Reviewer Audit

**Audit Date:** 2026-12-24  
**Role:** Hostile Q2 Reviewer + Reproducibility Checker (read-only audit; no files changed by this check)  
**Verified Artifact Baseline:** `scripts/results_v2/*.json` + `backend/app/data/processed_v2/split_report.json`

---

## 1. Draft Numbers vs `scripts/results_v2/*.json`

| Finding | Evidence | Severity | Suggested Fix |
| --- | --- | --- | --- |
| **Stale `R^2 = 0.9910 ± 0.0042` still present** in submission strategy doc | `JOURNAL_SUBMISSION_STRATEGY.md:33` (`task-2056` scan) | **high** | Delete or archive `JOURNAL_SUBMISSION_STRATEGY.md` to `docs/archive/`. |
| **Old `manuscript_jcheminf.tex` and `MOL-X_Research_Paper_Draft.md` still carry legacy `[TODO]` placeholders and obsolete 5D-tabular-VAE methodology** alongside the new `manuscript_v2.md` | Root files `manuscript_jcheminf.tex`, `MOL-X_Research_Paper_Draft.md`, `COVER_LETTER_JCHEMINF.md` | **high** | Archive legacy drafts once `manuscript_v2.md` is finalized; never submit two divergent descriptions of the same repo. |
| **Unconfirmed department & supervisor designation** left as `[TODO]` in metadata | `README.md`, `CITATION.cff`, `COVER_LETTER_JCHEMINF.md`, `manuscript_v2.md` (`Department: [TODO confirm]`, `Prof. Balarama Murthy [designation TODO]`) | **low** | Confirm exact strings before submission. |

*(Every number in the newly drafted `manuscript_v2.md` carries an inline HTML comment source tag `<!-- [file.json] -->` matching `scripts/results_v2/*.json` or `processed_v2/split_report.json`. Send any external pasted draft if you want line-by-line cross-checking of that text as well.)*

---

## 2. Stale Artifacts & Leftover Wording

| Finding | Evidence | Severity | Suggested Fix |
| --- | --- | --- | --- |
| **Legacy `scripts/results/` directory still on disk** with old heuristic/leaky JSONs (`ablation_study.json`, `baseline_metrics.json`, `interpolation_benchmark.json`, `live_generation_test.json`, `redocking_validation.json`, `statistical_analysis.json`) | `task-2056`: `scripts/results exists=True` | **high** | Move to `scripts/results_legacy/` or delete so a reviewer cannot cite old `0/50` Vina or `novelty=0.0` numbers. |
| **Legacy `training_data.csv`, `gnn_model.pt`, `scaler.pkl` still present** | `task-2056`: `backend/app/data/processed_dataset exists=True`, `backend/app/models/gnn_model.pt exists=True`, `scaler.pkl exists=True` | **medium** | Document clearly as legacy (git-ignored) or remove once demo backend no longer loads `gnn_model.pt`. |
| **Archived `v1_collapsed/` and `v3a_partial/` folders** sit inside `scripts/results_v2/` | `scripts/results_v2/v1_collapsed/`, `scripts/results_v2/v3a_partial/` | **low** | Acceptable (explicitly kept as collapse ablations), but add a 3-line `scripts/results_v2/README.md` distinguishing final vs archived runs. |
| **Stale `NSGA-II` label still in UI** | `frontend/src/pages/ResearchPage.tsx:180`: `>NSGA-II<` | **medium** | Change to `Pareto mutation search`. |
| **Stale `diffusion` / `PMDM` / `EGNN` descriptions still in UI** | `frontend/src/pages/AboutPMDM.tsx` (13 hits), `frontend/src/components/ControlsPanel.tsx` (3 hits), `frontend/src/components/MoleculeModal.tsx` (10 hits), `frontend/src/pages/DataParadigmPage.tsx:360` (`DiffusionViewer` identifier) | **medium** | Relabel or add a banner on `AboutPMDM.tsx` clarifying it describes background literature (PMDM/DiffSBDD), not MOL-X's own model. |
| **Dead `backend/app/utils/diffusion_simulator.py` still present** | `task-2056`: `backend/app/utils/diffusion_simulator.py` (1 hit) | **low** | Remove (unused by `main.py` or `verify_model.py`). |
| **Legacy `scripts/preprocess_pdbbind.py` and `scripts/train_gnn.py` remain** | `scripts/preprocess_pdbbind.py:277` (`train_gnn.py`), `scripts/train_gnn.py:2` | **medium** | Add a `DEPRECATED — see preprocess_pdbbind_v2.py / train_scorer_v2.py` header or archive. |

---

## 3. Data Leakage & Evaluation Hygiene

| Finding | Evidence | Severity | Suggested Fix |
| --- | --- | --- | --- |
| **Scorer tuning properly used `val` only** | `scripts/train_scorer_v2.py`: RF and MLP grids evaluated on `X_va`, test evaluated once per seed (`0–4`) | **pass** | None needed. |
| **Generator train/val/test scaffold separation verified** | `backend/app/data/processed_v2/split_report.json`: `leakage_check.passed = true`, all canonical SMILES & scaffold overlaps = `0` | **pass** | None needed. |
| **No hyperparameter tuned on test set, BUT VAE v3 anti-collapse tuning (`v1` → `v3a` → `v3 final`) inspected seed-0 train KL/gap** | `scripts/train_vae_v3.py` + `v3a_partial/v3a_diagnostics.json` | **low** | Disclose this transparently in Methods as iterative collapse diagnosis on training KL/reconstruction gap (test set never touched). |
| **Novelty is exact canonical SMILES string match only** (does not standardize tautomers or neutralize charges before comparing) | `scripts/train_vae_v3.py:evaluate_generated()` uses `Chem.MolToSmiles(mol, canonical=True)` | **medium** | Report clearly that novelty is canonical-SMILES-based; note future work should add tautomer/charge-neutralized InChIKey novelty. |
| **Acyclic molecules (`962` rows) all sit in `train`** | `split_report.json`: `train.acyclic_empty_scaffold_rows=962`, `val=0`, `test=0` | **medium** | Already disclosed in `LIMITATIONS.md` (L4) and `manuscript_v2.md`; means test metrics apply only to cyclic-scaffold molecules. |

---

## 4. Chemistry & Data Quality

| Finding | Evidence | Severity | Suggested Fix |
| --- | --- | --- | --- |
| **Heavy protonation/charge bias inherited from PDBbind ligands** | `task-2056` on `processed_v2/train.csv` (`n=7,971`): **`4,779` (`60.0%`) have non-zero net formal charge**; **`6,040` (`75.8%`) contain `+` or `-` charge tokens** | **high** | Explicitly disclose! Charge states distort QED, SA, LogP, and Lipinski Ro5 pass rates for both train reference and generated molecules. Future v3 preprocessing should run RDKit `MolStandardize.Uncharger` + tautomer canonicalization. |
| **Multi-fragment / salt entries present (`0.4%`)** | `task-2056`: `34` rows in `processed_v2/train.csv` contain `.` | **low** | Strip counterions / keep largest fragment in future preprocessing. |
| **Duplicate canonical SMILES inside `train.csv` (`1,758` duplicate rows)** | `task-2056`: `7,971` rows vs `6,213` unique SMILES (same ligand co-crystallized with multiple proteins) | **medium** | Explain that in protein-ligand data the same ligand can have distinct `Kd`/`Ki` across different targets; for a ligand-only scorer this creates **irreducible target noise** (ceiling below `r=1.0`). |
| **SELFIES round-trip preserves charge & stereochemistry cleanly** | `task-2056` (`n=500` train mols): `500/500 (100.0%)` exact isomeric match, `0` charge changes, `0` stereo changes, `0` failures | **pass** | None needed. |
| **6LU7 chain C (N3) is a covalent inhibitor**, and `scoring_power.json` includes `6` timeouts | `redocking.json` (`RMSD=4.0306 Å`), `scoring_power.json` (`24/30`, 6 timeouts) | **medium** | Document both clearly in Results and Limitations (already done). |

---

## 5. Reproducibility

| Finding | Evidence | Severity | Suggested Fix |
| --- | --- | --- | --- |
| **Git-ignored data required to rerun** (`backend/app/data/pdbbind/` is in `.gitignore:14`, plus `processed_v2/` and `receptors/`) | `.gitignore:14` (`backend/app/data/`) | **medium** | Expected because PDBbind cannot be redistributed; document exact PDBbind v2020R1 download/extraction path in `README.md`. |
| **Windows-specific Vina binary path & executable** | `tools/vina/vina.exe` (untracked in commit `3e00b53`); `redocking.json` stores `C:\Users\asus\...\vina.exe` | **medium** | Note OS-specific Vina setup instructions for Linux/macOS users; `scripts/` and `backend/app/` have **0 hardcoded `C:\Users\` paths** (`task-2056`). |
| **`scripts/train_vae_v3.py` uses Python 3.14.3 + `torch==2.10.0` (CPU)** and takes ~48 min total for 3 seeds | `generator_v3.json`: `total_runtime_seconds=2904.8` | **low** | Note expected runtime in `README.md` (`~48 min` on CPU for 3 seeds). |
| **`biopython` and `psutil` listed as optional/commented in `requirements.txt`** | `task-2012` / `pip show`: both not installed | **low** | Acceptable (neither is needed by the v2/v3 benchmark pipeline). |
| **`run_all.py` runs `preprocess_pdbbind_v2 -> prepare_receptors -> train_scorer_v2 -> train_vae_v3 -> evaluate_baselines -> interpolation_benchmark -> statistical_analysis`** | `scripts/run_all.py:24-32` | **pass** | Add `compute_standard_metrics.py` and `learning_curve_v2.py` to `STEPS` if desired. |
| **Verify script prints `selfies: 2.1.1` while `pip freeze` printed `selfies==2.2.0`** | `task-2012` output (`selfies: 2.1.1`) vs `pip freeze` (`selfies==2.2.0`) | **low** | Minor metadata discrepancy inside `selfies` wheel's `__version__` string; note `pip freeze` version (`2.2.0`) in `requirements.txt`. |

---

## 6. Docking Methodology

| Finding | Evidence | Severity | Suggested Fix |
| --- | --- | --- | --- |
| **Waters, ions, and cofactors stripped uniformly** in `clean_protein_pdb()` | `scripts/prepare_receptors.py`: keeps `ATOM` records only (strips all `HETATM` including `HOH`, metals, cofactors) | **medium** | Disclose! Can degrade docking accuracy on metalloproteins and cofactor-dependent enzymes (e.g., zinc proteases, kinases with Mg²⁺). |
| **Default receptor protonation via `meeko` (`--default_altloc A -x`) without `reduce`/pH-specific pKa assignment** | `scripts/prepare_receptors.py:run_mk_prepare_receptor()` | **medium** | Disclose explicitly in Methods & Limitations. |
| **1HVR atom count mismatch (`46` crystal vs `48` docked heavy atoms)** | `scripts/results_v2/redocking.json`: `crystal_heavy_atoms=46`, `docked_heavy_atoms=48`, `unmatched_docked_atoms=2`, `RMSD=1.9828 Å` | **medium** | Investigate `meeko`'s handling of `1hvr_ligand.sdf` (cyclic urea XK263 macrocycle / pseudo-atoms added by `meeko` ring-closure or heavy-atom export). |
| **Scoring power is weak & non-significant on `n=24`** | `scoring_power.json`: `Pearson r = -0.3337 (p = 0.1111)`, `Spearman ρ = -0.1574 (p = 0.4626)`, `6/30` timed out | **high** | Report honestly as a limitation — do NOT claim Vina validates generated affinities! |

---

## 7. Statistics

| Finding | Evidence | Severity | Suggested Fix |
| --- | --- | --- | --- |
| **3-seed variance reported for VAE v3** (`seeds 0–2`) and **5-seed for scorer** (`seeds 0–4`), **1 seed for `v3a_partial`**, **1 seed for `interpolation_v3.json`**, **1 seed for `redocking.json` / `scoring_power.json`** | `scripts/results_v2/*.json` | **low-med** | Clearly label seed count per table row in `manuscript_v2.md`. |
| **Legacy `statistical_analysis.py` pseudo-replication fixed** | Replaced with molecule-level paired Wilcoxon (`n=992`, `p=3.984e-32`) + bootstrap 95% CIs only | **pass** | Delete old `scripts/results/statistical_analysis.json`. |
| **No multiple-comparison correction** on `scoring_power.json` (`2` correlations) | `scoring_power.json` (`p=0.1111`, `p=0.4626` — neither significant anyway) | **low** | Note explicitly; conclusions don't depend on significance. |

---

## 8. Frontend / Backend Consistency

| Finding | Evidence | Severity | Suggested Fix |
| --- | --- | --- | --- |
| **Live web UI still uses the old 30-SMILES tabular demo generator** (`backend/app/utils/generator.py`) | `DataParadigmPage.tsx:516` now displays a yellow banner labeling it demo-only; `generator.py` docstring & `README.md` also disclose this | **medium** | Keep disclaimer prominent; add same 1-line note on `HybridLabPage.tsx` and `DashboardPage.tsx` if not already shown. |
| **3 of 8 targets unavailable locally (`1J3I`, `2NSD`, `7LI3`)** | `/targets` returns `available: false, status: "not available"`; `vina_score.py` raises `receptor_not_prepared` | **pass** | None needed (transparently disclosed). |

---

## 9. Licenses, Data Redistribution & Ethics

| Finding | Evidence | Severity | Suggested Fix |
| --- | --- | --- | --- |
| **PDBbind v2020R1 cannot be redistributed** | Git-ignored in `.gitignore:14` (`backend/app/data/`) | **pass** | Keep git-ignored; instruct users to register on PDBbind+. |
| **AutoDock Vina (Apache 2.0) & Meeko (LGPL 2.1)** | `tools/vina/vina.exe` is untracked in git; `meeko` installed via pip | **low** | Cite Trott & Olson (2010) and Eberhardt et al. (2021) `[VERIFY]` and list Apache 2.0 / LGPL 2.1 notices. |
| **Desktop screenshots (`pics/`) & `AUDIT_REPORT.md` / `LOOPHOLES.md`** | `pics/` excluded from commit `3e00b53`; check before making repo public | **low** | Ensure no personal/sensitive desktop details appear in `pics/` before pushing publicly. |

---

## Top 10 Rejection Risks (Ranked)

| Rank | Risk | Severity | P(raised by reviewer) | Fix Effort |
| --- | --- | --- | ---: | --- |
| 1 | **Generated quality (QED, SA) below real molecules + no GraphGA/REINVENT/JT-VAE baseline** | **fatal/high** | **95%** | Multi-week (Phase 2 ML) |
| 2 | **60.0% net-charged / 75.8% charged-token PDBbind SMILES biasing QED/SA/Lipinski & novelty** | **high** | **85%** | Medium (re-run with `Uncharger`) |
| 3 | **Ligand-only scorer (`r = 0.57`) + duplicate SMILES noise + no protein pocket features** | **high** | **90%** | Multi-week (add 3D/sequence encoder) |
| 4 | **Weak/non-significant Vina scoring power (`r = -0.3337, p = 0.1111, n = 24`) & 6 timeouts** | **high** | **80%** | Medium (bigger set / MM-GBSA or drop claim) |
| 5 | **FCD not computed** (standard MOSES/GuacaMol distribution metric missing) | **medium-high** | **85%** | Low (`pip install fcd_torch`) |
| 6 | **No wet-lab validation** (purely in silico prototype) | **high** | **75%** | High (collaboration) |
| 7 | **Stale `scripts/results/`, `JOURNAL_SUBMISSION_STRATEGY.md`, and legacy `manuscript_jcheminf.tex` in repo** | **high** | **70%** | Low (15 min cleanup) |
| 8 | **All 962 acyclic molecules placed solely in `train`** | **medium** | **60%** | Low (note in limitations / stratify) |
| 9 | **1HVR atom mismatch (`46 vs 48`) & 6LU7 covalent redocking failure (`4.03 Å`)** | **medium** | **55%** | Low-Med (document + inspect meeko) |
| 10 | **Backend demo UI uses 30-SMILES tabular VAE instead of benchmarked SELFIES GRU VAE** | **medium** | **65%** | Medium (wire checkpoint or keep clearly labeled) |

### Honest Acceptance Probabilities (*J. Cheminformatics* / *BMC Bioinformatics*, Q1/Q2)
- **`P(desk reject)`:** **~65–75%** at *J. Cheminformatics* (Q1) and **~45–55%** at *BMC Bioinformatics* (Q2) — dramatically improved from `~95–98%` before cleanup because all integrity/fabrication issues are now gone, **but** a standard small CPU SELFIES GRU VAE without GraphGA/REINVENT baselines, FCD, or a protein-conditioned scorer is still below typical Q1/Q2 novelty bars.
- **`P(major revision)`** *(if it passes desk screening)*: **~85–90%** — reviewers will almost certainly demand FCD, at least one strong generative baseline (GraphGA/REINVENT), charge-neutralized SMILES preprocessing, and either a stronger protein-ligand scorer or reframing as a Software Note / Preprint / JOSS paper.
