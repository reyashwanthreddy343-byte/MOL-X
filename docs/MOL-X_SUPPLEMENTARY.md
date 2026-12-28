# Supplementary Information — MOL-X: Diagnostic Benchmarking and Scientific Audit on PDBbind v2020R1

**Companion Manuscript:** *MOL-X: Diagnostic Benchmarking of Affinity Scoring, Generation, and Docking on PDBbind v2020R1*  
**Authors:** Mandadi Yeshwanth Reddy\*, Madichetty Manoj Srivathsal (Supervisor: Prof. Balarama Murthy `[AUTHORS CONFIRM]`)  
**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X (MIT License)  
**Version:** v1.0 faculty-review supplement — December 27, 2026

---

## S1. Experiment-ID Mapping Table

| Internal ID | Descriptive Name in Main Manuscript | Result JSON Artifact | Status |
| --- | --- | --- | --- |
| `v2-S` | Fixed Murcko scaffold ligand-only baselines | `scripts/results_v2/scorer.json` | Completed |
| `E1` | Three-way split comparison (seed 42) | `scripts/results_v3/split_comparison.json` | Completed (superseded by `EXP-8/9/10`) |
| `E2` | Charge/tautomer standardization dataset & VAE | `scripts/results_v3/standardized/` | Completed (note: separate FCD ref set) |
| `EXP-1` | Initial docking template audit (`1HVR`, `6LU7`) | `scripts/results_v4/template_audit.json` | Superseded by `EXP-1R` (PDBQT parser bug) |
| `EXP-1R` | Repaired Meeko non-covalent redocking | `scripts/results_v4/exp1r_docking_repair.json` | Completed |
| `EXP-2A` | Unmatched standardization comparison | `scripts/results_v4/sensitivity_suite.json` | Superseded by `EXP-14` |
| `EXP-2B` | High-$p\text{Aff}$ outlier sensitivity (`>12`, `n=24`) | `scripts/results_v4/sensitivity_suite.json` | Completed |
| `EXP-2C` | Zero-overlap external $\text{IC}_{50}$ rank probe | `scripts/results_v4/sensitivity_suite.json` | Completed |
| `EXP-4` | Crystal-complex RF-Score baseline (36 pairs) | `scripts/results_v4/rfscore_baseline.json` | Completed (incorporated in `EXP-10`) |
| `EXP-7` | Initial multi-seed split robustness | `scripts/results_v4/e1_multisplit.json` | **Superseded** by `EXP-8/9/10` |
| `EXP-8` | Canonical split manifests (seeds `42–46`) | `scripts/results_v4/exp8_splits.json` | Completed |
| `EXP-9` | Protein30 global-identity clustering (30% ID, cov ≥ 0.8) | `scripts/results_v4/exp9_protein30.json` | Completed |
| `EXP-10` | Canonical affinity re-evaluation + controls | `scripts/results_v4/exp10_affinity_controls.json` | Completed |
| `EXP-11` | Pose-perturbed docked-pose evaluation (`94/120`) | `scripts/results_v4/exp11_docked_pose_exp4.json` | Completed (`underpowered=false`) |
| `EXP-12` | Controlled 2×2 VAE ablation | `scripts/results_v4/exp12_vae_2x2.json` | Completed (`fb0.15_wd0.0`: `KL 7.90, FCD 9.77`) |
| `EXP-13` | Character-level SMILES-LSTM baseline (`3` seeds) | `scripts/results_v4/exp13_smiles_lstm.json` | Completed (`FCD 2.53 ± 0.46`) |
| `EXP-16` | Matched SELFIES-LSTM control (`3` seeds) | `scripts/results_v4/exp16_selfies_lstm.json` | Completed (`FCD 8.38 ± 0.29`, `yield 0.9831`) |
| `EXP-14` | Matched standardization control (`8,533/835`) | `scripts/results_v4/exp14_matched_standardization.json` | Completed |

---

## S2. Superseded Multi-Seed Split Experiment (`EXP-7`)

`EXP-7` (`scripts/results_v4/e1_multisplit.json`) is retained here strictly for audit continuity. Its seed-42 scaffold split (`train=8,589 / test=995`) differed from the canonical `processed_v2` split (`train=7,971 / test=992`) because `assign_groups_80_10_10` shuffled the 962-row acyclic empty-scaffold block rather than reusing `preprocess_pdbbind_v2.assign_scaffold_splits()`.

| Split | Seed 42 $r$ | Seed 43 $r$ | Seed 44 $r$ | Mean ± SD $r$ | SMILES / Scaffold Overlap |
| --- | ---: | ---: | ---: | ---: | --- |
| Random row | `0.7051` | `0.6772` | `0.7107` | `0.6977 ± 0.0179` | `232,237,251` / `314,306,312` |
| Murcko scaffold (non-canonical) | `0.7123` | `0.5883` | `0.6252` | `0.6419 ± 0.0637` | `0,0,0` / `0,0,0` |
| Protein 3-mer proxy | `0.4723` | `0.4306` | `0.5365` | `0.4798 ± 0.0533` | `127,160,147` / `136,162,159` |

---

## S3. Canonical Split Overlap Audit (`EXP-8` & `EXP-9`, Seeds 42–46)

Seed 42 canonical scaffold reproduces `backend/app/data/processed_v2/{train,val,test}.csv` exactly (`7,971 / 997 / 992`, identical `pdb_id` sets). Protein30 clusters `4,792` unique longest-chain `SEQRES` sequences (`0` missing) into `2,144` clusters (`1,939` exact Needleman-Wunsch global alignments, identity $\ge 0.30$, coverage $\ge 0.80$, singleton clusters `1,341`, max size `108`, median `1.0`, p90 `4.0`).

| Split | Seed 42 (smi/scaf) | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Cluster Overlap |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random row | `232 / 314` | `237 / 306` | `251 / 312` | `242 / 316` | `232 / 315` | — |
| Murcko scaffold | **`0 / 0`** | **`0 / 0`** | **`0 / 0`** | **`0 / 0`** | **`0 / 0`** | — |
| Protein30 (30% global ID) | `115 / 156` | `161 / 158` | `136 / 157` | `132 / 145` | `146 / 133` | **`0` (all 5 seeds)** |
| Secondary 3-mer proxy (`2,277` cl.) | `142 / 151` | `138 / 140` | `148 / 155` | `120 / 135` | `108 / 130` | `0` |

---

## S4. Full Per-Seed Results for Canonical Affinity & Controls (`EXP-10`)

Source: `scripts/results_v4/exp10_affinity_controls.json` (each entry averages 3 model seeds `0–2`; 5 split seeds `42–46`).

| Split | Model | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean ± Split SD | Model SD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | `ligand_only_rf` | `0.7068` | `0.6762` | `0.7129` | `0.6929` | `0.6923` | `0.6962 ± 0.0143` | `0.0012` |
| Random | `pocket_only_rf` | `0.6982` | `0.6842` | `0.7065` | `0.7179` | `0.7045` | `0.7023 ± 0.0124` | `0.0018` |
| Random | `combined_rf` | `0.7523` | `0.7335` | `0.7548` | `0.7513` | `0.7375` | `0.7459 ± 0.0097` | `0.0016` |
| Random | `size_only_rf` | `0.6296` | `0.6131` | `0.6436` | `0.6075` | `0.6006` | `0.6189 ± 0.0175` | `0.0019` |
| Scaffold | `ligand_only_rf` | `0.5660` | `0.6369` | `0.5882` | `0.6103` | `0.5845` | `0.5972 ± 0.0272` | `0.0028` |
| Scaffold | `pocket_only_rf` | `0.5976` | `0.6604` | `0.7056` | `0.6351` | `0.6353` | `0.6468 ± 0.0398` | `0.0027` |
| Scaffold | `combined_rf` | `0.6305` | `0.7070` | `0.6992` | `0.6722` | `0.6741` | `0.6766 ± 0.0299` | `0.0034` |
| Scaffold | `size_only_rf` | `0.4652` | `0.5307` | `0.6043` | `0.4770` | `0.5479` | `0.5250 ± 0.0564` | `0.0047` |
| Protein30 | `ligand_only_rf` | `0.4403` | `0.5107` | `0.6050` | `0.5200` | `0.5088` | `0.5170 ± 0.0586` | `0.0030` |
| Protein30 | `pocket_only_rf` | `0.5021` | `0.5640` | `0.6203` | `0.6332` | `0.5399` | `0.5719 ± 0.0549` | `0.0026` |
| Protein30 | `combined_rf` | `0.5690` | `0.5966` | `0.6808` | `0.6341` | `0.5862` | `0.6133 ± 0.0446` | `0.0016` |
| Protein30 | `size_only_rf` | `0.4701` | `0.4638` | `0.5216` | `0.5260` | `0.4731` | `0.4909 ± 0.0302` | `0.0012` |

---

## S5. Full Docking Audit & Invalidated `EXP-1` History

- **Invalidated legacy `EXP-1` `1HVR` RMSDs (do NOT cite as valid):** seed 42 = `0.9561 Å`, seed 43 = `0.8057 Å`, seed 44 = `0.9422 Å` (caused by `line[77:].strip()` matching only `14/46` heavy atoms).
- **Meeko `1HVR` atom-type audit:** SDF `46` HA (`C41H38N2O3`). Meeko PDBQT contains `{'A': 32, 'C': 7, 'CG0': 2, 'G0': 2, 'HD': 2, 'N': 2, 'OA': 3}` — `46` real heavy atoms + `2 G0` macrocycle glue pseudo-atoms (`48` non-H lines).
- **Repaired `EXP-1R` exact-match `rdMolAlign.CalcRMS` (seed 42):** `1X70 = 0.3925 Å (28/28 HA)`, `1IEP = 0.6322 Å (37/37 HA)`, `2B8L = 0.6252 Å (41/41 HA)`, **`1HVR = 3.6249 Å (46/46 HA, FAIL > 2.0 Å)`**.
- **Excluded covalent complex `6LU7`:** Chain C contains `49` HA across `02J (8), ALA (5), VAL (7), LEU (8), PJE (13), 010 (8)`; direct covalent bond verified: `LINK SG CYS A 145 --- C20 PJE C 5 (~1.79 Å)`.
- **Scoring-power probe (`results_v2/scoring_power.json`):** `24/30` finished, `6` timeouts (`4prb, 2ndg, 1nzl, 2lo6, 2p3a, 4zhm`); Pearson $r=-0.3337$ ($p=0.1111$), Spearman $\rho=-0.1574$ ($p=0.4626$).

---

## S6. Exact Reproduction Commands

```bash
python scripts/preprocess_pdbbind_v2.py
python scripts/results_v4/canonical_splits.py
python scripts/results_v4/exp10_affinity_controls.py
python scripts/results_v4/exp14_matched_standardization.py
python scripts/results_v4/exp1r_docking_repair.py
python scripts/results_v4/exp11_docked_pose_exp4.py
python scripts/results_v4/exp12_vae_2x2.py
python scripts/results_v4/exp13_smiles_lstm.py
python -m pytest tests/test_api.py -v
cd frontend && npx tsc --noEmit
```


---

## S7. Redocking Reconciliation Table (`results_v2/redocking.json` vs. `EXP-1R`)

| PDB ID | Legacy Hungarian (Å) | Repaired `CalcRMS` (Å) | Diff (Å) | HA (v2 / EXP-1R) | Cause |
| --- | ---: | ---: | ---: | :---: | --- |
| `1X70` | `0.4770` | `0.3925` | `−0.0845` | `28/28` / `28/28` | Within `0.1 Å` (minor conformer/mapping variation) |
| `1IEP` | `0.8593` | `0.6322` | `−0.2271` | `37/37` / `37/37` | Independent seed-42 re-dock + exact connectivity `CalcRMS` |
| `2B8L` | `1.1665` | `0.6252` | `−0.5413` | `41/41` / `41/41` | Independent seed-42 re-dock + exact connectivity `CalcRMS` |
| `1HVR` | `1.9828` | **`3.6249`** | **`+1.6421`** | `46/48` / `46/46` | Meeko `G0:2/CG0:2` pseudo-atoms + legacy Hungarian cross-symmetry atom swaps |
| `6LU7` | `4.0306` | Excluded | — | `49/44` / covalent | Covalent `LINK SG CYS A 145 --- C20 PJE C 5 (~1.79 Å)` |

---

## S8. Per-Seed Generative Ablation & Representation Control (`EXP-12`, `EXP-13`, `EXP-16`)

### `EXP-12` Controlled 2×2 SELFIES GRU VAE Ablation (`scripts/results_v4/exp12_vae_2x2.json`)

| Cell | Seed | Raw KL | Gap | Val. | Yield | Scaf. Nov. | Stereo Fallback | QED | SA ↓ | FCD ↓ | Brenk |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `fb0.0_wd0.0` | 0 | `0.0016` | `0.0028` | `1.0000` | `0.9502` | `0.9744` | `2` | `0.4532` | `4.5890` | `9.4620` | `25.75%` |
| `fb0.0_wd0.0` | 1 | `0.0017` | `0.0028` | `0.9998` | `0.9657` | `0.9779` | `0` | `0.4271` | `4.8084` | `9.6530` | `23.64%` |
| `fb0.0_wd0.5` | 0 | `0.0053` | `0.0026` | `0.9994` | `0.9696` | `0.9845` | `0` | `0.4041` | `4.8828` | `13.8042` | `19.41%` |
| `fb0.0_wd0.5` | 1 | `0.0042` | `0.0027` | `0.9995` | `0.9830` | `0.9860` | `0` | `0.4003` | `5.0820` | `13.7370` | `18.73%` |
| `fb0.15_wd0.0` | 0 | `7.9049` | `0.0968` | `1.0000` | `0.9795` | `0.9752` | `2` | `0.4708` | `4.4685` | `9.4190` | `25.09%` |
| `fb0.15_wd0.0` | 1 | `7.8953` | `0.0919` | `0.9997` | `0.9788` | `0.9787` | `1` | `0.4499` | `4.6834` | `10.1112` | `23.60%` |

### `EXP-13` SMILES-LSTM vs. `EXP-16` SELFIES-LSTM Per-Seed (`10,000` samples/seed)

| Model | Seed | Val. | Yield | Uniq. | Scaf. Nov. | IntDiv | QED | SA ↓ | FCD ↓ | Brenk | SNN |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SMILES-LSTM` | 0 | `0.4949` | `0.4644`* | `0.9646` | `0.9127` | `0.9035` | `0.5437` | `3.5887` | `2.1884` | `53.23%` | `0.3360` |
| `SMILES-LSTM` | 1 | `0.4977` | `0.4763`* | `0.9789` | `0.9243` | `0.8991` | `0.4834` | `3.6140` | `2.3453` | `46.65%` | `0.3343` |
| `SMILES-LSTM` | 2 | `0.4522` | `0.4215`* | `0.9611` | `0.9053` | `0.9049` | `0.4896` | `3.7641` | `3.0575` | `49.56%` | `0.3450` |
| `SELFIES-LSTM` | 0 | `0.9999` | `0.9862` | `0.9941` | `0.9772` | `0.9126` | `0.3977` | `4.8380` | `8.4512` | `21.38%` | `0.2519` |
| `SELFIES-LSTM` | 1 | `0.9998` | `0.9806` | `0.9888` | `0.9782` | `0.9182` | `0.4719` | `4.6567` | `8.0545` | `28.46%` | `0.2460` |
| `SELFIES-LSTM` | 2 | `1.0000` | `0.9825` | `0.9903` | `0.9752` | `0.9164` | `0.4694` | `4.6063` | `8.6230` | `26.87%` | `0.2470` |

`*` Derived from `n_unique × novelty_vs_train / 10,000`.

---

## S9. Moved & Supplementary Figures (`F-e`, `F-j`, Contact Schematic, Structure Grids, t-SNE)

![Representative chemical state variations](../scripts/results_v4/figures/fig_fe_rdkit_chemistry.png)  
**Figure S1.** Representative chemical state variations handled by RDKit standardization (acetic acid vs. acetate, keto–enol tautomerism, L-alanine chiral center, and sodium acetate salt).

![Protein30 cluster size distribution and overlap](../scripts/results_v4/figures/fig_fj_protein30_clusters.png)  
**Figure S2.** (A) `protein30` cluster-size histogram (`2,144` clusters, log y-axis), and (B) residual ligand SMILES and scaffold overlap counts across seeds `42–46` despite `0` protein-cluster overlap.

![Pocket-contact-feature schematic](../scripts/results_v4/figures/fig04_pocket_contact_schematic.png)  
**Figure S3.** Schematic: 36 RF-Score-style interaction features (`9` ligand elements × `4` protein elements within `12.0 Å` of co-crystal coordinates).

![RDKit grid of first 12 valid unique molecules](../scripts/results_v4/figures/fig09_rdkit_molecule_grid.png)  
**Figure S4.** Uncurated RDKit structure grids displaying the **first 12 valid unique molecules in file order** (seed 0; no cherry-picking) with QED and SA scores for (A) SELFIES GRU VAE final, (B) STONED-style baseline, and (C) training reference.

![Qualitative t-SNE of 3 molecular sets](../docs/figures/chemical_space_tsne.png)  
**Figure S5.** Qualitative Morgan-fingerprint t-SNE projection for training ligands, SELFIES GRU VAE (`v3`), and `STONED-style` baseline (`SMILES-LSTM` and `SELFIES-LSTM` excluded because raw generated SMILES CSVs were not saved to disk). *Qualitative visualization only.*

---

## S10. External Dataset Utility Benchmark (`EXP-18`: vs. `MOSES` & `MoleculeNet BACE`)

Source: `scripts/results_v4/exp18_dataset_utility.json` (`270.99s`, exit `0`).

### Table S10a. Chemical Quality & Diversity (`n = 9,288` matched, seed `42`)

| Dataset | Unique Scaffolds | QED ↑ | SA ↓ | Lipinski ↑ | Brenk Clean ↑ | PAINS Clean ↑ | IntDiv (`n=500`) ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MOSES** *(approved ZINC Clean Leads)* | `6,590` | `0.8053` | `2.4529` | `99.99%` | `85.99%` | `99.99%` | `0.8644` |
| **MOL-X PDBbind ligands** *(curated train)* | `5,360` | `0.4794` | `3.6288` | `71.21%` | `56.52%` | `95.73%` | `0.9018` |
| **MOL-X `generated_v3`** *(SELFIES GRU VAE)* | `6,100` | `0.4126` | `4.9490` | `80.08%` | `18.90%` | `96.91%` | `0.9159` |

### Table S10b. Identical Model Utility (Morgan FP `2048, r=2` + RF, `5` seeds)

| Evaluation | Train / Test | Pearson `r` | Spearman `ρ` | RMSE |
| --- | :---: | ---: | ---: | ---: |
| Within: Approved MoleculeNet `BACE` (`pIC50`) | `1,210 / 152` | `0.7948 ± 0.0053` | `0.7802 ± 0.0023` | `0.7858 ± 0.0060` |
| Within: MOL-X PDBbind `IC50` (`pIC50`) | `4,692 / 587` | `0.6134 ± 0.0084` | `0.5979 ± 0.0107` | `1.2777 ± 0.0060` |
| Within: MOL-X PDBbind `Kd/Ki` (`pAff`) | `7,971 / 992` | `0.5669 ± 0.0034` | `0.5596 ± 0.0034` | `1.5407 ± 0.0041` |
| **External zero-overlap:** MOL-X `IC50` → `BACE` | `5,865 / 1,014` | **`0.4937 ± 0.0093`** | **`0.4725 ± 0.0095`** | **`1.3382 ± 0.0058`** |
| **External zero-overlap:** MOL-X `Kd/Ki` → `BACE` | `9,960 / 1,014` | `0.2063 ± 0.0129` | `0.1904 ± 0.0083` | `1.4682 ± 0.0038` |
| *In-domain ref:* `BACE` train → `BACE` zero-overlap test | `1,210 / 106` | `0.7950 ± 0.0058` | `0.7743 ± 0.0052` | `0.7756 ± 0.0080` |

---

## S11. Large-Scale `MOSES` T4 GPU Benchmark (`EXP-19`)

Source: `scripts/results_v4/gpu_benchmark/moses_t4_seed42_from_output.json` (transcribed verbatim from Google Colab Tesla T4 GPU output, `CUDA 13.0`; `100,000` train / `10,000` test, `15` epochs, `batch_size = 256`, `n_sample = 10,000`, seed `42`).

### Exact Command Run
```bash
python /content/run_open_source_benchmark.py \
  --dataset moses --train-size 100000 --epochs 15 \
  --batch-size 256 --n-sample 10000 --seed 42 \
  --out-dir /content/gpu_bench_moses_out
```

### Table S11. Full 5-Model `MOSES` GPU Results & Final Training Losses

| Model | Ep-15 Loss | Validity ↑ | Uniqueness ↑ | Novelty ↑ | Yield (V×U×N) ↑ | FCD ↓ | Brenk Clean ↑ | PAINS Clean ↑ | QED ↑ | SA ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smiles_lstm` | `0.5274` | `0.9635` | `0.9991` | `0.9898` | `0.9528` | **`0.4830`** | `86.28%` | **`99.46%`** | `0.8069` | `2.4496` |
| `molgpt_char` | `0.5213` | `0.9375` | `0.9990` | `0.9876` | `0.9250` | `0.4907` | `86.71%` | **`99.46%`** | `0.8026` | `2.4750` |
| `smiles_vae` | `1.4149` | `0.9101` | **`0.9997`** | **`0.9962`** | `0.9063` | `0.8656` | `85.97%` | `99.10%` | `0.8114` | `2.4254` |
| **`molx_v2_gpt_aug`** | `0.6676` | **`0.9921`** | `0.9987` | `0.9917` | **`0.9826`** | `1.4886` | **`88.19%`** | `99.17%` | **`0.8271`** | **`2.2625`** |
| `selfies_vae_v3` | `2.0251` | `1.0000` | **`0.9997`** | `0.9995` | `0.9992` | `10.5063` | `42.27%` | `97.81%` | `0.6811` | `3.5683` |

*Note:* `strict_clean_yield_of_draws` was clipped in the terminal screenshot and is omitted pending upload of the raw `benchmark_results.json` file.
