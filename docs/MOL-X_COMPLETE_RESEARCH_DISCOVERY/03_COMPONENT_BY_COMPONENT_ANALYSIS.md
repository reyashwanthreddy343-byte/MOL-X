# 03 — Component-by-Component Deep Scientific Analysis

## A. Molecular Generation (`scripts/train_vae_v3.py`, `compute_standard_metrics.py`)

- **What works:** Zero-leakage training (`9,232` valid train ligands out of `9,288`, `56` skipped over `100` tokens); reproducible 3-seed protocol; explicit collapse diagnostic pairing unweighted KL with encoded-vs-prior teacher-forced accuracy gap; real FCD (`fcd_torch`), SNN, PAINS, Brenk, QED, SA, and temperature sweep (`T = 0.8, 1.0, 1.2`).
- **What fails:** Posterior-collapse mitigation (`v1_collapsed → v3 final`) raised KL (`0.0100–0.0114 → 8.1492`) and gap (`0.0910`), yet **worsened FCD (`10.7208 → 13.4986`)**, **Brenk-clean (`25.59% → 19.49%`)**, and **SNN (`0.2806 → 0.2367`)**. Generated molecules are smaller (`316.49` vs `396.93` Da train), inflating rule-based Lipinski/Veber pass rates without improving medicinal chemistry.
- **Root hypothesis (untested):** With only `9,232` training ligands on CPU, forcing a 64-D latent space via `50%` decoder word dropout disrupts token co-occurrence statistics and pushes decoded sequences toward rare, synthetically difficult fragments (`SA = 4.9313` vs `3.6335` train).
- **Missing metrics & baselines:** No **SMILES-LSTM / CharRNN**, **GraphGA** (Jensen 2019), or **JT-VAE** baseline; no **external FCD reference** (e.g., 10k ChEMBL/ZINC drug-like subset); no **Fréchet distance on Morgan fingerprints**; no **controlled causal ablation** isolating word dropout vs. free bits vs. KL beta individually.
- **Highest-value justified improvements:** (1) `2×2` factorial ablation of free bits (`0` vs `0.15`) × word dropout (`0` vs `0.50`) at fixed `β = 0.1` (quantifies exact KL-vs-FCD Pareto frontier); (2) add a CPU-feasible SMILES-LSTM baseline + GraphGA baseline; (3) test `T = 0.8` across all 3 seeds (seed-0 `T = 0.8` already improved QED `0.4127 → 0.4466`, SA `4.9510 → 4.5534`, MW-KL `0.2370 → 0.0860`).

## B. Binding-Affinity Prediction (`scripts/train_scorer_v2.py`, `learning_curve_v2.py`)

- **Current evidence:** Under Murcko scaffold split (`n_test = 992`, 5 seeds), train-mean RMSE = `1.8659`, RF `r = 0.5669 ± 0.0034` (`RMSE = 1.5407`, `~34.7×` RMS concentration fold-error), ligand-only MLP `r = 0.5218 ± 0.0077` (`RMSE = 1.5930`). Bootstrap 95% CIs (`r [0.5205, 0.6063]`) and paired Wilcoxon (`p = 3.984e-32` vs train-mean) are clean and valid.
- **Critical scientific gap:** Both models are **strictly 2D ligand-only** (`predict_mlp` feeds an 8-dim zero pocket vector). `1,758` duplicate SMILES rows appear inside `train.csv` across different proteins, proving target-specific binding variance is irreducible for ligand-only features.
- **Feasible CPU upgrades:** (1) **RF-Score-style element-pair contact counts** (e.g., 36–100 features counting protein–ligand heavy-atom pairs within `12 Å` — fast, interpretable, zero GPU needed!); (2) **Conformal / RF tree-variance prediction intervals** to quantify uncertainty (especially useful for flagging high-error predictions); (3) **LightGBM/XGBoost** tabular baseline alongside RF; (4) **external validation** on the `5,865` held-out `IC50` cohort (evaluated strictly as a separate rank-correlation probe!).

## C. Protein–Ligand Interactions

- **Current usage:** Only used in `1IEP` worked donor–acceptor contact audit (`4` kept H-bonds: `THR315 OG1 2.88 Å`, `ASP381 N 2.90 Å`, `MET318 N 2.90 Å`, `GLU286 OE2 3.00 Å`; `3` excluded acceptor–acceptor pairs) and implicitly inside AutoDock Vina docking.
- **High-leverage opportunities using existing local PDBbind files:**
  - Simple **pocket-residue composition & physicochemical vector** (hydrophobic/polar/charged residue counts within `6 Å` of co-crystal ligand) for *every* complex in `processed_v2/`.
  - **PLIF / element-pair distance-binned interaction fingerprint** (no new downloads required—`*_protein.pdb` and `*_ligand.sdf` are already on disk!).
  - **Multi-target contact comparison** across `1HVR`, `1IEP`, `1X70`, `2B8L`, and `6LU7` showing exact H-bond, salt-bridge, and hydrophobic contact profiles.

## D. Molecular Docking (`scripts/prepare_receptors.py`, `vina_score.py`, `scoring_power.py`)

- **What works:** Clean `meeko` v0.8.0 prep; unique SHA-256 hashes across 5 real receptors; explicit `receptor_not_prepared` errors for missing `1J3I`, `2NSD`, `7LI3`; fresh-conformer `ETKDGv3` redocking; element-aware Hungarian RMSD; real scoring-power check (`24/30`, `r = -0.3337, p = 0.1111`).
- **Specific technical flaws:**
  1. **`1HVR` heavy-atom mismatch (`46` crystal vs `48` docked)** — must inspect `1hvr_ligand.sdf` vs docked PDBQT.
  2. **`6LU7` heavy-atom mismatch (`49` crystal vs `44` docked)** — confounds whether `4.0306 Å` failure is covalent bonding, atom mismatch, or both.
  3. **6/30 timeouts** (`4prb`, `2ndg`, `1nzl`, `2lo6`, `2p3a`, `4zhm`) — likely large/flexible ligands needing explicit rotatable-bond filtering or longer timeout.
  4. **Stripped waters, ions, and cofactors** (`HETATM` removed blindly; metal ions like `Zn2+` in metalloproteases break scoring!).
  5. **Small sample size** (`n = 5` redocking, `n = 24` scoring power) — insufficient statistical power for CASF-level claims.

## E. Dataset & Evaluation Methodology (`preprocess_pdbbind_v2.py`, `E1`, `E2`)

- **Strengths:** Exact `=` Kd/Ki only; `IC50` separated (`5,865` rows); covalent/incomplete dropped; automated zero SMILES/scaffold overlap assertions; E1 random/scaffold/protein-proxy comparison; E2 RDKit standardization audit (`75.14%` changed, `6,041 → 140` charged).
- **Weaknesses:**
  1. **`962` acyclic molecules all in `train`** (val/test cover cyclic scaffolds only).
  2. **Protein-cluster proxy (`3`-mer Jaccard ≥ `0.15`) leaves `146` overlapping SMILES** — real `mmseqs2`/`cd-hit` 30% identity clustering needed for a true homology-free split.
  3. **Single split seed (`42`)** — only model seeds vary.
  4. **E2 cross-split moves changed split sizes (`8,533/481/835` vs `7,971/997/992`)** — confounds direct paired comparison. A cleaner secondary check is computing E2 *only* on the `835` shared test molecules (paired!) alongside the full standardized split.
  5. **`24` extreme `pAff > 12.0` outliers** retained without sensitivity check (reporting RMSE with/without `pAff > 12.0` takes ~30 seconds!).
