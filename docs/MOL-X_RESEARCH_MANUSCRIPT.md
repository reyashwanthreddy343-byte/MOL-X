# MOL-X: Diagnostic Benchmarking of Affinity Scoring, Molecular Generation, and Docking on PDBbind v2020R1

**Short Title:** MOL-X Diagnostic Benchmark on PDBbind v2020R1  
**Article Type:** Original Research / Diagnostic Benchmark & Audit (v1.0 faculty-review draft; computational study; no wet-lab validation)  
**Authors:** Mandadi Yeshwanth Reddy¹\* (`[AUTHORS CONFIRM: email, ORCID]`), Madichetty Manoj Srivathsal¹ (`[AUTHORS CONFIRM: ORCID]`)  
**Affiliation:** Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India  
**Academic Supervisor:** Prof. Balarama Murthy (`[AUTHORS CONFIRM: official designation and authorship vs. acknowledgment status]`)  
**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X | **License:** MIT

---

## Abstract

**Background:** Open-source computational drug-discovery prototypes often combine molecular representation, machine-learning (ML) affinity scoring, *de novo* generation, and molecular docking behind interactive web interfaces. Without rigorous audits, such pipelines are vulnerable to data leakage, unstandardized chemistry, oracle crystal-pose assumptions, sequence-model collapse, parser errors, and confusion between demonstration software and research code.

**Methods:** On PDBbind v2020R1 (19,037 index entries), we curated 9,960 exact-operator $K_d$/$K_i$ complexes and kept 5,865 $\text{IC}_{50}$ entries separate. We evaluated ligand-only Random Forest (RF), MLP, and RF-Score-style (36 crystal contact counts within 12 Å) models plus negative controls (size-only, target-identity, shuffled-pocket) across five canonical split seeds (42–46) for random-row, Bemis–Murcko scaffold (zero overlap), and 30% global-identity protein splits (2,144 clusters). We ran matched charge-standardization testing ($n=835$ shared test complexes, identical 8,533-row training set), outlier ($p\text{Aff}>12$, $n=24$) and zero-overlap $\text{IC}_{50}$ rank-transfer ($n=4,621$) probes, repaired Meeko-based non-covalent redocking, and SELFIES GRU VAE posterior-collapse comparisons against a simplified STONED-style baseline.

**Results:** Across five split seeds, random-row ligand-only RF reached $r=0.6962\pm0.0143$, dropping to $0.5972\pm0.0272$ on scaffold and $0.5170\pm0.0586$ on 30%-identity protein splits. Split variance was 10–35× larger than model-seed variance. Four size descriptors alone reached $r=0.4909\pm0.0302$ on unseen proteins, while the target-identity baseline dropped from $0.6030$ (random) to $0.0390$ (30%-identity protein) and shuffled-pocket contacts collapsed to $0.0055\text{–}0.0326$. Crystal-pose combined RF improved over ligand-only RF across all splits (30%-identity protein: $0.6133\pm0.0446$, cluster-bootstrap $\Delta r$ 95% CI $[0.0735, 0.1934]$). In pose-perturbed retrospective evaluation ($n=94/120$ docked; `31/94` = `32.98%` $<2.0\text{ Å}$, median RMSD `4.556 Å`), switching from crystal to Vina docked poses degraded pocket-only RF (`0.5312 → 0.4861`, $\Delta r=-0.0451$, $\Delta\text{RMSE}=+0.0629$) and combined RF (`0.6204 → 0.6099`, $\Delta r=-0.0105$), while Vina scores correlated moderately with $p\text{Aff}$ ($r=-0.4250, p<10^{-4}$). Matched standardization slightly reduced RF accuracy ($\Delta r=-0.0132$, $\Delta\text{RMSE}=+0.0147$, Wilcoxon $p=0.01897$, original lower $|e|$). Repaired exact-match redocking recovered 3/4 non-covalent poses $<2.0\text{ Å}$, while HIV-1 protease shifted from $1.98\text{ Å}$ (legacy) to $3.62\text{ Å}$ (46/46 heavy atoms, 2 glue pseudo-atoms excluded). SARS-CoV-2 main protease was excluded as covalent (1.79 Å link). VAE regularization raised KL from $0.0106$ to $8.1492$ nats but worsened FCD ($13.4986$ vs. $7.1995$ STONED-style) and Brenk pass rate ($19.49\%$). Controlled 2×2 factorial ablation (`free bits ∈ {0, 0.15} × word dropout ∈ {0, 0.5}`) isolated the two mechanisms: free bits alone restored latent usage (`KL = 7.9001`, `gap = 0.0943`) with negligible fidelity loss (`FCD = 9.7651` vs. `9.5575`, `Brenk = 24.34%` vs. `24.70%`), whereas word dropout alone failed to prevent collapse (`KL = 0.0047`, `gap = 0.0027`) while driving the extra degradation (`FCD = 13.7706`, `Brenk = 19.07%`). Matching the exact 2-layer LSTM architecture across representations isolated the grammar effect: character-level SMILES-LSTM (`validity = 0.4816 ± 0.0255`, `yield = 0.4541 ± 0.0288`) achieved far better chemical fidelity (`FCD = 2.5304 ± 0.4632`, `SA = 3.6556 ± 0.0948`, `QED = 0.5056 ± 0.0332`, `Brenk = 49.81% ± 3.30%`) than SELFIES-LSTM (`validity = 0.9999 ± 0.0001`, `yield = 0.9831 ± 0.0028`, `FCD = 8.3762 ± 0.2916`, `SA = 4.7003 ± 0.1219`, `QED = 0.4463 ± 0.0421`, `Brenk = 25.57% ± 3.71%`).

**Conclusions:** MOL-X is not a clinically useful discovery engine or leading generator. It provides a transparent diagnostic audit showing how split definitions, size confounding, oracle crystal poses, standardization, parser errors, and software separation govern reported computational performance.

**Key points**
- Random-row splitting inflated affinity correlation by $+0.1792$ over 30%-identity protein splits; split-seed variance exceeded model-seed variance by an order of magnitude.
- Negative controls revealed zero pocket-feature leakage (`r ≈ 0.01–0.03` shuffled), confirmed protein-split removal of target-identity memorization (`0.60 → 0.04`), and showed four size descriptors match most 2D ligand-only signal on unseen proteins.
- Matched standardization slightly worsened RF error (`ΔRMSE = +0.0147`, `p = 0.01897`), reversing an earlier unmatched comparison.
- Exact-match Meeko atom mapping reclassified HIV-1 protease redocking from borderline pass (`1.98 Å`) to fail (`3.62 Å`, 46/46 atoms).
- High SELFIES validity (`0.9998`) concealed poor distribution match (FCD `13.50`) and reactive structural alerts (`19.49%` Brenk clean).

**Keywords:** PDBbind v2020R1; scaffold split; protein sequence split; data leakage; RF-Score; binding affinity; SELFIES VAE; posterior collapse; AutoDock Vina; diagnostic benchmark

## Abbreviations

API, application programming interface; CASF, Comparative Assessment of Scoring Functions; CI, confidence interval; ECFP4, extended-connectivity fingerprint (radius 2); FCD, Fréchet ChemNet Distance; FP, fingerprint; GRU, gated recurrent unit; HA, heavy atom; HBA/HBD, hydrogen-bond acceptor/donor; $\text{IC}_{50}$, half-maximal inhibitory concentration; IntDiv, internal diversity; $K_a/K_d/K_i$, association/dissociation/inhibition constant; KL, Kullback–Leibler divergence; MAE, mean absolute error; ML, machine learning; MLP, multilayer perceptron; MW, molecular weight; PAINS, pan-assay interference compounds; $p\text{Aff}$, $-\log_{10}(\text{molar affinity})$; PDB/PDBQT, Protein Data Bank / AutoDock format; QED, quantitative estimate of drug-likeness; RF, random forest; RMSD, root-mean-square deviation; RMSE, root-mean-square error; SA, synthetic accessibility; SD, standard deviation; SDF, structure-data file; SELFIES, Self-Referencing Embedded Strings; SMILES, Simplified Molecular Input Line Entry System; SNN, similarity to nearest neighbor; TPSA, topological polar surface area; VAE, variational autoencoder; VS, virtual screening.

![Graphical abstract schematic](../scripts/results_v4/figures/fig01_graphical_abstract.png)  
**Figure 1.** Schematic graphical abstract summarizing the five-stage MOL-X diagnostic audit workflow: data curation, canonical splitting, affinity models with negative controls and generative modeling, docking audit, and principal findings. *Schematic overview; not a biological efficacy claim.*

---

## 1. Introduction

Small-molecule drug discovery seeks low-molecular-weight organic compounds that modulate disease-relevant protein targets safely and selectively. Computational methods—cheminformatics, machine learning (ML), generative modeling, and structure-based docking—organize data, propose candidate hypotheses, and analyze structure–activity relationships before costly laboratory synthesis [1, 2]. Yet small academic software prototypes routinely conflate computational plausibility with biological utility.

Four recurring failure modes distort reported results. First, **data leakage** from random splits allows near-identical molecules or homologous proteins to populate both training and test sets, producing inflated accuracy estimates that collapse on unseen chemotypes or targets [3–6]. Second, **representation and endpoint artifacts** arise when protonation states inherited from crystal buffers go unstandardized, when non-interchangeable affinity measurements ($K_d$, $K_i$, $\text{IC}_{50}$) are pooled, or when simple molecular-size confounding masquerades as target-specific binding [5, 7]. Third, **generative metric traps** occur when sequence variational autoencoders (VAEs) suffer posterior collapse [8–14] or when valence-guaranteed grammars such as SELFIES achieve near-100% syntactic validity while degrading distribution fidelity and medicinal-chemistry quality [15–17]. Fourth, **structural and software opacity** arises when empirical docking pose recovery is mistaken for affinity ranking [2], when atom-parsing bugs silently distort RMSD values, or when a web demonstration layer is confused with a research pipeline.

Rather than introducing a new state-of-the-art model, **MOL-X** performs an end-to-end diagnostic audit across PDBbind v2020R1 [1] addressing six questions: (1) What separates the interactive web application from the benchmarked research pipeline? (2) How strongly do canonical random, Bemis–Murcko scaffold, and 30%-identity protein splits alter correlation and variance? (3) Do negative controls expose leakage, target-identity memorization, or size confounding? (4) Does matched charge standardization improve or degrade prediction error? (5) Does restoring latent-space usage in a SELFIES GRU VAE improve chemical quality? (6) Do repaired non-covalent redocking and scoring-power tests support docking-based affinity ranking?

---

## 2. Background

This section introduces core chemistry, biology, binding-affinity, ML, generative-modeling, and docking terms from scratch so readers from computer science can follow the study without prior medicinal-chemistry training (**Table 1**).

### 2.1 Molecules, Atoms, Bonds, and Chemical State

All matter consists of **elements** whose smallest units are **atoms** (a nucleus of **protons** and **neutrons** surrounded by **electrons**). Proton count (atomic number $Z$) defines the element; carbon ($Z=6$), nitrogen ($Z=7$), oxygen ($Z=8$), and hydrogen ($Z=1$) dominate organic medicines. Atoms share outer-shell (**valence**) electrons to form strong **covalent bonds** (~1.2–1.5 Å), assembling into **molecules**. For example, aspirin has chemical formula $\text{C}_9\text{H}_8\text{O}_4$ and **molecular weight (MW)** 180.16 Da. Recurring substructures called **functional groups** (e.g., carboxylic acids, amides, aromatic rings) govern reactivity and binding.

**Isomers** share a formula with different atom connectivity; **stereoisomers** share connectivity but differ in 3D orientation (chiral centers $R/S$ and double-bond geometry $E/Z$). In water, **pH** and acid–base equilibria ($\text{p}K_a$) cause **protonation** (positive **formal charge**) or **deprotonation** (negative charge). **Tautomers** are interconverting proton-shift isomers, and **salts** pair charged molecules with counter-ions. Because crystallographic files frequently retain non-neutral charges from crystallization buffers, standardization changes the exact strings and fingerprints presented to models.

### 2.2 Proteins, Binding Pockets, and Ligands

**Proteins** are chains of 20 standard **amino acids** linked by **peptide bonds**, folding across primary (sequence), secondary ($\alpha$-helices, $\beta$-sheets), tertiary (3D shape), and quaternary (multi-chain) levels. Folding forms recessed **binding pockets** (active sites) on a **biological target** (**receptor**). A **ligand** is any smaller molecule that attaches inside a pocket—distinct from a **drug candidate** (preclinical testing), an **approved drug** (regulatory clearance), or a **validated therapeutic** (proven in patients). Binding relies mainly on weak reversible **non-covalent forces** (hydrogen bonds, electrostatic salt bridges, hydrophobic packing, van der Waals forces), although some ligands form **covalent bonds** with reactive pocket residues (such as SARS-CoV-2 main protease).

### 2.3 Binding Affinity, Logarithmic Scales, and Docking Scores

Reversible binding $P + L \rightleftharpoons PL$ defines association ($K_a$) and dissociation ($K_d$) constants:

$$K_a = \frac{[PL]}{[P][L]}, \qquad K_d = \frac{[P][L]}{[PL]} = \frac{1}{K_a}, \qquad \Delta G^\circ = RT \ln\!\left(\frac{K_d}{C^\circ}\right) \tag{1}$$

Lower $K_d$ and more negative standard Gibbs free energy $\Delta G^\circ$ indicate tighter binding ($1\text{ nM}$ binds $1,000\times$ tighter than $1\ \mu\text{M}$). ML benchmarks transform molar affinity to $p\text{Aff} = -\log_{10}(\text{concentration in M})$: $1\text{ mM}=3$, $1\ \mu\text{M}=6$, $1\text{ nM}=9$, and $1\text{ pM}=12$. Every 1-unit change equals a 10-fold potency shift; thus $\text{RMSE}=1.54$ implies a root-mean-square fold error of $10^{1.54}\approx 34.7\times$.

Crucially, **$K_d$** (equilibrium binding), **$K_i$** (equilibrium enzyme inhibition), and **$\text{IC}_{50}$** (50% functional-assay inhibition) are **not interchangeable**. Under competitive inhibition, the Cheng–Prusoff relation [18] links them via substrate concentration $[S]$ and Michaelis constant $K_m$: $K_i = \text{IC}_{50} / (1 + [S]/K_m)$. Separately, a **docking score** (kcal/mol) is a fast empirical estimate assuming a rigid protein and simplified solvent, *not* a measured experimental free energy.

### 2.4 Molecular Representations, Machine Learning, and Metrics

Computers represent molecules as **graphs** (atoms = nodes, bonds = edges), serialized as **SMILES** [19] (unique **canonical SMILES** or stereochemical **isomeric SMILES**) or valence-guaranteed **SELFIES** [20]. **Bemis–Murcko scaffolds** [21] strip side chains to retain core ring skeletons. **Morgan fingerprints (ECFP4)** [22] hash radius-2 circular neighborhoods into 2,048 binary bits; pairwise similarity uses the **Tanimoto coefficient** $T(\mathbf{a},\mathbf{b}) = (\mathbf{a}^\top\mathbf{b})/(\|\mathbf{a}\|_1+\|\mathbf{b}\|_1-\mathbf{a}^\top\mathbf{b})$.

**Random Forest (RF)** averages randomized decision trees; **multilayer perceptrons (MLPs)** stack nonlinear dense layers. Training fits parameters, validation selects settings, and test measures held-out generalization. **Random splitting** acts like an exam with leaked practice questions, whereas **scaffold splitting** tests unseen ring cores and **protein splitting** tests unseen target families (**Figure 2**). Model accuracy uses **Pearson $r$** (linear correlation), **Spearman $\rho$** (rank order), **RMSE**, and **MAE** ($p\text{Aff}$ units; lower is better). Generative models—here a **GRU variational autoencoder (VAE)** [8, 9]—encode sequences into a 64-dimensional latent space and balance reconstruction against **KL divergence** toward a normal prior. **Posterior collapse** occurs when KL approaches zero and the decoder ignores the latent code; mitigations include **KL warmup**, **free bits**, and **word dropout** [10–14]. Quality requires distributional **Fréchet ChemNet Distance (FCD)** [17] (lower = closer to real chemistry), **SNN** [16], **QED** [23], **SA** [24], **Lipinski** [25], **PAINS** [26], and **Brenk** [27] filters—never validity alone. **AutoDock Vina** [28, 29] docking separates **docking power** (native pose **RMSD** $<2.0\text{ Å}$) from **scoring power** (correlation with experimental affinity) [2].

| Term | Plain Definition | Role in MOL-X |
| --- | --- | --- |
| Atom / Bond / Molecule | Element unit / covalent link / bonded group | Core chemical inputs |
| Protein / Pocket / Ligand | Folded amino-acid chain / binding cavity / small binder | Targets & ligands (not approved drugs) |
| $K_d, K_i, \text{IC}_{50}, p\text{Aff}$ | Equilibrium & assay constants / $-\log_{10}(\text{M})$ | $K_d$/$K_i$ main; $\text{IC}_{50}$ separate |
| SMILES / SELFIES | Text graph spelling / valence-valid grammar | Dataset strings & VAE tokens |
| Morgan FP (ECFP4) | 2,048-bit circular neighborhood hash ($r=2$) | RF, MLP, and Tanimoto SNN |
| Bemis–Murcko scaffold | Core ring skeleton without side chains | Zero-overlap scaffold grouping |
| Posterior collapse | Decoder ignores latent code ($D_{\mathrm{KL}}\approx 0$) | Audited across VAE iterations |
| FCD / Brenk / PAINS | Distribution distance / chemical alerts | Reveal quality gaps beyond validity |
| Docking power / RMSD | Native pose recovery / heavy-atom error (Å) | Distinct from scoring power |
| Oracle crystal pose | Experimental X-ray ligand 3D coordinates | Used in retrospective pocket RF |

**Table 1.** Plain-language glossary of core chemistry, biology, ML, generative, and docking terms used in MOL-X.

![Split-strategy schematic](../scripts/results_v4/figures/fig03_split_strategies.png)  
**Figure 2.** Schematic comparison of (A) random-row, (B) Bemis–Murcko scaffold, and (C) 30%-global-identity protein splits, highlighting what overlaps remain and what generalization question each partition tests. *Schematic illustration.*

---

## 3. Software Architecture

Repository and live-API inspection confirmed that MOL-X consists of two separate layers:

- **Interactive web demonstration layer (React + Vite frontend, FastAPI backend):** Provides visual inspection across seven pages (`Dashboard`, `Generate`, `Projects`, `Datasets`, `Research`, `Hybrid Lab`, and `About MOL-X`). The `Generate` page runs a lightweight 5-feature tabular MLP (47,429 parameters) mapped to a **30-SMILES hardcoded lookup pool**—it is **not** the benchmarked SELFIES GRU VAE. Live inspection and repair during this iteration fixed three defects: (1) FDA similarity search previously returned empty lists silently due to RDKit binary deserialization; it now uses `rdFingerprintGenerator` with explicit warning logging; (2) the stage-preview route previously truncated SMILES into invalid strings and displayed stale "EGNN" text; it now emits valid canonical/scaffold snapshots explicitly labeled illustrative only; and (3) local folder selection previously redirected silently to the synthetic demo dataset; it is now disabled with a clear ZIP-upload notice and a visible "DEMO ONLY" banner. Automated FastAPI tests pass (`3/3`) and frontend TypeScript checks exit cleanly (`0`).
- **Benchmarked research pipeline:** Standalone Python scripts producing immutable JSON/CSV outputs across three versioned result directories (`results_v2`, `results_v3`, and `results_v4`). All quantitative findings in this paper originate strictly from this layer.

---

## 4. Methods

### 4.1 Data Curation and Preprocessing

From PDBbind v2020R1 (`backend/app/data/pdbbind/index/INDEX_general_PL.2020R1.lst`, 19,037 lines) [1], `scripts/preprocess_pdbbind_v2.py` retained exact-operator (`=`) records, excluded `"covalent"` (`637`) and `"incomplete ligand structure"` (`112`) comments, required local complex folders (`2,190` missing excluded), removed non-exact operators (`<`: `149`, `~`: `114`, `<=`: `7`), and validated ligand `.sdf` files in RDKit (`3` failures). Molar units converted to $p\text{Aff} = -\log_{10}(M)$ (`mM` to `fM`). Exact $K_d$/$K_i$ entries formed the main cohort (**9,960 rows**); $\text{IC}_{50}$ entries (**5,865 rows**) were stored separately. In the full 9,960-row cohort, `6,041` ligands carried non-zero formal charge (`4,779/7,971` = 60.0% in seed-42 train).

### 4.2 Canonical Splits and Protein 30%-Identity Clustering

A single reusable split module (`scripts/results_v4/canonical_splits.py`) generated 80/10/10 splits across seeds `42–46` for random-row, Bemis–Murcko scaffold (directly reusing `assign_scaffold_splits()` from `preprocess_pdbbind_v2.py` with the 962-row acyclic empty-scaffold block pinned together; asserting exact seed-42 reproduction of `7,971 / 997 / 992`), and **30%-identity protein splits** (**protein30**). Because `mmseqs2`, `cd-hit`, and Biopython were unavailable locally, protein30 clustered all `4,792` unique longest-chain `SEQRES` sequences (`0` missing) using a 3-mer Jaccard prefilter ($\ge 0.08$, length coverage $\ge 0.80$) followed by exact global Needleman–Wunsch pairwise alignment (identity $\ge 0.30$), producing `2,144` clusters (`1,939` DP alignments, zero cluster overlap across all five seeds). A secondary 3-mer Jaccard $\ge 0.15$ proxy (`2,277` clusters) and superseded non-canonical split runs are archived in the Supplementary Information.

### 4.3 Models, Negative Controls, and Matched Standardization

All affinity models used identical fixed partitions per seed with 3 model seeds (`0–2`; 5 split seeds `42–46`). Random Forest used `n_estimators=200, max_depth=None, min_samples_leaf=2, max_features='sqrt'`. Feature sets were 2,048-bit Morgan fingerprints (`r=2`), 36 heavy-atom element-pair contact counts within $12.0\text{ Å}$ (ligand `{C,N,O,F,P,S,Cl,Br,I}` $\times$ protein `{C,N,O,S}` from co-crystal coordinates, `9,960/9,960` valid; **Figure 3**), and their concatenation. Note that the neural MLP's legacy 8-dim pocket slot was zero-filled, making it strictly ligand-only. Four controls audited signal origin: (a) **size-only RF** (`heavy_atoms, MW, rotatable_bonds, TPSA`), (b) **target-identity baseline** (mean $p\text{Aff}$ of the same protein cluster in training, else global mean), (c) **shuffled-pocket RF** (36 pocket features permuted across training rows), and (d) **train-mean**. Split-seed SD (variance across 5 splits) was separated from within-split model-seed SD; seed-42 cluster-bootstrap 95% CIs (1,000 resamples) resampled scaffolds, protein clusters, or rows.

For matched standardization (`scripts/results_v4/exp14_matched_standardization.py`), RDKit `MolStandardize` (largest fragment, `Uncharger`, canonical tautomer) changed `7,484/9,960` (75.14%) SMILES across the full cohort (non-zero formal charges: **`6,041 → 140`** in the full 9,960 cohort). Original- and standardized-SMILES RFs were trained on the **identical** `8,533 / 835` `pdb_id` train/test sets (5 seeds), with cluster-bootstrap CIs and paired Wilcoxon signed-rank tests on molecule-level $|e|$.

![Pocket-contact-feature schematic](../scripts/results_v4/figures/fig04_pocket_contact_schematic.png)  
**Figure 3.** Schematic of the 36 RF-Score-style interaction features: (A) 12.0 Å heavy-atom distance cutoff around a ligand inside a protein pocket using experimental co-crystal coordinates (oracle pose), and (B) the resulting $9\times 4$ ligand–protein element-pair count matrix. *Schematic illustration.*

### 4.4 Generative Modeling and Repaired Docking Protocol

A SELFIES token-level GRU VAE (`latent_dim=64`, 30 epochs, 3 seeds, 10,000 samples/seed) was trained solely on the `9,288`-molecule scaffold-separated generator training pool (`scripts/train_vae_v3.py`), comparing collapsed training (`KL_beta_max=0.05`), partial regularization, and final regularization (free bits `0.15`, word dropout `0.50`, linear warmup to `0.1`) against a simplified STONED-style mutation baseline [30] and real training ligands using `fcd_torch` (same training reference).

Local AutoDock Vina v1.2.7 [29] with Meeko v0.8.0 [31] prepared five receptors (`1X70`, `1IEP`, `2B8L`, `1HVR`, `6LU7`; `1J3I`, `2NSD`, `7LI3` marked unavailable). To fix an earlier PDBQT column-slicing bug (`14/46` atoms matched), repaired evaluation (`scripts/results_v4/exp1r_docking_repair.py`) reconstructed docked RDKit poses directly via `PDBQTMolecule` and `RDKitMolCreate`, removed Meeko macrocycle glue pseudo-atoms (`G0/CG0`), and computed exact-connectivity, symmetry-aware, no-superposition heavy-atom RMSD with `rdMolAlign.CalcRMS`.

---

## 5. Experimental Design

**Table 2** maps each study component to its hypothesis, control, evaluation unit, and completion status. Full internal experiment-ID mappings and per-seed tables reside in the Supplementary Information (`docs/MOL-X_SUPPLEMENTARY.md`).

| Study Component | Hypothesis / Question | Control or Comparator | Evaluation Unit | Status |
| --- | --- | --- | --- | --- |
| Canonical splits & protein30 | Stricter splits reduce leakage & $r$ | Random vs. scaffold vs. protein30 | 5 split seeds (`42–46`) | Completed |
| Affinity controls | Disentangle size, target-ID & pose signal | Size, target-ID, shuffled, mean | 5 splits × 3 model seeds | Completed |
| Matched standardization | Does neutralization improve paired error? | Orig vs. std (`8,533/835` identical) | 5 seeds, cluster CI + Wilcoxon | Completed |
| Outlier & $\text{IC}_{50}$ probes | Check $p\text{Aff}>12$ & cross-endpoint rank | Full vs. excluded; zero-overlap $\text{IC}_{50}$ | 5 RF seeds | Completed |
| SELFIES VAE regularization | Does fixing collapse improve quality? | Collapsed, partial, STONED-style, train | 3 seeds × 10,000 samples | Completed |
| Repaired redocking & score | Verify exact-match pose vs. affinity link | Legacy Hungarian; 24/30 scoring probe | 4 non-covalent + 1 covalent | Completed |
| Docked-pose pocket eval. | Measure drop from crystal to docked poses | Crystal vs. docked contacts ($n=94/120$) | Stratified scaffold test | **Completed** (`underpowered=false`) |
| Controlled 2×2 VAE ablation | Isolate free bits vs. word dropout | `{0, 0.15} × {0, 0.5}` | 2 seeds × 10,000 samples | **Completed** (`exp12_vae_2x2.json`) |
| SMILES-LSTM baseline | Test raw SMILES vs. SELFIES VAE | 2-layer LSTM (`hidden=256`, 3 seeds) | 3 seeds × 10,000 samples | **Completed** (`exp13_smiles_lstm.json`) |
| SELFIES-LSTM matched control | Isolate SELFIES grammar vs. SMILES | Identical 2-layer LSTM (`3` seeds) | 3 seeds × 10,000 samples | **Completed** (`exp16_selfies_lstm.json`) |

**Table 2.** Study design matrix across all completed diagnostic experiments.

---

## 6. Results

### 6.1 Canonical Split Comparison and Negative Controls

Across five canonical split seeds (**Table 3**, **Figure 4**), random-row splitting yielded the highest correlations for every model and dropped sharply under scaffold and 30%-identity protein partitioning. **Split-seed variance (`0.014–0.059`) exceeded within-split model-seed variance (`0.001–0.003`) by 10–35×.** Seed-42 scaffold ligand-only RF reproduced the baseline (`r = 0.5660` vs. `0.5669` legacy 5-seed mean).

The negative and compositional controls cleanly exposed what each representation actually learns:
- **Shuffled-pocket RF** collapsed to near zero (`0.0055–0.0326`) when permuted globally, confirming zero target leakage. However, when shuffled **within ligand heavy-atom-count quintiles**, it recovered **`0.3403` (random), `0.3812` (scaffold), and `0.4059` (protein30)**—demonstrating substantial embedded ligand-size signal.
- **Composition-only RF** (9 ligand element counts + 4 protein pocket contact totals, **zero pairwise terms**) reached **`0.7003 ± 0.0100` (random)**, **`0.6521 ± 0.0441` (scaffold)**, and **`0.5858 ± 0.0418` (protein30)**—matching or slightly *exceeding* the full 36-pair pocket-only RF (`0.7023 / 0.6468 / 0.5719`)! This strongly indicates that the pocket gain reflects **element composition and size** rather than specific pairwise 3D interactions.
- **Target-identity baseline** plunged from **`0.6030`** (random) and **`0.5419`** (scaffold) to **`0.0390`** on 30%-identity protein splits, confirming that protein30 removes target-identity memorization.
- **Size-only RF** (4 descriptors) achieved **`r = 0.4909`** on unseen proteins—statistically indistinguishable from 2,048-bit Morgan RF (seed-42 paired `size − ligand`: `random −0.0775 [−0.1054, −0.0492]`, `scaffold −0.1022 [−0.1574, −0.0543]`, `protein30 +0.0292 [−0.0104, +0.0748]`).
- **Combined crystal-pose RF** outperformed ligand-only RF on every split with cluster-bootstrap 95% CIs strictly above zero (`random`: `[0.0307, 0.0607]`; `scaffold`: `[0.0404, 0.0891]`; `protein30`: `[0.0735, 0.1934]`).

| Model / Control | Random Row $r$ (RMSE) | Murcko Scaffold $r$ (RMSE) | Protein30 $r$ (RMSE) | Protein30 $\Delta r$ 95% CI |
| --- | ---: | ---: | ---: | :---: |
| Combined RF *(crystal)* | `0.7459 ± 0.0097` (`1.3200`) | `0.6766 ± 0.0299` (`1.4073`) | `0.6133 ± 0.0446` (`1.4435`) | `[+0.0735, +0.1934]` |
| Composition-only RF *(no pairs)* | `0.7003 ± 0.0100` (—) | `0.6521 ± 0.0441` (—) | `0.5858 ± 0.0418` (—) | — |
| Pocket-only RF *(crystal)* | `0.7023 ± 0.0124` (`1.3874`) | `0.6468 ± 0.0398` (`1.4417`) | `0.5719 ± 0.0549` (`1.4998`) | `[−0.0190, +0.1497]` |
| Ligand-only RF | `0.6962 ± 0.0143` (`1.4223`) | `0.5972 ± 0.0272` (`1.5478`) | `0.5170 ± 0.0586` (`1.5602`) | `[0.0000, 0.0000]` |
| Ligand-only MLP | `0.6802 ± 0.0123` (`1.4718`) | `0.5576 ± 0.0419` (`1.6630`) | `0.4886 ± 0.0626` (`1.6917`) | `[−0.0458, +0.0220]` |
| Size-only RF (4 desc.) | `0.6189 ± 0.0175` (`1.5282`) | `0.5250 ± 0.0564` (`1.6198`) | `0.4909 ± 0.0302` (`1.6183`) | `[−0.0286, +0.0824]` |
| Target-identity mean | `0.6030 ± 0.0323` (`1.5639`) | `0.5419 ± 0.0655` (`1.6477`) | `0.0390 ± 0.1404` (`1.8839`) | `[−0.5265, −0.0767]` |
| Quintile-shuffled pocket RF | `0.3403 ± 0.0157` (—) | `0.3812 ± 0.0527` (—) | `0.4059 ± 0.0662` (—) | — |
| Shuffled-pocket RF (global) | `0.0055 ± 0.0176` (`1.9968`) | `0.0214 ± 0.0458` (`1.9593`) | `0.0326 ± 0.0303` (`1.8637`) | `[−0.5670, −0.3351]` |
| Train-mean baseline | — (`1.9441`) | — (`1.9283`) | — (`1.8390`) | — |

**Table 3.** Canonical split comparison and controls (5 split seeds `42–46` $\times$ 3 model seeds; mean ± **split SD**; cluster-bootstrap 95% CIs on seed-42 test clusters vs. ligand-only RF). Pocket-only and combined RF use oracle co-crystal coordinates.

![Canonical split comparison with controls](../scripts/results_v4/figures/fig05_canonical_split_controls.png)  
**Figure 4.** Test Pearson $r$ (mean ± split SD across 5 split seeds × 3 model seeds) for all models and controls across (A) random-row, (B) Murcko scaffold, and (C) protein30 (30% global identity) splits.

### 6.2 Matched Standardization, Outlier, and $\text{IC}_{50}$ Sensitivity

Controlling for training-set size by evaluating both representations on the **identical `8,533 / 835` `pdb_id` partition** (**Table 4**, **Figure 5**) revealed that standardization modestly **decreased** correlation ($\Delta r = -0.0132$, cluster-bootstrap CI `[-0.0282, -0.0004]`) and slightly **increased** prediction error ($\Delta\text{RMSE}=+0.0147$, CI `[0.0020, 0.0273]`; Wilcoxon on $|e|$: $W=158,158.5, p=0.01897$, direction: **original lower $|e|$**). This reverses an earlier unmatched comparison (`7,971` vs. `8,533` train rows). Full-cohort formal-charge counts fell from `6,041` to `140` across all `9,960` records (`6,473` train and `584` test SMILES changed within the matched split).

| Condition (matched `8,533 / 835` `pdb_id`) | Pearson $r$ | Spearman $\rho$ | RMSE ($p\text{Aff}$) | MAE ($p\text{Aff}$) |
| --- | ---: | ---: | ---: | ---: |
| Original SMILES (`6,041` charged in full `9,960`) | `0.5632 ± 0.0031` | `0.5569 ± 0.0043` | `1.5590 ± 0.0029` | `1.2434 ± 0.0045` |
| Standardized SMILES (`140` charged in full `9,960`) | `0.5500 ± 0.0019` | `0.5450 ± 0.0017` | `1.5737 ± 0.0019` | `1.2520 ± 0.0024` |
| $\Delta$ (Standardized $-$ Original) [95% CI] | `−0.0132` `[−0.0282, −0.0004]` | `−0.0119` | `+0.0147` `[0.0020, 0.0273]` | `+0.0086` `[−0.0036, 0.0195]` |

**Table 4.** Matched standardization control (5 RF seeds; paired Wilcoxon on $|e|$: $p=0.01897$, original lower $|e|$).

![Matched standardization comparison](../scripts/results_v4/figures/fig06_matched_standardization.png)  
**Figure 5.** Paired original vs. standardized SMILES RF performance on identical `8,533/835` `pdb_id` partitions (mean ± SD across 5 RF seeds).

Removing the `24` high-affinity outliers ($p\text{Aff}>12$: `21` train, `1` val, `2` test) shifted scaffold RMSE by less than `0.01` (`1.5407` full/full vs. `1.5310` full/no-out, `1.5448` no-out/full, `1.5324` no-out/no-out). Evaluating frozen $K_d$/$K_i$ RF on `4,621/5,865` zero-overlap $\text{IC}_{50}$ complexes yielded Spearman $\rho=0.4333\pm0.0034$ ($r=0.4713\pm0.0035$, RMSE `1.3575`), reflecting moderate rank transfer without assay equivalence.

### 6.3 Generative Modeling and Posterior-Collapse Audit

Mitigating posterior collapse (**Figure 6**) raised unweighted KL divergence from `0.0106` nats (collapsed) to `8.1492` nats (final) and the encoded-vs.-prior token-accuracy gap to `0.0910` (above our heuristic `0.05` threshold). However, **Table 5** shows that stronger latent usage worsened distributional fidelity (FCD `13.4986` vs. `10.7208` collapsed and `7.1995` STONED-style) and left only `19.49%` of molecules free of Brenk alerts versus `56.09%` for training ligands. Visual inspection of the **first 12 uncurated valid unique molecules** (**Figure 7**) confirms strained macrocycles and unstable chains in the VAE compared with drug-like training ligands. Standardized-dataset FCD (`16.05` VAE, `8.57` STONED-style) used a different reference set and is **not comparable**. By contrast, the matched 3-seed 2-layer LSTM controls (`emb=128, hidden=256, 30 epochs`) cleanly isolated the representation penalty: **SMILES-LSTM** produced lower raw validity (`0.4816 ± 0.0255`, valid+unique+novel yield `0.4541 ± 0.0288`) but vastly superior chemical fidelity (**FCD `2.5304 ± 0.4632`**, **Brenk clean `49.81% ± 3.30%`**, **SA `3.6556 ± 0.0948`**, **QED `0.5056 ± 0.0332`**), whereas the **identical SELFIES-LSTM** reached near-perfect validity (`0.9999 ± 0.0001`, yield `0.9831 ± 0.0028`) yet suffered severe degradation (**FCD `8.3762 ± 0.2916`**, **Brenk clean `25.57% ± 3.71%`**, **SA `4.7003 ± 0.1219`**, **QED `0.4463 ± 0.0421`**).

Furthermore, the completed controlled **2×2 VAE factorial ablation** (`scripts/results_v4/exp12_vae_2x2.json`, `KL_beta_max=0.1, warmup=15, 30 epochs`; **Table 5b**) cleanly separated regularization from fidelity loss: **free bits (`0.15`) alone** restored latent usage (`KL = 7.9001 ± 0.0068`, `gap = 0.0943 ± 0.0035`) with negligible fidelity penalty (`FCD = 9.7651 ± 0.4895` vs. `9.5575 ± 0.1351`; `Brenk = 24.34%` vs. `24.70%`), whereas **word dropout (`0.50`) alone** failed to prevent collapse (`KL = 0.0047 ± 0.0008`, `gap = 0.0027 ± 0.0001`) while causing almost the entire extra quality penalty (`FCD = 13.7706 ± 0.0475`, `Brenk = 19.07%`). Together, **Table 5** and **Table 5b** attribute the poor fidelity of the final SELFIES GRU VAE to two additive, independently verified sources: **SELFIES representation** (`FCD 2.53 → 8.38`) and **decoder word dropout** (`FCD 9.56/9.77 → 13.77/13.50`).

| Model (10k/seed) | Raw KL | Gap | Val. | Yield | Uniq. | Scaf. Nov. | IntDiv | QED | SA ↓ | FCD ↓ | Brenk | SNN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Collapsed VAE (`v1`, 3s) | `0.0106` | N/L | `0.9998` | N/L | `0.9759` | N/L | N/L | N/L | N/L | `10.7208` | `25.59%` | N/L |
| Partial VAE (`v3a`, 1s) | `2.3571` | `0.0283` | `0.9997` | N/L | `0.9916` | N/L | N/L | N/L | N/L | N/L | N/L | N/L |
| **VAE final (`v3`, 3s)** | **`8.1492`** | **`0.0910`** | **`0.9998`** | N/L | **`0.9918`** | **`0.9855`** | **`0.9189`** | **`0.4153`** | **`4.9313`** | **`13.4986`** | **`19.49%`** | **`0.2367`** |
| **SMILES-LSTM (3s)** | — | — | `0.4816` | `0.4541`* | `0.9682` | `0.9141` | `0.9025` | **`0.5056`** | **`3.6556`** | **`2.5304`** | **`49.81%`** | `0.3384` |
| **SELFIES-LSTM (3s)** | — | — | **`0.9999`** | **`0.9831`** | `0.9911` | `0.9769` | `0.9157` | `0.4463` | `4.7003` | `8.3762` | `25.57%` | `0.2483` |
| STONED-style (3s) | — | — | `0.9883` | N/L | `0.9878` | `0.9081` | `0.9264` | `0.3887` | `4.9836` | `7.1995` | `15.95%` | `0.3776` |
| Train subsample *(ref)* | — | — | `1.0000` | — | `0.6195` | `0.0003` | `0.9031` | `0.4797` | `3.6335` | — | `56.09%` | `1.0000` |

**Table 5.** Generative-model metrics (N/L = not logged in archived run; same training FCD reference across rows; `*` derived from `n_unique × novelty_vs_train / 10,000`).

| Free bits | Word drop | Seeds | Raw KL | Gap | Val. | QED | SA ↓ | FCD ↓ | Brenk |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | `0.00` | 2 | `0.0016 ± 0.0001` | `0.0028 ± 0.0000` | `0.9999` | `0.4401 ± 0.0185` | `4.6987 ± 0.1551` | `9.5575 ± 0.1351` | `24.70% ± 1.49%` |
| `0.00` | `0.50` | 2 | `0.0047 ± 0.0008` | `0.0027 ± 0.0001` | `0.9994` | `0.4022 ± 0.0027` | `4.9824 ± 0.1409` | `13.7706 ± 0.0475` | `19.07% ± 0.48%` |
| **`0.15`** | **`0.00`** | **2** | **`7.9001 ± 0.0068`** | **`0.0943 ± 0.0035`** | **`0.9999`** | **`0.4604 ± 0.0148`** | **`4.5759 ± 0.1520`** | **`9.7651 ± 0.4895`** | **`24.34% ± 1.05%`** |
| `0.15` | `0.50` *(v3)* | 3 | `8.1492` | `0.0910` | `0.9998` | `0.4153 ± 0.0108` | `4.9313 ± 0.0196` | `13.4986 ± 0.1146` | `19.49% ± 1.07%` |

**Table 5b.** Controlled 2×2 SELFIES GRU VAE ablation (`scripts/results_v4/exp12_vae_2x2.json`). Free bits prevents collapse without degrading FCD/Brenk; word dropout fails to prevent collapse and drives the extra fidelity penalty.

![VAE posterior collapse ablation](../scripts/results_v4/figures/fig08_vae_collapse_ablation.png)  
**Figure 6.** Raw unweighted KL divergence (A) and encoded-vs.-prior token-accuracy gap (B) across collapsed, partial, and final SELFIES GRU VAE runs.

![RDKit grid of first 12 valid unique molecules](../scripts/results_v4/figures/fig09_rdkit_molecule_grid.png)  
**Figure 7.** Uncurated RDKit structure grids displaying the **first 12 valid unique molecules in file order** (seed 0; no cherry-picking) with QED and SA scores for (A) SELFIES GRU VAE final, (B) STONED-style baseline, and (C) training reference.

### 6.4 Repaired Non-Covalent Redocking and Scoring Power

Exact-connectivity Meeko pose reconstruction resolved the legacy column-slicing defect and identified `1HVR`'s two extra PDBQT lines as Meeko macrocycle glue pseudo-atoms (`G0: 2`, `CG0: 2`; `44 + 2 = 46` real heavy atoms). Recomputed non-covalent RMSDs (**Table 6**, **Figure 8**) passed `<2.0 Å` for **3/4** targets, while **`1HVR` flipped from `1.9828 Å` (legacy Hungarian) to `3.6249 Å` (FAIL, `46/46` exact match)** because legacy Hungarian assignment swapped unrelated symmetric atoms. SARS-CoV-2 main protease (`6LU7`) was excluded from non-covalent pass/fail counts due to confirmed covalent linkage (`CYS A 145 SG – PJE C 5 C20`, `1.79 Å`, 49 heavy atoms). Across `24/30` finished test complexes (`6` timeouts), Vina scoring correlated weakly and **non-significantly** with experimental $p\text{Aff}$ ($r=-0.3337, p=0.1111$; $\rho=-0.1574, p=0.4626$). The stratified docked-pose pocket evaluation (`94/120` finished) is reported in **Section 6.5**.

| PDB ID | Target | Legacy RMSD (Å) | Repaired RMSD (Å) | Exact HA Match | Status |
| --- | --- | ---: | ---: | :---: | --- |
| `1X70` | DPP-4 | `0.4770` | **`0.3925`** | `28 / 28` | Pass (`<2.0 Å`) |
| `1IEP` | ABL1 kinase | `0.8593` | **`0.6322`** | `37 / 37` | Pass (`<2.0 Å`) |
| `2B8L` | BACE1 | `1.1665` | **`0.6252`** | `41 / 41` | Pass (`<2.0 Å`) |
| `1HVR` | HIV-1 protease | `1.9828` | **`3.6249`** | `46 / 46` (`2 G0` excl.) | **Fail (`>2.0 Å`)** |
| `6LU7` | SARS-CoV-2 Mpro | `4.0306` | Excluded | `49` HA (covalent) | Covalent `LINK` (`1.79 Å`) |

**Table 6.** Repaired Meeko + `rdMolAlign.CalcRMS` non-covalent redocking compared with legacy Hungarian assignment.

![Repaired redocking comparison](../scripts/results_v4/figures/fig07_repaired_redocking.png)  
**Figure 8.** Comparison of legacy element-aware Hungarian RMSDs vs. repaired exact-connectivity `rdMolAlign.CalcRMS` values across four non-covalent complexes (`6LU7` excluded as covalent).

### 6.5 Pose-Perturbed Retrospective Evaluation (Docked-Pose Contact Scoring)

On `94 / 120` stratified scaffold-test complexes that docked cleanly (`20` skipped `HA>65`, `4` timeouts, `2` embedding failures; **powered**, `underpowered=false`), top-pose recovery `<2.0 Å` succeeded for **`31/94` (`32.98%`)**, with **median RMSD `4.556 Å`**. Using these docked poses rather than oracle crystal coordinates degraded pocket-only RF (`r: 0.5312 → 0.4861`, $\Delta r=-0.0451$, $\Delta\text{RMSE}=+0.0629$) and slightly degraded combined RF (`r: 0.6204 → 0.6099`, $\Delta r=-0.0105$, $\Delta\text{RMSE}=+0.0190$; pose-invariant ligand-only RF: `0.5593`, RMSE `1.6359`; **Figure 9**). Vina docking scores on this larger sample correlated moderately with experimental $p\text{Aff}$ ($r=-0.4250, p=1.96\times 10^{-5}$; $\rho=-0.4221, p<10^{-4}$). Controlling for ligand heavy-atom count (Vina vs. HA: $r=-0.3713$), partial correlation remained significant (**partial $r=-0.3615, p=3.45\times 10^{-4}$; partial $\rho=-0.3099, p=2.37\times 10^{-3}$**). **Caveat:** Because the docking box and pocket atoms remain defined from the crystal ligand, this is a *pose-perturbed retrospective evaluation*, not prospective virtual screening.

![Crystal vs docked-pose degradation](../scripts/results_v4/figures/fig10_docked_pose_degradation.png)  
**Figure 9.** Pose-perturbed retrospective evaluation (`n = 94` stratified scaffold-test complexes): (A) crystal-pose vs. Vina docked-pose RF Pearson $r$, and (B) fraction of poses $<2.0\text{ Å}$ alongside absolute Vina score correlation with $p\text{Aff}$.

### 6.6 Goal-Directed Molecular Optimization Benchmark

Under a fixed budget of `5,000` calls against a weak frozen ligand-only RF oracle (`r ≈ 0.57`) gated by `QED ≥ 0.5` and `SA ≤ 4.5` (**Table 8**, **Figure 10**), **no optimization algorithm outperformed simple random training-set sampling** (`top-100 = 8.1587 ± 0.0331`, `top-1 = 9.1845`, `Brenk clean = 71.33%`). Both STONED-style search (`scaffold diversity = 0.1200`) and GraphGA-style mutation (`scaffold diversity = 0.1367`) collapsed onto narrow structural families, and GraphGA-style exhibited severe out-of-distribution divergence against an independent MLP (`oracle − MLP = −1.5362`).

| Method (`5,000` calls, 3 seeds) | Top-100 Obj | Top-1 Obj | Scaf. Div. | IntDiv | Brenk Clean | `oracle − indep RF` | `oracle − indep MLP` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random train sampling** | **`8.1587 ± 0.0331`** | **`9.1845`** | `0.7200` | `0.8689` | **`71.33%`** | `+0.0141` | `−0.3354` |
| STONED-style search | `8.1032 ± 0.2470` | `8.2927` | `0.1200` | `0.4409` | `41.33%` | `−0.0132` | `+0.0649` |
| GraphGA-style mutation | `8.0032 ± 0.2472` | `8.4232` | `0.1367` | `0.5198` | `63.00%` | `+0.1031` | `−1.5362` |
| VAE latent ES (`v3 seed 0`) | `6.6631 ± 0.0168` | `7.2417` | `0.9167` | `0.8776` | `33.33%` | `+0.0191` | `−0.0331` |

**Table 8.** Goal-directed optimization benchmark (`scripts/results_v4/exp15_goal_directed.json`, mean ± SD over 3 seeds).

![Goal-directed optimization curves](../scripts/results_v4/figures/exp15.png)  
**Figure 10.** Top-100 mean objective trajectory over `5,000` calls to the weak ligand-only RF oracle gated by `QED ≥ 0.5` and `SA ≤ 4.5` (mean over 3 seeds).

---

## 7. Discussion

MOL-X contributes an integrated diagnostic audit rather than a new predictive architecture (**Table 7**). First, **split-seed variance dominates model-seed variance**: single-split benchmarks hide substantial uncertainty across unseen scaffolds and proteins. Second, **negative controls are indispensable**: without the target-identity and size-only controls, a ligand-only RF correlation of `0.52` on unseen proteins would look like molecular recognition rather than primarily molecule size (`0.49`). Third, **matched preprocessing reverses careless conclusions**: controlling training rows turned a borderline standardization improvement into a small but significant error increase (`ΔRMSE=+0.0147`, $p=0.01897$). Fourth, **syntactic validity and KL divergence are poor proxies for chemical quality**: the uncurated RDKit grid visually confirms why FCD and Brenk alerts must accompany sequence-VAE reports. Fifth, **pose-mapping details can flip docking verdicts**: excluding Meeko macrocycle pseudo-atoms and forbidding cross-symmetry atom swaps changed `1HVR` from pass to fail.

| Benchmark / Method | Primary Scope | Key Contribution | How MOL-X Differs |
| --- | --- | --- | --- |
| MoleculeNet [6] | Molecular ML suites | Scaffold-split benchmarks | Adds protein30 + negative controls + audit |
| TDC [32] | Multi-task drug datasets | Standardized evaluation APIs | Integrated prototype + failure-mode audit |
| GuacaMol [15] / MOSES [16] | Generative benchmarks | FCD, SNN, diversity, alerts | Applies metrics to expose SELFIES VAE gaps |
| CASF-2016 [2] | Docking scoring suites | Separates 4 docking powers | Audits Meeko pseudo-atoms & covalent `LINK` |
| RF-Score [33] | Crystal-complex scoring | 36 element-pair counts | Pairs with shuffled, size & target-ID controls |
| LIT-PCBA [37] | Debiased VS benchmarks | Unbiased prospective decoy sets | Retrospective PDBbind audit only |
| **MOL-X (this study)** | **Diagnostic pipeline audit** | Unified negative-result audit | Separates demo UI, splits, controls & parser bugs |

**Table 7.** Task-scope positioning of MOL-X against established benchmarks (scope only, not performance superiority).

---

## 8. Limitations and Threats to Validity

Major limitations constrain all claims: (1) **Zero wet-lab, clinical, or prospective virtual-screening testing**; (2) **Oracle crystal poses**: combined and pocket-only RF require experimental co-crystal coordinates; (3) **Two-seed ablation cell counts**: the controlled 2×2 VAE ablation (`exp12_vae_2x2.json`) used 2 seeds for the three newly run cells vs. 3 seeds for the reused `v3 final` cell, and recorded 0–2 RDKit bond-stereo Murcko fallback molecules per seed (explicitly counted, never dropped); (4) **Residual overlap in protein30**: despite zero protein-cluster overlap, `115–161` SMILES and `133–158` scaffolds still spanned train and test; (5) **Missing external generators**: no full-scale external GraphGA [34], REINVENT [35], or JT-VAE [36] baselines (only lightweight local reimplementations for the goal-directed probe); (6) **Small docking set**: four non-covalent redocking targets and 24 scoring-power complexes; (7) **Assay heterogeneity**: $\text{IC}_{50}$ probe is rank-only; `60.0%` of original training ligands carried formal charge; and (8) **Static environment**: CPU-only execution on Windows 11.

---

## 9. Conclusion

Across PDBbind v2020R1, MOL-X demonstrates that split definitions, negative controls, matched standardization, uncurated chemical inspection, and exact docking atom mapping substantially reshape conclusions drawn from computational drug-discovery pipelines. By separating demo software from frozen research artifacts and disclosing negative results, parser failures, and incomplete experiments explicitly, this work establishes a reproducible diagnostic baseline ready for faculty review and future docked-pose and generative extensions.

---

## Declarations

**Author contributions (CRediT draft):** Mandadi Yeshwanth Reddy: Software, Methodology, Data curation, Formal analysis, Writing – original draft. Madichetty Manoj Srivathsal: Resources, Validation, Investigation, Writing – review and editing. `[AUTHORS CONFIRM: official roles and Prof. Balarama Murthy placement]`

**Funding:** `[AUTHORS CONFIRM: no external funding confirmed.]`

**Competing interests:** `[AUTHORS CONFIRM: financial/non-financial conflicts declaration.]`

**AI-use disclosure:** AI assistants (Claude and Gemini through the Antigravity IDE) were used to draft and refactor code, run analyses and edit the manuscript; the authors reviewed outputs and verified reported numbers against saved result files. `[AUTHORS CONFIRM]`

**Data and code availability:** Code, scripts, and frozen outputs are available at https://github.com/reyashwanthreddy343-byte/MOL-X (MIT License). Raw PDBbind v2020R1 structures are excluded per upstream licensing. AutoDock Vina v1.2.7 is unmodified under Apache-2.0.

**Acknowledgments:** We thank Penda Rakshita Yadhav, Laksh Kumar, and Narepalem Preethi for support, and Prof. Balarama Murthy `[AUTHORS CONFIRM: designation]` for supervision.

---

## References

1. Liu Z, Su M, Han L, et al. Forging the basis for developing protein–ligand interaction scoring functions. *Acc Chem Res*. 2017;50(2):302–309. [https://doi.org/10.1021/acs.accounts.6b00491](https://doi.org/10.1021/acs.accounts.6b00491)
2. Su M, Yang Q, Du Y, et al. Comparative assessment of scoring functions: The CASF-2016 update. *J Chem Inf Model*. 2019;59(2):895–913. [https://doi.org/10.1021/acs.jcim.8b00545](https://doi.org/10.1021/acs.jcim.8b00545)
3. Wallach I, Heifets A. Most ligand-based classification benchmarks reward memorization rather than generalization. *J Chem Inf Model*. 2018;58(5):916–932. [https://doi.org/10.1021/acs.jcim.7b00403](https://doi.org/10.1021/acs.jcim.7b00403)
4. Sieg J, Flachsenberg F, Rarey M. In need of bias control: Evaluating chemical data for machine learning in structure-based virtual screening. *J Chem Inf Model*. 2019;59(3):947–961. [https://doi.org/10.1021/acs.jcim.8b00712](https://doi.org/10.1021/acs.jcim.8b00712)
5. Volkov M, Turk J-A, Drizard N, et al. On the frustration to predict binding affinities from protein–ligand structures with deep neural networks. *J Med Chem*. 2022;65(11):7946–7958. [https://doi.org/10.1021/acs.jmedchem.2c00487](https://doi.org/10.1021/acs.jmedchem.2c00487)
6. Wu Z, Ramsundar B, Feinberg EN, et al. MoleculeNet: a benchmark for molecular machine learning. *Chem Sci*. 2018;9(2):513–530. [https://doi.org/10.1039/c7sc02664a](https://doi.org/10.1039/c7sc02664a)
7. Landrum G, et al. RDKit: Open-source cheminformatics (v2026.3.1). [https://www.rdkit.org](https://www.rdkit.org)
8. Kingma DP, Welling M. Auto-encoding variational Bayes. *ICLR*. 2014. [https://doi.org/10.48550/arXiv.1312.6114](https://doi.org/10.48550/arXiv.1312.6114)
9. Gómez-Bombarelli R, Wei JN, Duvenaud D, et al. Automatic chemical design using a data-driven continuous representation of molecules. *ACS Cent Sci*. 2018;4(2):268–276. [https://doi.org/10.1021/acscentsci.7b00572](https://doi.org/10.1021/acscentsci.7b00572)
10. Bowman SR, Vilnis L, Vinyals O, et al. Generating sentences from a continuous space. *CoNLL*. 2016:10–21.
11. Kingma DP, Salimans T, Jozefowicz R, et al. Improved variational inference with inverse autoregressive flow. *NeurIPS*. 2016;29:4743–4751.
12. Fu H, Li C, Liu X, et al. Cyclical annealing schedule: A simple approach to mitigating KL vanishing. *NAACL-HLT*. 2019:240–250.
13. Lucas J, Tucker G, Grosse RB, Norouzi M. Don't blame the ELBO! A linear VAE perspective on posterior collapse. *NeurIPS*. 2019;32:9403–9413.
14. Razavi A, van den Oord A, Poole B, Vinyals O. Preventing posterior collapse with δ-VAEs. *ICLR*. 2019. [https://doi.org/10.48550/arXiv.1901.03416](https://doi.org/10.48550/arXiv.1901.03416)
15. Brown N, Fiscato M, Segler MHS, Vaucher AC. GuacaMol: Benchmarking models for de novo molecular design. *J Chem Inf Model*. 2019;59(3):1096–1108. [https://doi.org/10.1021/acs.jcim.8b00839](https://doi.org/10.1021/acs.jcim.8b00839)
16. Polykovskiy D, Zhebrak A, Sanchez-Lengeling B, et al. Molecular Sets (MOSES): A benchmarking platform for molecular generation models. *Front Pharmacol*. 2020;11:565644. [https://doi.org/10.3389/fphar.2020.565644](https://doi.org/10.3389/fphar.2020.565644)
17. Preuer K, Renz P, Unterthiner T, et al. Fréchet ChemNet Distance: A metric for generative models for molecules in drug discovery. *J Chem Inf Model*. 2018;58(9):1736–1741. [https://doi.org/10.1021/acs.jcim.8b00234](https://doi.org/10.1021/acs.jcim.8b00234)
18. Cheng Y-C, Prusoff WH. Relationship between the inhibition constant ($K_i$) and the concentration of inhibitor which causes 50 per cent inhibition ($I_{50}$). *Biochem Pharmacol*. 1973;22(23):3099–3108. [https://doi.org/10.1016/0006-2952(73)90196-2](https://doi.org/10.1016/0006-2952(73)90196-2)
19. Weininger D. SMILES, a chemical language and information system. *J Chem Inf Comput Sci*. 1988;28(1):31–36. [https://doi.org/10.1021/ci00057a005](https://doi.org/10.1021/ci00057a005)
20. Krenn M, Häse F, Nigam A, et al. Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation. *Mach Learn Sci Technol*. 2020;1(4):045024. [https://doi.org/10.1088/2632-2153/aba947](https://doi.org/10.1088/2632-2153/aba947)
21. Bemis GW, Murcko MA. The properties of known drugs. 1. Molecular frameworks. *J Med Chem*. 1996;39(15):2887–2893. [https://doi.org/10.1021/jm9602928](https://doi.org/10.1021/jm9602928)
22. Rogers D, Hahn M. Extended-Connectivity Fingerprints. *J Chem Inf Model*. 2010;50(5):742–754. [https://doi.org/10.1021/ci100050t](https://doi.org/10.1021/ci100050t)
23. Bickerton GR, Paolini GV, Besnard J, Muresan S, Hopkins AL. Quantifying the chemical beauty of drugs. *Nat Chem*. 2012;4(2):90–98. [https://doi.org/10.1038/nchem.1243](https://doi.org/10.1038/nchem.1243)
24. Ertl P, Schuffenhauer A. Estimation of synthetic accessibility score of drug-like molecules. *J Cheminform*. 2009;1:8. [https://doi.org/10.1186/1758-2946-1-8](https://doi.org/10.1186/1758-2946-1-8)
25. Lipinski CA, Lombardo F, Dominy BW, Feeney PJ. Experimental and computational approaches to estimate solubility and permeability. *Adv Drug Deliv Rev*. 2001;46(1–3):3–26. [https://doi.org/10.1016/s0169-409x(00)00129-0](https://doi.org/10.1016/s0169-409x(00)00129-0)
26. Baell JB, Holloway GA. New substructure filters for removal of pan assay interference compounds (PAINS). *J Med Chem*. 2010;53(7):2719–2740. [https://doi.org/10.1021/jm901137j](https://doi.org/10.1021/jm901137j)
27. Brenk R, Schipani A, James D, et al. Lessons learnt from assembling screening libraries for drug discovery for neglected diseases. *ChemMedChem*. 2008;3(3):435–444. [https://doi.org/10.1002/cmdc.200700139](https://doi.org/10.1002/cmdc.200700139)
28. Trott O, Olson AJ. AutoDock Vina: Improving the speed and accuracy of docking. *J Comput Chem*. 2010;31(2):455–461. [https://doi.org/10.1002/jcc.21334](https://doi.org/10.1002/jcc.21334)
29. Eberhardt J, Santos-Martins D, Tillack AF, Forli S. AutoDock Vina 1.2.0: New docking methods, expanded force field, and Python bindings. *J Chem Inf Model*. 2021;61(8):3891–3898. [https://doi.org/10.1021/acs.jcim.1c00203](https://doi.org/10.1021/acs.jcim.1c00203)
30. Nigam A, Pollice R, Krenn M, et al. Beyond generative models: STONED algorithm for molecules using SELFIES. *Chem Sci*. 2021;12(20):7079–7090. [https://doi.org/10.1039/d1sc00231g](https://doi.org/10.1039/d1sc00231g)
31. Forli Lab. Meeko: preparation of small molecules for AutoDock (v0.8.0). [https://github.com/forlilab/meeko](https://github.com/forlilab/meeko)
32. Huang K, Fu T, Gao W, et al. Therapeutics Data Commons: Machine learning datasets and tasks for drug discovery. *NeurIPS Datasets & Benchmarks*. 2021. [https://doi.org/10.48550/arXiv.2102.09548](https://doi.org/10.48550/arXiv.2102.09548)
33. Ballester PJ, Mitchell JBO. A machine learning approach to predicting protein–ligand binding affinity with applications to molecular docking. *Bioinformatics*. 2010;26(9):1169–1175. [https://doi.org/10.1093/bioinformatics/btq112](https://doi.org/10.1093/bioinformatics/btq112)
34. Jensen JH. A graph-based genetic algorithm and generative model/MCTS for exploration of chemical space. *Chem Sci*. 2019;10(12):3567–3572. [https://doi.org/10.1039/c8sc05372c](https://doi.org/10.1039/c8sc05372c)
35. Olivecrona M, Blaschke T, Engkvist O, Chen H. Molecular de-novo design through deep reinforcement learning. *J Cheminform*. 2017;9:48. [https://doi.org/10.1186/s13321-017-0235-x](https://doi.org/10.1186/s13321-017-0235-x)
36. Jin W, Barzilay R, Jaakkola T. Junction tree variational autoencoder for molecular graph generation. *ICML (PMLR)*. 2018;80:2323–2332.
37. Tran-Nguyen V-K, Jacquemard C, Rognan D. LIT-PCBA: An unbiased data set for machine learning and virtual screening. *J Chem Inf Model*. 2020;60(9):4263–4273. [https://doi.org/10.1021/acs.jcim.0c00155](https://doi.org/10.1021/acs.jcim.0c00155)
