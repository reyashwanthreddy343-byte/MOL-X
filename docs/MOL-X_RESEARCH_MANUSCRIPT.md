# MOL-X: Diagnostic Benchmarking of Affinity Scoring, Molecular Generation, and Docking on PDBbind v2020R1

**Short Title:** MOL-X Diagnostic Benchmark on PDBbind v2020R1  
**Article Type:** Article — *Journal of Chemical Information and Modeling* (ACS) submission draft (`v1.3`; computational study; no wet-lab validation)  
**Authors:** Mandadi Yeshwanth Reddy¹\* (`reyashwanthreddy343@gmail.com`, `[AUTHORS CONFIRM: ORCID]`), Madichetty Manoj Srivathsal¹ (`[AUTHORS CONFIRM: ORCID]`)  
**Affiliation:** Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India  
**Academic Supervisor:** Prof. Balarama Murthy (`[AUTHORS CONFIRM: official designation and authorship vs. acknowledgment status]`)  
**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X | **License:** MIT

---

## Abstract

**Background:** Open-source drug-discovery prototypes often combine ML affinity scoring, *de novo* generation, and docking behind web UIs. Without systematic audits, data leakage, unstandardized chemistry, oracle crystal poses, sequence-model collapse, and parser bugs distort reported performance.

**Methods:** From PDBbind v2020R1 (`19,037` lines), we curated `9,960` exact-operator $K_d$/$K_i$ complexes and kept `5,865` $\text{IC}_{50}$ rows separate. We evaluated ligand-only RF, MLP, and `36`-pair crystal-contact models plus negative controls (size-only, target-identity, shuffled-pocket, `13`-feature composition-only) across five canonical split seeds (`42–46`) for random, Bemis–Murcko scaffold, and `30%`-identity protein splits (`protein30`, `2,144` clusters). We ran matched charge standardization (`8,533/835`), outlier (`n=24`) and $\text{IC}_{50}$ (`n=4,621`) probes, repaired Meeko redocking plus `exhaustiveness=32` robustness, `2×2` SELFIES GRU VAE ablation, matched `SMILES-` vs. `SELFIES-LSTM` controls, and `5,000`-call goal-directed optimization.

**Results:** Random-row ligand-only RF (`r = 0.6962 ± 0.0143`) dropped to `0.5972 ± 0.0272` (scaffold) and `0.5170 ± 0.0586` (`protein30`); split-SD to model-SD ratios spanned `0.35–27.88×` (median `9.00×`; `2.62–27.88×` unshuffled). Size-only RF reached `0.4909` on `protein30`, target-identity fell `0.6030 → 0.0390`, and `13`-feature composition-only RF (`0.5858`) beat `36`-pair pocket-only RF (`0.5719`; `Δr = +0.0397 [0.0131, 0.0653]`). Docked poses (`n=94/120`, `32.98%` `<2.0 Å`) degraded pocket-only RF (`0.5312 → 0.4861`). Matched standardization worsened error (`ΔRMSE = +0.0147`, `p = 0.01897`). Repaired redocking passed `3/4` non-covalent targets (`1HVR = 3.6249 Å`). In the `2×2` VAE ablation, free bits restored latent use (`KL = 7.9001`, `gap = 0.0943`, `FCD = 9.7651`) while word dropout drove FCD loss (`13.7706`); on PDBbind all VAE cells trailed `SMILES-LSTM` (`FCD = 2.5304`, `Brenk = 49.81%`). Replicating on `100,000` approved `MOSES` molecules (Tesla T4 GPU, `15` epochs), legacy `selfies_vae_v3` again suffered severe degradation (`FCD = 10.5063`, `Brenk = 42.27%`) despite `1.0000` validity, whereas upgraded **`molx_v2_gpt_aug`** achieved the best SMILES validity (`0.9921`), V×U×N yield (`0.9826`), Brenk clean rate (`88.19%`), QED (`0.8271`), and SA (`2.2625`) — trading higher `FCD` (`1.4886`) against `smiles_lstm` (`0.4830`) and `molgpt_char` (`0.4907`). Goal-directed `random_train` drew `99.0%` of its top-100 from oracle training data.

**Conclusions:** MOL-X is not a discovery engine or leading generator; it provides a reproducible diagnostic audit of split leakage, controls, representation penalties, docking defects, and external dataset utility (`EXP-18`: frozen MOL-X `IC50` RF reached `r = 0.4937` on `1,014` zero-overlap MoleculeNet `BACE` inhibitors vs. `0.2063` for mismatched `Kd/Ki`).

**Key points**
- Random-row splitting inflated affinity correlation by `+0.1792` over `protein30` splits; split-seed SD exceeded model-seed SD by `2.62–27.88×` across all unshuffled models.
- Negative controls showed shuffled-pocket `r` near zero (`0.0055–0.0326`), `protein30` removal of target-identity memorization (`0.6030 → 0.0390`), and `13`-feature element composition matching `36`-pair pocket RF (`Δr = +0.0397` on `protein30`).
- Matched standardization slightly worsened RF error (`ΔRMSE = +0.0147`, `p = 0.01897`), reversing an earlier unmatched comparison.
- Free bits restored VAE latent usage without worsening FCD (`9.77` vs. `9.56`), whereas word dropout drove fidelity loss (`13.77`), and `SMILES-LSTM` (`FCD = 2.53`) beat all SELFIES models (`7.20–13.77`).
- Random training sampling in goal-directed search drew `99.0%` of its top-100 from the oracle's training set, while exact-match Meeko redocking reclassified `1HVR` from `1.98 Å` to `3.62 Å`.
- On `100,000` approved `MOSES` molecules (T4 GPU), upgraded `molx_v2_gpt_aug` outperformed all SMILES baselines on validity (`99.21%`), V×U×N yield (`98.26%`), Brenk (`88.19%`), QED (`0.8271`), and SA (`2.2625`), with a `top-p` `FCD` trade-off (`1.4886` vs. `0.4830` `smiles_lstm`).

**Keywords:** PDBbind v2020R1; scaffold split; protein sequence split; data leakage; RF-Score; binding affinity; SELFIES VAE; posterior collapse; AutoDock Vina; diagnostic benchmark

## Abbreviations

API, application programming interface; CASF, Comparative Assessment of Scoring Functions; CI, confidence interval; ECFP4, extended-connectivity fingerprint (radius 2); FCD, Fréchet ChemNet Distance; FP, fingerprint; GRU, gated recurrent unit; HA, heavy atom; HBA/HBD, hydrogen-bond acceptor/donor; $\text{IC}_{50}$, half-maximal inhibitory concentration; IntDiv, internal diversity; $K_a/K_d/K_i$, association/dissociation/inhibition constant; KL, Kullback–Leibler divergence; MAE, mean absolute error; ML, machine learning; MLP, multilayer perceptron; MW, molecular weight; NW, Needleman–Wunsch; PAINS, pan-assay interference compounds; $p\text{Aff}$, $-\log_{10}(\text{molar affinity})$; PDB/PDBQT, Protein Data Bank / AutoDock format; QED, quantitative estimate of drug-likeness; RF, random forest; RMSD, root-mean-square deviation; RMSE, root-mean-square error; SA, synthetic accessibility; SD, standard deviation; SDF, structure-data file; SELFIES, Self-Referencing Embedded Strings; SMILES, Simplified Molecular Input Line Entry System; SNN, similarity to nearest neighbor; TPSA, topological polar surface area; VAE, variational autoencoder; VS, virtual screening.

---

## 1. Introduction

Small-molecule drug discovery seeks low-molecular-weight organic compounds that modulate disease-relevant protein targets safely and selectively. Computational methods—cheminformatics, machine learning (ML), generative modeling, and structure-based docking—organize chemical libraries, propose candidate hypotheses, and analyze structure–activity relationships prior to laboratory synthesis [1, 2]. Yet small academic software prototypes routinely conflate computational plausibility with biological utility, presenting uncalibrated metrics or interactive web demonstrations as evidence of discovery capability.

Four recurring failure modes distort reported computational drug-discovery results. First, **data leakage** from random splits allows identical scaffolds or homologous proteins to populate both training and test sets, producing inflated accuracy estimates that degrade sharply on unseen chemotypes or target families [3–6]. Second, **representation and endpoint artifacts** arise when protonation states inherited from crystallization buffers go unstandardized, when non-interchangeable affinity measurements ($K_d$, $K_i$, $\text{IC}_{50}$) are pooled, or when simple molecular-size confounding masquerades as target-specific binding [5, 7]. Third, **generative metric traps** occur when sequence variational autoencoders (VAEs) suffer posterior collapse [8–14] or when valence-guaranteed grammars such as SELFIES achieve near-100% syntactic validity while degrading distribution fidelity and medicinal-chemistry quality [15–17]. Fourth, **structural and software opacity** arises when empirical docking pose recovery is mistaken for affinity ranking [2], when atom-parsing bugs silently distort RMSD values, or when a web demonstration layer is confused with a research pipeline.

Rather than introducing a new predictive architecture or leading generative model, **MOL-X** performs an end-to-end diagnostic audit across PDBbind v2020R1 [1] organized around six explicit research questions:
- **RQ1 (Software Separation):** What separates the interactive web application from the benchmarked research pipeline?
- **RQ2 (Split Leakage & Variance):** How strongly do canonical random-row, Bemis–Murcko scaffold, and `30%`-identity protein splits (`protein30`) alter correlation and split-to-split variability?
- **RQ3 (Signal Origin Controls):** Do negative and compositional controls expose leakage, target-identity memorization, size confounding, or crystal-pose dependence?
- **RQ4 (Preprocessing & Endpoints):** Does matched charge/tautomer standardization improve paired prediction error, and how sensitive are models to high-affinity outliers and cross-endpoint $\text{IC}_{50}$ transfer?
- **RQ5 (Generative Regularization & Grammar):** Does restoring latent-space usage in a SELFIES GRU VAE improve chemical quality, or do decoder word dropout and SELFIES grammar independently drive distributional degradation?
- **RQ6 (Docking & Optimization Audit):** Do repaired non-covalent redocking, high-exhaustiveness robustness checks, docked-pose contact scoring, and novelty-filtered goal-directed optimization support docking- or oracle-based ranking?

By answering **RQ1–RQ6** with frozen JSON outputs, negative controls, and explicit disclosures of every negative result, this study establishes a reproducible diagnostic benchmark rather than a clinically or experimentally validated drug-discovery platform.

---

## 2. Background

This section introduces core chemistry, biology, binding-affinity, ML, generative-modeling, and docking concepts from scratch so readers from computer science can follow the study without prior medicinal-chemistry training (**Table 1**).

### 2.1 Molecules, Atoms, Bonds, and Chemical State

All matter consists of **elements** whose smallest chemical units are **atoms** (a nucleus of **protons** and **neutrons** surrounded by **electrons**). Proton count (atomic number $Z$) defines the element; carbon ($Z=6$), nitrogen ($Z=7$), oxygen ($Z=8$), and hydrogen ($Z=1$) dominate organic medicines. Atoms share outer-shell (**valence**) electrons to form strong **covalent bonds** (~1.2–1.5 Å), assembling into **molecules**. For example, aspirin has chemical formula $\text{C}_9\text{H}_8\text{O}_4$ and **molecular weight (MW)** 180.16 Da. Recurring substructures called **functional groups** (e.g., carboxylic acids, amides, aromatic rings) govern reactivity, solubility, and pocket binding.

**Isomers** share a formula with different atom connectivity; **stereoisomers** share connectivity but differ in 3D orientation (chiral centers $R/S$ and double-bond geometry $E/Z$). In water, **pH** and acid–base equilibria ($\text{p}K_a$) cause **protonation** (positive **formal charge**) or **deprotonation** (negative charge). **Tautomers** are interconverting proton-shift isomers, and **salts** pair charged molecules with counter-ions (illustrated in Supplementary **Figure S1**). Because crystallographic files frequently retain non-neutral charges from crystallization buffers, standardization changes the exact strings and fingerprints presented to ML models.

### 2.2 Proteins, Binding Pockets, and Ligands

**Proteins** are chains of 20 standard **amino acids** linked by **peptide bonds**, folding across primary (sequence), secondary ($\alpha$-helices, $\beta$-sheets), tertiary (3D shape), and quaternary (multi-chain) levels (**Figure 1**). Folding forms recessed **binding pockets** (active sites) on a **biological target** (**receptor**). A **ligand** is any smaller molecule that attaches inside a pocket—distinct from a **drug candidate** (preclinical testing), an **approved drug** (regulatory clearance), or a **validated therapeutic** (proven clinical efficacy). Binding relies mainly on weak reversible **non-covalent forces** (hydrogen bonds, electrostatic salt bridges, hydrophobic packing, van der Waals forces, and $\pi$-stacking), although some ligands form **covalent bonds** with reactive pocket residues (such as SARS-CoV-2 main protease `6LU7`). **Figure 2** illustrates a real crystallographic pocket (`1IEP`: ABL1 kinase bound to imatinib) with computed donor–acceptor contacts $\le 3.5\text{ Å}$.

![Protein folding and non-covalent forces schematic](../scripts/results_v4/figures/fig_fc_background_schematic.png)  
**Figure 1.** Schematic: (A) folding of a linear amino-acid chain into a tertiary protein pocket holding a bound ligand, and (B) the five major non-covalent interaction types. *Schematic illustration; does not depict atomic coordinates or binding energetics.*

![Real 3D pocket view of 1IEP](../scripts/results_v4/figures/fig_fd_1iep_3d.png)  
**Figure 2.** Real 3D view of PDB `1IEP` (ABL1 kinase chain A residues within `6.0 Å`, light grey) and crystal imatinib (blue), with RDKit-typed donor–acceptor polar contacts $\le 3.5\text{ Å}$ shown as dashed orange lines (`ILE360:O 2.67 Å`, `THR315:OG1 2.88 Å`, `ASP381:N 2.90 Å`, `MET318:N 2.90 Å`, `GLU286:OE2 3.00 Å`, `HIS361:O 3.19 Å`, `MET290:SD 3.31 Å`). *Shows static crystal geometry only; does not establish individual contact free energies.*

### 2.3 Binding Affinity, Logarithmic Scales, and Docking Scores

Reversible binding $P + L \rightleftharpoons PL$ defines association ($K_a$) and dissociation ($K_d$) constants:

$$K_a = \frac{[PL]}{[P][L]}, \qquad K_d = \frac{[P][L]}{[PL]} = \frac{1}{K_a}, \qquad \Delta G^\circ = RT \ln\!\left(\frac{K_d}{C^\circ}\right) \tag{1}$$

Lower $K_d$ and more negative standard Gibbs free energy $\Delta G^\circ$ indicate tighter binding ($1\text{ nM}$ binds $1,000\times$ tighter than $1\ \mu\text{M}$). ML benchmarks transform molar affinity to $p\text{Aff} = -\log_{10}(\text{concentration in M})$: $1\text{ mM}=3$, $1\ \mu\text{M}=6$, $1\text{ nM}=9$, and $1\text{ pM}=12$ (**Figure 3**). Every 1-unit change equals a 10-fold potency shift; thus $\text{RMSE}=1.54$ implies a root-mean-square fold error of $10^{1.54}\approx 34.7\times$.

Crucially, **$K_d$** (equilibrium binding), **$K_i$** (equilibrium enzyme inhibition), and **$\text{IC}_{50}$** (50% functional-assay inhibition) are **not interchangeable**. Under competitive inhibition, the Cheng–Prusoff relation [18] links them via substrate concentration $[S]$ and Michaelis constant $K_m$: $K_i = \text{IC}_{50} / (1 + [S]/K_m)$. Separately, a **docking score** (kcal/mol) is a fast empirical estimate assuming a rigid protein and simplified solvent, *not* a measured experimental free energy.

![Logarithmic pAff scale ruler](../scripts/results_v4/figures/fig_ff_paff_ruler.png)  
**Figure 3.** Logarithmic binding-affinity ruler linking molar $K_d$/$K_i$ (`1 mM` to `1 pM`), $p\text{Aff}$ (`3` to `12`), and approximate $\Delta G^\circ$ at `298 K`, illustrating `1` $p\text{Aff}$ unit (`10×`) and `RMSE = 1.54` (`~34.7×` fold error, derived). *Scale reference only; does not establish assay equivalence between $K_d$, $K_i$, and $\text{IC}_{50}$.*

### 2.4 Molecular Representations, Machine Learning, and Metrics

Computers represent molecules as **graphs** (atoms = nodes, bonds = edges), serialized as **SMILES** [19] (unique **canonical SMILES** or stereochemical **isomeric SMILES**) or valence-guaranteed **SELFIES** [20]. **Bemis–Murcko scaffolds** [21] strip side chains to retain core ring skeletons. **Morgan fingerprints (ECFP4)** [22] hash radius-2 circular neighborhoods into 2,048 binary bits; pairwise similarity uses the **Tanimoto coefficient** $T(\mathbf{a},\mathbf{b}) = (\mathbf{a}^\top\mathbf{b})/(\|\mathbf{a}\|_1+\|\mathbf{b}\|_1-\mathbf{a}^\top\mathbf{b})$.

**Random Forest (RF)** averages randomized decision trees; **multilayer perceptrons (MLPs)** stack nonlinear dense layers. Training fits parameters, validation selects settings, and test measures held-out generalization. **Random splitting** acts like an exam with leaked practice questions, whereas **scaffold splitting** tests unseen ring cores and **protein splitting** tests unseen target families (**Figure 4**). Model accuracy uses **Pearson $r$** (linear correlation), **Spearman $\rho$** (rank order), **RMSE**, and **MAE** ($p\text{Aff}$ units; lower is better). Generative models—here a **GRU variational autoencoder (VAE)** [8, 9]—encode sequences into a 64-dimensional latent space and balance reconstruction against **KL divergence** toward a normal prior. **Posterior collapse** occurs when KL approaches zero and the decoder ignores the latent code; mitigations include **KL warmup**, **free bits**, and **word dropout** [10–14]. Quality requires distributional **Fréchet ChemNet Distance (FCD)** [17] (lower = closer to real chemistry), **SNN** [16], **QED** [23], **SA** [24], **Lipinski** [25], **PAINS** [26], and **Brenk** [27] filters—never validity alone. **AutoDock Vina** [28, 29] docking separates **docking power** (native pose **RMSD** $<2.0\text{ Å}$) from **scoring power** (correlation with experimental affinity) [2].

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
**Figure 4.** Schematic: comparison of (A) random-row, (B) Bemis–Murcko scaffold, and (C) `protein30` (`30%` global-identity) splits, highlighting what overlaps remain and what generalization question each partition tests. *Schematic illustration; actual overlap counts appear in Supplementary Section S3.*

> **Plain-Language Summary Box:** Think of MOL-X as a quality-control inspector rather than a drug inventor. Just as a school exam becomes artificially easy if practice questions reappear verbatim, ML models look far more accurate under random data splits than on genuinely new molecules or proteins. Likewise, a molecule generator that always outputs grammatically valid text (SELFIES) can still produce chemically strained structures that fail medicinal-chemistry filters. MOL-X measures these gaps across a `9,960`-complex public benchmark so flaws are visible before any laboratory claims are made.

---

## 3. Software Architecture

Repository and live-API inspection confirmed that MOL-X consists of two strictly separated layers (**Figure 5**):

- **Layer A — Interactive web demonstration layer (React + Vite frontend, FastAPI backend):** Provides visual inspection across seven pages (`Dashboard`, `Generate`, `Projects`, `Datasets`, `Research`, `Hybrid Lab`, and `About MOL-X`). The `Generate` page runs a lightweight 5-feature tabular MLP (`47,429` parameters) mapped to a **30-SMILES hardcoded lookup pool**—it is **not** the benchmarked SELFIES GRU VAE. Live inspection and repair fixed three defects: (1) FDA similarity search previously returned empty lists silently due to RDKit binary deserialization; it now uses `rdFingerprintGenerator` with explicit warning logging; (2) `/diffusion-stages/{smiles_b64}` previously truncated SMILES into invalid strings and displayed stale "EGNN" text; it now emits valid canonical/scaffold snapshots explicitly labeled `illustrative_only: True`; and (3) local folder selection previously redirected silently to a synthetic demo dataset; it is now disabled with a ZIP-upload notice and a visible `"DEMO ONLY"` banner. Automated FastAPI tests pass (`3/3`) and frontend TypeScript checks pass without error (`0`).
- **Layer B — Benchmarked research pipeline:** Standalone Python scripts producing immutable JSON/CSV outputs across three versioned result directories (`scripts/results_v2/`, `scripts/results_v3/`, and `scripts/results_v4/`). All quantitative findings in this paper originate strictly from Layer B.

![Two-layer software architecture](../scripts/results_v4/figures/fig_fb_two_layer_arch.png)  
**Figure 5.** Two-layer MOL-X software architecture separating Layer A (interactive web demo with 30-SMILES lookup) from Layer B (standalone benchmarked research scripts). *Architectural diagram; does not represent benchmark performance.*

---

## 4. Methods

### 4.1 Data Curation and Cohort Characteristics

From PDBbind v2020R1 (`backend/app/data/pdbbind/index/INDEX_general_PL.2020R1.lst`, `19,037` data lines) [1], `scripts/preprocess_pdbbind_v2.py` retained exact-operator (`=`) records, excluded `"covalent"` (`637`) and `"incomplete ligand structure"` (`112`) comments, required local complex folders (`2,190` missing excluded), removed non-exact operators (`<`: `149`, `~`: `114`, `<=`: `7`), and validated ligand `.sdf` files in RDKit (`3` failures; **Figure 6**, **Table 2**). Molar units converted to $p\text{Aff} = -\log_{10}(M)$ (`mM` to `fM`). Exact $K_d$/$K_i$ entries formed the main cohort (`9,960` rows: `7,971` train / `997` val / `992` test under seed-42 scaffold split), while $\text{IC}_{50}$ entries (`5,865` rows, `5,432` unique SMILES, `3,929` scaffolds) were stored separately. In the full `9,960`-row cohort, `6,041` ligands carried non-zero formal charge (`4,779/7,971` = `60.0%` in seed-42 train), `962` rows had empty (acyclic) Bemis–Murcko scaffolds and were pinned to training, and duplicate canonical SMILES across complexes (`7,640` unique SMILES across `9,960` rows) were preserved per complex and grouped by scaffold so no SMILES crossed split boundaries.

![Data curation funnel](../scripts/results_v4/figures/fig_fa_curation_funnel.png)  
**Figure 6.** PDBbind v2020R1 data curation funnel from `19,037` index entries to `9,960` exact $K_d$/$K_i$ complexes and `5,865` separate $\text{IC}_{50}$ entries (`split_report.json`). *Shows record counts after deterministic filtering; does not assess experimental assay noise.*

| Curation Stage / Split | Complex Count | Unique SMILES | Unique Scaffolds | Key Notes |
| --- | ---: | ---: | ---: | --- |
| Raw PDBbind v2020R1 index | `19,037` | — | — | `INDEX_general_PL.2020R1.lst` |
| After exact `=` operator filter | `18,767` | — | — | Dropped `<` (`149`), `~` (`114`), `<=` (`7`) |
| After comment quality filter | `18,018` | — | — | Dropped covalent (`637`), incomplete (`112`) |
| Matched local complex folder | `15,828` | — | — | Dropped `2,190` missing folders |
| RDKit sanitized `.sdf` ligands | `15,825` | — | — | Dropped `3` parse/sanitize failures |
| **Main $K_d$/$K_i$ cohort** (`train / val / test`) | **`9,960`** (`7,971 / 997 / 992`) | `6,213 / 602 / 825` | `3,111 / 334 / 560` | `962` acyclic pinned to train; `6,041` charged |
| Separate $\text{IC}_{50}$ cohort | `5,865` | `5,432` | `3,929` | Never mixed with $K_d$/$K_i$ |
| Generator SMILES pool (`5–60` HA) | `11,454` (`9,288 / 1,013 / 1,153`) | `11,454` | `5,360 / 621 / 800` | Zero scaffold/SMILES overlap with held-out |

**Table 2.** Data curation funnel and cohort characteristics (`backend/app/data/processed_v2/split_report.json`).

### 4.2 Canonical Splits and `protein30` Clustering

A single reusable split module (`scripts/results_v4/canonical_splits.py`) generated `80/10/10` splits across seeds `42–46` for random-row, Bemis–Murcko scaffold (directly reusing `assign_scaffold_splits()` from `preprocess_pdbbind_v2.py` with the `962`-row acyclic block pinned to train; asserting exact seed-42 reproduction of `7,971 / 997 / 992`), and **`protein30` (`30%` global identity, prefilter + NW)**. Because `mmseqs2`, `cd-hit`, and Biopython were unavailable locally, `protein30` clustered all `4,792` unique longest-chain `SEQRES` sequences (`0` missing) using a 3-mer Jaccard prefilter ($\ge 0.08$, $\ge 3$ shared 3-mers, length coverage $\ge 0.80$) followed by exact global Needleman–Wunsch (NW) pairwise alignment (identity $\ge 0.30$), yielding `2,144` clusters (`1,939` DP alignments, zero cluster overlap across all five seeds; Supplementary **Figure S2**). **Disclosure:** The 3-mer Jaccard prefilter ($\ge 0.08$) can miss remote sequence homologs, and global NW identity differs from MMseqs2's local/e-value clustering definition; this split is never described as MMseqs2.

### 4.3 Features, Models, Negative Controls, and Matched Standardization

All affinity models used identical fixed partitions per seed with 3 model seeds (`0–2`; 5 split seeds `42–46`). Random Forest used `n_estimators=200`, `max_depth=None`, `min_samples_leaf=2`, `max_features='sqrt'`; the ligand-only MLP used `hidden=512`, `dropout=0.4`, `lr=0.0005`, `weight_decay=0.001` (its legacy 8-dim pocket slot was zero-filled, making it strictly ligand-only). Feature sets were: (1) `2,048`-bit Morgan fingerprints (`r=2`), (2) `36` heavy-atom element-pair contact counts within `12.0 Å` (`9` ligand elements `{C, N, O, F, P, S, Cl, Br, I}` $\times$ `4` protein elements `{C, N, O, S}` from co-crystal coordinates, `9,960/9,960` valid; Supplementary **Figure S3**), and (3) their `2,084`-feature concatenation. Five controls audited signal origin:
- **Size-only RF (`4` descriptors):** `heavy_atoms, MW, rotatable_bonds, TPSA`.
- **Composition-only RF (`13` features):** `9` ligand heavy-atom element counts (`C, N, O, F, P, S, Cl, Br, I`) from ligand SMILES plus `4` protein pocket contact totals (`C, N, O, S`) obtained by summing the `9×4=36` ligand $\times$ protein contact matrix across the `9` ligand elements, with **no pairwise interaction terms**.
- **Target-identity baseline:** Mean $p\text{Aff}$ of the same `protein30` cluster in training (else global training mean).
- **Shuffled-pocket RF:** `36` pocket features permuted globally across training rows, or permuted **within ligand heavy-atom-count quintiles**.
- **Train-mean baseline:** Constant training-set mean $p\text{Aff}$.

For matched standardization (`scripts/results_v4/exp14_matched_standardization.py`), RDKit `MolStandardize` (largest fragment, `Uncharger`, canonical tautomer) changed `7,484/9,960` (`75.14%`) SMILES across the full cohort (non-zero formal charges: `6,041 → 140` in the full `9,960` cohort). Original- and standardized-SMILES RFs were trained on the **identical** `8,533 / 835` `pdb_id` train/test sets (`5` seeds).

### 4.4 Generative Modeling, Repaired Docking, and Statistical Analysis

A SELFIES token-level GRU VAE (`latent_dim=64`, `30` epochs, `10,000` samples/seed, `vocab=130`) was trained solely on the `9,288`-molecule scaffold-separated generator training pool (`scripts/train_vae_v3.py`), comparing collapsed training (`v1`, `3` seeds), partial regularization (`v3a`, `1` seed), final regularization (`v3`, `3` seeds, `free_bits=0.15`, `word_dropout=0.50`, linear warmup to `0.1`), and a controlled `2×2` factorial ablation (`free_bits ∈ {0, 0.15} × word_dropout ∈ {0, 0.5}`, `2` seeds per newly run cell; Murcko stereo exceptions counted and resolved via stereo-stripped fallback, never silently dropped). Matched 2-layer LSTM baselines (`emb=128, hidden=256, 30 epochs, 3 seeds`) compared raw `SMILES-LSTM` vs. `SELFIES-LSTM` alongside a simplified `STONED-style` mutation baseline [30] and `fcd_torch` (same training reference). Goal-directed optimization (`5,000` oracle calls, `3` seeds) evaluated `random_train`, `stoned_search`, `graphga_style`, and `vae_latent_es` against a frozen ligand-only RF oracle gated by `QED ≥ 0.5` and `SA ≤ 4.5`.

Local AutoDock Vina v1.2.7 [29] with Meeko v0.8.0 [31] prepared five receptors (`1X70`, `1IEP`, `2B8L`, `1HVR`, `6LU7`; `1J3I`, `2NSD`, `7LI3` marked unavailable). Repaired evaluation (`scripts/results_v4/exp1r_docking_repair.py`) reconstructed docked poses via `PDBQTMolecule` and `RDKitMolCreate`, excluded Meeko macrocycle glue pseudo-atoms (`G0/CG0`), and computed exact-connectivity, symmetry-aware, no-superposition heavy-atom RMSD via `rdMolAlign.CalcRMS`. A robustness sweep (`exp1r_robustness.py`) re-docked the four non-covalent targets at `exhaustiveness=32`, `num_modes=9`, seeds `42–44` from fresh ETKDGv3 conformers. Statistical analyses separated **split-seed SD** (across `5` splits) from **within-split model-seed SD** (across `3` model seeds), used `1,000`-resample **cluster-bootstrap 95% CIs on seed 42** (explicitly reflecting one split only), and applied paired Wilcoxon signed-rank tests on molecule-level $|e|$. Execution used CPU-only Windows 11 (`Python 3.14.3`, `PyTorch 2.10.0+cpu`, `RDKit 2026.3.1`, `Meeko 0.8.0`).

---

## 5. Experimental Design

**Table 3** maps each study component to its hypothesis, comparator, evaluation unit, and completion status. Full internal experiment-ID mappings and per-seed tables reside in the Supplementary Information (`docs/MOL-X_SUPPLEMENTARY.md`).

| Study Component | Hypothesis / Question | Control or Comparator | Evaluation Unit | Status |
| --- | --- | --- | --- | --- |
| Canonical splits & `protein30` | Stricter splits reduce leakage & $r$ | Random vs. scaffold vs. `protein30` | 5 split seeds (`42–46`) | Completed |
| Affinity & composition controls | Disentangle size, target-ID & pose signal | Size, comp, target-ID, shuffled, mean | 5 splits × 3 model seeds | Completed |
| Matched standardization | Does neutralization improve paired error? | Orig vs. std (`8,533/835` identical) | 5 seeds, cluster CI + Wilcoxon | Completed |
| Outlier & $\text{IC}_{50}$ probes | Check $p\text{Aff}>12$ & cross-endpoint rank | Full vs. excluded; zero-overlap $\text{IC}_{50}$ | 5 RF seeds | Completed |
| Docked-pose pocket eval. | Measure drop from crystal to docked poses | Crystal vs. docked contacts ($n=94/120$) | Stratified scaffold test | Completed |
| Controlled `2×2` VAE ablation | Isolate free bits vs. word dropout | `{0, 0.15} × {0, 0.5}` | 2 seeds (new) / 3 seeds (`v3`) | Completed |
| `SMILES-` vs. `SELFIES-LSTM` | Isolate grammar effect on FCD/Brenk | Identical 2-layer LSTM (`hidden=256`) | 3 seeds × 10,000 samples | Completed |
| Repaired redocking & `exh=32` | Verify exact-match pose & robustness | Legacy Hungarian; `exh=32, 9 modes` | 4 non-cov × 3 seeds (`6LU7` excl.) | Completed |
| Goal-directed optimization | Compare search vs. oracle memorization | Random train, STONED, GraphGA, VAE | 5,000 calls × 3 seeds | Completed |

**Table 3.** Study design matrix across all completed diagnostic experiments.

---

## 6. Results

### 6.1 Canonical Split Comparison and Negative Controls

Across five canonical split seeds (**Table 4**, **Figure 7**, **Figure 8**), random-row splitting yielded the highest correlations for every model and dropped sharply under scaffold and `protein30` partitioning. Across all `18` split × model combinations in `exp10_affinity_controls.json`, the **split-SD / mean-model-SD ratio** ranged from **`0.35×` to `27.88×` (median `9.00×`)**: ratios below `1.0` occurred exclusively in the `shuffled_pocket_rf` control (`0.35–0.54×`) where random permutation across seeds creates high model-seed SD, whereas all unshuffled models showed **`2.62–27.88×`** larger split-seed SD than model-seed SD.

The negative and compositional controls clarified what each representation captures (**Figure 9**):
- **Shuffled-pocket RF** gave `r` near zero (`0.0055–0.0326`) when permuted globally, as expected if the features carry no signal when decoupled from the ligand. When shuffled **within ligand heavy-atom-count quintiles**, it recovered `0.3403` (random), `0.3812` (scaffold), and `0.4059` (`protein30`), consistent with substantial embedded ligand-size signal.
- **Composition-only RF** (`13` element counts, no pair terms) reached `0.7003 ± 0.0100` (random), `0.6521 ± 0.0441` (scaffold), and `0.5858 ± 0.0418` (`protein30`). On seed-42 paired comparisons, `composition_only_rf − pocket_only_rf` was not significant on random (`Δr = −0.0133 [−0.0298, +0.0020]`) or scaffold (`−0.0088 [−0.0437, +0.0225]`) splits, but was **positive and statistically significant on `protein30` (`+0.0397 [+0.0131, +0.0653]`)**; adding `2,048`-bit Morgan + `36`-pair features (`combined_rf − composition_only_rf`) yielded small positive gains across all three splits (`+0.0630 [0.0445, 0.0813]`, `+0.0382 [0.0094, 0.0729]`, `+0.0327 [0.0061, 0.0577]`).
- **Target-identity baseline** dropped from `0.6030` (random) and `0.5419` (scaffold) to `0.0390` on `protein30`, consistent with `protein30` removing target-identity memorization.
- **Size-only RF** (`4` descriptors) reached `r = 0.4909` on unseen proteins—indistinguishable from `2,048`-bit Morgan RF (seed-42 paired `size − ligand`: `random −0.0775 [−0.1054, −0.0492]`, `scaffold −0.1022 [−0.1574, −0.0543]`, `protein30 +0.0292 [−0.0104, +0.0748]`).
- **Pocket-only RF vs. Combined RF:** On `protein30` (seed-42 cluster-bootstrap vs. ligand-only RF), `pocket_only_rf` was **not statistically significant** (`CI [−0.0190, +0.1497]` includes zero), whereas `combined_rf` was significant (`CI [+0.0735, +0.1934]`). (Seed-42 CIs reflect one split only.)

| Model / Control | Random Row $r$ (RMSE) | Murcko Scaffold $r$ (RMSE) | `protein30` $r$ (RMSE) | `protein30` $\Delta r$ 95% CI |
| --- | ---: | ---: | ---: | :---: |
| Combined RF *(crystal)* | `0.7459 ± 0.0097` (`1.3200`) | `0.6766 ± 0.0299` (`1.4073`) | `0.6133 ± 0.0446` (`1.4435`) | `[+0.0735, +0.1934]` |
| Composition-only RF (`13` el.) | `0.7003 ± 0.0100` (—) | `0.6521 ± 0.0441` (—) | `0.5858 ± 0.0418` (—) | — |
| Pocket-only RF *(crystal)* | `0.7023 ± 0.0124` (`1.3874`) | `0.6468 ± 0.0398` (`1.4417`) | `0.5719 ± 0.0549` (`1.4998`) | `[−0.0190, +0.1497]` |
| Ligand-only RF *(ref)* | `0.6962 ± 0.0143` (`1.4223`) | `0.5972 ± 0.0272` (`1.5478`) | `0.5170 ± 0.0586` (`1.5602`) | `—` |
| Ligand-only MLP | `0.6802 ± 0.0123` (`1.4718`) | `0.5576 ± 0.0419` (`1.6630`) | `0.4886 ± 0.0626` (`1.6917`) | `[−0.0458, +0.0220]` |
| Size-only RF (`4` desc.) | `0.6189 ± 0.0175` (`1.5282`) | `0.5250 ± 0.0564` (`1.6198`) | `0.4909 ± 0.0302` (`1.6183`) | `[−0.0286, +0.0824]` |
| Target-identity mean | `0.6030 ± 0.0323` (`1.5639`) | `0.5419 ± 0.0655` (`1.6477`) | `0.0390 ± 0.1404` (`1.8839`) | `[−0.5265, −0.0767]` |
| Quintile-shuffled pocket RF | `0.3403 ± 0.0157` (—) | `0.3812 ± 0.0527` (—) | `0.4059 ± 0.0662` (—) | — |
| Shuffled-pocket RF (global) | `0.0055 ± 0.0176` (`1.9968`) | `0.0214 ± 0.0458` (`1.9593`) | `0.0326 ± 0.0303` (`1.8637`) | `[−0.5670, −0.3351]` |
| Train-mean baseline | — (`1.9441`) | — (`1.9283`) | — (`1.8390`) | — |

**Table 4.** Canonical split comparison and controls (5 split seeds `42–46` $\times$ 3 model seeds; mean ± **split SD**; seed-42 cluster-bootstrap 95% CIs vs. ligand-only RF reference `—`).

![Predicted vs experimental pAff scatter](../scripts/results_v4/figures/fig_fg_pred_vs_exp_scatter.png)  
**Figure 7.** Predicted vs. experimental $p\text{Aff}$ on scaffold seed 42 (model seed 0) for (A) ligand-only RF and (B) combined RF with crystal contacts, with identity dashed lines and density coloring. *Shows held-out correlation on one scaffold split; does not establish prospective affinity ranking.*

![Split-seed spread boxplots](../scripts/results_v4/figures/fig_fh_split_seed_spread.png)  
**Figure 8.** Test Pearson $r$ across 5 split seeds (`42–46`, orange dots) for all models and controls on (A) random, (B) scaffold, and (C) `protein30` splits. *Error bars/boxes show split-to-split spread, not within-split model noise.*

![Forest plot of paired delta r](../scripts/results_v4/figures/fig_fi_forest_delta_r.png)  
**Figure 9.** Forest plot of seed-42 paired $\Delta r$ with `1,000`-resample cluster-bootstrap 95% CIs across all three splits. *Reflects seed-42 split only; CIs crossing zero indicate non-significance.*

### 6.2 Matched Standardization, Outlier, and $\text{IC}_{50}$ Sensitivity

Controlling for training-set size by evaluating both representations on the **identical `8,533 / 835` `pdb_id` partition** (**Table 5**, **Figure 10**) showed that standardization modestly **decreased** correlation ($\Delta r = -0.0132$, cluster-bootstrap CI `[-0.0282, -0.0004]`) and slightly **increased** prediction error ($\Delta\text{RMSE}=+0.0147$, CI `[0.0020, 0.0273]`; Wilcoxon on $|e|$: $W=158,158.5, p=0.01897$, direction: **original lower $|e|$**). This reverses an earlier unmatched comparison (`7,971` vs. `8,533` train rows). Full-cohort formal-charge counts fell from `6,041` to `140` across all `9,960` records (`6,473` train and `584` test SMILES changed within the matched split).

Removing the `24` high-affinity outliers ($p\text{Aff}>12$: `21` train, `1` val, `2` test) shifted scaffold RMSE by less than `0.01` across all four `2×2` train/test combinations (`1.5407` full/full vs. `1.5310` full/no-out, `1.5448` no-out/full, `1.5324` no-out/no-out; **Table 5**). Evaluating frozen $K_d$/$K_i$ RF on `4,621/5,865` zero-overlap $\text{IC}_{50}$ complexes yielded Spearman $\rho=0.4333\pm0.0034$ ($r=0.4713\pm0.0035$, RMSE `1.3575`), reflecting moderate rank transfer without assay equivalence.

| Sensitivity Experiment | Condition / Cohort | Pearson $r$ | Spearman $\rho$ | RMSE ($p\text{Aff}$) | MAE ($p\text{Aff}$) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Matched std (`8,533 / 835`)** | Original SMILES (`6,041` charged / `9,960`) | `0.5632 ± 0.0031` | `0.5569 ± 0.0043` | `1.5590 ± 0.0029` | `1.2434 ± 0.0045` |
| **Matched std (`8,533 / 835`)** | Standardized SMILES (`140` charged / `9,960`) | `0.5500 ± 0.0019` | `0.5450 ± 0.0017` | `1.5737 ± 0.0019` | `1.2520 ± 0.0024` |
| **Matched std (`Δ` [95% CI])** | `Std − Orig` (Wilcoxon `p = 0.01897`) | `−0.0132` `[−0.0282, −0.0004]` | `−0.0119` | `+0.0147` `[0.0020, 0.0273]` | `+0.0086` `[−0.0036, 0.0195]` |
| **Outlier `2×2` (`pAff > 12`)** | Train full / Test full (`992`) | `0.5669 ± 0.0034` | `0.5596 ± 0.0034` | `1.5407 ± 0.0041` | `1.2248 ± 0.0027` |
| **Outlier `2×2` (`pAff > 12`)** | Train full / Test no-out (`990`) | `0.5627 ± 0.0031` | `0.5584 ± 0.0034` | `1.5310 ± 0.0038` | `1.2204 ± 0.0027` |
| **Outlier `2×2` (`pAff > 12`)** | Train no-out (`7,950`) / Test full | `0.5680 ± 0.0011` | `0.5623 ± 0.0026` | `1.5448 ± 0.0016` | `1.2248 ± 0.0015` |
| **Outlier `2×2` (`pAff > 12`)** | Train no-out / Test no-out | `0.5645 ± 0.0012` | `0.5609 ± 0.0025` | `1.5324 ± 0.0015` | `1.2184 ± 0.0014` |
| **External $\text{IC}_{50}$ probe** | Frozen $K_d$/$K_i$ RF (`4,621` zero-overlap) | `0.4713 ± 0.0035` | `0.4333 ± 0.0034` | `1.3575 ± 0.0028` | `1.0953 ± 0.0023` |

**Table 5.** Matched standardization (`exp14_matched_standardization.json`), $p\text{Aff}>12$ outlier `2×2`, and zero-overlap $\text{IC}_{50}$ rank-transfer probe (`sensitivity_suite.json`, `5` RF seeds).

![Matched standardization comparison](../scripts/results_v4/figures/fig06_matched_standardization.png)  
**Figure 10.** Paired original vs. standardized SMILES RF performance on identical `8,533/835` `pdb_id` partitions (mean ± SD across 5 RF seeds). *Shows sensitivity to protonation/tautomer state; does not establish superiority of unstandardized chemistry.*

### 6.3 Pose-Perturbed Retrospective Evaluation (Docked-Pose Contact Scoring)

On `94 / 120` stratified scaffold-test complexes that docked without error (`20` skipped `HA>65`, `4` timeouts, `2` embedding failures; **powered**, `underpowered=false`), top-pose recovery `<2.0 Å` succeeded for `31/94` (`32.98%`), with median RMSD `4.556 Å` (**Figure 11**, **Figure 12**). Using docked poses rather than oracle crystal coordinates degraded pocket-only RF (`r: 0.5312 → 0.4861`, $\Delta r=-0.0451$, $\Delta\text{RMSE}=+0.0629$) and slightly degraded combined RF (`r: 0.6204 → 0.6099`, $\Delta r=-0.0105$, $\Delta\text{RMSE}=+0.0190$; pose-invariant ligand-only RF: `0.5593`, RMSE `1.6359`). Vina docking scores correlated moderately with experimental $p\text{Aff}$ ($r=-0.4250, p=1.96\times 10^{-5}$; $\rho=-0.4221, p<10^{-4}$), and controlling for ligand heavy-atom count (Vina vs. HA: $r=-0.3713$) retained significance (**partial $r=-0.3615, p=3.45\times 10^{-4}$; partial $\rho=-0.3099, p=2.37\times 10^{-3}$**). **Caveat:** Because the docking box and pocket atoms remain defined from the crystal ligand, this is a *pose-perturbed retrospective evaluation*, not prospective virtual screening.

![Vina score vs experimental pAff](../scripts/results_v4/figures/fig_fl_vina_vs_paff.png)  
**Figure 11.** Vina docking score vs. experimental $p\text{Aff}$ across `n=94` stratified scaffold-test complexes, colored by ligand heavy-atom count (`r = -0.425`, `partial r | HA = -0.362`). *Reflects crystal-box retrospective docking; does not establish prospective screening power.*

![Crystal vs docked-pose degradation](../scripts/results_v4/figures/fig10_docked_pose_degradation.png)  
**Figure 12.** Pose-perturbed retrospective evaluation (`n = 94`): (A) crystal-pose vs. Vina docked-pose RF Pearson $r$, and (B) fraction of poses `<2.0 Å` alongside absolute Vina score correlation with $p\text{Aff}$. *Shows sensitivity to pose errors; not prospective VS.*

### 6.4 Generative Modeling, `2×2` VAE Ablation, and Representation Controls

In the controlled `2×2` SELFIES GRU VAE ablation (`exp12_vae_2x2.json`, `KL_beta_max=0.1, warmup=15, 30 epochs`; **Table 6**, **Figure 13**), **free bits (`0.15`) alone** restored latent usage (`KL = 7.9001 ± 0.0068`, `gap = 0.0943 ± 0.0035`) with FCD change within seed noise (`9.7651 ± 0.4895` vs. `9.5575 ± 0.1351` collapsed; `Brenk = 24.34%` vs. `24.70%`). By contrast, **word dropout (`0.50`) alone** failed to prevent collapse (`KL = 0.0047 ± 0.0008`, `gap = 0.0027 ± 0.0001`) while tracking almost the entire extra fidelity degradation (`FCD = 13.7706 ± 0.0475`, `Brenk = 19.07%`). Notably, the collapsed (`fb=0.0, wd=0.0`) VAE achieved better FCD (`9.5575`) than the final regularized VAE (`13.4986`), and **all four VAE cells remained worse than `STONED-style` (`7.1995`), `SELFIES-LSTM` (`8.3762`), and `SMILES-LSTM` (`2.5304`)** (**Table 7**, **Figure 14**).

Comparing identical 2-layer LSTM architectures (`emb=128, hidden=256, 30 epochs, 3 seeds`) across string grammars showed that `SMILES-LSTM` (`validity = 0.4816 ± 0.0255`, valid+unique+novel `yield = 0.4541 ± 0.0288`) achieved far better chemical fidelity (`FCD = 2.5304 ± 0.4632`, `Brenk = 49.81% ± 3.30%`, `SA = 3.6556 ± 0.0948`, `QED = 0.5056 ± 0.0332`) than `SELFIES-LSTM` (`validity = 0.9999 ± 0.0001`, `yield = 0.9831 ± 0.0028`, `FCD = 8.3762 ± 0.2916`, `Brenk = 25.57% ± 3.71%`, `SA = 4.7003 ± 0.1219`). Note that the LSTM controls and `2×2` VAE cells differ in architecture and seed count (`3` seeds vs. `2` seeds in new `2×2` cells), and uncurated visual inspection (Supplementary **Figure S4**) confirms strained macrocycles in SELFIES VAE outputs.

| Free bits | Word drop | Seeds | Raw KL | Gap | Val. | QED | SA ↓ | FCD ↓ | Brenk |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | `0.00` | 2 | `0.0016 ± 0.0001` | `0.0028 ± 0.0000` | `0.9999` | `0.4401 ± 0.0185` | `4.6987 ± 0.1551` | `9.5575 ± 0.1351` | `24.70% ± 1.49%` |
| `0.00` | `0.50` | 2 | `0.0047 ± 0.0008` | `0.0027 ± 0.0001` | `0.9994` | `0.4022 ± 0.0027` | `4.9824 ± 0.1409` | `13.7706 ± 0.0475` | `19.07% ± 0.48%` |
| **`0.15`** | **`0.00`** | **2** | **`7.9001 ± 0.0068`** | **`0.0943 ± 0.0035`** | **`0.9999`** | **`0.4604 ± 0.0148`** | **`4.5759 ± 0.1520`** | **`9.7651 ± 0.4895`** | **`24.34% ± 1.05%`** |
| `0.15` | `0.50` *(v3)* | 3 | `8.1492` | `0.0910` | `0.9998` | `0.4153 ± 0.0108` | `4.9313 ± 0.0196` | `13.4986 ± 0.1146` | `19.49% ± 1.07%` |

**Table 6.** Controlled `2×2` SELFIES GRU VAE ablation (`scripts/results_v4/exp12_vae_2x2.json`).

| Model (10k/seed) | Val. | Yield | Uniq. | Scaf. Nov. | IntDiv | QED | SA ↓ | FCD ↓ | Brenk | SNN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Collapsed VAE (`v1`, 3s) | `0.9998` | N/L | `0.9759` | N/L | N/L | N/L | N/L | `10.7208` | `25.59%` | N/L |
| Partial VAE (`v3a`, 1s) | `0.9997` | N/L | `0.9916` | N/L | N/L | N/L | N/L | N/L | N/L | N/L |
| **VAE final (`v3`, 3s)** | `0.9998` | N/L | `0.9918` | `0.9855` | `0.9189` | `0.4153` | `4.9313` | `13.4986` | `19.49%` | `0.2367` |
| **SMILES-LSTM (3s)** | `0.4816` | `0.4541`* | `0.9682` | `0.9141` | `0.9025` | **`0.5056`** | **`3.6556`** | **`2.5304`** | **`49.81%`** | `0.3384` |
| **SELFIES-LSTM (3s)** | **`0.9999`** | **`0.9831`** | `0.9911` | `0.9769` | `0.9157` | `0.4463` | `4.7003` | `8.3762` | `25.57%` | `0.2483` |
| STONED-style (3s) | `0.9883` | N/L | `0.9878` | `0.9081` | `0.9264` | `0.3887` | `4.9836` | `7.1995` | `15.95%` | `0.3776` |
| Train subsample *(ref)* | `1.0000` | — | `0.6195` | `0.0003` | `0.9031` | `0.4797` | `3.6335` | — | `56.09%` | `1.0000` |

**Table 7.** Generative-model comparison across VAE runs, matched LSTMs, and baselines (same training FCD reference; `*` derived from `n_unique × novelty_vs_train / 10,000`).

![2x2 VAE KL vs FCD](../scripts/results_v4/figures/fig_fm_kl_vs_fcd.png)  
**Figure 13.** Raw KL divergence vs. FCD across the four `2×2` SELFIES GRU VAE cells (per-seed points). *Shows trade-off between latent usage and FCD within this architecture; does not generalize to graph/diffusion models.*

![Generative model quality summary](../scripts/results_v4/figures/fig_fn_gen_summary.png)  
**Figure 14.** Mean QED, SA, FCD, and Brenk clean rate across training ligands, `SMILES-LSTM`, `SELFIES-LSTM`, `STONED-style`, and `VAE v3 final`. *Shows summary distributions only; does not establish synthetic feasibility.*

### 6.5 Repaired Non-Covalent Redocking, Robustness Sweep, and Scoring Power

Exact-connectivity Meeko pose reconstruction (`exp1r_docking_repair.json`) identified `1HVR`'s two extra PDBQT lines as Meeko macrocycle glue pseudo-atoms (`G0: 2`, `CG0: 2`; `44 + 2 = 46` real heavy atoms). Recomputed non-covalent RMSDs (**Table 8**, **Figure 15**) passed `<2.0 Å` for `3/4` targets (`1X70 0.3925 Å`, `1IEP 0.6322 Å`, `2B8L 0.6252 Å`), while `1HVR` shifted from `1.9828 Å` (legacy) to `3.6249 Å` (`46/46` HA). Because RMSD definition, atom mapping, pose, and exhaustiveness differ between the two evaluations, the exact cause of the shift is not isolated. SARS-CoV-2 main protease (`6LU7`) was excluded as covalent (`CYS A 145 SG – PJE C 5 C20`, `1.79 Å`). Across `24/30` finished test complexes (`6` timeouts), Vina scoring correlated weakly and non-significantly with $p\text{Aff}$ ($r=-0.3337, p=0.1111$; $\rho=-0.1574, p=0.4626$).

In the high-exhaustiveness robustness sweep (`exhaustiveness=32, num_modes=9`, seeds `42–44` from fresh ETKDGv3 conformers; `exp1r_robustness.json`; **Table 8**), `1X70`, `1IEP`, and `2B8L` each achieved `<2.0 Å` in `3/3` seeds by best-of-9 `CalcRMS` (`1X70` seed 44 had mode 1 at `9.7911 Å` but mode `<2.0 Å` at `0.8289 Å`), whereas `1HVR` timed out (`>600s`) in all `3/3` seeds under `exhaustiveness=32` due to macrocycle sampling cost (and is explicitly recorded as timed out / not completed at `exhaustiveness=32`).

| PDB ID | Target | Legacy (`v2`, Å) | Repaired `exh=8` (Å) | `exh=32` Top-1 `CalcRMS` (`42/43/44`, Å) | `exh=32` Best-of-9 (Å) | Top Vina (`42/43/44`) | Any Mode `<2 Å` |
| --- | --- | ---: | ---: | --- | --- | --- | :---: |
| `1X70` | DPP-4 | `0.4770` | `0.3925` (`28/28`) | `0.4035 / 0.3714 / 9.7911` | `0.4035 / 0.3714 / 0.8289` | `-9.056 / -9.182 / -9.293` | `3/3` |
| `1IEP` | ABL1 kinase | `0.8593` | `0.6322` (`37/37`) | `0.8925 / 0.8486 / 0.5437` | `0.8925 / 0.8486 / 0.5437` | `-12.475 / -12.721 / -13.173` | `3/3` |
| `2B8L` | BACE1 | `1.1665` | `0.6252` (`41/41`) | `1.1878 / 1.1044 / 0.4563` | `1.1878 / 1.1044 / 0.4563` | `-10.886 / -11.095 / -11.312` | `3/3` |
| `1HVR` | HIV-1 protease | `1.9828` | `3.6249` (`46/46`) | `timeout (>600s, 3/3)` | `timeout (>600s, 3/3)` | — | `0/3` *(timeout)* |
| `6LU7` | SARS-CoV-2 Mpro | `4.0306` | Excluded (covalent) | Excluded (covalent `LINK 1.79 Å`) | — | — | — |

**Table 8.** Repaired Meeko + `rdMolAlign.CalcRMS` non-covalent redocking (`exh=8`) and `exhaustiveness=32, num_modes=9` robustness sweep (`exp1r_docking_repair.json`, `exp1r_robustness.json`). For `1HVR`, symmetry-aware vs. non-symmetry `CalcRMS` at `exh=32` could not be measured because all three `exh=32` runs timed out at `600s`.

![Crystal vs docked pose overlays](../scripts/results_v4/figures/fig_fk_pose_overlays.png)  
**Figure 15.** Crystal ligand (grey) vs. Vina mode-1 docked pose (orange) for `1X70`, `1IEP`, `2B8L`, and `1HVR` (`6LU7` excluded as covalent). *Visualizes top-ranked docked geometry only; does not establish affinity ranking.*

### 6.6 Goal-Directed Molecular Optimization Benchmark

Under `5,000` oracle calls against the frozen ligand-only RF (`r ≈ 0.57`) gated by `QED ≥ 0.5` and `SA ≤ 4.5` (**Table 9**, **Figure 16**), `random_train` sampling (`top-100 = 8.1587 ± 0.0331`) **drew `99.0% ± 1.0%` of its top-100 molecules directly from the oracle's training split** (`novelty = 0.0100 ± 0.0100`; only `2/3` seeds contained any novel molecules, `novel-only = 8.1135 ± 0.1311`). Thus `random_train` benefits from the oracle having already seen those molecules during training. Among genuine de novo generators (`98.3%–100.0%` novel vs. oracle train), `stoned_search` (`8.1016 ± 0.2464`) and `graphga_style` (`7.9995 ± 0.2485`) collapsed onto narrow structural families (`scaffold diversity = 0.1200–0.1367`), and `graphga_style` showed severe out-of-distribution divergence against an independent MLP (`oracle − MLP = −1.5362`).

| Method (`5,000` calls, 3 seeds) | Top-100 (All) | Novelty vs. Train | Top-100 (Novel Only) | Scaf. Div. | Brenk Clean | `oracle − indep MLP` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_train` sampling | `8.1587 ± 0.0331` | `0.0100 ± 0.0100` | `8.1135 ± 0.1311` *(2s)* | `0.7200` | `71.33%` | `−0.3354` |
| `stoned_search` | `8.1032 ± 0.2470` | `0.9833 ± 0.0115` | `8.1016 ± 0.2464` | `0.1200` | `41.33%` | `+0.0649` |
| `graphga_style` | `8.0032 ± 0.2472` | `0.9867 ± 0.0058` | `7.9995 ± 0.2485` | `0.1367` | `63.00%` | `−1.5362` |
| `vae_latent_es` (`v3 seed 0`) | `6.6631 ± 0.0168` | `1.0000 ± 0.0000` | `6.6631 ± 0.0168` | `0.9167` | `33.33%` | `−0.0331` |

**Table 9.** Goal-directed optimization benchmark with `C5` novelty-filtered top-100 means (`exp15_goal_directed.json`, `checks_c1_c2_c3_c5.json`).

![Goal-directed optimization curves and novelty-filtered bars](../scripts/results_v4/figures/fig_fo_goal_directed.png)  
**Figure 16.** (A) Top-100 mean objective trajectory over `5,000` oracle calls, and (B) all-molecule vs. novel-only top-100 means (`C5`). *Reflects weak ligand-only oracle optimization; does not establish real target potency.*

### 6.7 External Dataset Utility vs. Approved Open-Source Benchmarks (`MOSES` and `MoleculeNet BACE`)

To test whether MOL-X's curated datasets carry genuine, transferable utility compared with approved open-source benchmarks (`scripts/results_v4/exp18_dataset_utility.json`; full tables in Supplementary **Section S10**), we ran two matched evaluations:
- **Chemical quality & diversity (`n = 9,288` matched):** Approved **MOSES** (ZINC Clean Leads) was markedly more drug-like (`QED = 0.8053`, `SA = 2.4529`, `Lipinski = 99.99%`, `Brenk = 85.99%`, `PAINS = 99.99%`, `6,590` scaffolds, `IntDiv = 0.8644`) than MOL-X's curated PDBbind ligands (`QED = 0.4794`, `SA = 3.6288`, `Lipinski = 71.21%`, `Brenk = 56.52%`, `PAINS = 95.73%`, `5,360` scaffolds, **`IntDiv = 0.9018`**) and `generated_v3` (`QED = 0.4126`, `SA = 4.9490`, `Brenk = 18.90%`, `IntDiv = 0.9159`). Higher diversity in PDBbind reflects un-filtered bioactive co-crystal chemistry across diverse targets rather than screening-library filtering.
- **Downstream RF utility (Morgan FP `2048, r=2`, `5` seeds):** Under within-dataset scaffold splits, single-target **MoleculeNet `BACE`** (`pIC50`, `1,210/152`) reached `r = 0.7948 ± 0.0053` (`RMSE = 0.7858`), compared with harder multi-target **MOL-X `IC50`** (`4,692/587`, `r = 0.6134 ± 0.0084`, `RMSE = 1.2777`) and **MOL-X `Kd/Ki`** (`7,971/992`, `r = 0.5669 ± 0.0034`, `RMSE = 1.5407`). Crucially, on **zero-overlap external transfer** onto `1,014` unseen `BACE` inhibitors (all shared SMILES and scaffolds removed), frozen **MOL-X `IC50` RF** achieved **`r = 0.4937 ± 0.0093` (`ρ = 0.4725 ± 0.0095`, `RMSE = 1.3382 ± 0.0058`)** — more than **double** the correlation of mismatched **MOL-X `Kd/Ki` RF** (`r = 0.2063 ± 0.0129`, `ρ = 0.1904 ± 0.0083`, `RMSE = 1.4682 ± 0.0038`; in-domain `BACE` ceiling on `n=106`: `r = 0.7950 ± 0.0058`). This confirms both that MOL-X's curated `IC50` dataset transfers genuinely to an approved independent benchmark and that keeping `Kd/Ki` separate from `IC50` prevents severe cross-endpoint degradation.

### 6.8 Large-Scale External GPU Benchmark on Approved `MOSES` (`100k` Train / `10k` Test)

To verify whether the PDBbind generative findings generalize beyond a `9,288`-ligand co-crystal cohort — and to benchmark an upgraded SMILES architecture fairly against standard baselines — we trained five models on the **exact same `100,000`-molecule approved `MOSES` training subset** (`10,000` held-out test molecules, `15` epochs, `batch_size = 256`, `10,000` sampled molecules, single seed `42`) on a Google Colab **Tesla T4 GPU** (`CUDA 13.0`; `scripts/results_v4/gpu_benchmark/moses_t4_seed42_from_output.json`; full run config in Supplementary **Section S11**).

| Model (`MOSES 100k`, T4 GPU, `15` ep) | Validity ↑ | Uniqueness ↑ | Novelty ↑ | Yield (V×U×N) ↑ | FCD ↓ | Brenk Clean ↑ | PAINS Clean ↑ | QED ↑ | SA ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smiles_lstm` *(CharRNN-style)* | `0.9635` | `0.9991` | `0.9898` | `0.9528` | **`0.4830`** | `86.28%` | **`99.46%`** | `0.8069` | `2.4496` |
| `molgpt_char` *(6-layer GPT)* | `0.9375` | `0.9990` | `0.9876` | `0.9250` | `0.4907` | `86.71%` | **`99.46%`** | `0.8026` | `2.4750` |
| `smiles_vae` *(GRU VAE + free bits)* | `0.9101` | **`0.9997`** | **`0.9962`** | `0.9063` | `0.8656` | `85.97%` | `99.10%` | `0.8114` | `2.4254` |
| **`molx_v2_gpt_aug`** *(upgraded)* | **`0.9921`** | `0.9987` | `0.9917` | **`0.9826`** | `1.4886` | **`88.19%`** | `99.17%` | **`0.8271`** | **`2.2625`** |
| `selfies_vae_v3` *(legacy)* | `1.0000` | **`0.9997`** | `0.9995` | `0.9992` | `10.5063` | `42.27%` | `97.81%` | `0.6811` | `3.5683` |

**Table 11.** Five-model GPU benchmark on approved `MOSES` (`100k` train / `10k` test, Tesla T4 GPU, seed `42`). Upgraded `molx_v2_gpt_aug` combines randomized SMILES augmentation (`p = 0.7`), cosine LR decay, and nucleus sampling (`temp = 0.95, top_p = 0.92`). *Single-seed run; multi-seed replication is left for revision.*

Two principal findings emerge. First, the **legacy `SELFIES` fidelity collapse replicated independently on a 10× larger approved drug-like dataset**: `selfies_vae_v3` achieved `1.0000` validity yet produced **`12×` worse `FCD` (`10.5063` vs. `0.8656` for `smiles_vae`)**, cut **Brenk clean rate in half (`42.27%` vs. `85.97%`)**, lowered QED (`0.6811` vs. `0.8114`), and worsened SA (`3.5683` vs. `2.4254`). Second, **upgraded `molx_v2_gpt_aug` achieved the best score among all four SMILES models on five metrics** — **validity (`0.9921`)**, **valid×unique×novel yield (`0.9826`)**, **Brenk clean rate (`88.19%`)**, **mean QED (`0.8271`)**, and **mean SA (`2.2625`)** — while exhibiting a clear mode-sharpness trade-off on distributional `FCD` (`1.4886` vs. `0.4830` for `smiles_lstm` and `0.4907` for `molgpt_char`) induced by `top_p = 0.92 / temp = 0.95` sampling. Thus, `molx_v2_gpt_aug` is superior when per-draw medicinal-chemistry cleanliness and synthesizability are prioritized, whereas `smiles_lstm` and `molgpt_char` preserve broader coverage of the `MOSES` test distribution.

---

## 7. Discussion

### 7.1 Software Separation (RQ1)
Separating Layer A (web UI demo with 30-SMILES lookup) from Layer B (research scripts) prevented UI heuristics from contaminating benchmark claims, and live API testing uncovered silent failures (`similarity_engine.py`, truncated `/diffusion-stages`) that static code review alone missed.

### 7.2 Split Leakage and Variability (RQ2)
Random-row splitting inflated RF correlation by `+0.1792` over `protein30`, and split-seed SD exceeded model-seed SD by `2.62–27.88×` for all unshuffled models. Single-split benchmarks therefore understate evaluation uncertainty across unseen scaffolds and proteins.

### 7.3 Signal Origin Controls (RQ3)
The shuffled-pocket control gave `r` near `0` (`0.0055–0.0326`), as expected if features carry no signal when decoupled from the ligand, while `protein30` dropped target-identity memorization from `0.6030` to `0.0390`. On `protein30`, `13`-feature `composition_only_rf` (`0.5858`) exceeded `36`-pair `pocket_only_rf` (`0.5719`; `Δr = +0.0397 [+0.0131, +0.0653]`), and `size_only_rf` (`0.4909`) matched `2,048`-bit Morgan RF (`0.5170`), consistent with element composition and size driving most apparent signal rather than specific 3D interactions.

### 7.4 Preprocessing and Endpoint Sensitivity (RQ4)
Matched standardization on identical `8,533/835` `pdb_id` rows reversed an earlier unmatched comparison, slightly increasing error (`ΔRMSE = +0.0147`, `p = 0.01897`). Outliers (`pAff > 12`) had minimal effect (`<0.01` RMSE), and frozen $K_d$/$K_i$ models showed only moderate rank transfer to zero-overlap $\text{IC}_{50}$ data (`ρ = 0.4333`).

### 7.5 Generative Regularization and Grammar (RQ5)
The `2×2` VAE ablation showed that free bits (`0.15`) restores latent usage (`KL = 7.9001`, `gap = 0.0943`) with FCD within seed noise (`9.7651` vs. `9.5575`), whereas word dropout (`0.50`) tracks the fidelity drop (`13.7706`). Matched LSTM controls further showed that SELFIES grammar itself (`FCD = 8.3762`, `Brenk = 25.57%`) trails raw SMILES (`FCD = 2.5304`, `Brenk = 49.81%`) despite near-100% validity. Crucially, the `100,000`-molecule `MOSES` T4 GPU benchmark (**Section 6.8**) independently reproduced this exact failure (`selfies_vae_v3`: `FCD = 10.5063`, `Brenk = 42.27%`), while demonstrating that upgrading to **`molx_v2_gpt_aug`** (randomized SMILES + cosine LR + `top-p` sampling) beats all SMILES baselines on validity (`99.21%`), V×U×N yield (`98.26%`), Brenk (`88.19%`), QED (`0.8271`), and SA (`2.2625`) at an honest `FCD` trade-off (`1.4886` vs. `0.4830` `smiles_lstm`). In the context of **PDBbind CleanSplit** [38] and **REINVENT 4** [39], these findings reinforce the need for both strict dual-leakage controls and multi-parameter generative evaluation.

### 7.6 Docking and Optimization Audit (RQ6)
Pose-perturbed evaluation (`n=94`) showed that replacing crystal coordinates with Vina poses degraded pocket-only RF (`0.5312 → 0.4861`), while goal-directed `random_train` relied on `99.0%` oracle training-set overlap and genetic/mutation searches collapsed in scaffold diversity. **Table 10** positions MOL-X's task scope against established community benchmarks.

| Benchmark / Method | Primary Scope | Key Contribution | How MOL-X Differs |
| --- | --- | --- | --- |
| MoleculeNet [6] | Molecular ML suites | Scaffold-split benchmarks | Adds `protein30` + negative controls + audit |
| TDC [32] | Multi-task drug datasets | Standardized evaluation APIs | Integrated prototype + failure-mode audit |
| GuacaMol [15] / MOSES [16] | Generative benchmarks | FCD, SNN, diversity, alerts | Isolates free bits, word dropout & SELFIES FCD |
| CASF-2016 [2] | Docking scoring suites | Separates 4 docking powers | Audits Meeko pseudo-atoms & covalent `LINK` |
| RF-Score [33] | Crystal-complex scoring | `36` element-pair counts | Pairs with composition, size & shuffled controls |
| LIT-PCBA [37] | Debiased VS benchmarks | Unbiased prospective decoys | Retrospective PDBbind audit only |
| **MOL-X (this study)** | **Diagnostic pipeline audit** | Unified negative-result audit | Separates demo UI, splits, controls & parser bugs |

**Table 10.** Task-scope positioning of MOL-X against established benchmarks (scope only, not performance superiority).

> **Practical Audit Checklist Box:** (1) Separate demo UIs from research scripts; (2) report split-seed spread across scaffold and sequence-identity splits; (3) pair 3D models with size-only, composition-only, target-identity, and shuffled controls; (4) match `pdb_id` partitions before comparing preprocessing; (5) report FCD and structural alerts alongside SELFIES validity; (6) exclude covalent complexes and pseudo-atoms in redocking; (7) filter goal-directed top-k by novelty against the oracle's training set.

---

## 8. Limitations and Threats to Validity

- **Construct validity:** Combined and pocket-only RF rely on experimental co-crystal coordinates (oracle poses); `EXP-11` uses crystal-defined docking boxes (retrospective pose-perturbed evaluation, not prospective VS); `protein30` uses a `3`-mer Jaccard prefilter (`≥ 0.08`) plus global NW rather than MMseqs2.
- **Internal validity:** `2×2` VAE ablation used `2` seeds for new cells vs. `3` for `v3`; `SMILES-LSTM` and `SELFIES-LSTM` generated SMILES CSVs were not saved to disk, preventing 5-set t-SNE plotting; `1HVR` shift between legacy and repaired RMSD has multiple confounded changes.
- **External validity:** Zero wet-lab, biological assay, or clinical validation; small docking set (`4` non-covalent targets, `24` scoring-power complexes); `IC50` probe is rank-only; `60.0%` of original training ligands are charged.
- **Statistical conclusion validity:** Seed-42 cluster-bootstrap CIs reflect one split only; `115–161` SMILES still overlapped train/test in `protein30`.

---

## 9. Future Work

Future work should evaluate `protein30` clustering with MMseqs2/CD-HIT, train 3D protein-aware equivariant networks exclusively on docked poses rather than crystal coordinates, and benchmark SMILES-based variational or diffusion generators with FCD and Brenk constraints integrated into training.

---

## 10. Conclusion

Across PDBbind v2020R1, MoleculeNet `BACE`, and `100,000` approved `MOSES` molecules, MOL-X demonstrates that split definitions, negative and compositional controls, matched standardization, uncurated chemical inspection, exact docking atom mapping, and oracle-overlap checks substantially reshape conclusions drawn from computational drug-discovery pipelines. External zero-overlap transfer to `BACE` (`r = 0.4937` for `IC50` vs. `0.2063` for mismatched `Kd/Ki`) confirms genuine curated-dataset utility, while the `MOSES` T4 GPU benchmark establishes both the cross-dataset failure of legacy `SELFIES` (`FCD = 10.5063`) and the practical medicinal-chemistry gains of upgraded `molx_v2_gpt_aug` (`99.21%` validity, `88.19%` Brenk, `0.8271` QED, `2.2625` SA; `FCD = 1.4886`). Disclosing negative results and software boundaries provides a transparent, reproducible baseline formatted for *Journal of Chemical Information and Modeling* submission.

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
25. Lipinski CA, Lombardo F, Dominy BW, Feeney PJ. Experimental and computational approaches to estimate solubility and permeability. *Adv Drug Deliv Rev*. 2001;46(1–3):3–26. [https://doi.org/10.1016/S0169-409X(00)00129-0](https://doi.org/10.1016/S0169-409X(00)00129-0)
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
38. Resolving data bias improves generalization in binding affinity prediction (PDBbind CleanSplit). *Nat Mach Intell*. 2025. [https://doi.org/10.1038/s42256-025-01124-5](https://doi.org/10.1038/s42256-025-01124-5)
39. Loeffler HH, He J, Tibo A, Janet JP, Voronov A, Mervin LH, Engkvist O. Reinvent 4: Modern AI-driven generative molecule design. *J Cheminform*. 2024;16:20. [https://doi.org/10.1186/s13321-024-00812-5](https://doi.org/10.1186/s13321-024-00812-5)
