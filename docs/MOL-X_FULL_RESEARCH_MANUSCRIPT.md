# MOL-X: A Diagnostic Benchmarking and Scientific Audit of Molecular Representation, Binding-Affinity Prediction, Generative Modeling, and Structure-Based Evaluation on PDBbind v2020R1

**Running Title:** MOL-X Diagnostic Benchmarking on PDBbind v2020R1  
**Document Type:** Full-Length Consolidated Research Manuscript & Technical Audit Draft  
**Target Standard:** Q2-oriented peer-reviewed computational chemistry / cheminformatics submission (e.g., *Journal of Cheminformatics*, *Molecular Informatics*, *Journal of Molecular Graphics and Modelling*, *ACS Omega*)  
**Date:** 2026-12-27  
**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X  
**License:** MIT  

## Authors and Affiliations

**Mandadi Yeshwanth Reddy**¹\* (`reyashwanthreddy343@gmail.com`)  
**Madichetty Manoj Srivathsal**¹  

¹ Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India  
\* Corresponding author.  
**Academic Supervisor:** Prof. Balarama Murthy *[official designation and co-author/acknowledgment placement pending confirmation]*

**Keywords:** PDBbind v2020R1; Bemis–Murcko scaffold split; data leakage; RF-Score; binding-affinity prediction; SELFIES variational autoencoder; posterior collapse; AutoDock Vina; covalent ligand; diagnostic benchmarking

---

## Abstract

**Background:** Small open-source computational drug-discovery prototypes increasingly integrate molecular representation, machine-learning (ML) affinity scoring, *de novo* molecular generation, and molecular docking behind web interfaces. However, such pipelines are vulnerable to silent methodological failures: optimistic performance estimates from random data splitting, posterior collapse in sequence variational autoencoders (VAEs), conflation of non-interchangeable affinity endpoints ($K_d$, $K_i$, and $\text{IC}_{50}$), unstandardized ligand protonation states, heuristic proxies disguised as physics-based scores, and disconnected web demonstrations.

**Objective:** This study audits and benchmarks **MOL-X**, a CPU-reproducible computational molecular research platform, to examine the reliability of its molecular representation, affinity-prediction, generative-modeling, and structure-based evaluation workflows—explicitly separating its interactive demonstration software from its benchmarked research pipeline.

**Methods:** From PDBbind v2020R1 (`INDEX_general_PL.2020R1.lst`, 19,037 entries), we curated 9,960 exact-operator (`=`) $K_d$/$K_i$ protein–ligand complexes and separated 5,865 $\text{IC}_{50}$ records. We evaluated (i) ligand-only Random Forest (RF) and multilayer perceptron (MLP) regressors on 2,048-bit Morgan fingerprints across random-row, Bemis–Murcko scaffold, and protein-cluster proxy splits (`3`-mer Jaccard $\ge 0.15$; seeds 42–44); (ii) paired charge/tautomer standardization sensitivity on $n=835$ shared test complexes, outlier sensitivity ($p\text{Aff}>12$, $n=24$), and zero-overlap external $\text{IC}_{50}$ rank transfer ($n=4,621$); (iii) a retrospective crystal-complex RF-Score-style model adding 36 heavy-atom element-pair counts ($\le 12\text{ Å}$); (iv) a SELFIES token-level GRU VAE (`latent_dim=64`, 3 seeds, 10,000 samples/seed) with posterior-collapse ablations against a simplified STONED-style mutation baseline; and (v) local AutoDock Vina v1.2.7 redocking, a 30-complex scoring-power probe, and a docking template audit (`1HVR`, `6LU7`).

**Results:** On the fixed Murcko scaffold split (7,971/997/992; zero SMILES and scaffold overlap), ligand-only RF achieved Pearson $r = 0.5669 \pm 0.0034$ (Spearman $\rho = 0.5596 \pm 0.0034$, $\text{RMSE} = 1.5407 \pm 0.0041$, $\text{MAE} = 1.2248 \pm 0.0027$), outperforming the ligand-only MLP ($r = 0.5218 \pm 0.0077$, $\text{RMSE} = 1.5930 \pm 0.0174$) and train-mean baseline ($\text{RMSE} = 1.8659$). Across three split seeds, random-row splitting inflated RF correlation by $+0.2179 \pm 0.0384$ relative to the protein-cluster proxy ($0.6977 \pm 0.0179$ vs. $0.4798 \pm 0.0533$). Charge standardization altered 75.14% of SMILES (non-zero formal charges: $6,041 \to 140$) and modestly reduced correlation on $n=835$ shared complexes ($\Delta r = -0.0166$, paired Wilcoxon $p = 0.04455$; $\Delta\text{RMSE} = -0.0041$). Frozen $K_d$/$K_i$ RF transferred rank weakly-to-moderately to zero-overlap $\text{IC}_{50}$ complexes ($\rho = 0.4333 \pm 0.0034$). Adding 36 crystal-complex contact counts improved RF over ligand-only scoring on both scaffold ($r = 0.5669 \to 0.6331 \pm 0.0014$, $\text{RMSE} = 1.4340$) and protein-proxy splits ($r = 0.4358 \to 0.5835 \pm 0.0039$, $\text{RMSE} = 1.5045$), though these models require experimental co-crystal coordinates and are not prospective virtual screening. In generation, posterior-collapse mitigations raised unweighted KL divergence from $0.0106$ to $8.1492$ nats and the encoded-vs.-prior token-accuracy gap to $0.0910$, yielding high validity ($0.9998 \pm 0.0000$) and scaffold novelty ($0.9855 \pm 0.0008$) but worse Fréchet ChemNet Distance ($13.4986 \pm 0.1146$ vs. $7.1995 \pm 0.0425$ for STONED-style), lower QED ($0.4153$ vs. $0.4797$ train), higher SA ($4.9313$ vs. $3.6335$ train), and lower Brenk pass rate ($19.49\%$ vs. $56.09\%$ train). Baseline Vina redocking recovered $<2.0\text{ Å}$ poses for 4/5 complexes, but Vina scores correlated weakly and non-significantly with experimental $p\text{Aff}$ ($r = -0.3337, p = 0.1111, n = 24$). Template auditing confirmed `6LU7` is covalently linked (`LINK SG CYS A 145 – C20 PJE C 5`, $1.79\text{ Å}$, 49 heavy atoms) and revealed a PDBQT element-parsing bug in `EXP-1` that invalidates its re-docked `1HVR` RMSDs.

**Conclusions:** MOL-X does not establish a clinically useful drug-discovery engine or state-of-the-art molecular generator. Its defensible scientific contribution is an end-to-end diagnostic benchmark demonstrating—with frozen artifacts, negative results, and source-code inspection—how splitting strategy, charge standardization, endpoint mixing, crystal-pose availability, posterior collapse, parser bugs, and demo-vs.-research separation govern the validity of claims in computational drug-discovery software.

---

## 1. Introduction

### 1.1 Background to Computational Drug Discovery

Discovering a safe, efficacious small-molecule medicine requires identifying a biological target associated with disease, finding molecules that modulate that target selectively, optimizing potency alongside absorption, distribution, metabolism, excretion, and toxicity (ADMET) properties, and demonstrating safety and efficacy in preclinical and clinical trials. Because experimental screening of millions of compounds is slow and expensive, computational drug discovery applies cheminformatics, statistical machine learning (ML), generative modeling, and structure-based molecular docking to organize chemical data, prioritize hypotheses, and study structure–activity relationships (SAR) *in silico* [1, 2].

### 1.2 Role of Small Molecules in Drug Discovery

Most orally administered therapeutics are **small molecules**—typically organic compounds with molecular weights below roughly 500–700 Da that can diffuse across biological membranes and bind selectively inside crevices of larger biomacromolecules such as enzymes, receptors, or viral proteases. Small molecules interact with targets primarily through reversible non-covalent forces, although a distinct subset forms covalent bonds with reactive active-site residues [1, 26].

### 1.3 Protein–Ligand Recognition

Biological activity emerges from **molecular recognition** between a small molecule (**ligand**) and a macromolecular binding site (**pocket** or **active site**) on a **protein**. Shape complementarity, electrostatic matching, hydrogen-bond networks, hydrophobic packing, and solvent displacement collectively determine whether binding is thermodynamically favorable. Crucially, both the protein and ligand are flexible, solvated physical objects—a reality that static two-dimensional (2D) molecular strings only partially approximate [1, 5].

### 1.4 Binding Affinity as a Computational Prediction Target

To compare ligands quantitatively, experimentalists measure **binding affinity**, typically expressed as equilibrium dissociation ($K_d$), inhibition ($K_i$), or half-maximal inhibitory concentration ($\text{IC}_{50}$) constants, transformed onto a negative base-10 logarithmic scale ($p\text{Aff} = -\log_{10}(\text{concentration in M})$). Curated repositories such as PDBbind link three-dimensional (3D) crystal structures of protein–ligand complexes to experimental affinity measurements, enabling supervised regression benchmarks [1, 2].

### 1.5 Machine Learning and Cheminformatics in Molecular Research

Modern cheminformatics converts chemical graphs into fixed-length numerical descriptors or circular substructural fingerprints such as Morgan/Extended-Connectivity Fingerprints (ECFP) [28], which serve as inputs to classical ensemble models (e.g., Random Forest [RF]) or neural networks (e.g., multilayer perceptrons [MLPs]). When paired with protein–ligand contact features, as popularized by **RF-Score** [27], simple ML models can achieve competitive retrospective affinity correlations on PDBbind complexes.

### 1.6 Molecular Representation and Standardization Challenges

Computational models do not observe molecules directly; they observe serialized encodings such as SMILES [29] or SELFIES [9], or graph-derived fingerprints [28]. Consequently, choices in salt stripping, formal-charge neutralization, protonation state, tautomer canonicalization, and stereochemistry directly alter the exact feature vectors seen by a model. In crystallographic datasets like PDBbind, ligand SDF files frequently inherit non-neutral formal charges from crystallization buffers or heuristic bond-perception pipelines, introducing representation artifacts that propagate into both affinity prediction and drug-likeness scoring [4, 5].

### 1.7 Molecular Generation and Its Limitations

Deep generative models—including SMILES variational autoencoders (VAEs) [10], junction-tree VAEs [20], reinforcement-learning generators [19], and SELFIES-based sequence models [9]—propose candidate molecular structures by sampling from learned distributions. However, autoregressive sequence VAEs frequently suffer from **posterior collapse** [12–16], where the decoder ignores the latent code $z$ and behaves like an unconditional language model. Moreover, string representations such as SELFIES guarantee syntactic validity by construction, creating a dangerous temptation to equate near-100% validity and high novelty with chemical quality or biological activity [21–23].

### 1.8 Docking and Structure-Based Evaluation

Physics-inspired molecular docking programs such as **AutoDock Vina** [30, 31] search for sterically and energetically plausible 3D binding poses of a ligand inside a protein pocket using an empirical scoring function. Standard validation benchmarks such as CASF-2016 [2] explicitly separate **pose recovery** (docking power), **affinity correlation** (scoring power), **ligand ordering** (ranking power), and **hit enrichment** (screening power). Recovering a co-crystallized pose with root-mean-square deviation (RMSD) $<2.0\text{ Å}$ does *not* imply that the docking score correlates with experimental affinity.

### 1.9 Challenges in Reproducible Molecular Machine Learning

Peer-reviewed audits of molecular ML benchmarks repeatedly show that seemingly strong results collapse under rigorous evaluation due to (i) **random-split data leakage**, where near-identical molecules or homologous proteins populate both training and test sets [3, 4, 6]; (ii) **dataset bias**, where ligand-only models achieve deceptively high accuracy on protein–ligand datasets by memorizing ligand identity or assay distributions [5]; (iii) **endpoint mixing**, where heterogeneous assays ($K_d$, $K_i$, $\text{IC}_{50}$) are pooled without separating experimental definitions; and (iv) **implementation opacity**, where interactive demos, heuristic approximations, or unverified parsing scripts are confused with validated scientific models.

### 1.10 Research Gap

While large benchmark suites such as MoleculeNet [6], Therapeutics Data Commons (TDC) [7], GuacaMol [21], MOSES [22], and CASF-2016 [2] evaluate individual tasks rigorously, small open-source academic prototypes rarely publish unified, audit-grade evaluations that simultaneously examine: (1) software-layer vs. research-pipeline separation, (2) split-strategy sensitivity across random, scaffold, and protein-cluster partitions, (3) paired chemical-standardization effects, (4) external cross-endpoint rank transfer, (5) retrospective crystal-complex vs. ligand-only scoring, (6) posterior-collapse diagnostics alongside distributional fidelity (Fréchet ChemNet Distance [FCD], Brenk alerts), and (7) template-level docking audits that expose failed controls and parser bugs.

### 1.11 Research Objectives and Questions

This study addresses six concrete research questions using the actual MOL-X repository:

- **RQ1 (System Boundary):** What components of the MOL-X web application are genuinely backed by executable scientific models versus demonstration pools, heuristics, or incomplete wiring?
- **RQ2 (Split Leakage):** How strongly does data partitioning (random-row vs. Bemis–Murcko scaffold vs. protein-cluster proxy, across multiple seeds) inflate ligand-based binding-affinity correlations on PDBbind v2020R1?
- **RQ3 (Data Curation Sensitivity):** How much do charge/tautomer standardization, extreme affinity outliers ($p\text{Aff}>12$), and cross-endpoint transfer ($K_d$/$K_i \to \text{IC}_{50}$) alter predictive performance?
- **RQ4 (Structural Signal vs. Prospective Utility):** How much does adding 36 heavy-atom protein–ligand contact counts (RF-Score-style, $\le 12\text{ Å}$) improve retrospective affinity prediction over ligand-only RF, and why does this not establish prospective virtual-screening utility?
- **RQ5 (Generative Reliability):** Do posterior-collapse mitigations (free bits, KL warmup, word dropout) enable latent-space usage in a CPU-trained SELFIES GRU VAE, and how does the resulting molecular distribution compare with a simplified STONED-style baseline and real training ligands?
- **RQ6 (Docking Validity):** Do local AutoDock Vina v1.2.7 redocking and a 30-complex scoring-power probe validate docking affinity ranking, and what template/parser defects undermine naive RMSD reporting?

### 1.12 Contributions of MOL-X

The defensible contributions of this work are strictly bounded to computational benchmarking and software auditing:

1. **Two-Layer System Audit:** A verified architectural and live-API inspection separating the MOL-X web demo (5-feature tabular MLP mapped to a 30-SMILES lookup pool) from its standalone research pipeline (`scripts/`), including disclosure of live endpoint defects (`/similarity` returning empty matches and stale `EGNN` text on `/diffusion-stages`).
2. **Leakage-Controlled PDBbind v2020R1 Benchmark:** A frozen curation (`9,960` exact $K_d$/$K_i$ rows, `5,865` separate $\text{IC}_{50}$ rows) with automated zero-overlap assertions on Murcko scaffold splits, multi-seed split robustness (`EXP-7`), paired standardization testing (`EXP-2A`), outlier robustness (`EXP-2B`), and zero-overlap external $\text{IC}_{50}$ rank transfer (`EXP-2C`).
3. **Retrospective Pocket-Aware Baseline (`EXP-4`):** A reproducible, 100%-coverage (`9,960/9,960`) comparison of ligand-only, pocket-only, and combined RF-Score-style models on identical scaffold and protein-proxy partitions, explicitly distinguishing crystal-complex scoring from prospective virtual screening.
4. **Honest Negative-Result Reporting:** Full disclosure of posterior collapse and distribution-fidelity degradation in a SELFIES GRU VAE (worse FCD than STONED-style, 19.49% Brenk pass rate), weak/non-significant Vina scoring power ($r=-0.3337, p=0.1111$), `6LU7` covalent linkage ($1.79\text{ Å}$), and an audited `EXP-1` PDBQT parser bug (`14/46` atom match) that invalidates its re-docked `1HVR` RMSDs.

---

## 2. Scientific Background and Theoretical Foundations

This section provides the progressive chemical, biological, mathematical, and computational foundations needed for readers from computer science and machine learning to evaluate MOL-X critically. Core terminology is summarized in **Table 1**.

### 2.1 Chemical and Molecular Fundamentals

All matter is composed of chemical **elements** defined by **atoms** containing a positively charged nucleus (**protons** and **neutrons**) surrounded by negatively charged **electrons**. The **atomic number** ($Z$) specifies the proton count (identifying the element, e.g., carbon $Z=6$, nitrogen $Z=7$, oxygen $Z=8$), while **atomic mass** reflects the combined mass of protons and neutrons. Electrons in the outermost shell (**valence electrons**) govern chemical bonding.

Atoms assemble into **molecules** through **covalent bonds** (shared electron pairs, ~1.2–1.5 Å for typical organic bonds, strong: ~80–100 kcal/mol) and interact with other molecules through weaker **non-covalent interactions**: **ionic/electrostatic interactions** between opposite charges, **hydrogen bonds** (directional attraction between a polar donor $\text{D–H}$ and an electronegative acceptor $\text{A}$, ~2.5–3.5 Å), and **van der Waals interactions** (short-range steric repulsion plus weak London dispersion attraction). **Electronegativity**—an atom's tendency to attract shared electrons—creates polar bonds and partial charges.

A molecule's **chemical formula** counts atoms (e.g., aspirin: $\text{C}_9\text{H}_8\text{O}_4$), its **molecular weight (MW)** sums atomic masses (g/mol or Da), and its **functional groups** (e.g., carboxylic acid $-\text{COOH}$, amide $-\text{CONH}-$, amine $-\text{NH}_2$, aromatic rings) dictate reactivity and binding interactions. **Molecular geometry** describes 3D bond lengths, angles, and rotatable dihedral torsions. Molecules sharing a formula can differ as **isomers**; **stereoisomers** share connectivity but differ in 3D arrangement, including **chiral centers** ($R/S$) and double-bond geometry ($E/Z$).

In aqueous solution, acid–base equilibria governed by $\text{pH}$ and each group's $\text{p}K_a$ cause **protonation** (gaining $\text{H}^+$, shifting toward positive **formal charge**) or **deprotonation** (losing $\text{H}^+$, shifting toward negative charge). **Tautomers** are rapidly interconverting constitutional isomers (e.g., keto–enol forms) that differ in proton location and double-bond placement. **Salts** pair an ionized active molecule with a counter-ion (e.g., $\text{Na}^+$, $\text{Cl}^-$). Each of these phenomena directly impacts computational processing: a charged crystal ligand, a neutralized free base, and an alternate tautomer can produce *different* SMILES strings, fingerprints, and molecular-weight/LogP descriptors even when representing the same underlying chemical entity.

### 2.2 Molecular Structure and Chemical Representation

A **small molecule** is a low-molecular-weight organic compound; **drug-like** heuristic filters (e.g., Lipinski's Rule of Five [26], Veber's rules [27b]) summarize empirical physicochemical ranges common among orally absorbed drugs, though they do not establish efficacy or safety. A **ligand** is any molecule that binds a biological target—distinct from a **drug candidate** (which enters formal optimization/preclinical development), an **approved drug** (cleared by a regulatory agency), or a **validated therapeutic** (proven effective in humans).

Computational pipelines represent chemical structure as:
- **Molecular graphs** $G = (V, E)$, where vertices $V$ represent heavy atoms (labeled by element, charge, aromaticity) and edges $E$ represent covalent bonds (single, double, triple, aromatic).
- **SMILES** (Simplified Molecular Input Line Entry System) [29], a depth-first graph-traversal grammar encoded as ASCII text. Because traversal order is arbitrary, **canonical SMILES** enforces a deterministic unique string for a given graph, and **isomeric SMILES** retains chirality/double-bond stereochemistry.
- **SELFIES** (Self-Referencing Embedded Strings) [9], a formal derivation grammar designed so that virtually any sequence of valid tokens decodes into a syntactically valid molecular graph obeying valence rules.
- **Bemis–Murcko scaffolds** [8], obtained by removing acyclic side chains to retain ring systems and the linkers connecting them—widely used to group chemically related series.

**Critical limitation:** Neither canonical SMILES nor SELFIES encodes a protein–ligand complex or a 3D binding pose. They are 2D topological encodings (with optional stereochemical flags).

### 2.3 Protein Structure and Biological Targets

A **protein** is a linear polymer of **amino acids** linked by **peptide bonds** (amide linkages formed via condensation). Protein architecture spans four hierarchical levels: **primary structure** (amino-acid sequence), **secondary structure** (local motifs such as $\alpha$-helices and $\beta$-sheets), **tertiary structure** (the 3D **fold** of a single polypeptide chain), and **quaternary structure** (assembly of multiple subunits). **Protein folding** creates recessed cavities—**binding pockets** or **active sites**—lined by specific amino-acid side chains capable of selective molecular recognition. A protein whose modulation alters a disease pathway is a **biological target** (or **receptor**).

### 2.4 Protein–Ligand Interaction Mechanisms

Binding involves **protein–ligand complex** formation driven by **steric/shape complementarity** alongside a sum of non-covalent interactions: hydrogen bonds (typically $2.5\text{–}3.5\text{ Å}$ between donor and acceptor heavy atoms), hydrophobic contacts (burying nonpolar surfaces away from water), electrostatic salt bridges, $\pi$–$\pi$ or cation–$\pi$ aromatic stacking, and van der Waals packing. In some complexes, a ligand forms a **covalent bond** with a nucleophilic residue (e.g., cysteine thiolate attacking an electrophilic warhead, as in SARS-CoV-2 main protease `6LU7`), or coordinates a catalytic metal ion. Solvent reorganization (desolvation penalty) and conformational entropy loss strongly modulate net affinity and remain difficult for fast empirical scoring functions or contact-count models to capture accurately.

Consequently, a **ligand-only model**—which observes only the small molecule's 2D structure and never observes the protein sequence or pocket—cannot mechanistically represent target-specific binding interactions. When such a model appears accurate on PDBbind, it largely exploits ligand-series familiarity, physicochemical size correlations, and benchmark bias [3–5].

### 2.5 Thermodynamic Basis of Binding Affinity

Reversible equilibrium binding between a protein $P$ and ligand $L$ forming complex $PL$ is described by:

$$P + L \rightleftharpoons PL \tag{1}$$

The **association constant** $K_a$ and **dissociation constant** $K_d$ are reciprocals:

$$K_a = \frac{[PL]}{[P][L]}, \qquad K_d = \frac{[P][L]}{[PL]} = \frac{1}{K_a} \tag{2}$$

Under constant temperature $T$ and standard-state concentration $C^\circ = 1\text{ M}$, the standard Gibbs free energy of binding $\Delta G^\circ$ relates to $K_d$ via:

$$\Delta G^\circ = R T \ln\!\left(\frac{K_d}{C^\circ}\right) \tag{3}$$

where $R$ is the gas constant ($1.987 \times 10^{-3}\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}$). More negative $\Delta G^\circ$ and *lower* molar $K_d$ indicate stronger binding (e.g., $K_d = 1\text{ nM} = 10^{-9}\text{ M}$ is 1,000-fold tighter than $K_d = 1\ \mu\text{M} = 10^{-6}\text{ M}$).

### 2.6 Affinity Endpoints and Logarithmic Transformations

Because experimental affinities span $>12$ orders of magnitude, ML models transform molar concentrations into negative base-10 logarithmic units:

$$pK_d = -\log_{10}(K_d\ [\text{M}]), \qquad pK_i = -\log_{10}(K_i\ [\text{M}]), \qquad p\text{IC}_{50} = -\log_{10}(\text{IC}_{50}\ [\text{M}]) \tag{4}$$

A 1-unit change in $p\text{Aff}$ corresponds to a **10-fold** change in molar affinity; thus, an $\text{RMSE} = 1.5407\ p\text{Aff}$ units implies a root-mean-square fold error of $10^{1.5407} \approx 34.7\times$!

Crucially, **$K_d$** (direct equilibrium dissociation), **$K_i$** (intrinsic enzyme-inhibition equilibrium constant), and **$\text{IC}_{50}$** (concentration producing 50% inhibition in a specific functional assay) are **not interchangeable**. Under classic competitive inhibition, the **Cheng–Prusoff equation** [32] links $\text{IC}_{50}$ to $K_i$ via substrate concentration $[S]$ and Michaelis constant $K_m$:

$$K_i = \frac{\text{IC}_{50}}{1 + \frac{[S]}{K_m}} \tag{5}$$

Because $[S]$ and $K_m$ vary across assays, lower $\text{IC}_{50}$ does not automatically imply tighter intrinsic binding. Experimental uncertainty in heterogeneous databases such as PDBbind typically spans ~0.5–1.0 $p\text{Aff}$ units across independent laboratories.

### 2.7 Molecular Fingerprints and Descriptors

**Morgan fingerprints** (the RDKit implementation of **ECFP**) [28] encode a molecule into a fixed-length binary vector $\mathbf{x} \in \{0,1\}^{d}$ (here $d=2,048$, radius $r=2$, equivalent to ECFP4). For each heavy atom, iterative circular neighborhoods of bond radius $0, 1, \dots, r$ are hashed into integer identifiers and folded modulo $d$ into bit positions. **Pairwise similarity** between binary fingerprints $\mathbf{a}, \mathbf{b}$ is quantified via the **Tanimoto coefficient**:

$$T(\mathbf{a}, \mathbf{b}) = \frac{|\mathbf{a} \cap \mathbf{b}|}{|\mathbf{a} \cup \mathbf{b}|} = \frac{\mathbf{a}^\top \mathbf{b}}{\|\mathbf{a}\|_1 + \|\mathbf{b}\|_1 - \mathbf{a}^\top \mathbf{b}} \in [0, 1] \tag{6}$$

Complementary **molecular descriptors** include MW, calculated partition coefficient ($\log P$), topological polar surface area (TPSA), hydrogen-bond donors/acceptors (HBD/HBA), rotatable bonds, quantitative estimate of drug-likeness (**QED**) [24], and synthetic accessibility (**SA**) score [25] (1 = easy, 10 = hard).

### 2.8 Chemical Standardization

Chemical curation pipelines standardize raw molecular structures using deterministic rules (e.g., RDKit `MolStandardize`): (1) **largest-fragment selection** removes counter-ions and solvent fragments; (2) **charge neutralization** (`Uncharger`) protonates/deprotonates common ionizable groups toward neutral states; (3) **canonical tautomerization** maps interconverting tautomers to a single representative; and (4) **deduplication** removes duplicate canonical SMILES created by standardization.

### 2.9 Molecular Machine Learning

Supervised regression learns a mapping $f_\theta: \mathbf{x} \to \hat{y}$ minimizing prediction error on a **training set**, selecting **hyperparameters** on a **validation set**, and reporting final generalization on a held-out **test set**. **Random Forest (RF)** averages an ensemble of randomized decision trees trained on bootstrap subsamples and feature subsets, offering strong variance reduction and resistance to unscaled sparse inputs. **Multilayer perceptrons (MLPs)** apply stacked linear projections with nonlinear activations and dropout.

**Data leakage** occurs whenever information about the test set influences training or model selection—including **feature leakage**, **target leakage**, or **structural leakage** when near-identical scaffolds or homologous proteins span train and test splits. Consequently, **random row splitting** systematically overestimates out-of-distribution generalization; **scaffold splitting** groups molecules by Bemis–Murcko framework to test cross-scaffold generalization; and **protein-based splitting** groups complexes by target similarity to test generalization to unseen proteins [3–6].

### 2.10 Molecular Generative Modeling

Autoregressive sequence generators model molecules as token sequences $\mathbf{s} = (s_1, \dots, s_L)$. A **Variational Autoencoder (VAE)** [11] pairs an **encoder** $q_\phi(\mathbf{z}\mid\mathbf{s})$ (here a **Gated Recurrent Unit [GRU]** network outputting mean $\boldsymbol{\mu}$ and log-variance $\log\boldsymbol{\sigma}^2$ in a latent space of dimension $d_z$) with a **decoder** $p_\theta(\mathbf{s}\mid\mathbf{z})$ trained to maximize the evidence lower bound (ELBO):

$$\mathcal{L}(\theta, \phi; \mathbf{s}) = \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{s})}[\log p_\theta(\mathbf{s}\mid\mathbf{z})] - \beta \, D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{s}) \,\|\, p(\mathbf{z})\right) \tag{7}$$

where $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ is the prior. In **teacher-forced** autoregressive decoders, **posterior collapse** occurs when $D_{\mathrm{KL}}(q_\phi \| p) \to 0$: the latent code becomes uninformative and the decoder relies solely on previous tokens [12–16]. Common mitigations include **KL warmup/annealing** (ramping $\beta$ gradually) [12, 14], **free bits** (flooring per-dimension KL penalty at $\lambda$ nats) [13], and **word dropout** (randomly masking decoder input tokens during training) [12].

Generation quality cannot be judged by **validity** (parseable molecules), **uniqueness** (distinct canonical SMILES), or **novelty** (absent from train) alone. Comprehensive benchmarks [21–23] pair these with **internal diversity** ($\text{IntDiv} = 1 - \text{mean pairwise } T$), **similarity to nearest neighbor** (**SNN** to training molecules), **Fréchet ChemNet Distance (FCD)** [23] (measuring distributional divergence in ChemNet hidden activations; lower is better), and medicinal-chemistry alert filters (**PAINS** [27d] and **Brenk** [27e]).

### 2.11 Molecular Docking and Scoring Functions

**Molecular docking** predicts bound 3D conformations of a flexible ligand inside a rigid (or partially flexible) prepared **receptor** structure within a 3D **search box**. **AutoDock Vina** [30, 31] uses iterated local search global optimization over translational, rotational, and rotatable-bond degrees of freedom, evaluated by an empirical physics-inspired scoring function (steric, hydrophobic, hydrogen-bond, and torsional terms) reported in $\text{kcal/mol}$ (more negative = stronger predicted binding). Structure preparation commonly converts PDB/SDF files to **PDBQT** format (recording partial charges and AutoDock atom types) using tools such as **Meeko** [32b].

**Redocking** re-docks a co-crystallized ligand back into its native receptor pocket and measures **heavy-atom RMSD** against the crystal pose (typically $<2.0\text{ Å}$ indicates pose recovery). Crucially, four distinct tasks must never be conflated [2]:
1. **Recovering a known crystallographic pose** (redocking / docking power);
2. **Predicting an unknown binding pose** (cross-docking / *de novo* docking);
3. **Predicting affinity given a known crystal complex** (scoring power, e.g., `EXP-4`);
4. **Ranking unknown compounds in prospective virtual screening** (screening power, where true poses are unknown).

### 2.12 Evaluation Metrics and Generalization

For continuous regression targets $y$ and predictions $\hat{y}$ across $n$ observations, MOL-X evaluates:

$$r = \frac{\sum_i (y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum_i (y_i - \bar{y})^2 \sum_i (\hat{y}_i - \bar{\hat{y}})^2}}, \qquad \text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}, \qquad \text{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i| \tag{8}$$

**Spearman's $\rho$** equals Pearson $r$ computed on rank-transformed values, capturing monotonic ordering without assuming linearity. **Standard deviation (SD)** summarizes spread across random seeds or splits, whereas **bootstrap 95% confidence intervals (CIs)** resample test observations with replacement. The **paired Wilcoxon signed-rank test** compares matched per-molecule errors between two models without assuming normality. Critically, a high correlation $r$ does *not* guarantee low absolute error or calibration, and a small $p$-value does *not* imply practical effect size.

| Term | Plain Academic Definition | Primary Role in MOL-X |
| --- | --- | --- |
| Ligand | Small molecule binding a biomacromolecular target | Input/output of scoring, generation, and docking |
| Receptor / Pocket | Protein cavity lined by interacting amino-acid residues | Prepared PDBQT in docking; 12 Å contact source in `EXP-4` |
| SMILES / Canonical SMILES | Linear ASCII graph encoding / deterministic unique form | Primary dataset storage and deduplication key |
| SELFIES | Formal grammar guaranteeing valence-valid string decoding | Token vocabulary for GRU VAE and STONED-style baseline |
| Bemis–Murcko scaffold | Core ring systems and inter-ring linkers without side chains | Leak-free molecular grouping for scaffold splits |
| Morgan FP (ECFP4) | 2,048-bit circular substructure hash vector ($r=2$) | Input feature vector for RF, MLP, and Tanimoto SNN |
| $K_d$ / $K_i$ / $\text{IC}_{50}$ | Equilibrium dissociation / inhibition / 50%-effect concentration | $K_d$/$K_i$ main cohort; $\text{IC}_{50}$ kept separate |
| $p\text{Aff}$ | $-\log_{10}(\text{molar concentration})$ | Regression target (1 unit = 10-fold affinity change) |
| Posterior collapse | VAE failure where $D_{\mathrm{KL}}\approx 0$ and decoder ignores $z$ | Diagnosed and mitigated across VAE `v1 → v3a → v3` |
| FCD | Fréchet distance between ChemNet activation Gaussians | Distributional fidelity metric for generated sets |
| Brenk / PAINS | Substructure alerts for reactive, toxic, or assay-interfering motifs | Medicinal-chemistry hygiene audit |
| RMSD (Hungarian) | Element-aware minimum heavy-atom coordinate deviation (Å) | Native-ligand pose-recovery check |
| Crystal-complex scoring | Affinity prediction using observed co-crystal 3D coordinates | `EXP-4` RF-Score baseline (NOT prospective screening) |

**Table 1.** Key scientific terminology and roles within the MOL-X diagnostic benchmarking study.

---

## 3. MOL-X System Overview

### 3.1 Project Motivation and Two-Layer Identity

MOL-X began as an interactive full-stack prototype combining a React + Vite frontend with a FastAPI + PyTorch + RDKit backend, then evolved into a rigorous computational benchmarking pipeline under `scripts/`. A central finding of this repository audit is that **MOL-X comprises two distinct, loosely coupled layers** (**Figure 1**):

- **Layer A (Interactive Web Application / Demo Layer):** Located in `frontend/` and `backend/app/`. Designed for visual demonstration, CSV previewing, and educational walkthroughs. It uses a lightweight 5-feature tabular MLP (`MolecularVAE`, 47,429 parameters) mapped to a **30-SMILES hardcoded `SCAFFOLD_POOL`** (`backend/app/utils/generator.py`). It is **not** the benchmarked SELFIES GRU VAE.
- **Layer B (Benchmarked Research Pipeline):** Located in `scripts/`, writing immutable artifacts to `scripts/results_v2/`, `scripts/results_v3/`, and `scripts/results_v4/`. All scientific metrics reported in this manuscript originate exclusively from Layer B.

![MOL-X Two-Layer Architecture](../scripts/results_v4/figures/fig1_molx_architecture.png)  
**Figure 1.** Actual MOL-X two-layer architecture derived from source-code inspection and live FastAPI `TestClient` execution. Layer A shows the interactive React/FastAPI demo software (explicitly highlighting the 30-SMILES lookup generator and unwired/faulty routes). Layer B shows the benchmarked research pipeline (`scripts/`) producing frozen outputs under `scripts/results_v2/`, `results_v3/`, and `results_v4/`.

### 3.2 Live Application Inspection (Frontend Trace & Backend `TestClient` Execution)

We inspected both layers directly. On the frontend (`frontend/src/App.tsx`), seven navigation views exist: `Dashboard`, `Generate` (`DataParadigmPage.tsx`), `Projects`, `Datasets`, `Research`, `Hybrid Lab`, and `About MOL-X`. Static call-tracing of all `fetch()` calls across `frontend/src/pages/*.tsx` and `frontend/src/components/*.tsx` revealed a critical mismatch:

- **No frontend page calls `/generate`, `/batch-generate`, `/upload`, or `/targets`.** Therefore, the live AutoDock Vina bridge (`backend/app/utils/vina_bridge.py`) wired into `/generate` and `/pareto` (via `rdkit_utils.py`) is *never* invoked by the primary UI generation workflow.
- The primary `Generate` page (`DataParadigmPage.tsx`) executes `/upload-dataset-demo` $\to$ `/train-model` $\to$ `/generate-data` $\to$ `/evaluate`. Notably, line 578 of `DataParadigmPage.tsx` calls `POST /upload-dataset-demo` even when a user selects a local folder via the directory picker.

We executed the live FastAPI backend (`backend/app/main.py` v3.0) via `fastapi.testclient.TestClient` on CPU (`Python 3.14.3`, `RDKit 2026.3.1`), observing:

| Endpoint Tested | HTTP Status | Observed Live Output / Audit Finding |
| --- | :---: | --- |
| `GET /` | `200` | Returned `status: "MOL-X API running"`, `version: "3.0"`, `rdkit: true`. |
| `GET /targets` | `200` | Reported 5 targets `available: true` (`1IEP`, `2B8L`, `1X70`, `6LU7`, `1HVR`) and 3 `not available` (`2NSD`, `1J3I`, `7LI3`). |
| `GET /paradigm-status` | `200` | Returned honest `device: "cpu"`, `device_name: "System CPU"`, `status: "idle"`. |
| `GET /known-drugs` | `200` | Returned 10 curated drugs (Aspirin through Lisinopril). |
| `GET /admet/{aspirin}` | `200` | Rule-based RDKit BOILED-Egg/descriptor screen (`mw: 180.159, logp: 1.31, tpsa: 63.6`). Not ML-validated. |
| `GET /similarity/{aspirin}?top_n=3` | `200` | **LIVE BUG:** Returned `"matches": []` (empty list) due to silent `try/except: continue` masking RDKit `CreateFromBinary` incompatibility in `similarity_engine.py`. |
| `GET /diffusion-stages/{aspirin_b64}` | `200` | **STALE LABEL & INVALID FRAGMENT:** Returned `"Denoising: EGNN reconstructing molecular structure"` on Stage 2 and truncated SMILES `"CC(=O)Oc1c"`. |
| `POST /upload-dataset-demo` | `200` | Loaded synthetic demo cohort (`200` train / `50` test / `50` val). |
| `POST /train-model` (`epochs=2`) | `200` | Trained 5-feature tabular MLP (`47,429` params) on CPU; loss `222.08 → 208.63`. |
| `POST /generate-data` (`n_samples=3`) | `200` | Returned 3 molecules drawn from the 30-SMILES `SCAFFOLD_POOL` (e.g., aspirin, gallic acid, benzopyrrolidinone). |

### 3.3 Software Component Inventory and Implementation Status

| Component | Exact Path | Input → Output | Algorithm / Library | Status | Scientific Validation |
| --- | --- | --- | --- | --- | --- |
| FastAPI server | `backend/app/main.py` | HTTP → JSON/CSV/SDF | FastAPI v3.0 | Demo-only / Partial | Live-probed; `/similarity` empty-list bug |
| React UI | `frontend/src/pages/*.tsx` | User clicks → HTTP | React + Vite + 3Dmol | Demo-only | Does not call benchmarked VAE or `/generate` |
| Tabular demo VAE | `backend/app/utils/generator.py` | 5 props → 30-SMILES pool | 5-dim MLP VAE (47k params) | Demo-only | **Not** benchmarked; lookup-pool output |
| Legacy `PocketConditionedNet` | `backend/app/models.py` | 8-dim mock pocket + 256-bit FP | PyTorch MLP (`gnn_model.pt`) | Demo-only / Legacy | Mock pocket features; random init fallback |
| Rule-based ADMET | `backend/app/utils/admet_predictor.py` | SMILES → rule pass/fail | RDKit descriptor rules | Implemented (demo) | Unvalidated heuristic thresholds |
| Similarity engine | `backend/app/utils/similarity_engine.py` | SMILES → FDA top-N | Morgan FP + Tanimoto | Broken in RDKit 2026.3.1 | Returns `[]` silently on live probe |
| Pareto mutation search | `backend/app/utils/pareto_optimizer.py` | Seed SMILES → front | Random atom add/remove + sort | Experimental / Demo | Not full NSGA-II; uses `vina_bridge` fallback |
| Vina bridge | `backend/app/utils/vina_bridge.py` | SMILES + target → score | AutoDock Vina / heuristic | Partially wired | Explicit provenance; unused by main UI |
| PDBbind v2 preprocessor | `scripts/preprocess_pdbbind_v2.py` | Index + SDF → CSVs | Regex + RDKit + Murcko split | **Executed (Core)** | Zero-overlap assertions passed (`split_report.json`) |
| Standardization (`E2`) | `scripts/preprocess_v3_standardized.py` | v2 CSVs → neutral CSVs | RDKit `MolStandardize` | **Executed (Core)** | Verified (`7,484/9,960` changed) |
| Scorer v2 | `scripts/train_scorer_v2.py` | Morgan 2048 → $p\text{Aff}$ | RF & ligand-only MLP | **Executed (Core)** | 5 seeds, val-only tuning (`scorer.json`) |
| Split comparison (`E1`/`EXP-7`) | `scripts/run_e1_split_comparison_v3.py`, `results_v4/exp7_e1_multisplit.py` | Complexes → 3 splits | Random, Murcko, 3-mer proxy | **Executed (Core)** | Verified arithmetic; seed-42 divergence explained |
| RF-Score baseline (`EXP-4`) | `scripts/results_v4/exp4_rfscore_baseline.py` | PDB+SDF → 36 pair counts | RF on crystal contacts | **Executed (Core)** | `9,960/9,960` valid; crystal-pose only |
| SELFIES GRU VAE (`v1/v3`) | `scripts/train_vae_v2.py`, `train_vae_v3.py` | SELFIES → 10k SMILES | GRU VAE + anti-collapse | **Executed (Core)** | 3 seeds; FCD/Brenk/QED/SA audited |
| Receptor prep & redocking | `scripts/prepare_receptors.py`, `scoring_power.py` | Local PDB → PDBQT + RMSD | Meeko 0.8.0 + Vina 1.2.7 | **Executed (Partial)** | 4/5 redock $<2\text{ Å}$; scoring power $24/30$ |
| Template audit (`EXP-1`) | `scripts/results_v4/exp1_template_audit.py` | `1HVR`/`6LU7` → audit JSON | Custom parser + Vina | **Requires correction** | PDBQT parser bug (`14/46`); `6LU7` covalent link verified |

**Table 3.** Complete MOL-X software component inventory grounded in direct source-code and live-runtime inspection.

---

## 4. Materials and Methods

### 4.1 Dataset Source, Curation, and Filtering (`PDBbind v2020R1`)

We used the locally stored PDBbind v2020R1 general set (`backend/app/data/pdbbind/index/INDEX_general_PL.2020R1.lst`, 19,037 data lines) [1]. Parsing in `scripts/preprocess_pdbbind_v2.py` extracted PDB code, resolution, year, binding string, and `//` annotation comment. Inclusion criteria enforced:
1. Exact equality operator (`=`) only; inequality/approximate operators (`<`, `~`, `<=`) were dropped (`149`, `114`, and `7` rows, respectively).
2. Removal of entries whose comment contained `"covalent"` (`637` rows) or `"incomplete ligand structure"` (`112` rows).
3. Matching complex folder on disk under `general-set/*/` (`2,190` missing folders dropped).
4. Successful RDKit parsing (`removeHs=True`) and sanitization of the ligand `.sdf` (`3` failures dropped).
5. Strict separation of endpoint types: $K_d$/$K_i$ measurements formed the **main cohort (`9,960` rows)**; $\text{IC}_{50}$ entries were isolated in `ic50_data.csv` (**`5,865` rows**) and never pooled with $K_d$/$K_i$.

| Curation Stage / Subset | Row Count | Notes |
| --- | ---: | --- |
| Raw `INDEX_general_PL.2020R1.lst` lines | 19,037 | Initial PDBbind v2020R1 index |
| Dropped: non-exact operators (`<`, `~`, `<=`) | −270 | `149` (`<`), `114` (`~`), `7` (`<=`) |
| Dropped: comment `"covalent"` / `"incomplete ligand"` | −749 | `637` covalent, `112` incomplete |
| Dropped: complex folder absent on disk | −2,190 | Missing from local `general-set/*/` |
| Dropped: RDKit parse/sanitize failure | −3 | Invalid SDF structures |
| Separate $\text{IC}_{50}$ cohort (`ic50_data.csv`) | 5,865 | `5,432` unique SMILES, `3,929` scaffolds |
| **Main exact $K_d$/$K_i$ cohort** | **9,960** | `train=7,971`, `val=997`, `test=992` |
| Generator SMILES pool (5–60 heavy atoms) | 11,454 | `train=9,288`, `val=1,013`, `test=1,153` |

**Table 2.** PDBbind v2020R1 curation funnel reproduced from `backend/app/data/processed_v2/split_report.json`.

### 4.2 Affinity Endpoint Conversion

Confirmed directly from `scripts/preprocess_pdbbind_v2.py` lines 56–62, unit conversion maps `mM` ($10^{-3}$), `uM` ($10^{-6}$), `nM` ($10^{-9}$), `pM` ($10^{-12}$), and `fM` ($10^{-15}$) to molarity $M$, followed by $p\text{Aff} = -\log_{10}(M)$. No heuristic `binding_affinity_approx` column is created in `processed_v2/`.

### 4.3 Chemical Standardization (`E2`)

`scripts/preprocess_v3_standardized.py` applied RDKit `MolStandardize` (largest-fragment selection, `Uncharger`, and canonical tautomerization) to all 9,960 main-cohort rows (`0` failures), recomputed canonical SMILES and Murcko scaffolds, removed newly created within-split duplicates, and moved any molecule causing cross-split overlap into `train`. Overall, `7,484/9,960` (**75.14%**) SMILES strings changed, reducing non-zero formal-charge counts from `6,041` (range $-13$ to $+10$) to `140` (range $-2$ to $+2$). Resulting split sizes shifted to `8,533 / 481 / 835` (`train / val / test`), retaining `835` of the original `992` test `pdb_id` records for exact paired comparison in `EXP-2A`.

### 4.4 Molecular Representations and Feature Extraction

Table 5 summarizes all molecular and structural representations used across executed research scripts.

| Representation | Script(s) | Dimensionality / Format | Information Captured | Information Missing |
| --- | --- | --- | --- | --- |
| Canonical SMILES | `preprocess_pdbbind_v2.py` | Variable ASCII string | 2D connectivity, bond orders, charge | 3D pose, protein pocket |
| SELFIES tokens | `train_vae_v2.py`, `train_vae_v3.py` | Variable token sequence | Valence-valid molecular graph | 3D pose, target affinity |
| Morgan FP (ECFP4) | `train_scorer_v2.py`, `exp4`, `exp7` | Binary $\{0,1\}^{2048}$ ($r=2$) | Circular 2D atom neighborhoods | Global shape, stereochem (default), pocket |
| RF-Score contact counts | `exp4_rfscore_baseline.py` | Integer vector $\in \mathbb{Z}_{\ge 0}^{36}$ | Heavy-atom pair counts ($\le 12\text{ Å}$) | Exact angles, H-bond geometry, water, entropy |

**Table 5.** Molecular and complex representations implemented in the benchmarked MOL-X pipeline.

### 4.5 Model Architectures and Hyperparameters

**Table 4** compiles every model actually executed in the research pipeline (`scripts/results_v2–v4`).

| Model | Implementation | Input | Key Hyperparameters (Val-Only / Fixed) | Seeds | Status |
| --- | --- | --- | --- | --- | --- |
| Train-mean baseline | `train_scorer_v2.py` | Constant (`6.1853`) | None | 1 | Executed |
| Ligand-only RF | `train_scorer_v2.py`, `exp4`, `exp7` | 2,048-bit Morgan FP | `n_estimators=200, max_depth=None, min_samples_leaf=2, max_features='sqrt'` | 5 (`0–4`) | Executed |
| Ligand-only MLP | `train_scorer_v2.py` | 8-dim zeros + 2,048-bit FP | `hidden=512, dropout=0.4, lr=5e-4, weight_decay=1e-3` | 5 (`0–4`) | Executed |
| Pocket-only RF (`EXP-4`) | `exp4_rfscore_baseline.py` | 36 pair counts ($\le 12\text{ Å}$) | Same fixed `RF_PARAMS` | 5 (`0–4`) | Executed |
| Combined RF (`EXP-4`) | `exp4_rfscore_baseline.py` | 2,048 FP + 36 pair counts | Same fixed `RF_PARAMS` | 5 (`0–4`) | Executed |
| SELFIES GRU VAE `v1` | `train_vae_v2.py` | SELFIES tokens | `latent=64, epochs=15, β_max=0.05, warmup=8` | 3 (`0–2`) | Executed (collapsed) |
| SELFIES GRU VAE `v3a` | `train_vae_v3.py` (archived) | SELFIES tokens | `latent=64, epochs=30, β_max=0.5, free_bits=0.05, wd=0.30` | 1 (`0`) | Executed (partial) |
| SELFIES GRU VAE `v3` | `train_vae_v3.py` | SELFIES tokens | `latent=64, epochs=30, β_max=0.1, free_bits=0.15, wd=0.50` | 3 (`0–2`) | Executed (main) |
| STONED-style baseline | `train_vae_v3.py` | Train SELFIES mutation | Random token perturbation (simplified) | 3 (`0–2`) | Executed (baseline) |

**Table 4.** Executed models and hyperparameter specifications across the MOL-X research pipeline. Note: the MLP's 8-dimensional pocket encoder input was zero-filled in `train_scorer_v2.py`; it is strictly a **ligand-only** MLP.

### 4.6 Protein–Ligand Contact Feature Extraction (`EXP-4`)

In `scripts/results_v4/exp4_rfscore_baseline.py`, we implemented an RF-Score-style descriptor [27] computing Euclidean distances (`scipy.spatial.distance.cdist`) between heavy atoms of local `*_protein.pdb` (`ATOM` records) and `*_ligand.sdf` (3D co-crystal coordinates, `removeHs=True`) using a $12.0\text{ Å}$ cutoff across $9 \times 4 = 36$ element pairs: ligand elements `{C, N, O, F, P, S, Cl, Br, I}` $\times$ protein elements `{C, N, O, S}`. Coverage reached **`9,960 / 9,960` valid complexes (`0` failures)**. Because ligand coordinates come directly from experimental crystal structures, `EXP-4` evaluates **retrospective crystal-complex scoring**, *not* prospective virtual screening with unknown poses.

### 4.7 Data Partitioning and Leakage Verification

Three partitioning strategies were evaluated on the 9,960 $K_d$/$K_i$ complexes:
- **Random-row split:** Uniform random ~80/10/10 assignment.
- **Bemis–Murcko scaffold split:** Whole-scaffold grouping (`processed_v2/` seed 42: `7,971 / 997 / 992`; `962` acyclic empty-scaffold rows assigned exclusively to `train`), verified by automated assertions for **`0` SMILES overlap and `0` scaffold overlap** across train, val, and test (and `0` overlap between generator train and main val/test).
- **Protein-cluster proxy (`E1`, `EXP-4`, `EXP-7`):** Because `mmseqs2`, `cd-hit`, and `blastp` were unavailable locally, longest-chain `SEQRES` protein sequences were clustered greedily using **3-mer Jaccard similarity $\ge 0.15$** (`2,278–2,279` clusters). This is explicitly a *proxy*, not alignment-based 30% sequence identity, and leaves residual SMILES/scaffold overlap (`127–160` overlapping SMILES in `EXP-7`).

### 4.8 Docking, Software Environment, and Statistical Methods

Local docking used unmodified **AutoDock Vina v1.2.7** (Apache-2.0; `tools/vina/vina.exe`) with **Meeko v0.8.0** receptor preparation (`1HVR`, `1IEP`, `1X70`, `2B8L`, `6LU7`; `1J3I`, `2NSD`, and `7LI3` explicitly marked unavailable), exhaustiveness 8, fresh RDKit ETKDGv3 conformers, and element-aware Hungarian heavy-atom RMSD. All experiments executed on **Windows 11**, **Python 3.14.3**, `torch 2.10.0+cpu`, `rdkit 2026.3.1`, `scikit-learn 1.8.0`, `scipy 1.17.1`, `numpy 2.4.6`, `pandas 3.0.3`, `selfies 2.2.0`, `fcd_torch 1.0.7`, and `matplotlib 3.11.2`. Statistical uncertainty reports SD across 5 RF seeds (fixed split) or 3 split seeds (`EXP-7`), paired Wilcoxon signed-rank tests on molecule-level $|e|$ (`EXP-2A`, `EXP-4`), and 1,000-resample test bootstrap 95% CIs (`EXP-4`).

---

## 5. Experimental Design

**Table 6** documents every executed experiment, its hypothesis, controls, dataset, and evaluation boundary.

| ID | Experiment | Hypothesis | Controls / Baselines | Evaluation Protocol | Source Artifact |
| --- | --- | --- | --- | --- | --- |
| `v2-S` | Ligand-only affinity baseline | Morgan FP models beat train-mean on scaffold split | Train-mean (`6.1853`), MLP | 5 RF/MLP seeds, val-only tuning | `results_v2/scorer.json` |
| `E1` | Split comparison (seed 42) | Random split inflates $r$ vs. scaffold/protein proxy | Random vs. Murcko vs. 3-mer proxy | RF + MLP, 5 model seeds | `results_v3/split_comparison.json` |
| `EXP-7` | Multi-seed split robustness | Leakage inflation persists across split seeds | Random, Murcko, protein proxy | Split seeds `42, 43, 44`; 1 RF seed | `results_v4/e1_multisplit.json` |
| `EXP-2A` | Paired standardization | Neutralization shifts $p\text{Aff}$ predictions | Original vs. standardized (`n=835`) | Paired Wilcoxon on $|e|$ | `results_v4/sensitivity_suite.json` |
| `EXP-2B` | Outlier sensitivity | `pAff>12` (`n=24`) dominates test RMSE | Full vs. excluded (`train/val/test`) | 2×2 train/test RMSE matrix | `results_v4/sensitivity_suite.json` |
| `EXP-2C` | $\text{IC}_{50}$ external rank probe | Frozen $K_d$/$K_i$ RF retains rank signal on $\text{IC}_{50}$ | Zero-overlap `n=4,621` $\text{IC}_{50}$ | Spearman $\rho$ (no retraining) | `results_v4/sensitivity_suite.json` |
| `EXP-4` | Pocket-aware RF-Score | 36 crystal contact counts add signal over ligand-only | Ligand-only RF vs. Pocket-only RF | Same splits, 5 seeds, Wilcoxon + CI | `results_v4/rfscore_baseline.json` |
| `v2-G` | SELFIES GRU VAE & collapse | Free bits + warmup + word dropout restore latent use | `v1_collapsed`, `v3a`, STONED-style | 3 seeds × 10k mols; FCD/Brenk/SNN | `results_v2/generator_v3.json`, `standard_metrics.json` |
| `v2-D` | Vina redocking & scoring power | Native poses $<2\text{ Å}$ & score correlates with $p\text{Aff}$ | 5 native complexes; 30 test complexes | Hungarian RMSD; Pearson/Spearman | `results_v2/redocking.json`, `scoring_power.json` |
| `EXP-1` | Docking template audit | Resolve `1HVR`/`6LU7` atom-count mismatches | SDF vs. PDB vs. PDBQT | Direct structural audit + Vina | `results_v4/template_audit.json` *(partial)* |

**Table 6.** Summary of executed computational experiments in MOL-X. No wet-lab, clinical, or prospective virtual-screening experiments were performed.

![Computational Drug-Discovery Workflow](../scripts/results_v4/figures/fig2_domain_workflow.png)  
**Figure 2.** Conceptual mapping of the computational drug-discovery pipeline showing which stages are implemented and audited in MOL-X (green/amber) versus unperformed downstream stages (red).

![Molecular Representation Example](../scripts/results_v4/figures/fig3_molecular_representation.png)  
**Figure 3.** RDKit-generated 2D structure and machine-readable representations (canonical SMILES, SELFIES, molecular graph statistics, and 2,048-bit Morgan fingerprint properties) for aspirin ($\text{C}_9\text{H}_8\text{O}_4$).

---

## 6. Results

### 6.1 Dataset Composition and Representation Properties

After filtering 19,037 PDBbind v2020R1 index entries (**Table 2**), the main exact $K_d$/$K_i$ cohort contains 9,960 complexes (`train=7,971` [4,565 $K_d$, 3,406 $K_i$, mean $p\text{Aff}=6.1853$, range $0.3979\text{–}15.2218$], `val=997` [mean $5.8990$], `test=992` [mean $6.5645$]). Within `train.csv`, **`4,779/7,971` (60.0%)** ligands carry a non-zero formal charge, **`962`** rows are acyclic (empty Murcko scaffold, all retained in `train`), and **`1,758`** duplicate SMILES entries occur across distinct protein complexes.

### 6.2 Ligand-Only Affinity Baseline (Scaffold Split)

On the fixed Murcko scaffold split (`results_v2/scorer.json`), **Table 7** shows that ligand-only RF outperformed both the train-mean baseline and the ligand-only MLP across all four metrics, reducing RMSE from $1.8659$ to $1.5407\ p\text{Aff}$ units (root-mean-square fold error $\approx 34.7\times$).

| Model (Murcko Scaffold, `test = 992`) | Pearson $r$ | Spearman $\rho$ | RMSE ($p\text{Aff}$) | MAE ($p\text{Aff}$) |
| --- | ---: | ---: | ---: | ---: |
| Train-mean baseline (`6.1853`) | N/A | N/A | `1.8659` | `1.5088` |
| **Random Forest** (Morgan 2048, 5 seeds) | **`0.5669 ± 0.0034`** | **`0.5596 ± 0.0034`** | **`1.5407 ± 0.0041`** | **`1.2248 ± 0.0027`** |
| Ligand-only MLP (8-dim zeros + 2048 FP, 5 seeds) | `0.5218 ± 0.0077` | `0.4968 ± 0.0096` | `1.5930 ± 0.0174` | `1.2610 ± 0.0108` |

**Table 7.** Fixed Murcko scaffold-split ligand-only affinity baselines (`scripts/results_v2/scorer.json`).

### 6.3 Split-Sensitivity and Multi-Seed Robustness (`E1` & `EXP-7`)

Random-row splitting substantially inflated affinity correlations relative to structurally stricter partitions (**Table 8**, **Figure 4**). In `E1` (`results_v3/split_comparison.json`, seed 42), RF Pearson $r$ dropped from `0.7088` (random) to `0.5669` (scaffold) to `0.5012` (protein-cluster proxy; total inflation **`+0.2076`**). Across three independent split seeds in `EXP-7` (`42, 43, 44`), mean RF Pearson $r$ dropped from `0.6977 ± 0.0179` (random) to `0.6419 ± 0.0637` (scaffold, zero SMILES/scaffold overlap) to `0.4798 ± 0.0533` (protein-cluster proxy), yielding a mean leakage inflation of **`+0.2179 ± 0.0384`**.

| Split Strategy (`EXP-7`, seeds `42/43/44`) | Per-Seed $r$ | Mean ± SD Pearson $r$ | Mean ± SD Spearman $\rho$ | Mean ± SD RMSE | SMILES / Scaffold Overlap |
| --- | --- | ---: | ---: | ---: | --- |
| Random row | `0.7051 / 0.6772 / 0.7107` | `0.6977 ± 0.0179` | `0.6895 ± 0.0152` | `1.4278 ± 0.0051` | `232,237,251` / `314,306,312` |
| Murcko scaffold | `0.7123 / 0.5883 / 0.6252` | `0.6419 ± 0.0637` | `0.6491 ± 0.0608` | `1.5737 ± 0.0528` | **`0,0,0` / `0,0,0`** |
| Protein-cluster proxy | `0.4723 / 0.4306 / 0.5365` | `0.4798 ± 0.0533` | `0.4909 ± 0.0578` | `1.6343 ± 0.0582` | `127,160,147` / `136,162,159` |

**Table 8.** Multi-split-seed robustness results from `scripts/results_v4/e1_multisplit.json`. **Reconciliation note:** `EXP-7` seed-42 scaffold $r = 0.7123$ exceeds `E1`/`v2` ($0.5669$) because `assign_groups_80_10_10` shuffled the 962-row empty-scaffold acyclic block into `train`, shifting sizes from `7,971/992` to `8,589/995`. We explicitly do **not** claim exact replication between those two scaffold partitions.

![EXP-7 Multi-Split Seed Comparison](../scripts/results_v4/figures/fig4_split_comparison.png)  
**Figure 4.** Test Pearson $r$ across random-row, Bemis–Murcko scaffold, and protein-cluster proxy splits (`EXP-7`, seeds 42/43/44). Black dots show individual split seeds; orange diamond marks the fixed `v2/E1` scaffold RF baseline ($0.5669$).

### 6.4 Standardization, Outlier, and $\text{IC}_{50}$ Sensitivity (`EXP-2`)

In `EXP-2A` (**Table 9**, **Figure 5**), exact paired comparison across `n = 835` shared `pdb_id` test complexes showed that charge/tautomer standardization (`6,041 → 140` non-zero formal charges) produced a modest drop in correlation ($\Delta r = -0.0166$, $\Delta \rho = -0.0181$) alongside tiny error reductions ($\Delta\text{RMSE} = -0.0041$, $\Delta\text{MAE} = -0.0138$). The paired Wilcoxon test on molecule-level $|e|$ reached borderline significance ($W = 160,510.0, p = 0.04455$), illustrating why small $p$-values must be read alongside small absolute effect sizes.

| Condition (`EXP-2A`, shared `n = 835`) | Pearson $r$ | Spearman $\rho$ | RMSE ($p\text{Aff}$) | MAE ($p\text{Aff}$) |
| --- | ---: | ---: | ---: | ---: |
| Original SMILES (`6,041` charged) | `0.5651 ± 0.0040` | `0.5585 ± 0.0047` | `1.5552 ± 0.0047` | `1.2374 ± 0.0041` |
| Standardized SMILES (`140` charged) | `0.5485 ± 0.0060` | `0.5404 ± 0.0083` | `1.5511 ± 0.0069` | `1.2236 ± 0.0061` |
| $\Delta$ (Std $-$ Orig) | `−0.0166` | `−0.0181` | `−0.0041` | `−0.0138` |

**Table 9.** Paired standardization sensitivity (`scripts/results_v4/sensitivity_suite.json`). Caveat: training split size shifted from `7,971` (orig) to `8,533` (std) after deduplication and cross-split conflict resolution.

In `EXP-2B`, removing all `24` extreme-affinity outliers ($p\text{Aff}>12.0$: `21` train, `1` val, `2` test) shifted test RMSE by less than `0.01` $p\text{Aff}$ units across all four train/test combinations (`1.5407` full/full vs. `1.5324` no-out/no-out). In `EXP-2C`, evaluating frozen $K_d$/$K_i$-trained RF models (never retrained on $\text{IC}_{50}$) on `4,621 / 5,865` $\text{IC}_{50}$ complexes with **zero** SMILES and non-empty scaffold overlap against `train.csv` yielded Spearman **$\rho = 0.4333 \pm 0.0034$** (Pearson $r = 0.4713 \pm 0.0035$, $\text{RMSE} = 1.3575$, $\text{MAE} = 1.0953$).

![EXP-2A Paired Standardization Sensitivity](../scripts/results_v4/figures/fig5_standardization_sensitivity.png)  
**Figure 5.** Paired comparison of original vs. RDKit-standardized SMILES on the exact $n=835$ shared test complexes (`EXP-2A`, 5 RF seeds).

### 6.5 Retrospective Pocket-Aware Scoring (`EXP-4`)

Adding 36 heavy-atom element-pair counts ($\le 12\text{ Å}$, `9,960/9,960` valid) consistently outperformed ligand-only RF on identical splits (**Table 10**, **Figure 6**). Notably, `ligand_only_rf` on the scaffold split reproduced `results_v2/scorer.json` exactly to four decimals (`0.5669 / 1.5407`).

| Split (`EXP-4`, 5 RF seeds) | Model | Pearson $r$ | Spearman $\rho$ | RMSE | MAE | Wilcoxon $p$ vs. Lig-Only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Murcko scaffold (`7,971 / 992`) | Ligand-only RF | `0.5669 ± 0.0034` | `0.5596 ± 0.0034` | `1.5407 ± 0.0041` | `1.2248 ± 0.0027` | — |
| Murcko scaffold (`7,971 / 992`) | Pocket-only RF | `0.5999 ± 0.0026` | `0.5803 ± 0.0026` | `1.4644 ± 0.0037` | `1.1597 ± 0.0028` | `2.566 × 10⁻⁴` |
| Murcko scaffold (`7,971 / 992`) | **Combined RF** | **`0.6331 ± 0.0014`** | **`0.6161 ± 0.0024`** | **`1.4340 ± 0.0021`** | **`1.1390 ± 0.0025`** | **`3.418 × 10⁻¹³`** |
| Protein proxy (`7,968 / 929`) | Ligand-only RF | `0.4358 ± 0.0026` | `0.4667 ± 0.0044` | `1.6596 ± 0.0022` | `1.2599 ± 0.0030` | — |
| Protein proxy (`7,968 / 929`) | Pocket-only RF | `0.5489 ± 0.0029` | `0.5852 ± 0.0041` | `1.5387 ± 0.0040` | `1.1349 ± 0.0040` | `5.297 × 10⁻⁶` |
| Protein proxy (`7,968 / 929`) | **Combined RF** | **`0.5835 ± 0.0039`** | **`0.6310 ± 0.0018`** | **`1.5045 ± 0.0047`** | **`1.1087 ± 0.0027`** | **`1.623 × 10⁻²⁴`** |

**Table 10.** Retrospective crystal-complex RF-Score-style comparison (`scripts/results_v4/rfscore_baseline.json`). **Critical boundary:** All pocket features use experimental co-crystal ligand coordinates; these gains do *not* generalize to prospective virtual screening without verifying on docked poses.

![EXP-4 RF-Score Pocket-Aware Comparison](../scripts/results_v4/figures/fig6_rfscore_comparison.png)  
**Figure 6.** Comparison of ligand-only, pocket-only, and combined RF models across Murcko scaffold and protein-cluster proxy splits (`EXP-4`).

### 6.6 Generative Modeling and Posterior-Collapse Ablation

Without anti-collapse regularization (`v1_collapsed`), the SELFIES GRU VAE collapsed to KL `0.0100–0.0114` nats (**Figure 7**). Combining free bits (`0.15` nats/dim), KL warmup (`β_max=0.1`), and 50% decoder word dropout (`v3 final`) raised unweighted KL to **`8.1492` nats** and the encoded-vs.-prior token-accuracy gap to **`0.0910`** (modestly above our heuristic `0.05` threshold). However, mitigating collapse **degraded distributional fidelity** (**Table 11**): `v3 final` scored worse on FCD (`13.4986 ± 0.1146`) than both `v1_collapsed` (`10.7208 ± 0.1837`) and the simplified STONED-style baseline (`7.1995 ± 0.0425`), and fell well below real training ligands on QED (`0.4153` vs. `0.4797`), SA (`4.9313` vs. `3.6335`), and Brenk alert-free rate (`19.49%` vs. `56.09%`). Under `E2` charge standardization, VAE FCD worsened further to `16.0480 ± 0.3407` (STONED-style: `8.5711 ± 0.0636`).

| Model (3 seeds, 10k mols/seed) | Raw KL | Gap | Validity | Uniqueness | Scaf. Nov. | QED | SA ↓ | FCD ↓ | Brenk Clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1_collapsed` (SELFIES-LM) | `~0.011` | N/L | `0.9998` | `0.9759` | — | — | — | `10.7208 ± 0.1837` | `25.59%` |
| `v3a_partial` (seed 0 only) | `2.3571` | `0.0283` | `0.9997` | `0.9916` | — | — | — | — | — |
| **`v3 final` (SELFIES VAE)** | **`8.1492`** | **`0.0910`** | **`0.9998`** | **`0.9918`** | **`0.9855`** | **`0.4153`** | **`4.9313`** | **`13.4986 ± 0.1146`** | **`19.49%`** |
| STONED-style baseline | — | — | `0.9883` | `0.9878` | `0.9081` | `0.3887` | `4.9836` | `7.1995 ± 0.0425` | `15.95%` |
| Train subsample *(ref)* | — | — | `1.0000` | `0.6195` | `0.0003` | `0.4797` | `3.6335` | — | `56.09%` |

**Table 11.** SELFIES GRU VAE posterior-collapse ablation and baseline comparison (`scripts/results_v2/generator_v3.json`, `standard_metrics.json`, `v3a_diagnostics.json`). N/L = not logged.

![VAE Posterior Collapse Ablation](../scripts/results_v4/figures/fig7_vae_collapse_ablation.png)  
**Figure 7.** Raw unweighted KL divergence (left) and encoded-$z$ minus prior-$z$ token-accuracy gap (right) across `v1_collapsed`, `v3a_partial`, and `v3 final`. Dashed lines indicate heuristic diagnostic thresholds (`0.5` nats, `0.05` gap).

### 6.7 Docking Validation and Template Audit (`v2` Baseline + `EXP-1`)

Baseline fresh-conformer redocking (`results_v2/redocking.json`, **Table 12**, **Figure 8**) recovered `<2.0 Å` poses for 4/5 local complexes (`1X70`, `1IEP`, `2B8L`, and borderline `1HVR` at `1.9828 Å` with a `46/48` heavy-atom mismatch) and failed `6LU7` (`4.0306 Å`, `49/44` mismatch). In the separate 30-complex scoring-power probe (`results_v2/scoring_power.json`, `24` finished, `6` timeouts), Vina scores correlated weakly and **non-significantly** with experimental $p\text{Aff}$: **Pearson $r = -0.3337$ ($p = 0.1111$), Spearman $\rho = -0.1574$ ($p = 0.4626$)**.

| PDB ID | Target | Vina Score (kcal/mol) | Baseline RMSD (Å) | Crystal / Docked HA | Pass `<2.0 Å` | Audited Note (`EXP-1`) |
| --- | --- | ---: | ---: | :---: | :---: | --- |
| `1X70` | DPP-4 | `−9.106` | `0.4770` | `28 / 28` | Yes | Clean exact match |
| `1IEP` | ABL1 kinase | `−12.460` | `0.8593` | `37 / 37` | Yes | Clean exact match |
| `2B8L` | BACE1 | `−10.860` | `1.1665` | `41 / 41` | Yes | Clean exact match |
| `1HVR` | HIV-1 protease | `−10.770` | `1.9828` | `46 / 48` | Borderline | `EXP-1` re-dock RMSDs **INVALID** (`14/46` parser bug) |
| `6LU7` | SARS-CoV-2 Mpro | `−7.673` | `4.0306` | `49 / 44` | **No** | Verified covalent `LINK SG CYS A 145–C20 PJE C 5` (`1.79 Å`) |

**Table 12.** Baseline local AutoDock Vina v1.2.7 redocking results (`scripts/results_v2/redocking.json`) annotated with direct structural findings from the `EXP-1` audit.

![Baseline AutoDock Vina Redocking](../scripts/results_v4/figures/fig8_docking_redocking_audit.png)  
**Figure 8.** Baseline native-ligand redocking RMSDs (`results_v2/redocking.json`). Bars distinguish exact-match passes (green), borderline atom-mismatch pass (amber), and covalent failure (red).

---

## 7. Discussion

### 7.1 Principal Findings and Their Scientific Meaning

Four empirically grounded conclusions emerge from MOL-X:
1. **Partition choice dominates apparent accuracy:** A `+0.2179` Pearson $r$ gap separates random-row from protein-proxy evaluation (`EXP-7`), confirming prior leakage critiques [3–5] directly inside an undergraduate-scale prototype.
2. **Structural contacts add genuine retrospective signal:** Adding 36 simple heavy-atom pair counts (`EXP-4`) elevated RF correlation substantially over ligand-only Morgan fingerprints (`+0.0662` scaffold, `+0.1477` protein-proxy), reinforcing Ballester & Mitchell [27]. Yet because `EXP-4` uses crystal poses, it does **not** solve prospective virtual screening.
3. **Syntax and novelty do not imply chemical quality:** SELFIES VAE `v3` achieved `99.98%` validity and `98.55%` scaffold novelty while simultaneously worsening FCD (`13.50` vs. `7.20` STONED-style) and leaving `80.5%` of molecules failing Brenk structural alerts.
4. **Software inspection prevents silent misreporting:** Live backend probing caught `/similarity` silently returning `[]` and stale `EGNN` labeling, while `EXP-1` auditing exposed both the `6LU7` covalent bond (`1.79 Å`) and a PDBQT element-parsing bug (`14/46` atom match) that prevented invalid RMSD values from entering this paper.

### 7.2 Comparison with Published Literature

**Table 13** contrasts MOL-X's **task scope** against established methods and benchmarks (we do *not* claim direct performance superiority over external papers evaluated on different datasets and splits).

| Study | Year | Journal / Venue | Primary Problem | Dataset | Key Method | Relevance to MOL-X |
| --- | :---: | --- | --- | --- | --- | --- |
| Liu et al. [1] | 2017 | *Acc. Chem. Res.* | Complex–affinity curation | PDBbind | Curated PL database | Primary data source for MOL-X |
| Su et al. [2] | 2019 | *J. Chem. Inf. Model.* | Scoring/docking benchmark | CASF-2016 | 4-power evaluation | Framework separating pose vs. score |
| Ballester & Mitchell [27] | 2010 | *Bioinformatics* | Structure-based affinity | PDBbind | RF-Score (pair counts) | Basis for `EXP-4` 36-feature baseline |
| Wallach & Heifets [3] | 2018 | *J. Chem. Inf. Model.* | Benchmark memorization | DUD-E / MUV | Bias/leakage audit | Explains MOL-X `E1`/`EXP-7` inflation |
| Volkov et al. [5] | 2022 | *J. Med. Chem.* | Ligand-only bias in DL | PDBbind | Ablations vs. ligand-only | Motivates questioning ligand-only `r=0.57` |
| Nigam et al. [17] | 2021 | *Chem. Sci.* | Fast SELFIES exploration | GuacaMol | STONED algorithm | Basis for simplified mutation baseline |
| Polykovskiy et al. [22] | 2020 | *Front. Pharmacol.* | Generative benchmarking | MOSES | FCD, SNN, IntDiv, alerts | Metric suite revealing VAE fidelity gap |
| **MOL-X (this study)** | 2026 | Manuscript draft | **Diagnostic pipeline audit** | PDBbind v2020R1 | End-to-end audit + negative results | Separates demo UI, splits, crystal pose, parser bugs |

**Table 13.** Scope comparison between MOL-X and foundational computational drug-discovery literature.

---

## 8. Limitations

**Table 14** consolidates all known methodological, chemical, software, and validation limitations.

| Category | Specific Limitation | Severity | Mitigation / Status |
| --- | --- | :---: | --- |
| Pose dependence | `EXP-4` uses experimental co-crystal coordinates | **High** | Framed strictly as retrospective scoring, not prospective VS |
| Split proxy | Protein split uses 3-mer Jaccard $\ge 0.15$ (127–160 SMILES overlap) | **High** | Clearly labeled proxy; upgrade to `mmseqs2`/`cd-hit` needed |
| Split seeds | `EXP-7` uses only 3 split seeds (`42, 43, 44`) | Moderate | Treat `± SD` as descriptive sensitivity |
| Docking parser | `EXP-1` PDBQT slice `line[77:]` matched only `14/46` `1HVR` atoms | **High** | `EXP-1` re-docked RMSDs strictly excluded |
| Covalent control | `6LU7` has covalent `LINK` (`1.79 Å`, 49 HA vs. 44 docked) | Moderate | Disqualified as non-covalent control |
| Assay scope | $\text{IC}_{50}$ probe is rank-only; $K_d$/$K_i$ heterogeneity persists | Moderate | Never pooled; Spearman $\rho$ emphasized |
| Chemical curation | 60.0% charged train ligands; 962 acyclic rows only in train | Moderate | Evaluated via `E2` & `EXP-2A` |
| Generative quality | Small CPU VAE: worse FCD (`13.50`), low Brenk (`19.49%`), no GraphGA/REINVENT | **High** | Disclosed openly; no SOTA claim |
| Software bugs | Live `/similarity` returns `[]`; UI uses 30-SMILES demo generator | Moderate | Explicitly documented in Sec. 3.2 |
| Validation | Zero wet-lab, cellular, animal, or prospective experimental testing | **Fatal for clinical claims** | Zero therapeutic claims made |

**Table 14.** Comprehensive limitations register for the MOL-X study.

---

## 9. Future Work

1. **Fix `EXP-1` PDBQT atom-type parsing** (`line.split()[-1]` with proper AutoDock type-to-element mapping) and recompute `1HVR` symmetry-aware RMSD without discarding unmatched atoms.
2. **Prospective-pose `EXP-4` evaluation:** Recompute the 36 RF-Score contact counts on *AutoDock Vina docked poses* rather than crystal coordinates to quantify the true prospective scoring drop.
3. **Alignment-based protein splitting:** Install `mmseqs2` or `cd-hit` (via WSL/conda) to construct a true 30% sequence-identity split with zero ligand overlap.
4. **Generative baselines & ablations:** Add `2×2` controlled VAE ablations (free bits $\times$ word dropout) and compare against SMILES-LSTM, GraphGA [18], and REINVENT [19].
5. **Web-app repair:** Fix `similarity_engine.py` RDKit binary serialization, replace stale `EGNN` text on `/diffusion-stages`, and fix `DataParadigmPage.tsx:578` local-folder upload handling.

---

## 10. Conclusion

MOL-X demonstrates that rigorous auditing matters more than headline metrics in computational drug-discovery prototypes. On PDBbind v2020R1, random data splitting inflated ligand-only affinity correlation by $+0.2179$ over a protein-cluster proxy; charge standardization altered 75.14% of SMILES while shifting paired RMSE by only $-0.0041$; adding 36 crystal-complex contact counts improved retrospective RF correlation substantially (`0.5669 → 0.6331` scaffold, `0.4358 → 0.5835` protein-proxy) without validating prospective screening; mitigating posterior collapse in a SELFIES GRU VAE failed to beat a simple STONED-style mutation baseline on FCD (`13.50` vs. `7.20`); and local AutoDock Vina scoring correlated weakly and non-significantly with experimental affinity ($r=-0.3337, p=0.1111, n=24$). Together with the live backend audit and `EXP-1` template/parser findings, these frozen artifacts provide an honest, reproducible diagnostic baseline for subsequent protein-aware, docked-pose, and experimentally grounded research.

---

## 11. Data and Code Availability

All scripts, frozen experimental JSON/CSV outputs (`scripts/results_v2/`, `scripts/results_v3/`, `scripts/results_v4/`), and generated figures (`scripts/results_v4/figures/`) are maintained at https://github.com/reyashwanthreddy343-byte/MOL-X under the MIT License. PDBbind v2020R1 raw structures are **not** redistributed due to upstream licensing; users must obtain PDBbind v2020R1 directly and run `scripts/preprocess_pdbbind_v2.py`. AutoDock Vina v1.2.7 (`tools/vina/vina.exe`) is distributed unmodified under Apache-2.0.

---

## 12. Author Contributions (CRediT)

- **Mandadi Yeshwanth Reddy:** Software, Methodology, Data curation, Formal analysis, Writing – original draft.
- **Madichetty Manoj Srivathsal:** Resources, Validation, Investigation, Writing – review and editing.
- *[Confirm Prof. Balarama Murthy's official designation and whether credit belongs in Author list or Acknowledgments.]*

---

## 13. Funding, Acknowledgements, and Conflicts of Interest

**Funding:** *[No external funding confirmed — author confirmation required.]*  
**Acknowledgements:** We thank **Penda Rakshita Yadhav**, **Laksh Kumar**, and **Narepalem Preethi** for their support, and **Prof. Balarama Murthy** *[designation TBD]* for academic supervision.  
**Conflicts of Interest:** *[Authors to confirm "The authors declare no competing interests."]*

---

## 14. References

1. Liu Z, Su M, Han L, Liu J, Yang Q, Li Y, Wang R-X. Forging the basis for developing protein–ligand interaction scoring functions. *Acc. Chem. Res.* 2017;50(2):302–309. DOI: `10.1021/acs.accounts.6b00491`.
2. Su M, Yang Q, Du Y, Feng G, Liu Z-H, Li Y, Wang R-X. Comparative assessment of scoring functions: The CASF-2016 update. *J. Chem. Inf. Model.* 2019;59(2):895–913. DOI: `10.1021/acs.jcim.8b00545`.
3. Wallach I, Heifets A. Most ligand-based classification benchmarks reward memorization rather than generalization. *J. Chem. Inf. Model.* 2018;58(5):916–932. DOI: `10.1021/acs.jcim.7b00403`.
4. Sieg J, Flachsenberg F, Rarey M. In need of bias control: Evaluating chemical data for machine learning in structure-based virtual screening. *J. Chem. Inf. Model.* 2019;59(3):947–961. DOI: `10.1021/acs.jcim.8b00712`.
5. Volkov M, Turk J-A, Drizard N, et al. On the frustration to predict binding affinities from protein–ligand structures with deep neural networks. *J. Med. Chem.* 2022;65(11):7946–7958. DOI: `10.1021/acs.jmedchem.2c00487`.
6. Wu Z, Ramsundar B, Feinberg EN, et al. MoleculeNet: a benchmark for molecular machine learning. *Chem. Sci.* 2018;9(2):513–530. DOI: `10.1039/c7sc02664a`.
7. Huang K, Fu T, Gao W, et al. Therapeutics Data Commons: Machine learning datasets and tasks for drug discovery and development. *NeurIPS Datasets & Benchmarks*. 2021. DOI: `10.48550/arXiv.2102.09548`.
8. Bemis GW, Murcko MA. The properties of known drugs. 1. Molecular frameworks. *J. Med. Chem.* 1996;39(15):2887–2893. DOI: `10.1021/jm9602928`.
9. Krenn M, Häse F, Nigam A, Friederich P, Aspuru-Guzik A. Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation. *Mach. Learn.: Sci. Technol.* 2020;1(4):045024. DOI: `10.1088/2632-2153/aba947`.
10. Gómez-Bombarelli R, Wei JN, Duvenaud D, et al. Automatic chemical design using a data-driven continuous representation of molecules. *ACS Cent. Sci.* 2018;4(2):268–276. DOI: `10.1021/acscentsci.7b00572`.
11. Kingma DP, Welling M. Auto-encoding variational Bayes. *ICLR*. 2014. DOI: `10.48550/arXiv.1312.6114`.
12. Bowman SR, Vilnis L, Vinyals O, Dai AM, Jozefowicz R, Bengio S. Generating sentences from a continuous space. *CoNLL*. 2016:10–21. ACL Anthology `K16-1002`.
13. Kingma DP, Salimans T, Jozefowicz R, Chen X, Sutskever I, Welling M. Improved variational inference with inverse autoregressive flow. *NeurIPS*. 2016;29:4743–4751.
14. Fu H, Li C, Liu X, Gao J, Celikyilmaz A, Carin L. Cyclical annealing schedule: A simple approach to mitigating KL vanishing. *NAACL-HLT*. 2019:240–250. ACL Anthology `N19-1021`.
15. Lucas J, Tucker G, Grosse RB, Norouzi M. Don't blame the ELBO! A linear VAE perspective on posterior collapse. *NeurIPS*. 2019;32:9403–9413.
16. Razavi A, van den Oord A, Poole B, Vinyals O. Preventing posterior collapse with δ-VAEs. *ICLR*. 2019. DOI: `10.48550/arXiv.1901.03416`.
17. Nigam A, Pollice R, Krenn M, dos Passos Gomes G, Aspuru-Guzik A. Beyond generative models: STONED algorithm for molecules using SELFIES. *Chem. Sci.* 2021;12(20):7079–7090. DOI: `10.1039/d1sc00231g`.
18. Jensen JH. A graph-based genetic algorithm and generative model/Monte Carlo tree search for the exploration of chemical space. *Chem. Sci.* 2019;10(12):3567–3572. DOI: `10.1039/c8sc05372c`.
19. Olivecrona M, Blaschke T, Engkvist O, Chen H. Molecular de-novo design through deep reinforcement learning. *J. Cheminform.* 2017;9:48. DOI: `10.1186/s13321-017-0235-x`.
20. Jin W, Barzilay R, Jaakkola T. Junction tree variational autoencoder for molecular graph generation. *ICML (PMLR)*. 2018;80:2323–2332.
21. Brown N, Fiscato M, Segler MHS, Vaucher AC. GuacaMol: Benchmarking models for de novo molecular design. *J. Chem. Inf. Model.* 2019;59(3):1096–1108. DOI: `10.1021/acs.jcim.8b00839`.
22. Polykovskiy D, Zhebrak A, Sanchez-Lengeling B, et al. Molecular Sets (MOSES): A benchmarking platform for molecular generation models. *Front. Pharmacol.* 2020;11:565644. DOI: `10.3389/fphar.2020.565644`.
23. Preuer K, Renz P, Unterthiner T, Hochreiter S, Klambauer G. Fréchet ChemNet Distance: A metric for generative models for molecules in drug discovery. *J. Chem. Inf. Model.* 2018;58(9):1736–1741. DOI: `10.1021/acs.jcim.8b00234`.
24. Bickerton GR, Paolini GV, Besnard J, Muresan S, Hopkins AL. Quantifying the chemical beauty of drugs. *Nat. Chem.* 2012;4(2):90–98. DOI: `10.1038/nchem.1243`.
25. Ertl P, Schuffenhauer A. Estimation of synthetic accessibility score of drug-like molecules based on molecular complexity and fragment contributions. *J. Cheminform.* 2009;1:8. DOI: `10.1186/1758-2946-1-8`.
26. Lipinski CA, Lombardo F, Dominy BW, Feeney PJ. Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings. *Adv. Drug Deliv. Rev.* 2001;46(1–3):3–26. DOI: `10.1016/S0169-409X(00)00129-0` *[verify Elsevier DOI formatting prior to submission]*.
27. Ballester PJ, Mitchell JBO. A machine learning approach to predicting protein–ligand binding affinity with applications to molecular docking. *Bioinformatics*. 2010;26(9):1169–1175. DOI: `10.1093/bioinformatics/btq112`.
27b. Veber DF, Johnson SR, Cheng HY, Smith BR, Ward KW, Kopple KD. Molecular properties that influence the oral bioavailability of drug candidates. *J. Med. Chem.* 2002;45(12):2615–2623. DOI: `10.1021/jm020017n`.
27c. Landrum G, et al. *RDKit: Open-source cheminformatics* (v2026.3.1). https://www.rdkit.org.
27d. Baell JB, Holloway GA. New substructure filters for removal of pan assay interference compounds (PAINS). *J. Med. Chem.* 2010;53(7):2719–2740. DOI: `10.1021/jm901137j`.
27e. Brenk R, Schipani A, James D, et al. Lessons learnt from assembling screening libraries for drug discovery for neglected diseases. *ChemMedChem*. 2008;3(3):435–444. DOI: `10.1002/cmdc.200700139`.
28. Rogers D, Hahn M. Extended-Connectivity Fingerprints. *J. Chem. Inf. Model.* 2010;50(5):742–754. DOI: `10.1021/ci100050t`.
29. Weininger D. SMILES, a chemical language and information system. 1. Introduction to methodology and encoding rules. *J. Chem. Inf. Comput. Sci.* 1988;28(1):31–36. DOI: `10.1021/ci00057a005`.
30. Trott O, Olson AJ. AutoDock Vina: Improving the speed and accuracy of docking. *J. Comput. Chem.* 2010;31(2):455–461. DOI: `10.1002/jcc.21334`.
31. Eberhardt J, Santos-Martins D, Tillack AF, Forli S. AutoDock Vina 1.2.0: New docking methods, expanded force field, and Python bindings. *J. Chem. Inf. Model.* 2021;61(8):3891–3898. DOI: `10.1021/acs.jcim.1c00203`.
32. Cheng Y-C, Prusoff WH. Relationship between the inhibition constant ($K_i$) and the concentration of inhibitor which causes 50 per cent inhibition ($I_{50}$) of an enzymatic reaction. *Biochem. Pharmacol.* 1973;22(23):3099–3108. DOI: `10.1016/0006-2952(73)90196-2`.
32b. Forli Lab. *Meeko: preparation of small molecules for AutoDock (v0.8.0)*. https://github.com/forlilab/meeko.

---

## Supplementary Information Plan

- **Table S1:** Per-seed predictions and metrics for `scorer.json`, `e1_multisplit.json`, and `rfscore_baseline.json`.
- **Table S2:** Full dropped-entry log (`dropped_entries.csv`, 3,212 rows) with exact drop reasons.
- **Table S3:** List of 24 `pAff > 12.0` outlier complexes (`21` train / `1` val / `2` test).
- **Table S4:** Complete `E2` standardization charge-distribution histograms before/after `MolStandardize`.
- **Table S5:** Per-complex AutoDock Vina scoring-power results (`24` finished, `6` timeouts with PDB IDs).
- **Figure S1:** `EXP-2A` residual distribution histograms; **Figure S2:** Learning curve (`learning_curve.json`); **Figure S3:** 20-pair latent interpolation examples (`interpolation_v3.json`).

---

## Claim–Evidence Matrix

| Manuscript Claim | Supporting Code / Result | Verification | Limitation | Permitted Wording |
| --- | --- | --- | --- | --- |
| Main UI uses 30-SMILES demo generator | `backend/app/utils/generator.py` + `DataParadigmPage.tsx` | Verified live | Not benchmarked VAE | "Demo-only lookup-pool generator" |
| `/similarity` returns `[]` | Live `TestClient` probe | Verified live | RDKit 2026.3.1 binary bug | "Silent failure on current RDKit" |
| Zero overlap on Murcko scaffold split | `processed_v2/split_report.json` | Verified | `962` acyclic rows in `train` | "Zero SMILES/non-empty scaffold overlap" |
| RF beats MLP on scaffold split | `results_v2/scorer.json` (`0.5669` vs `0.5218`) | Verified | Ligand-only; 0 pocket features | "Ligand-only RF outperformed MLP" |
| Random split inflates $r$ by `+0.2179` | `results_v4/e1_multisplit.json` | Verified | 3 split seeds; 3-mer proxy | "Inflated correlation vs. proxy split" |
| `EXP-4` beats ligand-only RF | `results_v4/rfscore_baseline.json` | Verified | Uses crystal ligand poses | "Retrospective crystal-complex scoring" |
| VAE `v3` mitigated collapse | `results_v2/generator_v3.json` | Verified | Heuristic thresholds; FCD worse | "Met heuristic collapse criteria" |
| `6LU7` is covalently bound | `6LU7.pdb` `LINK` (`1.79 Å`) | Verified | Disqualifies non-covalent dock | "Covalent `CYS145–PJE5` link" |
| `EXP-1` `1HVR` RMSDs | `exp1_template_audit.py` | **INVALID** | `14/46` atom parser bug | **Exclude from manuscript** |

---

## Hostile Peer-Review Simulation Summary

1. **Major — Retrospective crystal-complex scoring (`EXP-4`):** A reviewer will immediately reject any framing implying prospective virtual screening. *Correction:* Explicitly evaluate on *docked* poses before submission or keep framing strictly retrospective.
2. **Major — Proxy protein split (`E1`/`EXP-7`):** 3-mer Jaccard $\ge 0.15$ leaves 127–160 overlapping SMILES. *Correction:* Replace with `mmseqs2`/`cd-hit` 30% sequence identity split.
3. **Major — Generative baselines absent:** No GraphGA, REINVENT, or SMILES-LSTM baseline was executed. *Correction:* Avoid any SOTA claim; add SMILES-LSTM if pursuing a generative-modeling journal venue.
4. **Moderate — Citation numbering style:** Temporary `27b/c/d/e` and `32b` suffixes must be renumbered sequentially `[1]–[37]` at journal-formatting time.
5. **Minor — `EXP-1` parser bug:** Properly withheld; fix before finalizing the docking section.
6. **Minor — Reference [26] Elsevier DOI:** Confirm `10.1016/S0169-409X(00)00129-0` directly on publisher page before upload.

---

## Author and Faculty Review Checklist

- [ ] Confirm **Prof. Balarama Murthy's** official designation and placement (author vs. acknowledgment).
- [ ] Confirm **Funding**, **Conflicts of Interest**, and **Ethics** statements (no human/animal subjects).
- [ ] Approve sequential renumbering of References `27b–27e` and `32b` to `[1]–[37]` and verify Lipinski DOI `[26]`.
- [ ] Decide whether to fix `exp1_template_audit.py`'s PDBQT parser and re-run `1HVR` RMSD (~2 min) prior to submission.
- [ ] Decide whether to run optional `EXP-4` on *docked* poses (prospective-screening check) or `mmseqs2` 30% sequence-identity split before selecting a Q2 target journal.
- [ ] Review and approve all 8 figures in `scripts/results_v4/figures/`.
- [ ] Fix live web-app bugs (`similarity_engine.py`, `DataParadigmPage.tsx:578`, stale `EGNN` text on `/diffusion-stages`) before any public demo release.
