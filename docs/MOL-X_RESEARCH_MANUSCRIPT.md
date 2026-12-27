# MOL-X: A Diagnostic Benchmarking and Scientific Audit of Molecular Representation, Binding-Affinity Prediction, Generative Modeling, and Structure-Based Evaluation on PDBbind v2020R1

---

## 1. Title Page

**Title:** MOL-X: A Diagnostic Benchmarking and Scientific Audit of Molecular Representation, Binding-Affinity Prediction, Generative Modeling, and Structure-Based Evaluation on PDBbind v2020R1  
**Short Title:** MOL-X Diagnostic Benchmark on PDBbind v2020R1  
**Article Type:** Original Research / Benchmark & Scientific Audit (Pre-Submission Draft for Faculty Review)  
**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X  
**License:** MIT  
**Date:** 2026-12-27  

---

## 2. Author Information

1. **Mandadi Yeshwanth Reddy**¹\* — *Corresponding Author* (`[confirm corresponding email address]`, `[ORCID: none provided]`)
2. **Madichetty Manoj Srivathsal**¹ (`[ORCID: none provided]`)

¹ Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India.  
**Academic Supervisor:** Prof. Balarama Murthy (`[official designation and authorship vs. acknowledgment status pending confirmation]`).  
\* Correspondence to: Mandadi Yeshwanth Reddy, Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India.

---

## 3. Abstract

**Background:** Small open-source computational drug-discovery prototypes increasingly integrate molecular representation, machine-learning (ML) affinity scoring, *de novo* generation, and molecular docking behind interactive web interfaces. Such pipelines are prone to silent methodological failures: optimistic correlation estimates from random data splitting, posterior collapse in sequence variational autoencoders (VAEs), mixing of non-interchangeable affinity endpoints ($K_d$, $K_i$, and $\text{IC}_{50}$), unstandardized ligand protonation states, heuristic proxies conflated with physics-based scores, and disconnected demonstration software.

**Objective:** We examine how dataset partitioning, molecular standardization, molecular representation, generative-model regularization, and structure-based evaluation govern the apparent reliability of computational drug-discovery workflows by auditing **MOL-X**, a CPU-reproducible research platform, and explicitly separating its web demonstration layer from its benchmarked research pipeline.

**Methods:** From PDBbind v2020R1 (`INDEX_general_PL.2020R1.lst`, 19,037 entries), we curated 9,960 exact-operator (`=`) $K_d$/$K_i$ protein–ligand complexes and isolated 5,865 $\text{IC}_{50}$ records. We evaluated: (i) ligand-only Random Forest (RF) and multilayer perceptron (MLP) regressors on 2,048-bit Morgan fingerprints across random-row, Bemis–Murcko scaffold, and protein-cluster proxy splits (3-mer Jaccard $\ge 0.15$; seeds 42–44); (ii) paired charge/tautomer standardization on $n=835$ shared test complexes, outlier sensitivity ($p\text{Aff}>12$, $n=24$), and zero-overlap external $\text{IC}_{50}$ rank transfer ($n=4,621$); (iii) a retrospective crystal-complex RF-Score-style model incorporating 36 heavy-atom element-pair counts ($\le 12\text{ Å}$); (iv) a SELFIES token-level GRU VAE (`latent_dim=64`, 3 seeds, 10,000 samples/seed) with posterior-collapse ablations against a simplified STONED-style mutation baseline; and (v) local AutoDock Vina v1.2.7 redocking, a 30-complex scoring-power probe, and a docking template audit (`1HVR`, `6LU7`).

**Results:** On the fixed Murcko scaffold split (7,971/997/992; zero SMILES and scaffold overlap), ligand-only RF achieved Pearson $r = 0.5669 \pm 0.0034$ ($\rho = 0.5596 \pm 0.0034$, $\text{RMSE} = 1.5407 \pm 0.0041$, $\text{MAE} = 1.2248 \pm 0.0027$), outperforming the ligand-only MLP ($r = 0.5218 \pm 0.0077$, $\text{RMSE} = 1.5930 \pm 0.0174$) and train-mean baseline ($\text{RMSE} = 1.8659$). Across three split seeds, random-row splitting inflated RF correlation by $+0.2179 \pm 0.0384$ relative to the protein-cluster proxy ($0.6977 \pm 0.0179$ vs. $0.4798 \pm 0.0533$). Charge standardization altered 75.14% of SMILES (non-zero formal charges: $6,041 \to 140$) and modestly reduced correlation on $n=835$ shared complexes ($\Delta r = -0.0166$, paired Wilcoxon $p = 0.04455$; $\Delta\text{RMSE} = -0.0041$). Removing 24 extreme outliers ($p\text{Aff}>12$) shifted RMSE by $<0.01$ units. Frozen $K_d$/$K_i$ RF transferred rank to zero-overlap $\text{IC}_{50}$ complexes at $\rho = 0.4333 \pm 0.0034$ ($r = 0.4713 \pm 0.0035$). Adding 36 crystal-complex contact counts improved RF over ligand-only scoring on both scaffold ($r = 0.5669 \to 0.6331 \pm 0.0014$, $\text{RMSE} = 1.4340$) and protein-proxy splits ($r = 0.4358 \to 0.5835 \pm 0.0039$, $\text{RMSE} = 1.5045$), though these models require experimental co-crystal coordinates and do not represent prospective virtual screening. In generation, posterior-collapse mitigations raised unweighted KL divergence from $0.0106$ to $8.1492$ nats and the encoded-vs.-prior token-accuracy gap to $0.0910$, yielding high validity ($0.9998$) and scaffold novelty ($0.9855$) but worse Fréchet ChemNet Distance ($13.4986 \pm 0.1146$ vs. $7.1995 \pm 0.0425$ for STONED-style), lower QED ($0.4153$ vs. $0.4797$ train), higher SA ($4.9313$ vs. $3.6335$ train), and lower Brenk pass rate ($19.49\%$ vs. $56.09\%$ train). Baseline Vina redocking recovered $<2.0\text{ Å}$ poses for 4/5 complexes, but Vina scores correlated weakly and non-significantly with experimental $p\text{Aff}$ ($r = -0.3337, p = 0.1111, n = 24$). Template auditing confirmed `6LU7` is covalently bound (`LINK SG CYS A 145 – C20 PJE C 5`, $1.79\text{ Å}$, 49 heavy atoms) and revealed an `EXP-1` PDBQT parser bug (`14/46` atoms matched) invalidating its re-docked `1HVR` RMSDs. Live backend inspection further identified an empty-response bug in `/similarity` and stale `EGNN` labeling in `/diffusion-stages`.

**Conclusions:** MOL-X is neither a clinically validated drug-discovery engine nor a state-of-the-art molecular generator. Its defensible contribution is an integrated, reproducible diagnostic benchmark and software audit illustrating how evaluation protocols, oracle pose assumptions, posterior collapse, parser defects, and demo-vs.-research separation shape reported performance in computational drug discovery.

---

## 4. Keywords

PDBbind v2020R1; Bemis–Murcko scaffold split; data leakage; RF-Score; binding-affinity prediction; SELFIES variational autoencoder; posterior collapse; AutoDock Vina; covalent ligand; reproducibility audit

---

## 5. List of Abbreviations

| Abbreviation | Full Term |
| --- | --- |
| ADMET | Absorption, Distribution, Metabolism, Excretion, and Toxicity |
| API | Application Programming Interface |
| CASF | Comparative Assessment of Scoring Functions |
| CI | Confidence Interval |
| CPU | Central Processing Unit |
| ECFP4 | Extended-Connectivity Fingerprint (diameter 4, radius 2) |
| ELBO | Evidence Lower Bound |
| FCD | Fréchet ChemNet Distance |
| FP | Fingerprint |
| GRU | Gated Recurrent Unit |
| HA | Heavy Atom(s) |
| HBA / HBD | Hydrogen-Bond Acceptor / Donor |
| $\text{IC}_{50}$ | Half-Maximal Inhibitory Concentration |
| IntDiv | Internal Chemical Diversity |
| $K_a$ / $K_d$ / $K_i$ | Association / Dissociation / Inhibition Constant |
| KL | Kullback–Leibler (Divergence) |
| MAE | Mean Absolute Error |
| ML | Machine Learning |
| MLP | Multilayer Perceptron |
| MW | Molecular Weight |
| PAINS | Pan-Assay Interference Compounds |
| $p\text{Aff}$ | Negative Base-10 Logarithm of Molar Binding Affinity |
| PDB / PDBQT | Protein Data Bank Format / AutoDock Partial-Charge & Atom-Type Format |
| QED | Quantitative Estimate of Drug-Likeness |
| RF | Random Forest |
| RMSE | Root-Mean-Square Error |
| RMSD | Root-Mean-Square Deviation |
| Ro5 | Lipinski's Rule of Five |
| SA | Synthetic Accessibility |
| SAR | Structure–Activity Relationship |
| SD | Standard Deviation |
| SDF | Structure-Data File |
| SELFIES | Self-Referencing Embedded Strings |
| SMILES | Simplified Molecular Input Line Entry System |
| SNN | Similarity to Nearest Neighbor |
| TPSA | Topological Polar Surface Area |
| VAE | Variational Autoencoder |
| VS | Virtual Screening |

---

## 6. Introduction

### 6.1 Computational Drug Discovery and Small-Molecule Research

Discovering a clinically effective small-molecule medicine requires identifying a disease-relevant biological target, finding ligands that modulate it selectively, optimizing potency alongside absorption, distribution, metabolism, excretion, and toxicity (ADMET) properties, and proving efficacy and safety in preclinical and clinical trials. Computational drug discovery uses cheminformatics, machine learning (ML), generative modeling, and structure-based docking to analyze chemical libraries, formulate testable hypotheses, and model structure–activity relationships (SAR) prior to costly laboratory synthesis [1, 2]. Small molecules—organic compounds typically below 500–700 Da—remain central because they can cross biological membranes and occupy recessed binding sites inside enzymes, receptors, or viral proteases.

### 6.2 Protein–Ligand Recognition and Binding Affinity

Biological modulation arises through molecular recognition between a small-molecule ligand and a protein binding pocket, governed by shape complementarity, hydrogen bonding, electrostatic attraction, hydrophobic packing, and van der Waals forces [1]. To quantify interaction strength, experimentalists measure equilibrium dissociation constants ($K_d$), inhibition constants ($K_i$), or assay-specific half-maximal inhibitory concentrations ($\text{IC}_{50}$), commonly transformed onto a logarithmic $p\text{Aff}$ scale. Curated repositories such as PDBbind associate three-dimensional (3D) crystal structures of protein–ligand complexes with experimental binding measurements, enabling supervised ML and scoring-function benchmarks [1, 2].

### 6.3 Machine Learning, Molecular Representation, and Generative Modeling

Computational models operate on numerical encodings of chemical structure rather than physical molecules. Linear string notations such as SMILES [3] and SELFIES [4], circular substructural hashes such as Morgan/Extended-Connectivity Fingerprints (ECFP4) [5], and geometric contact counts such as RF-Score [6] capture fundamentally different levels of information. Building on these encodings, ensemble regressors (e.g., Random Forest [RF]) and neural networks (e.g., multilayer perceptrons [MLPs]) predict affinity, while variational autoencoders (VAEs) [7, 8] and evolutionary algorithms such as STONED [9] generate novel molecular strings. However, autoregressive sequence VAEs frequently suffer from posterior collapse, where the decoder ignores the latent vector [10–14], and valence-guaranteed grammars such as SELFIES make it dangerously easy to mistake syntactic validity for chemical quality [15–17].

### 6.4 Molecular Docking, Reproducibility, and Evaluation Challenges

Structure-based docking programs such as AutoDock Vina [18, 19] search for sterically and energetically plausible 3D binding poses using empirical scoring functions. As formalized by the CASF-2016 benchmark [2], pose recovery (**docking power**), affinity correlation (**scoring power**), ligand ordering (**ranking power**), and hit enrichment (**screening power**) are distinct evaluation tasks. Meanwhile, peer-reviewed audits of molecular ML reveal recurring validity threats: random-split data leakage [20–22], dataset and ligand-only memorization bias [23], inconsistent chemical standardization, endpoint mixing across $K_d$/$K_i$/$\text{IC}_{50}$, and unverified software implementations.

### 6.5 Research Gap, Questions, and Contributions

Large community benchmarks—MoleculeNet [22], Therapeutics Data Commons (TDC) [24], GuacaMol [15], MOSES [16], and CASF-2016 [2]—rigorously standardize isolated tasks. By contrast, small academic platforms combining web interfaces, affinity scoring, molecular generation, and docking seldom publish integrated, audit-grade evaluations disclosing both negative findings and software-layer defects.

This paper investigates one central research question: **How do dataset partitioning, molecular standardization, molecular representation, generative-model regularization, and structure-based evaluation influence the apparent reliability of computational drug-discovery workflows?** Using the MOL-X repository, we operationalize six sub-questions:

- **RQ1 (Software Separation):** Which features of the MOL-X web application execute scientific models versus demonstration pools, heuristics, or broken/unconnected routes?
- **RQ2 (Split Leakage):** How much do random-row, Bemis–Murcko scaffold, and protein-cluster proxy splits alter ligand-only affinity correlations across multiple seeds?
- **RQ3 (Curation Sensitivity):** How strongly do formal-charge/tautomer standardization, extreme outliers ($p\text{Aff}>12$), and cross-endpoint transfer ($K_d$/$K_i \to \text{IC}_{50}$) affect predictions?
- **RQ4 (Structural Signal):** How much does adding 36 heavy-atom protein–ligand contact counts ($\le 12\text{ Å}$) improve retrospective scoring over ligand-only RF, and what oracle-pose assumption limits its interpretation?
- **RQ5 (Generative Reliability):** Do posterior-collapse mitigations restore latent-space usage in a SELFIES GRU VAE, and do they improve downstream molecular quality and distributional fidelity?
- **RQ6 (Docking Validity):** Do local AutoDock Vina redocking, scoring-power probes, and template audits validate docking-based affinity ranking?

Our defensible contributions are strictly diagnostic: (1) a live-tested two-layer software audit distinguishing demo code from research scripts; (2) a frozen, zero-overlap Murcko scaffold curation of PDBbind v2020R1 with multi-seed split, standardization, outlier, and $\text{IC}_{50}$ transfer analyses; (3) a 100%-coverage retrospective crystal-complex RF-Score baseline; and (4) transparent reporting of negative results, covalent ligand controls, and a PDBQT parser bug that prevented invalid RMSDs from entering the literature.

---

## 7. Scientific Background and Theoretical Foundations

This section builds the chemistry, biology, binding-affinity, machine-learning, and docking concepts **from scratch**, so a reader with a computer-science or general engineering background can understand every term used in MOL-X before reading the methods and results. **Table 1** provides a quick-reference glossary.

### 7.1 What Is a Molecule, an Atom, and a Chemical Bond?

Everything physical—water, medicine, and the human body—is made of **chemical elements**, whose smallest building blocks are **atoms**. An atom has a central nucleus (**protons**, positively charged, and **neutrons**, uncharged) surrounded by negatively charged **electrons**. The number of protons (**atomic number**, $Z$) identifies the element: carbon ($Z=6$), nitrogen ($Z=7$), oxygen ($Z=8$), and hydrogen ($Z=1$) form the core of almost all small-molecule medicines. The outermost electrons (**valence electrons**) determine how atoms attach to one another.

A **molecule** is a stable group of two or more atoms held together by **chemical bonds**. Inside a molecule, atoms are joined by strong **covalent bonds**, where neighboring atoms share pairs of electrons (typical length ~1.2–1.5 Å). Common organic molecules are drawn as networks of atoms and bonds—for example, **aspirin** has the chemical formula $\text{C}_9\text{H}_8\text{O}_4$, meaning 9 carbon, 8 hydrogen, and 4 oxygen atoms connected in a specific ring-and-chain layout, with a **molecular weight (MW)** (the sum of its atomic masses) of 180.16 Da. Small recurring sub-patterns inside a molecule are called **functional groups** (such as an acidic $-\text{COOH}$ group, an amide $-\text{CONH}-$, or a flat aromatic ring); they control how a molecule dissolves, reacts, and sticks to a protein.

Molecules with the same atomic formula can still be different **isomers** if their atoms are connected differently. **Stereoisomers** share the exact same bond connections but differ in 3D orientation—like a left hand and right hand (**chiral centers**, labeled $R/S$) or opposite sides of a rigid double bond ($E/Z$). Moreover, in water, **pH** (acidity/basicity) and a functional group's **$\text{p}K_a$** can cause a molecule to gain a proton (**protonation**, giving a positive **formal charge**) or lose one (**deprotonation**, giving a negative charge). **Tautomers** are rapidly switching forms of the same molecule where a proton and a double bond trade places (e.g., keto vs. enol). **Salts** pair a charged drug molecule with a counter-ion (such as $\text{Na}^+$ or $\text{Cl}^-$).

*Why this matters in MOL-X:* Many crystal structures in PDBbind carry charged functional groups or counter-ions inherited from laboratory crystallization buffers—**4,779 of 7,971 (60.0%)** original training ligands in MOL-X are formally charged. Charge neutralization and tautomer standardization (`EXP-2A`) test whether those representation changes alter model predictions.

### 7.2 What Is a Protein, a Binding Pocket, and a Ligand?

A **protein** is a large biological molecule that acts as a machine inside cells: it breaks down nutrients, sends signals, copies genetic material, or builds structure. Proteins are built from long chains of 20 standard **amino acids** linked end-to-end by **peptide bonds**. Every amino acid shares a backbone plus a distinct side chain ($R$ group) that can be oily (hydrophobic), water-loving (polar), positively charged, negatively charged, or aromatic.

A protein folds into four hierarchical levels: **primary structure** (the linear amino-acid sequence), **secondary structure** (local coils called $\alpha$-helices and flat ribbons called $\beta$-sheets), **tertiary structure** (the full 3D folded shape of one chain), and **quaternary structure** (multiple chains assembled together). Folding creates recessed crevices on the protein surface called **binding pockets** (or **active sites**). When a disease is driven by an overactive or malfunctioning protein, that protein becomes a **biological target** (or **receptor**).

A **ligand** is any smaller molecule that attaches to a target protein. Notice the careful progression of terms: a **small molecule** is any low-weight organic compound; a **ligand** binds a target in a lab or computer model; a **drug candidate** enters formal optimization and safety testing; an **approved drug** has passed regulatory clinical review; and a **validated therapeutic** is proven to help patients. **MOL-X studies computational ligands—not approved drugs or validated therapeutics.**

Molecules stick inside protein pockets mainly through weak, reversible **non-covalent interactions** (typically ~1.2–3.5+ Å):
- **Hydrogen bonds:** directional attraction between a polar donor ($\text{D–H}$) and an electronegative acceptor ($\text{A}$).
- **Electrostatic (ionic) interactions:** attraction between opposite positive and negative charges.
- **Hydrophobic packing:** oily ligand regions tucking away from water against oily pocket walls.
- **van der Waals interactions:** gentle short-range attraction between close surfaces paired with strong repulsion if atoms collide.

In specialized cases, a ligand forms a **covalent bond** directly with a reactive pocket residue (for example, SARS-CoV-2 main protease `6LU7`, where a cysteine sulfur bonds chemically to the inhibitor at 1.79 Å), or coordinates a catalytic metal ion. Because protein–ligand binding happens in 3D inside a watery, flexible cell, a flat 2D molecule string with **zero protein information** cannot mechanically see whether a ligand fits a specific pocket [23].

### 7.3 What Does "Binding" and a "Binding Score" Actually Mean?

When a protein $P$ and a ligand $L$ meet in solution, they reversibly form a **protein–ligand complex** $PL$:

$$P + L \rightleftharpoons PL, \qquad K_a = \frac{[PL]}{[P][L]}, \qquad K_d = \frac{[P][L]}{[PL]} = \frac{1}{K_a} \tag{1}$$

The **association constant** $K_a$ measures how strongly complex formation is favored, and its reciprocal—the **dissociation constant** $K_d$—is the ligand concentration at which half of the target sites are occupied. **Lower $K_d$ means tighter (stronger) binding:** a ligand with $K_d = 1\text{ nM}$ binds 1,000 times more tightly than one with $K_d = 1\ \mu\text{M}$. Under constant temperature $T$ and standard-state concentration $C^\circ = 1\text{ M}$, $K_d$ links to the standard **Gibbs free energy of binding** $\Delta G^\circ$ via:

$$\Delta G^\circ = RT \ln\!\left(\frac{K_d}{C^\circ}\right) \tag{2}$$

where $R = 1.987 \times 10^{-3}\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}$. A **more negative** $\Delta G^\circ$ indicates more favorable (tighter) binding.

Because raw molar affinities span over 12 orders of magnitude, computational studies convert molar concentration into a negative base-10 logarithm called **$p\text{Aff}$**:

$$pK_d = -\log_{10}(K_d\ [\text{M}]), \qquad pK_i = -\log_{10}(K_i\ [\text{M}]), \qquad p\text{IC}_{50} = -\log_{10}(\text{IC}_{50}\ [\text{M}]) \tag{3}$$

To read $p\text{Aff}$ intuitively: $1\text{ mM} = 10^{-3}\text{ M} \to p\text{Aff} = 3$ (weak); $1\ \mu\text{M} = 10^{-6}\text{ M} \to p\text{Aff} = 6$ (moderate); $1\text{ nM} = 10^{-9}\text{ M} \to p\text{Aff} = 9$ (strong); and $1\text{ pM} = 10^{-12}\text{ M} \to p\text{Aff} = 12$ (very strong). **Every 1-unit change in $p\text{Aff}$ equals a 10-fold change in binding strength.** Therefore, a prediction error of $\text{RMSE} = 1.5407\ p\text{Aff}$ units means a root-mean-square fold error of $10^{1.5407} \approx 34.7\times$—useful to keep in mind before calling a model "accurate."

Three experimental affinity terms appear in PDBbind and must **never** be treated as identical:
- **$K_d$:** direct equilibrium dissociation constant (physical binding strength).
- **$K_i$:** intrinsic inhibition constant measuring how tightly a molecule blocks an enzyme at equilibrium.
- **$\text{IC}_{50}$:** the concentration needed to cut a measured assay signal by 50%. It depends on the experimental setup; under classic competitive inhibition, the **Cheng–Prusoff equation** [25] relates it to $K_i$:

$$K_i = \frac{\text{IC}_{50}}{1 + \frac{[S]}{K_m}} \tag{4}$$

where $[S]$ is substrate concentration and $K_m$ is the Michaelis constant. Because $[S]$ and $K_m$ differ across laboratories, **MOL-X keeps $K_d$/$K_i$ (`9,960` rows) strictly separate from $\text{IC}_{50}$ (`5,865` rows).**

Finally, distinguish an **experimental affinity** (measured in a wet lab) from a **bonding/docking score** (like an AutoDock Vina score in $\text{kcal/mol}$, e.g., $-10.8\text{ kcal/mol}$). A docking score is a fast mathematical *estimate* assuming a rigid protein and simplified water effects. **More negative docking scores suggest more favorable predicted fits, but they are not true measured $\Delta G^\circ$ values or guarantees of strong binding.**

### 7.4 How Do Computers Read a Molecule?

Computers cannot look at chemical drawings directly; they translate molecules into structured text or numbers:
- **Molecular graph:** atoms become **nodes** and bonds become **edges** ($G=(V,E)$).
- **SMILES** [3]: a compact text line written by walking around the graph (for example, aspirin is `CC(=O)Oc1ccccc1C(=O)O`). **Canonical SMILES** picks one unique spelling per molecule so duplicates can be detected; **isomeric SMILES** keeps 3D stereochemistry tags.
- **SELFIES** [4]: a specially designed text grammar where virtually *any* sequence of valid tokens decodes into a chemically valid graph obeying valence rules.
- **Bemis–Murcko scaffold** [26]: strips off flexible side chains and keeps only the molecule's core ring skeleton and connecting linkers—allowing MOL-X to test whether models generalize to *new molecular cores*.
- **Morgan fingerprint (ECFP4)** [5]: converts a molecule into a fixed list of `2,048` yes/no bits (`0` or `1`). Looking outward `2` bond steps from every heavy atom, local chemical neighborhoods are hashed into bit positions so standard ML algorithms can read them.
- **Tanimoto similarity:** compares two binary fingerprints $\mathbf{a}$ and $\mathbf{b}$ on a scale from `0` (no shared features) to `1` (identical fingerprint):

$$T(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\|\mathbf{a}\|_1 + \|\mathbf{b}\|_1 - \mathbf{a}^\top \mathbf{b}} \in [0, 1] \tag{5}$$

- **Chemical standardization:** using RDKit [35], pipelines keep the largest fragment (removing salts), neutralize common formal charges (`Uncharger`), and pick one canonical tautomer so identical molecules share one consistent representation.

### 7.5 What Are the Three Tasks in MOL-X, and What Do Model Scores Mean?

A common mistake in computational drug discovery is confusing three completely different problems:
1. **Affinity prediction (`RF`, `MLP`, `EXP-4`):** *Input:* a molecule (and in `EXP-4`, crystal pocket contact counts). *Output:* a predicted $p\text{Aff}$ number. *What it means:* how strongly this model estimates the ligand binds under patterns seen in training. It does **not** prove the molecule works in a cell.
2. **Molecular generation (`SELFIES GRU VAE`, `STONED-style`):** *Input:* random noise sampled from a learned latent space (or mutated training tokens). *Output:* new SMILES strings. *What it means:* the model produced new text strings following learned patterns. It does **not** mean those molecules are easy to synthesize, non-toxic, or active.
3. **Molecular docking (`AutoDock Vina`):** *Input:* a 3D protein pocket (**PDBQT** format prepared with **Meeko** [31]) and a flexible 3D ligand conformer inside a **search box**. *Output:* predicted 3D **poses** and empirical docking scores (kcal/mol). *What it means:* where the ligand might physically fit. Following CASF-2016 [2], recovering a known pose (**docking power**, measured by heavy-atom **RMSD** $< 2.0\text{ Å}$) is completely separate from ranking experimental affinities (**scoring power**), ordering ligands on one target (**ranking power**), or finding true binders in a large library (**screening power**).

Key **machine-learning and generative terms** used in MOL-X:
- **Random Forest (RF):** an ensemble of many decision trees that average their predictions—strong, stable, and resistant to unscaled binary fingerprint inputs.
- **Multilayer Perceptron (MLP):** a neural network of stacked layers with nonlinear activations that learns patterns from numerical inputs.
- **Training / Validation / Test sets:** *train* teaches the model; *validation* picks settings (hyperparameters) without peeking at the exam; *test* measures final performance on unseen data.
- **GRU (Gated Recurrent Unit):** a sequential neural network that reads or writes molecular tokens one step at a time, remembering earlier tokens.
- **Variational Autoencoder (VAE)** [7, 8]: an **encoder** compresses a molecule into a compact cloud of numbers (**latent space**, here 64 dimensions) described by a mean and spread (**posterior**), and a **decoder** rebuilds the molecule from a point sampled from that cloud. It balances reconstruction accuracy against a **KL divergence** penalty that keeps the latent space close to a smooth bell-curve **prior** $\mathcal{N}(\mathbf{0}, \mathbf{I})$:

$$\mathcal{L}(\theta, \phi; \mathbf{s}) = \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{s})}[\log p_\theta(\mathbf{s}\mid\mathbf{z})] - \beta \, D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{s}) \,\|\, p(\mathbf{z})\right) \tag{7}$$

- **Posterior collapse:** a classic failure in sequence VAEs where KL drops near `0`—meaning the decoder cheats by ignoring the latent code $\mathbf{z}$ and predicting the next token solely from previous tokens [10–14]. MOL-X tests three remedies: **KL warmup** (slowly increasing $\beta$) [10, 12], **free bits** (guaranteeing a minimum KL budget per latent dimension) [11], and **word dropout** (randomly hiding previous decoder tokens during training so it *must* look at $\mathbf{z}$) [10].

### 7.6 A Practical Guide to Every Metric Used in This Study

- **Pearson $r$ (`-1` to `+1`):** measures straight-line correlation between predicted and true $p\text{Aff}$. Higher is better, but $r$ alone can hide constant offset errors.
- **Spearman $\rho$ (`-1` to `+1`):** measures whether two lists rank molecules in the same order, ignoring exact spacing.
- **RMSE and MAE ($p\text{Aff}$ units):** average prediction error magnitude (RMSE penalizes big mistakes more heavily). **Lower is better.**

$$r = \frac{\sum_i (y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum_i (y_i - \bar{y})^2 \sum_i (\hat{y}_i - \bar{\hat{y}})^2}}, \qquad \text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}, \qquad \text{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i| \tag{6}$$

- **Standard deviation (SD) & Bootstrap 95% CI:** show spread across seeds or resampled test sets; they measure uncertainty within the available data, not proof of generalization to completely new targets.
- **Wilcoxon signed-rank test & $p$-value:** checks paired error differences without assuming a bell curve. A small $p$-value only signals incompatibility with a "no difference" hypothesis—**not** that the difference is large or practically important.
- **Validity / Uniqueness / Novelty:** fraction of generated strings that parse as valid molecules / distinct canonical SMILES / molecules absent from the training set. **SELFIES gives ~100% validity automatically, so validity alone does not prove quality.**
- **IntDiv (Internal Diversity) & SNN:** IntDiv measures how different generated molecules are from *each other*; **SNN** (similarity to nearest neighbor) [16] measures how similar they are to the closest real training molecule.
- **FCD (Fréchet ChemNet Distance)** [17]: compares the overall distribution of generated molecules against real molecules using a pretrained neural representation. **Lower FCD means closer match to real chemistry.**
- **QED / SA / Lipinski / Veber / PAINS / Brenk:** **QED** (0–1, higher = more drug-like) [27]; **SA** (1–10, lower = easier to synthesize) [28]; **Lipinski's Rule of Five** [36] (MW $\le 500$, $\log P \le 5$, HBD $\le 5$, HBA $\le 10$); **PAINS** [29] (flags assay-interfering motifs); and **Brenk** [30] (flags reactive, unstable, or toxic chemical alerts).

### 7.7 Why Data Splits Matter (What "Data Leakage" Means)

*Analogy:* Testing a machine-learning model on a **random split** is like giving a student a practice sheet containing almost the exact same exam questions with only one number changed. A high score reflects **memorization**, not true understanding [20–23].
- **Random-row split:** mixes nearly identical molecules and identical proteins across train and test—inflating reported accuracy.
- **Bemis–Murcko scaffold split:** puts entire ring skeletons in either train *or* test—testing generalization to **new chemical cores**.
- **Protein-based split:** puts related target proteins together—testing generalization to **new biological targets**.

### 7.8 From Computational Prediction to Real-World Experimental Validation

Even the strongest computer benchmark only produces **testable hypotheses**. It cannot prove that a molecule can be synthesized in a flask, dissolves in blood, avoids toxicity, binds its target in a living cell, or treats disease. Those claims require sequential laboratory experiments (synthesis, binding assays, enzyme kinetics, X-ray crystallography, cellular toxicity, and clinical trials). Throughout this paper, **computational screening** and **experimental validation** remain strictly separate.

| Term | Plain From-Scratch Meaning | Role in MOL-X |
| --- | --- | --- |
| Atom / Element | Smallest unit of matter; proton count ($Z$) sets element | Building block of every ligand and protein |
| Covalent / Non-covalent bond | Shared-electron strong link vs. weak reversible attraction | Holds molecules together / mediates binding |
| Molecule / Small molecule | Bonded group of atoms / low-MW organic compound | Candidate studied across scoring & generation |
| Functional group / Charge | Reactive sub-pattern / net $+$ or $-$ electrical state | Affected by pH/$\text{p}K_a$; standardized in `EXP-2A` |
| Protein / Binding pocket | Folded amino-acid chain / crevice where a ligand sits | Prepared PDBQT in docking; 12 Å source in `EXP-4` |
| Ligand vs. Drug | Binding molecule vs. clinically approved therapeutic | MOL-X studies ligands, **not** approved drugs |
| $K_d$, $K_i$, $\text{IC}_{50}$ | Equilibrium dissociation, inhibition, and 50%-effect conc. | $K_d$/$K_i$ main cohort; $\text{IC}_{50}$ isolated separately |
| $p\text{Aff}$ / Bonding score | $-\log_{10}(\text{M})$ (1 unit = 10×) / empirical docking est. | True label vs. approximate Vina score |
| SMILES / SELFIES | Text spelling of graph / valence-guaranteed grammar | Input strings for dataset, VAE & STONED-style |
| Morgan FP (ECFP4) | 2,048-bit yes/no circular neighborhood fingerprint | Input vector for RF, MLP & Tanimoto SNN |
| Bemis–Murcko scaffold | Core ring skeleton without side chains | Leak-free grouping for scaffold splits |
| Posterior collapse | VAE ignores latent code $\mathbf{z}$ ($D_{\mathrm{KL}}\approx 0$) | Diagnosed across `v1_collapsed → v3a → v3 final` |
| FCD / Brenk / PAINS | Distribution distance / reactive & interference alerts | Reveal quality gaps missed by validity |
| Redocking / RMSD | Refitting native ligand / heavy-atom distance error (Å) | Docking power check ($\neq$ scoring power) |
| Oracle crystal pose | Known X-ray 3D ligand coordinates | Used in `EXP-4` (retrospective, NOT prospective VS) |

**Table 1.** Plain-language glossary of core chemistry, biology, binding-affinity, machine-learning, generative, and docking terms used in MOL-X.

---

## 8. MOL-X Architecture and Software Implementation

A central finding of this audit is that MOL-X consists of **two distinct software layers** (**Figure 1**). Conflating them would severely misrepresent the project.

### 8.1 Layer A: Interactive Web Application (Demo Software)

The frontend (`frontend/src/App.tsx`, React + Vite) exposes seven navigation pages: `Dashboard`, `Generate` (`DataParadigmPage.tsx`), `Projects`, `Datasets`, `Research`, `Hybrid Lab`, and `About MOL-X`, communicating with FastAPI (`backend/app/main.py` v3.0). Direct static tracing of all `fetch()` calls across `frontend/src/` plus live `fastapi.testclient.TestClient` execution on CPU established:

- The primary `Generate` page invokes `/upload-dataset-demo` $\to$ `/train-model` $\to$ `/generate-data` $\to$ `/evaluate`, training a **5-feature tabular MLP (`MolecularVAE`, 47,429 parameters)** mapped to a **30-SMILES hardcoded `SCAFFOLD_POOL`** (`backend/app/utils/generator.py`). **It does NOT execute the benchmarked SELFIES GRU VAE.**
- **No frontend page invokes `/generate`, `/batch-generate`, `/upload`, or `/targets`.** Consequently, `backend/app/utils/vina_bridge.py` is bypassed in the primary user workflow.
- **`DataParadigmPage.tsx:578`** invokes `POST /upload-dataset-demo` even when a user selects a local folder via the directory picker.
- **`GET /similarity/{aspirin}`** returned HTTP `200` with **`"matches": []`** because a `try/except: continue` block in `similarity_engine.py` silently swallowed an RDKit `2026.3.1` binary-deserialization failure.
- **`GET /diffusion-stages/{aspirin_b64}`** returned stale text (`"Denoising: EGNN reconstructing molecular structure"`) and a truncated, chemically invalid SMILES string (`"CC(=O)Oc1c"`).
- **`GET /admet/{aspirin}`** executes rule-based RDKit BOILED-Egg descriptor heuristics (not ML-validated toxicity models).
- **`backend/app/models.py` (`PocketConditionedNet`)** builds mock disease-hashed 8-dimensional pocket vectors for demo simulation.

### 8.2 Layer B: Benchmarked Research Pipeline (`scripts/`)

All scientific evidence originates from standalone Python scripts under `scripts/` writing immutable outputs to three versioned directories:
- **`scripts/results_v2/`** — Immutable baseline: PDBbind v2020R1 scaffold curation (`processed_v2/`), ligand-only RF & MLP (`scorer.json`), SELFIES GRU VAE (`v1_collapsed/`, `v3a_partial/`, `generator_v3.json`, `standard_metrics.json`), AutoDock Vina redocking (`redocking.json`), and scoring power (`scoring_power.json`).
- **`scripts/results_v3/`** — Additive experiments: `E1` three-way split comparison (`split_comparison.json`) and `E2` charge/tautomer standardization (`standardized/`).
- **`scripts/results_v4/`** — Targeted audit & structural batch: `EXP-1` docking template audit (`template_audit.json`, parser defect identified), `EXP-2` sensitivity suite (`sensitivity_suite.json`), `EXP-4` RF-Score baseline (`rfscore_baseline.json`), and `EXP-7` multi-split-seed robustness (`e1_multisplit.json`).

Note that the affinity, generation, and docking branches represent **parallel diagnostic investigations** sharing the curated PDBbind cohort rather than a single end-to-end deployed drug-design chain.

![MOL-X Two-Layer Architecture](../scripts/results_v4/figures/fig1_molx_architecture.png)  
**Figure 1.** Two-layer MOL-X architecture verified from source-code inspection and live FastAPI `TestClient` execution. Layer A depicts the React/FastAPI demonstration software (explicitly marking the 30-SMILES lookup generator and broken/unwired routes); Layer B depicts the independent benchmarked research branches under `scripts/`.

---

## 9. Materials and Methods

### 9.1 Dataset Curation and Preprocessing (`PDBbind v2020R1`)

`scripts/preprocess_pdbbind_v2.py` parsed `backend/app/data/pdbbind/index/INDEX_general_PL.2020R1.lst` (19,037 data lines) [1]. Entries were retained only if they carried an exact equality operator (`=`), lacked `"covalent"` or `"incomplete ligand structure"` annotations, matched a local `general-set/*/` complex folder, and parsed/sanitized cleanly in RDKit (`removeHs=True`). Exact unit conversion (`mM`: $10^{-3}$, `uM`: $10^{-6}$, `nM`: $10^{-9}$, `pM`: $10^{-12}$, `fM`: $10^{-15}$) computed $p\text{Aff} = -\log_{10}(M)$ with zero heuristic proxy columns. $K_d$/$K_i$ rows formed the **main cohort (`9,960`)**; $\text{IC}_{50}$ entries were stored separately in `ic50_data.csv` (**`5,865`**). **Table 2** summarizes the curation funnel.

| Curation Stage / Cohort | Rows | Detail / Note |
| --- | ---: | --- |
| Raw `INDEX_general_PL.2020R1.lst` entries | 19,037 | Initial PDBbind v2020R1 index |
| Dropped: non-exact operators | −270 | `<`: `149`; `~`: `114`; `<=`: `7` |
| Dropped: comment quality filters | −749 | `"covalent"`: `637`; `"incomplete ligand"`: `112` |
| Dropped: missing local complex directory | −2,190 | Absent from `general-set/*/` |
| Dropped: RDKit parse/sanitize failure | −3 | Invalid SDF structures |
| Isolated $\text{IC}_{50}$ cohort (`ic50_data.csv`) | 5,865 | `5,432` unique SMILES; `3,929` scaffolds |
| **Main exact $K_d$/$K_i$ cohort** | **9,960** | `train=7,971` / `val=997` / `test=992` |
| Generator SMILES pool (`5–60` heavy atoms) | 11,454 | `train=9,288` / `val=1,013` / `test=1,153` |

**Table 2.** PDBbind v2020R1 curation funnel reproduced from `backend/app/data/processed_v2/split_report.json`.

### 9.2 Molecular Standardization (`E2`) and Representations

`scripts/preprocess_v3_standardized.py` applied RDKit `MolStandardize` (largest-fragment selection, `Uncharger`, canonical tautomerization) to all `9,960` main-cohort ligands (`0` failures), removed newly formed within-split duplicates, and resolved cross-split collisions by moving conflicting rows into `train`. This changed **`7,484/9,960` (75.14%)** SMILES strings and reduced non-zero formal-charge counts from **`6,041`** (range $-13$ to $+10$) to **`140`** (range $-2$ to $+2$), shifting split sizes to `8,533 / 481 / 835` (`835/992` original test `pdb_id` records retained). **Table 3** compares all executed molecular and structural representations.

| Representation | Dimensionality | Encodes | Omits | Used In |
| --- | --- | --- | --- | --- |
| Canonical SMILES | Variable ASCII | 2D graph, bond order, charge | 3D pose, pocket | Preprocessing, deduplication |
| SELFIES tokens | Variable sequence | Valence-valid molecular graph | 3D pose, affinity | GRU VAE (`v1/v3`), STONED-style |
| Morgan FP (ECFP4) | $\{0,1\}^{2048}$ ($r=2$) | Circular 2D substructures | 3D geometry, pocket | RF, MLP, Tanimoto SNN |
| RF-Score pair counts | $\mathbb{Z}_{\ge 0}^{36}$ | Heavy-atom counts $\le 12\text{ Å}$ | Bond angles, water, entropy | `EXP-4` retrospective scoring |

**Table 3.** Molecular and complex representations implemented in MOL-X research scripts.

### 9.3 Models, Hyperparameters, and Runtime Environment

**Table 4** documents all executed research models; **Table 5** records the execution environment. Crucially, the MLP inside `scripts/train_scorer_v2.py` received an **8-dimensional zero-filled pocket tensor** alongside the 2,048-bit Morgan fingerprint and is therefore strictly a **ligand-only** MLP. In `EXP-4` (`scripts/results_v4/exp4_rfscore_baseline.py`), 36 heavy-atom pair counts (`{C,N,O,F,P,S,Cl,Br,I}` ligand $\times$ `{C,N,O,S}` protein, Euclidean `cdist <= 12.0 Å`) were extracted from local `*_protein.pdb` (`ATOM` records) and `*_ligand.sdf` (experimental 3D co-crystal coordinates, `removeHs=True`), yielding **`9,960/9,960` valid complexes (`0` failures)**.

| Model | Script | Input Features | Hyperparameters | Seeds | Role |
| --- | --- | --- | --- | --- | --- |
| Train-mean baseline | `train_scorer_v2.py` | Constant (`6.1853`) | None | 1 | Null baseline |
| Ligand-only RF | `train_scorer_v2.py`, `exp4`, `exp7` | 2,048 Morgan FP | `n_est=200, max_depth=None, min_leaf=2, max_feat='sqrt'` | 5 (`0–4`) | Primary 2D scorer |
| Ligand-only MLP | `train_scorer_v2.py` | 8 zeros + 2,048 FP | `hidden=512, dropout=0.4, lr=5e-4, wd=1e-3` | 5 (`0–4`) | Neural 2D baseline |
| Pocket-only RF | `exp4_rfscore_baseline.py` | 36 pair counts | Same fixed `RF_PARAMS` | 5 (`0–4`) | Structural-only control |
| Combined RF | `exp4_rfscore_baseline.py` | 2,048 FP + 36 pairs | Same fixed `RF_PARAMS` | 5 (`0–4`) | Crystal-complex RF-Score |
| SELFIES GRU VAE `v1` | `train_vae_v2.py` | SELFIES tokens | `latent=64, ep=15, β_max=0.05, warmup=8` | 3 (`0–2`) | Collapsed ablation |
| SELFIES GRU VAE `v3a` | `train_vae_v3.py` | SELFIES tokens | `latent=64, ep=30, β_max=0.5, fb=0.05, wd=0.30` | 1 (`0`) | Partial ablation |
| SELFIES GRU VAE `v3` | `train_vae_v3.py` | SELFIES tokens | `latent=64, ep=30, β_max=0.1, fb=0.15, wd=0.50` | 3 (`0–2`) | Main generative run |
| STONED-style baseline | `train_vae_v3.py` | Train SELFIES | Random token mutation (simplified) | 3 (`0–2`) | Non-neural baseline |

**Table 4.** Executed research models and hyperparameter configurations.

| Component | Version / Specification |
| --- | --- |
| Operating System | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python | `3.14.3` (CPU execution; no GPU assumed) |
| Deep Learning / ML | `torch 2.10.0+cpu`, `scikit-learn 1.8.0`, `scipy 1.17.1` |
| Cheminformatics / Data | `rdkit 2026.3.1`, `selfies 2.2.0`, `fcd_torch 1.0.7`, `numpy 2.4.6`, `pandas 3.0.3` |
| Docking / Prep | AutoDock Vina `1.2.7` (`tools/vina/vina.exe`, Apache-2.0), `meeko 0.8.0` |
| Visualization | `matplotlib 3.11.2` (300 DPI PNG) |

**Table 5.** Verified computational software and hardware environment.

### 9.4 Partitioning, Docking, and Statistical Analysis

Three split strategies were evaluated: **random row** (~80/10/10), **Bemis–Murcko scaffold** (seed 42 fixed `processed_v2/`: `7,971/997/992`, `962` acyclic rows kept in `train`, automated assertions proving **`0` SMILES and `0` scaffold overlap**), and **protein-cluster proxy** (longest-chain `SEQRES`, greedy clustering by **3-mer Jaccard $\ge 0.15$**, `2,278–2,279` clusters — explicitly *not* alignment-based 30% sequence identity). Receptor preparation (`scripts/prepare_receptors.py`) prepared five local PDBQTs (`1HVR`, `1IEP`, `1X70`, `2B8L`, `6LU7`; `1J3I`, `2NSD`, and `7LI3` explicitly raise `receptor_not_prepared`). Redocking used fresh RDKit ETKDGv3 conformers, exhaustiveness 8, and element-aware Hungarian RMSD. Statistical reporting uses SD across seeds, 1,000-resample test bootstrap 95% CIs (`EXP-4`), and paired Wilcoxon signed-rank tests on molecule-level $|e|$ (`EXP-2A`, `EXP-4`).

---

## 10. Experimental Design

**Table 6** summarizes each executed experiment, its hypothesis, baseline/control, and artifact path.

| ID | Experiment | Hypothesis | Control / Baseline | Evaluation Metric(s) | Output JSON |
| --- | --- | --- | --- | --- | --- |
| `v2-S` | Ligand-only scaffold baseline | Morgan FP models beat constant mean | Train-mean (`6.1853`) | $r, \rho$, RMSE, MAE (5 seeds) | `results_v2/scorer.json` |
| `E1` | Split comparison (seed 42) | Random split inflates $r$ vs. stricter splits | Random, Murcko, 3-mer proxy | RF + MLP (5 model seeds) | `results_v3/split_comparison.json` |
| `EXP-7` | Multi-seed split robustness | Leakage gap persists across seeds | Split seeds `42, 43, 44` | Per-seed $r, \rho$, RMSE, overlap | `results_v4/e1_multisplit.json` |
| `EXP-2A` | Paired standardization | Neutralization shifts paired predictions | Orig vs. Std (`n=835` shared) | Paired Wilcoxon on $|e|$ | `results_v4/sensitivity_suite.json` |
| `EXP-2B` | Outlier sensitivity | `pAff>12` (`n=24`) distorts RMSE | Full vs. excluded (`2×2`) | RMSE, MAE, $r, \rho$ | `results_v4/sensitivity_suite.json` |
| `EXP-2C` | $\text{IC}_{50}$ external rank probe | Frozen $K_d$/$K_i$ RF transfers rank | Zero-overlap `n=4,621` $\text{IC}_{50}$ | Spearman $\rho$ (primary) | `results_v4/sensitivity_suite.json` |
| `EXP-4` | Crystal-complex RF-Score | 36 contact counts improve over 2D FP | Ligand-only & Pocket-only RF | $r, \rho$, RMSE, CI, Wilcoxon | `results_v4/rfscore_baseline.json` |
| `v2-G` | SELFIES VAE & collapse | Regularization mitigates collapse | `v1`, `v3a`, STONED-style, train | KL, gap, FCD, QED, SA, Brenk | `results_v2/generator_v3.json` |
| `v2-D` | Vina redocking & scoring power | Native poses $<2\text{ Å}$ & score tracks $p\text{Aff}$ | 5 native / 30 test complexes | RMSD; $r, \rho, p$ | `results_v2/redocking.json` |
| `EXP-1` | Docking template audit | Diagnose `1HVR`/`6LU7` mismatches | SDF vs. PDB vs. PDBQT | Atom counts, `LINK`, Vina | `results_v4/template_audit.json` |

**Table 6.** Experimental design matrix across MOL-X research branches.

![Computational Drug-Discovery Workflow](../scripts/results_v4/figures/fig2_domain_workflow.png)  
**Figure 2.** Domain workflow showing which computational stages are implemented and audited in MOL-X (green/amber) versus unperformed wet-lab and clinical stages (red).

![Molecular Representation Example](../scripts/results_v4/figures/fig3_molecular_representation.png)  
**Figure 3.** Real RDKit-generated structure of aspirin ($\text{C}_9\text{H}_8\text{O}_4$) alongside its canonical SMILES, SELFIES encoding, graph counts, and Morgan fingerprint summary.

---

## 11. Results

### 11.1 Dataset Characteristics and Ligand-Only Affinity Baseline

In `processed_v2/train.csv` (`7,971` rows: `4,565` $K_d$, `3,406` $K_i$, mean $p\text{Aff}=6.1853$, range $0.3979\text{–}15.2218$), **`4,779` (60.0%)** ligands carried non-zero formal charge, **`962`** rows were acyclic (empty scaffold, all kept in `train`), and **`1,758`** duplicate SMILES occurred across distinct protein targets. On the fixed Murcko scaffold test set (`n=992`), ligand-only RF outperformed both the train-mean baseline and the ligand-only MLP (**Table 7**).

| Model (`results_v2/scorer.json`, `test = 992`) | Pearson $r$ | Spearman $\rho$ | RMSE ($p\text{Aff}$) | MAE ($p\text{Aff}$) |
| --- | ---: | ---: | ---: | ---: |
| Train-mean baseline (`6.1853`) | N/A | N/A | `1.8659` | `1.5088` |
| **Random Forest** (5 seeds `0–4`) | **`0.5669 ± 0.0034`** | **`0.5596 ± 0.0034`** | **`1.5407 ± 0.0041`** | **`1.2248 ± 0.0027`** |
| Ligand-only MLP (8 zeros + 2048 FP, 5 seeds) | `0.5218 ± 0.0077` | `0.4968 ± 0.0096` | `1.5930 ± 0.0174` | `1.2610 ± 0.0108` |

**Table 7.** Fixed Murcko scaffold-split ligand-only affinity baselines (`scripts/results_v2/scorer.json`).

### 11.2 Split-Sensitivity and Multi-Seed Robustness (`E1` and `EXP-7`)

Random-row splitting inflated apparent correlation relative to structurally stricter splits (**Table 8**, **Figure 4**). In `EXP-7` (`seeds 42, 43, 44`), the mean random-minus-protein-proxy inflation was **`+0.2179 ± 0.0384`** in Pearson $r$.

| Split Strategy (`EXP-7`, `seeds 42/43/44`) | Per-Seed $r$ | Mean ± SD $r$ | Mean ± SD $\rho$ | Mean ± SD RMSE | SMILES / Scaffold Overlap |
| --- | --- | ---: | ---: | ---: | --- |
| Random row | `0.7051 / 0.6772 / 0.7107` | `0.6977 ± 0.0179` | `0.6895 ± 0.0152` | `1.4278 ± 0.0051` | `232,237,251` / `314,306,312` |
| Murcko scaffold | `0.7123 / 0.5883 / 0.6252` | `0.6419 ± 0.0637` | `0.6491 ± 0.0608` | `1.5737 ± 0.0528` | **`0,0,0` / `0,0,0`** |
| Protein-cluster proxy | `0.4723 / 0.4306 / 0.5365` | `0.4798 ± 0.0533` | `0.4909 ± 0.0578` | `1.6343 ± 0.0582` | `127,160,147` / `136,162,159` |

**Table 8.** Multi-split-seed RF robustness (`scripts/results_v4/e1_multisplit.json`). **Discrepancy disclosure:** `EXP-7` seed-42 scaffold $r=0.7123$ differs from fixed `E1`/`v2` ($0.5669$) because `assign_groups_80_10_10` placed the shuffled 962-row acyclic block into `train` (`8,589/995` vs. `7,971/992`). We do not claim exact reproduction of the fixed split.

![EXP-7 Multi-Split Seed Comparison](../scripts/results_v4/figures/fig4_split_comparison.png)  
**Figure 4.** Test Pearson $r$ across random-row, Murcko scaffold, and protein-cluster proxy splits (`EXP-7`, seeds 42–44). Black points denote individual split seeds; orange diamond marks the fixed `v2/E1` scaffold RF ($0.5669$).

### 11.3 Standardization, Outlier, and $\text{IC}_{50}$ Sensitivity (`EXP-2`)

**Tables 9–11** and **Figure 5** present the complete `EXP-2` suite (`scripts/results_v4/sensitivity_suite.json`). On the exact `n=835` shared test records (`EXP-2A`), standardization modestly lowered correlation ($\Delta r = -0.0166$) while barely shifting absolute error ($\Delta\text{RMSE}=-0.0041$, paired Wilcoxon $W=160,510.0, p=0.04455$).

| Condition (`EXP-2A`, shared `n = 835`) | Pearson $r$ | Spearman $\rho$ | RMSE ($p\text{Aff}$) | MAE ($p\text{Aff}$) |
| --- | ---: | ---: | ---: | ---: |
| Original SMILES (`6,041` charged) | `0.5651 ± 0.0040` | `0.5585 ± 0.0047` | `1.5552 ± 0.0047` | `1.2374 ± 0.0041` |
| Standardized SMILES (`140` charged) | `0.5485 ± 0.0060` | `0.5404 ± 0.0083` | `1.5511 ± 0.0069` | `1.2236 ± 0.0061` |
| $\Delta$ (Standardized $-$ Original) | `−0.0166` | `−0.0181` | `−0.0041` | `−0.0138` |

**Table 9.** Paired standardization sensitivity (`EXP-2A`). Caveat: training size shifted from `7,971` to `8,533` after standardization deduplication and conflict resolution.

![EXP-2A Paired Standardization Sensitivity](../scripts/results_v4/figures/fig5_standardization_sensitivity.png)  
**Figure 5.** Paired comparison of original vs. RDKit-standardized SMILES on $n=835$ shared test complexes (`EXP-2A`, 5 RF seeds).

| `EXP-2B` Configuration (`pAff > 12`: `21/1/2 = 24`) | Pearson $r$ | Spearman $\rho$ | RMSE ($p\text{Aff}$) | MAE ($p\text{Aff}$) |
| --- | ---: | ---: | ---: | ---: |
| Full train / Full test | `0.5669 ± 0.0034` | `0.5596 ± 0.0034` | `1.5407 ± 0.0041` | `1.2248 ± 0.0027` |
| Full train / No-outlier test | `0.5627 ± 0.0031` | `0.5584 ± 0.0034` | `1.5310 ± 0.0038` | `1.2204 ± 0.0027` |
| No-outlier train / Full test | `0.5680 ± 0.0011` | `0.5623 ± 0.0026` | `1.5448 ± 0.0016` | `1.2248 ± 0.0015` |
| No-outlier train / No-outlier test | `0.5645 ± 0.0012` | `0.5609 ± 0.0025` | `1.5324 ± 0.0015` | `1.2184 ± 0.0014` |

**Table 10.** Exact four-cell outlier sensitivity matrix (`pAff > 12.0`, `scripts/results_v4/sensitivity_suite.json`). All RMSE shifts are $<0.01\ p\text{Aff}$ units.

| `EXP-2C` External $\text{IC}_{50}$ Rank Probe | Value | Note |
| --- | ---: | --- |
| Total $\text{IC}_{50}$ rows / Excluded (overlap) / Evaluated | `5,865 / 1,244 / 4,621` | `0` SMILES & `0` non-empty scaffold overlap vs. train |
| Spearman $\rho$ *(primary rank metric)* | **`0.4333 ± 0.0034`** | Frozen $K_d$/$K_i$ RF (never retrained on $\text{IC}_{50}$) |
| Pearson $r$ / RMSE / MAE | `0.4713 ± 0.0035` / `1.3575 ± 0.0028` / `1.0953 ± 0.0023` | Do **not** treat $\text{IC}_{50}$ as equivalent to $K_d$/$K_i$ |

**Table 11.** Zero-overlap external $\text{IC}_{50}$ rank-transfer probe (`scripts/results_v4/sensitivity_suite.json`).

### 11.4 Retrospective Pocket-Aware Scoring (`EXP-4`)

**Table 12** and **Figure 6** report `EXP-4` across `9,960/9,960` valid complexes. On the Murcko scaffold split, `ligand_only_rf` reproduced `results_v2/scorer.json` exactly (`0.5669 / 1.5407`). Adding 36 crystal-complex contact counts produced statistically robust improvements on both partitions.

| Split (`EXP-4`, 5 RF seeds) | Model | Pearson $r$ | 95% Bootstrap CI ($r$) | Spearman $\rho$ | RMSE | MAE |
| --- | --- | ---: | :---: | ---: | ---: | ---: |
| Scaffold (`7,971 / 992`) | Ligand-only RF | `0.5669 ± 0.0034` | `[0.5254, 0.6124]` | `0.5596 ± 0.0034` | `1.5407 ± 0.0041` | `1.2248 ± 0.0027` |
| Scaffold (`7,971 / 992`) | Pocket-only RF | `0.5999 ± 0.0026` | `[0.5603, 0.6422]` | `0.5803 ± 0.0026` | `1.4644 ± 0.0037` | `1.1597 ± 0.0028` |
| Scaffold (`7,971 / 992`) | **Combined RF** | **`0.6331 ± 0.0014`** | **`[0.5954, 0.6725]`** | **`0.6161 ± 0.0024`** | **`1.4340 ± 0.0021`** | **`1.1390 ± 0.0025`** |
| Protein proxy (`7,968 / 929`) | Ligand-only RF | `0.4358 ± 0.0026` | `[0.3883, 0.4905]` | `0.4667 ± 0.0044` | `1.6596 ± 0.0022` | `1.2599 ± 0.0030` |
| Protein proxy (`7,968 / 929`) | Pocket-only RF | `0.5489 ± 0.0029` | `[0.5022, 0.6019]` | `0.5852 ± 0.0041` | `1.5387 ± 0.0040` | `1.1349 ± 0.0040` |
| Protein proxy (`7,968 / 929`) | **Combined RF** | **`0.5835 ± 0.0039`** | **`[0.5376, 0.6326]`** | **`0.6310 ± 0.0018`** | **`1.5045 ± 0.0047`** | **`1.1087 ± 0.0027`** |

**Table 12.** Retrospective crystal-complex RF-Score baseline (`scripts/results_v4/rfscore_baseline.json`). Paired Wilcoxon vs. ligand-only RF: scaffold pocket-only $p=2.566\times 10^{-4}$, combined $p=3.418\times 10^{-13}$; protein-proxy pocket-only $p=5.297\times 10^{-6}$, combined $p=1.623\times 10^{-24}$.

![EXP-4 RF-Score Pocket-Aware Comparison](../scripts/results_v4/figures/fig6_rfscore_comparison.png)  
**Figure 6.** Comparison of ligand-only, pocket-only, and combined RF models (`EXP-4`). **Oracle-pose caveat:** pocket features use experimental co-crystal coordinates, not docked poses.

### 11.5 SELFIES GRU VAE Generation and Posterior-Collapse Ablation

**Table 13** and **Figure 7** summarize the three-stage collapse ablation and baseline comparison. Anti-collapse measures increased mean raw KL from `0.0106` nats (`v1_collapsed`: seeds `0.0100, 0.0103, 0.0114`) to **`8.1492` nats** (`v3 final`) and raised the encoded-vs.-prior token-accuracy gap to **`0.0910`** (`0.6653` vs. `0.5743`). Crucially, **restoring latent usage did not improve molecular quality**: `v3 final` yielded worse FCD (`13.4986`) than both `v1_collapsed` (`10.7208`) and STONED-style mutation (`7.1995`), and fell substantially below real training ligands on QED, SA, and Brenk pass rate.

| Model (3 seeds, `10k`/seed) | Raw KL | Gap | Val. | Uniq. | Scaf. Nov. | IntDiv | QED | SA ↓ | FCD ↓ | Brenk | MW / LogP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v1_collapsed` | `0.0106` | N/L | `0.9998` | `0.9759` | — | — | — | — | `10.7208` | `25.59%` | `305.7 / 0.47` |
| `v3a_partial` (`seed 0`) | `2.3571` | `0.0283` | `0.9997` | `0.9916` | — | — | — | — | — | — | — |
| **`v3 final` (VAE)** | **`8.1492`** | **`0.0910`** | **`0.9998`** | **`0.9918`** | **`0.9855`** | **`0.9189`** | **`0.4153`** | **`4.9313`** | **`13.4986`** | **`19.49%`** | **`316.5 / 1.01`** |
| STONED-style | — | — | `0.9883` | `0.9878` | `0.9081` | `0.9264` | `0.3887` | `4.9836` | `7.1995` | `15.95%` | `369.0 / 0.81` |
| Train subsample *(ref)* | — | — | `1.0000` | `0.6195` | `0.0003` | `0.9031` | `0.4797` | `3.6335` | — | `56.09%` | `396.9 / 1.10` |

**Table 13.** Complete generative-model metrics (`scripts/results_v2/generator_v3.json`, `standard_metrics.json`, `v1_collapsed/generator.json`, `v3a_partial/v3a_diagnostics.json`). N/L = not logged. Under `E2` charge standardization, VAE FCD worsened to `16.0480 ± 0.3407` (STONED-style: `8.5711 ± 0.0636`).

![VAE Posterior Collapse Ablation](../scripts/results_v4/figures/fig7_vae_collapse_ablation.png)  
**Figure 7.** Unweighted KL divergence and encoded-$z$ minus prior-$z$ token-accuracy gap across `v1_collapsed`, `v3a_partial`, and `v3 final`.

### 11.6 Docking Validation and Template Audit (`v2` Baseline and `EXP-1`)

**Table 14** and **Figure 8** report baseline AutoDock Vina v1.2.7 redocking (`results_v2/redocking.json`). Across `24/30` finished complexes in the scoring-power probe (`6` timeouts: `4prb`, `2ndg`, `1nzl`, `2lo6`, `2p3a`, `4zhm`), Vina scores showed a weak, **non-significant** correlation with experimental $p\text{Aff}$ (**Pearson $r=-0.3337, p=0.1111$; Spearman $\rho=-0.1574, p=0.4626$**).

| PDB ID | Target | Vina Score | Baseline RMSD (Å) | Crystal / Docked HA | `<2.0 Å` | `EXP-1` Audit Finding |
| --- | --- | ---: | ---: | :---: | :---: | --- |
| `1X70` | DPP-4 | `−9.106` | `0.4770` | `28 / 28` | Pass | Exact heavy-atom match |
| `1IEP` | ABL1 kinase | `−12.460` | `0.8593` | `37 / 37` | Pass | Exact heavy-atom match |
| `2B8L` | BACE1 | `−10.860` | `1.1665` | `41 / 41` | Pass | Exact heavy-atom match |
| `1HVR` | HIV-1 protease | `−10.770` | `1.9828` | `46 / 48` | Borderline | `EXP-1` RMSDs **INVALID** (`14/46` parser bug) |
| `6LU7` | SARS-CoV-2 Mpro | `−7.673` | `4.0306` | `49 / 44` | **Fail** | Covalent `LINK SG CYS A 145–C20 PJE C 5` (`1.79 Å`) |

**Table 14.** Baseline AutoDock Vina redocking and `EXP-1` template-audit findings (`results_v2/redocking.json`, `results_v4/template_audit.json`).

![Baseline AutoDock Vina Redocking](../scripts/results_v4/figures/fig8_docking_redocking_audit.png)  
**Figure 8.** Baseline native-ligand redocking RMSDs (`results_v2/redocking.json`) annotated with `1HVR` atom-count mismatch and `6LU7` covalent linkage.

### 11.7 Live Application Component Audit

**Table 15** summarizes the verified status of every major web-application component inspected via source tracing and live FastAPI `TestClient` execution.

| UI / API Component | Frontend / Route | Backing Implementation | Live Status | Scientifically Validated? |
| --- | --- | --- | --- | --- |
| Dashboard & Status | `DashboardPage` / `/paradigm-status` | Reads `torch` device & saved runs | Working | Software utility only |
| Generate Pipeline | `DataParadigmPage` / `/train-model`, `/generate-data` | 5-dim tabular MLP → 30-SMILES pool | **Demo only** | **No** (not benchmarked VAE) |
| Local Folder Upload | `DataParadigmPage.tsx:578` | Calls `/upload-dataset-demo` | **Miswired** | No |
| ADMET Screen | `/admet/{smiles}` | RDKit BOILED-Egg rule thresholds | Working | Heuristic only |
| FDA Similarity | `/similarity/{smiles}` | `similarity_engine.py` | **Broken (`[]`)** | No |
| Diffusion Stages | `/diffusion-stages/{b64}` | Random fragment + truncated SMILES | **Stale `EGNN` text** | No |
| Live Vina Bridge | `/generate`, `/pareto` (no UI caller) | `vina_bridge.py` + fallback | **Unwired from UI** | Partial (unvalidated) |

**Table 15.** Live-verified audit of MOL-X Layer A (interactive web application).

---

## 12. Discussion

Our observed results reinforce four core principles in computational drug discovery. First, **partition choice dominates apparent accuracy**: the `+0.2179` Pearson $r$ gap between random-row and protein-proxy evaluation (`EXP-7`) confirms that random splits reward molecular memorization [20–23]. Scaffold and protein-proxy splits answer distinct generalization questions (unseen chemotype vs. unseen target), and the 3-mer Jaccard proxy remains imperfect because `127–160` overlapping SMILES persisted.

Second, **data curation shifts representations more than headline errors**: neutralizing 75.14% of ligands (`EXP-2A`) produced a borderline paired Wilcoxon $p=0.04455$ with only a `-0.0041` RMSE change—demonstrating why small $p$-values must be interpreted alongside effect sizes. Similarly, frozen $K_d$/$K_i$ RF transferred moderate rank order ($\rho=0.4333$) to zero-overlap $\text{IC}_{50}$ complexes (`EXP-2C`), supporting rank-transfer feasibility without implying assay equivalence [25].

Third, **structural contacts improve retrospective scoring—but oracle coordinates forbid prospective claims**: `EXP-4` lifted RF correlation substantially (`0.5669 → 0.6331` scaffold; `0.4358 → 0.5835` protein-proxy), echoing RF-Score [6]. However, plausible retrospective gains from crystal poses do not test whether the model survives docking-pose error in prospective virtual screening.

Fourth, **metrics can mislead independently of implementation bugs**: mitigating posterior collapse raised KL to `8.1492` nats while *degrading* FCD (`13.50` vs. `7.20` STONED-style) and leaving `80.5%` of molecules failing Brenk alerts. One hypothesis (untested here) is that stronger latent regularization trades reconstruction fidelity for latent-code use. Likewise, docking pose recovery (`4/5 < 2.0 Å`) coexisted with non-significant affinity scoring power ($r=-0.3337, p=0.1111$), and live code inspection caught silent software defects that static documentation would have concealed.

---

## 13. Comparison with Previous Research

MOL-X does not claim superiority over established methods evaluated on different benchmarks. Rather, it complements foundational work: PDBbind [1] supplies the complex–affinity substrate; CASF-2016 [2] defines the separation between docking and scoring power that our redocking vs. scoring-power probe reflects; Ballester & Mitchell's RF-Score [6] motivates `EXP-4`'s 36 element-pair features; Wallach & Heifets [20], Sieg et al. [21], and Volkov et al. [23] frame our leakage and ligand-only critiques; and MOSES [16], GuacaMol [15], and Preuer et al. [17] supply the distributional metrics (FCD, SNN, Brenk) exposing why SELFIES validity alone fails as a quality criterion.

---

## 14. Scientific and Practical Implications

For student teams, academic labs, and reviewers evaluating computational drug-discovery prototypes, MOL-X illustrates a concrete audit checklist: (1) verify UI-to-backend call graphs so demo lookup pools are never mistaken for benchmarked models; (2) enforce zero-overlap scaffold and sequence-identity splits; (3) separate $K_d$/$K_i$ from $\text{IC}_{50}$; (4) report FCD, SNN, and structural alerts alongside VAE KL diagnostics; and (5) audit docking atom-mapping parsers and covalent `LINK` records before trusting RMSD values.

---

## 15. Limitations

**Table 16** consolidates confirmed findings alongside unresolved limitations. Key constraints include: zero wet-lab, clinical, or prospective virtual-screening validation; small docking template set (`n=5` redocked, `n=24` scoring power); invalid `EXP-1` `1HVR` RMSDs due to a PDBQT element-parsing bug (`14/46` matched); covalent linkage in `6LU7` (`1.79 Å`); non-alignment 3-mer Jaccard protein proxy leaving residual ligand overlap; oracle co-crystal pose dependence in `EXP-4`; absence of GraphGA [32], REINVENT [33], or JT-VAE [34] baselines; and live Layer A bugs (`/similarity`, stale `EGNN` text, `DataParadigmPage.tsx:578`).

| Domain | Confirmed Finding | Unresolved Limitation / Gap |
| --- | --- | --- |
| Software Audit | Layer A demo vs. Layer B pipeline separated; live bugs caught | `/similarity` returns `[]`; Vina bridge unwired from UI |
| Data Curation | `9,960` exact $K_d$/$K_i$ & `5,865` $\text{IC}_{50}$ isolated; `0` scaffold overlap | `60.0%` charged train ligands; `962` acyclic rows only in `train` |
| Split Leakage | `+0.2179` random-minus-protein-proxy inflation (`EXP-7`) | 3-mer proxy retains `127–160` overlapping SMILES; 3 split seeds |
| Sensitivity | Paired `Δr=-0.0166` (`p=0.04455`), `ΔRMSE=-0.0041`; outliers `<0.01` | Train size shifted (`7,971 → 8,533`) in `E2` |
| Pocket Scoring | `EXP-4` combined RF beats 2D RF on both splits (`9,960/9,960`) | Uses crystal poses (retrospective, NOT prospective VS) |
| Generation | KL raised `0.0106 → 8.1492`; gap `0.0910` | FCD `13.50` worse than STONED-style (`7.20`); Brenk `19.49%` |
| Docking | `4/5` baseline `<2.0 Å`; `6LU7` covalent `LINK` verified (`1.79 Å`) | Scoring power non-significant (`r=-0.3337, p=0.1111`); `EXP-1` parser bug |

**Table 16.** Summary of confirmed findings and unresolved limitations across MOL-X.

---

## 16. Threats to Validity

- **Internal Validity:** `EXP-7` seed-42 scaffold sizes (`8,589/995`) differed from fixed `processed_v2/` (`7,971/992`); `E2` altered training size (`7,971 → 8,533`); `EXP-1`'s PDBQT slicer invalidated `1HVR` RMSDs.
- **External Validity:** Results derive from PDBbind v2020R1 after dropping `2,190` missing local directories and `637` covalent records; generalization to prospective targets, novel chemical series, or experimental assays is unestablished.
- **Construct Validity:** `EXP-4` measures crystal-complex scoring rather than prospective screening; 3-mer Jaccard clustering is a proxy for sequence identity; simplified STONED-style mutation does not represent state-of-the-art generators.
- **Statistical Conclusion Validity:** `EXP-7` spans only 3 split seeds (`42–44`), and the 5 RF seeds in `scorer.json`/`EXP-4` capture model initialization variance on fixed splits rather than data-split uncertainty.

---

## 17. Reproducibility and Availability

All benchmark runs executed on Windows 11 / Python 3.14.3 with fixed seeds and frozen JSON/CSV artifacts under `scripts/results_v2/`, `scripts/results_v3/`, and `scripts/results_v4/`. Exact reproduction requires obtaining PDBbind v2020R1 separately (not redistributed due to upstream licensing) and executing `scripts/preprocess_pdbbind_v2.py` followed by the individual experiment scripts.

---

## 18. Future Directions

1. Repair `exp1_template_audit.py` PDBQT atom-type parsing (`line.split()[-1]` with proper element mapping) and recompute `1HVR` symmetry-aware RMSD.
2. Evaluate `EXP-4` RF-Score contact counts on *AutoDock Vina docked poses* to quantify prospective-screening degradation relative to crystal-pose scoring.
3. Replace the 3-mer Jaccard proxy with `mmseqs2` or `cd-hit` 30% sequence-identity clustering.
4. Run controlled `2×2` VAE ablations and benchmark against GraphGA [32], REINVENT [33], and SMILES-LSTM.
5. Repair Layer A bugs (`similarity_engine.py`, `DataParadigmPage.tsx:578`, stale `EGNN` text).

---

## 19. Conclusion

MOL-X provides a transparent, CPU-reproducible diagnostic benchmark and scientific audit demonstrating how splitting strategy, chemical standardization, oracle crystal poses, posterior-collapse regularization, parser defects, and demo-vs.-research separation govern the validity of claims in computational drug-discovery software. While ligand-only RF achieves `r = 0.5669` on zero-overlap Murcko scaffolds and retrospective crystal-complex contact counts raise performance to `r = 0.6331` (scaffold) and `0.5835` (protein-proxy), negative findings—worse VAE FCD (`13.50` vs. `7.20`), low Brenk pass rate (`19.49%`), non-significant Vina scoring power (`r = -0.3337, p = 0.1111`), covalent `6LU7` linkage, and the `EXP-1` parser bug—underscore why rigorous evaluation must accompany every computational pipeline.

---

## 20. Author Contributions (Draft CRediT — Pending Author Confirmation)

- **Mandadi Yeshwanth Reddy:** Software, Methodology, Data curation, Formal analysis, Writing – original draft *[pending author confirmation]*.
- **Madichetty Manoj Srivathsal:** Resources, Validation, Investigation, Writing – review and editing *[pending author confirmation]*.
- **Prof. Balarama Murthy:** *[Official designation, role, and author vs. acknowledgment placement pending confirmation.]*

---

## 21. Funding Statement

`[No external funding confirmed — author confirmation required before submission.]`

---

## 22. Conflict-of-Interest Statement

`[Authors to confirm whether there are any financial or non-financial competing interests.]`

---

## 23. Data and Code Availability

Code, frozen outputs (`scripts/results_v2/`, `scripts/results_v3/`, `scripts/results_v4/`), and figures (`scripts/results_v4/figures/`) are available at https://github.com/reyashwanthreddy343-byte/MOL-X (MIT License). Raw PDBbind v2020R1 complexes are excluded per upstream licensing terms. AutoDock Vina v1.2.7 (`tools/vina/vina.exe`) is unmodified under Apache-2.0.

---

## 24. Acknowledgments

We thank **Penda Rakshita Yadhav**, **Laksh Kumar**, and **Narepalem Preethi** for support, and **Prof. Balarama Murthy** (`[official designation TBD]`) for academic supervision *[final wording pending confirmation]*.

---

## 25. References (Vancouver Style)

1. Liu Z, Su M, Han L, Liu J, Yang Q, Li Y, Wang R-X. Forging the basis for developing protein–ligand interaction scoring functions. *Acc Chem Res*. 2017;50(2):302–309. doi:10.1021/acs.accounts.6b00491.
2. Su M, Yang Q, Du Y, Feng G, Liu Z-H, Li Y, Wang R-X. Comparative assessment of scoring functions: The CASF-2016 update. *J Chem Inf Model*. 2019;59(2):895–913. doi:10.1021/acs.jcim.8b00545.
3. Weininger D. SMILES, a chemical language and information system. 1. Introduction to methodology and encoding rules. *J Chem Inf Comput Sci*. 1988;28(1):31–36. doi:10.1021/ci00057a005.
4. Krenn M, Häse F, Nigam A, Friederich P, Aspuru-Guzik A. Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation. *Mach Learn Sci Technol*. 2020;1(4):045024. doi:10.1088/2632-2153/aba947.
5. Rogers D, Hahn M. Extended-Connectivity Fingerprints. *J Chem Inf Model*. 2010;50(5):742–754. doi:10.1021/ci100050t.
6. Ballester PJ, Mitchell JBO. A machine learning approach to predicting protein–ligand binding affinity with applications to molecular docking. *Bioinformatics*. 2010;26(9):1169–1175. doi:10.1093/bioinformatics/btq112.
7. Kingma DP, Welling M. Auto-encoding variational Bayes. *International Conference on Learning Representations (ICLR)*. 2014. doi:10.48550/arXiv.1312.6114.
8. Gómez-Bombarelli R, Wei JN, Duvenaud D, Hernández-Lobato JM, Sánchez-Lengeling B, Sheberla D, et al. Automatic chemical design using a data-driven continuous representation of molecules. *ACS Cent Sci*. 2018;4(2):268–276. doi:10.1021/acscentsci.7b00572.
9. Nigam A, Pollice R, Krenn M, dos Passos Gomes G, Aspuru-Guzik A. Beyond generative models: superfast traversal, optimization, novelty, exploration and discovery (STONED) algorithm for molecules using SELFIES. *Chem Sci*. 2021;12(20):7079–7090. doi:10.1039/d1sc00231g.
10. Bowman SR, Vilnis L, Vinyals O, Dai AM, Jozefowicz R, Bengio S. Generating sentences from a continuous space. *Proceedings of CoNLL*. 2016:10–21. ACL Anthology K16-1002.
11. Kingma DP, Salimans T, Jozefowicz R, Chen X, Sutskever I, Welling M. Improved variational inference with inverse autoregressive flow. *Adv Neural Inf Process Syst*. 2016;29:4743–4751.
12. Fu H, Li C, Liu X, Gao J, Celikyilmaz A, Carin L. Cyclical annealing schedule: A simple approach to mitigating KL vanishing. *Proceedings of NAACL-HLT*. 2019:240–250. ACL Anthology N19-1021.
13. Lucas J, Tucker G, Grosse RB, Norouzi M. Don't blame the ELBO! A linear VAE perspective on posterior collapse. *Adv Neural Inf Process Syst*. 2019;32:9403–9413.
14. Razavi A, van den Oord A, Poole B, Vinyals O. Preventing posterior collapse with δ-VAEs. *International Conference on Learning Representations (ICLR)*. 2019. doi:10.48550/arXiv.1901.03416.
15. Brown N, Fiscato M, Segler MHS, Vaucher AC. GuacaMol: Benchmarking models for de novo molecular design. *J Chem Inf Model*. 2019;59(3):1096–1108. doi:10.1021/acs.jcim.8b00839.
16. Polykovskiy D, Zhebrak A, Sanchez-Lengeling B, Golovanov S, Tatanov O, Belyaev S, et al. Molecular Sets (MOSES): A benchmarking platform for molecular generation models. *Front Pharmacol*. 2020;11:565644. doi:10.3389/fphar.2020.565644.
17. Preuer K, Renz P, Unterthiner T, Hochreiter S, Klambauer G. Fréchet ChemNet Distance: A metric for generative models for molecules in drug discovery. *J Chem Inf Model*. 2018;58(9):1736–1741. doi:10.1021/acs.jcim.8b00234.
18. Trott O, Olson AJ. AutoDock Vina: Improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. *J Comput Chem*. 2010;31(2):455–461. doi:10.1002/jcc.21334.
19. Eberhardt J, Santos-Martins D, Tillack AF, Forli S. AutoDock Vina 1.2.0: New docking methods, expanded force field, and Python bindings. *J Chem Inf Model*. 2021;61(8):3891–3898. doi:10.1021/acs.jcim.1c00203.
20. Wallach I, Heifets A. Most ligand-based classification benchmarks reward memorization rather than generalization. *J Chem Inf Model*. 2018;58(5):916–932. doi:10.1021/acs.jcim.7b00403.
21. Sieg J, Flachsenberg F, Rarey M. In need of bias control: Evaluating chemical data for machine learning in structure-based virtual screening. *J Chem Inf Model*. 2019;59(3):947–961. doi:10.1021/acs.jcim.8b00712.
22. Wu Z, Ramsundar B, Feinberg EN, Gomes J, Geniesse C, Pappu AS, et al. MoleculeNet: a benchmark for molecular machine learning. *Chem Sci*. 2018;9(2):513–530. doi:10.1039/c7sc02664a.
23. Volkov M, Turk J-A, Drizard N, Martin N, Hoffmann B, Gaston-Mathé Y, Rognan D. On the frustration to predict binding affinities from protein–ligand structures with deep neural networks. *J Med Chem*. 2022;65(11):7946–7958. doi:10.1021/acs.jmedchem.2c00487.
24. Huang K, Fu T, Gao W, Zhao Y, Roohani Y, Leskovec J, et al. Therapeutics Data Commons: Machine learning datasets and tasks for drug discovery and development. *NeurIPS Datasets and Benchmarks Track*. 2021. doi:10.48550/arXiv.2102.09548.
25. Cheng Y-C, Prusoff WH. Relationship between the inhibition constant ($K_i$) and the concentration of inhibitor which causes 50 per cent inhibition ($I_{50}$) of an enzymatic reaction. *Biochem Pharmacol*. 1973;22(23):3099–3108. doi:10.1016/0006-2952(73)90196-2.
26. Bemis GW, Murcko MA. The properties of known drugs. 1. Molecular frameworks. *J Med Chem*. 1996;39(15):2887–2893. doi:10.1021/jm9602928.
27. Bickerton GR, Paolini GV, Besnard J, Muresan S, Hopkins AL. Quantifying the chemical beauty of drugs. *Nat Chem*. 2012;4(2):90–98. doi:10.1038/nchem.1243.
28. Ertl P, Schuffenhauer A. Estimation of synthetic accessibility score of drug-like molecules based on molecular complexity and fragment contributions. *J Cheminform*. 2009;1:8. doi:10.1186/1758-2946-1-8.
29. Baell JB, Holloway GA. New substructure filters for removal of pan assay interference compounds (PAINS) from screening libraries and for their exclusion in bioassays. *J Med Chem*. 2010;53(7):2719–2740. doi:10.1021/jm901137j.
30. Brenk R, Schipani A, James D, Krasowski A, Gilbert IH, Frearson J, Wyatt PG. Lessons learnt from assembling screening libraries for drug discovery for neglected diseases. *ChemMedChem*. 2008;3(3):435–444. doi:10.1002/cmdc.200700139.
31. Forli Lab. *Meeko: preparation of small molecules for AutoDock (v0.8.0)*. GitHub repository. Available from: https://github.com/forlilab/meeko.
32. Jensen JH. A graph-based genetic algorithm and generative model/Monte Carlo tree search for the exploration of chemical space. *Chem Sci*. 2019;10(12):3567–3572. doi:10.1039/c8sc05372c.
33. Olivecrona M, Blaschke T, Engkvist O, Chen H. Molecular de-novo design through deep reinforcement learning. *J Cheminform*. 2017;9:48. doi:10.1186/s13321-017-0235-x.
34. Jin W, Barzilay R, Jaakkola T. Junction tree variational autoencoder for molecular graph generation. *Proc Mach Learn Res (ICML)*. 2018;80:2323–2332.
35. Landrum G, et al. *RDKit: Open-source cheminformatics* (version 2026.3.1). Available from: https://www.rdkit.org.
36. Lipinski CA, Lombardo F, Dominy BW, Feeney PJ. Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings. *Adv Drug Deliv Rev*. 2001;46(1–3):3–26. doi:10.1016/S0169-409X(00)00129-0 *[author verification: confirm Elsevier DOI string prior to submission]*.

---

## 26. Supplementary-Material Inventory and Author Verification Checklist

**Supplementary Artifacts:** `scripts/results_v2/` (`scorer.json`, `generator_v3.json`, `standard_metrics.json`, `redocking.json`, `scoring_power.json`, `v1_collapsed/`, `v3a_partial/`), `scripts/results_v3/` (`split_comparison.json`, `standardized/`), `scripts/results_v4/` (`sensitivity_suite.json`, `rfscore_baseline.json`, `e1_multisplit.json`, `template_audit.json`, `figures/fig1–fig8.png`), and `backend/app/data/processed_v2/` (`split_report.json`, `dropped_entries.csv`).

**Author & Faculty Verification Checklist:**
- [ ] Confirm corresponding email address, ORCID IDs (if any), and **Prof. Balarama Murthy's** official designation and placement.
- [ ] Confirm CRediT contributions, funding statement, and conflict-of-interest declaration.
- [ ] Confirm Elsevier DOI string for Reference `[36]` (Lipinski et al. 2001) on the publisher page.
- [ ] Decide prior to Q2 submission whether to: (a) fix `exp1_template_audit.py` PDBQT parsing and re-evaluate `1HVR` RMSD; (b) run `EXP-4` on docked poses; and (c) replace 3-mer Jaccard clustering with `mmseqs2`/`cd-hit` 30% sequence identity.
- [ ] Approve final visual inspection of Figures 1–8 (`scripts/results_v4/figures/`).
- [ ] **Readiness assessment:** Ready for **internal faculty review**; **not yet ready** for final Q2 journal submission until the `EXP-1` parser bug is fixed and (recommended) a docked-pose/sequence-identity check is completed.
