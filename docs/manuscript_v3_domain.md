# MOL-X: Domain-Grounded, Scaffold-Split Benchmarking of a SELFIES Variational Autoencoder, Ligand-Based Affinity Scoring, and Local Vina Docking on PDBbind v2020R1

**Authors:** Mandadi Yeshwanth Reddy¹\*, Madichetty Manoj Srivathsal¹  
**Affiliation:** ¹Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India  
**Supervisor:** Prof. Balarama Murthy *[designation TBD]*  
**\*Corresponding author:** Mandadi Yeshwanth Reddy (`reyashwanthreddy343@gmail.com`)  
**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X  
**License:** MIT  
**Status:** Expanded draft for supervisor review. Not a journal-submission version. Computational study; no wet-lab validation.

---

## 1. Abstract

Small open-source drug-discovery prototypes frequently combine molecular generation, affinity scoring, and docking, yet are vulnerable to silent methodological failures including posterior collapse in sequence variational autoencoders (VAEs), data leakage from random row splits, and heuristic affinity proxies. We built MOL-X, a CPU-reproducible evaluation pipeline on PDBbind v2020R1 using `9,960` <!-- [split_report.json] --> exact Kd/Ki complexes split by Bemis–Murcko scaffold (`7,971` <!-- [split_report.json] -->/`997` <!-- [split_report.json] -->/`992` <!-- [split_report.json] -->) with automated zero-overlap checks. Under scaffold splitting, a ligand-only RandomForest on Morgan fingerprints reached Pearson `r = 0.5669 ± 0.0034` <!-- [scorer.json] --> over five seeds (RMSE `1.5407` <!-- [scorer.json] --> versus `1.8659` <!-- [scorer.json] --> for the train-mean baseline), exceeding a ligand-only MLP (`r = 0.5218 ± 0.0077` <!-- [scorer.json] -->). Split-sensitivity analysis revealed large leakage inflation: RandomForest correlation rose to `r = 0.7088 ± 0.0021` <!-- [split_comparison.json] --> on a random split and dropped to `r = 0.5012 ± 0.0036` <!-- [split_comparison.json] --> on a protein-cluster proxy split. A SELFIES GRU VAE trained on `9,288` <!-- [split_report.json] --> ligands initially collapsed (KL `0.0100–0.0114` <!-- [v1_collapsed/generator.json] --> nats); free bits, KL warmup, and word dropout raised KL to `8.1492` <!-- [generator_v3.json] --> nats and the encoded-versus-prior gap to `0.0910` <!-- [generator_v3.json] -->. Compared with a simplified STONED-style baseline, the VAE achieved higher validity (`0.9998` <!-- [generator_v3.json] --> vs `0.9883` <!-- [generator_v3.json] -->) and scaffold novelty (`0.9855` <!-- [generator_v3.json] --> vs `0.9081` <!-- [generator_v3.json] -->), but worse Fréchet ChemNet Distance (`13.4986` <!-- [standard_metrics.json] --> vs `7.1995` <!-- [standard_metrics.json] -->). Only `19.49%` <!-- [standard_metrics.json] --> passed Brenk alerts (training ligands: `56.09%` <!-- [standard_metrics.json] -->). Redocking passed `< 2.0 Å` on `4` of `5` targets; Vina scoring-power correlation was weak and non-significant (`r = -0.3337` <!-- [scoring_power.json] -->, `p = 0.1111` <!-- [scoring_power.json] -->, `n = 24` <!-- [scoring_power.json] -->). All scripts, data splits, and negative results are released openly.

---

## 2. Plain-Language Overview

Most medicines work by fitting into a specific pocket on a disease-related protein, much like a key fits a lock. Scientists call the protein a **drug target**, the small chemical molecule a **ligand**, and the strength of the stick between them **binding affinity**. Stronger binding usually means a drug can work at a lower dose, although real medicines must also be safe, stable, and easy to manufacture.

MOL-X is a transparent software testbed built on public experimental records of protein–ligand pairs. It tests three computer tasks separately: (1) guessing binding strength from a molecule's structure alone, (2) inventing new candidate molecule strings using a neural network, and (3) simulating how a known molecule sits back inside its protein pocket. Our results show what works modestly well, what fails, and why easy shortcuts make models look much better than they really are. MOL-X does **not** prove any new molecule will work in a laboratory or clinic.

---

## 3. Introduction

### 3.1 Research Question and Motivation
Computational drug discovery has seen rapid proliferation of open-source student and academic prototypes that link a generative neural network, a binding-affinity predictor, and a molecular docking tool behind a single web interface. While such prototypes make molecular machine learning approachable, they also make it remarkably easy to produce misleadingly optimistic benchmark numbers. Three failure modes recur across small-scale projects: (1) **data leakage** caused by randomly shuffling protein–ligand rows so identical or near-identical molecules appear in both training and test sets, (2) **posterior collapse** in sequence variational autoencoders where the decoder generates chemically valid strings while completely ignoring its latent vector, and (3) **conflating distinct evidence dimensions**, such as treating 100% syntactic validity, high molecular novelty, or heuristic energy formulas as proof of drug-like potency.

The central research question of this study is therefore diagnostic rather than aspirational: **When a lightweight, CPU-feasible computational drug-discovery pipeline is rebuilt on exact experimental affinity data with leakage-checked splits and strict separation between metrics, what does each component genuinely achieve—and where does it fail?**

### 3.2 Supporting Research Questions
To decompose the central question into independently testable pieces, we organize this study around six supporting questions:

1. **Split integrity and leakage:** How severely do random row splits inflate apparent ligand-only affinity-prediction accuracy compared with zero-overlap Bemis–Murcko scaffold splits and protein-cluster proxy splits on the same PDBbind cohort?
2. **Baseline affinity scoring:** Under a strict zero-overlap scaffold split, how accurately do simple ligand-based models (RandomForest and a ligand-only MLP on Morgan fingerprints) predict experimental `pAff` relative to a trivial train-mean baseline, and how sensitive are those metrics to training-set size?
3. **Charge standardization sensitivity:** Because PDBbind ligand files frequently carry protonated or formally charged states inherited from crystallographic preparation, how strongly does RDKit standardization (largest fragment, uncharging, canonical tautomerization) alter dataset overlap, scorer accuracy, and generative distribution metrics?
4. **Posterior collapse diagnostics:** Does a compact SELFIES token-level GRU VAE trained on PDBbind ligands suffer posterior collapse under weak KL regularization, and can combining free bits, KL warmup, and decoder word dropout satisfy explicit latent-usage criteria without sacrificing chemical distribution fidelity?
5. **Generator comparison against a simple baseline:** When evaluated across identical seeds and sample sizes with a broad battery of MOSES/GuacaMol-style metrics—including Fréchet ChemNet Distance (FCD), similarity to nearest neighbor (SNN), QED, SA, and medicinal-chemistry structural alerts—where does the trained VAE improve upon or fall behind a simplified STONED-style mutation baseline and real training ligands?
6. **Docking validity and evidence boundaries:** When local AutoDock Vina receptor preparation is executed with `meeko` without silent fallbacks, which native ligands redock within `2.0 Å`, how well do Vina scores track experimental `pAff` across a small local test sample, and what claims remain completely unsupported without wet-lab testing?

### 3.3 Contributions and Explicit Boundaries
This work makes four concrete, verifiable contributions:
- A **reproducible, leakage-audited PDBbind v2020R1 curation pipeline** (`scripts/preprocess_pdbbind_v2.py`) separating exact `Kd`/`Ki` measurements from `IC50` values, rejecting inequality and covalent entries, eliminating heuristic affinity targets, and asserting zero SMILES and zero scaffold overlap across splits.
- A **controlled split-comparison experiment (E1)** and a **charge-standardization sensitivity experiment (E2)** quantifying how evaluation choices shift reported metrics by more than `0.20` Pearson `r` units or shift FCD and SA substantially.
- An **openly archived posterior-collapse ablation** (`v1_collapsed`, `v3a_partial`, `v3 final`) showing empirically that meeting heuristic latent-usage thresholds can coincide with *worse* distribution fidelity (higher FCD, lower SNN, fewer Brenk-clean molecules).
- **Strict metric traceability:** every number in this draft is tagged to its checked-in JSON output file and verified automatically by `scripts/check_v3_numbers.py`.

Equally important are the **explicit boundaries** of MOL-X. This study does **not** introduce a new generative architecture, does **not** claim superiority over established graph or reinforcement-learning generators (such as GraphGA, REINVENT, or JT-VAE), does **not** deliver a validated structure-based drug-design engine, and provides **zero** experimental, biochemical, cellular, or clinical validation. The companion web application remains a clearly labeled demo-only interface backed by a 30-scaffold lookup table rather than the benchmarked SELFIES VAE.

---

## 4. Domain Foundations: Starting from the Chemistry

Before discussing any neural network or benchmark table, it is essential to explain the **actual chemistry** being represented, altered, scored, and docked in MOL-X. Every machine-learning step later in this paper operates on chemical assumptions—about bonding, charge, protonation, tautomerism, three-dimensional shape, and reactivity. When those chemical details are ignored, models produce fluent-looking numbers that are disconnected from physical reality.

### 4.1 Drug Targets, Protein–Ligand Complexes, and the Chemistry of Binding
Biological processes inside cells are carried out largely by proteins—polymers of amino acids folded into specific three-dimensional architectures. Folded proteins form grooves, clefts, and cavities called **binding pockets**, lined by amino-acid side chains carrying distinct chemical functionalities (polar amides, hydroxyls, acidic carboxylates, basic amines, aromatic rings, and nonpolar aliphatic chains). A **drug target** is a protein whose biochemical function a therapeutic molecule aims to modulate—for example, blocking a viral protease so it cannot cleave viral polyproteins, or occupying the ATP-binding cleft of an overactive kinase. A **ligand** is a smaller organic molecule that binds inside that pocket.

Binding in aqueous biological solution is governed not by a single glue, but by a delicate balance of **intermolecular (non-covalent) forces** competing against water:
- **Hydrogen bonds:** Directional electrostatic attractions between a partially positive hydrogen covalently attached to an electronegative donor (`N–H`, `O–H`) and a lone-pair acceptor (`N`, `O`). Inside a pocket, matching donors and acceptors pays back the energetic cost of stripping water molecules away from both partners.
- **Salt bridges and electrostatic interactions:** Longer-range attractions (or repulsions) between oppositely (or like) formally charged groups—such as a protonated amine (`–NH3+`) on a ligand engaging a deprotonated aspartate or glutamate carboxylate (`–COO–`) on the protein.
- **The hydrophobic effect:** Nonpolar carbon-rich surfaces disrupt ordered cages of surrounding water molecules. Burying a hydrophobic ligand group inside a nonpolar protein sub-pocket releases those structured water molecules into bulk solvent, producing a favorable **entropic** driving force.
- **Aromatic (`π–π` and cation–`π`) interactions:** Planar aromatic rings (phenyl, indole, pyridine) stack face-to-face or edge-to-face with aromatic residues (Phe, Tyr, Trp, His), or interact favorably with positively charged side chains (Arg, Lys).
- **van der Waals (dispersion) forces:** Short-range induced-dipole attractions rewarding tight steric shape complementarity without atomic clashes.

Thermodynamically, the spontaneous strength of reversible binding at temperature `T` is expressed by the standard Gibbs free energy of binding, $\Delta G^\circ = \Delta H^\circ - T\Delta S^\circ$, which links directly to the experimental dissociation constant:

\[
\Delta G^\circ = RT \ln K_d
\]

where `R` is the universal gas constant and `K_d` is expressed in molar units (`M`). At body or room temperature (`298–310 K`), each tenfold improvement in binding affinity corresponds to roughly `1.36–1.42 kcal/mol` more favorable free energy.

Experimental structural biology—primarily X-ray crystallography and cryo-electron microscopy—determines atomic coordinates of protein–ligand complexes deposited in the Protein Data Bank (PDB). However, coordinates alone do not report `Kd` or `Ki`. **PDBbind** [7] bridges structure and thermodynamics by pairing PDB complexes with literature-measured affinities. The five locally prepared redocking targets in MOL-X illustrate diverse real-world binding chemistry: **`1HVR`** (HIV-1 protease, an aspartyl protease), **`1IEP`** (ABL1 tyrosine kinase bound to the non-covalent ATP-site inhibitor imatinib), **`1X70`**, **`2B8L`**, and **`6LU7`** (SARS-CoV-2 main protease, a cysteine protease bound to the covalent peptidomimetic inhibitor N3). Figure `docs/figures_v3/fig_foundations.png` illustrates the conceptual flow from a physical complex to the standardized affinity label `pAff`.

### 4.2 Functional Groups, Protonation, Ionization, and Tautomerism
Organic ligands are rarely static, neutral cartoons at physiological pH (`7.4`). Instead, **acid–base chemistry** alters which atoms carry formal charges:
- Basic functional groups—especially **aliphatic amines**, **amidines**, and **guanidines**—tend to pick up a proton (`H+`) and become **positively charged** (`+1`, `+2`).
- Acidic functional groups—such as **carboxylic acids**, **phosphates**, **sulfates**, and certain **tetrazoles**—tend to donate a proton and become **negatively charged** (`–1`, `–2`).
- **Zwitterions** (including many amino-acid-like inhibitors and peptides) carry both a positive and a negative charge simultaneously, giving a net charge of zero even though localized dipoles remain strongly polar.

This chemistry matters enormously for PDBbind. In our original `processed_v2/train.csv` dataset, **`60.0%` (`4,779/7,971`)** of ligands carry a non-zero net formal charge inherited directly from crystallographic files and protonation choices. Charge state changes *every* downstream descriptor: hydrogen-bond donor/acceptor counts, calculated `LogP`, `TPSA`, `QED`, `SA`, Morgan fingerprint bits, and even whether two records are recognized as the same chemical compound.

A closely related chemical phenomenon is **tautomerism**: constitutional isomers that interconvert rapidly by migrating a proton and shifting a double bond (for example, **keto–enol** forms, **lactam–lactim** forms in heterocycles, or proton shifts across **pyrazole** and **imidazole** rings). Two tautomers represent the *same* compound in solution, yet they produce **different** canonical SMILES strings unless standardized. Experiment E2 in MOL-X tests this chemical reality directly using RDKit's standardization workflow:
1. **`LargestFragmentChooser`:** Strips away counter-ions, crystallization salts, or buffer molecules (e.g., `Cl–`, `Na+`, `SO4^2–`) so only the active organic ligand remains.
2. **`Uncharger`:** Neutralizes protonated bases and deprotonated acids back to a consistent reference charge state (when chemically valid; permanently charged species like quaternary ammonium salts stay charged).
3. **`TautomerEnumerator.Canonicalize`:** Maps tautomeric variants of the same molecule onto a single deterministic reference tautomer.

Without standardization, a model can accidentally see one protonation state or tautomer of a molecule in training and a different protonation state of the *exact same molecule* in test—a subtle chemical leakage mode that Experiment E2 explicitly exposes.

### 4.3 Stereochemistry, Chirality, and 3D Conformations
A flat 2D chemical drawing omits two critical geometric features:
- **Stereochemistry (chirality and double-bond geometry):** A carbon atom bonded to four different substituents forms non-superimposable mirror-image **enantiomers** (`R` vs `S`). Because protein binding pockets are built from chiral `L`-amino acids, one enantiomer often binds orders of magnitude more tightly than its mirror image. Similarly, `E`/`Z` (`trans`/`cis`) double-bond isomers point substituents in opposite directions inside a pocket.
- **Conformational flexibility:** Single bonds rotate freely, allowing molecules with many **rotatable bonds** to adopt numerous three-dimensional **conformers**. Binding freezes a flexible ligand into a single bioactive conformation, paying an **entropic penalty** (and sometimes an internal strain-energy penalty).

This is why 2D string models (`SMILES`/`SELFIES`) and 2D Morgan fingerprints cannot directly see 3D pocket shape—and why docking validation **must** start from a freshly embedded 3D conformer (generated via RDKit `ETKDGv3`) rather than recycling the crystal ligand's pre-solved 3D geometry.

### 4.4 Covalent vs. Non-Covalent Inhibition
Not all inhibitors bind solely through reversible non-covalent forces. **Covalent inhibitors** contain a mildly reactive functional group called an **electrophilic warhead** (such as an $\alpha,\beta$-unsaturated carbonyl/Michael acceptor, nitrile, or aldehyde). Once non-covalent contacts position the ligand inside the pocket, a **nucleophilic** amino-acid side chain—typically the thiol (`–SH`) of a catalytic cysteine or the hydroxyl (`–OH`) of a catalytic serine—attacks the warhead and forms a true **covalent sigma bond**.

In MOL-X, `6LU7` (SARS-CoV-2 main protease) contains the covalent peptidomimetic inhibitor N3. Because standard AutoDock Vina models only reversible non-covalent interactions and cannot form or break covalent bonds, asking non-covalent Vina to reproduce a covalent crystal pose inevitably misplaces the warhead region. That chemical distinction—*not* a software error—explains why `6LU7` fails the `< 2.0 Å` redocking threshold while the four non-covalent targets pass.

### 4.5 Binding Affinity: `Kd`, `Ki`, `IC50`, and `pAff`
Experimental binding strength is commonly reported in three distinct ways:
- **Dissociation constant (`Kd`):** An equilibrium thermodynamic constant measuring the concentration of ligand at which half of the protein binding sites are occupied (`P + L ⇌ PL`). Smaller `Kd` values indicate tighter binding (`1 nM` is a thousand times tighter than `1 µM`).
- **Inhibition constant (`Ki`):** An equilibrium constant derived from enzyme-inhibition kinetics (typically via the Cheng–Prusoff relation) describing the intrinsic affinity of a competitive inhibitor for its enzyme target.
- **Half-maximal inhibitory concentration (`IC50`):** The ligand concentration needed to reduce observed biochemical or cellular activity by 50%. Unlike `Kd`/`Ki`, `IC50` depends on substrate concentration, enzyme concentration, and specific assay conditions; two laboratories testing the same molecule under different substrate levels can obtain different `IC50` values.

Because raw `Kd`/`Ki` values span roughly twelve orders of magnitude—from millimolar (`10^-3 M`, weak) down to femtomolar (`10^-15 M`, extraordinarily tight)—machine-learning regressors predict the negative base-10 logarithm of the molar affinity:

\[
\mathrm{pAff} = -\log_{10}(\text{affinity in M})
\]

Under this transformation, `1 mM` maps to `pAff = 3`, `1 µM` to `pAff = 6`, `1 nM` to `pAff = 9`, and `1 pM` to `pAff = 12`. Higher `pAff` always means tighter binding, and a prediction error of `1.0` unit corresponds to a tenfold error in concentration (about `1.4 kcal/mol` in binding free energy).

Two data-hygiene rules follow directly from this chemistry. First, **`IC50` entries must not be silently pooled with `Kd`/`Ki` entries** in a single regression target, because mixing assay-dependent concentrations with thermodynamic equilibrium constants introduces systematic label noise. MOL-X stores `IC50` rows separately in `ic50_data.csv` and trains only on exact `Kd`/`Ki` measurements. Second, **inequality measurements** such as `Kd < 10 nM`, `Ki > 50 µM`, or approximate values marked `~` represent censored bounds rather than exact points; keeping only exact `=` records avoids fabricating exact regression targets from censored inequalities.

### 4.6 The Chemistry Behind Medicinal-Chemistry Filters and Quality Metrics
Rule-based filters are often treated as opaque checkboxes, yet each encodes a concrete physical-chemistry or lab-experience principle:
- **Molecular weight (`MW`) and Heavy-Atom Count:** Larger molecules tend to diffuse poorly across lipid membranes and carry higher metabolic and clearance burdens.
- **Lipophilicity (`LogP`):** The logarithm of the octanol/water partition coefficient. Excessively hydrophilic molecules (`LogP < 0`) struggle to cross cell membranes; overly greasy molecules (`LogP > 5`) precipitate in water, stick nonspecifically to serum proteins, and raise off-target toxicity risks.
- **Topological Polar Surface Area (`TPSA`):** Sum of surface areas of polar atoms (chiefly `N` and `O` plus attached hydrogens). High `TPSA` (`> 140 Å²`) reflects heavy hydration shells in water that impede passive membrane permeation.
- **Hydrogen-Bond Donors (`HBD`) and Acceptors (`HBA`):** Too many polar groups penalize desolvation during membrane crossing; too few reduce specific pocket recognition.
- **Lipinski's Rule of Five (Ro5) [19] and Veber's rules [20]:** Empirical upper-bound heuristics (`MW ≤ 500`, `LogP ≤ 5`, `HBD ≤ 5`, `HBA ≤ 10`; and `TPSA ≤ 140 Å²`, `rotatable bonds ≤ 10`) reflecting oral absorption trends in small-molecule drugs. Importantly, **smaller molecules pass these upper-bound rules more easily by arithmetic alone**—so a generator producing smaller average fragments (`316.5 Da`) is *not* chemically better merely because its Ro5 pass rate exceeds larger real PDBbind ligands (`396.9 Da`).
- **PAINS (Pan-Assay Interference Compounds) [17]:** Substructures known to trigger *false positives* in screening assays—for example, redox cyclers, metal chelators, covalent protein modifiers, and fluorescent/colloidal aggregators that inhibit enzymes nonspecifically rather than binding a discrete pocket.
- **Brenk structural alerts [18]:** Reactive, chemically unstable, or metabolically hazardous motifs—such as peroxides, acyl halides, Michael acceptors, hydrazines, nitroaromatics, polyhalides, or strained epoxides—that medicinal chemists typically eliminate from screening libraries because they decompose in water, react indiscriminately with cellular nucleophiles, or cause toxicity.
- **Synthetic Accessibility (SA) [9]:** Estimates how realistically an organic chemist can synthesize a molecule in a few steps using commercial building blocks (`1` = very easy, `10` = extremely difficult). High SA scores arise from unusual ring systems, excessive bridgeheads, crowded stereocenters, and rare functional-group combinations that never appear in real medicinal-chemistry libraries.
- **QED (Quantitative Estimate of Drug-likeness) [8]:** Combines eight physicochemical descriptors (`MW`, `LogP`, `HBD`, `HBA`, `TPSA`, rotatable bonds, aromatic rings, and structural alerts) into a single `[0, 1]` desirability score centered on approved oral drugs.

### 4.7 Molecular Representations for Computation: SMILES, SELFIES, Fingerprints, and Scaffolds
Only after defining the chemical objects above do we translate them into machine-readable representations:
- **SMILES (Simplified Molecular-Input Line-Entry System):** Encodes a molecular graph as a linear string using element symbols, branch parentheses, and ring-closure digits. Many different valid SMILES can represent the exact same molecule depending on traversal order.
- **Canonical SMILES:** Applies deterministic graph ordering so each molecular connectivity maps to one unique string, enabling deduplication and cross-split leakage checks.
- **SELFIES (Self-Referencing Embedded Strings) [2]:** A formal-grammar molecular string format in which every sequence of valid tokens decodes into a syntactically valid molecular graph obeying basic valence rules (for instance, keeping carbon tetravalent). Unlike raw SMILES—where a neural network frequently emits broken ring digits or impossible valences—SELFIES guarantees near-100% syntactic validity by construction. Crucially, *syntactic valence validity does not guarantee chemical stability or drug-likeness*: a string of bizarre rings and unstable heteroatom chains can still satisfy SELFIES grammar and score `1.0` on validity while failing Brenk alerts.
- **Morgan fingerprints:** Fixed-length binary vectors (`2048` bits, radius `2`) encoding circular atom environments around every heavy atom. They capture local functional groups and substructure patterns for tabular models like RandomForest and MLPs.
- **Bemis–Murcko scaffolds [11]:** Strips away peripheral side chains (substituents) to retain only ring systems and connecting linkers. Molecules sharing the same scaffold form a chemical analogue series; grouping them prevents memorizing close cousins across train and test. Acyclic molecules lack rings (empty scaffold) and are kept together in one split to avoid leakage.

### 4.8 Generative Models: VAEs, KL Divergence, and Posterior Collapse
A **Variational Autoencoder (VAE)** [12] pairs an **encoder** mapping an input molecule `x` to a Gaussian distribution `q(z|x)` (mean `μ`, variance `σ²`) in a continuous latent space with a **decoder** reconstructing the SELFIES token sequence from a sampled latent vector `z`. Training minimizes the negative evidence lower bound (ELBO), balancing token **reconstruction loss** against the **KL divergence** pulling `q(z|x)` toward a standard Gaussian prior `N(0, I)`.

In autoregressive GRU decoders, **posterior collapse** [10] occurs when the decoder predicts next tokens using local SELFIES syntax alone, pushing `q(z|x) ≈ N(0, I)` so KL falls to zero and `z` is ignored. MOL-X combines three standard mitigations: **KL warmup (annealing)** [10] (ramping KL weight `β` from `0` linearly), **free bits** [15] (a per-dimension KL floor), and **decoder word dropout** [10] (masking input tokens with `<unk>` so the decoder consults `z`). Because free bits can keep KL non-zero even when `z` is ignored, we also measure the **latent-usage accuracy gap**: teacher-forced token accuracy decoded from `μ` minus accuracy decoded from a random prior draw `z ~ N(0, I)`.

### 4.9 Molecular Docking, Redocking, and Evaluation Metrics
**AutoDock Vina** [6, 13] searches ligand translation, rotation, and rotatable-bond torsion angles inside a rigid protein pocket box and scores candidate poses in kcal/mol (more negative = more favorable). **Fresh-conformer redocking** embeds a known ligand from 2D SMILES (`ETKDGv3`), docks it into its native pocket, and checks whether heavy-atom **RMSD** falls below `2.0 Å`.

Because no single metric summarizes both chemical quality and statistical validity, MOL-X tracks:
- **Syntactic / novelty:** *validity*, *uniqueness*, *novelty vs train*, *scaffold novelty*, and *internal diversity (IntDiv)*.
- **Distribution fidelity:** *Fréchet ChemNet Distance (FCD)* [16] (lower = closer chemical embedding distribution to reference ligands) and *Similarity to Nearest Neighbor (SNN)* [5] (mean max Tanimoto similarity to train).
- **Regression & uncertainty:** *Pearson `r`* (linear), *Spearman `ρ`* (rank), *RMSE* and *MAE* (in `pAff` units), `1,000`-resample *bootstrap 95% CIs*, and *paired Wilcoxon signed-rank tests* on held-out molecule errors.

### 4.10 Data Splits, Leakage, and the Path to Experimental Validation
Random row splits leak identical SMILES (`288` test rows in E1) and core scaffolds (`602` test rows in E1) between training and test sets, letting models memorize chemistry rather than generalize. **Bemis–Murcko scaffold splits** enforce unseen core ring frameworks; **protein-cluster splits** test generalization to unseen target proteins (note that lacking MMseqs2/CD-HIT locally, E1 uses a 3-mer Jaccard sequence-similarity proxy).

Finally, computational checks sit strictly at **Stage 1** of drug discovery. Turning any computational hit into a real medicine requires prospective modeling (pocket flexibility, water networks, selectivity), medicinal-chemistry triage, *in vitro* biochemical assays (`Kd`/`Ki`/`IC50`), cellular potency and cytotoxicity assays, and *in vivo* pharmacokinetics and safety testing. MOL-X stops strictly at Stage 1.

---

## 5. Evidence Structure

Keeping different kinds of evidence separated prevents a strong score in one dimension (such as syntactic validity) from being misread as proof of another (such as experimental potency). Figure `docs/figures_v3/fig_pipeline.png` maps MOL-X's three independent evaluation tracks.

### 5.1 Evaluation Dimensions Kept Separate

| Dimension | Question Answered | What It Cannot Establish |
| --- | --- | --- |
| Data curation | Are exact `Kd`/`Ki` measurements parsed, sanitized, and separated from `IC50` and covalent/incomplete records without heuristic labels? | Whether every published literature affinity measurement is free of experimental error or crystal artifact. |
| Label quality | Do exact `=` affinities convert accurately to `pAff`, and are extreme outliers (`pAff > 12`) and charged states documented? | Uniform assay conditions, identical pH/temperature, or standardized protonation across PDBbind labs. |
| Split integrity | Is canonical-SMILES and non-empty scaffold overlap strictly `0` across train/val/test, and how much does random splitting inflate metrics? | True zero homology across unseen protein families (exact alignment clustering requires MMseqs2/CD-HIT). |
| Scorer accuracy | How well do ligand-only RF and MLP models predict held-out experimental `pAff` relative to a train-mean baseline? | Whether predictions generalize across unseen protein pockets or reflect 3D binding-site complementarity. |
| Generator validity / novelty | What fraction of sampled SELFIES strings parse cleanly and differ from training SMILES or scaffolds? | Whether generated molecules are drug-like, synthetically feasible, stable, or bioactive. |
| Generator distribution fidelity | How closely do generated chemical embeddings (FCD), nearest-neighbor similarities (SNN), and property histograms match training ligands? | Whether a generated molecule binds a specific protein pocket or improves on real known hits. |
| Drug-likeness & structural-alert filters | What fraction of molecules pass rule-based screens (Lipinski, Veber, PAINS, Brenk) and what are their QED/SA distributions? | Clinical safety, oral bioavailability, synthetic route feasibility, or absence of unmodeled toxicities. |
| Docking redocking | Can `meeko` + AutoDock Vina recover a native crystal ligand pose (`RMSD < 2.0 Å`) starting from a fresh 3D conformer? | Whether Vina reliably ranks diverse non-native ligands or predicts absolute binding free energies. |
| Docking scoring power | Do Vina docking scores correlate negatively with experimental `pAff` across a held-out sample of complexes? | Generalization to larger CASF benchmarks or prospective hit enrichment in virtual screening. |
| Experimental validation | Does a predicted or generated compound bind its target and elicit the desired biological effect in the wet lab? | **Not performed** in this computational study. |

### 5.2 Component Maturity Matrix

Values: **Y** = Yes (complete), **P** = Partial, **N** = No.

| Component | Designed | Implemented | Tested | Executed | Independently Re-Checked by Script | Scientifically Validated | Experimentally Validated |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Preprocessing v2 (`preprocess_pdbbind_v2.py`) | Y | Y | Y | Y | Y | P | N |
| Bemis–Murcko scaffold split | Y | Y | Y | Y | Y | P | N |
| Ligand-based `pAff` scorer (RF + MLP) | Y | Y | Y | Y | Y | N | N |
| SELFIES GRU VAE v3 | Y | Y | Y | Y | Y | N | N |
| STONED-style mutation baseline | Y | Y | P | Y | Y | N | N |
| Standard metrics + FCD (`compute_standard_metrics.py`) | Y | Y | Y | Y | Y | P | N |
| Receptor preparation (`meeko`, 5 local PDBs) | Y | Y | Y | Y | P | N | N |
| Native redocking validation | Y | Y | Y | Y | Y | P | N |
| 30-complex scoring-power check | Y | Y | P | Y | Y | N | N |
| Charge-standardization experiment (E2) | Y | Y | Y | Y | P | N | N |
| Interactive web UI demo (`generator.py`) | Y | P | P | Y | N | N | N |

---

## 6. Methods

### 6.1 Cohort and Experiment Summary Table

| Dataset / Experiment | Scale | Purpose | Boundary |
| --- | --- | --- | --- |
| PDBbind v2020R1 index (`INDEX_general_PL.2020R1.lst`) | `19,037` <!-- [split_report.json] --> lines | Source catalog of protein–ligand complexes and affinities | `2,190` <!-- [split_report.json] --> entries absent locally (no year-2020 folder) |
| Main `Kd`/`Ki` cohort (`processed_v2/`) | `9,960` <!-- [split_report.json] --> rows (`7,971` <!-- [split_report.json] -->/`997` <!-- [split_report.json] -->/`992` <!-- [split_report.json] -->) | Primary zero-overlap scaffold-split regression dataset | `962` <!-- [split_report.json] --> acyclic molecules kept in `train`; `60.0%` charged ligands |
| Separate `IC50` cohort (`ic50_data.csv`) | `5,865` <!-- [split_report.json] --> rows | Stored separately to avoid mixing assay types | Not used for scorer training or evaluation |
| Generator SMILES pool (`generator_smiles.csv`) | `11,454` <!-- [split_report.json] --> unique (`9,288` <!-- [split_report.json] --> train) | Deduplicated `5–60` <!-- [split_report.json] --> heavy-atom pool aligned to scaffold split | Excludes `1,447` <!-- [split_report.json] --> ligands outside `5–60` heavy atoms |
| Scorer experiment (`train_scorer_v2.py`) | `5` <!-- [scorer.json] --> seeds (`0–4`) | Ligand-only `pAff` prediction (train-mean, RF, MLP) | Ignores 3D protein pocket coordinates |
| Split-comparison experiment (E1) | `3` splits × `5` <!-- [scorer.json] --> seeds | Quantify random vs scaffold vs protein-proxy leakage | Protein clustering is 3-mer Jaccard proxy, not alignment identity |
| Charge-standardization experiment (E2) | `9,960` <!-- [standardized/standardization_report.json] --> rows / `11,454` <!-- [standardized/standardization_report.json] --> gen SMILES | Test sensitivity to RDKit uncharging & tautomerization | Cross-split moves change split sizes (`8,533` <!-- [standardized/standardization_report.json] -->/`481` <!-- [standardized/standardization_report.json] -->/`835` <!-- [standardized/standardization_report.json] -->) |
| VAE benchmark (`train_vae_v3.py`) | `3` seeds × `10,000` <!-- [generator_v3.json] --> mols/seed | Collapse-mitigated SELFIES GRU VAE vs baselines | CPU-trained small model; no GraphGA/REINVENT baseline |
| Redocking (`prepare_receptors.py`) | `5` local PDBs (`exhaustiveness = 8` <!-- [redocking.json] -->) | Recover native pose from fresh `ETKDGv3` conformer | `3` UI targets (`1J3I`, `2NSD`, `7LI3`) unavailable locally |
| Scoring-power check (`scoring_power.py`) | `30` <!-- [scoring_power.json] --> requested / `24` <!-- [scoring_power.json] --> completed | Correlate Vina score with experimental `pAff` | `6` <!-- [scoring_power.json] --> complexes timed out; small sample size |

### 6.2 Dataset Curation and Zero-Leakage Scaffold Split
We parsed `INDEX_general_PL.2020R1.lst` (`19,037` <!-- [split_report.json] --> lines) from PDBbind v2020R1 [7] using `scripts/preprocess_pdbbind_v2.py`. Retaining exact `=` operators kept `18,767` <!-- [split_report.json] --> rows (dropping `<`: `149` <!-- [split_report.json] -->, `~`: `114` <!-- [split_report.json] -->, `<=`: `7` <!-- [split_report.json] -->). Removing records annotated `covalent` (`637` <!-- [split_report.json] -->) or `incomplete ligand structure` (`112` <!-- [split_report.json] -->) left `18,018` <!-- [split_report.json] --> entries. Matching against local `general-set/*/` directories located `15,828` <!-- [split_report.json] --> complexes (`2,190` <!-- [split_report.json] --> absent locally), of which `15,825` <!-- [split_report.json] --> ligand SDFs sanitized cleanly in RDKit (`3` <!-- [split_report.json] --> parse failures). Separating `IC50` (`5,865` <!-- [split_report.json] --> rows) yielded the main `Kd`/`Ki` cohort (`9,960` <!-- [split_report.json] --> rows). All affinities were converted to `pAff = -log10(M)` handling `mM`, `uM`, `nM`, `pM`, and `fM` units; no heuristic affinity formula was computed.

Whole Bemis–Murcko scaffold groups [11] were assigned with fixed seed `42` <!-- [split_report.json] --> into train (`7,971` <!-- [split_report.json] --> rows, `80.03%` <!-- [split_report.json] -->, `6,213` <!-- [split_report.json] --> unique SMILES, `3,111` <!-- [split_report.json] --> scaffolds), validation (`997` <!-- [split_report.json] --> rows, `10.01%` <!-- [split_report.json] -->, `602` <!-- [split_report.json] --> unique SMILES, `334` <!-- [split_report.json] --> scaffolds), and test (`992` <!-- [split_report.json] --> rows, `9.96%` <!-- [split_report.json] -->, `825` <!-- [split_report.json] --> unique SMILES, `560` <!-- [split_report.json] --> scaffolds). All `962` <!-- [split_report.json] --> acyclic molecules (empty Murcko scaffold) were placed together in train (`0` <!-- [split_report.json] --> in val/test). Automated checks asserted zero canonical-SMILES and zero non-empty scaffold overlap across all three split pairs. A separate audit of `train.csv` found `4,779` of `7,971` ligands (`60.0%`) carrying a non-zero net formal charge inherited from PDBbind structures.

For generative modeling, `generator_smiles.csv` extracted `11,454` <!-- [split_report.json] --> unique canonical SMILES between `5` <!-- [split_report.json] --> and `60` <!-- [split_report.json] --> heavy atoms (`1,447` <!-- [split_report.json] --> entries outside this range excluded), aligned strictly to the same scaffold assignment (`train = 9,288` <!-- [split_report.json] -->, `val = 1,013` <!-- [split_report.json] -->, `test = 1,153` <!-- [split_report.json] -->; zero scaffold leakage into held-out splits).

### 6.3 Ligand-Based Affinity Scorer and Split-Comparison Protocol (E1)
Using `2048`-bit Morgan fingerprints (`radius = 2`), `scripts/train_scorer_v2.py` benchmarked a train-mean baseline, `RandomForestRegressor`, and a ligand-only MLP (zero pocket vector) with hyperparameters selected exclusively on `val.csv` (`seed = 0`) and evaluated once per seed on `test.csv` across `5` <!-- [scorer.json] --> seeds (`0–4`). Learning curves trained on `25%` (`1,993` <!-- [learning_curve.json] -->), `50%` (`3,986` <!-- [learning_curve.json] -->), and `100%` (`7,971` <!-- [learning_curve.json] -->) of `train.csv`. Uncertainty quantification (`scripts/statistical_analysis.py`) used `1,000` <!-- [statistical_analysis_v2.json] --> test-set bootstrap resamples for 95% confidence intervals and a single molecule-level paired Wilcoxon signed-rank test on absolute errors (`n = 992` <!-- [statistical_analysis_v2.json] -->).

Experiment E1 (`scripts/run_e1_split_comparison_v3.py`) evaluated the exact same `9,960` <!-- [split_report.json] --> rows under three ~80/10/10 splits (seed `42` <!-- [split_comparison.json] -->): (a) random row shuffle, (b) the reused Bemis–Murcko scaffold split, and (c) a protein-cluster proxy split. Because MMseqs2, CD-HIT, and BLASTp were absent locally, we extracted the longest chain `SEQRES` sequence from each `*_protein.pdb` (`4,792` <!-- [split_comparison.json] --> unique sequences, `0` <!-- [split_comparison.json] --> missing/short) and ran pure-Python greedy clustering with an inverted `3` <!-- [split_comparison.json] -->-mer index at Jaccard `>= 0.15` <!-- [split_comparison.json] -->, producing `2,279` <!-- [split_comparison.json] --> clusters assigned whole to train/val/test.

### 6.4 Charge Standardization Sensitivity Protocol (E2)
Experiment E2 (`scripts/preprocess_v3_standardized.py`) processed `processed_v2/` with RDKit `LargestFragmentChooser`, `Uncharger`, and `TautomerEnumerator.Canonicalize` (`maxTautomers = 50`, `maxTransforms = 100`, skipping tautomer enumeration for molecules above `60` heavy atoms while still applying largest-fragment selection and uncharging). Newly created within-split duplicates were dropped, and cross-split SMILES or scaffold collisions were resolved via a fixed-point loop moving colliding `val`/`test` rows into `train` until zero cross-split overlap remained. We then re-ran the scorer (`5` seeds), the SELFIES GRU VAE v3 final configuration (`3` seeds, identical hyperparameters, no new tuning), the STONED-style baseline, and standard metrics including FCD under `scripts/results_v3/standardized/`.

### 6.5 SELFIES GRU VAE and Standard Evaluation Metrics
The generative model (`scripts/train_vae_v3.py`) is a CPU-friendly SELFIES token-level GRU VAE (`vocab_size = 130` <!-- [generator_v3.json] -->, `emb_dim = 64` <!-- [generator_v3.json] -->, `hidden_dim = 192` <!-- [generator_v3.json] -->, `latent_dim = 64` <!-- [generator_v3.json] -->, `max_tokens = 100` <!-- [generator_v3.json] -->; `9,232` <!-- [generator_v3.json] --> train ligands used and `56` <!-- [generator_v3.json] --> skipped). Its final configuration was chosen across three sequential iterations (`v1_collapsed`, `v3a_partial`, `v3 final`) using training-set KL and reconstruction diagnostics only; the test set was never used. Final settings were `30` <!-- [generator_v3.json] --> epochs, linear KL warmup to `β = 0.1` <!-- [generator_v3.json] --> over `15` <!-- [generator_v3.json] --> epochs and `50%` <!-- [generator_v3.json] --> decoder word dropout [10], plus free bits `0.15` <!-- [generator_v3.json] --> nats per latent dimension [15]. Collapse criteria (raw KL `> 0.5` <!-- [generator_v3.json] --> nats and encoded-minus-prior teacher-forced accuracy gap `> 0.05` <!-- [generator_v3.json] --> on `500` <!-- [generator_v3.json] --> train ligands) are heuristic thresholds we defined.

Each of `3` seeds generated `10,000` <!-- [generator_v3.json] --> molecules at `T = 1.0`, plus a seed-0 temperature sweep (`T = 0.8, 1.0, 1.2`). Baselines were a simplified STONED-style SELFIES mutation generator (`1–3` random substitutions, insertions, or deletions applied to train ligands; `3` seeds, `10,000` samples each) and a train-set subsample with replacement labeled *reference only*. Internal diversity used a deterministic subsample of `500` <!-- [generator_v3.json] --> unique valid molecules. FCD [16] was computed with `fcd_torch` v1.0.7 against the `generator_smiles.csv` training split, filtering and counting rare untokenizable mutated SMILES.

### 6.6 Local AutoDock Vina Preparation, Redocking, and Scoring-Power Check
Five receptors were prepared locally using `meeko` v0.8.0 [14] (`mk_prepare_receptor`, `--default_altloc A -x`, stripping `HETATM` and waters) with docking boxes spanning the co-crystal ligand `+ 10 Å` (minimum `20 Å`): `1HVR`, `1IEP` (ABL1 kinase / imatinib), `1X70`, `2B8L`, and `6LU7` (box from chain C inhibitor N3). Three UI targets unavailable locally (`1J3I`, `2NSD`, `7LI3`) explicitly raise `receptor_not_prepared` errors instead of falling back. Redocking (`scripts/prepare_receptors.py`) embedded fresh RDKit `ETKDGv3` 3D conformers from canonical SMILES, docked with AutoDock Vina v1.2.7 [6, 13] (`exhaustiveness = 8` <!-- [redocking.json] -->, `seed = 42` <!-- [redocking.json] -->), and computed element-aware Hungarian heavy-atom RMSD. Separately, `scripts/scoring_power.py` randomly selected `30` <!-- [scoring_power.json] --> local test-split complexes (`seed = 42` <!-- [scoring_power.json] -->) to measure correlation between Vina scores and experimental `pAff`.

---

## 7. Results

### 7.1 Ligand-Based `pAff` Scorer and Learning Curve
On the zero-overlap Murcko scaffold test set (`n = 992` <!-- [scorer.json] -->, `5` seeds; `docs/figures/scorer_learning_curve.png`), the train-mean baseline yielded RMSE `1.8659` <!-- [scorer.json] --> and MAE `1.5088` <!-- [scorer.json] -->. RandomForest achieved Pearson `r = 0.5669 ± 0.0034` <!-- [scorer.json] -->, Spearman `ρ = 0.5596 ± 0.0034` <!-- [scorer.json] -->, RMSE `1.5407 ± 0.0041` <!-- [scorer.json] -->, and MAE `1.2248 ± 0.0027` <!-- [scorer.json] -->, exceeding the ligand-only MLP (`r = 0.5218 ± 0.0077` <!-- [scorer.json] -->, `ρ = 0.4968 ± 0.0096` <!-- [scorer.json] -->, RMSE `1.5930 ± 0.0174` <!-- [scorer.json] -->, MAE `1.2610 ± 0.0108` <!-- [scorer.json] -->). On seed `42` <!-- [statistical_analysis_v2.json] -->, RandomForest 95% bootstrap CIs were RMSE `[1.4750, 1.6087]` <!-- [statistical_analysis_v2.json] --> and Pearson `r` `[0.5205, 0.6063]` <!-- [statistical_analysis_v2.json] -->; molecule-level paired Wilcoxon testing of absolute errors versus the train-mean baseline produced `W = 139770.5` <!-- [statistical_analysis_v2.json] --> (`p = 3.984e-32` <!-- [statistical_analysis_v2.json] -->).

| Model | Train Fraction (`n`) | Pearson `r` | Spearman `ρ` | RMSE | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Train-mean baseline | 100% (`7,971` <!-- [split_report.json] -->) | N/A | N/A | `1.8659` <!-- [scorer.json] --> | `1.5088` <!-- [scorer.json] --> |
| RandomForest | 25% (`1,993` <!-- [learning_curve.json] -->) | `0.5090 ± 0.0103` <!-- [learning_curve.json] --> | `0.5049 ± 0.0156` <!-- [learning_curve.json] --> | `1.6155 ± 0.0162` <!-- [learning_curve.json] --> | `1.2877 ± 0.0127` <!-- [learning_curve.json] --> |
| RandomForest | 50% (`3,986` <!-- [learning_curve.json] -->) | `0.5423 ± 0.0087` <!-- [learning_curve.json] --> | `0.5351 ± 0.0101` <!-- [learning_curve.json] --> | `1.5725 ± 0.0058` <!-- [learning_curve.json] --> | `1.2508 ± 0.0095` <!-- [learning_curve.json] --> |
| RandomForest | 100% (`7,971` <!-- [learning_curve.json] -->) | `0.5669 ± 0.0034` <!-- [learning_curve.json] --> | `0.5596 ± 0.0034` <!-- [learning_curve.json] --> | `1.5407 ± 0.0041` <!-- [learning_curve.json] --> | `1.2248 ± 0.0027` <!-- [learning_curve.json] --> |
| Ligand-only MLP | 25% (`1,993` <!-- [learning_curve.json] -->) | `0.4393 ± 0.0319` <!-- [learning_curve.json] --> | `0.4277 ± 0.0432` <!-- [learning_curve.json] --> | `1.7078 ± 0.0632` <!-- [learning_curve.json] --> | `1.3514 ± 0.0396` <!-- [learning_curve.json] --> |
| Ligand-only MLP | 50% (`3,986` <!-- [learning_curve.json] -->) | `0.4836 ± 0.0239` <!-- [learning_curve.json] --> | `0.4693 ± 0.0246` <!-- [learning_curve.json] --> | `1.6536 ± 0.0380` <!-- [learning_curve.json] --> | `1.2909 ± 0.0291` <!-- [learning_curve.json] --> |
| Ligand-only MLP | 100% (`7,971` <!-- [learning_curve.json] -->) | `0.5218 ± 0.0077` <!-- [learning_curve.json] --> | `0.4968 ± 0.0096` <!-- [learning_curve.json] --> | `1.5930 ± 0.0174` <!-- [learning_curve.json] --> | `1.2610 ± 0.0108` <!-- [learning_curve.json] --> |

Performance improved monotonically with training fraction for both models without fully plateauing, indicating that dataset size and representation limit ligand-only accuracy on unseen scaffolds.

### 7.2 Split Comparison (E1)
Figure `docs/figures_v3/split_comparison.png` summarizes how dramatically split design shifts measured affinity-prediction performance across the identical `9,960` <!-- [split_report.json] --> complexes. On the random row split (`7,968` <!-- [split_comparison.json] -->/`996` <!-- [split_comparison.json] -->/`996` <!-- [split_comparison.json] -->), `232` <!-- [split_comparison.json] --> unique canonical SMILES (`288` <!-- [split_comparison.json] --> test rows) and `314` <!-- [split_comparison.json] --> unique non-empty scaffolds (`602` <!-- [split_comparison.json] --> test rows) leaked from train into test. On the protein-cluster proxy split (`7,970` <!-- [split_comparison.json] -->/`994` <!-- [split_comparison.json] -->/`996` <!-- [split_comparison.json] -->; `2,279` <!-- [split_comparison.json] --> clusters at 3-mer Jaccard `>= 0.15` <!-- [split_comparison.json] -->), `146` <!-- [split_comparison.json] --> unique SMILES (`204` <!-- [split_comparison.json] --> test rows) and `145` <!-- [split_comparison.json] --> scaffolds (`416` <!-- [split_comparison.json] --> test rows) still overlapped.

| Split | Model | Pearson `r` | Spearman `ρ` | RMSE | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Random row | RF | `0.7088 ± 0.0021` <!-- [split_comparison.json] --> | `0.7035 ± 0.0029` <!-- [split_comparison.json] --> | `1.3891 ± 0.0038` <!-- [split_comparison.json] --> | `1.0625 ± 0.0028` <!-- [split_comparison.json] --> |
| Random row | MLP | `0.7135 ± 0.0018` <!-- [split_comparison.json] --> | `0.7069 ± 0.0022` <!-- [split_comparison.json] --> | `1.3853 ± 0.0096` <!-- [split_comparison.json] --> | `1.0434 ± 0.0058` <!-- [split_comparison.json] --> |
| Murcko scaffold | RF | `0.5669 ± 0.0034` <!-- [split_comparison.json] --> | `0.5596 ± 0.0034` <!-- [split_comparison.json] --> | `1.5407 ± 0.0041` <!-- [split_comparison.json] --> | `1.2248 ± 0.0027` <!-- [split_comparison.json] --> |
| Murcko scaffold | MLP | `0.5264 ± 0.0076` <!-- [split_comparison.json] --> | `0.5079 ± 0.0101` <!-- [split_comparison.json] --> | `1.5896 ± 0.0102` <!-- [split_comparison.json] --> | `1.2561 ± 0.0082` <!-- [split_comparison.json] --> |
| Protein-cluster proxy | RF | `0.5012 ± 0.0036` <!-- [split_comparison.json] --> | `0.5018 ± 0.0036` <!-- [split_comparison.json] --> | `1.5491 ± 0.0034` <!-- [split_comparison.json] --> | `1.2464 ± 0.0028` <!-- [split_comparison.json] --> |
| Protein-cluster proxy | MLP | `0.4410 ± 0.0142` <!-- [split_comparison.json] --> | `0.4403 ± 0.0202` <!-- [split_comparison.json] --> | `1.6751 ± 0.0346` <!-- [split_comparison.json] --> | `1.3233 ± 0.0295` <!-- [split_comparison.json] --> |

Random splitting inflated Pearson `r` by `+0.1419` <!-- [split_comparison.json] --> (RF) and `+0.1871` <!-- [split_comparison.json] --> (MLP) relative to scaffold splitting, and by `+0.2076` <!-- [split_comparison.json] --> (RF) and `+0.2725` <!-- [split_comparison.json] --> (MLP) relative to protein-cluster splitting. Note that the minor gap between the E1 scaffold MLP (`0.5264` <!-- [split_comparison.json] -->) and `scorer.json` MLP (`0.5218` <!-- [scorer.json] -->) arises from E1 selecting `hidden = 256, weight_decay = 0.0005, max_epochs = 40` on validation rather than `hidden = 512, weight_decay = 0.001, max_epochs = 60`.

### 7.3 Charge-Standardization Sensitivity (E2)
RDKit standardization (`LargestFragmentChooser`, `Uncharger`, `TautomerEnumerator`) changed `7,484` of `9,960` main rows (`75.14%` <!-- [standardized/standardization_report.json] -->; `0` <!-- [standardized/standardization_report.json] --> failures) and reduced non-zero net formal charge from `6,041` <!-- [standardized/standardization_report.json] --> to `140` <!-- [standardized/standardization_report.json] --> (`9,820` <!-- [standardized/standardization_report.json] --> neutral). Newly created within-split duplicates dropped totaled `101` <!-- [standardized/standardization_report.json] -->/`4` <!-- [standardized/standardization_report.json] -->/`6` <!-- [standardized/standardization_report.json] --> (train/val/test). Resolving cross-split collisions moved `512` <!-- [standardized/standardization_report.json] --> val rows and `151` <!-- [standardized/standardization_report.json] --> test rows into train, changing split sizes to **`8,533` <!-- [standardized/standardization_report.json] --> / `481` <!-- [standardized/standardization_report.json] --> / `835` <!-- [standardized/standardization_report.json] -->** (`835` of `992` original test rows retained). In `generator_smiles.csv` (`11,454` <!-- [standardized/standardization_report.json] --> input), `7,813` <!-- [standardized/standardization_report.json] --> changed, yielding **`9,467` <!-- [standardized/standardization_report.json] --> / `783` <!-- [standardized/standardization_report.json] --> / `1,020` <!-- [standardized/standardization_report.json] -->** (`11,270` <!-- [standardized/standardization_report.json] --> total).

| Metric | Original (`results_v2`) | Standardized (`results_v3/standardized`) |
| --- | ---: | ---: |
| RF Pearson `r` / RMSE | `0.5669 ± 0.0034` <!-- [scorer.json] --> / `1.5407 ± 0.0041` <!-- [scorer.json] --> | `0.5485 ± 0.0060` <!-- [standardized/scorer.json] --> / `1.5511 ± 0.0069` <!-- [standardized/scorer.json] --> |
| MLP Pearson `r` / RMSE | `0.5218 ± 0.0077` <!-- [scorer.json] --> / `1.5930 ± 0.0174` <!-- [scorer.json] --> | `0.4903 ± 0.0139` <!-- [standardized/scorer.json] --> / `1.6534 ± 0.0295` <!-- [standardized/scorer.json] --> |
| VAE raw KL / gap | `8.1492` <!-- [generator_v3.json] --> / `0.0910` <!-- [generator_v3.json] --> | `8.2027` <!-- [standardized/generator_v3.json] --> / `0.0996` <!-- [standardized/generator_v3.json] --> |
| VAE validity / uniqueness | `0.9998 ± 0.0000` <!-- [generator_v3.json] --> / `0.9918 ± 0.0022` <!-- [generator_v3.json] --> | `0.9999 ± 0.0001` <!-- [standardized/generator_v3.json] --> / `0.9936 ± 0.0014` <!-- [standardized/generator_v3.json] --> |
| VAE novelty / scaffold nov. | `0.9976 ± 0.0006` <!-- [generator_v3.json] --> / `0.9855 ± 0.0008` <!-- [generator_v3.json] --> | `0.9976 ± 0.0001` <!-- [standardized/generator_v3.json] --> / `0.9860 ± 0.0009` <!-- [standardized/generator_v3.json] --> |
| VAE IntDiv / QED / SA | `0.9189 ± 0.0021` <!-- [generator_v3.json] --> / `0.4153 ± 0.0108` <!-- [generator_v3.json] --> / `4.9313 ± 0.0196` <!-- [generator_v3.json] --> | `0.9157 ± 0.0018` <!-- [standardized/generator_v3.json] --> / `0.4284 ± 0.0066` <!-- [standardized/generator_v3.json] --> / `4.6691 ± 0.0788` <!-- [standardized/generator_v3.json] --> |
| VAE FCD / STONED-style FCD | `13.4986 ± 0.1146` <!-- [standard_metrics.json] --> / `7.1995 ± 0.0425` <!-- [standard_metrics.json] --> | `16.0480 ± 0.3407` <!-- [standardized/standard_metrics.json] --> / `8.5711 ± 0.0636` <!-- [standardized/standard_metrics.json] --> |
| VAE Lipinski / Veber | `0.8407 ± 0.0354` <!-- [standard_metrics.json] --> / `0.7689 ± 0.0222` <!-- [standard_metrics.json] --> | `0.8220 ± 0.0127` <!-- [standardized/standard_metrics.json] --> / `0.7754 ± 0.0161` <!-- [standardized/standard_metrics.json] --> |
| VAE PAINS / Brenk clean | `0.9704 ± 0.0010` <!-- [standard_metrics.json] --> / `0.1949 ± 0.0107` <!-- [standard_metrics.json] --> | `0.9680 ± 0.0024` <!-- [standardized/standard_metrics.json] --> / `0.2007 ± 0.0042` <!-- [standardized/standard_metrics.json] --> |
| VAE SNN to train | `0.2367 ± 0.0034` <!-- [standard_metrics.json] --> | `0.2365 ± 0.0049` <!-- [standardized/standard_metrics.json] --> |

*Split-size caveat:* Because cross-split collisions moved into train, the standardized test set (`835` rows) differs from the original (`992` rows); differences should be interpreted as sensitivity rather than a strictly paired comparison. Uncharging improved mean SA (`4.9313` → `4.6691`, and train reference SA dropped from `3.6335` to `3.1773` <!-- [standardized/generator_v3.json] -->), while FCD worsened for both the VAE (`13.4986` → `16.0480`) and STONED-style mutation (`7.1995` → `8.5711`).

### 7.4 VAE Posterior Collapse Ablation
Figure `docs/figures/collapse_ablation.png` tracks three training variants:

| Variant | Raw KL (nats) | `z`-vs-Prior Gap | Validity | Uniqueness | QED | SA | Collapse Criteria Met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v1_collapsed` (3 seeds) | `0.0100–0.0114` <!-- [v1_collapsed/generator.json] --> | not measured | `0.9998 ± 0.0003` <!-- [v1_collapsed/generator.json] --> | `0.9759 ± 0.0086` <!-- [v1_collapsed/generator.json] --> | `0.4358 ± 0.0168` <!-- [v1_collapsed/generator.json] --> | `4.7169 ± 0.0678` <!-- [v1_collapsed/generator.json] --> | not met |
| `v3a_partial` (seed 0) | `2.3571` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.0283` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9997` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9916` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.4010` <!-- [v3a_partial/v3a_diagnostics.json] --> | `4.8523` <!-- [v3a_partial/v3a_diagnostics.json] --> | not met |
| `v3 final` (3 seeds) | `8.1492` <!-- [generator_v3.json] --> | `0.0910` <!-- [generator_v3.json] --> | `0.9998 ± 0.0000` <!-- [generator_v3.json] --> | `0.9918 ± 0.0022` <!-- [generator_v3.json] --> | `0.4153 ± 0.0108` <!-- [generator_v3.json] --> | `4.9313 ± 0.0196` <!-- [generator_v3.json] --> | met |

Latent interpolation (`docs/figures/interpolation_example.png`) across `20` pairs yielded `1.0000` <!-- [interpolation_v3.json] --> greedy validity with `20/20` <!-- [interpolation_v3.json] --> changing paths. Note that the `0.0910` accuracy gap is modest and the collapse thresholds (`KL > 0.5`, `gap > 0.05`) are heuristic definitions.

### 7.5 Generation vs. Simplified STONED-Style Baseline and Standard Metrics
Comparing `v3 final` directly against STONED-style mutation reveals clear trade-offs on both sides (Figures `docs/figures/property_distributions.png` and `docs/figures/chemical_space_tsne.png`). Relative to STONED-style mutation, `v3 final` scored higher on **validity** (`0.9998 ± 0.0000` <!-- [generator_v3.json] --> vs `0.9883 ± 0.0006` <!-- [generator_v3.json] -->), **scaffold novelty** (`0.9855 ± 0.0008` <!-- [generator_v3.json] --> vs `0.9081 ± 0.0026` <!-- [generator_v3.json] -->), **uniqueness** (`0.9918 ± 0.0022` <!-- [generator_v3.json] --> vs `0.9878 ± 0.0012` <!-- [generator_v3.json] -->), **QED** (`0.4153 ± 0.0108` <!-- [generator_v3.json] --> vs `0.3887 ± 0.0017` <!-- [generator_v3.json] -->), **KL(QED)** (`0.0587` <!-- [generator_v3.json] --> vs `0.0986` <!-- [generator_v3.json] -->), and **Brenk-clean rate** (`19.49%` <!-- [standard_metrics.json] --> vs `15.95%` <!-- [standard_metrics.json] -->). Conversely, STONED-style mutation scored better on **FCD** (`7.1995 ± 0.0425` <!-- [standard_metrics.json] --> vs `13.4986 ± 0.1146` <!-- [standard_metrics.json] -->; `v1_collapsed` was `10.7208 ± 0.1837` <!-- [standard_metrics.json] -->; STONED dropped `2`, `4`, and `6` untokenizable SMILES), **SNN to train** (`0.3776 ± 0.0063` <!-- [standard_metrics.json] --> vs `0.2367 ± 0.0034` <!-- [standard_metrics.json] -->), **internal diversity** (`0.9264 ± 0.0006` <!-- [generator_v3.json] --> vs `0.9189 ± 0.0021` <!-- [generator_v3.json] -->), **KL(MW)** (`0.2710` <!-- [generator_v3.json] --> vs `0.2986` <!-- [generator_v3.json] -->), and **KL(LogP)** (`0.0781` <!-- [generator_v3.json] --> vs `0.1690` <!-- [generator_v3.json] -->). Mean SA was comparable (`4.9313` vs `4.9836`).

Both synthetic methods trailed real training ligands substantially on QED (`0.4797` <!-- [generator_v3.json] -->), SA (`3.6335` <!-- [generator_v3.json] -->), and Brenk-clean rate (`56.09%` <!-- [standard_metrics.json] -->). Although `v3 final` showed higher Lipinski Ro5 (`0.8407` <!-- [standard_metrics.json] --> vs `0.7115` <!-- [standard_metrics.json] -->), Veber (`0.7689` <!-- [standard_metrics.json] --> vs `0.7303` <!-- [standard_metrics.json] -->), and PAINS-clean (`0.9704` <!-- [standard_metrics.json] --> vs `0.9556` <!-- [standard_metrics.json] -->) rates than the training reference, generated molecules are markedly smaller (MW `316.49` <!-- [standard_metrics.json] --> vs `396.93` <!-- [standard_metrics.json] --> Da; TPSA `87.02` <!-- [standard_metrics.json] --> vs `114.39` <!-- [standard_metrics.json] --> Å²) and `60.0%` of training ligands are formally charged, so higher pass rates are not evidence of better medicinal chemistry.

### 7.6 Redocking and Scoring-Power Check
Fresh-conformer native redocking (`docs/figures/redocking_rmsd.png`) passed `< 2.0 Å` on `4` of `5` targets: `1X70` (`0.4770 Å` <!-- [redocking.json] -->, `-9.106` <!-- [redocking.json] --> kcal/mol), `1IEP` (`0.8593 Å` <!-- [redocking.json] -->, `-12.460` <!-- [redocking.json] --> kcal/mol), `2B8L` (`1.1665 Å` <!-- [redocking.json] -->, `-10.860` <!-- [redocking.json] --> kcal/mol), and `1HVR` (`1.9828 Å` <!-- [redocking.json] -->, `-10.770` <!-- [redocking.json] --> kcal/mol; `46` crystal vs `48` docked heavy atoms). Covalent `6LU7` failed (`4.0306 Å` <!-- [redocking.json] -->, `-7.673` <!-- [redocking.json] --> kcal/mol).

In the 30-complex scoring-power probe, `24` <!-- [scoring_power.json] --> completed and `6` <!-- [scoring_power.json] --> timed out (`4prb`, `2ndg`, `1nzl`, `2lo6`, `2p3a`, `4zhm`). Vina scores exhibited a weak, non-significant correlation with experimental `pAff`: Pearson `r = -0.3337` <!-- [scoring_power.json] --> (`p = 0.1111` <!-- [scoring_power.json] -->) and Spearman `ρ = -0.1574` <!-- [scoring_power.json] --> (`p = 0.4626` <!-- [scoring_power.json] -->).

---

## 8. Positioning by Task Scope

The table below compares **task scope** rather than benchmark performance. None of the external methods listed below were executed on MOL-X data except our simplified STONED-style mutation baseline.

| Method / Resource | Primary Task | What It Contributes | Boundary Relative to This Study |
| --- | --- | --- | --- |
| SMILES VAE [1] | Continuous latent-space molecular generation | Pioneered joint VAE + property prediction over SMILES | Not re-run here; MOL-X uses SELFIES rather than SMILES |
| SELFIES [2] | Robust molecular string representation | Guarantees near-100% syntactic valence validity | Representation grammar only, not a complete discovery pipeline |
| STONED [3] | Mutation-based SELFIES exploration | Fast training-free chemical traversal baseline | Only a simplified SELFIES mutation variant was run in MOL-X |
| REINVENT [VERIFY] | Goal-directed RL molecular generation | Policy-gradient optimization of target objectives | Not benchmarked on MOL-X due to CPU compute scope |
| GuacaMol / MOSES [4, 5] | Standardized generative benchmarking | Canonical evaluation metrics (FCD, SNN, IntDiv, novelty) | Provides metric definitions; MOL-X uses PDBbind instead of ZINC/ChEMBL |
| AutoDock Vina [6, 13] | Empirical protein–ligand docking | Open-source pose search and scoring function | External tool invoked locally; non-covalent only |
| **MOL-X (this study)** | Reproducible diagnostic prototype | Separates split leakage, scorer, collapse, FCD/Brenk, and docking checks | Small CPU baseline; no wet-lab validation or new generative method |

---

## 9. Discussion

Three core conclusions are supported directly by the evidence gathered here. First, **split design dominates apparent ligand-only accuracy**: moving from random row splitting (`r = 0.7088` RF, `0.7135` MLP) to zero-overlap Bemis–Murcko scaffold splitting (`0.5669`, `0.5264`) and protein-cluster proxy splitting (`0.5012`, `0.4410`) eliminated more than `0.20` Pearson `r` units of optimistic inflation. Second, **satisfying heuristic posterior-collapse thresholds does not guarantee better chemical fidelity**: anti-collapse regularization raised KL and latent usage while worsening FCD (`10.72` → `13.50`), Brenk-clean rate (`25.59%` → `19.49%`), and SNN (`0.2806` → `0.2367`). We did not test why fidelity decreased; one hypothesis is that stronger latent regularization trades reconstruction fidelity for latent use. Third, **docking pose recovery and affinity ranking are distinct properties**: four of five locally prepared receptors passed `< 2.0 Å` redocking, yet Vina scores correlated weakly and non-significantly (`r = -0.3337`, `p = 0.1111`) with experimental `pAff` across `24` test complexes.

Separating metrics across independent tables was essential for catching failure modes that single headline scores obscure. Reporting only SELFIES validity (`0.9998`), near-complete novelty (`0.9976`), and Lipinski pass rate (`0.8407`) would have painted `v3 final` as successful, whereas inspecting FCD, SNN, Brenk alerts, and MW distributions revealed substantial drift away from real PDBbind chemistry.

For future student or lab iterations, three concrete steps merit priority: (1) adding genuine protein-pocket features (or 3D equivariant encoders) to replace the ligand-only scorer, (2) evaluating stronger goal-directed baselines (GraphGA, REINVENT) on standardized, charge-neutralized splits built with alignment-based protein clustering (MMseqs2/CD-HIT), and (3) considering wet-lab testing **only** after supervisor review confirms candidate novelty, synthetic accessibility, selectivity, and safety margins.

---

## 10. Limitations

1. **Weak docking scoring-power evidence:** Vina scores correlated weakly and non-significantly (`r = -0.3337`, `p = 0.1111`, `n = 24`), and `6` of `30` complexes timed out.
2. **Covalent redocking failure (`6LU7`):** Non-covalent Vina failed to recover covalent inhibitor N3 (`4.0306 Å`).
3. **`1HVR` heavy-atom count mismatch:** Crystal vs. docked heavy atoms differed (`46` vs `48`).
4. **Incomplete receptor coverage & stripped cofactors:** Three UI targets (`1J3I`, `2NSD`, `7LI3`) are absent locally; `meeko` stripped waters, ions, and cofactors.
5. **Acyclic molecules restricted to train:** All `962` empty-scaffold rows reside in `train`, so scaffold-split validation/test covers cyclic scaffolds only.
6. **Protein-cluster proxy limitation (E1):** Clustering used greedy `3`-mer Jaccard `>= 0.15` on longest-chain `SEQRES` sequences, **not** alignment-based sequence identity; `146` SMILES (`204` test rows) and `145` scaffolds (`416` test rows) still overlapped between train and test.
7. **Standardization split-size shift (E2):** Moving cross-split collisions into train changed split sizes (`8,533/481/835` vs `7,971/997/992`), so E2 comparisons are not strictly paired.
8. **Protonation states in primary dataset:** `60.0%` (`4,779/7,971`) of original `train.csv` ligands carry non-zero formal charge affecting QED, SA, and rule-based filters.
9. **Ligand-only scorer & duplicate SMILES:** Ignoring pocket coordinates prevents target conditioning; `1,758` duplicate SMILES rows occur within original `train.csv` across different proteins.
10. **Small CPU-trained VAE & missing strong baselines:** QED, SA, FCD, SNN, and Brenk pass rates lag real ligands and/or STONED-style mutation. GraphGA, REINVENT, and JT-VAE were not executed, and `v3a_partial` was run on seed 0 only.
11. **Extreme affinity outliers:** `24` entries with `pAff > 12.0` remain in the main dataset for transparency.
12. **Demo web UI separation:** `backend/app/utils/generator.py` uses a demo-only 30-scaffold tabular VAE rather than the benchmarked SELFIES GRU VAE.
13. **No experimental validation:** All results are purely computational.

---

## 11. Conclusion

MOL-X provides a narrow, auditable computational baseline demonstrating how strict curation, zero-overlap scaffold splitting, multi-seed reporting, and separated diagnostic metrics expose failure modes routinely masked in small drug-discovery prototypes. On PDBbind v2020R1, random splitting inflated affinity correlations by over `0.20` Pearson `r` units relative to protein-cluster proxy splitting; anti-collapse regularization mitigated posterior collapse by heuristic criteria while worsening FCD and Brenk-clean rates; and local Vina redocking succeeded on `4` of `5` targets despite weak scoring-power correlation (`r = -0.3337`, `p = 0.1111`). No claim of therapeutic utility or competitive generative quality is made.

---

## 12. Statements

- **Data and Code Availability:** Scripts, figures (`docs/figures/`, `docs/figures_v3/`), and raw JSON/CSV artifacts (`scripts/results_v2/`, `scripts/results_v3/`) are available under the MIT License at https://github.com/reyashwanthreddy343-byte/MOL-X. Raw PDBbind v2020R1 structures are not redistributed and must be obtained from the PDBbind+ portal.
- **Author Contributions (CRediT):** **Mandadi Yeshwanth Reddy:** Software, Methodology, Data curation, Formal analysis, Writing - original draft. **Madichetty Manoj Srivathsal:** Resources, Validation, Investigation, Writing - review and editing.
- **Funding:** [AUTHORS CONFIRM]
- **Competing Interests:** [AUTHORS CONFIRM]
- **Ethics:** This is a purely computational study using publicly documented datasets; it involved no wet-lab experiments, no human subjects, and no animal subjects.
- **AI-Use Disclosure:** AI assistants (Claude, Gemini through the Antigravity IDE) were used to draft and refactor code, run analyses and edit the manuscript. The authors reviewed the outputs and verified every reported number against saved result files. [AUTHORS CONFIRM]
- **Acknowledgments:** We thank Penda Rakshita Yadhav, Laksh Kumar, and Narepalem Preethi for their support, and Prof. Balarama Murthy *[designation TBD]* for supervision.

---

## 13. References

1. Gómez-Bombarelli R, Wei JN, Duvenaud D, et al. Automatic chemical design using a data-driven continuous representation of molecules. *ACS Central Science*. 2018;4(2):268–276.
2. Krenn M, Häse F, Nigam A, Friederich P, Aspuru-Guzik A. Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation. *Machine Learning: Science and Technology*. 2020;1(4):045024.
3. Nigam A, Pollice R, Krenn M, dos Passos Gomes G, Aspuru-Guzik A. Beyond generative models: superfast traversal, optimization, novelty, exploration and discovery (STONED) algorithm for molecules using SELFIES. *Chemical Science*. 2021;12(20):7079–7090.
4. Brown N, Fiscato M, Segler MHS, Vaucher AC. GuacaMol: Benchmarking models for de novo molecular design. *Journal of Chemical Information and Modeling*. 2019;59(3):1096–1108.
5. Polykovskiy D, Zhebrak A, Sanchez-Lengeling B, et al. Molecular Sets (MOSES): A benchmarking platform for molecular generation models. *Frontiers in Pharmacology*. 2020;11:565644.
6. Trott O, Olson AJ. AutoDock Vina: Improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. *Journal of Computational Chemistry*. 2010;31(2):455–461.
7. Liu Z, Su M, Han L, et al. Forging the basis for developing protein–ligand interaction scoring functions. *Accounts of Chemical Research*. 2017;50(2):302–309.
8. Bickerton GR, Paolini GV, Besnard J, Murchison S, Hopkins AL. Quantifying the chemical beauty of drugs. *Nature Chemistry*. 2012;4(2):90–98.
9. Ertl P, Schuffenhauer A. Estimation of synthetic accessibility score of drug-like molecules based on molecular complexity and fragment contributions. *Journal of Cheminformatics*. 2009;1:8.
10. Bowman SR, Vilnis L, Vinyals O, Dai AM, Jozefowicz R, Bengio S. Generating sentences from a continuous space. *Proceedings of the 20th SIGNLL Conference on Computational Natural Language Learning (CoNLL)*. 2016:10–21. [VERIFY]
11. Bemis GW, Murcko MA. The properties of known drugs. 1. Molecular frameworks. *Journal of Medicinal Chemistry*. 1996;39(15):2887–2893.
12. Kingma DP, Welling M. Auto-encoding variational Bayes. *International Conference on Learning Representations (ICLR)*. 2014. [VERIFY]
13. Eberhardt J, Santos-Martins D, Tillack AF, Forli S. AutoDock Vina 1.2.0: New docking methods, expanded force field, and Python bindings. *Journal of Chemical Information and Modeling*. 2021;61(8):3891–3898. [VERIFY]
14. Forli Lab. Meeko: preparation of small molecules for AutoDock (v0.8.0). GitHub, forlilab/meeko.
15. Kingma DP, Salimans T, Jozefowicz R, Chen X, Sutskever I, Welling M. Improved variational inference with inverse autoregressive flow. *Advances in Neural Information Processing Systems (NeurIPS)*. 2016;29:4743–4751. [VERIFY]
16. Preuer K, Renz P, Unterthiner T, Hochreiter S, Klambauer G. Fréchet ChemNet Distance: A metric for generative models for molecules in drug discovery. *Journal of Chemical Information and Modeling*. 2018;58(9):1736–1741. [VERIFY]
17. Baell JB, Holloway GA. New substructure filters for removal of pan assay interference compounds (PAINS) from screening libraries and for their exclusion in bioassays. *Journal of Medicinal Chemistry*. 2010;53(7):2719–2740. [VERIFY]
18. Brenk R, Schipani A, James D, et al. Lessons learnt from assembling screening libraries for drug discovery for neglected diseases. *ChemMedChem*. 2008;3(3):435–444. [VERIFY]
19. Lipinski CA, Lombardo F, Dominy BW, Feeney PJ. Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings. *Advanced Drug Delivery Reviews*. 2001;46(1–3):3–26. [VERIFY]
20. Veber DF, Johnson SR, Cheng HY, Smith BR, Ward KW, Kopple KD. Molecular properties that influence the oral bioavailability of drug candidates. *Journal of Medicinal Chemistry*. 2002;45(12):2615–2623. [VERIFY]
