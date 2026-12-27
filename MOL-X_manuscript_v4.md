# Scaffold-Split Diagnostic Benchmarking of a SELFIES Variational Autoencoder, Ligand-Based Affinity Scoring, and Vina Redocking on PDBbind

**Mandadi Yeshwanth Reddy**¹\*, **Madichetty Manoj Srivathsal**¹

¹Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India  
\*Corresponding author: `reyashwanthreddy343@gmail.com`  
Repository: https://github.com/reyashwanthreddy343-byte/MOL-X  
License: MIT

---

## Abstract

**Background:** Small computational drug-discovery pipelines routinely combine molecular generation, affinity scoring, and docking, yet are prone to data leakage from random splits, posterior collapse in sequence variational autoencoders (VAEs), and metric conflation.

**Methods:** We built MOL-X, a CPU-reproducible diagnostic pipeline on PDBbind v2020R1 using 9,960 exact Kd/Ki complexes split by Bemis–Murcko scaffold (7,971 train, 997 validation, 992 test) with zero-overlap checks. We compared random, scaffold, and protein-cluster proxy splits (E1), tested RDKit charge/tautomer standardization (E2), trained ligand-only RandomForest and multilayer perceptron (MLP) affinity models (5 seeds), mitigated posterior collapse in a SELFIES GRU VAE across three iterations (3 seeds, 10,000 samples/seed) against a simplified STONED-style baseline, and executed local AutoDock Vina v1.2.7 redocking and scoring-power checks.

**Results:** On the scaffold split, RandomForest reached *r* = 0.5669 ± 0.0034 (RMSE = 1.5407 vs 1.8659 train-mean), exceeding the MLP (*r* = 0.5218 ± 0.0077). Random splitting inflated RandomForest *r* to 0.7088 ± 0.0021; protein-cluster proxy splitting lowered it to 0.5012 ± 0.0036. Anti-collapse regularization raised VAE KL from 0.0100–0.0114 to 8.1492 nats (gap 0.0910) with validity 0.9998 and scaffold novelty 0.9855, yet worsened Fréchet ChemNet Distance (13.4986 vs 7.1995 STONED-style); only 19.49% passed Brenk alerts (real: 56.09%). Redocking passed < 2.0 Å on 4 of 5 complexes; Vina scoring power was non-significant (*r* = -0.3337, *p* = 0.1111, *n* = 24).

**Conclusions:** Separating evaluation dimensions exposes failure modes hidden by headline validity, novelty, or random-split scores. No wet-lab validation is claimed.

**Keywords:** PDBbind; scaffold split; data leakage; SELFIES variational autoencoder; posterior collapse; charge standardization; AutoDock Vina; reproducible benchmarking

---

## Plain-Language Summary

Many medicines work by fitting into a small pocket on a disease-related protein, like a key fitting a lock. The protein is called a drug target, the chemical molecule is a ligand, and how tightly they stick together is binding affinity. Stronger binding often helps a medicine work at lower doses, though safe drugs must also dissolve, reach cells, and be practical to manufacture.

MOL-X is an open computer testbed built on public experimental records of protein–ligand pairs. It examines three separate tasks: predicting binding strength from a molecule's chemical structure alone, inventing new candidate molecule strings with a neural network, and testing whether a docking program places a known molecule back into its original pocket. Our results reveal both modest successes and clear failures, showing why common shortcuts can make models look far stronger than they truly are. This study performs no laboratory experiments and proves no molecule is effective.

---

## 1. Introduction

Open-source computational drug-discovery prototypes increasingly bundle three tasks into a single pipeline: generating candidate small molecules, predicting protein–ligand binding affinity, and docking ligands into three-dimensional (3D) binding pockets. Although accessible implementations lower the barrier to entering cheminformatics, they frequently conceal three recurring failure modes. First, **data leakage** arises when protein–ligand rows are split randomly between training and test sets, placing identical ligands and close analogues in both partitions and inflating apparent predictive accuracy [1–5]. Second, **posterior collapse** occurs in autoregressive sequence variational autoencoders (VAEs) when the decoder generates syntactically valid strings using local grammar alone while ignoring its latent variable, turning the model into an unconditional sequence generator [12–16]. Third, **metric conflation** treats syntactic validity, novelty, or rule-based drug-likeness pass rates as proxies for binding potency or experimental readiness [21–23].

Community benchmarks such as MoleculeNet [6], Therapeutics Data Commons (TDC) [7], GuacaMol [21], MOSES [22], and CASF-2016 [2] have established rigorous evaluation standards for individual tasks. Yet lightweight student and academic pipelines that combine all three tasks on PDBbind [1] rarely audit split leakage, charge states, posterior collapse, distribution fidelity, and docking validity together under one traceable protocol.

The central research question of this study is: **When a CPU-feasible, open-source molecular-discovery pipeline is rebuilt on exact experimental PDBbind v2020R1 affinities with leakage-audited splits and separated metrics, what does each component actually achieve, and where does it fail?**

Six supporting research questions guide the evaluation:
- **RQ1 (Affinity baseline):** Under a zero-overlap Bemis–Murcko scaffold split, how accurately do ligand-only RandomForest and MLP models predict experimental pAff relative to a train-mean baseline?
- **RQ2 (Split leakage):** How much do random row splits inflate apparent accuracy compared with scaffold and protein-cluster proxy splits on the exact same cohort?
- **RQ3 (Charge standardization):** How strongly does RDKit standardization (largest fragment, uncharging, canonical tautomerization) alter dataset overlap, scorer accuracy, and generative distribution metrics?
- **RQ4 (Posterior collapse):** Can combining free bits, KL warmup, and decoder word dropout satisfy explicit latent-usage criteria in a SELFIES GRU VAE, and how does that affect distribution fidelity?
- **RQ5 (Baseline comparison):** On identical seeds and sample sizes, where does the trained VAE improve upon or fall behind a simplified STONED-style mutation baseline and real training ligands?
- **RQ6 (Docking validity):** With local `meeko` receptor preparation and no silent fallbacks, which native ligands redock within 2.0 Å from fresh conformers, and how strongly do Vina scores correlate with experimental pAff?

This study makes four verifiable contributions: (1) a leakage-audited PDBbind v2020R1 curation pipeline separating exact Kd/Ki from IC50 records; (2) controlled split-comparison (E1) and charge-standardization sensitivity (E2) experiments; (3) an archived posterior-collapse ablation linking latent-usage diagnostics directly to Fréchet ChemNet Distance (FCD) and Brenk alerts; and (4) complete number-to-source traceability in Supplementary Table S1.

**Explicit boundaries:** MOL-X introduces no new neural architecture, does not compare empirically against GraphGA [18], REINVENT [19], or JT-VAE [20], makes no claim of therapeutic utility, and reports zero wet-lab validation. The companion web application uses a separate demo-only 30-scaffold lookup generator.

---

## 2. Domain Foundations

Every computational method in this paper operates on chemical assumptions about bonding, charge, shape, and experimental measurement. This section introduces those foundations from first principles before discussing model outputs. Figure 1 summarizes how a 3D protein–ligand complex branches into separated 2D and 3D computational inputs.

### 2.1 Drug Targets, Binding Pockets, Ligands, PDB, and PDBbind
Cells perform most biochemical work using proteins—folded chains of amino acids whose 3D geometry forms cavities and grooves called **binding pockets**. A **drug target** is a protein whose biological activity a therapy seeks to modulate, such as blocking a viral protease or inhibiting a dysregulated kinase. A **ligand** is a smaller organic molecule that occupies that pocket and alters protein function.

X-ray crystallography and cryo-electron microscopy resolve the atomic coordinates of protein–ligand complexes, which researchers deposit in the Protein Data Bank (PDB). However, coordinates reveal *where* atoms sit, not *how tightly* the ligand binds. **PDBbind** [1] addresses this gap by pairing PDB structures with experimentally measured binding affinities curated from the literature. Its general set spans thousands of diverse protein families, assay protocols, pH values, and crystallographic resolutions. That breadth enables broad benchmarking but introduces heterogeneity: repeated ligands across multiple crystal structures, uneven protein-family sizes, variable coordinate quality, and inconsistent protonation states.

**Why this matters for MOL-X:** PDBbind v2020R1 is treated not as a clean machine-learning array, but as a heterogeneous experimental archive requiring filtering, assay separation, and leakage auditing before training.

![Figure 1: Complex to separated 2D and 3D inputs](figures_v4/fig1_complex_to_inputs.png)

*Figure 1. Conceptual workflow from a 3D protein–ligand complex in PDBbind v2020R1 to an exact affinity label (pAff) and separated 2D ligand-only versus 3D structural inputs. What this does NOT establish: it does not imply that 2D fingerprints capture 3D binding geometry, nor that docking scores equal experimental free energies.*

### 2.2 Non-Covalent Forces in Binding
In aqueous solution, a ligand binds a protein pocket only when favorable interactions with the protein outweigh the energetic cost of stripping ordered water molecules away from both surfaces (**desolvation**). Five non-covalent forces dominate reversible binding:
- **Hydrogen bonds:** Directional attractions between a partially positive hydrogen covalently bonded to an electronegative donor (`N–H`, `O–H`) and a lone-pair acceptor (`N`, `O`).
- **Salt bridges and electrostatics:** Attractions between oppositely charged groups (for example, a protonated amine `–NH3+` meeting a carboxylate `–COO–`), attenuated by water's dielectric shielding.
- **Hydrophobic effect:** Burying nonpolar carbon-rich groups inside a nonpolar sub-pocket releases ordered water cages into bulk solvent, generating favorable **entropy**.
- **Aromatic (`π–π` and cation–`π`) contacts:** Face-to-face or edge-to-face stacking among aromatic rings (Phe, Tyr, Trp, His) or between aromatic rings and positively charged side chains.
- **van der Waals dispersion:** Short-range induced-dipole attractions rewarding snug steric shape complementarity without atomic clashes.

Because favorable bond formation (enthalpy, Δ*H*) often reduces ligand and side-chain flexibility (entropic cost, −*T*Δ*S*), real systems exhibit **enthalpy–entropy compensation**, making affinity difficult to predict from static atom counts alone.

As a concrete worked example from our redocking set, crystal structure **1IEP** (human/mouse ABL1 tyrosine kinase bound to the Type II inhibitor **imatinib**) anchors imatinib through four canonical hydrogen bonds: the pyridine nitrogen accepts from the **Met318** hinge backbone NH; the aniline NH donates to the gatekeeper **Thr315** hydroxyl (disrupted in the clinical T315I resistance mutation); the linker amide carbonyl accepts from **Glu286** on the αC-helix; and the linker amide NH donates to the **Asp381** backbone NH of the DFG motif.

**Why this matters for MOL-X:** Real binding depends on exact 3D placement and polar/nonpolar complementarity—context that ligand-only fingerprints in RQ1 cannot see directly.

### 2.3 Binding Affinity Thermodynamics: Kd, Ki, IC50, and pAff
Experimental affinity is quantified primarily by three measurements. The **dissociation constant (Kd)** is an equilibrium constant equal to the molar ligand concentration at which half of the protein sites are occupied (smaller Kd = tighter binding). The **inhibition constant (Ki)** is an equilibrium constant from enzyme-inhibition kinetics representing intrinsic affinity for a competitive inhibitor. By contrast, **IC50** is the concentration reducing observed biochemical or cellular activity by 50%; for competitive inhibitors, the Cheng–Prusoff relation shows IC50 = Ki (1 + [S]/Km), meaning IC50 shifts with substrate concentration [S] and assay setup.

Standard Gibbs free energy of binding relates to Kd via:

$$\Delta G^\circ = RT \ln K_d$$

where *R* is the gas constant (`1.987 × 10^-3 kcal mol^-1 K^-1`) and *T* is absolute temperature (K). Under this sign convention, tighter binding yields a *more negative* Δ*G°*. Because Kd and Ki span roughly twelve orders of magnitude, computational models predict the negative base-10 logarithm of molar affinity:

$$\mathrm{pAff} = -\log_{10}(\text{affinity in M})$$

| Raw Affinity | Molar Concentration (M) | pAff | Approx. Δ*G°* at 298 K (kcal/mol) |
| --- | ---: | ---: | ---: |
| 1 mM | 10^-3 | 3.0 | -4.09 |
| 1 µM | 10^-6 | 6.0 | -8.18 |
| 1 nM | 10^-9 | 9.0 | -12.27 |
| 1 pM | 10^-12 | 12.0 | -16.36 |

Each 1.0 unit increase in pAff corresponds to a tenfold tighter binding constant and roughly 1.36 kcal/mol more favorable free energy at 298 K. Values reported as inequalities (`<`, `>`, `<=`, `>=`) or approximations (`~`) represent censored bounds rather than exact points.

**Why this matters for MOL-X:** `scripts/preprocess_pdbbind_v2.py` keeps only exact `=` Kd/Ki entries in the primary cohort and isolates all 5,865 IC50 rows in a separate file to prevent assay-dependent label noise.

### 2.4 Ligand Chemistry That Breaks ML Pipelines
Small-molecule structures in PDBbind are far from static textbook drawings. At physiological pH (7.4), **acid–base chemistry** governed by each functional group's p*K*a dictates ionization: aliphatic amines, amidines, and guanidines frequently accept protons (`+1`, `+2`), whereas carboxylic acids and phosphates lose protons (`–1`, `–2`). **Zwitterions** carry balanced positive and negative charges simultaneously. In addition, **tautomers**—isomers interconverting by proton migration and double-bond shifts (such as keto–enol or heterocycle ring-nitrogen shifts)—represent the same compound in solution yet produce distinct string encodings.

Geometry and reactivity create two further pitfalls. **Stereochemistry** (`R`/`S` chiral centers and `E`/`Z` double bonds) distinguishes mirror-image molecules that often bind chiral protein pockets with very different affinities. **Conformational flexibility** across rotatable bonds forces a molecule to pay an entropic cost upon freezing into one bioactive 3D pose. Finally, **covalent inhibitors** carry an electrophilic **warhead** that forms a permanent chemical bond with a nucleophilic catalytic residue (typically cysteine or serine), violating reversible non-covalent docking assumptions.

**Why this matters for MOL-X:** In our original training set, 60.0% of ligands carry non-zero formal charge inherited from PDBbind. In Experiment E2, RDKit standardization (`LargestFragmentChooser`, `Uncharger`, canonical tautomerization) changed 75.14% of all Kd/Ki SMILES strings and reduced non-zero charge counts from 6,041 to 140. Meanwhile, covalent bonding explains why SARS-CoV-2 main protease inhibitor N3 in 6LU7 fails non-covalent Vina redocking (4.0306 Å).

### 2.5 Molecular Representations: SMILES, SELFIES, Fingerprints, and Scaffolds
Software encodes molecules in several complementary ways. **SMILES** writes a molecular graph as a linear string of atoms, branch parentheses, and ring-closure digits. Because different starting atoms produce different valid strings for the same molecule, **canonical SMILES** enforces a deterministic graph ordering for deduplication and overlap checking.

**SELFIES** (Self-Referencing Embedded Strings) [9] replaces free-form SMILES syntax with a formal grammar guaranteeing that valid token sequences decode into valence-valid molecular graphs. Neural networks therefore achieve near-100% syntactic validity automatically—but validity alone does not certify chemical stability, low toxicity, or drug-likeness.

For tabular prediction, **Morgan (ECFP-like) fingerprints** hash circular atom neighborhoods up to bond radius *r* into a fixed-length binary vector (here 2,048 bits, *r* = 2). Finite vector length can produce **bit collisions**, where distinct substructures map to the same bit position. For splitting, **Bemis–Murcko scaffolds** [8] strip peripheral side chains to retain only core rings and connecting linkers, grouping analogue series together. Acyclic molecules contain no rings and produce an empty scaffold. Crucially, all 2D representations discard 3D shape, conformer strain, and protein-pocket coordinates.

**Why this matters for MOL-X:** Canonical SMILES enforce exact deduplication; SELFIES explains why 0.9998 validity is a grammar property rather than a quality win; and keeping all 962 acyclic molecules together in `train` prevents empty-scaffold leakage.

### 2.6 Data Splits and Leakage
How a dataset is divided defines which real-world generalization claim a benchmark tests. Figure 2 contrasts the three split strategies evaluated in Experiment E1. Under a **random row split**, individual complexes are shuffled freely. Because PDBbind contains identical ligands co-crystallized with multiple proteins and dense analogue series, the same SMILES and scaffolds appear in both training and test sets, rewarding memorization rather than generalization [3–5]. A **Bemis–Murcko scaffold split** [6, 8] keeps entire ring frameworks inside one partition, measuring transfer to unseen chemical cores. However, homologous proteins can still appear across splits, and scaffold splitting does not guarantee target novelty. A **protein-cluster split** groups complexes by protein similarity to probe cross-target transfer.

**Why this matters for MOL-X:** Without local MMseqs2 or CD-HIT binaries, E1 implements a pure-Python greedy 3-mer Jaccard (≥ 0.15) sequence-similarity proxy on longest-chain `SEQRES` records—explicitly a proxy rather than alignment-based 30% sequence identity, leaving 146 overlapping SMILES across train and test.

![Figure 2: Data splitting strategies and leakage channels](figures_v4/fig2_split_leakage_schematic.png)

*Figure 2. Schematic illustration of random row, Bemis–Murcko scaffold, and protein-cluster proxy splits (S = scaffold, P = protein). Dashed lines separate training and test sets. What this does NOT establish: a protein-cluster proxy based on 3-mer Jaccard similarity does not guarantee zero remote sequence homology or zero ligand overlap.*

### 2.7 Generative Modelling: VAEs and Posterior Collapse
An **autoencoder** compresses an input molecule *x* into a low-dimensional latent vector *z* and trains a decoder to reconstruct *x*. A **Variational Autoencoder (VAE)** [11] turns that bottleneck into a smooth probability distribution: the encoder outputs a mean vector *μ* and variance *σ*² defining *q*(*z*|*x*), and the **reparameterization trick** (*z* = *μ* + *σ* ⊙ *ε*, *ε* ~ *N*(0, *I*)) keeps gradients flowing during training. The objective maximizes the evidence lower bound (ELBO), balancing **reconstruction accuracy** against the **Kullback–Leibler (KL) divergence** pulling *q*(*z*|*x*) toward the standard normal prior *N*(0, *I*).

When the decoder is an autoregressive **Gated Recurrent Unit (GRU)** reading previous ground-truth tokens, **posterior collapse** frequently develops [12–16]. Because local token transitions already predict the next SELFIES symbol well, the optimizer minimizes the ELBO by setting *q*(*z*|*x*) ≈ *N*(0, *I*), driving KL to zero and ignoring *z*. Three mitigations counteract this shortcut: **KL warmup (annealing)** [12, 14] slowly ramps the KL weight *β* from 0; **free bits** [13] enforces a minimum KL floor per latent dimension; and **decoder word dropout** [12] masks a fraction of input tokens with `<unk>` so the decoder consults *z*. Because free bits artificially sustain non-zero KL even when *z* is unused, raw KL alone can mislead.

**Why this matters for MOL-X:** We pair unweighted raw KL with an encoded-minus-prior teacher-forced token accuracy gap, exposing partial collapse in `v3a_partial` (KL = 2.3571, gap = 0.0283) that KL alone would have missed.

### 2.8 Medicinal-Chemistry Filters and Quality Metrics
Rule-based descriptors translate physical chemistry and historical drug-discovery experience into rapid screens:
- **MW** (molecular weight, Da) reflects size and passive membrane-diffusion limits.
- **logP** (octanol/water partition coefficient) tracks lipophilicity versus aqueous solubility.
- **TPSA** (topological polar surface area, Å²) sums polar atom surfaces controlling desolvation and permeability.
- **HBD / HBA** count hydrogen-bond donors and acceptors.
- **Lipinski's Rule of Five (Ro5)** [26] sets upper bounds (MW ≤ 500, logP ≤ 5, HBD ≤ 5, HBA ≤ 10), and **Veber's rules** [27] check TPSA ≤ 140 Å² and rotatable bonds ≤ 10.
- **PAINS** [28] flags pan-assay interference substructures prone to false positives (redox cyclers, aggregators).
- **Brenk alerts** [29] flag reactive, unstable, or hazardous motifs (epoxides, peroxides, acyl halides, Michael acceptors, hydrazines).
- **SA score** [25] estimates synthetic difficulty from 1 (easy) to 10 (hard) based on fragment rarity and ring/stereocenter complexity.
- **QED** [24] blends eight physicochemical properties into a [0, 1] desirability score centered on approved oral drugs.

Crucially, upper-bound rules such as MW ≤ 500 are satisfied *trivially* by smaller molecules. A generator producing smaller fragments (mean MW 316.49 Da vs 396.93 Da for real ligands) can achieve higher Ro5 pass rates without matching real medicinal chemistry.

**Why this matters for MOL-X:** Reporting Brenk alerts (19.49% clean vs 56.09% for train) alongside MW exposes chemical-quality deficits that Ro5 pass rates alone conceal.

### 2.9 Distribution-Fidelity Metrics
Standard generative suites such as GuacaMol [21] and MOSES [22] separate four classes of output quality:
- **Validity:** fraction of strings RDKit [33] parses into valid graphs (grammar-saturated for SELFIES).
- **Uniqueness:** fraction of valid outputs that are distinct canonical SMILES.
- **Novelty / scaffold novelty:** fraction of unique molecules or Murcko scaffolds absent from the training set. High novelty measures *difference*, not *quality*—random chemical noise is also novel.
- **Internal diversity (IntDiv):** 1 minus mean pairwise Tanimoto similarity across generated fingerprints.
- **Fréchet ChemNet Distance (FCD)** [23]: compares mean and covariance of pretrained ChemNet activations between generated and reference sets (lower = closer distribution match).
- **Similarity to Nearest Neighbor (SNN)** [22]: averages each generated molecule's maximum Tanimoto similarity to the training set.
- **Property histogram KL divergence:** quantifies divergence of marginal MW, logP, and QED distributions from the training reference.

**Why this matters for MOL-X:** Pairing FCD and SNN with validity and novelty prevents mistaking distant, low-fidelity novelty (FCD = 13.4986) for improved generative performance.

### 2.10 Molecular Docking: Pose, Scoring, Ranking, and Screening Power
**AutoDock Vina** [30, 31] pairs a stochastic global search (iterated local search over ligand translation, rotation, and rotatable-bond torsions) with a lightweight empirical scoring function predicting binding energy in kcal/mol. Standard Vina keeps the **receptor rigid** inside a user-defined 3D bounding box whose search thoroughness is controlled by `exhaustiveness`.

**Redocking** removes a co-crystallized ligand and docks it back into its native pocket, quantifying pose accuracy via heavy-atom **RMSD** (using symmetry/element-aware Hungarian matching so equivalent atoms are not falsely penalized). An RMSD < 2.0 Å is the conventional success cutoff. Starting from a fresh 2D-to-3D conformer (`ETKDGv3`) prevents recycling solved crystal bond angles.

CASF-2016 [2] explicitly separates four distinct docking capabilities: **pose-prediction power** (reproducing native geometry), **scoring power** (linear correlation between docking score and experimental pAff across diverse complexes), **ranking power** (ordering ligands bound to the same target), and **screening power** (enriching true binders over decoys). Success in pose recovery never guarantees accurate scoring or ranking.

**Why this matters for MOL-X:** We report native redocking (4/5 < 2.0 Å) separately from scoring power (*r* = -0.3337, *p* = 0.1111, *n* = 24), demonstrating empirically that they decouple.

### 2.11 Statistical Toolkit in Plain Words
- **Pearson *r*** measures straight-line correlation between predictions and experimental pAff; **Spearman *ρ*** measures monotonic rank-order agreement (less sensitive to extreme outliers).
- **RMSE** (root-mean-square error) averages squared errors in pAff units, penalizing large misses heavily; **MAE** (mean absolute error) treats all deviations linearly.
- **Bootstrap 95% confidence intervals** resample held-out test molecules with replacement (1,000 times) to show finite-sample uncertainty.
- **Paired Wilcoxon signed-rank test** compares molecule-level absolute errors of two models on the exact same test compounds without assuming Gaussian residuals.
- **Multi-seed reporting** (mean ± std across random seeds) distinguishes repeatable effects from lucky initializations.
- **Interpreting *p*-values:** A *p*-value is the probability of observing a test statistic at least as extreme *if the null hypothesis of zero effect were true*. It is **not** the probability that a model is scientifically correct or practically useful.

**Why this matters for MOL-X:** Bootstrap CIs and molecule-level paired tests replace misleading tests on bootstrap resamples, while 3–5 seeds quantify stochastic spread honestly.

### 2.12 From Computation to Experiment
Computational benchmarking occupies only the earliest hypothesis-generation layer of drug discovery. Advancing a candidate beyond this study requires: (1) prospective 3D modeling incorporating receptor flexibility, explicit water networks, and selectivity profiling; (2) medicinal-chemistry review for synthesis route, stability, and ADMET liabilities; (3) *in vitro* biochemical assays measuring true Kd, Ki, or IC50 on purified targets and off-targets; (4) cellular activity and cytotoxicity assays; and (5) *in vivo* pharmacokinetics, efficacy, and safety studies.

**Why this matters for MOL-X:** Every metric in this manuscript stops strictly at retrospective computational evaluation; no molecule generated or scored here is claimed as a validated drug candidate.

---

## 3. Study Design and Evidence Structure

To prevent strong scores on easy criteria from masking failures on harder ones, Table 1 defines ten evaluation dimensions kept strictly separate throughout MOL-X. Table 2 summarizes the maturity of every software and experimental component conservatively.

*Table 1. Evaluation dimensions kept separate in MOL-X.*

| Evaluation Dimension | Question Answered | What It Cannot Establish |
| --- | --- | --- |
| Data curation | Are exact `=` Kd/Ki entries separated from IC50, covalent, and inequality records without heuristic labels? | Absence of experimental error in source literature. |
| Label quality | Are molar conversions to pAff accurate, with extreme outliers and charges logged? | Uniform assay temperature, pH, or protonation across labs. |
| Split integrity | Is canonical-SMILES and non-empty scaffold overlap strictly zero across splits? | Zero remote protein homology (requires MMseqs2/CD-HIT). |
| Scorer accuracy | How well do ligand-only RF/MLP predict held-out pAff vs train-mean? | 3D binding-site recognition or cross-target transfer. |
| Generator validity / novelty | What fraction of SELFIES parse cleanly and differ from train SMILES/scaffolds? | Chemical stability, synthetic ease, or biological activity. |
| Distribution fidelity | How closely do FCD, SNN, and property histograms match training ligands? | Binding to any specific protein pocket. |
| Drug-likeness & alerts | What fraction pass Ro5, Veber, PAINS, and Brenk filters, and what are QED/SA? | Clinical safety, bioavailability, or toxicity absence. |
| Docking redocking | Does Vina recover native poses (< 2.0 Å) from fresh 3D conformers? | Reliable affinity ranking of diverse non-native ligands. |
| Docking scoring power | Do Vina scores correlate negatively with pAff across held-out complexes? | CASF-scale scoring or virtual-screening enrichment. |
| Experimental validation | Does a candidate bind its target in a wet-lab assay? | **Not performed** in this computational study. |

*Table 2. Conservative component maturity matrix (Y = Yes, P = Partial, N = No).*

| Component | Designed | Implemented | Tested | Executed | Re-Checked by Script | Scientifically Validated | Experimentally Validated |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Preprocessing v2 | Y | Y | Y | Y | Y | P | N |
| Bemis–Murcko scaffold split | Y | Y | Y | Y | Y | P | N |
| E1 split comparison | Y | Y | Y | Y | Y | P | N |
| E2 charge standardization | Y | Y | Y | Y | P | N | N |
| Ligand-based pAff scorer | Y | Y | Y | Y | Y | N | N |
| SELFIES GRU VAE v3 | Y | Y | Y | Y | Y | N | N |
| STONED-style baseline | Y | Y | P | Y | Y | N | N |
| Standard metrics + FCD | Y | Y | Y | Y | Y | P | N |
| Receptor prep (`meeko`) | Y | Y | Y | Y | P | N | N |
| Native redocking | Y | Y | Y | Y | Y | P | N |
| Scoring-power check | Y | Y | P | Y | Y | N | N |
| Web UI demo (`generator.py`) | Y | P | P | Y | N | N | N |

---

## 4. Methods

All scripts ran on Windows 11 with Python 3.14.3, PyTorch 2.10.0+cpu, RDKit 2026.3.1, scikit-learn 1.8.0, SciPy 1.17.1, NumPy 2.4.6, pandas 3.0.3, `meeko` 0.8.0, `selfies` 2.2.0, `fcd_torch` 1.0.7, and AutoDock Vina 1.2.7.

### 4.1 Data Curation and Zero-Overlap Scaffold Split
**Purpose:** Build an exact, uncontaminated experimental regression cohort and aligned generative training pool.  
**Settings & procedure:** `scripts/preprocess_pdbbind_v2.py` parsed `INDEX_general_PL.2020R1.lst` (19,037 lines). Sequential filters retained exact `=` measurements (18,767; dropped `<`: 149, `~`: 114, `<=`: 7), removed `covalent` (637) and `incomplete ligand structure` (112) entries (18,018 remaining), matched local `general-set/*/` folders (15,828; 2,190 absent locally), and sanitized ligands in RDKit (15,825; 3 failures). Separating 5,865 IC50 rows into `ic50_data.csv` yielded 9,960 exact Kd/Ki rows converted to pAff (mM, uM, nM, pM, fM). Bemis–Murcko scaffold groups (seed 42) produced train (7,971 rows, 80.03%, 6,213 unique SMILES, 3,111 scaffolds, all 962 acyclic rows), val (997 rows, 10.01%, 602 unique SMILES, 334 scaffolds), and test (992 rows, 9.96%, 825 unique SMILES, 560 scaffolds). Automated assertions verified zero canonical-SMILES and zero non-empty scaffold overlap. For generation, `generator_smiles.csv` extracted 11,454 unique canonical SMILES with 5–60 heavy atoms (1,447 excluded), aligned to the identical scaffold split (9,288 train, 1,013 val, 1,153 test).  
**Rationale:** Eliminates inequality noise, IC50/Kd mixing, and analogue leakage before any model is trained.

### 4.2 Split-Comparison Experiment (E1)
**Purpose:** Measure how strongly random splitting inflates apparent accuracy relative to scaffold and protein-level splits.  
**Settings & procedure:** `scripts/run_e1_split_comparison_v3.py` evaluated the exact same 9,960 Kd/Ki rows (split seed 42; 5 model seeds 0–4) under random row shuffle (7,968/996/996), the reused Murcko scaffold split (7,971/997/992), and a protein-cluster proxy split (7,970/994/996). Because MMseqs2, CD-HIT, and BLASTp are absent locally, longest-chain `SEQRES` sequences from `*_protein.pdb` (4,792 unique, 0 missing/short) were clustered via pure-Python greedy clustering using an inverted 3-mer index at Jaccard ≥ 0.15, yielding 2,279 clusters assigned whole to splits.  
**Rationale:** Quantifies leakage inflation on identical data without requiring external alignment binaries.

### 4.3 Charge-Standardization Sensitivity Experiment (E2)
**Purpose:** Assess how inherited PDBbind protonation and tautomeric states affect splits, scorer accuracy, and generation quality.  
**Settings & procedure:** `scripts/preprocess_v3_standardized.py` applied RDKit `LargestFragmentChooser`, `Uncharger`, and `TautomerEnumerator.Canonicalize` (`maxTautomers = 50`, `maxTransforms = 100`, skipping tautomerization above 60 heavy atoms). Newly created within-split duplicates were dropped, and cross-split collisions moved iteratively into train until zero SMILES/scaffold overlap remained (8,533/481/835 main; 9,467/783/1,020 generator). We re-ran the scorer (5 seeds), the VAE v3 final configuration (3 seeds, no new tuning), STONED-style baseline, and standard metrics including FCD under `scripts/results_v3/standardized/`.  
**Rationale:** Separates true chemical sensitivity from preprocessing artifacts while maintaining strict zero-overlap integrity.

### 4.4 Ligand-Based Affinity Scorer
**Purpose:** Establish transparent, CPU-reproducible pAff baselines using ligand structure alone.  
**Settings & procedure:** `scripts/train_scorer_v2.py` featurized ligands as 2,048-bit Morgan fingerprints (radius 2) and trained: (1) train-mean baseline, (2) `RandomForestRegressor`, and (3) a ligand-only MLP (zero 8-dim pocket vector). Hyperparameters were tuned exclusively on `val.csv` (seed 0) and evaluated once per seed on `test.csv` (seeds 0–4). Learning curves used 25% (1,993), 50% (3,986), and 100% (7,971) of train. Bootstrap 95% CIs (1,000 test resamples) and a single molecule-level paired Wilcoxon test (*n* = 992) quantified uncertainty (`scripts/statistical_analysis.py`).  
**Rationale:** Fast, reproducible baselines reveal what 2D ligand chemistry alone can explain under scaffold splitting.

### 4.5 SELFIES GRU VAE and Collapse Ablation
**Purpose:** Evaluate sequence VAE generation while directly diagnosing and mitigating posterior collapse.  
**Settings & procedure:** `scripts/train_vae_v3.py` implemented a SELFIES token-level GRU VAE (`vocab_size = 130`, `emb_dim = 64`, `hidden_dim = 192`, `latent_dim = 64`, `max_tokens = 100`; 9,232 train molecules used, 56 skipped). Configuration selection ran across three sequential iterations using training-set KL and reconstruction diagnostics only (test set untouched): `v1_collapsed` (15 epochs, *β* = 0.05, no free bits or word dropout), `v3a_partial` (seed 0, 30 epochs, *β* = 0.5, free bits = 0.05, word dropout = 0.30), and `v3 final` (30 epochs, linear KL warmup to *β* = 0.1 over 15 epochs, free bits = 0.15 nats/dim, word dropout = 0.50). Collapse criteria (unweighted raw KL > 0.5 nats and encoded-minus-prior teacher-forced accuracy gap > 0.05 on 500 train ligands) are heuristic thresholds we defined. Each of 3 seeds generated 10,000 samples at *T* = 1.0 (plus a seed-0 sweep at *T* = 0.8, 1.0, 1.2). Latent interpolation evaluated 20 pairs across *α* ∈ {0.0, 0.25, 0.5, 0.75, 1.0}.  
**Rationale:** Compact CPU-feasible architecture makes full multi-seed training and ablation openly reproducible.

### 4.6 STONED-Style Baseline and Standard Metrics
**Purpose:** Benchmark the neural generator against a simple training-free mutation baseline and standard medicinal-chemistry screens.  
**Settings & procedure:** The simplified STONED-style baseline [17] applied 1–3 random SELFIES token substitutions, insertions, or deletions to train molecules (3 seeds, 10,000 samples/seed). A train subsample with replacement served as a reference only. `scripts/compute_standard_metrics.py` computed Lipinski Ro5 [26], Veber [27], PAINS A/B/C [28], Brenk [29], physicochemical descriptors, SNN [22], weak-RF predicted pAff, and FCD [23] (via `fcd_torch`, logging dropped untokenizable mutated SMILES). Internal diversity used a deterministic subsample of 500 unique valid molecules.  
**Rationale:** Guards against evaluating generative quality solely on SELFIES validity and novelty.

### 4.7 Local AutoDock Vina Redocking and Scoring Power
**Purpose:** Separately validate pose recovery and affinity correlation using local, unmodified AutoDock Vina v1.2.7 (Apache-2.0).  
**Settings & procedure:** `scripts/prepare_receptors.py` prepared five locally available receptors with `meeko` v0.8.0 [32] (`mk_prepare_receptor`, `--default_altloc A -x`, stripping `HETATM`/waters) and co-crystal ligand boxes (`span + 10 Å`, min `20 Å`): 1HVR, 1IEP, 1X70, 2B8L, and 6LU7 (box from chain C inhibitor N3). Unavailable targets (1J3I, 2NSD, 7LI3) explicitly raise `receptor_not_prepared`. Redocking started from fresh RDKit `ETKDGv3` 3D conformers (`exhaustiveness = 8`, seed 42) and measured element-aware Hungarian heavy-atom RMSD. Separately, `scripts/scoring_power.py` sampled 30 local test complexes (seed 42) to correlate Vina score against experimental pAff.  
**Rationale:** Eliminates silent heuristic fallbacks and tests pose recovery independently from affinity correlation.

---

## 5. Results

### 5.1 RQ1: Ligand-Based Affinity Scorer Under Scaffold Splitting
Table 3 and Figure 3 report scaffold-split test performance and learning curves (*n* = 992, 5 seeds). RandomForest achieved *r* = 0.5669 ± 0.0034 and RMSE = 1.5407 ± 0.0041 (95% bootstrap CIs on seed 42: *r* [0.5205, 0.6063], RMSE [1.4750, 1.6087]; paired Wilcoxon vs train-mean *W* = 139770.5, *p* = 3.984 × 10^-32).

*Table 3. Scaffold-split learning curve on PDBbind v2020R1 exact Kd/Ki (val = 997, test = 992, 5 seeds).*

| Model | Train Fraction (*n*) | Pearson *r* | Spearman *ρ* | RMSE (pAff) | MAE (pAff) |
| --- | --- | ---: | ---: | ---: | ---: |
| Train-mean baseline | 100% (7,971) | N/A | N/A | 1.8659 | 1.5088 |
| RandomForest | 25% (1,993) | 0.5090 ± 0.0103 | 0.5049 ± 0.0156 | 1.6155 ± 0.0162 | 1.2877 ± 0.0127 |
| RandomForest | 50% (3,986) | 0.5423 ± 0.0087 | 0.5351 ± 0.0101 | 1.5725 ± 0.0058 | 1.2508 ± 0.0095 |
| RandomForest | 100% (7,971) | 0.5669 ± 0.0034 | 0.5596 ± 0.0034 | 1.5407 ± 0.0041 | 1.2248 ± 0.0027 |
| Ligand-only MLP | 25% (1,993) | 0.4393 ± 0.0319 | 0.4277 ± 0.0432 | 1.7078 ± 0.0632 | 1.3514 ± 0.0396 |
| Ligand-only MLP | 50% (3,986) | 0.4836 ± 0.0239 | 0.4693 ± 0.0246 | 1.6536 ± 0.0380 | 1.2909 ± 0.0291 |
| Ligand-only MLP | 100% (7,971) | 0.5218 ± 0.0077 | 0.4968 ± 0.0096 | 1.5930 ± 0.0174 | 1.2610 ± 0.0108 |

*What this does and does not show:* Both learned models clearly beat the trivial train-mean baseline on unseen ring scaffolds, with RandomForest achieving 0.0451 higher *r* and 0.0523 lower RMSE than the MLP at 100% training data. It does **not** show target-specific binding prediction, because pocket coordinates are completely absent.

![Figure 3: Scaffold-split learning curve](figures_v4/fig5_scorer_learning_curve.png)

*Figure 3. Test Pearson r and RMSE versus training-set fraction (25%, 50%, 100%; 5 seeds) on the zero-overlap Bemis–Murcko scaffold split. What this does NOT establish: it does not predict asymptotic performance beyond 7,971 complexes or with 3D protein descriptors.*

### 5.2 RQ2: Split Comparison and Leakage Inflation (E1)
Table 4 and Figure 4 compare random row, Murcko scaffold, and protein-cluster proxy splits on the identical 9,960 complexes.

*Table 4. Performance and train–test overlap across three splits (5 seeds).*

| Split (train/val/test) | SMILES Overlap (test rows) | Scaffold Overlap (test rows) | Model | Pearson *r* | Spearman *ρ* | RMSE (pAff) | MAE (pAff) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Random row (7,968/996/996) | 232 (288) | 314 (602) | RF | 0.7088 ± 0.0021 | 0.7035 ± 0.0029 | 1.3891 ± 0.0038 | 1.0625 ± 0.0028 |
| Random row | — | — | MLP | 0.7135 ± 0.0018 | 0.7069 ± 0.0022 | 1.3853 ± 0.0096 | 1.0434 ± 0.0058 |
| Murcko scaffold (7,971/997/992) | 0 (0) | 0 (0) | RF | 0.5669 ± 0.0034 | 0.5596 ± 0.0034 | 1.5407 ± 0.0041 | 1.2248 ± 0.0027 |
| Murcko scaffold | — | — | MLP | 0.5264 ± 0.0076 | 0.5079 ± 0.0101 | 1.5896 ± 0.0102 | 1.2561 ± 0.0082 |
| Protein-cluster proxy (7,970/994/996) | 146 (204) | 145 (416) | RF | 0.5012 ± 0.0036 | 0.5018 ± 0.0036 | 1.5491 ± 0.0034 | 1.2464 ± 0.0028 |
| Protein-cluster proxy | — | — | MLP | 0.4410 ± 0.0142 | 0.4403 ± 0.0202 | 1.6751 ± 0.0346 | 1.3233 ± 0.0295 |

*What this does and does not show:* Random splitting inflated Pearson *r* by +0.1419 (RF) and +0.1871 (MLP) versus scaffold splitting, and by +0.2076 (RF) and +0.2725 (MLP) versus the protein-cluster proxy split. Because the protein split used a 3-mer Jaccard proxy leaving 146 overlapping SMILES, true homology-free cross-target performance could differ further.

![Figure 4: Split comparison bar chart](figures_v4/fig3_split_comparison.png)

*Figure 4. Test Pearson r and RMSE across random row, Murcko scaffold, and protein-cluster proxy splits (5 seeds). What this does NOT establish: it does not represent alignment-based 30% sequence-identity clustering or multi-seed split variance.*

### 5.3 RQ3: Charge-Standardization Sensitivity (E2)
RDKit standardization altered 7,484 of 9,960 main rows (75.14%, 0 failures) and reduced non-zero formal charge from 6,041 to 140 (9,820 neutral). Dropping newly created within-split duplicates (101/4/6) and moving cross-split collisions into train (512 val, 151 test) produced sizes 8,533/481/835 (835 of 992 original test rows retained). Generator SMILES changed 7,813 of 11,454 entries (final split: 9,467/783/1,020; 11,270 total). Table 5 compares original and standardized results.

*Table 5. Side-by-side comparison of original (`results_v2`) and standardized (`results_v3/standardized`) metrics.*

| Metric | Original | Standardized |
| --- | ---: | ---: |
| RF Pearson *r* / RMSE | 0.5669 ± 0.0034 / 1.5407 ± 0.0041 | 0.5485 ± 0.0060 / 1.5511 ± 0.0069 |
| MLP Pearson *r* / RMSE | 0.5218 ± 0.0077 / 1.5930 ± 0.0174 | 0.4903 ± 0.0139 / 1.6534 ± 0.0295 |
| VAE raw KL (nats) / gap | 8.1492 / 0.0910 | 8.2027 / 0.0996 |
| VAE validity / uniqueness | 0.9998 ± 0.0000 / 0.9918 ± 0.0022 | 0.9999 ± 0.0001 / 0.9936 ± 0.0014 |
| VAE novelty / scaffold novelty | 0.9976 ± 0.0006 / 0.9855 ± 0.0008 | 0.9976 ± 0.0001 / 0.9860 ± 0.0009 |
| VAE IntDiv / QED / SA | 0.9189 ± 0.0021 / 0.4153 ± 0.0108 / 4.9313 ± 0.0196 | 0.9157 ± 0.0018 / 0.4284 ± 0.0066 / 4.6691 ± 0.0788 |
| VAE FCD / STONED-style FCD | 13.4986 ± 0.1146 / 7.1995 ± 0.0425 | 16.0480 ± 0.3407 / 8.5711 ± 0.0636 |
| VAE Lipinski / Veber | 0.8407 ± 0.0354 / 0.7689 ± 0.0222 | 0.8220 ± 0.0127 / 0.7754 ± 0.0161 |
| VAE PAINS / Brenk clean | 0.9704 ± 0.0010 / 0.1949 ± 0.0107 | 0.9680 ± 0.0024 / 0.2007 ± 0.0042 |
| VAE SNN to train | 0.2367 ± 0.0034 | 0.2365 ± 0.0049 |

*What this does and does not show:* Neutralization lowered SA substantially (VAE 4.9313 → 4.6691; train reference 3.6335 → 3.1773) while worsening FCD for both VAE (13.4986 → 16.0480) and STONED-style (7.1995 → 8.5711). Because split sizes differ (8,533/481/835 vs 7,971/997/992), these figures demonstrate sensitivity rather than a strictly paired hypothesis test.

### 5.4 RQ4: VAE Posterior Collapse Ablation
Table 6 and Figure 5 summarize the three SELFIES GRU VAE training variants. Latent interpolation across 20 pairs using `vae_v3_seed0.pt` achieved 1.0000 greedy validity with 20/20 changing paths (Figure 6).

*Table 6. Posterior collapse ablation across SELFIES GRU VAE variants (10,000 samples/seed).*

| Variant | Raw KL (nats) | *z*-vs-Prior Gap | Validity | Uniqueness | QED | SA | FCD ↓ | Collapse Criteria Met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v1_collapsed` (3 seeds) | 0.0100–0.0114 | not measured | 0.9998 ± 0.0003 | 0.9759 ± 0.0086 | 0.4358 ± 0.0168 | 4.7169 ± 0.0678 | 10.7208 ± 0.1837 | not met |
| `v3a_partial` (seed 0) | 2.3571 | 0.0283 | 0.9997 | 0.9916 | 0.4010 | 4.8523 | — | not met |
| `v3 final` (3 seeds) | 8.1492 | 0.0910 | 0.9998 ± 0.0000 | 0.9918 ± 0.0022 | 0.4153 ± 0.0108 | 4.9313 ± 0.0196 | 13.4986 ± 0.1146 | met |

*What this does and does not show:* Anti-collapse regularization raised KL and achieved the heuristic latent-usage threshold, while simultaneously worsening FCD (+2.7778 vs `v1_collapsed`) and SA (+0.2144). The 0.0910 accuracy gap is modest, and we did not run causal ablations isolating why distribution fidelity declined.

![Figure 5: Collapse ablation](figures_v4/fig4_collapse_ablation.png)

*Figure 5. Unweighted raw KL divergence and encoded-minus-prior teacher-forced accuracy gap across v1_collapsed, v3a_partial (seed 0), and v3 final. What this does NOT establish: passing heuristic thresholds (KL > 0.5, gap > 0.05) does not guarantee improved chemical quality or lower FCD.*

![Figure 6: Interpolation example](figures_v4/interpolation_example.png)

*Figure 6. Example 5-step latent interpolation between two training molecules using vae_v3_seed0.pt (α = 0.00 to 1.00). What this does NOT establish: smooth valid intermediates do not prove synthetic accessibility or target affinity.*

### 5.5 RQ5: Generation vs. STONED-Style Baseline and Standard Metrics
Table 7 and Figures 7–8 compare `v3 final` against STONED-style mutation and the training reference.

*Table 7. Generative benchmarks and medicinal-chemistry filters (10,000 samples/seed; 3 seeds where applicable).*

| Method | Validity | Uniqueness | Scaffold Nov. | IntDiv (*n*=500) | QED | SA | FCD ↓ | Brenk Clean | Lipinski / Veber | SNN | MW (Da) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| VAE `v3 final` | 0.9998 ± 0.0000 | 0.9918 ± 0.0022 | 0.9855 ± 0.0008 | 0.9189 ± 0.0021 | 0.4153 ± 0.0108 | 4.9313 ± 0.0196 | 13.4986 ± 0.1146 | 19.49% | 0.8407 / 0.7689 | 0.2367 ± 0.0034 | 316.49 |
| STONED-style | 0.9883 ± 0.0006 | 0.9878 ± 0.0012 | 0.9081 ± 0.0026 | 0.9264 ± 0.0006 | 0.3887 ± 0.0017 | 4.9836 ± 0.0107 | 7.1995 ± 0.0425 | 15.95% | 0.7507 / 0.7517 | 0.3776 ± 0.0063 | 369.04 |
| Train ref | 1.0000 | 0.6195 | 0.0003 | 0.9031 | 0.4797 | 3.6335 | — | 56.09% | 0.7115 / 0.7303 | 1.0000 | 396.93 |

*What this does and does not show:* Relative to STONED-style, `v3 final` achieved higher validity, scaffold novelty, uniqueness, QED (+0.0266), and Brenk-clean rate (+3.54%), while STONED-style achieved substantially better FCD (7.1995 vs 13.4986; 2, 4, and 6 untokenizable SMILES dropped across seeds), SNN (0.3776 vs 0.2367), internal diversity, KL(MW) (0.2710 vs 0.2986), and KL(logP) (0.0781 vs 0.1690). Higher Ro5/Veber pass rates reflect smaller generated molecules (MW 316.49 vs 396.93 Da) and 60.0% charged training ligands rather than superior chemistry.

![Figure 7: Property distributions](figures_v4/property_distributions.png)

*Figure 7. Marginal distributions of MW, logP, TPSA, HBD, HBA, and rotatable bonds for training ligands, SELFIES VAE v3, and STONED-style mutations. What this does NOT establish: overlapping marginal histograms do not guarantee realistic joint chemical structures.*

![Figure 8: Chemical space t-SNE](figures_v4/chemical_space_tsne.png)

*Figure 8. Two-dimensional t-SNE projection of 2,048-bit Morgan fingerprints across train, SELFIES VAE v3, and STONED-style samples. What this does NOT establish: t-SNE distorts global distances and is purely qualitative.*

### 5.6 RQ6: Local Vina Redocking and Scoring-Power Check
Table 8 and Figure 9 report fresh-conformer native redocking results. On the separate 30-complex local test scoring-power check, 24 complexes completed (6 timed out: `4prb`, `2ndg`, `1nzl`, `2lo6`, `2p3a`, `4zhm`), yielding Pearson *r* = -0.3337 (*p* = 0.1111) and Spearman *ρ* = -0.1574 (*p* = 0.4626).

*Table 8. Fresh-conformer native redocking across five locally prepared receptors (AutoDock Vina v1.2.7, exhaustiveness = 8).*

| PDB ID | Target / Ligand Note | Vina Score (kcal/mol) | RMSD (Å) | Crystal / Docked Heavy Atoms | Passed < 2.0 Å |
| --- | --- | ---: | ---: | --- | :---: |
| 1X70 | Non-covalent | -9.106 | 0.4770 | Exact match | Yes |
| 1IEP | ABL1 kinase / imatinib | -12.460 | 0.8593 | Exact match | Yes |
| 2B8L | Non-covalent | -10.860 | 1.1665 | Exact match | Yes |
| 1HVR | HIV-1 protease (borderline) | -10.770 | 1.9828 | 46 / 48 (mismatch) | Yes |
| 6LU7 | SARS-CoV-2 Mpro / covalent N3 | -7.673 | 4.0306 | Exact match | No |

*What this does and does not show:* Four of five targets passed < 2.0 Å pose recovery, though 1HVR is borderline (1.9828 Å) with a 2-atom mismatch (46 vs 48) requiring template inspection, and covalent 6LU7 fails as expected for non-covalent Vina. Scoring-power correlation across 24 complexes is weak and statistically non-significant, so Vina scores cannot be treated as reliable affinity rankings here.

![Figure 9: Redocking RMSD bars](figures_v4/fig6_redocking_rmsd.png)

*Figure 9. Element-aware Hungarian heavy-atom RMSD (Å) for fresh-conformer native redocking across five local receptors. What this does NOT establish: 4/5 pose-recovery successes on five complexes do not imply reliable virtual screening or affinity ranking.*

---

## 6. Discussion

### 6.1 Tasks Side by Side

| Property | Affinity Prediction (Scorer) | Molecular Generation (VAE) | Docking (AutoDock Vina) |
| --- | --- | --- | --- |
| Primary input | 2,048-bit Morgan FP (`r = 2`) | SELFIES token sequence | Prepared receptor PDBQT + fresh 3D conformer |
| Primary output | Predicted pAff (unitless log scale) | Candidate canonical SMILES | 3D pose (Å) + empirical score (kcal/mol) |
| **3D structure used?** | **no** | **no** | **yes (pose + score only)** |
| Validation metric | Pearson *r*, Spearman *ρ*, RMSE, MAE | Validity, uniqueness, novelty, FCD, SNN, QED, SA, Brenk | Heavy-atom RMSD (< 2.0 Å) + scoring-power *r* |
| Wet-lab validated? | no | no | no |

### 6.2 Key Diagnostic Questions (Q1–Q8)

#### Q1. If the scorer never sees the protein, what can *r* = 0.5669 mean?
A ligand-only RandomForest trained on 2,048-bit Morgan fingerprints never inspects protein sequence or 3D pocket coordinates. Its test correlation (`r = 0.5669` <!-- [scorer.json] -->, `± 0.0034` <!-- [scorer.json] -->; RMSE `1.5407` <!-- [scorer.json] --> vs `1.8659` <!-- [scorer.json] --> train-mean) therefore cannot measure target-specific molecular recognition. Instead, ligand-only models learn broad ligand-intrinsic priors—such as size, lipophilicity, ring density, and chemical series associated with tighter binding across published PDBbind assays—a known bias documented by Wallach and Heifets (2018) [3] [VERIFY] and Volkov et al. (2022) [5] [VERIFY]. Because the same ligand can appear in original `train.csv` bound to several different proteins (`1,758` duplicate SMILES rows), the scorer averages away target dependence. This is precisely why Experiment E1 matters: moving to a protein-cluster proxy split reduced RandomForest correlation from `0.5669` <!-- [split_comparison.json] --> to `0.5012` <!-- [split_comparison.json] -->.

#### Q2. Where does 3D enter MOL-X, and what does it prove?
Three-dimensional atomic coordinates enter MOL-X strictly inside two standalone docking checks: fresh-conformer native redocking and the 30-complex scoring-power probe. Both the affinity scorer (RQ1–RQ3) and the SELFIES GRU VAE (RQ4–RQ5) are purely 2D. On those two 3D side checks, `4` of `5` locally prepared receptors recovered native poses below `2.0 Å` (borderline `1HVR`: `1.9828 Å` <!-- [redocking.json] -->, covalent `6LU7`: `4.0306 Å` <!-- [redocking.json] -->), while scoring power across `24` <!-- [scoring_power.json] --> completed test complexes was weak and non-significant (`r = -0.3337` <!-- [scoring_power.json] -->, `p = 0.1111` <!-- [scoring_power.json] -->). Thus, 3D in MOL-X proves only that local `meeko` + Vina recovers poses on four non-covalent targets—not that docking improves our scorer or ranks diverse affinities.

#### Q3. Why is a good pose not strong binding?
Pose recovery asks a geometric question (can the search algorithm place a known ligand back near its crystal coordinates?), whereas binding affinity asks a thermodynamic question (how favorable is Δ*G°* relative to water?). In MOL-X's own two checks, `4` of `5` complexes passed `< 2.0 Å` redocking, yet Vina scores correlated only at `r = -0.3337` <!-- [scoring_power.json] --> (`p = 0.1111` <!-- [scoring_power.json] -->) with experimental pAff on `24` <!-- [scoring_power.json] --> complexes. Factors absent from rigid non-covalent docking—desolvation, explicit waters, conformational entropy, and receptor flexibility—strongly affect affinity even when a pose looks geometrically accurate.

#### Q4. Why does random splitting make *r* look higher?
Shuffling individual complexes freely leaks identical SMILES (`232` <!-- [split_comparison.json] --> unique SMILES, `288` <!-- [split_comparison.json] --> test rows) and core scaffolds (`314` <!-- [split_comparison.json] --> unique scaffolds, `602` <!-- [split_comparison.json] --> test rows) from training into test. Memorizing those shared chemical series inflated RandomForest Pearson *r* to `0.7088` <!-- [split_comparison.json] --> (versus `0.5669` <!-- [split_comparison.json] --> scaffold and `0.5012` <!-- [split_comparison.json] --> protein-cluster proxy) and inflated MLP *r* to `0.7135` <!-- [split_comparison.json] --> (versus `0.5264` <!-- [split_comparison.json] --> scaffold and `0.4410` <!-- [split_comparison.json] --> protein-cluster proxy).

#### Q5. Why is 0.9998 validity not quality?
SELFIES guarantees near-`1.0` valence validity by formal grammar construction, so `0.9998` <!-- [generator_v3.json] --> validity confirms syntax rather than medicinal chemistry. On distribution and quality metrics, `v3 final` showed worse FCD (`13.4986` <!-- [standard_metrics.json] --> vs `7.1995` <!-- [standard_metrics.json] --> STONED-style), low SNN (`0.2367` <!-- [standard_metrics.json] --> vs `0.3776` <!-- [standard_metrics.json] --> STONED-style), and only `19.49%` <!-- [standard_metrics.json] --> Brenk-clean molecules (versus `56.09%` <!-- [standard_metrics.json] --> for real training ligands).

#### Q6. Why did fixing collapse not improve fidelity?
Anti-collapse regularization raised KL (`0.0100–0.0114` <!-- [v1_collapsed/generator.json] --> to `8.1492` <!-- [generator_v3.json] --> nats) and achieved an encoded-minus-prior accuracy gap of `0.0910` <!-- [generator_v3.json] -->, yet worsened FCD (`10.7208` <!-- [standard_metrics.json] --> to `13.4986` <!-- [standard_metrics.json] -->) and Brenk-clean rates (`25.59%` <!-- [standard_metrics.json] --> to `19.49%` <!-- [standard_metrics.json] -->). **Hypothesis (not causally tested here):** stronger latent regularization and 50% decoder word dropout may trade token-level reconstruction fidelity against latent usage on a small training pool.

#### Q7. Why do charge states change the numbers?
RDKit standardization (`LargestFragmentChooser`, `Uncharger`, canonical tautomerization) altered `75.14%` <!-- [standardized/standardization_report.json] --> of Kd/Ki SMILES and lowered non-zero formal charge counts from `6,041` <!-- [standardized/standardization_report.json] --> to `140` <!-- [standardized/standardization_report.json] -->. Neutralizing ionic groups changes both chemical graph tokens and fragment-based descriptors, lowering VAE mean SA (`4.9313` <!-- [generator_v3.json] --> to `4.6691` <!-- [standardized/generator_v3.json] -->) while increasing FCD (`13.4986` <!-- [standard_metrics.json] --> to `16.0480` <!-- [standardized/standard_metrics.json] -->). **Split-size caveat:** because cross-split collisions moved into train, standardized splits (`8,533` <!-- [standardized/standardization_report.json] -->/`481` <!-- [standardized/standardization_report.json] -->/`835` <!-- [standardized/standardization_report.json] -->) differ from original splits (`7,971` <!-- [split_report.json] -->/`997` <!-- [split_report.json] -->/`992` <!-- [split_report.json] -->), so these differences are sensitivity observations rather than strictly paired comparisons.

#### Q8. What would protein-aware modelling add?
*(Future work only; not performed in this study.)* Adding explicit protein-pocket features—such as interaction fingerprints or 3D contact graphs—would let a scorer distinguish the same ligand bound tightly to one target and weakly to another, directly addressing the ligand-only limitation quantified in Q1 and enabling genuine target-conditioned generation later.

#### Q9. What does the Part D effectiveness map show?
Table 9 summarizes the strength of evidence behind every claim in MOL-X without upgrading weak or untested results.

#### Q10. What should small academic labs prioritize before trusting a pipeline?
Four concrete steps follow immediately: (1) enforce zero-overlap scaffold (and ideally alignment-based protein) splits before reporting *r*; (2) audit PDBbind protonation states early and document standardization shifts; (3) never report SELFIES validity, novelty, or Ro5 pass rates without FCD, SNN, SA, and Brenk alerts; and (4) validate docking pose recovery and scoring power separately, disallowing silent heuristic fallbacks.

### 6.3 Part D — Effectiveness Map

*Table 9. Effectiveness map of MOL-X claims, evidence, falsification conditions, and conservative status.*

| Claim | Evidence | Source File | What Would Falsify It | Status |
| --- | --- | --- | --- | --- |
| Scorer beats train-mean baseline | RF RMSE `1.5407` <!-- [scorer.json] --> vs `1.8659` <!-- [scorer.json] -->; *p* = `3.984e-32` <!-- [statistical_analysis_v2.json] --> | `scorer.json`, `statistical_analysis_v2.json` | Higher RMSE or overlapping CI vs train-mean | **supported** |
| Random split inflates *r* | RF `0.7088` <!-- [split_comparison.json] --> vs `0.5669` <!-- [split_comparison.json] --> scaffold vs `0.5012` <!-- [split_comparison.json] --> protein proxy | `split_comparison.json` | No gap across multiple split seeds | **supported** |
| Collapse mitigated by heuristic criteria | KL `8.1492` <!-- [generator_v3.json] --> (> 0.5), gap `0.0910` <!-- [generator_v3.json] --> (> 0.05) | `generator_v3.json` | Gap ≤ 0.05 on stricter or held-out reconstruction test | **weak** |
| VAE fidelity vs STONED-style | FCD `13.4986` <!-- [standard_metrics.json] --> vs `7.1995` <!-- [standard_metrics.json] -->; SNN `0.2367` <!-- [standard_metrics.json] --> vs `0.3776` <!-- [standard_metrics.json] --> | `standard_metrics.json` | Not supported—STONED-style scores better on FCD & SNN | **weak** |
| Brenk / QED / SA below real ligands | Brenk `19.49%` <!-- [standard_metrics.json] --> vs `56.09%` <!-- [standard_metrics.json] -->; QED `0.4153` <!-- [generator_v3.json] --> vs `0.4797` <!-- [generator_v3.json] -->; SA `4.9313` <!-- [generator_v3.json] --> vs `3.6335` <!-- [generator_v3.json] --> | `standard_metrics.json`, `generator_v3.json` | Matching real-ligand distributions on all three | **supported** |
| Redocking 4/5 < 2.0 Å | `1X70` `0.4770` <!-- [redocking.json] -->, `1IEP` `0.8593` <!-- [redocking.json] -->, `2B8L` `1.1665` <!-- [redocking.json] -->, `1HVR` `1.9828` <!-- [redocking.json] -->, `6LU7` `4.0306` <!-- [redocking.json] --> Å | `redocking.json` | Failure on larger non-covalent set or `1HVR` > 2.0 Å | **weak** |
| Docking scoring power | *r* = `-0.3337` <!-- [scoring_power.json] -->, *p* = `0.1111` <!-- [scoring_power.json] -->, *n* = `24` <!-- [scoring_power.json] --> | `scoring_power.json` | Significant negative *r* on larger CASF-style set | **weak** |
| Standardization sensitivity | `75.14%` <!-- [standardized/standardization_report.json] --> changed; SA `4.9313` → `4.6691` <!-- [standardized/generator_v3.json] -->; FCD `13.4986` → `16.0480` <!-- [standardized/standard_metrics.json] --> | `standardized/*.json` | Identical metrics on strictly paired fixed split | **supported** |
| Experimental validity | No wet-lab assay conducted | — | Any biochemical binding assay (*in vitro* Kd/Ki) | **not tested** |

### 6.4 Positioning by Task Scope

Table 10 positions MOL-X strictly by **task scope** relative to published tools; none of the external generative methods were executed on MOL-X data except our simplified STONED-style baseline.

*Table 10. Positioning by task scope (not performance).*

| Method / Benchmark | Primary Task | Main Contribution | Boundary vs. MOL-X |
| --- | --- | --- | --- |
| SMILES VAE [10] | SMILES latent generation | Continuous molecular design | Not re-run here; MOL-X uses SELFIES |
| SELFIES [9] | Molecular grammar | Guaranteed valence validity | Representation only |
| STONED [17] | Mutation exploration | Fast training-free traversal | Only a simplified version run here |
| GraphGA [18] | Graph genetic algorithm | Strong non-neural baseline | Not run (recommended next step) |
| REINVENT [19] | RL goal-directed design | Policy optimization | Not run (CPU scope) |
| JT-VAE [20] | Graph junction-tree VAE | Valid substructure trees | Not run (CPU scope) |
| GuacaMol / MOSES [21, 22] | Generative benchmarks | Standardized metrics | Definitions reused; ZINC/ChEMBL vs PDBbind |
| AutoDock Vina [30, 31] | Empirical docking | Open-source pose & score | External non-covalent binary |
| **MOL-X** | Integrated diagnostic audit | Separated leakage, collapse, FCD/Brenk, docking checks | Small CPU baseline; no wet-lab validation |

---

## 7. Limitations and Threats to Validity

1. **Ligand-only affinity scorer:** No 3D protein-pocket features or interaction fingerprints are used in RQ1–RQ3; 1,758 duplicate SMILES rows occur within original `train.csv` across different proteins.
2. **Protein-cluster proxy split (E1):** Greedy 3-mer Jaccard (≥ 0.15) clustering on longest-chain `SEQRES` sequences is not alignment-based 30% sequence identity; 146 SMILES (204 test rows) and 145 scaffolds (416 test rows) still overlapped.
3. **Standardization split-size shift (E2):** Moving cross-split collisions into train yielded 8,533/481/835 versus 7,971/997/992, precluding strictly paired comparison.
4. **Single split seed:** Scaffold and protein-cluster splits used seed 42; only model seeds varied.
5. **Small redocking & scoring-power sample:** Only 5 local receptors were redocked (3 UI targets unavailable locally), and 6 of 30 scoring-power complexes timed out (`n` = 24, *p* = 0.1111).
6. **Borderline 1HVR & covalent 6LU7:** 1HVR passed marginally (1.9828 Å) with a 46-vs-48 heavy-atom mismatch; 6LU7 failed (4.0306 Å) due to covalent N3 bonding.
7. **Stripped receptor waters/cofactors:** `meeko` removed `HETATM` records, waters, ions, and cofactors.
8. **Protonated primary ligands:** 60.0% of original `train.csv` ligands carry non-zero formal charge affecting QED, SA, and Ro5.
9. **Acyclic rows restricted to train:** All 962 empty-scaffold molecules reside in train.
10. **Single generative baseline & FCD reference:** No GraphGA, REINVENT, JT-VAE, or SMILES-LSTM baseline was executed; FCD used only 9,288 PDBbind training ligands as reference; `v3a_partial` ran on seed 0 only.
11. **Extreme affinity outliers:** 24 entries with pAff > 12.0 remain in the dataset for transparency.
12. **Demo UI separation & no wet-lab validation:** `backend/app/utils/generator.py` is demo-only, and all results are purely computational.

---

## 8. Conclusion

MOL-X demonstrates that rebuilding a small computational drug-discovery pipeline around exact experimental data, zero-overlap scaffold splits, and separated diagnostic metrics uncovers major weaknesses that headline metrics hide. On PDBbind v2020R1, random row splitting inflated ligand-only Pearson *r* by more than 0.20 relative to a protein-cluster proxy split; anti-collapse regularization raised VAE latent usage while worsening FCD and Brenk-clean pass rates; and local AutoDock Vina redocking recovered 4 of 5 native poses despite weak, non-significant scoring-power correlation (*r* = -0.3337, *p* = 0.1111). All code, splits, figures, and negative results are released openly to support transparent future benchmarking.

---

## Back Matter

**Data and Code Availability:** Scripts, raw JSON/CSV results (`scripts/results_v2/`, `scripts/results_v3/`), figures (`figures_v4/`), and Supplementary Table S1 (`supplementary_tables.xlsx`) are released under the MIT License at https://github.com/reyashwanthreddy343-byte/MOL-X. Raw PDBbind v2020R1 structures are not redistributed and must be obtained directly from the PDBbind+ portal.

**Author Contributions (CRediT):** Mandadi Yeshwanth Reddy: Software, Methodology, Data curation, Formal analysis, Writing – original draft. Madichetty Manoj Srivathsal: Resources, Validation, Investigation, Writing – review and editing.

**Funding:** See `author_todo.md` (to be confirmed by authors before submission).

**Competing Interests:** See `author_todo.md` (to be confirmed by authors before submission).

**Ethics:** Purely computational study using public datasets; no wet-lab experiments, human subjects, or animal subjects were involved.

**AI-Use Disclosure:** AI assistants (Claude, Gemini through the Antigravity IDE) were used to draft and refactor code, run analyses, and edit the manuscript. The authors reviewed the outputs and verified every reported number against saved result files (final sign-off tracked in `author_todo.md`).

**Acknowledgements:** We thank Penda Rakshita Yadhav, Laksh Kumar, and Narepalem Preethi for their support, and Prof. Balarama Murthy for supervision.

---

## References

1. Liu Z, Su M, Han L, Liu J, Yang Q, Li Y, Wang R-X. Forging the basis for developing protein–ligand interaction scoring functions. *Accounts of Chemical Research*. 2017;50(2):302–309. doi:10.1021/acs.accounts.6b00491.
2. Su M, Yang Q, Du Y, Feng G, Liu Z-H, Li Y, Wang R-X. Comparative assessment of scoring functions: The CASF-2016 update. *Journal of Chemical Information and Modeling*. 2019;59(2):895–913. doi:10.1021/acs.jcim.8b00545.
3. Wallach I, Heifets A. Most ligand-based classification benchmarks reward memorization rather than generalization. *Journal of Chemical Information and Modeling*. 2018;58(5):916–932. doi:10.1021/acs.jcim.7b00403.
4. Sieg J, Flachsenberg F, Rarey M. In need of bias control: Evaluating chemical data for machine learning in structure-based virtual screening. *Journal of Chemical Information and Modeling*. 2019;59(3):947–961. doi:10.1021/acs.jcim.8b00712.
5. Volkov M, Turk J-A, Drizard N, Martin N, Hoffmann B, Gaston-Mathé Y, Rognan D. On the frustration to predict binding affinities from protein–ligand structures with deep neural networks. *Journal of Medicinal Chemistry*. 2022;65(11):7946–7958. doi:10.1021/acs.jmedchem.2c00487.
6. Wu Z, Ramsundar B, Feinberg EN, et al. MoleculeNet: a benchmark for molecular machine learning. *Chemical Science*. 2018;9(2):513–530. doi:10.1039/c7sc02664a.
7. Huang K, Fu T, Gao W, et al. Therapeutics Data Commons: Machine learning datasets and tasks for drug discovery and development. *NeurIPS Datasets and Benchmarks Track*. 2021. doi:10.48550/arXiv.2102.09548.
8. Bemis GW, Murcko MA. The properties of known drugs. 1. Molecular frameworks. *Journal of Medicinal Chemistry*. 1996;39(15):2887–2893. doi:10.1021/jm9602928.
9. Krenn M, Häse F, Nigam A, Friederich P, Aspuru-Guzik A. Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation. *Machine Learning: Science and Technology*. 2020;1(4):045024. doi:10.1088/2632-2153/aba947.
10. Gómez-Bombarelli R, Wei JN, Duvenaud D, et al. Automatic chemical design using a data-driven continuous representation of molecules. *ACS Central Science*. 2018;4(2):268–276. doi:10.1021/acscentsci.7b00572.
11. Kingma DP, Welling M. Auto-encoding variational Bayes. *International Conference on Learning Representations (ICLR)*. 2014. doi:10.48550/arXiv.1312.6114.
12. Bowman SR, Vilnis L, Vinyals O, Dai AM, Jozefowicz R, Bengio S. Generating sentences from a continuous space. *Proceedings of the 20th SIGNLL Conference on Computational Natural Language Learning (CoNLL)*. 2016:10–21.
13. Kingma DP, Salimans T, Jozefowicz R, Chen X, Sutskever I, Welling M. Improved variational inference with inverse autoregressive flow. *Advances in Neural Information Processing Systems (NeurIPS)*. 2016;29:4743–4751.
14. Fu H, Li C, Liu X, Gao J, Celikyilmaz A, Carin L. Cyclical annealing schedule: A simple approach to mitigating KL vanishing. *Proceedings of NAACL-HLT*. 2019:240–250.
15. Lucas J, Tucker G, Grosse RB, Norouzi M. Don't blame the ELBO! A linear VAE perspective on posterior collapse. *Advances in Neural Information Processing Systems (NeurIPS)*. 2019;32:9403–9413.
16. Razavi A, van den Oord A, Poole B, Vinyals O. Preventing posterior collapse with δ-VAEs. *International Conference on Learning Representations (ICLR)*. 2019. doi:10.48550/arXiv.1901.03416.
17. Nigam A, Pollice R, Krenn M, dos Passos Gomes G, Aspuru-Guzik A. Beyond generative models: superfast traversal, optimization, novelty, exploration and discovery (STONED) algorithm for molecules using SELFIES. *Chemical Science*. 2021;12(20):7079–7090. doi:10.1039/d1sc00231g.
18. Jensen JH. A graph-based genetic algorithm and generative model/Monte Carlo tree search for the exploration of chemical space. *Chemical Science*. 2019;10(12):3567–3572. doi:10.1039/c8sc05372c.
19. Olivecrona M, Blaschke T, Engkvist O, Chen H. Molecular de-novo design through deep reinforcement learning. *Journal of Cheminformatics*. 2017;9:48. doi:10.1186/s13321-017-0235-x.
20. Jin W, Barzilay R, Jaakkola T. Junction tree variational autoencoder for molecular graph generation. *Proceedings of the 35th International Conference on Machine Learning (ICML), PMLR*. 2018;80:2323–2332.
21. Brown N, Fiscato M, Segler MHS, Vaucher AC. GuacaMol: Benchmarking models for de novo molecular design. *Journal of Chemical Information and Modeling*. 2019;59(3):1096–1108. doi:10.1021/acs.jcim.8b00839.
22. Polykovskiy D, Zhebrak A, Sanchez-Lengeling B, et al. Molecular Sets (MOSES): A benchmarking platform for molecular generation models. *Frontiers in Pharmacology*. 2020;11:565644. doi:10.3389/fphar.2020.565644.
23. Preuer K, Renz P, Unterthiner T, Hochreiter S, Klambauer G. Fréchet ChemNet Distance: A metric for generative models for molecules in drug discovery. *Journal of Chemical Information and Modeling*. 2018;58(9):1736–1741. doi:10.1021/acs.jcim.8b00234.
24. Bickerton GR, Paolini GV, Besnard J, Muresan S, Hopkins AL. Quantifying the chemical beauty of drugs. *Nature Chemistry*. 2012;4(2):90–98. doi:10.1038/nchem.1243.
25. Ertl P, Schuffenhauer A. Estimation of synthetic accessibility score of drug-like molecules based on molecular complexity and fragment contributions. *Journal of Cheminformatics*. 2009;1:8. doi:10.1186/1758-2946-1-8.
26. Lipinski CA, Lombardo F, Dominy BW, Feeney PJ. Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings. *Advanced Drug Delivery Reviews*. 2001;46(1–3):3–26.
27. Veber DF, Johnson SR, Cheng HY, Smith BR, Ward KW, Kopple KD. Molecular properties that influence the oral bioavailability of drug candidates. *Journal of Medicinal Chemistry*. 2002;45(12):2615–2623. doi:10.1021/jm020017n.
28. Baell JB, Holloway GA. New substructure filters for removal of pan assay interference compounds (PAINS) from screening libraries and for their exclusion in bioassays. *Journal of Medicinal Chemistry*. 2010;53(7):2719–2740. doi:10.1021/jm901137j.
29. Brenk R, Schipani A, James D, et al. Lessons learnt from assembling screening libraries for drug discovery for neglected diseases. *ChemMedChem*. 2008;3(3):435–444. doi:10.1002/cmdc.200700139.
30. Trott O, Olson AJ. AutoDock Vina: Improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. *Journal of Computational Chemistry*. 2010;31(2):455–461. doi:10.1002/jcc.21334.
31. Eberhardt J, Santos-Martins D, Tillack AF, Forli S. AutoDock Vina 1.2.0: New docking methods, expanded force field, and Python bindings. *Journal of Chemical Information and Modeling*. 2021;61(8):3891–3898. doi:10.1021/acs.jcim.1c00203.
32. Forli Lab. Meeko: preparation of small molecules for AutoDock (v0.8.0). GitHub repository: https://github.com/forlilab/meeko.
33. Landrum G, et al. RDKit: Open-source cheminformatics (version 2026.3.1). https://www.rdkit.org.

---

## Supplementary Information

Full number-to-source traceability (**Table S1**) and additional experiment breakdowns are provided in `supplementary_tables.xlsx`. Reproduction commands from the repository root:

```bash
pip install -r backend/requirements.txt
python scripts/preprocess_pdbbind_v2.py
python scripts/prepare_receptors.py
python scripts/train_scorer_v2.py
python scripts/learning_curve_v2.py
python scripts/train_vae_v3.py
python scripts/compute_standard_metrics.py
python scripts/run_e1_split_comparison_v3.py
python scripts/preprocess_v3_standardized.py
python scripts/run_e2_scorer_and_metrics_v3.py --skip-scorer --with-vae
python scripts/make_figures_v4.py
```
