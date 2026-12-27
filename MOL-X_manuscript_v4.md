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

> **How to Read This Paper**
> - **Chemists & biologists:** Start with the Plain-Language Summary, then read Sections **A1–A7** (biology ladder and `1IEP` contacts), **B1–B2** (charge, tautomers, `pAff`), and **C6–C7** (docking limits) before skimming Results (Sec. 5).
> - **Machine-learning readers:** Skim **A1–A3**, focus on **B1–B2** (why PDBbind labels and protonation matter), then read **C1–C5** (splits, collapse diagnostics, metric table), Methods (Sec. 4), and Discussion (Sec. 6).
> - **Non-specialists:** Read the Plain-Language Summary, **A1–A3**, **C1**, **C4** (exam **analogy**), and the *What this does and does not show* note below each table.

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

### Questions This Paper Answers
| ID | Question | Where Answered |
| --- | --- | --- |
| **Q1** | If the scorer never sees the protein, what can *r* = 0.5669 mean? | Sec. 5.1, Sec. 6.2 Q1 |
| **Q2** | Where does 3D enter MOL-X, and what does it prove? | Sec. A3, Sec. 5.6, Sec. 6.2 Q2 |
| **Q3** | Why is a good pose not strong binding? | Sec. A7, Sec. 6.2 Q3 |
| **Q4** | Why does random splitting make *r* look higher? | Sec. C4, Sec. 5.2, Sec. 6.2 Q4 |
| **Q5** | Why is 0.9998 validity not quality? | Sec. C5, Sec. 5.5, Sec. 6.2 Q5 |
| **Q6** | Why did fixing collapse not improve fidelity? | Sec. C2, Sec. 5.4, Sec. 6.2 Q6 |
| **Q7** | Why do charge states change the numbers? | Sec. B1, Sec. 5.3, Sec. 6.2 Q7 |
| **Q8** | What would protein-aware modelling add? | Sec. 6.2 Q8 (future work) |

*Forward-reference note:* Technical terms appearing in the Introduction—`Kd`/`Ki`/`IC50`, `pAff`, `Bemis–Murcko scaffold`, `SELFIES`, `VAE`, `KL`, `posterior collapse`, `free bits`, `word dropout`, `FCD`, `SNN`, `Brenk alerts`, `AutoDock Vina`, `redocking`, and `RMSD`—are defined in plain words before use in Section 2 (Parts A–C) and summarized in Appendix A.

---

## 2. Domain Foundations

### A1. What is a drug and how does it work?
Most human diseases involve a biological process running too fast, too slowly, or in the wrong place. Cells carry out almost every task—copying genetic material, sending signals, breaking down fuel, fighting infection—using specialized molecular machines called proteins. When a disease strikes, doctors often look for a small chemical molecule that can change the behavior of one specific protein linked to that disease.

A **drug** is a molecule designed or discovered to adjust a biological target inside the body in a useful, safe way. The protein it targets is called a **drug target**. The small molecule that attaches to the target is called a **ligand** (defined in Sec. A3). Depending on the disease, a drug can act in two opposite ways. An **inhibitor** blocks a protein's normal job, like putting a wooden block inside a gear so a viral enzyme cannot copy itself. An **activator** pushes a protein to work harder when normal activity has dropped too low.

Not every molecule that binds a protein in a test tube or on a computer is a drug. Early on, researchers test thousands of **candidates**—molecules that might bind a target. Only a tiny fraction ever survive years of safety, absorption, metabolism, animal, and human trials to become an **approved drug**. Everything generated or scored in this paper is strictly a computational candidate, never an approved medicine or a proven active compound.

**Why this matters for MOL-X:** MOL-X evaluates only early computer models for candidates; it never tests clinical efficacy, toxicity, or human safety.

### A2. What is a protein?
Proteins are long chains built from twenty standard chemical building blocks called **amino acids**. Each amino acid shares a common backbone—an amine group (`–NH2`), a central carbon, and a carboxylic acid group (`–COOH`)—plus one unique side chain that determines whether it likes water, dislikes water, carries a positive charge, carries a negative charge, or contains a flat ring.

Cells link amino acids head-to-tail through strong **peptide bonds**, creating a flexible ribbon with a defined starting end and finishing end. Biologists describe protein architecture in four nested levels:
1. **Primary structure:** The exact linear order of amino acids along the chain, written as a string of letters (the **sequence**).
2. **Secondary structure:** Short local shapes formed when nearby backbone atoms attract one another, such as coiled **alpha-helices** and flat **beta-sheets**.
3. **Tertiary structure:** The complete three-dimensional fold of one entire chain, tucked so oily side chains hide inside away from water and polar side chains face outward toward cellular fluid.
4. **Quaternary structure:** Two or more folded chains assembling into a larger working complex.

Because protein chains fold reliably into specific shapes, two proteins with very different amino-acid sequences can fold into different cavities, although homologous sequences often share pockets. **Folding** is what turns a flat text sequence into a working three-dimensional machine with grooves and pockets that small molecules can recognize.

**Why this matters for MOL-X:** In Experiment E1, MOL-X groups proteins using their primary sequence (`SEQRES` text) as a rough proxy for similarity, because proteins with similar sequences often share similar 3D pockets.

### A3. Q: Why does 3D shape matter, and why is it not the whole story?
A folded protein does not look like a smooth marble. Its surface contains clefts, tunnels, and cavities called **binding pockets**. A **ligand** is a smaller organic molecule that settles inside one of those pockets to modify the protein's behavior.

Think of a classic **analogy**: a lock and a key. Only a key whose bumps and grooves match the inside of the lock fits comfortably enough to turn the cylinder. In the same way, a ligand must match a pocket's 3D shape so its atoms do not bump into the protein wall while reaching complementary corners.

However, the lock-and-key **analogy** breaks down in real cells. Proteins are not rigid brass locks; their loops breathe, open, and shift shape as ligands approach. Small molecules are also flexible and twist as they bind. Furthermore, a ligand that fits a pocket geometrically might still prefer floating freely in water if its chemical charges clash with the pocket lining. Shape is therefore necessary for binding, yet shape alone never guarantees tight affinity.

**Why this matters for MOL-X:** MOL-X's affinity scorer (RQ1) and SELFIES generator (RQ4–RQ5) are purely **2D** models that never see 3D pocket shape; 3D atomic coordinates enter MOL-X strictly inside two standalone docking checks (RQ6).

### A4. Ligand vs. protein: how big is each?
Drug targets and small-molecule ligands operate on vastly different size scales. A typical globular protein chain contains hundreds of amino acids and thousands of atoms (often 20,000–100,000 Da in molecular weight). By contrast, an oral small-molecule ligand is compact enough to slip through cell membranes and squeeze inside a pocket on the protein surface.

In our PDBbind v2020R1 generator training pool (`generator_smiles.csv`, *n* = `9,288` <!-- [split_report.json] --> unique canonical SMILES after filtering to `5–60` <!-- [split_report.json] --> heavy atoms), ligand heavy-atom counts (counting all non-hydrogen atoms) span a minimum of `5` <!-- [derived: min heavy atoms in generator_smiles.csv train] -->, a median of `27.0` <!-- [derived: median heavy atoms in generator_smiles.csv train] -->, a mean of `27.52` <!-- [derived: mean heavy atoms in generator_smiles.csv train] -->, and a maximum of `60` <!-- [derived: max heavy atoms in generator_smiles.csv train] -->. That compact footprint allows a single ligand to engage a focused cluster of pocket residues rather than coating the whole protein.

**Why this matters for MOL-X:** Keeping the generator pool within `5–60` heavy atoms keeps sequence lengths tractable on CPU and excludes tiny buffer ions and huge peptide chains that behave very differently from small molecules.

### A5. Where do structures and affinities come from?
Every 3D protein–ligand complex in this study began in a wet laboratory. Structural biologists purify a protein, mix it with a ligand, grow microscopic crystals, and shine X-rays through them (**X-ray crystallography**). The diffraction pattern reveals an electron-density map that scientists convert into 3D atomic coordinates and upload to the **Protein Data Bank (PDB)**. Each PDB file is a **static snapshot** taken in a frozen crystal, not a live movie of a protein moving in warm cellular water. Image sharpness is measured by **resolution** in Ångströms (1 Å = 10^-10 m): smaller numbers mean sharper atomic detail, whereas poorer resolution leaves side-chain positions blurrier.

Because a PDB file shows *where* atoms sit without stating *how tightly* they stick, curators built **PDBbind** [1] by reading the original research papers linked to each PDB entry and recording published binding constants. That curation is invaluable, yet real literature data carries **noisy labels**: different laboratories use different buffers, temperatures, pH values, and assay protocols.

**Why this matters for MOL-X:** PDBbind v2020R1 (`19,037` <!-- [split_report.json] --> index lines) mixes many labs and experimental setups, which explains why strict filtering (exact `=` Kd/Ki only, separating IC50) is essential before modeling.

### A6. Non-covalent forces and a worked contact example (`1IEP`)
For a ligand to leave water and sit inside a protein pocket, five **non-covalent forces** must outweigh the energy cost of pushing water away (**desolvation**):
1. **Hydrogen bonds:** Directional attractions between a hydrogen on an electronegative donor (`N–H`, `O–H`) and a lone pair on an acceptor (`N`, `O`), typically within about `3.5 Å` between heavy atoms.
2. **Salt bridges (electrostatics):** Attractions between opposite formal charges (e.g., `+1` meeting `–1`).
3. **Hydrophobic effect:** Burying oily carbon surfaces inside a nonpolar pocket frees ordered water molecules back into bulk liquid, supplying favorable **entropy**.
4. **Aromatic (`π–π` and cation–`π`) interactions:** Stacking between flat rings or between a ring and a positive charge.
5. **van der Waals forces:** Close-range attractions rewarding tight, clash-free packing.

We computed heavy-atom nitrogen/oxygen pairs within `3.5 Å` directly from our local PDBbind files (`1iep_protein.pdb`, header `1IEP_PROTEIN`, chain `A`; species/full title omitted in PDBbind's stripped header; and `1iep_ligand.sdf`). Background crystal structure `1IEP` (imatinib bound to Abl kinase) was originally reported by Nagar et al. (2002) [VERIFY].

*Box A1. Donor–acceptor polar contacts <= 3.5 Å in local 1IEP (RDKit-typed ligand groups).*

| Ligand Group | Ligand Role | Protein Residue (Chain) | Protein Atom | Distance (Å) |
| --- | --- | --- | --- | ---: |
| aniline NH* | donor | `THR315(A)` | `OG1` (both) | `2.88` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |
| amide C=O* | acceptor | `ASP381(A)` | `N` (donor) | `2.90` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |
| pyridine/pyrimidine N* | acceptor | `MET318(A)` | `N` (donor) | `2.90` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |
| amide NH* | donor | `GLU286(A)` | `OE2` (acceptor) | `3.00` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |

*SDF atom IDs: aniline NH = `N3`, amide C=O = `O0`, pyridine/pyrimidine N = `N1`, amide NH = `N5`. Excluded acceptor–acceptor pairs <= 3.5 Å: piperazine/amine N (`N6`)–`ILE360(A) O` (`2.67 Å`), piperazine/amine N (`N6`)–`HIS361(A) O` (`3.19 Å`), and pyridine/pyrimidine N (`N1`)–`MET318(A) O` (`3.43 Å`).*

Only these four donor–acceptor pairs satisfy both distance (`<= 3.5 Å`) and RDKit/residue hydrogen-bond role compatibility in our neutral-SDF local calculation: aniline NH to `THR315(A) OG1` (`2.88 Å`), amide C=O to `ASP381(A) N` (`2.90 Å`), pyridine/pyrimidine N to `MET318(A) N` (`2.90 Å`), and amide NH to `GLU286(A) OE2` (`3.00 Å`). Three short acceptor–acceptor contacts (`2.67`, `3.19`, and `3.43 Å`) were excluded by donor/acceptor typing (note that piperazine N may act as a donor when protonated at pH `7.4`).

**Why this matters for MOL-X:** Seeing real Ångström-scale polar contacts explains why ligand-only 2D fingerprints cannot directly measure whether a pocket's donors and acceptors align.

### A7. Q: Why is a good pose not strong binding?
Docking programs score how well a ligand sits in a pocket, and redocking asks whether the program puts a known ligand back near its crystal coordinates (RMSD `< 2.0 Å`). Yet a geometrically accurate **pose** does not automatically predict **strong binding affinity**.

Why? Real binding energy depends on subtle energetic terms—water **desolvation**, **conformational entropy** lost when flexible bonds freeze, **protein flexibility** around the pocket, and local protonation shifts—that AutoDock Vina's fast empirical scoring function only partly captures. Two ligands can both snap neatly into the right spot (`RMSD < 2.0 Å`), yet one binds tightly while the other binds weakly because water pays a different energetic price around it.

**Why this matters for MOL-X:** In MOL-X, `4` of `5` local targets redocked under `2.0 Å` <!-- [redocking.json] -->, yet Vina scoring power across `24` <!-- [scoring_power.json] --> test complexes was weak and non-significant (*r* = `-0.3337` <!-- [scoring_power.json] -->, *p* = `0.1111` <!-- [scoring_power.json] -->).

![F1: Biology ladder and local 1IEP contacts](figures_v4/F1_biology_ladder.png)

*Figure F1. (A) Schematic sequence-to-fold progression. (B) Real heavy-atom N/O contacts <= 3.5 A computed from local 1iep_protein.pdb and 1iep_ligand.sdf. (C) Summary showing redocking pose recovery (4/5 < 2.0 A) vs scoring power (r = -0.3337, p = 0.1111, n = 24). What this does NOT establish: distance alone does not prove hydrogen orientation, and pose recovery does not prove affinity ranking.*

### B1. Essential organic chemistry: bonds, charge, tautomers, shape, and covalent warheads
Molecules are built from **atoms** (primarily carbon `C`, hydrogen `H`, nitrogen `N`, oxygen `O`, sulfur `S`, phosphorus `P`, and halogens such as `F`, `Cl`, `Br`) joined by **covalent bonds** that share electrons. Single bonds can twist freely; double and triple bonds are shorter and rigid. Specific small clusters of atoms recur across medicines and dictate chemical behavior; these are called **functional groups** (for example, an alcohol `–OH`, an amine `–NH2`, an amide `–CONH–`, or a carboxylic acid `–COOH`).

When two bonded atoms pull electrons unequally—such as oxygen pulling electrons away from hydrogen or carbon—the bond develops **polarity** (partial positive and partial negative ends). Polar groups dissolve happily in water and form hydrogen bonds; nonpolar hydrocarbon groups prefer oily pockets.

Real molecules inside cells do not keep static textbook drawings. **pH** measures how acidic or basic a water solution is (normal human blood is near pH `7.4`). Each acidic or basic functional group has a **p*K*a** value describing the pH at which half its copies carry a proton (`H+`) and half do not. Losing or gaining a proton changes an atom's **formal charge** (for example, neutral acetic acid `CH3COOH` loses `H+` to become negatively charged acetate `CH3COO–`, charge `–1`). This process is called **ionization**. A molecule carrying both a positive and a negative charge at once—such as an amino acid in water—is a **zwitterion** (net charge `0`, yet strongly polar at both ends).

Proton movement also creates **tautomers**: rapidly interconverting isomers where a hydrogen hops to a different atom while a double bond shifts (for example, a **keto** carbonyl `C=O` beside a `CH` group shifting into an **enol** `C=C–OH`). In solution they behave as one substance, yet software reading SMILES strings treats two tautomers as *different* molecules unless standardized.

Three-dimensional geometry adds three more layers:
- **`R/S` chirality:** A carbon bonded to four different groups exists as two mirror-image shapes that cannot overlap (like left and right hands, an **analogy** chemists use daily). Because protein pockets are built from chiral amino acids, one mirror image often fits far better than the other.
- **`E/Z` double-bond geometry:** Rigid double bonds lock attached groups on opposite (`E`) or same (`Z`) sides (assigned by atom-priority rules).
- **Conformers:** Distinct 3D shapes a single flexible molecule adopts as single bonds rotate.

Finally, most drugs bind reversibly through **non-covalent** attractions, whereas **covalent inhibitors** attach a mildly reactive **warhead** that forms a permanent chemical bond with a reactive pocket residue (such as cysteine).

Figure F2 displays three real RDKit-rendered examples of chemistry that affects machine learning: acetic acid versus acetate (ionization), a keto–enol pair (tautomerism), and `L`-alanine (chirality).

**Why this matters for MOL-X:** In our original `processed_v2/train.csv` cohort, `60.0%` (`4,779` <!-- [derived: train.csv formal charge count] --> of `7,971` <!-- [split_report.json] -->) carry non-zero formal charge inherited from PDBbind. In Experiment E2, RDKit standardization (`LargestFragmentChooser`, `Uncharger`, canonical tautomerization) changed `75.14%` <!-- [standardized/standardization_report.json] --> of Kd/Ki SMILES strings and lowered non-zero charge counts from `6,041` <!-- [standardized/standardization_report.json] --> to `140` <!-- [standardized/standardization_report.json] -->. Separately, covalent bond formation explains why non-covalent AutoDock Vina failed to redock SARS-CoV-2 main protease inhibitor N3 in `6LU7` (`4.0306 Å` <!-- [redocking.json] -->).

### B2. Concentrations, binding constants (`Kd`, `Ki`, `IC50`), Δ*G°*, and `pAff`
Chemists express concentration in **molar (M)** units—moles of dissolved molecule per liter of water. Because potent drugs act in tiny amounts, laboratories report smaller prefixes: millimolar (`1 mM = 10^-3 M`), micromolar (`1 µM = 10^-6 M`), nanomolar (`1 nM = 10^-9 M`), and picomolar (`1 pM = 10^-12 M`).

Three experimental numbers describe binding strength:
- **`Kd` (dissociation constant):** Equilibrium molar concentration where half of protein binding sites are occupied (`P + L ⇌ PL`). Smaller `Kd` means tighter binding.
- **`Ki` (inhibition constant):** Equilibrium constant measuring how tightly a competitive inhibitor blocks an enzyme.
- **`IC50` (half-maximal inhibitory concentration):** Concentration cutting measured assay activity by `50%`. By the **Cheng–Prusoff** relation for competitive inhibitors, `IC50 = Ki × (1 + [S]/Km)`, meaning `IC50` depends on substrate concentration `[S]` and specific lab assay setup. That is why MOL-X stores `5,865` <!-- [split_report.json] --> `IC50` rows separately rather than mixing them into `Kd`/`Ki`.

Thermodynamics links `Kd` to the standard Gibbs free energy of binding via:

$$\Delta G^\circ = R T \ln K_d$$

where `R` is the gas constant and `T` is absolute temperature (`K`). Tighter binding (smaller `Kd`) gives a *more negative* `ΔG°`.

Because raw `Kd`/`Ki` values span twelve orders of magnitude, models predict the negative base-10 logarithm of molar affinity:

$$\mathrm{pAff} = -\log_{10}(\text{affinity in M})$$

*Box B1. Molar concentration, pAff, and approximate free energy at 298 K.*

| Prefix | Molar (M) | pAff | Approx. Δ*G°* at 298 K (kcal/mol) |
| --- | ---: | ---: | ---: |
| 1 mM | 10^-3 | 3.0 | -4.09 |
| 1 µM | 10^-6 | 6.0 | -8.18 |
| 1 nM | 10^-9 | 9.0 | -12.27 |
| 1 pM | 10^-12 | 12.0 | -16.36 |

**Q: Why take `-log10`?**  
Without a logarithm, a weak binder (`10^-3 M`) is a million times larger numerically than a strong binder (`10^-9 M`). A squared-error regression model would focus almost entirely on predicting weak binders and ignore clinically relevant nanomolar differences. Taking `-log10` puts every tenfold shift on an equal linear step, and the minus sign flips direction so larger `pAff` conveniently means tighter binding.

**Q: What does 1 pAff unit—or our scorer RMSE—mean in concentration?**  
Because `pAff` is a base-10 logarithm, an error of **`1.0` pAff unit** equals a **`10.0`-fold** (`10^1` <!-- [derived: 10^1 concentration ratio] -->) error in molar concentration. Our scaffold-split RandomForest achieves test RMSE = `1.5407` <!-- [scorer.json] --> pAff units, which corresponds to an root-mean-square fold-error of roughly **`34.7`-fold** (`10^1.5407` <!-- [derived: 10^RMSE from scorer.json] -->) in raw Kd/Ki concentration. Reporting raw concentration fold-error makes clear that `r = 0.5669` <!-- [scorer.json] --> we do not claim triage utility; an RMS error of `1.5407` <!-- [scorer.json] --> pAff units is about `34.7`-fold (derived).

**Why this matters for MOL-X:** Inequality labels (`<`, `>`, `<=`, `~`) give only a range rather than an exact point on the `pAff` scale, so `scripts/preprocess_pdbbind_v2.py` drops them rather than inventing exact numbers.

### B3. Quick Worked Examples: Why Standardization Matters Chemically
Consider a carboxylic acid ligand co-crystallized with a protein pocket. In one PDB file, the oxygen carries a negative charge (`–COO–`, charge `–1`); in another crystal or literature entry, the same ligand appears neutral (`–COOH`, charge `0`). Without standardization, canonical SMILES treats those two states as distinct molecules, even though they represent the exact same parent compound in water. The same issue occurs with protonated aliphatic amines (`–NH3+` versus `–NH2`) and with aromatic rings carrying a mobile hydrogen atom across two nitrogen positions (tautomers).

Applying RDKit's `LargestFragmentChooser` removes stray crystallization salts and buffer ions (such as `Cl–` or `Na+`) that do not belong to the active ligand. Applying `Uncharger` restores acidic and basic groups to a uniform neutral reference state whenever chemically permitted. Finally, `TautomerEnumerator.Canonicalize` collapses tautomeric variants onto one deterministic pattern. In Experiment E2, those three steps left `0` failed records across all `9,960` <!-- [standardized/standardization_report.json] --> main rows while altering `7,484` <!-- [standardized/standardization_report.json] --> strings—demonstrating that crystallographic protonation choices are widespread rather than rare edge cases.

![F2: Real RDKit molecule chemistry examples](figures_v4/F2_molecule_ladder.png)

*Figure F2. Real RDKit-rendered examples of ionization (acetic acid vs acetate), tautomerism (acetone vs prop-1-en-2-ol), and chirality (L-alanine). What this does NOT establish: neutral forms do not represent dominant protonation states at every protein pocket pH.*

### C1. Three tasks side by side
MOL-X keeps three distinct computational tasks separate so success on one cannot disguise failure on another:

*Box C1. Three MOL-X tasks side by side.*

| Dimension | Affinity Prediction (Scorer) | Molecular Generation (VAE) | Docking (AutoDock Vina) |
| --- | --- | --- | --- |
| **Input** | 2,048-bit Morgan FP (`r = 2`) | SELFIES token sequence | Receptor PDBQT + fresh 3D conformer |
| **Output** | Predicted `pAff` number | Candidate canonical SMILES | 3D pose (Å) + empirical score (kcal/mol) |
| **What a correct answer means** | Low error vs. held-out experimental Kd/Ki | Samples follow reference chemical distribution | Native-like pose (< 2.0 Å) or correlated affinity |
| **Main metrics** | Pearson *r*, Spearman *ρ*, RMSE, MAE | Validity, uniqueness, novelty, FCD, SNN, QED, SA, Brenk | Heavy-atom RMSD, scoring-power *r* |
| **What it cannot say** | Whether a molecule binds a *specific* pocket | Whether a molecule binds any protein or is safe | Whether a pose predicts true free energy or biology |
| **3D structure used?** | **no** | **no** | **yes (pose + score only)** |

### C2. Machine-learning building blocks in plain words
- **Features:** The numerical columns fed into a model (for MOL-X's scorer, binary bits showing which small chemical pieces appear in a ligand).
- **Labels:** The known ground-truth answers the model learns to predict (here, experimental `pAff`).
- **Train / validation / test sets:** Three separated portions of the data. The model learns from *train*, settings are tuned on *validation*, and final performance is measured once on *test*.
- **Overfitting:** When a model memorizes quirks of the training examples and fails to generalize to new data.
- **Seeds:** Fixed starting numbers for random generators so shuffling and training can be repeated identically, and variation across multiple seeds measures stability.
- **Hyperparameters:** Human-chosen knobs set before training (tree depth, learning rate, dropout), distinct from learned weights.
- **Random Forest (RF):** An ensemble of many decision trees trained on random subsets of data and features; predictions are averaged across trees, making RF strong and steady on tabular fingerprints.
- **Multilayer Perceptron (MLP):** A standard feedforward neural network stacking linear layers with nonlinear activations and dropout.
- **Gated Recurrent Unit (GRU):** A sequence neural network that reads one token at a time while maintaining a running memory vector.
- **Autoencoder:** Two networks trained together—an encoder compressing an input into a compact code `z`, and a decoder rebuilding the input from `z`.
- **Variational Autoencoder (VAE):** An autoencoder whose encoder outputs a smooth Gaussian distribution (`μ`, `σ²`) instead of a single point, allowing random new molecules to be sampled from `N(0, I)`.
- **Latent space:** The continuous multi-dimensional vector space holding compressed codes `z`.
- **KL divergence (KL):** A statistical penalty measuring how far the encoder's distribution drifts from the standard normal prior `N(0, I)`.
- **Posterior collapse:** A failure mode where the encoder ignores the input and matches the prior everywhere, making `z` uninformative.
- **Teacher forcing:** During training, feeding the decoder the true previous token rather than its own previous guess.
- **Word dropout:** Randomly hiding a fraction of teacher-forced input tokens (replacing them with `<unk>`) so the decoder relies more on `z`.
- **Free bits:** Setting a minimum KL floor per latent dimension so the optimizer gets no reward for collapsing that dimension below the floor.
- **KL warmup:** Gradually increasing the KL penalty weight `β` from `0` during early epochs so reconstruction stabilizes before regularization strengthens.

**Q: Why does low KL mean the decoder ignores `z`?**  
KL equals zero only when `q(z|x)` is identical to `N(0, I)` for every single input molecule `x`. In that case, `z` carries zero bits of information distinguishing molecule A from molecule B—it is pure random noise. Yet an autoregressive GRU decoder can still achieve low reconstruction loss simply by predicting the next SELFIES token from local syntax, ignoring `z` completely.

**Q: Why can raw KL mislead?**  
When free bits enforces a minimum KL floor per dimension, total KL stays non-zero even if the decoder largely ignores `z`. Measuring only raw KL would falsely declare collapse solved. MOL-X therefore checks the **encoded-minus-prior teacher-forced accuracy gap**: how much better the decoder reconstructs a molecule when given its real encoded vector `μ` instead of random noise `z ~ N(0, I)`.

### C3. Representations and a real round-trip example
**SMILES** writes a molecular graph as a flat text string. **Canonical SMILES** picks one unique traversal order so duplicates can be detected reliably. **SELFIES** [9] uses a formal grammar guaranteeing valence-valid decoding from any valid token list. **Morgan fingerprints** hash local circular neighborhoods into fixed binary vectors (`2,048` bits, radius `2`). **Bemis–Murcko scaffolds** [8] keep only ring cores and connecting linkers so analogue families stay together.

To confirm SELFIES round-trips cleanly on real data, we took the first training molecule from `generator_smiles.csv`:
- Original SMILES: `Bc1ccc([C@H](O)CCc2ccc(O)c(C(=O)[O-])c2)cc1`
- Encoded SELFIES length: `37` <!-- [derived: generator_smiles.csv train row 0 round-trip] --> tokens
- Decoded canonical SMILES: `Bc1ccc([C@H](O)CCc2ccc(O)c(C(=O)[O-])c2)cc1` (`exact_match = True`).

### C4. Splits and data leakage
Think of evaluating a machine-learning model like grading a student with an **analogy**: a closed-book final exam. If the student receives a copy of the exact exam questions the night before (a **random row split** leaking identical ligands and scaffolds), the student earns a high score by memorizing answers rather than understanding chemistry.

Experiment E1 shows this quantitatively on the exact same `9,960` <!-- [split_report.json] --> complexes:
- **Random row split:** `232` <!-- [split_comparison.json] --> unique SMILES (`288` <!-- [split_comparison.json] --> test rows) and `314` <!-- [split_comparison.json] --> unique scaffolds (`602` <!-- [split_comparison.json] --> test rows) leaked into test, inflating RandomForest *r* to `0.7088` <!-- [split_comparison.json] --> and MLP *r* to `0.7135` <!-- [split_comparison.json] -->.
- **Bemis–Murcko scaffold split:** `0` <!-- [split_comparison.json] --> SMILES and `0` <!-- [split_comparison.json] --> non-empty scaffold overlap; RandomForest dropped to `0.5669` <!-- [split_comparison.json] --> and MLP to `0.5264` <!-- [split_comparison.json] -->.
- **Protein-cluster proxy split (`3`-mer Jaccard ≥ `0.15`):** RandomForest dropped further to `0.5012` <!-- [split_comparison.json] --> and MLP to `0.4410` <!-- [split_comparison.json] --> (`146` <!-- [split_comparison.json] --> overlapping SMILES remain because it is a sequence-similarity proxy, not alignment clustering).

### C5. What do the scores tell us?

*Box C2. Plain-language guide to every metric used in MOL-X.*

| Metric | Plain Meaning | Good Direction | What It Cannot Tell You |
| --- | --- | --- | --- |
| Pearson *r* | Linear match between predicted and true pAff | Higher (→ 1) | Whether predictions are shifted or scaled properly |
| Spearman *ρ* | Rank-order agreement between predicted and true pAff | Higher (→ 1) | Exact numerical gap or calibration error |
| RMSE | Root-mean-square error in pAff units | Lower (→ 0) | Target-specific recognition on unseen proteins |
| MAE | Average absolute error in pAff units | Lower (→ 0) | Sensitivity to rare huge misses |
| Validity | Fraction of outputs RDKit parses | Higher (→ 1) | Stability, toxicity, or usefulness (saturated by SELFIES) |
| Uniqueness | Fraction of valid outputs that are distinct | Higher (→ 1) | Quality or similarity to real medicines |
| Novelty | Fraction absent from the training set | Higher (→ 1) | Whether new molecules are sensible (noise is novel) |
| IntDiv | Average pairwise dissimilarity inside samples | Higher (→ 1) | Whether molecules resemble target space |
| FCD | Distance between pretrained embedding distributions | Lower (→ 0) | Potency against a chosen protein pocket |
| SNN | Mean similarity to closest training molecule | Context-dependent | Exact novelty vs memorization trade-off |
| QED | Desirability score centered on approved oral drugs | Higher (→ 1) | Actual absorption, safety, or binding affinity |
| SA | Estimated synthetic difficulty (1–10) | Lower (→ 1) | Exact lab yield or step count |
| Lipinski Ro5 | Upper bounds on MW, logP, HBD, HBA | Pass | Quality when generated molecules are simply smaller |
| Veber | Upper bounds on TPSA and rotatable bonds | Pass | In vivo oral bioavailability |
| PAINS | Flags promiscuous screening-assay troublemakers | Clean (pass) | Absence of all off-target effects |
| Brenk | Flags reactive, unstable, or hazardous motifs | Clean (pass) | Clinical toxicity clearance |
| Vina score | Empirical predicted binding energy (kcal/mol) | More negative | True free energy Δ*G°* or absolute affinity |
| RMSD | Heavy-atom pose distance to crystal ligand (Å) | Lower (< 2.0 Å) | Whether the ligand binds tightly |

### C9. Plain-language statistical & descriptor primer
- **MW (molecular weight):** Total mass of a molecule in Daltons (Da); larger ligands diffuse less easily across cell membranes.
- **logP (lipophilicity):** Logarithm of oil-versus-water preference; negative values favor water, high values favor grease and risk poor solubility.
- **TPSA (topological polar surface area):** Combined surface area (Å²) of polar atoms (`N`, `O`, attached `H`); high TPSA slows passive membrane crossing.
- **HBD / HBA:** Counts of hydrogen-bond donors (`N–H`, `O–H`) and acceptors (`N`, `O`) available for polar contacts.
- **Rotatable bonds:** Single bonds that twist freely outside rings; more rotatable bonds increase conformational flexibility and entropy cost on binding.
- **Tanimoto similarity:** Fraction of shared chemical fingerprint bits between two molecules (`0` = no overlap, `1` = identical fingerprint).
- **Spearman *ρ*:** Rank-order correlation checking whether higher predicted scores correspond to higher true rankings regardless of straight-line shape.
- **Bootstrap 95% CI:** Range obtained by resampling held-out test molecules with replacement `1,000` times to show finite-sample uncertainty.
- **Paired Wilcoxon signed-rank test:** Non-parametric test checking whether molecule-level error differences between two models on the exact same test set are shifted away from zero.
- ***p*-value:** Probability of observing a result at least as extreme *if the null hypothesis of no effect were true*. It is **not** the probability that a model is right or practically useful.
- **Mean ± std over seeds:** Average and standard deviation across repeated random seeds, separating consistent behavior from lucky runs.

### C6. Docking basics
Molecular docking searches where a ligand fits inside a fixed 3D bounding box around a protein pocket. **AutoDock Vina** [30, 31] tries thousands of orientations and bond twists (`exhaustiveness = 8` <!-- [redocking.json] --> in MOL-X), keeping the receptor rigid and scoring each pose with a fast empirical energy formula. Fresh-conformer **redocking** starts from a 2D-to-3D RDKit `ETKDGv3` conformer so solved crystal geometry is never leaked back into the test.

### C7. From computation to experiment
Computer checks form only Stage 1 of discovery. Real validation proceeds through: (1) leakage-audited retrospective benchmarks (MOL-X stops here), (2) flexible 3D modeling and selectivity analysis, (3) medicinal-chemistry triage, (4) *in vitro* biochemical binding assays (`Kd`/`Ki`/`IC50`), (5) cellular potency and toxicity tests, and (6) *in vivo* safety and efficacy trials.

### C8. Why We Separate Benchmark Runs From the Demo Web App
Software demos prioritize speed and interactivity so users can click a button and see molecules immediately in a browser. Scientific benchmarks prioritize reproducibility, zero leakage, multi-seed reporting, and honest error bars—even when a model takes tens of minutes to train on CPU. In MOL-X, the interactive web application (`backend/app/utils/generator.py`) runs a lightweight, demo-only 30-scaffold tabular VAE lookup so the interface responds instantaneously. It is deliberately **not** the benchmarked SELFIES GRU VAE (`scripts/train_vae_v3.py`). Separating the demo interface from the benchmark scripts ensures that no illustrative browser output is ever mistaken for a peer-reviewed scientific result.

Similarly, archiving failed or partial experiments matters as much as keeping the final run. Leaving `v1_collapsed/` (`KL = 0.0100–0.0114` <!-- [v1_collapsed/generator.json] -->) and `v3a_partial/` (`gap = 0.0283` <!-- [v3a_partial/v3a_diagnostics.json] -->) alongside `v3 final` (`KL = 8.1492` <!-- [generator_v3.json] -->, `gap = 0.0910` <!-- [generator_v3.json] -->) lets any reader inspect the exact trajectory—including where FCD worsened after raising KL.

![F3: Three separated MOL-X tasks](figures_v4/F3_three_tasks.png)

*Figure F3. Side-by-side summary of MOL-X's two 2D tasks (scorer, VAE) and one 3D task (docking checks). What this does NOT establish: success on one task does not transfer to the others.*

![F4: VAE posterior collapse vs heuristic mitigation](figures_v4/F4_vae_collapse.png)

*Figure F4. Schematic contrast between v1_collapsed and v3 final after applying free bits, KL warmup, and word dropout. What this does NOT establish: passing heuristic KL and gap thresholds does not guarantee lower FCD or better chemical quality.*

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
| 1X70 | Non-covalent | -9.106 | 0.4770 | 28 / 28 | Yes |
| 1IEP | ABL1 kinase / imatinib | -12.460 | 0.8593 | 37 / 37 | Yes |
| 2B8L | Non-covalent | -10.860 | 1.1665 | 41 / 41 | Yes |
| 1HVR | HIV-1 protease (borderline) | -10.770 | 1.9828 | 46 / 48 (mismatch) | Yes |
| 6LU7 | SARS-CoV-2 Mpro / covalent N3 | -7.673 | 4.0306 | 49 / 44 (mismatch) | No |

*What this does and does not show:* Four of five targets passed < 2.0 Å pose recovery, though `1HVR` is borderline (1.9828 Å) and its RMSD may reflect the 2-atom ligand-template mismatch (46 vs 48 heavy atoms), and `6LU7` failure may reflect covalent binding, the 5-atom ligand-template mismatch (49 vs 44 heavy atoms), or both; we did not separate these. Scoring-power correlation across 24 complexes is weak and statistically non-significant, so Vina scores cannot be treated as reliable affinity rankings here.

![Figure 9: Redocking RMSD bars](figures_v4/fig6_redocking_rmsd.png)

*Figure 9. Element-aware Hungarian heavy-atom RMSD (Å) for fresh-conformer native redocking across five local receptors. What this does NOT establish: 4/5 pose-recovery successes on five complexes do not imply reliable virtual screening or affinity ranking.*

---

## 6. Discussion

### 6.1 Tasks Side by Side

See Section **C1** for the full side-by-side comparison of MOL-X's two 2D tasks (affinity scorer and SELFIES GRU VAE) and one 3D task (AutoDock Vina docking checks).

### 6.2 Key Diagnostic Questions (Q1–Q8)

#### Q1. If the scorer never sees the protein, what can *r* = 0.5669 mean?
A ligand-only RandomForest trained on 2,048-bit Morgan fingerprints never inspects protein sequence or 3D pocket coordinates. Its test correlation (`r = 0.5669` <!-- [scorer.json] -->, `± 0.0034` <!-- [scorer.json] -->; RMSE `1.5407` <!-- [scorer.json] --> vs `1.8659` <!-- [scorer.json] --> train-mean) therefore cannot measure target-specific molecular recognition. Instead, ligand-only models may exploit ligand-intrinsic regularities; we did not test which. Wallach and Heifets (2018) [3] [VERIFY] and Volkov et al. (2022) [5] [VERIFY] reported that ligand-only information can explain much of benchmark performance. Because the same ligand can appear in original `train.csv` bound to several different proteins (`1,758` <!-- [derived: train.csv duplicate smiles] --> duplicate SMILES rows), the scorer averages away target dependence. This is precisely why Experiment E1 matters: moving to a protein-cluster proxy split reduced RandomForest correlation from `0.5669` <!-- [split_comparison.json] --> to `0.5012` <!-- [split_comparison.json] -->.

#### Q2. Where does 3D enter MOL-X, and what does it prove?
Three-dimensional atomic coordinates enter MOL-X strictly inside two standalone docking checks: fresh-conformer native redocking and the 30-complex scoring-power probe. Both the affinity scorer (RQ1–RQ3) and the SELFIES GRU VAE (RQ4–RQ5) are purely 2D. On those two 3D side checks, `4` of `5` locally prepared receptors recovered native poses below `2.0 Å` (borderline `1HVR`: `1.9828 Å` <!-- [redocking.json] --> (2-atom mismatch, 46 vs 48 heavy atoms; not separated), `6LU7`: `4.0306 Å` <!-- [redocking.json] --> (failure may reflect covalent binding, the 5-atom ligand-template mismatch, or both; we did not separate these)), while scoring power across `24` <!-- [scoring_power.json] --> completed test complexes was weak and non-significant (`r = -0.3337` <!-- [scoring_power.json] -->, `p = 0.1111` <!-- [scoring_power.json] -->). Thus, 3D in MOL-X proves only that local `meeko` + Vina recovers poses on four non-covalent targets—not that docking improves our scorer or ranks diverse affinities.

#### Q3. Why is a good pose not strong binding?
Pose recovery asks a geometric question (can the search algorithm place a known ligand back near its crystal coordinates?), whereas binding affinity asks a thermodynamic question (how favorable is Δ*G°* relative to water?). In MOL-X's own two checks, `4` of `5` complexes passed `< 2.0 Å` redocking, yet Vina scores correlated only at `r = -0.3337` <!-- [scoring_power.json] --> (`p = 0.1111` <!-- [scoring_power.json] -->) with experimental pAff on `24` <!-- [scoring_power.json] --> complexes. Factors only partly captured by Vina's empirical score—desolvation, explicit waters, conformational entropy, and receptor flexibility—strongly affect affinity even when a pose looks geometrically accurate.

#### Q4. Why does random splitting make *r* look higher?
Shuffling individual complexes freely leaks identical SMILES (`232` <!-- [split_comparison.json] --> unique SMILES, `288` <!-- [split_comparison.json] --> test rows) and core scaffolds (`314` <!-- [split_comparison.json] --> unique scaffolds, `602` <!-- [split_comparison.json] --> test rows) from training into test. Memorizing those shared chemical series inflated RandomForest Pearson *r* to `0.7088` <!-- [split_comparison.json] --> (versus `0.5669` <!-- [split_comparison.json] --> scaffold and `0.5012` <!-- [split_comparison.json] --> protein-cluster proxy) and inflated MLP *r* to `0.7135` <!-- [split_comparison.json] --> (versus `0.5264` <!-- [split_comparison.json] --> scaffold and `0.4410` <!-- [split_comparison.json] --> protein-cluster proxy).

#### Q5. Why is 0.9998 validity not quality?
SELFIES guarantees near-`1.0` valence validity by formal grammar construction, so `0.9998` <!-- [generator_v3.json] --> validity confirms syntax rather than medicinal chemistry. On distribution and quality metrics, `v3 final` showed worse FCD (`13.4986` <!-- [standard_metrics.json] --> vs `7.1995` <!-- [standard_metrics.json] --> STONED-style), low SNN (`0.2367` <!-- [standard_metrics.json] --> vs `0.3776` <!-- [standard_metrics.json] --> STONED-style), and only `19.49%` <!-- [standard_metrics.json] --> Brenk-clean molecules (versus `56.09%` <!-- [standard_metrics.json] --> for real training ligands).

#### Q6. Why did fixing collapse not improve fidelity?
Anti-collapse regularization raised KL (`0.0100–0.0114` <!-- [v1_collapsed/generator.json] --> to `8.1492` <!-- [generator_v3.json] --> nats) and achieved an encoded-minus-prior accuracy gap of `0.0910` <!-- [generator_v3.json] -->, yet worsened FCD (`10.7208` <!-- [standard_metrics.json] --> to `13.4986` <!-- [standard_metrics.json] -->) and Brenk-clean rates (`25.59%` <!-- [standard_metrics.json] --> to `19.49%` <!-- [standard_metrics.json] -->). **Hypothesis (not causally tested here):** stronger latent regularization and 50% decoder word dropout may trade token-level reconstruction fidelity against latent usage on a small training pool.

#### Q7. Why do charge states change the numbers?
RDKit standardization (`LargestFragmentChooser`, `Uncharger`, canonical tautomerization) altered `75.14%` <!-- [standardized/standardization_report.json] --> of Kd/Ki SMILES and lowered non-zero formal charge counts from `6,041` <!-- [standardized/standardization_report.json] --> to `140` <!-- [standardized/standardization_report.json] -->. Neutralizing ionic groups changes both chemical graph tokens and fragment-based descriptors, lowering VAE mean SA (`4.9313` <!-- [generator_v3.json] --> to `4.6691` <!-- [standardized/generator_v3.json] -->) while increasing FCD (`13.4986` <!-- [standard_metrics.json] --> to `16.0480` <!-- [standardized/standard_metrics.json] -->). **Split-size caveat:** because cross-split collisions moved into train, standardized splits (`8,533` <!-- [standardized/standardization_report.json] -->/`481` <!-- [standardized/standardization_report.json] -->/`835` <!-- [standardized/standardization_report.json] -->) differ from original splits (`7,971` <!-- [split_report.json] -->/`997` <!-- [split_report.json] -->/`992` <!-- [split_report.json] -->), so these differences are sensitivity observations rather than strictly paired comparisons. Furthermore, the FCD reference set changed with standardization and STONED-style dropped 5/9/7 untokenizable SMILES, so FCD is not strictly comparable.

#### Q8. What would protein-aware modelling add?
*(Future work only; not performed in this study.)* Adding explicit protein-pocket features—such as interaction fingerprints or 3D contact graphs—would let a scorer distinguish the same ligand bound tightly to one target and weakly to another, directly addressing the ligand-only limitation quantified in Q1 and enabling genuine target-conditioned generation later.

### Practical Recommendations
Four concrete steps follow immediately: (1) enforce zero-overlap scaffold (and ideally alignment-based protein) splits before reporting *r*; (2) audit PDBbind protonation states early and document standardization shifts; (3) never report SELFIES validity, novelty, or Ro5 pass rates without FCD, SNN, SA, and Brenk alerts; and (4) validate docking pose recovery and scoring power separately, disallowing silent heuristic fallbacks.

### 6.3 Part D — Effectiveness Map

*Table 9. Effectiveness map of MOL-X claims, evidence, falsification conditions, and conservative status.*

| Claim | Evidence | Source File | What Would Falsify It | Status |
| --- | --- | --- | --- | --- |
| Scorer beats train-mean baseline | RF RMSE `1.5407` <!-- [scorer.json] --> vs `1.8659` <!-- [scorer.json] -->; *p* = `3.984e-32` <!-- [statistical_analysis_v2.json] --> | `scorer.json`, `statistical_analysis_v2.json` | Higher RMSE or overlapping CI vs train-mean | **supported** |
| Random split inflates *r* | RF `0.7088` <!-- [split_comparison.json] --> vs `0.5669` <!-- [split_comparison.json] --> scaffold vs `0.5012` <!-- [split_comparison.json] --> protein proxy | `split_comparison.json` | No gap across multiple split seeds | **supported** |
| Collapse mitigated by heuristic criteria | KL `8.1492` <!-- [generator_v3.json] --> (> 0.5), gap `0.0910` <!-- [generator_v3.json] --> (> 0.05) | `generator_v3.json` | Gap ≤ 0.05 on stricter or held-out reconstruction test | **weak** |
| VAE fidelity vs STONED-style | FCD `13.4986` <!-- [standard_metrics.json] --> vs `7.1995` <!-- [standard_metrics.json] -->; SNN `0.2367` <!-- [standard_metrics.json] --> vs `0.3776` <!-- [standard_metrics.json] --> | `standard_metrics.json` | FCD and SNN at or better than baseline over >= 5 seeds on a protein-aware split | **not supported (baseline better)** |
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
6. **Borderline 1HVR & 6LU7 failure:** 1HVR passed marginally (1.9828 Å) with a 46-vs-48 heavy-atom mismatch (cause not separated); 6LU7 failed (4.0306 Å) and failure may reflect covalent binding, the 5-atom ligand-template mismatch (49 vs 44 heavy atoms), or both; we did not separate these.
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

## Appendix A. Plain-Language Glossary
| Term | Plain Meaning | Section |
| --- | --- | --- |
| Activator | Molecule that increases a protein's activity | A1 |
| Affinity | How tightly a ligand sticks to a protein | A1, B2 |
| Alpha-helix | Coiled local ribbon shape in a protein | A2 |
| Amino acid | One of 20 building blocks forming proteins | A2 |
| Approved drug | Molecule that passed clinical safety and efficacy trials | A1 |
| Autoencoder | Network that compresses an input and rebuilds it | C2 |
| Bemis–Murcko scaffold | Core ring framework plus linkers, without side chains | C3 |
| Beta-sheet | Flat pleated ribbon shape in a protein | A2 |
| Binding pocket | Cavity on a protein surface where a ligand binds | A3 |
| Brenk alert | Substructure flag for reactive or unstable chemical groups | C5 |
| Candidate | Molecule explored computationally before wet-lab proof | A1 |
| Canonical SMILES | One deterministic text string per molecular graph | C3 |
| Cheng–Prusoff | Formula linking IC50 to Ki and substrate concentration | B2 |
| Chirality (`R/S`) | Mirror-image 3D handedness around a four-group carbon | B1 |
| Conformer | One specific 3D twisted shape of a flexible molecule | B1 |
| Covalent bond | Strong bond formed by sharing electrons | B1 |
| Covalent inhibitor | Ligand that forms a permanent bond with a pocket residue | B1 |
| Desolvation | Energy cost of peeling water away before binding | A6 |
| Docking | Simulating how a ligand fits inside a 3D pocket | C6 |
| Drug target | Protein whose function a therapy aims to modulate | A1 |
| Enol / Keto | Pair of interconverting carbonyl-alcohol tautomers | B1 |
| Entropy | Measure of disorder; freed water boosts binding entropy | A6 |
| Exhaustiveness | Vina setting controlling search thoroughness | C6 |
| FCD | Distance between pretrained chemical embedding distributions | C5 |
| Features | Numerical inputs fed to a machine-learning model | C2 |
| Folding | Process turning a sequence into a 3D protein | A2 |
| Formal charge | Net positive or negative integer charge on an atom/ion | B1 |
| Free bits | Minimum KL floor per latent dimension | C2 |
| Functional group | Small atom cluster with characteristic reactivity | B1 |
| Gibbs free energy (Δ*G°*) | Thermodynamic driving force of binding | B2 |
| GRU | Sequence neural network with gated memory | C2 |
| HBA / HBD | Hydrogen-bond acceptor / donor counts | 2.8 |
| Heavy atom | Any non-hydrogen atom in a molecule | A4 |
| Hydrogen bond | Directional attraction between N–H/O–H and N/O | A6 |
| Hyperparameter | Training knob chosen before fitting weights | C2 |
| IC50 | Concentration cutting assay activity by 50% | B2 |
| Inhibitor | Molecule that slows or blocks a protein | A1 |
| IntDiv | Internal diversity inside a generated set | C5 |
| Ionization | Gaining or losing a proton to become charged | B1 |
| Kd | Equilibrium dissociation constant (smaller = tighter) | B2 |
| Ki | Equilibrium enzyme-inhibition constant | B2 |
| KL divergence | Distance between encoder distribution and prior | C2 |
| KL warmup | Ramping KL penalty weight upward during training | C2 |
| Labels | Ground-truth answers a model learns to predict | C2 |
| Latent space | Continuous space holding compressed codes `z` | C2 |
| Leakage | Test information accidentally appearing in training | C4 |
| Ligand | Small molecule binding inside a target pocket | A3 |
| Lipinski Ro5 | Oral absorption upper-bound property heuristic | C5 |
| LogP | Octanol/water lipophilicity measure | 2.8 |
| MAE | Mean absolute prediction error | C5 |
| MLP | Feedforward neural network | C2 |
| Molar (M) | Moles of solute per liter of solution | B2 |
| Morgan fingerprint | Binary vector of circular atom neighborhoods | C3 |
| Novelty | Fraction of outputs absent from training | C5 |
| Overfitting | Memorizing training quirks instead of generalizing | C2 |
| pAff | Negative base-10 log of molar affinity | B2 |
| PAINS | Flags promiscuous screening-assay false positives | C5 |
| PDB | Public archive of 3D biomolecular structures | A5 |
| PDBbind | Archive pairing PDB structures with affinities | A5 |
| Pearson *r* | Linear correlation between two numeric variables | C5 |
| Peptide bond | Bond linking amino acids into a protein chain | A2 |
| pH / p*K*a | Solution acidity and group proton-loss threshold | B1 |
| Polarity | Unequal electron sharing creating partial charges | B1 |
| Posterior collapse | Decoder ignoring latent vector `z` | C2 |
| Random Forest | Ensemble average of decision trees | C2 |
| Redocking | Docking a native crystal ligand back into its pocket | C6 |
| Resolution | Sharpness of a crystal structure (Å) | A5 |
| RMSD | Heavy-atom distance between two 3D poses (Å) | C6 |
| SA score | Estimated synthetic difficulty (1–10) | C5 |
| Salt bridge | Attraction between opposite formal charges | A6 |
| Seed | Fixed random-number initializer | C2 |
| SELFIES | Grammar-valid molecular string format | C3 |
| SNN | Mean max similarity to training molecules | C5 |
| Spearman *ρ* | Rank-order correlation | C5 |
| Tautomer | Proton-shift isomer sharing the same connectivity | B1 |
| Teacher forcing | Feeding true prior token during training | C2 |
| TPSA | Topological polar surface area (Å²) | 2.8 |
| Uniqueness | Fraction of valid outputs that are distinct | C5 |
| VAE | Smooth probabilistic autoencoder | C2 |
| Validity | Fraction of strings parsed by RDKit | C5 |
| Veber rule | Upper bounds on TPSA and rotatable bonds | C5 |
| Word dropout | Masking decoder input tokens with `<unk>` | C2 |
| Zwitterion | Molecule with balanced `+` and `–` charges | B1 |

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
