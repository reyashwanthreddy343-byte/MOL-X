> **How to Read This Paper**
> - **Chemists & biologists:** Start with the Plain-Language Summary, then read Sections **A1–A7** (biology ladder and `1IEP` contacts), **B1–B2** (charge, tautomers, `pAff`), and **C6–C7** (docking limits) before skimming Results (Sec. 5).
> - **Machine-learning readers:** Skim **A1–A3**, focus on **B1–B2** (why PDBbind labels and protonation matter), then read **C1–C5** (splits, collapse diagnostics, metric table), Methods (Sec. 4), and Discussion (Sec. 6).
> - **Non-specialists:** Read the Plain-Language Summary, **A1–A3**, **C1**, **C4** (exam **analogy**), and the *What this does and does not show* note below each table.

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

### Appendix A. Plain-Language Glossary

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
