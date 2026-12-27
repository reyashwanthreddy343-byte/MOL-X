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

Because protein chains fold reliably into specific shapes, two proteins with very different amino-acid sequences usually fold into different cavities and surfaces. **Folding** is what turns a flat text sequence into a working three-dimensional machine with grooves and pockets that small molecules can recognize.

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

| Ligand Atom | Protein Residue (Chain) | Protein Atom | Distance (Å) |
| --- | --- | --- | ---: |
| `N6` | `ILE360(A)` | `O` | `2.67` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |
| `N3` | `THR315(A)` | `OG1` | `2.88` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |
| `O0` | `ASP381(A)` | `N` | `2.90` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |
| `N1` | `MET318(A)` | `N` | `2.90` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |
| `N5` | `GLU286(A)` | `OE2` | `3.00` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |
| `N6` | `HIS361(A)` | `O` | `3.19` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |
| `N1` | `MET318(A)` | `O` | `3.43` <!-- [derived: 1iep_protein.pdb + 1iep_ligand.sdf] --> |

Only the seven short `N`/`O` contacts listed above come from our local `1IEP` distance calculation, including `THR315(A) OG1` (`2.88 Å`), `ASP381(A) N` (`2.90 Å`), `MET318(A) N` (`2.90 Å`), and `GLU286(A) OE2` (`3.00 Å`), plus backbone carbonyl contacts to `ILE360(A)`, `HIS361(A)`, and `MET318(A) O`. Note that distance alone indicates a candidate polar contact rather than confirming hydrogen orientation or protonation state.

**Why this matters for MOL-X:** Seeing real Ångström-scale polar contacts explains why ligand-only 2D fingerprints cannot directly measure whether a pocket's donors and acceptors align.

### A7. Q: Why is a good pose not strong binding?
Docking programs score how well a ligand sits in a pocket, and redocking asks whether the program puts a known ligand back near its crystal coordinates (RMSD `< 2.0 Å`). Yet a geometrically accurate **pose** does not automatically predict **strong binding affinity**.

Why? Real binding energy depends on subtle energetic terms—water **desolvation**, **conformational entropy** lost when flexible bonds freeze, **protein flexibility** around the pocket, and local protonation shifts—that AutoDock Vina's fast empirical scoring function only partly captures. Two ligands can both snap neatly into the right spot (`RMSD < 2.0 Å`), yet one binds tightly while the other binds weakly because water pays a different energetic price around it.

**Why this matters for MOL-X:** In MOL-X, `4` of `5` local targets redocked under `2.0 Å` <!-- [redocking.json] -->, yet Vina scoring power across `24` <!-- [scoring_power.json] --> test complexes was weak and non-significant (*r* = `-0.3337` <!-- [scoring_power.json] -->, *p* = `0.1111` <!-- [scoring_power.json] -->).
