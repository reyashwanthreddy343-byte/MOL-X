### B1. Essential organic chemistry: bonds, charge, tautomers, shape, and covalent warheads
Molecules are built from **atoms** (primarily carbon `C`, hydrogen `H`, nitrogen `N`, oxygen `O`, sulfur `S`, phosphorus `P`, and halogens such as `F`, `Cl`, `Br`) joined by **covalent bonds** that share electrons. Single bonds can twist freely; double and triple bonds are shorter and rigid. Specific small clusters of atoms recur across medicines and dictate chemical behavior; these are called **functional groups** (for example, an alcohol `–OH`, an amine `–NH2`, an amide `–CONH–`, or a carboxylic acid `–COOH`).

When two bonded atoms pull electrons unequally—such as oxygen pulling electrons away from hydrogen or carbon—the bond develops **polarity** (partial positive and partial negative ends). Polar groups dissolve happily in water and form hydrogen bonds; nonpolar hydrocarbon groups prefer oily pockets.

Real molecules inside cells do not keep static textbook drawings. **pH** measures how acidic or basic a water solution is (normal human blood is near pH `7.4`). Each acidic or basic functional group has a **p*K*a** value describing the pH at which half its copies carry a proton (`H+`) and half do not. Losing or gaining a proton changes an atom's **formal charge** (for example, neutral acetic acid `CH3COOH` loses `H+` to become negatively charged acetate `CH3COO–`, charge `–1`). This process is called **ionization**. A molecule carrying both a positive and a negative charge at once—such as an amino acid in water—is a **zwitterion** (net charge `0`, yet strongly polar at both ends).

Proton movement also creates **tautomers**: rapidly interconverting isomers where a hydrogen hops to a different atom while a double bond shifts (for example, a **keto** carbonyl `C=O` beside a `CH` group shifting into an **enol** `C=C–OH`). In solution they behave as one substance, yet software reading SMILES strings treats two tautomers as *different* molecules unless standardized.

Three-dimensional geometry adds two more layers:
- **`R/S` chirality:** A carbon bonded to four different groups exists as two mirror-image shapes that cannot overlap (like left and right hands, an **analogy** chemists use daily). Because protein pockets are built from chiral amino acids, one mirror image often fits far better than the other.
- **`E/Z` double-bond geometry:** Rigid double bonds lock attached groups on opposite (`E`) or same (`Z`) sides.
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

| Prefix | Molar (M) | pAff | Approx. Δ*G°* at 298 K (kcal/mol) |
| --- | ---: | ---: | ---: |
| 1 mM | 10^-3 | 3.0 | -4.09 |
| 1 µM | 10^-6 | 6.0 | -8.18 |
| 1 nM | 10^-9 | 9.0 | -12.27 |
| 1 pM | 10^-12 | 12.0 | -16.36 |

**Q: Why take `-log10`?**  
Without a logarithm, a weak binder (`10^-3 M`) is a million times larger numerically than a strong binder (`10^-9 M`). A squared-error regression model would focus almost entirely on predicting weak binders and ignore clinically relevant nanomolar differences. Taking `-log10` puts every tenfold shift on an equal linear step, and the minus sign flips direction so larger `pAff` conveniently means tighter binding.

**Q: What does 1 pAff unit—or our scorer RMSE—mean in concentration?**  
Because `pAff` is a base-10 logarithm, an error of **`1.0` pAff unit** equals a **`10.0`-fold** (`10^1` <!-- [derived: 10^1 concentration ratio] -->) error in molar concentration. Our scaffold-split RandomForest achieves test RMSE = `1.5407` <!-- [scorer.json] --> pAff units, which corresponds to an average multiplicative error factor of roughly **`34.7`-fold** (`10^1.5407` <!-- [derived: 10^RMSE from scorer.json] -->) in raw Kd/Ki concentration. Reporting raw concentration fold-error makes clear that `r = 0.5669` <!-- [scorer.json] --> is useful for coarse triage, not for exact potency prediction.

**Why this matters for MOL-X:** Inequality labels (`<`, `>`, `<=`, `~`) give only a range rather than an exact point on the `pAff` scale, so `scripts/preprocess_pdbbind_v2.py` drops them rather than inventing exact numbers.

### B3. Quick Worked Examples: Why Standardization Matters Chemically
Consider a carboxylic acid ligand co-crystallized with a protein pocket. In one PDB file, the oxygen carries a negative charge (`–COO–`, charge `–1`); in another crystal or literature entry, the same ligand appears neutral (`–COOH`, charge `0`). Without standardization, canonical SMILES treats those two states as distinct molecules, even though they represent the exact same parent compound in water. The same issue occurs with protonated aliphatic amines (`–NH3+` versus `–NH2`) and with aromatic rings carrying a mobile hydrogen atom across two nitrogen positions (tautomers).

Applying RDKit's `LargestFragmentChooser` removes stray crystallization salts and buffer ions (such as `Cl–` or `Na+`) that do not belong to the active ligand. Applying `Uncharger` restores acidic and basic groups to a uniform neutral reference state whenever chemically permitted. Finally, `TautomerEnumerator.Canonicalize` collapses tautomeric variants onto one deterministic pattern. In Experiment E2, those three steps left `0` failed records across all `9,960` <!-- [standardized/standardization_report.json] --> main rows while altering `7,484` <!-- [standardized/standardization_report.json] --> strings—demonstrating that crystallographic protonation choices are widespread rather than rare edge cases.
