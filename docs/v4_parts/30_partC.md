### C1. Three tasks side by side
MOL-X keeps three distinct computational tasks separate so success on one cannot disguise failure on another:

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

Experiment E1 proves this quantitatively on the exact same `9,960` <!-- [split_report.json] --> complexes:
- **Random row split:** `232` <!-- [split_comparison.json] --> unique SMILES (`288` <!-- [split_comparison.json] --> test rows) and `314` <!-- [split_comparison.json] --> unique scaffolds (`602` <!-- [split_comparison.json] --> test rows) leaked into test, inflating RandomForest *r* to `0.7088` <!-- [split_comparison.json] --> and MLP *r* to `0.7135` <!-- [split_comparison.json] -->.
- **Bemis–Murcko scaffold split:** `0` <!-- [split_comparison.json] --> SMILES and `0` <!-- [split_comparison.json] --> non-empty scaffold overlap; RandomForest dropped to `0.5669` <!-- [split_comparison.json] --> and MLP to `0.5264` <!-- [split_comparison.json] -->.
- **Protein-cluster proxy split (`3`-mer Jaccard ≥ `0.15`):** RandomForest dropped further to `0.5012` <!-- [split_comparison.json] --> and MLP to `0.4410` <!-- [split_comparison.json] --> (`146` <!-- [split_comparison.json] --> overlapping SMILES remain because it is a sequence-similarity proxy, not alignment clustering).

### C5. What do the scores tell us?

| Metric | Plain Meaning | Good Direction | What It Cannot Tell You |
| --- | --- | --- | --- |
| Pearson *r* | Linear match between predicted and true pAff | Higher (→ 1) | Whether predictions are shifted or scaled properly |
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

### C6. Docking basics
Molecular docking searches where a ligand fits inside a fixed 3D bounding box around a protein pocket. **AutoDock Vina** [30, 31] tries thousands of orientations and bond twists (`exhaustiveness = 8` <!-- [redocking.json] --> in MOL-X), keeping the receptor rigid and scoring each pose with a fast empirical energy formula. Fresh-conformer **redocking** starts from a 2D-to-3D RDKit `ETKDGv3` conformer so solved crystal geometry is never leaked back into the test.

### C7. From computation to experiment
Computer checks form only Stage 1 of discovery. Real validation proceeds through: (1) leakage-audited retrospective benchmarks (MOL-X stops here), (2) flexible 3D modeling and selectivity analysis, (3) medicinal-chemistry triage, (4) *in vitro* biochemical binding assays (`Kd`/`Ki`/`IC50`), (5) cellular potency and toxicity tests, and (6) *in vivo* safety and efficacy trials.

### C8. Why We Separate Benchmark Runs From the Demo Web App
Software demos prioritize speed and interactivity so users can click a button and see molecules immediately in a browser. Scientific benchmarks prioritize reproducibility, zero leakage, multi-seed reporting, and honest error bars—even when a model takes tens of minutes to train on CPU. In MOL-X, the interactive web application (`backend/app/utils/generator.py`) runs a lightweight, demo-only 30-scaffold tabular VAE lookup so the interface responds instantaneously. It is deliberately **not** the benchmarked SELFIES GRU VAE (`scripts/train_vae_v3.py`). Separating the demo interface from the benchmark scripts ensures that no illustrative browser output is ever mistaken for a peer-reviewed scientific result.

Similarly, archiving failed or partial experiments matters as much as keeping the final run. Leaving `v1_collapsed/` (`KL = 0.0100–0.0114` <!-- [v1_collapsed/generator.json] -->) and `v3a_partial/` (`gap = 0.0283` <!-- [v3a_partial/v3a_diagnostics.json] -->) alongside `v3 final` (`KL = 8.1492` <!-- [generator_v3.json] -->, `gap = 0.0910` <!-- [generator_v3.json] -->) lets any reader inspect the exact trajectory—including where FCD worsened after raising KL.
