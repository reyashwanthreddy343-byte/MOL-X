# MOL-X: Scaffold-Split Benchmarking of a SELFIES VAE, Ligand-Based Affinity Scoring and Vina Redocking on PDBbind

**Authors:** Mandadi Yeshwanth Reddy¹\*, Madichetty Manoj Srivathsal¹  
**Affiliation:** ¹Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India  
**Supervisor:** Prof. Balarama Murthy *[designation TBD]*  
**\*Corresponding author:** Mandadi Yeshwanth Reddy (`reyashwanthreddy343@gmail.com`)  
**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X  
**License:** MIT

---

## Abstract

Small open-source drug-discovery prototypes often combine molecule generation, affinity scoring and docking, but are prone to silent failures: posterior collapse in sequence VAEs, train-test leakage from random splits, and heuristic affinity proxies. We built MOL-X, a CPU-reproducible pipeline on PDBbind v2020R1 using 9,960 exact Kd/Ki complexes, split by Bemis-Murcko scaffold (7,971/997/992) with automated zero-overlap checks. A ligand-only random forest on Morgan fingerprints reached Pearson r = 0.567 ± 0.003 over 5 seeds (RMSE 1.541 versus 1.866 for the train-mean baseline) and outperformed an MLP (r = 0.522 ± 0.008). A SELFIES GRU VAE trained on 9,288 ligands initially collapsed (KL 0.01 nats); free bits, KL warmup and decoder word dropout raised KL to 8.15 nats and the encoded-versus-prior token-accuracy gap to 0.091. Against a simplified STONED-style mutation baseline (3 seeds, 10,000 molecules each), the VAE gave higher validity (0.9998 vs 0.9883) and scaffold novelty (0.986 vs 0.908), but a worse Fréchet ChemNet Distance (13.50 vs 7.20) and worse MW and logP distribution match. Generated molecules scored below real ligands on QED (0.415 vs 0.480) and SA (4.93 vs 3.63), and only 19.5% passed Brenk alerts (real ligands: 56.1%). Native-ligand redocking succeeded (< 2 Å) for 4 of 5 complexes, but Vina scores correlated weakly and non-significantly with experimental affinity (r = -0.33, p = 0.11, n = 24). Code and all results, including negative ones, are released.

---

## 1. Introduction

Early-stage computational drug discovery routinely integrates three components: (1) de novo molecular generation in continuous latent spaces [1, 12], (2) quantitative structure–activity relationship (QSAR) or affinity scoring against experimental measurements such as PDBbind [7], and (3) physics-based molecular docking such as AutoDock Vina [6, 13]. Representing molecules with SELFIES (Self-Referencing Embedded Strings) guarantees near-100% syntactic chemical validity by construction [2], while standard evaluation suites such as GuacaMol [4] and MOSES [5] emphasize comparing generated distributions against simple mutation baselines (e.g., STONED [3]) using Fréchet ChemNet Distance (FCD [16]), similarity to nearest neighbor (SNN [5]), structural-alert filters, drug-likeness (QED [8]), and synthetic accessibility (SA [9]).

However, lightweight academic prototypes frequently suffer from four methodological pitfalls: posterior collapse in autoregressive GRU decoders [10], train/test leakage from random row splits with duplicate ligands, heuristic affinity proxies mistaken for experimental binding constants, and silent fallback behavior in docking wrappers. In this work, we document the engineering and empirical evaluation of **MOL-X**, prioritizing strict data hygiene, scaffold-split evaluation, negative-result disclosure, and full CPU reproducibility.

---

## 2. Methods

### 2.1 Dataset Curation and Zero-Leakage Scaffold Split
We parsed `INDEX_general_PL.2020R1.lst` (`19,037` <!-- [split_report.json] --> data lines) from PDBbind v2020R1 [7] (`scripts/preprocess_pdbbind_v2.py`). Filtering proceeded sequentially:
- Retained exact `=` measurements only (`18,767` <!-- [split_report.json] --> rows; dropped `<`: `149` <!-- [split_report.json] -->, `~`: `114` <!-- [split_report.json] -->, `<=`: `7` <!-- [split_report.json] -->).
- Removed entries flagged `covalent` (`637` <!-- [split_report.json] -->) or `incomplete ligand structure` (`112` <!-- [split_report.json] -->), leaving `18,018` <!-- [split_report.json] --> entries.
- Matched `15,828` <!-- [split_report.json] --> complexes to local `general-set/*/` folders (`2,190` <!-- [split_report.json] --> absent locally, e.g., missing year `2020`); `15,825` <!-- [split_report.json] --> sanitized in RDKit (`3` <!-- [split_report.json] --> parse failures).
- Separated `IC50` (`5,865` <!-- [split_report.json] --> rows, stored in `ic50_data.csv`) from the main `Kd`/`Ki` cohort (`9,960` <!-- [split_report.json] --> rows). Affinities were converted to `pAff = -log10(M)` using `mM`, `uM`, `nM`, `pM`, and `fM` units; no heuristic affinity formula was computed.

Whole Bemis–Murcko scaffold groups [11] were assigned (seed `42` <!-- [split_report.json] -->) to **train** (`7,971` <!-- [split_report.json] --> rows, `80.03%` <!-- [split_report.json] -->, `6,213` <!-- [split_report.json] --> unique SMILES, `3,111` <!-- [split_report.json] --> scaffolds), **val** (`997` <!-- [split_report.json] --> rows, `10.01%` <!-- [split_report.json] -->, `602` <!-- [split_report.json] --> unique SMILES, `334` <!-- [split_report.json] --> scaffolds), and **test** (`992` <!-- [split_report.json] --> rows, `9.96%` <!-- [split_report.json] -->, `825` <!-- [split_report.json] --> unique SMILES, `560` <!-- [split_report.json] --> scaffolds). All `962` <!-- [split_report.json] --> acyclic molecules (empty Murcko scaffold) were kept together in `train` (`0` <!-- [split_report.json] --> in `val`/`test`). Automated assertions confirmed **0** canonical-SMILES and **0** scaffold overlaps across all split pairs (`split_report.json`). **Protonation state audit:** `4,779/7,971` (`60.0%`) of `train.csv` ligands carry a non-zero net formal charge inherited directly from PDBbind structures; no charge neutralization or tautomer standardization was applied, which affects computed QED, SA, and Lipinski descriptors.

For generative training, `generator_smiles.csv` collected `11,454` <!-- [split_report.json] --> unique canonical SMILES with `5–60` <!-- [split_report.json] --> heavy atoms (`1,447` <!-- [split_report.json] --> entries outside this range removed), aligned to the exact same scaffold assignment (`train = 9,288` <!-- [split_report.json] -->, `val = 1,013` <!-- [split_report.json] -->, `test = 1,153` <!-- [split_report.json] -->; `0` <!-- [split_report.json] --> scaffold leakage into `val`/`test`).

### 2.2 SELFIES Token-Level GRU Variational Autoencoder
We implemented a CPU-friendly SELFIES token-level GRU VAE (`scripts/train_vae_v3.py`) with `vocab_size = 130` <!-- [generator_v3.json] -->, `emb_dim = 64` <!-- [generator_v3.json] -->, `hidden_dim = 192` <!-- [generator_v3.json] -->, `latent_dim = 64` <!-- [generator_v3.json] -->, and `max_tokens = 100` <!-- [generator_v3.json] --> (`9,232` <!-- [generator_v3.json] --> train molecules used; `56` <!-- [generator_v3.json] --> skipped). The latent vector `z` initializes the decoder hidden state and is concatenated to token embeddings at every decoding step.

The final VAE configuration was selected over three iterations using training-set KL and reconstruction diagnostics only; the test set was never used. To mitigate posterior collapse observed in `v1_collapsed` (`epochs = 15` <!-- [v1_collapsed/generator.json] -->, `β = 0.05` <!-- [v1_collapsed/generator.json] -->, no free-bits or word dropout) and `v3a_partial` (seed 0 only, `β = 0.5` <!-- [v3a_partial/v3a_diagnostics.json] -->, free-bits `0.05` <!-- [v3a_partial/v3a_diagnostics.json] -->, word dropout `0.30` <!-- [v3a_partial/v3a_diagnostics.json] -->), `v3 final` used `epochs = 30` <!-- [generator_v3.json] -->, linear KL warmup from `0` to `β = 0.1` <!-- [generator_v3.json] --> over `15` <!-- [generator_v3.json] --> epochs and `50%` <!-- [generator_v3.json] --> decoder input-token dropout [10], together with free-bits `0.15` <!-- [generator_v3.json] --> nats per latent dimension [15]. The collapse criteria (unweighted raw KL `> 0.5` <!-- [generator_v3.json] --> nats and teacher-forced token accuracy gap, encoded `μ` minus prior `z ~ N(0, I)` on `500` <!-- [generator_v3.json] --> train molecules, `> 0.05` <!-- [generator_v3.json] -->) are heuristic thresholds we defined, and a `0.09` gap is modest.

Three seeds (`0, 1, 2`) generated `10,000` <!-- [generator_v3.json] --> molecules per seed at `T = 1.0`, plus a seed-0 temperature sweep (`T = 0.8, 1.0, 1.2`). Baselines were: (a) a simplified STONED-style baseline applying `1–3` random SELFIES substitutions/insertions/deletions to train molecules (`3` seeds, `10,000` samples each), and (b) a train-set subsample with replacement labeled *reference only* (`10,000` samples). Standard metrics follow MOSES/GuacaMol definitions [4, 5]; internal diversity used a deterministic subsample of `500` <!-- [generator_v3.json] --> unique valid molecules, and FCD was computed via `fcd_torch` v1.0.7 against the `generator_smiles.csv` training split (dropping untokenizable mutated SMILES and logging counts).

### 2.3 Ligand-Based Experimental `pAff` Scorer
Using `processed_v2/{train,val,test}.csv` and `2048`-bit Morgan fingerprints (`r = 2`), `scripts/train_scorer_v2.py` evaluated three models: (1) a predict-train-mean baseline, (2) `RandomForestRegressor`, and (3) a ligand-only MLP architecture (zero pocket vector). Hyperparameters were tuned exclusively on `val.csv` (`seed = 0`); final configs were evaluated once per seed on `test.csv` across `5` <!-- [scorer.json] --> seeds (`0–4`). Learning curves evaluated `25%` (`1,993` <!-- [learning_curve.json] -->), `50%` (`3,986` <!-- [learning_curve.json] -->), and `100%` (`7,971` <!-- [learning_curve.json] -->) of `train.csv` across `5` seeds. Uncertainty quantification (`scripts/statistical_analysis.py`) used `1,000` <!-- [statistical_analysis_v2.json] --> test-set bootstrap resamples for 95% confidence intervals and a single molecule-level paired Wilcoxon signed-rank test on absolute errors (`n = 992` <!-- [statistical_analysis_v2.json] -->).

### 2.4 Local AutoDock Vina Docking, Redocking, and Scoring-Power Check
Five receptors were prepared locally using `meeko` v0.8.0 [14] (`mk_prepare_receptor`, `--default_altloc A -x`, stripping `HETATM`/waters) with docking boxes set to co-crystal ligand `span + 10 Å` (minimum `20 Å`): `1HVR`, `1IEP` (ABL1 kinase / imatinib), `1X70`, `2B8L` (from PDBbind `general-set/`), and `6LU7` (from local `6LU7.pdb`, box from chain C inhibitor N3). Three targets unavailable locally (`1J3I`, `2NSD`, `7LI3`) explicitly raise `receptor_not_prepared` errors. Native redocking (`scripts/prepare_receptors.py`) started from fresh RDKit `ETKDGv3` 3D conformers embedded from canonical SMILES (AutoDock Vina v1.2.7 [6, 13], `exhaustiveness = 8` <!-- [redocking.json] -->, `seed = 42` <!-- [redocking.json] -->) and evaluated element-aware Hungarian heavy-atom RMSD. Separately, `scripts/scoring_power.py` randomly selected `30` <!-- [scoring_power.json] --> local test-split complexes (`seed = 42` <!-- [scoring_power.json] -->) to measure Pearson `r` and Spearman `ρ` between Vina scores and experimental `pAff`.

### 2.5 Multi-Objective Search and Web Interface
The backend includes a lightweight **Pareto mutation search** (`backend/app/utils/pareto_optimizer.py`) optimizing MW, `|LogP - 3.5|`, `-QED`, and binding score via random single-atom additions/removals without crowding distance or crossover. An interactive React/FastAPI web UI is provided; its live generation panel (`backend/app/utils/generator.py`) is explicitly marked **demo only (30-scaffold tabular VAE)** and is separate from the benchmarked SELFIES GRU VAE reported below.

---

## 3. Results

### 3.1 Posterior Collapse Mitigation and VAE Generation Benchmarks
Table 1 compares the three SELFIES GRU VAE training variants (Figure `docs/figures/collapse_ablation.png`). Initial training (`v1_collapsed`) suffered severe posterior collapse (final unweighted KL `0.0100–0.0114` <!-- [v1_collapsed/generator.json] -->). Adding `β = 0.5` <!-- [v3a_partial/v3a_diagnostics.json] -->, free-bits `0.05` <!-- [v3a_partial/v3a_diagnostics.json] -->, and `30%` <!-- [v3a_partial/v3a_diagnostics.json] --> word dropout (`v3a_partial`, seed 0) raised KL to `2.3571` <!-- [v3a_partial/v3a_diagnostics.json] -->, but the `z`-vs-prior accuracy gap remained `0.0283` <!-- [v3a_partial/v3a_diagnostics.json] --> (`< 0.05`). The final `v3` configuration (`β = 0.1` <!-- [generator_v3.json] -->, free-bits `0.15` <!-- [generator_v3.json] -->, word dropout `50%` <!-- [generator_v3.json] -->) achieved mean unweighted KL `8.1492` <!-- [generator_v3.json] --> and mean accuracy gap `0.0910` <!-- [generator_v3.json] --> across 3 seeds (collapse criteria met), with `20/20` <!-- [interpolation_v3.json] --> changing interpolation paths at `1.0000` <!-- [interpolation_v3.json] --> greedy validity (`docs/figures/interpolation_example.png`).

**Table 1. Posterior collapse ablation across SELFIES GRU VAE variants (`10,000` molecules/seed).**

| Variant | Raw KL | `z`-vs-Prior Gap | Validity | Uniqueness | Novelty vs Train | Scaffold Novelty | QED | SA | Collapse Criteria Met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v1_collapsed` (3 seeds) | `0.0100–0.0114` <!-- [v1_collapsed/generator.json] --> | not measured | `0.9998 ± 0.0003` <!-- [v1_collapsed/generator.json] --> | `0.9759 ± 0.0086` <!-- [v1_collapsed/generator.json] --> | `0.9900 ± 0.0009` <!-- [v1_collapsed/generator.json] --> | — | `0.4358 ± 0.0168` <!-- [v1_collapsed/generator.json] --> | `4.7169 ± 0.0678` <!-- [v1_collapsed/generator.json] --> | not met |
| `v3a_partial` (seed 0) | `2.3571` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.0283` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9997` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9916` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9957` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9817` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.4010` <!-- [v3a_partial/v3a_diagnostics.json] --> | `4.8523` <!-- [v3a_partial/v3a_diagnostics.json] --> | not met |
| **`v3 final` (3 seeds)** | **`8.1492`** <!-- [generator_v3.json] --> | **`0.0910`** <!-- [generator_v3.json] --> | **`0.9998 ± 0.0000`** <!-- [generator_v3.json] --> | **`0.9918 ± 0.0022`** <!-- [generator_v3.json] --> | **`0.9976 ± 0.0006`** <!-- [generator_v3.json] --> | **`0.9855 ± 0.0008`** <!-- [generator_v3.json] --> | `0.4153 ± 0.0108` <!-- [generator_v3.json] --> | `4.9313 ± 0.0196` <!-- [generator_v3.json] --> | **met** |

Table 2 compares `v3 final` against the simplified STONED-style mutation baseline and the training-set subsample reference. High validity is expected from SELFIES encoding by construction, and high novelty (`0.9976`) must not be interpreted as chemical quality. Relative to STONED-style mutation, `v3 final` was better on validity (`0.9998` vs `0.9883`), scaffold novelty (`0.9855` vs `0.9081`), uniqueness (`0.9918` vs `0.9878`), QED (`0.4153` vs `0.3887`), and KL(QED) (`0.0587` vs `0.0986`), whereas STONED-style was better on KL(MW) (`0.2710` vs `0.2986`), KL(logP) (`0.0781` vs `0.1690`), internal diversity (`0.9264` vs `0.9189`), and FCD (`7.1995 ± 0.0425` <!-- [standard_metrics.json] --> vs `13.4986 ± 0.1146` <!-- [standard_metrics.json] -->; `v1_collapsed` was `10.7208 ± 0.1837` <!-- [standard_metrics.json] -->, and STONED-style dropped `2`, `4`, and `6` untokenizable SMILES across seeds `0–2`); mean SA was comparable (`4.9313` vs `4.9836`, within about 2 std). On distribution-fidelity metrics, both synthetic methods lagged real training ligands substantially (QED `0.4797`, SA `3.6335`). Fractions of generated molecules falling within `5–60` heavy atoms were `0.9858 ± 0.0016` <!-- [generator_v3.json] --> (`v3 final`), `0.9708 ± 0.0013` <!-- [generator_v3.json] --> (STONED-style), and `1.0000` <!-- [generator_v3.json] --> (train reference).

**Table 2. Generation benchmarks (`10,000` samples/seed; FCD computed vs. `generator_smiles.csv` train split).**

| Method | Validity | Uniqueness | Novelty vs Train | Novelty vs Val+Test | Scaffold Nov. | IntDiv (`n=500`) | Mean QED | Mean SA | FCD ↓ | KL (MW / LogP / QED) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **VAE v3 final** (3 seeds) | `0.9998 ± 0.0000` <!-- [generator_v3.json] --> | `0.9918 ± 0.0022` <!-- [generator_v3.json] --> | `0.9976 ± 0.0006` <!-- [generator_v3.json] --> | `0.9999 ± 0.0001` <!-- [generator_v3.json] --> | `0.9855 ± 0.0008` <!-- [generator_v3.json] --> | `0.9189 ± 0.0021` <!-- [generator_v3.json] --> | `0.4153 ± 0.0108` <!-- [generator_v3.json] --> | `4.9313 ± 0.0196` <!-- [generator_v3.json] --> | `13.4986 ± 0.1146` <!-- [standard_metrics.json] --> | `0.2986 / 0.1690 / 0.0587` <!-- [generator_v3.json] --> |
| **STONED-style** (3 seeds) | `0.9883 ± 0.0006` <!-- [generator_v3.json] --> | `0.9878 ± 0.0012` <!-- [generator_v3.json] --> | `0.9797 ± 0.0021` <!-- [generator_v3.json] --> | `1.0000 ± 0.0000` <!-- [generator_v3.json] --> | `0.9081 ± 0.0026` <!-- [generator_v3.json] --> | `0.9264 ± 0.0006` <!-- [generator_v3.json] --> | `0.3887 ± 0.0017` <!-- [generator_v3.json] --> | `4.9836 ± 0.0107` <!-- [generator_v3.json] --> | `7.1995 ± 0.0425` <!-- [standard_metrics.json] --> | `0.2710 / 0.0781 / 0.0986` <!-- [generator_v3.json] --> |
| **Train subsample** *(ref only)* | `1.0000` <!-- [generator_v3.json] --> | `0.6195` <!-- [generator_v3.json] --> | `0.0003` <!-- [generator_v3.json] --> | `1.0000` <!-- [generator_v3.json] --> | `0.0003` <!-- [generator_v3.json] --> | `0.9031` <!-- [generator_v3.json] --> | `0.4797` <!-- [generator_v3.json] --> | `3.6335` <!-- [generator_v3.json] --> | — | `0.0013 / 0.0013 / 0.0012` <!-- [generator_v3.json] --> |

**Table 2b. Standard medicinal-chemistry filters, physicochemical descriptors, SNN, and weak-RF predicted `pAff` (mean ± std across seeds; see `docs/figures/property_distributions.png` and `docs/figures/chemical_space_tsne.png`).**

| Method | Lipinski Ro5 | Veber | PAINS Clean | Brenk Clean | MW (Da) | LogP | TPSA (Å²) | HBD | HBA | RotBonds | SNN to Train | Predicted `pAff`* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VAE v3 final** (3 seeds) | `0.8407 ± 0.0354` <!-- [standard_metrics.json] --> | `0.7689 ± 0.0222` <!-- [standard_metrics.json] --> | `0.9704 ± 0.0010` <!-- [standard_metrics.json] --> | **`0.1949 ± 0.0107`** <!-- [standard_metrics.json] --> | `316.49 ± 20.72` <!-- [standard_metrics.json] --> | `1.01 ± 0.39` <!-- [standard_metrics.json] --> | `87.02 ± 4.20` <!-- [standard_metrics.json] --> | `2.44 ± 0.12` <!-- [standard_metrics.json] --> | `4.53 ± 0.16` <!-- [standard_metrics.json] --> | `6.21 ± 0.26` <!-- [standard_metrics.json] --> | `0.2367 ± 0.0034` <!-- [standard_metrics.json] --> | `5.93 ± 0.08` <!-- [standard_metrics.json] --> |
| **`v1_collapsed`** (3 seeds) | `0.8370 ± 0.0224` <!-- [standard_metrics.json] --> | `0.7810 ± 0.0304` <!-- [standard_metrics.json] --> | `0.9751 ± 0.0004` <!-- [standard_metrics.json] --> | `0.2559 ± 0.0128` <!-- [standard_metrics.json] --> | `305.70 ± 9.72` <!-- [standard_metrics.json] --> | `0.47 ± 0.28` <!-- [standard_metrics.json] --> | `92.47 ± 5.16` <!-- [standard_metrics.json] --> | `2.50 ± 0.18` <!-- [standard_metrics.json] --> | `4.62 ± 0.16` <!-- [standard_metrics.json] --> | `5.65 ± 0.35` <!-- [standard_metrics.json] --> | `0.2806 ± 0.0021` <!-- [standard_metrics.json] --> | `5.84 ± 0.05` <!-- [standard_metrics.json] --> |
| **STONED-style** (3 seeds) | `0.7507 ± 0.0068` <!-- [standard_metrics.json] --> | `0.7517 ± 0.0013` <!-- [standard_metrics.json] --> | `0.9558 ± 0.0023` <!-- [standard_metrics.json] --> | `0.1595 ± 0.0016` <!-- [standard_metrics.json] --> | `369.04 ± 1.81` <!-- [standard_metrics.json] --> | `0.81 ± 0.01` <!-- [standard_metrics.json] --> | `98.07 ± 0.59` <!-- [standard_metrics.json] --> | `2.51 ± 0.01` <!-- [standard_metrics.json] --> | `4.94 ± 0.04` <!-- [standard_metrics.json] --> | `6.57 ± 0.05` <!-- [standard_metrics.json] --> | `0.3776 ± 0.0063` <!-- [standard_metrics.json] --> | `6.07 ± 0.00` <!-- [standard_metrics.json] --> |
| **Train subsample** *(ref only)* | `0.7115` <!-- [standard_metrics.json] --> | `0.7303` <!-- [standard_metrics.json] --> | `0.9556` <!-- [standard_metrics.json] --> | **`0.5609`** <!-- [standard_metrics.json] --> | `396.93` <!-- [standard_metrics.json] --> | `1.10` <!-- [standard_metrics.json] --> | `114.39` <!-- [standard_metrics.json] --> | `2.68` <!-- [standard_metrics.json] --> | `5.49` <!-- [standard_metrics.json] --> | `6.22` <!-- [standard_metrics.json] --> | `1.0000` <!-- [standard_metrics.json] --> | `6.36` <!-- [standard_metrics.json] --> |

*\*Predicted by a weak ligand-only model (`r = 0.57`); not an experimental or docking affinity.*

Table 2b highlights three clear weaknesses in the generated set: (1) only **`19.5%`** <!-- [standard_metrics.json] --> of `v3 final` molecules passed the Brenk structural-alert filter [18] (compared to `56.1%` <!-- [standard_metrics.json] --> for real training ligands and `16.0%` <!-- [standard_metrics.json] --> for STONED-style mutations), (2) SNN [5] to training ligands was low (`0.2367` <!-- [standard_metrics.json] --> vs. `0.3776` <!-- [standard_metrics.json] --> for STONED-style), indicating divergence away from PDBbind-like chemical space, and (3) regarding Lipinski Ro5 [19], Veber [20], and PAINS [17] pass rates, generated molecules are smaller (MW `316.5` vs `396.9`) and `60%` of train ligands are formally charged, so higher pass rates are not evidence of better chemistry.

Lowering sampling temperature on seed 0 (`T = 0.8` <!-- [generator_v3.json] -->) improved QED (`0.4466` <!-- [generator_v3.json] -->), SA (`4.5534` <!-- [generator_v3.json] -->), and property-KL (`MW 0.0860`, `QED 0.0218` <!-- [generator_v3.json] -->) with slight diversity reduction (`IntDiv = 0.9057` <!-- [generator_v3.json] -->), whereas `T = 1.2` <!-- [generator_v3.json] --> increased diversity (`IntDiv = 0.9268` <!-- [generator_v3.json] -->) at the cost of lower QED (`0.3679` <!-- [generator_v3.json] -->) and higher SA (`5.3123` <!-- [generator_v3.json] -->).

### 3.2 Ligand-Based Experimental `pAff` Scorer and Learning Curve
Table 3 reports test-set performance on `processed_v2/test.csv` (`n = 992` <!-- [scorer.json] -->, 5 seeds; `docs/figures/scorer_learning_curve.png`). Both learned models substantially outperformed the train-mean baseline (RMSE `1.8659` <!-- [scorer.json] -->, MAE `1.5088` <!-- [scorer.json] -->). RandomForest achieved the strongest overall performance (`r = 0.5669 ± 0.0034` <!-- [scorer.json] -->, `ρ = 0.5596 ± 0.0034` <!-- [scorer.json] -->, RMSE `1.5407 ± 0.0041` <!-- [scorer.json] -->), outperforming the ligand-only MLP (`r = 0.5218 ± 0.0077` <!-- [scorer.json] -->, RMSE `1.5930 ± 0.0174` <!-- [scorer.json] -->). On seed `42` <!-- [statistical_analysis_v2.json] -->, bootstrap 95% CIs for RandomForest were RMSE `[1.4750, 1.6087]` <!-- [statistical_analysis_v2.json] --> and Pearson `r` `[0.5205, 0.6063]` <!-- [statistical_analysis_v2.json] -->; molecule-level paired Wilcoxon testing of absolute errors against the train-mean baseline gave `W = 139770.5` <!-- [statistical_analysis_v2.json] -->, `p = 3.984e-32` <!-- [statistical_analysis_v2.json] -->.

**Table 3. Scaffold-split learning curve (`val = 997`, `test = 992`, 5 seeds `0–4`).**

| Model | Train Fraction (`n`) | Pearson `r` | Spearman `ρ` | RMSE | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Train-mean baseline | 100% (`7,971`) | N/A | N/A | `1.8659` <!-- [scorer.json] --> | `1.5088` <!-- [scorer.json] --> |
| **RandomForest** | 25% (`1,993`) | `0.5090 ± 0.0103` <!-- [learning_curve.json] --> | `0.5049 ± 0.0156` <!-- [learning_curve.json] --> | `1.6155 ± 0.0162` <!-- [learning_curve.json] --> | `1.2877 ± 0.0127` <!-- [learning_curve.json] --> |
| **RandomForest** | 50% (`3,986`) | `0.5423 ± 0.0087` <!-- [learning_curve.json] --> | `0.5351 ± 0.0101` <!-- [learning_curve.json] --> | `1.5725 ± 0.0058` <!-- [learning_curve.json] --> | `1.2508 ± 0.0095` <!-- [learning_curve.json] --> |
| **RandomForest** | 100% (`7,971`) | **`0.5669 ± 0.0034`** <!-- [learning_curve.json] --> | **`0.5596 ± 0.0034`** <!-- [learning_curve.json] --> | **`1.5407 ± 0.0041`** <!-- [learning_curve.json] --> | **`1.2248 ± 0.0027`** <!-- [learning_curve.json] --> |
| **MLP (ligand-only)** | 25% (`1,993`) | `0.4393 ± 0.0319` <!-- [learning_curve.json] --> | `0.4277 ± 0.0432` <!-- [learning_curve.json] --> | `1.7078 ± 0.0632` <!-- [learning_curve.json] --> | `1.3514 ± 0.0396` <!-- [learning_curve.json] --> |
| **MLP (ligand-only)** | 50% (`3,986`) | `0.4836 ± 0.0239` <!-- [learning_curve.json] --> | `0.4693 ± 0.0246` <!-- [learning_curve.json] --> | `1.6536 ± 0.0380` <!-- [learning_curve.json] --> | `1.2909 ± 0.0291` <!-- [learning_curve.json] --> |
| **MLP (ligand-only)** | 100% (`7,971`) | `0.5218 ± 0.0077` <!-- [learning_curve.json] --> | `0.4968 ± 0.0096` <!-- [learning_curve.json] --> | `1.5930 ± 0.0174` <!-- [learning_curve.json] --> | `1.2610 ± 0.0108` <!-- [learning_curve.json] --> |

### 3.3 AutoDock Vina Redocking and Scoring-Power Check
Four of five locally prepared receptors passed the `< 2.0 Å` fresh-conformer redocking threshold (`docs/figures/redocking_rmsd.png`; `scripts/results_v2/redocking.json`): `1X70` (`0.4770 Å` <!-- [redocking.json] -->, `-9.106` <!-- [redocking.json] --> kcal/mol), `1IEP` (`0.8593 Å` <!-- [redocking.json] -->, `-12.460` <!-- [redocking.json] --> kcal/mol), `2B8L` (`1.1665 Å` <!-- [redocking.json] -->, `-10.860` <!-- [redocking.json] --> kcal/mol), and `1HVR` (`1.9828 Å` <!-- [redocking.json] -->, `-10.770` <!-- [redocking.json] --> kcal/mol; note `46` crystal vs `48` docked heavy atoms). `6LU7` failed (`4.0306 Å` <!-- [redocking.json] -->, `-7.673` <!-- [redocking.json] --> kcal/mol), consistent with non-covalent docking of the covalent peptidomimetic inhibitor N3.

In the 30-complex local test-set scoring-power check (`scripts/results_v2/scoring_power.json`), **`24/30`** <!-- [scoring_power.json] --> complexes completed (`6` <!-- [scoring_power.json] --> timed out: `4prb`, `2ndg`, `1nzl`, `2lo6`, `2p3a`, `4zhm`). Vina scores showed the expected negative trend against experimental `pAff`, but the correlation was weak and **not statistically significant**: Pearson `r = -0.3337` <!-- [scoring_power.json] --> (`p = 0.1111` <!-- [scoring_power.json] -->) and Spearman `ρ = -0.1574` <!-- [scoring_power.json] --> (`p = 0.4626` <!-- [scoring_power.json] -->).

---

## 4. Discussion and Limitations

The primary contribution of MOL-X is diagnostic rigor rather than state-of-the-art generative performance. Although anti-collapse regularization raised KL (`0.0100–0.0114` to `8.1492`) and the `z`-vs-prior gap (`0.0910`), **it worsened chemical distribution fidelity**: FCD rose from `10.72` (`v1_collapsed`) to `13.50` (`v3 final`), Brenk-clean pass rates dropped (`25.6%` to `19.5%`, vs. `56.1%` for training ligands), and SNN decreased (`0.281` to `0.237`, vs. `0.378` for STONED-style). We did not test why fidelity decreased; one hypothesis is that stronger latent regularization trades reconstruction fidelity for latent use. Meanwhile, near-complete novelty (`0.9976`) and high SELFIES validity reflect syntactic properties rather than medicinal-chemistry quality, and smaller generated molecular weight (`316.5` vs. `396.9` Da) accounts for higher rule-based pass rates.

Major limitations (detailed in `docs/LIMITATIONS.md` and `scripts/results_v2/limitations.json`) include:
1. **Vina scoring not strongly validated against experiment:** Weak, non-significant correlation (`r = -0.3337, p = 0.1111` on `n = 24`), `6LU7` covalent redocking failure (`4.0306 Å`), `1HVR` atom-count mismatch (`46 vs 48`), waters/ions/cofactors stripped during prep, and `3/8` target receptors (`1J3I`, `2NSD`, `7LI3`) unavailable locally.
2. **All `962` acyclic molecules reside in `train`:** Keeping empty Murcko scaffolds together prevented leakage across splits, so `val`/`test` evaluation covers cyclic scaffolds only.
3. **Ligand-only scorer:** Evaluating the ligand-only MLP without pocket features ignores target context; furthermore, `1,758` duplicate canonical SMILES rows exist in `train.csv` (same ligand across different proteins), introducing irreducible noise for ligand-only models.
4. **Small CPU-trained VAE & lower synthetic quality:** Generated QED (`0.4153`), SA (`4.9313`), Brenk-clean pass rate (`0.1949`), SNN (`0.2367`), and FCD (`13.4986`) lag real training ligands and/or STONED-style mutation (`FCD = 7.1995`). No GraphGA, REINVENT, or JT-VAE baselines were run; the STONED-style baseline is simplified; `24` high-affinity outliers (`pAff > 12.0`) remain in the data for transparency; and `v3a_partial` was evaluated on seed 0 only.
5. **No wet-lab validation:** All findings are purely *in silico*.
6. **Protonated PDB ligand states:** `4,779/7,971` (`60.0%`) of `train.csv` ligands carry non-zero formal charge inherited from PDBbind structures, affecting QED, SA, and Lipinski metrics.

---

## 5. Conclusions

MOL-X provides a transparent baseline reproducible given PDBbind v2020R1 and a local Vina binary, combining a collapse-mitigated SELFIES GRU VAE, scaffold-split experimental `pAff` scoring models, and local AutoDock Vina receptor preparation. Every metric, failure case, figure, and archived ablation is traceable to checked-in scripts and raw JSON/CSV artifacts. Future work should prioritize charge neutralization and tautomer standardization, protein-conditioned affinity scoring, stronger generative baselines (GraphGA/REINVENT), and replacing the demo-only backend generator with an improved, higher-capacity generative model.

---

## Author Contributions (CRediT)

- **Mandadi Yeshwanth Reddy:** Software, Methodology, Data curation, Formal analysis, Writing - original draft.
- **Madichetty Manoj Srivathsal:** Resources, Validation, Investigation, Writing - review and editing.

## Acknowledgments

We thank **Penda Rakshita Yadhav**, **Laksh Kumar**, and **Narepalem Preethi** for their support, and **Prof. Balarama Murthy** *[designation TBD]* for supervision.

## Data and Code Availability

Source code, preprocessing scripts, figures (`docs/figures/`), and raw JSON/CSV outputs (`scripts/results_v2/`) are available under the MIT License at https://github.com/reyashwanthreddy343-byte/MOL-X. Raw PDBbind v2020R1 structures are not redistributed and must be obtained directly from the PDBbind+ portal.

---

## References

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
15. Kingma DP, Salimans T, Jozefowicz R, Chen X, Sutskever I, Welling M. Improved variational inference with inverse autoregressive flow. *Advances in Neural Information Processing Systems (NeurIPS)*. 2016;29. [VERIFY]
16. Preuer K, Renz P, Unterthiner T, Hochreiter S, Klambauer G. Fréchet ChemNet Distance: A metric for generative models for molecules in drug discovery. *Journal of Chemical Information and Modeling*. 2018. [VERIFY]
17. Baell JB, Holloway GA. New substructure filters for removal of pan assay interference compounds (PAINS) from screening libraries and for their exclusion in bioassays. *Journal of Medicinal Chemistry*. 2010. [VERIFY]
18. Brenk R, Schipani A, James D, et al. Lessons learnt from assembling screening libraries for drug discovery for neglected diseases. *ChemMedChem*. 2008. [VERIFY]
19. Lipinski CA, Lombardo F, Dominy BW, Feeney PJ. Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings. *Advanced Drug Delivery Reviews*. 2001. [VERIFY]
20. Veber DF, Johnson SR, Cheng HY, Smith BR, Ward KW, Kopple KD. Molecular properties that influence the oral bioavailability of drug candidates. *Journal of Medicinal Chemistry*. 2002. [VERIFY]
