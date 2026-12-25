# MOL-X: An Open-Source Prototype Combining a Collapse-Mitigated SELFIES GRU Variational Autoencoder, Ligand-Based Experimental Affinity Baselines, and Local AutoDock Vina Receptor Preparation

**Authors:** Mandadi Yeshwanth Reddy¹\*, Madichetty Manoj Srivathsal¹  
**Affiliation:** ¹Keshav Memorial Engineering College, Hyderabad, India *(Department: [TODO confirm])*  
**Supervisor:** Prof. Balarama Murthy *[designation TODO]*  
**\*Corresponding author:** Mandadi Yeshwanth Reddy (`reyashwanthreddy343@gmail.com`)  
**Repository:** https://github.com/reyashwanthreddy343-byte/MOL-X  
**License:** MIT

---

## Abstract

**Background:** Open-source computational drug discovery prototypes frequently combine generative modeling, affinity scoring, and docking, yet small-scale implementations are vulnerable to silent failure modes including posterior collapse in autoregressive variational autoencoders (VAEs), data leakage from random row splits, and heuristic affinity proxies presented as experimental binding energies.

**Methods:** We present **MOL-X**, a transparent, CPU-reproducible prototype evaluated strictly on experimental binding data from PDBbind v2020R1 (`INDEX_general_PL.2020R1.lst`, `19,037` <!-- [split_report.json] --> total entries). After keeping only exact `=` Kd/Ki measurements and removing covalent or incomplete ligands, `9,960` <!-- [split_report.json] --> complexes are partitioned via a Bemis–Murcko scaffold split (seed 42) into `train = 7,971` <!-- [split_report.json] -->, `val = 997` <!-- [split_report.json] -->, and `test = 992` <!-- [split_report.json] --> rows with zero canonical-SMILES and zero scaffold overlap (IC50 entries, `n = 5,865` <!-- [split_report.json] -->, are stored separately). We benchmark (i) a SELFIES token-level GRU VAE (`latent_dim = 64` <!-- [generator_v3.json] -->) trained strictly on the aligned generator training split (`9,288` <!-- [split_report.json] --> unique canonical SMILES, `5–60` <!-- [split_report.json] --> heavy atoms) with anti-collapse regularization (free-bits `0.15` <!-- [generator_v3.json] --> nats/dim, KL warmup to `β = 0.1` <!-- [generator_v3.json] -->, and `50%` <!-- [generator_v3.json] --> decoder word dropout), (ii) ligand-based Morgan-fingerprint (`2048` <!-- [scorer.json] -->-bit, `r = 2` <!-- [scorer.json] -->) `pAff` scoring baselines (RandomForest and MLP), and (iii) local AutoDock Vina v1.2.7 receptor preparation with `meeko` across five available targets (`1HVR`, `1IEP`, `1X70`, `2B8L`, `6LU7`), plus a 30-complex scoring-power probe. An interactive FastAPI/React web interface is included as a clearly labeled demo tool.

**Results:** Anti-collapse regularization resolved posterior collapse across 3 seeds, raising mean unweighted KL from `0.0100–0.0114` <!-- [v1_collapsed/generator.json] --> (`v1_collapsed`) to `8.1492` <!-- [generator_v3.json] --> nats with a `z`-vs-prior teacher-forced token accuracy gap of `0.0910` <!-- [generator_v3.json] --> (`v3 final`, `collapse_fixed = true`). On `10,000` <!-- [generator_v3.json] --> samples per seed, `v3 final` achieved validity `0.9998 ± 0.0000` <!-- [generator_v3.json] -->, uniqueness `0.9918 ± 0.0022` <!-- [generator_v3.json] -->, novelty vs. train `0.9976 ± 0.0006` <!-- [generator_v3.json] -->, scaffold novelty `0.9855 ± 0.0008` <!-- [generator_v3.json] -->, and internal diversity `0.9189 ± 0.0021` <!-- [generator_v3.json] -->, though drug-likeness (QED `0.4153 ± 0.0108` <!-- [generator_v3.json] -->) and synthetic accessibility (SA `4.9313 ± 0.0196` <!-- [generator_v3.json] -->) remained worse than the training reference (QED `0.4797` <!-- [generator_v3.json] -->, SA `3.6335` <!-- [generator_v3.json] -->). For experimental `pAff` prediction (5 seeds), RandomForest outperformed the ligand-only MLP (`r = 0.5669 ± 0.0034` <!-- [scorer.json] -->, RMSE `1.5407 ± 0.0041` <!-- [scorer.json] --> vs. `r = 0.5218 ± 0.0077` <!-- [scorer.json] -->, RMSE `1.5930 ± 0.0174` <!-- [scorer.json] -->) and the train-mean baseline (RMSE `1.8659` <!-- [scorer.json] -->; molecule-level paired Wilcoxon `p = 3.984e-32` <!-- [statistical_analysis_v2.json] -->). Fresh-conformer redocking passed `< 2.0 Å` <!-- [redocking.json] --> on 4/5 targets (`1HVR` `1.9828 Å` <!-- [redocking.json] -->, `1IEP` `0.8593 Å` <!-- [redocking.json] -->, `1X70` `0.4770 Å` <!-- [redocking.json] -->, `2B8L` `1.1665 Å` <!-- [redocking.json] -->); covalent `6LU7` failed (`4.0306 Å` <!-- [redocking.json] -->). On `24/30` <!-- [scoring_power.json] --> completed local test complexes, Vina scores correlated weakly and non-significantly with experimental `pAff` (`r = -0.3337` <!-- [scoring_power.json] -->, `p = 0.1111` <!-- [scoring_power.json] -->; `ρ = -0.1574` <!-- [scoring_power.json] -->, `p = 0.4626` <!-- [scoring_power.json] -->).

**Conclusions:** MOL-X provides a fully reproducible, honestly evaluated baseline for scaffold-split molecular generation, ligand-based affinity modeling, and local docking. All negative results, posterior-collapse ablations, and methodological limitations are disclosed directly alongside raw JSON/CSV artifacts.

---

## 1. Introduction

Early-stage computational drug discovery routinely integrates three components: (1) de novo molecular generation in continuous latent spaces [Gómez-Bombarelli et al., 2018], (2) quantitative structure–activity relationship (QSAR) or affinity scoring against experimental measurements such as PDBbind [Liu et al., 2017], and (3) physics-based molecular docking such as AutoDock Vina [Trott & Olson, 2010]. Representing molecules with SELFIES (Self-Referencing Embedded Strings) guarantees near-100% syntactic chemical validity by construction [Krenn et al., 2020], while standard evaluation suites such as GuacaMol [Brown et al., 2019] and MOSES [Polykovskiy et al., 2020] emphasize comparing generated distributions against simple mutation baselines (e.g., STONED [Nigam et al., 2021]) and reporting drug-likeness (QED [Bickerton et al., 2012]) and synthetic accessibility (SA [Ertl & Schuffenhauer, 2009]).

However, lightweight academic prototypes frequently suffer from four methodological pitfalls: posterior collapse in autoregressive GRU decoders (where the decoder ignores latent variable `z`), train/test leakage from random row splits with duplicate ligands, heuristic affinity proxies mistaken for experimental binding constants, and silent fallback behavior in docking wrappers. In this work, we document the engineering and empirical evaluation of **MOL-X**, prioritizing strict data hygiene, scaffold-split evaluation, negative-result disclosure, and full CPU reproducibility.

---

## 2. Methods

### 2.1 Dataset Curation and Zero-Leakage Scaffold Split
We parsed `INDEX_general_PL.2020R1.lst` (`19,037` <!-- [split_report.json] --> data lines) from PDBbind v2020R1 [Liu et al., 2017] (`scripts/preprocess_pdbbind_v2.py`). Filtering proceeded sequentially:
- Retained exact `=` measurements only (`18,767` <!-- [split_report.json] --> rows; dropped `<`: `149` <!-- [split_report.json] -->, `~`: `114` <!-- [split_report.json] -->, `<=`: `7` <!-- [split_report.json] -->).
- Removed entries flagged `covalent` (`637` <!-- [split_report.json] -->) or `incomplete ligand structure` (`112` <!-- [split_report.json] -->), leaving `18,018` <!-- [split_report.json] --> entries.
- Matched `15,828` <!-- [split_report.json] --> complexes to local `general-set/*/` folders (`2,190` <!-- [split_report.json] --> absent locally, e.g., missing year `2020`); `15,825` <!-- [split_report.json] --> sanitized in RDKit (`3` <!-- [split_report.json] --> parse failures).
- Separated `IC50` (`5,865` <!-- [split_report.json] --> rows, stored in `ic50_data.csv`) from the main `Kd`/`Ki` cohort (`9,960` <!-- [split_report.json] --> rows). Affinities were converted to `pAff = -log10(M)` using `mM`, `uM`, `nM`, `pM`, and `fM` units; no heuristic affinity formula was computed.

Whole Bemis–Murcko scaffold groups were assigned (seed `42` <!-- [split_report.json] -->) to **train** (`7,971` <!-- [split_report.json] --> rows, `80.03%` <!-- [split_report.json] -->, `6,213` <!-- [split_report.json] --> unique SMILES, `3,111` <!-- [split_report.json] --> scaffolds), **val** (`997` <!-- [split_report.json] --> rows, `10.01%` <!-- [split_report.json] -->, `602` <!-- [split_report.json] --> unique SMILES, `334` <!-- [split_report.json] --> scaffolds), and **test** (`992` <!-- [split_report.json] --> rows, `9.96%` <!-- [split_report.json] -->, `825` <!-- [split_report.json] --> unique SMILES, `560` <!-- [split_report.json] --> scaffolds). All `962` <!-- [split_report.json] --> acyclic molecules (empty Murcko scaffold) were kept together in `train` (`0` <!-- [split_report.json] --> in `val`/`test`). Automated assertions confirmed **0** canonical-SMILES and **0** scaffold overlaps across all split pairs (`split_report.json`).

For generative training, `generator_smiles.csv` collected `11,454` <!-- [split_report.json] --> unique canonical SMILES with `5–60` <!-- [split_report.json] --> heavy atoms (`1,447` <!-- [split_report.json] --> entries outside this range removed), aligned to the exact same scaffold assignment (`train = 9,288` <!-- [split_report.json] -->, `val = 1,013` <!-- [split_report.json] -->, `test = 1,153` <!-- [split_report.json] -->; `0` <!-- [split_report.json] --> scaffold leakage into `val`/`test`).

### 2.2 SELFIES Token-Level GRU Variational Autoencoder
We implemented a CPU-friendly SELFIES token-level GRU VAE (`scripts/train_vae_v3.py`) with `vocab_size = 130` <!-- [generator_v3.json] -->, `emb_dim = 64` <!-- [generator_v3.json] -->, `hidden_dim = 192` <!-- [generator_v3.json] -->, `latent_dim = 64` <!-- [generator_v3.json] -->, and `max_tokens = 100` <!-- [generator_v3.json] --> (`9,232` <!-- [generator_v3.json] --> train molecules used; `56` <!-- [generator_v3.json] --> skipped). The latent vector `z` initializes the decoder hidden state and is concatenated to token embeddings at every decoding step.

To mitigate posterior collapse observed in our initial run (`v1_collapsed`: `epochs = 15` <!-- [v1_collapsed/generator.json] -->, `β = 0.05` <!-- [v1_collapsed/generator.json] -->, no free-bits or word dropout) and partial fix (`v3a_partial`: seed 0 only, `β = 0.5` <!-- [v3a_partial/v3a_diagnostics.json] -->, free-bits `0.05` <!-- [v3a_partial/v3a_diagnostics.json] -->, word dropout `0.30` <!-- [v3a_partial/v3a_diagnostics.json] -->), the final model (`v3 final`) used `epochs = 30` <!-- [generator_v3.json] -->, linear KL warmup from `0` to `β = 0.1` <!-- [generator_v3.json] --> over `15` <!-- [generator_v3.json] --> epochs, free-bits `0.15` <!-- [generator_v3.json] --> nats per latent dimension, and `50%` <!-- [generator_v3.json] --> decoder input-token dropout. We defined collapse mitigation via two simultaneous criteria: unweighted raw KL `> 0.5` <!-- [generator_v3.json] --> nats AND teacher-forced token accuracy gap (encoded `μ` minus prior `z ~ N(0, I)` on `500` <!-- [generator_v3.json] --> train molecules) `> 0.05` <!-- [generator_v3.json] -->.

Three seeds (`0, 1, 2`) generated `10,000` <!-- [generator_v3.json] --> molecules per seed at `T = 1.0`, plus a seed-0 temperature sweep (`T = 0.8, 1.0, 1.2`). Baselines were: (a) a simplified STONED-style baseline applying `1–3` random SELFIES substitutions/insertions/deletions to train molecules (`3` seeds, `10,000` samples each), and (b) a train-set subsample with replacement labeled *reference only* (`10,000` samples). Standard generative metrics follow MOSES/GuacaMol definitions [Polykovskiy et al., 2020; Brown et al., 2019]; internal diversity used a deterministic subsample of `500` <!-- [generator_v3.json] --> unique valid molecules. Fréchet ChemNet Distance (FCD) was not computed (`fcd_torch` not installed).

### 2.3 Ligand-Based Experimental `pAff` Scorer
Using `processed_v2/{train,val,test}.csv` and `2048`-bit Morgan fingerprints (`r = 2`), `scripts/train_scorer_v2.py` evaluated three models: (1) a predict-train-mean baseline, (2) `RandomForestRegressor`, and (3) the repository's existing `PocketConditionedNet` MLP architecture evaluated strictly ligand-only (zero pocket vector). Hyperparameters were tuned exclusively on `val.csv` (`seed = 0`); final configs were evaluated once per seed on `test.csv` across `5` <!-- [scorer.json] --> seeds (`0–4`). Learning curves evaluated `25%` (`1,993` <!-- [learning_curve.json] -->), `50%` (`3,986` <!-- [learning_curve.json] -->), and `100%` (`7,971` <!-- [learning_curve.json] -->) of `train.csv` across `5` seeds. Uncertainty quantification (`scripts/statistical_analysis.py`) used `1,000` <!-- [statistical_analysis_v2.json] --> test-set bootstrap resamples for 95% confidence intervals and a single molecule-level paired Wilcoxon signed-rank test on absolute errors (`n = 992` <!-- [statistical_analysis_v2.json] -->).

### 2.4 Local AutoDock Vina Docking, Redocking, and Scoring-Power Check
Five receptors were prepared locally using `meeko` v0.8.0 (`mk_prepare_receptor`, `--default_altloc A -x`, stripping `HETATM`/waters) with docking boxes set to co-crystal ligand `span + 10 Å` (minimum `20 Å`): `1HVR`, `1IEP` (ABL1 kinase / imatinib), `1X70`, `2B8L` (from PDBbind `general-set/`), and `6LU7` (from local `6LU7.pdb`, box from chain C inhibitor N3). Three targets unavailable locally (`1J3I`, `2NSD`, `7LI3`) explicitly raise `receptor_not_prepared` errors. Native redocking (`scripts/prepare_receptors.py`) started from fresh RDKit `ETKDGv3` 3D conformers embedded from canonical SMILES (AutoDock Vina v1.2.7 [Trott & Olson, 2010], `exhaustiveness = 8` <!-- [redocking.json] -->, `seed = 42` <!-- [redocking.json] -->) and evaluated element-aware Hungarian heavy-atom RMSD. Separately, `scripts/scoring_power.py` randomly selected `30` <!-- [scoring_power.json] --> local test-split complexes (`seed = 42` <!-- [scoring_power.json] -->) to measure Pearson `r` and Spearman `ρ` between Vina scores and experimental `pAff`.

### 2.5 Multi-Objective Search and Web Interface
The backend includes a lightweight **Pareto mutation search** (`backend/app/utils/pareto_optimizer.py`) optimizing MW, `|LogP - 3.5|`, `-QED`, and binding score via random single-atom additions/removals without crowding distance or crossover. An interactive React/FastAPI web UI is provided; its live generation panel (`backend/app/utils/generator.py`) is explicitly marked **demo only (30-scaffold tabular VAE)** and is separate from the benchmarked SELFIES GRU VAE reported below.

---

## 3. Results

### 3.1 Posterior Collapse Mitigation and VAE Generation Benchmarks
Table 1 compares the three SELFIES GRU VAE training variants. Initial training (`v1_collapsed`) suffered severe posterior collapse (final unweighted KL `0.0100–0.0114` <!-- [v1_collapsed/generator.json] -->). Adding `β = 0.5` <!-- [v3a_partial/v3a_diagnostics.json] -->, free-bits `0.05` <!-- [v3a_partial/v3a_diagnostics.json] -->, and `30%` <!-- [v3a_partial/v3a_diagnostics.json] --> word dropout (`v3a_partial`, seed 0) raised KL to `2.3571` <!-- [v3a_partial/v3a_diagnostics.json] -->, but the `z`-vs-prior accuracy gap remained `0.0283` <!-- [v3a_partial/v3a_diagnostics.json] --> (`< 0.05`). The final `v3` configuration (`β = 0.1` <!-- [generator_v3.json] -->, free-bits `0.15` <!-- [generator_v3.json] -->, word dropout `50%` <!-- [generator_v3.json] -->) achieved mean unweighted KL `8.1492` <!-- [generator_v3.json] --> and mean accuracy gap `0.0910` <!-- [generator_v3.json] --> across 3 seeds (`collapse_fixed = true`), with `20/20` <!-- [interpolation_v3.json] --> changing interpolation paths at `1.0000` <!-- [interpolation_v3.json] --> greedy validity (`scripts/results_v2/interpolation_v3.json`).

**Table 1. Posterior collapse ablation across SELFIES GRU VAE variants (`10,000` molecules/seed).**

| Variant | Raw KL | `z`-vs-Prior Gap | Validity | Uniqueness | Novelty vs Train | Scaffold Novelty | QED | SA | `collapse_fixed` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v1_collapsed` (3 seeds) | `0.0100–0.0114` <!-- [v1_collapsed/generator.json] --> | not measured | `0.9998 ± 0.0003` <!-- [v1_collapsed/generator.json] --> | `0.9759 ± 0.0086` <!-- [v1_collapsed/generator.json] --> | `0.9900 ± 0.0009` <!-- [v1_collapsed/generator.json] --> | — | `0.4358 ± 0.0168` <!-- [v1_collapsed/generator.json] --> | `4.7169 ± 0.0678` <!-- [v1_collapsed/generator.json] --> | `false` |
| `v3a_partial` (seed 0) | `2.3571` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.0283` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9997` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9916` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9957` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.9817` <!-- [v3a_partial/v3a_diagnostics.json] --> | `0.4010` <!-- [v3a_partial/v3a_diagnostics.json] --> | `4.8523` <!-- [v3a_partial/v3a_diagnostics.json] --> | `false` |
| **`v3 final` (3 seeds)** | **`8.1492`** <!-- [generator_v3.json] --> | **`0.0910`** <!-- [generator_v3.json] --> | **`0.9998 ± 0.0000`** <!-- [generator_v3.json] --> | **`0.9918 ± 0.0022`** <!-- [generator_v3.json] --> | **`0.9976 ± 0.0006`** <!-- [generator_v3.json] --> | **`0.9855 ± 0.0008`** <!-- [generator_v3.json] --> | `0.4153 ± 0.0108` <!-- [generator_v3.json] --> | `4.9313 ± 0.0196` <!-- [generator_v3.json] --> | **`true`** |

Table 2 compares `v3 final` against the simplified STONED-style mutation baseline and the training-set subsample reference. `v3 final` outperformed STONED-style mutation on validity (`0.9998` vs `0.9883`), novelty vs. train (`0.9976` vs `0.9797`), scaffold novelty (`0.9855` vs `0.9081`), QED (`0.4153` vs `0.3887`), SA (`4.9313` vs `4.9836`), and fraction within `5–60` heavy atoms (`0.9858 ± 0.0016` <!-- [generator_v3.json] --> vs `0.9708 ± 0.0013` <!-- [generator_v3.json] -->). However, both synthetic methods fell well short of real training molecules in QED (`0.4797` <!-- [generator_v3.json] -->) and SA (`3.6335` <!-- [generator_v3.json] -->).

**Table 2. Generation benchmarks (`10,000` samples/seed, `FCD = "not computed"`).**

| Method | Validity | Uniqueness | Novelty vs Train | Novelty vs Val+Test | Scaffold Nov. | IntDiv (`n=500`) | Mean QED | Mean SA | KL (MW / LogP / QED) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **VAE v3 final** (3 seeds) | `0.9998 ± 0.0000` <!-- [generator_v3.json] --> | `0.9918 ± 0.0022` <!-- [generator_v3.json] --> | `0.9976 ± 0.0006` <!-- [generator_v3.json] --> | `0.9999 ± 0.0001` <!-- [generator_v3.json] --> | `0.9855 ± 0.0008` <!-- [generator_v3.json] --> | `0.9189 ± 0.0021` <!-- [generator_v3.json] --> | `0.4153 ± 0.0108` <!-- [generator_v3.json] --> | `4.9313 ± 0.0196` <!-- [generator_v3.json] --> | `0.2986 / 0.1690 / 0.0587` <!-- [generator_v3.json] --> |
| **STONED-style** (3 seeds) | `0.9883 ± 0.0006` <!-- [generator_v3.json] --> | `0.9878 ± 0.0012` <!-- [generator_v3.json] --> | `0.9797 ± 0.0021` <!-- [generator_v3.json] --> | `1.0000 ± 0.0000` <!-- [generator_v3.json] --> | `0.9081 ± 0.0026` <!-- [generator_v3.json] --> | `0.9264 ± 0.0006` <!-- [generator_v3.json] --> | `0.3887 ± 0.0017` <!-- [generator_v3.json] --> | `4.9836 ± 0.0107` <!-- [generator_v3.json] --> | `0.2710 / 0.0781 / 0.0986` <!-- [generator_v3.json] --> |
| **Train subsample** *(ref only)* | `1.0000` <!-- [generator_v3.json] --> | `0.6195` <!-- [generator_v3.json] --> | `0.0003` <!-- [generator_v3.json] --> | `1.0000` <!-- [generator_v3.json] --> | `0.0003` <!-- [generator_v3.json] --> | `0.9031` <!-- [generator_v3.json] --> | `0.4797` <!-- [generator_v3.json] --> | `3.6335` <!-- [generator_v3.json] --> | `0.0013 / 0.0013 / 0.0012` <!-- [generator_v3.json] --> |

**Table 2b. Standard medicinal-chemistry filters, physicochemical descriptors, SNN, and weak-RF predicted `pAff` (mean ± std across seeds; `FCD = "not computed"`).**

| Method | Lipinski Ro5 | Veber | PAINS Clean | Brenk Clean | MW (Da) | LogP | TPSA (Å²) | HBD | HBA | RotBonds | SNN to Train | Predicted `pAff`* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VAE v3 final** (3 seeds) | `0.8407 ± 0.0354` <!-- [standard_metrics.json] --> | `0.7689 ± 0.0222` <!-- [standard_metrics.json] --> | `0.9704 ± 0.0010` <!-- [standard_metrics.json] --> | **`0.1949 ± 0.0107`** <!-- [standard_metrics.json] --> | `316.5 ± 20.7` <!-- [standard_metrics.json] --> | `1.01 ± 0.39` <!-- [standard_metrics.json] --> | `87.0 ± 4.2` <!-- [standard_metrics.json] --> | `2.44 ± 0.12` <!-- [standard_metrics.json] --> | `4.53 ± 0.16` <!-- [standard_metrics.json] --> | `6.21 ± 0.26` <!-- [standard_metrics.json] --> | `0.2367 ± 0.0034` <!-- [standard_metrics.json] --> | `5.93 ± 0.08` <!-- [standard_metrics.json] --> |
| **`v1_collapsed`** (3 seeds) | `0.8370 ± 0.0224` <!-- [standard_metrics.json] --> | `0.7810 ± 0.0304` <!-- [standard_metrics.json] --> | `0.9751 ± 0.0004` <!-- [standard_metrics.json] --> | `0.2559 ± 0.0128` <!-- [standard_metrics.json] --> | `305.7 ± 9.7` <!-- [standard_metrics.json] --> | `0.47 ± 0.28` <!-- [standard_metrics.json] --> | `92.5 ± 5.2` <!-- [standard_metrics.json] --> | `2.50 ± 0.18` <!-- [standard_metrics.json] --> | `4.62 ± 0.16` <!-- [standard_metrics.json] --> | `5.65 ± 0.35` <!-- [standard_metrics.json] --> | `0.2806 ± 0.0021` <!-- [standard_metrics.json] --> | `5.84 ± 0.05` <!-- [standard_metrics.json] --> |
| **STONED-style** (3 seeds) | `0.7507 ± 0.0068` <!-- [standard_metrics.json] --> | `0.7517 ± 0.0013` <!-- [standard_metrics.json] --> | `0.9558 ± 0.0023` <!-- [standard_metrics.json] --> | `0.1595 ± 0.0016` <!-- [standard_metrics.json] --> | `369.0 ± 1.8` <!-- [standard_metrics.json] --> | `0.81 ± 0.01` <!-- [standard_metrics.json] --> | `98.1 ± 0.6` <!-- [standard_metrics.json] --> | `2.51 ± 0.01` <!-- [standard_metrics.json] --> | `4.94 ± 0.04` <!-- [standard_metrics.json] --> | `6.57 ± 0.05` <!-- [standard_metrics.json] --> | `0.3776 ± 0.0063` <!-- [standard_metrics.json] --> | `6.07 ± 0.00` <!-- [standard_metrics.json] --> |
| **Train subsample** *(ref only)* | `0.7115` <!-- [standard_metrics.json] --> | `0.7303` <!-- [standard_metrics.json] --> | `0.9556` <!-- [standard_metrics.json] --> | **`0.5609`** <!-- [standard_metrics.json] --> | `396.9` <!-- [standard_metrics.json] --> | `1.10` <!-- [standard_metrics.json] --> | `114.4` <!-- [standard_metrics.json] --> | `2.68` <!-- [standard_metrics.json] --> | `5.49` <!-- [standard_metrics.json] --> | `6.22` <!-- [standard_metrics.json] --> | `1.0000` <!-- [standard_metrics.json] --> | `6.36` <!-- [standard_metrics.json] --> |

*\*Predicted by a weak ligand-only model (`r = 0.57`); not an experimental or docking affinity.*

Notably, although `v3 final` achieved higher Lipinski Ro5 (`0.8407`), Veber (`0.7689`), and PAINS-clean (`0.9704`) pass rates than the training reference (`0.7115`, `0.7303`, `0.9556`), only **`19.5%`** <!-- [standard_metrics.json] --> of `v3 final` molecules passed the Brenk structural-alert filter (vs `56.1%` <!-- [standard_metrics.json] --> for real training ligands and `16.0%` <!-- [standard_metrics.json] --> for STONED-style mutations). Moreover, low SNN to training ligands (`0.2367` <!-- [standard_metrics.json] -->) confirms high novelty but indicates that generated structures diverge substantially from PDBbind-like chemical space, consistent with higher SA scores.

Lowering sampling temperature on seed 0 (`T = 0.8` <!-- [generator_v3.json] -->) improved QED (`0.4466` <!-- [generator_v3.json] -->), SA (`4.5534` <!-- [generator_v3.json] -->), and property-KL (`MW 0.0860`, `QED 0.0218` <!-- [generator_v3.json] -->) with slight diversity reduction (`IntDiv = 0.9057` <!-- [generator_v3.json] -->), whereas `T = 1.2` <!-- [generator_v3.json] --> increased diversity (`IntDiv = 0.9268` <!-- [generator_v3.json] -->) at the cost of lower QED (`0.3679` <!-- [generator_v3.json] -->) and higher SA (`5.3123` <!-- [generator_v3.json] -->).

### 3.2 Ligand-Based Experimental `pAff` Scorer and Learning Curve
Table 3 reports test-set performance on `processed_v2/test.csv` (`n = 992` <!-- [scorer.json] -->, 5 seeds). Both learned models substantially outperformed the train-mean baseline (RMSE `1.8659` <!-- [scorer.json] -->, MAE `1.5088` <!-- [scorer.json] -->). RandomForest achieved the strongest overall performance (`r = 0.5669 ± 0.0034` <!-- [scorer.json] -->, `ρ = 0.5596 ± 0.0034` <!-- [scorer.json] -->, RMSE `1.5407 ± 0.0041` <!-- [scorer.json] -->), outperforming the ligand-only MLP (`r = 0.5218 ± 0.0077` <!-- [scorer.json] -->, RMSE `1.5930 ± 0.0174` <!-- [scorer.json] -->). On seed `42` <!-- [statistical_analysis_v2.json] -->, bootstrap 95% CIs for RandomForest were RMSE `[1.4750, 1.6087]` <!-- [statistical_analysis_v2.json] --> and Pearson `r` `[0.5205, 0.6063]` <!-- [statistical_analysis_v2.json] -->; molecule-level paired Wilcoxon testing of absolute errors against the train-mean baseline gave `W = 139770.5` <!-- [statistical_analysis_v2.json] -->, `p = 3.984e-32` <!-- [statistical_analysis_v2.json] -->.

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
Four of five locally prepared receptors passed the `< 2.0 Å` fresh-conformer redocking threshold (`scripts/results_v2/redocking.json`): `1X70` (`0.4770 Å` <!-- [redocking.json] -->, `-9.106` <!-- [redocking.json] --> kcal/mol), `1IEP` (`0.8593 Å` <!-- [redocking.json] -->, `-12.460` <!-- [redocking.json] --> kcal/mol), `2B8L` (`1.1665 Å` <!-- [redocking.json] -->, `-10.860` <!-- [redocking.json] --> kcal/mol), and `1HVR` (`1.9828 Å` <!-- [redocking.json] -->, `-10.770` <!-- [redocking.json] --> kcal/mol; note `46` crystal vs `48` docked heavy atoms). `6LU7` failed (`4.0306 Å` <!-- [redocking.json] -->, `-7.673` <!-- [redocking.json] --> kcal/mol), consistent with non-covalent docking of the covalent peptidomimetic inhibitor N3.

In the 30-complex local test-set scoring-power check (`scripts/results_v2/scoring_power.json`), **`24/30`** <!-- [scoring_power.json] --> complexes completed (`6` <!-- [scoring_power.json] --> timed out: `4prb`, `2ndg`, `1nzl`, `2lo6`, `2p3a`, `4zhm`). Vina scores showed the expected negative trend against experimental `pAff`, but the correlation was weak and **not statistically significant**: Pearson `r = -0.3337` <!-- [scoring_power.json] --> (`p = 0.1111` <!-- [scoring_power.json] -->) and Spearman `ρ = -0.1574` <!-- [scoring_power.json] --> (`p = 0.4626` <!-- [scoring_power.json] -->).

---

## 4. Discussion and Limitations

The key takeaway of MOL-X is not state-of-the-art generative quality, but the value of rigorous diagnostics: switching from a tabular/lookup prototype to a SELFIES GRU VAE exposed posterior collapse (`v1_collapsed`), which anti-collapse regularization cleanly resolved (`v3 final`), while switching from heuristic formulas to real PDBbind `pAff` under a Bemis–Murcko scaffold split produced realistic, modest predictive correlations (`r = 0.5669`).

Major limitations (summarized in `docs/LIMITATIONS.md` and `scripts/results_v2/limitations.json`) include:
1. **Vina scoring not strongly validated against experiment:** Weak, non-significant correlation (`r = -0.3337, p = 0.1111` on `n = 24`), `6LU7` covalent redocking failure (`4.0306 Å`), `1HVR` atom-count mismatch (`46 vs 48`), waters/ions/cofactors stripped during prep, and `3/8` target receptors (`1J3I`, `2NSD`, `7LI3`) unavailable locally.
2. **All `962` acyclic molecules reside in `train`:** Keeping empty Murcko scaffolds together prevented leakage across splits, so `val`/`test` evaluation covers cyclic scaffolds only.
3. **Ligand-only scorer:** Evaluating `PocketConditionedNet` without pocket features ignores target context; furthermore, `1,758` duplicate canonical SMILES rows exist in `train.csv` (same ligand across different proteins), introducing irreducible noise for ligand-only models.
4. **Small CPU-trained VAE & lower synthetic quality:** Generated QED (`0.4153`), SA (`4.9313`), and Brenk-clean pass rate (`0.1949`) lag real training ligands (`0.4797`, `3.6335`, `0.5609`). No GraphGA, REINVENT, or JT-VAE baselines were run; FCD was not computed; the STONED-style baseline is simplified; `24` high-affinity outliers (`pAff > 12.0`) remain in the data for transparency; and `v3a_partial` was evaluated on seed 0 only.
5. **No wet-lab validation:** All findings are purely *in silico*.
6. **Protonated PDB ligand states:** `4,779/7,971` (`60.0%`) of `train.csv` ligands carry non-zero formal charge inherited from PDBbind structures, affecting QED, SA, and Lipinski metrics.

---

## 5. Conclusions

MOL-X offers a transparent, CPU-reproducible baseline combining a collapse-mitigated SELFIES GRU VAE, scaffold-split experimental `pAff` scoring models, and local AutoDock Vina receptor preparation. Every metric, failure case, and archived ablation is traceable to checked-in scripts and raw JSON/CSV artifacts. Future work should prioritize charge neutralization and tautomer standardization, protein-conditioned affinity scoring, stronger generative baselines (GraphGA/REINVENT), FCD evaluation, and replacing the demo-only backend generator with the trained SELFIES VAE.

---

## Author Contributions (CRediT)

- **Mandadi Yeshwanth Reddy:** Software, Methodology, Data curation, Formal analysis, Writing - original draft.
- **Madichetty Manoj Srivathsal:** Resources, Validation, Investigation, Writing - review and editing.

## Acknowledgments

We thank **Penda Rakshita Yadhav**, **Laksh Kumar**, and **Narepalem Preethi** for their support, and **Prof. Balarama Murthy** *[designation TODO]* for supervision.

## Data and Code Availability

Source code, preprocessing scripts, and raw JSON/CSV outputs (`scripts/results_v2/`) are available under the MIT License at https://github.com/reyashwanthreddy343-byte/MOL-X. Raw PDBbind v2020R1 structures are not redistributed and must be obtained directly from the PDBbind+ portal.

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
10. Kingma DP, Salimans T, Jozefowicz R, Chen X, Sutskever I, Welling M. Improved variational inference with inverse autoregressive flow. *NeurIPS*. 2016. [VERIFY]
11. Eberhardt J, Santos-Martins D, Tillack AF, Forli S. AutoDock Vina 1.2.0: New docking methods, expanded force field, and Python bindings. *Journal of Chemical Information and Modeling*. 2021. [VERIFY]
