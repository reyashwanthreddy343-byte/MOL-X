# Draft Sections v3 (Additive Experiments E1 and E2)

> Not yet merged into `manuscript_v2.md`. Every number below is sourced directly from `scripts/results_v3/`.

---

## Split Comparison

We evaluated the same `9,960` <!-- [split_comparison.json] --> exact Kd/Ki complexes (seed `42` <!-- [split_comparison.json] -->, 5 model seeds `0–4` <!-- [split_comparison.json] -->) under three ~80/10/10 splits: (a) random row split (`7,968` <!-- [split_comparison.json] -->/`996` <!-- [split_comparison.json] -->/`996` <!-- [split_comparison.json] -->), (b) Bemis–Murcko scaffold split (`7,971` <!-- [split_comparison.json] -->/`997` <!-- [split_comparison.json] -->/`992` <!-- [split_comparison.json] -->), and (c) a protein-cluster proxy split (`7,970` <!-- [split_comparison.json] -->/`994` <!-- [split_comparison.json] -->/`996` <!-- [split_comparison.json] -->). Because MMseqs2, CD-HIT, and BLASTp were not installed locally, protein clustering used a **proxy**: longest-chain `SEQRES` sequences from `*_protein.pdb` (`4,792` <!-- [split_comparison.json] --> unique sequences, `0` <!-- [split_comparison.json] --> missing/short) clustered with pure-Python greedy clustering using an inverted `3` <!-- [split_comparison.json] -->-mer index at Jaccard `>= 0.15` <!-- [split_comparison.json] -->, yielding `2,279` <!-- [split_comparison.json] --> clusters. This is **not** alignment-based sequence identity clustering, and `146` <!-- [split_comparison.json] --> unique canonical SMILES (`204` <!-- [split_comparison.json] --> test rows) and `145` <!-- [split_comparison.json] --> unique non-empty scaffolds (`416` <!-- [split_comparison.json] --> test rows) still overlap between train and test in the protein-cluster split.

| Split | Train/Test SMILES Overlap (test rows) | Train/Test Scaffold Overlap (test rows) | Model | Pearson `r` | Spearman `ρ` | RMSE | MAE |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Random row | `232` <!-- [split_comparison.json] --> (`288` <!-- [split_comparison.json] -->) | `314` <!-- [split_comparison.json] --> (`602` <!-- [split_comparison.json] -->) | RF | `0.7088 ± 0.0021` <!-- [split_comparison.json] --> | `0.7035 ± 0.0029` <!-- [split_comparison.json] --> | `1.3891 ± 0.0038` <!-- [split_comparison.json] --> | `1.0625 ± 0.0028` <!-- [split_comparison.json] --> |
| Random row | — | — | MLP | `0.7135 ± 0.0018` <!-- [split_comparison.json] --> | `0.7069 ± 0.0022` <!-- [split_comparison.json] --> | `1.3853 ± 0.0096` <!-- [split_comparison.json] --> | `1.0434 ± 0.0058` <!-- [split_comparison.json] --> |
| Murcko scaffold | `0` <!-- [split_comparison.json] --> (`0` <!-- [split_comparison.json] -->) | `0` <!-- [split_comparison.json] --> (`0` <!-- [split_comparison.json] -->) | RF | `0.5669 ± 0.0034` <!-- [split_comparison.json] --> | `0.5596 ± 0.0034` <!-- [split_comparison.json] --> | `1.5407 ± 0.0041` <!-- [split_comparison.json] --> | `1.2248 ± 0.0027` <!-- [split_comparison.json] --> |
| Murcko scaffold | — | — | MLP | `0.5264 ± 0.0076` <!-- [split_comparison.json] --> | `0.5079 ± 0.0101` <!-- [split_comparison.json] --> | `1.5896 ± 0.0102` <!-- [split_comparison.json] --> | `1.2561 ± 0.0082` <!-- [split_comparison.json] --> |
| Protein-cluster proxy | `146` <!-- [split_comparison.json] --> (`204` <!-- [split_comparison.json] -->) | `145` <!-- [split_comparison.json] --> (`416` <!-- [split_comparison.json] -->) | RF | `0.5012 ± 0.0036` <!-- [split_comparison.json] --> | `0.5018 ± 0.0036` <!-- [split_comparison.json] --> | `1.5491 ± 0.0034` <!-- [split_comparison.json] --> | `1.2464 ± 0.0028` <!-- [split_comparison.json] --> |
| Protein-cluster proxy | — | — | MLP | `0.4410 ± 0.0142` <!-- [split_comparison.json] --> | `0.4403 ± 0.0202` <!-- [split_comparison.json] --> | `1.6751 ± 0.0346` <!-- [split_comparison.json] --> | `1.3233 ± 0.0295` <!-- [split_comparison.json] --> |

**Leakage-inflation table** (`random - scaffold`, `scaffold - protein`, `random - protein`):

| Model | Metric | Random − Scaffold | Scaffold − Protein | Random − Protein |
| --- | --- | ---: | ---: | ---: |
| RandomForest | Pearson `r` | `+0.1419` <!-- [split_comparison.json] --> | `+0.0657` <!-- [split_comparison.json] --> | `+0.2076` <!-- [split_comparison.json] --> |
| RandomForest | Spearman `ρ` | `+0.1439` <!-- [split_comparison.json] --> | `+0.0578` <!-- [split_comparison.json] --> | `+0.2017` <!-- [split_comparison.json] --> |
| RandomForest | RMSE | `-0.1516` <!-- [split_comparison.json] --> | `-0.0084` <!-- [split_comparison.json] --> | `-0.1600` <!-- [split_comparison.json] --> |
| RandomForest | MAE | `-0.1623` <!-- [split_comparison.json] --> | `-0.0216` <!-- [split_comparison.json] --> | `-0.1839` <!-- [split_comparison.json] --> |
| Ligand-only MLP | Pearson `r` | `+0.1871` <!-- [split_comparison.json] --> | `+0.0854` <!-- [split_comparison.json] --> | `+0.2725` <!-- [split_comparison.json] --> |
| Ligand-only MLP | Spearman `ρ` | `+0.1990` <!-- [split_comparison.json] --> | `+0.0676` <!-- [split_comparison.json] --> | `+0.2666` <!-- [split_comparison.json] --> |
| Ligand-only MLP | RMSE | `-0.2043` <!-- [split_comparison.json] --> | `-0.0855` <!-- [split_comparison.json] --> | `-0.2898` <!-- [split_comparison.json] --> |
| Ligand-only MLP | MAE | `-0.2127` <!-- [split_comparison.json] --> | `-0.0672` <!-- [split_comparison.json] --> | `-0.2799` <!-- [split_comparison.json] --> |

---

## Charge Standardization Sensitivity

We standardized `processed_v2/` using RDKit `LargestFragmentChooser`, `Uncharger`, and `TautomerEnumerator.Canonicalize` (`maxTautomers = 50`, `maxTransforms = 100`, skipped for `> 60` heavy atoms). In the main Kd/Ki table (`9,960` <!-- [standardization_report.json] --> input rows, `0` <!-- [standardization_report.json] --> failures), `7,484` <!-- [standardization_report.json] --> SMILES (`75.14%` <!-- [standardization_report.json] -->) changed, and non-zero net formal charge dropped from `6,041` <!-- [standardization_report.json] --> to `140` <!-- [standardization_report.json] -->. Newly created within-split duplicates dropped totaled `101` <!-- [standardization_report.json] --> (`train`), `4` <!-- [standardization_report.json] --> (`val`), and `6` <!-- [standardization_report.json] --> (`test`); to preserve zero cross-split SMILES and scaffold overlap, `512` <!-- [standardization_report.json] --> `val` rows and `151` <!-- [standardization_report.json] --> `test` rows were moved into `train`, yielding split sizes **`8,533` <!-- [standardization_report.json] --> / `481` <!-- [standardization_report.json] --> / `835` <!-- [standardization_report.json] -->**. In `generator_smiles.csv` (`11,454` <!-- [standardization_report.json] --> input, `0` <!-- [standardization_report.json] --> failures), `7,813` <!-- [standardization_report.json] --> SMILES changed; within-split duplicates dropped were `142` <!-- [standardization_report.json] -->/`8` <!-- [standardization_report.json] -->/`7` <!-- [standardization_report.json] -->, `222` <!-- [standardization_report.json] --> `val` and `126` <!-- [standardization_report.json] --> `test` entries moved to `train`, yielding **`9,467` <!-- [standardization_report.json] --> / `783` <!-- [standardization_report.json] --> / `1,020` <!-- [standardization_report.json] -->** (`11,270` <!-- [standardization_report.json] --> total).

| Metric | Standardized Value | Source |
| --- | ---: | --- |
| Scorer train-mean RMSE / MAE | `1.9243` <!-- [standardized/scorer.json] --> / `1.5587` <!-- [standardized/scorer.json] --> | `standardized/scorer.json` |
| RF Pearson `r` / Spearman `ρ` | `0.5485 ± 0.0060` <!-- [standardized/scorer.json] --> / `0.5404 ± 0.0083` <!-- [standardized/scorer.json] --> | `standardized/scorer.json` |
| RF RMSE / MAE | `1.5511 ± 0.0069` <!-- [standardized/scorer.json] --> / `1.2236 ± 0.0061` <!-- [standardized/scorer.json] --> | `standardized/scorer.json` |
| MLP Pearson `r` / Spearman `ρ` | `0.4903 ± 0.0139` <!-- [standardized/scorer.json] --> / `0.4654 ± 0.0157` <!-- [standardized/scorer.json] --> | `standardized/scorer.json` |
| MLP RMSE / MAE | `1.6534 ± 0.0295` <!-- [standardized/scorer.json] --> / `1.2701 ± 0.0186` <!-- [standardized/scorer.json] --> | `standardized/scorer.json` |
| VAE raw KL / `z`-vs-prior gap | `8.2027` <!-- [standardized/generator_v3.json] --> / `0.0996` <!-- [standardized/generator_v3.json] --> | `standardized/generator_v3.json` |
| VAE validity / uniqueness | `0.9999 ± 0.0001` <!-- [standardized/generator_v3.json] --> / `0.9936 ± 0.0014` <!-- [standardized/generator_v3.json] --> | `standardized/generator_v3.json` |
| VAE novelty vs train / scaffold nov. | `0.9976 ± 0.0001` <!-- [standardized/generator_v3.json] --> / `0.9860 ± 0.0009` <!-- [standardized/generator_v3.json] --> | `standardized/generator_v3.json` |
| VAE IntDiv / QED / SA | `0.9157 ± 0.0018` <!-- [standardized/generator_v3.json] --> / `0.4284 ± 0.0066` <!-- [standardized/generator_v3.json] --> / `4.6691 ± 0.0788` <!-- [standardized/generator_v3.json] --> | `standardized/generator_v3.json` |
| VAE FCD / STONED-style FCD | `16.0480 ± 0.3407` <!-- [standardized/standard_metrics.json] --> / `8.5711 ± 0.0636` <!-- [standardized/standard_metrics.json] --> | `standardized/standard_metrics.json` |
| VAE Lipinski / Veber | `0.8220 ± 0.0127` <!-- [standardized/standard_metrics.json] --> / `0.7754 ± 0.0161` <!-- [standardized/standard_metrics.json] --> | `standardized/standard_metrics.json` |
| VAE PAINS clean / Brenk clean | `0.9680 ± 0.0024` <!-- [standardized/standard_metrics.json] --> / `0.2007 ± 0.0042` <!-- [standardized/standard_metrics.json] --> | `standardized/standard_metrics.json` |
| VAE SNN to train | `0.2365 ± 0.0049` <!-- [standardized/standard_metrics.json] --> | `standardized/standard_metrics.json` |
| Train reference QED / SA / Brenk / Lipinski | `0.4749` <!-- [standardized/generator_v3.json] --> / `3.1773` <!-- [standardized/generator_v3.json] --> / `0.5559` <!-- [standardized/standard_metrics.json] --> / `0.6615` <!-- [standardized/standard_metrics.json] --> | `standardized/generator_v3.json`, `standardized/standard_metrics.json` |

*Split-size caveat:* Because cross-split collisions created by standardization were moved into `train`, the standardized splits (`8,533` <!-- [standardization_report.json] -->/`481` <!-- [standardization_report.json] -->/`835` <!-- [standardization_report.json] -->) differ in size from the original splits; metrics are therefore not strictly paired on identical test sets.
