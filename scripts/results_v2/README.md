# `scripts/results_v2/` — Provenance Guide

This directory stores all verified outputs produced by the hardened v2 pipeline (`processed_v2/` Murcko scaffold split, seed 42).

## Final Outputs (Cited in `manuscript_v2.md`)

| File | Produced By | Description |
| --- | --- | --- |
| `generator_v3.json` | `scripts/train_vae_v3.py` | Main collapse-mitigated SELFIES GRU VAE (`β=0.1`, `free_bits=0.15/dim`, `word_dropout=0.50`, 30 epochs, 3 seeds), STONED-style baseline, train subsample reference, and seed-0 temperature sweep. |
| `generated_v3_seed{0,1,2}.csv` | `scripts/train_vae_v3.py` | Raw 10,000 generated SMILES per seed (`v3 final`). |
| `vae_v3_seed0.pt` | `scripts/train_vae_v3.py` | Saved CPU checkpoint for seed 0 (git-ignored). |
| `evaluate_baselines_v2.json` | `scripts/evaluate_baselines.py` | Independent re-evaluation matching `generator_v3.json`. |
| `interpolation_v3.json` | `scripts/interpolation_benchmark.py` | 20-pair latent interpolation using `vae_v3_seed0.pt`. |
| `scorer.json` | `scripts/train_scorer_v2.py` | 5-seed test metrics for train-mean, RandomForest, and ligand-only MLP on `processed_v2/` (`pAff`). |
| `learning_curve.json` | `scripts/learning_curve_v2.py` | 25% / 50% / 100% scaffold-split learning curve (5 seeds). |
| `statistical_analysis_v2.json` | `scripts/statistical_analysis.py` | Bootstrap 95% CIs (`n=1000`) and molecule-level paired Wilcoxon test (`n=992`). |
| `redocking.json` | `scripts/prepare_receptors.py` | Fresh-conformer native redocking RMSD across 5 locally prepared `meeko` receptors. |
| `scoring_power.json` | `scripts/scoring_power.py` | 30-complex local test-set Vina scoring-power check (`24/30` completed). |
| `standard_metrics.json` | `scripts/compute_standard_metrics.py` | Lipinski Ro5, Veber, PAINS A/B/C, Brenk, descriptors, SNN, weak-RF predicted `pAff`, and FCD status. |
| `limitations.json` | Phase B audit | Structured list of 13 limitations and failure cases (mirrors `docs/LIMITATIONS.md`). |

## Archived Ablation Runs (Do Not Delete)

| Folder | Description |
| --- | --- |
| `v1_collapsed/` | Initial SELFIES GRU VAE run (`epochs=15`, `β=0.05`, no free-bits or word dropout). Severe posterior collapse (`KL=0.0100–0.0114`, `collapse_fixed=false`). |
| `v3a_partial/` | Intermediate anti-collapse run (`seed=0` only, `β=0.5`, `free_bits=0.05`, `word_dropout=0.30`). Partial fix (`KL=2.3571`, `z`-vs-prior gap `0.0283 < 0.05`, `collapse_fixed=false`). |
