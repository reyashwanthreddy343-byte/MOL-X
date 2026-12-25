# MOL-X Limitations & Failure Cases

All values below are extracted directly from `scripts/results_v2/*.json` and `backend/app/data/processed_v2/split_report.json`.

| ID | Category | Issue | Measured Evidence | Severity | Source |
| --- | --- | --- | --- | --- | --- |
| L1 | Docking / Redocking | 6LU7 redocking failure (covalent ligand N3) | RMSD=4.0306 A (threshold < 2.0 A), score=-7.673 kcal/mol, centroid=1.1495 A | High | `scripts/results_v2/redocking.json` |
| L2 | Docking / Redocking | 1HVR atom count mismatch during redocking | crystal_heavy_atoms=46 vs docked_heavy_atoms=48 (unmatched_docked=2), RMSD=1.9828 A (barely under 2.0 A) | Medium | `scripts/results_v2/redocking.json` |
| L3 | Dataset / Outliers | Extreme high-affinity outliers (pAff > 12.0) | 24 rows with pAff > 12.0 (max train=15.2218, max val=13.7696, max test=12.3872), dominated by biotin-avidin/streptavidin, bis-acridinium, and tight HIV protease inhibitors | Medium | `scripts/results_v2/scorer.json` |
| L4 | Dataset Split | All acyclic molecules assigned solely to train split | acyclic_empty_scaffold_rows: train=962, val=0, test=0 (grouped together to prevent empty-scaffold leakage) | Medium | `backend/app/data/processed_v2/split_report.json` |
| L5 | Scorer | Ligand-only pAff scorer (no protein pocket encoding) | PocketConditionedNet evaluated with zero pocket vector; RF test r=0.5669 +/- 0.0034 outperforms MLP r=0.5218 +/- 0.0077 | High | `scripts/results_v2/scorer.json` |
| L6 | Generator Baselines | No GraphGA, REINVENT, or JT-VAE baseline included | Only STONED-style random SELFIES mutation and train-set subsample (reference only) are benchmarked | High | `scripts/results_v2/generator_v3.json` |
| L7 | Generator Metrics | Frechet ChemNet Distance (FCD) not computed | fcd='not computed' (fcd_torch not installed); property-KL divergences (MW, LogP, QED) are reported instead | Medium | `scripts/results_v2/generator_v3.json` |
| L8 | Generator Baselines | Simplified STONED-style mutation baseline | Uses 1-3 random SELFIES token substitutions/insertions/deletions without full STONED fingerprint-guided filtering | Low | `scripts/train_vae_v3.py` |
| L9 | Generator Quality | Generated molecule quality (QED, SA) below real training molecules | VAE v3 mean_qed=0.4153 vs ref=0.4797; mean_sa=4.9313 vs ref=3.6335 (higher SA = harder to synthesize) | High | `scripts/results_v2/generator_v3.json` |
| L10 | Compute / Scale | Small CPU-trained SELFIES GRU VAE | hidden_dim=192, latent_dim=64, epochs=30, device=cpu, n_train_used=9232 | Medium | `scripts/results_v2/generator_v3.json` |
| L11 | Validation | No wet-lab or experimental assay validation | All evaluations are purely in silico on PDBbind v2020R1 and RDKit/Vina proxies | High | `project scope` |
| L12 | Ablation | v3a_partial ablation evaluated on seed 0 only | single seed (seed=0), raw_kl=2.3571, gap=0.0283, collapse_fixed=False | Low | `scripts/results_v2/v3a_partial/v3a_diagnostics.json` |
| L13 | Docking Coverage | 3 of 8 target receptors unavailable locally | 1J3I (malaria), 2NSD (TB), and 7LI3 (Parkinson's) raise explicit receptor_not_prepared errors (no RCSB downloads performed) | Medium | `backend/app/data/receptors/receptors_config.json` |

*Note on scoring power:* `scripts/scoring_power.py` runs in the background on 30 random local test complexes (`seed=42`). Include it in the manuscript results only if `n_finished >= 20`; otherwise record it here as not completed.
