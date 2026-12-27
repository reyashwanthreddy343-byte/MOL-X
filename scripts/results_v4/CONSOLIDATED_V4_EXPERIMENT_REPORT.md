Launched EXP-1 (task-2552, template_audit) and EXP-2 (task-2553, sensitivity_suite) in parallel; EXP-4 (exp4_rfscore_baseline.py) and EXP-7 (exp7_e1_multisplit.py) are ready in scripts/results_v4/ and queued next. Waiting for EXP-1 and EXP-2 notifications.

task-2552 timed out at 180s on 1HVR seed 42; added clean 420s timeout handling and --cpu 4, and relaunched EXP-1 (task-2561). Waiting for EXP-1 and EXP-2 (task-2553).

EXP-2 completed (349.06s, exit code 0):

Part A (paired n=835): orig r=0.5651 vs std r=0.5485 (Wilcoxon p=4.4550e-02).
Part B (pAff>12, n=24): full RMSE=1.5407 vs no-outliers=1.5324.
Part C (IC50 zero-overlap n=4,621/5,865): frozen Kd/Ki RF ρ=0.4333 ± 0.0034 (r=0.4713).

Launched EXP-4 (task-2567, 36 RF-Score element-pair counts ≤ 12 Å). Waiting for EXP-1 (task-2561) and EXP-4 (task-2567).

EXP-4 completed (9,960/9,960 valid, 0 failures, 298.97s, exit code 0):

Murcko scaffold split (5 seeds): ligand_only r=0.5669 → pocket_only r=0.5999 → combined r=0.6331 ± 0.0014 (RMSE=1.4340).
Protein-cluster proxy split (5 seeds): ligand_only r=0.4358 → pocket_only r=0.5489 → combined r=0.5835 ± 0.0039 (ρ=0.6310, RMSE=1.5045).

Launched EXP-7 (task-2572, seeds 42, 43, 44). Waiting for EXP-1 (task-2561) and EXP-7 (task-2572).

EXP-7 completed (87.25s, exit code 0):

random_row: r = 0.7051 / 0.6772 / 0.7107 (RMSE = 1.4227 / 1.4329 / 1.4279)
murcko_scaffold: r = 0.7123 / 0.5883 / 0.6252 (RMSE = 1.5342 / 1.6337 / 1.5531, smi_ov = 0 on all 3)
protein_cluster_proxy: r = 0.4723 / 0.4306 / 0.5365 (RMSE = 1.7010 / 1.6081 / 1.5939, smi_ov = 127 / 160 / 147)

Waiting for EXP-1 (task-2561) to finish before writing EXPERIMENT_EXECUTION_SUMMARY.md and manifest.json.

All four experiments executed strictly under scripts/results_v4/ (scripts/results_v2/ and scripts/results_v3/ untouched).

Deliverables
EXPERIMENT_EXECUTION_SUMMARY.md | manifest.json
template_audit.md | sensitivity_suite.md | rfscore_baseline.md | e1_multisplit.md
Key Results
EXP-1 (Docking template audit) — PARTIAL (722.51s): Verified 1hvr_ligand.sdf has 46 HA (C41 N2 O3, charge 0, 4 chiral centers); re-docked 1HVR seeds 42/43/44 (-10.380, -11.554, -11.191 kcal/mol); skipped non-covalent 6LU7 rerun. Flagged parser bugs (do not cite EXP-1 RMSDs as-is): parse_pdbqt_heavy_atoms matched only 14/46 atoms, and 6LU7.pdb N3 filter returned 0 HA (split across peptidomimetic residue names).
EXP-2 (Sensitivity suite) — COMPLETED (349.06s):
Part A (paired n=835 shared test rows): orig RF r=0.5651 ± 0.0040 vs std RF r=0.5485 ± 0.0060 (Δr=-0.0166, Wilcoxon p=0.04455).
Part B (pAff > 12.0, n=24: 21/1/2): full RMSE 1.5407 vs no-outliers 1.5324 (Δ < 0.01).
Part C (zero-overlap IC50, n=4,621/5,865): frozen Kd/Ki RF ρ=0.4333 ± 0.0034, r=0.4713 ± 0.0035.
EXP-4 (RF-Score pocket-aware baseline) — COMPLETED (298.97s, 9,960/9,960 valid, 0 failures):
Murcko scaffold (5 seeds): ligand_only r=0.5669 → pocket_only r=0.5999 (p=2.566e-4) → combined r=0.6331 ± 0.0014 (ρ=0.6161, RMSE=1.4340, p=3.418e-13).
Protein-cluster proxy (5 seeds): ligand_only r=0.4358 → pocket_only r=0.5489 (p=5.297e-6) → combined r=0.5835 ± 0.0039 (ρ=0.6310, RMSE=1.5045, p=1.623e-24).
EXP-7 (Multi-split-seed 42, 43, 44) — COMPLETED (87.25s):
random_row: r=0.6977 ± 0.0179 (RMSE=1.4278 ± 0.0051)
murcko_scaffold: r=0.6419 ± 0.0637 (RMSE=1.5737 ± 0.0528, smi_ov=0 on all 3 seeds; ranged 0.5883–0.7123)
protein_cluster_proxy: r=0.4798 ± 0.0533 (RMSE=1.6343 ± 0.0582)
Leakage inflation (random - protein_proxy): +0.2179 ± 0.0384 Pearson r.