# MOL-X Research Progress — Independent Verification & Validation Audit

**Date:** 2026-12-27  
**Scope:** Independent audit of `EXP-1`, `EXP-2`, `EXP-4`, and `EXP-7` (`scripts/results_v4/`).  
**Immutability Confirmed:** `scripts/results_v2/`, `scripts/results_v3/`, and all manuscripts were **not** modified.

---

## 1. Current Experiment Status

| Experiment | Assigned Status | Runtime | Summary Verdict |
| --- | --- | ---: | --- |
| **EXP-1** — Docking template audit (`1HVR`, `6LU7`) | **REQUIRES CORRECTION** *(PDBQT parser bug; `6LU7` covalent link confirmed)* | `722.51s` | `1HVR` SDF (`46` HA) and `6LU7` covalent `LINK` (`CYS A 145–PJE C 5, 1.79 Å`, `49` HA) are **VERIFIED**. EXP-1's re-docked `1HVR` RMSDs (`0.9561/0.8057/0.9422 Å`) are **INVALID / NOT USABLE** until PDBQT element parsing is fixed. |
| **EXP-2** — Paired standardization, outliers, `IC50` probe | **VERIFIED WITH LIMITATIONS** | `349.06s` | All three sub-analyses executed cleanly with zero overlap leakage and verified arithmetic. |
| **EXP-4** — RF-Score-style pocket-aware baseline | **VERIFIED WITH LIMITATIONS** | `298.97s` | Exact reproduction of `scorer.json` (`0.5669/1.5407`) on scaffold split; strong fair within-split gains (`+0.0662 r` scaffold, `+0.1477 r` protein-proxy). **Not** prospective virtual screening. |
| **EXP-7** — Multi-split-seed robustness (`42, 43, 44`) | **VERIFIED WITH LIMITATIONS** | `87.25s` | Exact arithmetic verified across all 3 seeds; explains seed-42 difference vs `E1` (`train=8,589` vs `7,971` due to empty-scaffold shuffle order). |

---

## 2. EXP-1 Verification and Corrections (`REQUIRES CORRECTION`)

### Verified Structural Findings (Direct File Inspection)
- **`1HVR` (`1hvr_ligand.sdf`):** `46` heavy atoms (`C41 N2 O3`), formal charge `0`, `4` chiral centers.
- **`6LU7` (`dataset/_uploaded/extracted/pdbfiles/6LU7.pdb`, chain C):** exact **`49` heavy atoms** split across peptidomimetic residue codes:
  - `02J`: `8`, `ATOM:ALA`: `5`, `ATOM:VAL`: `7`, `ATOM:LEU`: `8`, `PJE`: `13`, `010`: `8` (`8+5+7+8+13+8 = 49` exact!).
  - **Direct covalent bond verified in `6LU7.pdb`:** `LINK SG CYS A 145 --- C20 PJE C 5` (**`1.79 Å`**), plus internal peptide links (`02J–ALA 1.47 Å`, `LEU–PJE 1.42 Å`, `PJE–010 1.45 Å`).
  - Therefore `6LU7` is definitively **not** an ordinary non-covalent docking validation case.

### Parser Bugs Confirmed (Why EXP-1 RMSDs Are NOT Usable Yet)
1. `parse_pdbqt_heavy_atoms` sliced `line[77:].strip()` instead of reading exact AutoDock atom types (`line.split()[-1]`), causing `48` heavy atoms and only **`14/46`** matched atoms in `element_aware_hungarian_rmsd`.
2. `extract_6lu7_n3_from_pdb` checked `resname == "N3"`, missing all `49` atoms across `02J/ALA/VAL/LEU/PJE/010` and all `4` `LINK` records.
- **Decision:** Keep the verified `1HVR` `46` HA and `6LU7` `49` HA / `CYS145–PJE5 1.79 Å` covalent facts. Mark EXP-1's printed `1HVR` RMSDs (`0.9561/0.8057/0.9422 Å`) as **INVALID / NOT USABLE** until re-parsed from exact coordinates/elements.

---

## 3. EXP-2 Verification (`VERIFIED WITH LIMITATIONS`)

- **Part A — Paired standardization (`n = 835` exact shared `pdb_id` rows):**
  - Confirmed via hard assertions: `(orig_shared["pdb_id"] == std_shared["pdb_id"]).all()` and `np.allclose(pAff)`.
  - Original RF: `r = 0.5651 ± 0.0040`, `ρ = 0.5585 ± 0.0047`, `RMSE = 1.5552 ± 0.0047`, `MAE = 1.2374 ± 0.0041`.
  - Standardized RF: `r = 0.5485 ± 0.0060`, `ρ = 0.5404 ± 0.0083`, `RMSE = 1.5511 ± 0.0069`, `MAE = 1.2236 ± 0.0061`.
  - Paired Wilcoxon on molecule-level `|error|` (mean over 5 seeds): `W = 160510.0, p = 0.04455` (valid, border-significant; note `RMSE` barely moved: `-0.0041`).
- **Part B — Outlier sensitivity (`pAff > 12.0`):**
  - Confirmed exact counts: `train = 21`, `val = 1`, `test = 2`, **`total = 24`**.
  - `train/test` RMSE shifts: Full/Full `1.5407`, Full/No-out `1.5310`, No-out/Full `1.5448`, No-out/No-out `1.5324` (`Δ < 0.01` pAff units).
- **Part C — External `IC50` rank probe (`4,621 / 5,865` evaluated; `1,244` excluded):**
  - Hard assertions confirmed `0` SMILES overlap and `0` non-empty scaffold overlap with `Kd/Ki` `train.csv`.
  - Frozen `Kd/Ki`-trained RF (never retrained on `IC50`): **`ρ = 0.4333 ± 0.0034`**, `r = 0.4713 ± 0.0035`, `RMSE = 1.3575`, `MAE = 1.0953`.
  - **Limitation:** `IC50` is assay-dependent and not interchangeable with `Kd`/`Ki`; report `ρ` as primary rank metric only.

---

## 4. EXP-4 Methodological Audit (`VERIFIED WITH LIMITATIONS`)

- **Feature calculation verified:** `36` heavy-atom pair counts (`['C','N','O','F','P','S','Cl','Br','I']` × `['C','N','O','S']`, Euclidean `cdist <= 12.0 Å`) computed from local `*_protein.pdb` (`ATOM` lines) and `*_ligand.sdf` (3D crystal coordinates, `removeHs=True`). **`9,960 / 9,960` valid, `0` failures.**
- **Leakage check:**
  - Zero target (`pAff`) leakage.
  - Zero test-set hyperparameter tuning (fixed `RF_PARAMS`: `n_estimators=200, max_depth=None, min_samples_leaf=2, max_features='sqrt'`).
  - Zero feature scaling or selection leakage.
  - All three models (`ligand_only_rf`, `pocket_only_rf`, `combined_lig_pocket_rf`) used **identical** `tr_idx` and `te_idx` inside each split.
  - Five seeds (`0–4`) are independent RF model seeds on fixed splits.
- **Critical scientific distinction (MUST state explicitly in any paper):**
  - **What EXP-4 IS:** *Structure-based binding-affinity scoring using observed **co-crystal complex coordinates**.*
  - **What EXP-4 IS NOT:** *Prospective virtual screening with an unknown binding pose* (where ligand 3D coordinates are predicted by docking rather than taken from the crystal structure).
- **Verified results:**
  - *Murcko scaffold:* `ligand_only` `r=0.5669` (`RMSE=1.5407`) → `pocket_only` `r=0.5999` (`RMSE=1.4644`, `p=2.566e-4`) → **`combined r=0.6331 ± 0.0014` (`ρ=0.6161, RMSE=1.4340`, `p=3.418e-13`)**.
  - *Protein-cluster proxy (`7,968 / 929`):* `ligand_only` `r=0.4358` (`RMSE=1.6596`) → `pocket_only` `r=0.5489` (`RMSE=1.5387`, `p=5.297e-6`) → **`combined r=0.5835 ± 0.0039` (`ρ=0.6310, RMSE=1.5045`, `p=1.623e-24`)**.

---

## 5. EXP-7 Numerical Reconciliation (`VERIFIED WITH LIMITATIONS`)

Independently recomputed from individual seed records in `scripts/results_v4/e1_multisplit.json` — **zero arithmetic discrepancy**:

| Split | Per-Seed `r` (`42 / 43 / 44`) | Recomputed Mean ± Std | JSON Mean ± Std | `smi_ov` / `scaf_ov` |
| --- | --- | ---: | ---: | --- |
| `random_row` | `0.7051 / 0.6772 / 0.7107` | `0.6977 ± 0.0179` | `0.6977 ± 0.0179` | `232,237,251` / `314,306,312` |
| `murcko_scaffold` | `0.7123 / 0.5883 / 0.6252` | `0.6419 ± 0.0637` | `0.6419 ± 0.0637` | **`0,0,0` / `0,0,0`** |
| `protein_cluster_proxy` | `0.4723 / 0.4306 / 0.5365` | `0.4798 ± 0.0533` | `0.4798 ± 0.0533` | `127,160,147` / `136,162,159` |

- **Explained discrepancy (`EXP-7` seed 42 `scaffold r = 0.7123` vs `E1` `0.5669`):** `EXP-7` called `assign_groups_80_10_10(all_df, "scaffold_group", seed=42)` giving `train=8,589, test=995` (vs `processed_v2`'s `train=7,971, test=992`) because shuffling the large `962`-row empty-scaffold acyclic block shifted `train` size upward by `618` rows!
- **Explained discrepancy (`EXP-4` `protein_proxy ligand_only r = 0.4358` vs `E1` `0.5012`):** `df["protein_cluster"].unique()` order differed slightly, giving `test=929` vs `996` in `E1`. Within `EXP-4`, all 3 models share the identical `7,968 / 929` partition.

---

## 6. Statistical Validity & Cross-Experiment Consistency

- **`EXP-4 ligand_only_rf` (scaffold)** matches `results_v2/scorer.json` **to 4 decimal places (`r = 0.5669, RMSE = 1.5407`)**.
- **`EXP-2A` (`n = 835` paired Wilcoxon)** is properly paired by `pdb_id` and uses molecule-level `|error|`, not bootstrap resamples.
- **`EXP-4` bootstrap 95% CIs** (`1,000` test resamples) and **paired Wilcoxon vs `ligand_only_rf`** are statistically sound; caveat: `EXP-7` uses `n = 3` split seeds, so `± std` captures spread across 3 splits (treat as descriptive sensitivity, not tight population CIs).

---

## 7. Confirmed vs. Unverified Results

- **Confirmed (manuscript-ready):**
  - `EXP-4` crystal-complex RF-Score pocket counts beat ligand-only RF on both scaffold (`0.5669 → 0.6331`) and protein-proxy (`0.4358 → 0.5835`) splits (`p ≤ 3.418e-13` for combined).
  - `EXP-2A` paired standardization (`n=835`): `Δr = -0.0166`, `p = 0.04455`.
  - `EXP-2B` outlier robustness (`pAff > 12`, `n=24`): `ΔRMSE < 0.01`.
  - `EXP-2C` zero-overlap `IC50` external rank probe (`n=4,621`): `ρ = 0.4333 ± 0.0034`.
  - `EXP-7` multi-split leakage inflation (`random - protein_proxy = +0.2179 ± 0.0384`) and high scaffold-seed variance (`0.5883–0.7123`).
  - `6LU7` covalent bond `CYS A 145 SG – PJE C 5 C20` (`1.79 Å`, `49` HA across `02J/ALA/VAL/LEU/PJE/010`).
- **Unverified / Do NOT Cite Yet:**
  - `EXP-1` re-docked `1HVR` RMSDs (`0.9561/0.8057/0.9422 Å`) — broken PDBQT element parser (`14/46` matched).

---

## 8. Remaining Scientific Weaknesses & Next Recommended Experiments

1. **Fix `exp1_template_audit.py` PDBQT parser** and re-run `1HVR` RMSD calculation (~2 min, no Vina re-dock needed if output PDBQT is saved).
2. **Test `EXP-4` on *docked* poses (not crystal coordinates)** for a subset of test complexes (~1–2 hr CPU) to measure true prospective-screening drop vs. crystal-complex scoring!
3. **Optional `EXP-5` (`2×2` VAE ablation, ~40 min)** and **`EXP-6` (SMILES-LSTM baseline, ~35 min)** to close the two remaining generative reviewer objections.
4. **Upgrade protein split** from 3-mer Jaccard proxy to `mmseqs2`/`cd-hit` 30% alignment sequence identity if installable via WSL/conda.

---

## 9. Final Verdict on Manuscript Inclusion

**Include now (with exact caveats):** `EXP-2` (Parts A/B/C), `EXP-4` (explicitly labeled *crystal-complex scoring, not prospective screening*), `EXP-7` (explicitly showing scaffold-seed variance and protein-proxy residual overlap), and the verified `6LU7` covalent `LINK` record (`1.79 Å`, `49` HA). **Hold back:** `EXP-1` `1HVR` re-docking RMSDs until the PDBQT element parser is corrected.


---

## 10. Iteration 2 & Finalization Pass Summary (2026-12-27)

### Task Execution Table

| Task | Status | `N` / Seeds | Runtime | Result Artifact |
| --- | --- | --- | ---: | --- |
| **T1 / EXP-8** Canonical splits | Completed | `9,960` rows, seeds `42–46` | `498.0s` | `scripts/results_v4/exp8_splits.json` |
| **T2 / EXP-9** Protein30 identity split | Completed | `4,792` seqs → `2,144` cl. | `436.1s` | `scripts/results_v4/exp9_protein30.json` |
| **T3 / EXP-10** Affinity + controls | Completed | `5` splits × `3` model seeds | `3,642.0s` | `scripts/results_v4/exp10_affinity_controls.json` |
| **T4 / EXP-14** Matched standardization | Completed | `8,533 / 835` identical `pdb_id` | `55.7s` | `scripts/results_v4/exp14_matched_standardization.json` |
| **T5 / EXP-1R** Repaired redocking | Completed | `4` non-cov (`6LU7` excl.) | `1,238.1s` | `scripts/results_v4/exp1r_docking_repair.json` |
| **T6 / EXP-11** Docked-pose evaluation | Completed | `94 / 120` docked (`powered`) | `4,129.3s` | `scripts/results_v4/exp11_docked_pose_exp4.json` |
| **T7a / EXP-12** VAE 2×2 ablation | Running (not completed) | 3 new cells × 2 seeds | — | `scripts/results_v4/exp12_vae_2x2.py` |
| **T7b / EXP-13** SMILES-LSTM baseline | Running (seed 0 done) | 3 seeds × 10k mols | — | `scripts/results_v4/exp13_smiles_lstm.py` |
| **T8** Layer A fixes + tests | Completed | `3/3` pytest + `tsc --noEmit` | `11.1s` | `tests/test_api.py` |
| **T9 / F1–F4** Manuscript + Supplement | Completed | Main + Supp PDF/DOCX | `28s` | `MOL-X_Complete_Research_Manuscript.{pdf,docx}`, `docs/MOL-X_SUPPLEMENTARY.pdf` |

### Key Iteration-2 Scientific Corrections & Discoveries

1. **Exact seed-42 canonical scaffold reproduction verified:** `7,971 / 997 / 992` (`0` SMILES/scaffold overlap across all 5 seeds `42–46`).
2. **Protein30 clustering:** `2,144` clusters (`1,939` exact Needleman–Wunsch global alignments, identity `≥ 0.30`, coverage `≥ 0.80`), `0` cluster overlap across all 5 seeds. Residual ligand overlap: `115–161` SMILES, `133–158` scaffolds.
3. **Negative controls (`EXP-10`)** confirmed: `shuffled_pocket_rf` ≈ `0.0055–0.0326` (zero leakage); `target_identity_baseline` drops `0.6030 → 0.0390` on `protein30`; `size_only_rf` (4 descriptors) reaches `0.4909` on `protein30` (vs `0.5170` Morgan RF). Split-seed SD (`0.014–0.059`) is `10–35×` larger than model-seed SD (`0.001–0.003`).
4. **Matched standardization (`EXP-14`) reversed the old unmatched finding:** on identical `8,533 / 835` `pdb_id` rows, `orig r = 0.5632` vs `std r = 0.5500` (`ΔRMSE = +0.0147`, cluster CI `[0.0020, 0.0273]`, Wilcoxon `p = 0.01897`, **original lower `|error|`**).
5. **Repaired `EXP-1R` redocking identified Meeko `G0: 2` macrocycle glue pseudo-atoms in `1HVR`:** exact-connectivity `rdMolAlign.CalcRMS` (`46/46` HA) flipped `1HVR` from legacy `1.9828 Å` (pass) to **`3.6249 Å` (fail)**. Clean passes: `1X70 0.3925 Å`, `1IEP 0.6322 Å`, `2B8L 0.6252 Å`.
6. **Pose-perturbed retrospective `EXP-11` (`n = 94/120`, powered):** pose recovery `< 2.0 Å` = `31/94 (32.98%)`, median RMSD `4.556 Å`; Vina score vs. `pAff`: `r = -0.4250, ρ = -0.4221 (p < 1e-4)`. Crystal-to-docked degradation: `pocket_only 0.5312 → 0.4861 (Δr = -0.0451, ΔRMSE = +0.0629)`, `combined 0.6204 → 0.6099 (Δr = -0.0105, ΔRMSE = +0.0190)`.
7. **Preliminary `EXP-13` SMILES-LSTM seed 0:** `val = 0.4949`, `uniq = 0.9646`, **`FCD = 2.1884`**, **`Brenk clean = 53.23%`**, **`QED = 0.5437`** (vastly closer to real training ligands than SELFIES GRU VAE `v3`'s `FCD = 13.50`, `Brenk = 19.49%`).

### Moved Internal Author-Verification Checklist

- [ ] Confirm corresponding email address, ORCID IDs, and **Prof. Balarama Murthy's** official designation and placement (author list vs. acknowledgments).
- [ ] Confirm CRediT contributions, funding statement, conflict-of-interest declaration, and AI-use disclosure.
- [ ] Verify LIT-PCBA citation marked `[VERIFY]` in Table 7 before journal submission.
- [ ] Wait for / ingest `EXP-12` (`exp12_vae_2x2.json`) and `EXP-13` (`exp13_smiles_lstm.json`) once background training completes.
- [ ] Audit tracked files containing per-complex PDB IDs + experimental `pAff` before public redistribution (note: PDBbind raw structures are not redistributed).

- **`EXP-12` (`task-2883`) update:** Cell `fb0.0_wd0.0` seed 0 completed 30 epochs and collapsed completely (`raw_kl = 0.0016`, `recon = 0.9110`, `loss = 0.9112`), then hit an RDKit `2026.03.1` `bad bond stereo` exception inside `MurckoScaffoldSmiles()` during evaluation. Fixed with `try/except` in `scripts/results_v4/exp12_vae_2x2.py` (ready to re-run when desired).

- **`EXP-13` (`task-2784`, 3-seed SMILES-LSTM baseline) COMPLETED (`6,958.69s`, exit `0`):** `validity = 0.4816 ± 0.0255`, `uniqueness = 0.9682 ± 0.0094`, `novelty = 0.9734 ± 0.0039`, `scaffold_novelty = 0.9141 ± 0.0096`, `IntDiv = 0.9025 ± 0.0030`, `QED = 0.5056 ± 0.0332`, `SA = 3.6556 ± 0.0948`, **`Brenk clean = 49.81% ± 3.30%`**, `SNN = 0.3384 ± 0.0058`, **`FCD = 2.5304 ± 0.4632`** (saved to `scripts/results_v4/exp13_smiles_lstm.json`). Integrated into `MOL-X_RESEARCH_MANUSCRIPT.md`, `MOL-X_SUPPLEMENTARY.md`, and rebuilt PDF/DOCX.


---

## 11. Iteration 3 (`v1.1-iter3`) Completed Updates (`EXP-17`, `EXP-15`, `LIT-PCBA`)

- **`EXP-17` (`scripts/results_v4/exp17_controls.json`, `1,025.71s`, exit `0`):**
  - `composition_only_rf` (9 ligand + 4 pocket contact totals, no pairs): random `0.7003 ± 0.0100`, scaffold `0.6521 ± 0.0441`, protein30 `0.5858 ± 0.0418`.
  - `quintile_shuffled_pocket_rf`: random `0.3403 ± 0.0157`, scaffold `0.3812 ± 0.0527`, protein30 `0.4059 ± 0.0662`.
  - Paired `size_only − ligand_only` (seed 42): random `−0.0775 [−0.1054, −0.0492]`, scaffold `−0.1022 [−0.1574, −0.0543]`, protein30 **`+0.0292 [−0.0104, +0.0748]`**.
  - `EXP-11` Vina partial correlation controlling heavy-atom count (`n=94`): unconditional `r = −0.4250 (p = 1.96e-5)`, Vina-vs-HA `r = −0.3713`, **partial `r = −0.3615 (p = 3.45e-4)`, partial `ρ = −0.3099 (p = 2.37e-3)`**.
- **`EXP-15` (`scripts/results_v4/exp15_goal_directed.json`, `644.32s`, exit `0`):**
  - `random_train`: `top100 = 8.1587 ± 0.0331`, `top1 = 9.1845`, `scaf_div = 0.7200`, `Brenk = 71.33%`, `oracle − indep_rf = +0.0141`, `oracle − indep_mlp = −0.3354`.
  - `stoned_search`: `top100 = 8.1032 ± 0.2470`, `scaf_div = 0.1200`, `Brenk = 41.33%`.
  - `graphga_style`: `top100 = 8.0032 ± 0.2472`, `scaf_div = 0.1367`, `oracle − indep_mlp = −1.5362`.
  - `vae_latent_es`: `top100 = 6.6631 ± 0.0168`, `scaf_div = 0.9167`, `Brenk = 33.33%`.
- **`LIT-PCBA` reference verified (`[37]`):** `10.1021/acs.jcim.0c00155` (`Tran-Nguyen, Jacquemard, Rognan, JCIM 2020;60(9):4263–4273`).
- **Tracked files with per-complex PDB IDs + experimental `pAff`:** `scripts/results_v2/scoring_power.json`, `scripts/results_v4/exp11_docked_checkpoints.jsonl` (reported only; not deleted).

---

## 12. Iteration 3 Final Completion (`EXP-16` & `EXP-12`)

- **`EXP-16` (`scripts/results_v4/exp16_selfies_lstm.json`, `28,414.56s`, exit `0`):** Matched 2-layer `SELFIES-LSTM` (`emb=128, hidden=256, 30 epochs`, 3 seeds × 10k samples):
  - `validity = 0.9999 ± 0.0001`, `yield_valid_unique_novel = 0.9831 ± 0.0028`, `uniqueness = 0.9911 ± 0.0027`, `novelty = 0.9921 ± 0.0002`, `scaffold_novelty = 0.9769 ± 0.0015`, `IntDiv = 0.9157 ± 0.0029`, `QED = 0.4463 ± 0.0421`, `SA = 4.7003 ± 0.1219`, `Brenk clean = 25.57% ± 3.71%`, `SNN = 0.2483 ± 0.0032`, **`FCD = 8.3762 ± 0.2916`**.
  - Direct comparison vs. `EXP-13` (`SMILES-LSTM`, `FCD = 2.5304 ± 0.4632`, `Brenk = 49.81%`, `SA = 3.6556`, `yield = 0.4541*`) isolates the **SELFIES representation penalty**.
- **`EXP-12` (`scripts/results_v4/exp12_vae_2x2.json`, `30,316.39s`, exit `0`):** Controlled 2×2 SELFIES GRU VAE factorial ablation (`KL_beta_max=0.1, warmup=15, 30 epochs`, 2 seeds per new cell, 3 seeds reused `v3 final`):
  - `fb=0.0, wd=0.0`: `KL = 0.0016 ± 0.0001`, `gap = 0.0028 ± 0.0000`, `FCD = 9.5575 ± 0.1351`, `Brenk = 24.70% ± 1.49%` (collapsed).
  - `fb=0.0, wd=0.5`: `KL = 0.0047 ± 0.0008`, `gap = 0.0027 ± 0.0001`, `FCD = 13.7706 ± 0.0475`, `Brenk = 19.07% ± 0.48%` (collapsed + fidelity penalty).
  - **`fb=0.15, wd=0.0`**: **`KL = 7.9001 ± 0.0068`, `gap = 0.0943 ± 0.0035`, `FCD = 9.7651 ± 0.4895`, `Brenk = 24.34% ± 1.05%`** (non-collapsed, negligible fidelity penalty!).
  - `fb=0.15, wd=0.5` *(reused `v3 final`)*: `KL = 8.1492`, `gap = 0.0910`, `FCD = 13.4986 ± 0.1146`, `Brenk = 19.49% ± 1.07%`.
  - **Stereo fallback counts** (`n_murcko_stereo_fallback`): `fb0.0_wd0.0`: `2, 0`; `fb0.0_wd0.5`: `0, 0`; `fb0.15_wd0.0`: `2, 1`.

---

## 13. v1.2 Final Draft Checks & Figure Generation (`C1–C5`, `F-a–F-o`)

- **C1 (`checks_c1_c2_c3_c5.json`):** `split_sd / mean_model_sd` across all `18` split × model rows: `min = 0.35`, `median = 9.00`, `max = 27.88` (`0.35–0.54×` in `shuffled_pocket_rf` only; `2.62–27.88×` across all unshuffled models).
- **C2 (`exp17_controls.py`):** `composition_only_rf` = `9` ligand heavy-atom counts (`C, N, O, F, P, S, Cl, Br, I`) + `4` protein pocket contact totals (`C, N, O, S`) summed across the `9×4=36` ligand × protein contact matrix (`<= 12.0 Å`, no pair terms).
- **C3 (`checks_c1_c2_c3_c5.json`, seed 42, 1,000-resample cluster-bootstrap 95% CI):**
  - `composition_only − pocket_only`: random `−0.0133 [−0.0298, +0.0020]`; scaffold `−0.0088 [−0.0437, +0.0225]`; **`protein30` `+0.0397 [+0.0131, +0.0653]`**.
  - `combined − composition_only`: random `+0.0630 [0.0445, 0.0813]`; scaffold `+0.0382 [0.0094, 0.0729]`; `protein30` `+0.0327 [0.0061, 0.0577]`.
- **C4 (`exp1r_robustness.json`, `exh=32, num_modes=9, seeds 42–44`, `3,306.8s`):** `1X70` `3/3 <2 Å` (`best9: 0.4035, 0.3714, 0.8289`); `1IEP` `3/3` (`0.8925, 0.8486, 0.5437`); `2B8L` `3/3` (`1.1878, 1.1044, 0.4563`); `1HVR` `3/3` `timeout_600s` (symmetry vs. non-symmetry `CalcRMS` not measurable at `exh=32` due to timeout).
- **C5 (`checks_c1_c2_c3_c5.json`, `exp15_top100/*.csv`):** `random_train` `99.0%` in oracle train (`novelty=0.0100±0.0100`, `novel-only=8.1135±0.1311`, `2/3` seeds); `stoned_search` (`novelty=0.9833`, `novel-only=8.1016±0.2464`); `graphga_style` (`0.9867`, `7.9995±0.2485`); `vae_latent_es` (`1.0000`, `6.6631±0.0168`).
- **1IEP (`F-d`) RDKit Donor–Acceptor Contacts (`<= 3.5 Å`, `scripts/results_v4/figures/1iep_contacts.json`):** `ILE360:O (2.67 Å)`, `THR315:OG1 (2.88 Å)`, `ASP381:N (2.90 Å)`, `MET318:N (2.90 Å)`, `GLU286:OE2 (3.00 Å)`, `HIS361:O (3.19 Å)`, `MET290:SD (3.31 Å)`.
- **Figures (`scripts/results_v4/figures/make_figures_final.py`):** `F-a`–`F-o` built (`300 dpi` PNG + PDF). `F-n` plots `QED/SA/FCD/Brenk` across all 5 sets from JSON; 5-set `MW/logP` + t-SNE skipped/logged because `EXP-13` and `EXP-16` did not save raw generated SMILES CSVs (3-set t-SNE placed in Supplementary `Figure S5`).

---

## 14. External Dataset Utility Benchmark (`EXP-18`)

- **`EXP-18` (`scripts/results_v4/exp18_dataset_utility.json`, `270.99s`, exit `0`):**
  - Chemical quality (`n = 9,288` matched): `MOSES` (`QED=0.8053, SA=2.4529, Brenk=85.99%, IntDiv=0.8644`) vs. `MOL-X PDBbind` (`0.4794, 3.6288, 56.52%, 0.9018`) vs. `MOL-X generated_v3` (`0.4126, 4.9490, 18.90%, 0.9159`).
  - Zero-overlap external transfer onto approved **MoleculeNet `BACE`** (`n = 1,014`): frozen **MOL-X `IC50` RF** reached **`r = 0.4937 ± 0.0093` (`ρ = 0.4725`)**, vs. mismatched **MOL-X `Kd/Ki` RF** **`r = 0.2063 ± 0.0129` (`ρ = 0.1904`)**. Integrated into `MOL-X_RESEARCH_MANUSCRIPT.md` (`Section 6.7`) and `MOL-X_SUPPLEMENTARY.md` (`Section S10`).

---

## 15. `MOSES` 100k Tesla T4 GPU Benchmark (`EXP-19` — `v1.3` JCIM Format)

- **`EXP-19` (`scripts/results_v4/gpu_benchmark/moses_t4_seed42_from_output.json`, Google Colab Tesla T4 GPU, `100k` train / `10k` test, `15` epochs, seed `42`):**
  - `smiles_lstm`: `val=0.9635, yield=0.9528, FCD=0.4830, Brenk=86.28%, QED=0.8069, SA=2.4496`.
  - `molgpt_char`: `val=0.9375, yield=0.9250, FCD=0.4907, Brenk=86.71%, QED=0.8026, SA=2.4750`.
  - `smiles_vae`: `val=0.9101, yield=0.9063, FCD=0.8656, Brenk=85.97%, QED=0.8114, SA=2.4254`.
  - **`molx_v2_gpt_aug`**: **`val=0.9921, yield=0.9826, Brenk=88.19%, QED=0.8271, SA=2.2625`**, `FCD=1.4886` (#1 among all SMILES models on 5 metrics; honest `top-p` `FCD` trade-off).
  - `selfies_vae_v3` *(legacy)*: `val=1.0000, FCD=10.5063, Brenk=42.27%, QED=0.6811, SA=3.5683`.
- **Manuscript formatted as *JCIM* `Article` (`v1.3`)** with `Section 6.8`, `Table 11`, `Section S11`, and references `[38]` (*PDBbind CleanSplit*) and `[39]` (*Reinvent 4*).
