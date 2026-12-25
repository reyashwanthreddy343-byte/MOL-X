# MOL-X Phase D — Final Self-Audit

**Date:** 2026-12-25  
**Audited Manuscript:** `manuscript_v2.md` (clean submission copy: `manuscript_v2_clean.md`)  
**Verifier Script:** `scripts/check_manuscript_numbers.py`

---

## 1. Manuscript Number Verification

Executed `python scripts/check_manuscript_numbers.py`:

| Metric | Value |
| --- | ---: |
| Hidden source tags checked (`<!-- [source.json] -->`) | **241** |
| Numeric tokens checked | **343** |
| Matched to cited JSON (within rounding tolerance) | **343** |
| Mismatches | **0** |
| Abstract word count (limit ≤ 250) | **242** |
| HTML comments inside Abstract | **0 (`False`)** |

All cited source files exist under `scripts/results_v2/` or `backend/app/data/processed_v2/`:
- `split_report.json`
- `generator_v3.json`
- `v1_collapsed/generator.json`
- `v3a_partial/v3a_diagnostics.json`
- `interpolation_v3.json`
- `scorer.json`
- `learning_curve.json`
- `statistical_analysis_v2.json`
- `redocking.json`
- `scoring_power.json`
- `standard_metrics.json`

Confirmed specifically:
- `vocab_size = 130` (`generator_v3.json:4`)
- `frac_5_to_60_heavy_atoms`: VAE v3 final `0.9858 ± 0.0016`, STONED-style `0.9708 ± 0.0013`, train reference `1.0` (`generator_v3.json`)
- Charged ligands in `processed_v2/train.csv`: `4,779/7,971` (`60.0%`) non-zero net formal charge
- FCD (`fcd_torch` v1.0.7 vs. `generator_smiles.csv` train split): VAE v3 final `13.4986 ± 0.1146` (`0` dropped), `v1_collapsed` `10.7208 ± 0.1837` (`0` dropped), STONED-style `7.1995 ± 0.0425` (`2, 4, 6` untokenizable SMILES dropped across seeds `0–2`)
- Figures present in `docs/figures/` (6 PNGs at 300 dpi): `property_distributions.png`, `chemical_space_tsne.png`, `collapse_ablation.png`, `scorer_learning_curve.png`, `redocking_rmsd.png`, `interpolation_example.png`

---

## 2. Leftover Dead / Legacy Files Check

| Path | Status | Action / Note |
| --- | --- | --- |
| `scripts/results/` | **ARCHIVED** | Moved to `docs/archive/legacy/` |
| `JOURNAL_SUBMISSION_STRATEGY.md` | **ARCHIVED** | Moved to `docs/archive/legacy/` |
| `manuscript_jcheminf.tex` | **ARCHIVED** | Moved to `docs/archive/legacy/` |
| `MOL-X_Research_Paper_Draft.md` | **ARCHIVED** | Moved to `docs/archive/legacy/` |
| `COVER_LETTER_JCHEMINF.md` | **ARCHIVED** | Moved to `docs/archive/legacy/` |
| `backend/app/utils/diffusion_simulator.py` | **DELETED** | Confirmed unreferenced before deletion |
| `scripts/preprocess_pdbbind.py`, `scripts/train_gnn.py` | **DEPRECATED** | Explicit deprecation headers added; retained for provenance |
| `scripts/results_v2/v1_collapsed/`, `scripts/results_v2/v3a_partial/` | **INTENTIONALLY KEPT** | Documented as archived ablations in `scripts/results_v2/README.md` |
| `backend/app/data/processed_dataset/` | **EXISTS (LEGACY)** | Retained read-only per instructions; not used by v2 scripts |
| `backend/app/models/gnn_model.pt`, `backend/app/models/scaler.pkl` | **EXISTS (LEGACY)** | Legacy backend runtime artifacts (`*.pt` git-ignored); superseded by `scripts/train_scorer_v2.py` |
| `frontend/src/pages/ResearchPage.tsx` | **FIXED** | `NSGA-II` relabeled to `Pareto mutation search` |
| `frontend/src/pages/AboutPMDM.tsx` | **FIXED** | Explicit background-literature disclaimer banner added |

---

## 3. Data Leakage Re-Check (`split_report.json`)

| Check | Result |
| --- | --- |
| `leakage_checks.passed` | **`true`** |
| Canonical SMILES overlaps (`train vs val` / `train vs test` / `val vs test`) | **`0 / 0 / 0`** |
| Murcko scaffold overlaps (`train vs val` / `train vs test` / `val vs test`) | **`0 / 0 / 0`** |
| `generator_leakage_check.passed` | **`true`** |
| Generator scaffold overlaps (`train vs val` / `train vs test` / `val vs test`) | **`0 / 0 / 0`** |
| Generator train scaffolds in main `val` / `test` | **`0 / 0`** |
| Generator train SMILES in main `val` / `test` | **`0 / 0`** |

VAE hyperparameter selection used training-set KL and reconstruction diagnostics only across three iterations (`v1_collapsed`, `v3a_partial`, `v3 final`), with the test set untouched. Scorer hyperparameters were tuned on `val.csv` only (`seed=0`).

---

## 4. Remaining `UNVERIFIED` / `TODO` Items

1. **Author metadata placeholders:**
   - Department name at Keshav Memorial Engineering College, Hyderabad (`[TODO confirm]`)
   - Designation of supervisor **Prof. Balarama Murthy** (`[designation TODO]`)
2. **References marked `[VERIFY]` in `manuscript_v2.md`:**
   - Ref 10: Bowman et al. (2016), *CoNLL*
   - Ref 12: Kingma & Welling (2014), *ICLR*
   - Ref 13: Eberhardt et al. (2021), *JCIM* (verify volume/pages/DOI before submission)
   - Ref 14: Meeko (`forlilab/meeko`) — replace with exact release URL/version citation
3. **Unrun external baselines:** GraphGA, REINVENT, and JT-VAE were not benchmarked on CPU.
4. **Chemistry standardization:** `60.0%` (`4,779/7,971`) of `train.csv` ligands remain protonated/charged as inherited from PDBbind; no charge neutralization or tautomer standardization was applied.
5. **Receptor preparation scope:** `3/8` UI target receptors (`1J3I`, `2NSD`, `7LI3`) are unavailable locally and explicitly return `receptor_not_prepared`; waters/ions/cofactors were stripped during `meeko` prep.
6. **Backend live generator:** `backend/app/utils/generator.py` remains a clearly labeled **demo-only 30-scaffold tabular VAE** rather than the benchmarked SELFIES GRU VAE.

---

## 5. Honest `P(accept)` Assessment

| Venue Tier | Estimate | Reasoning |
| --- | ---: | --- |
| **Q1 (e.g. *JCIM*, *J. Cheminformatics*)** | **< 2%** | No methodological novelty; VAE v3 worsens FCD (`13.50` vs `10.72` collapsed and `7.20` STONED-style), Brenk-clean pass rate is `19.5%` (vs `56.1%` train), ligand-only scorer is modest (`r = 0.567`), Vina scoring-power is non-significant (`r = -0.334, p = 0.111`), and strong baselines (GraphGA/REINVENT) are absent. |
| **Q2 research paper** | **~5–10%** | Integrity, reproducibility, and honest negative-result disclosure are now solid (zero leakage, verified JSON-to-text numbers, real FCD/Brenk/SNN, 300-dpi figures), but reviewers will still reject a novel-method framing because performance lags STONED-style mutation on FCD/SNN and the scorer is ligand-only without charge standardization. |
| **Workshop / negative-results track / JOSS-style open-source software paper / preprint (ChemRxiv)** | **~45–65%** *(after resolving the `[TODO]`/`[VERIFY]` items)* | Framed transparently as a **reproducible diagnostic & benchmark prototype** exposing posterior collapse, scaffold-split scoring limits, and docking caveats, every claim is now backed by checked-in code, raw JSON/CSV artifacts, and verified numbers (`343/343`). |
