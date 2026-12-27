# 10 — Master Research Summary (Executive Brief)

## What We Discovered
After auditing every active script, result JSON/CSV, data split, figure, docking wrapper, and legacy archive in `mol-x` (commit `11d13a5`), the repository's true scientific value is **clear and genuinely interesting**:

MOL-X is strongest as a **CPU-reproducible diagnostic benchmarking and negative-results study** on PDBbind v2020R1—not as a novel generative model or validated drug-design engine.

## Top Four Verified Findings Already Supported by Evidence
1. **Massive split-leakage inflation (E1):** On the exact same `9,960` exact Kd/Ki complexes (`5` seeds), random row splitting inflated ligand-only Pearson `r` by **`+0.1419` (RF)** and **`+0.1871` (MLP)** over zero-overlap Bemis–Murcko scaffold splitting, and by **`+0.2076` (RF)** and **`+0.2725` (MLP)** over a protein-cluster proxy split (`3`-mer Jaccard `≥ 0.15`).
2. **Posterior-collapse mitigation traded off against distribution fidelity:** Raising SELFIES GRU VAE KL from `0.0100–0.0114` (`v1_collapsed`) to `8.1492` nats (`v3 final`, accuracy gap `0.0910`) **worsened FCD (`10.7208 → 13.4986`)**, **SNN (`0.2806 → 0.2367`)**, and **Brenk-clean rate (`25.59% → 19.49%`)**, trailing a simplified STONED-style baseline on FCD (`7.1995`) and SNN (`0.3776`).
3. **Widespread PDBbind charge/tautomer sensitivity (E2):** `60.0%` of original `train.csv` ligands carry non-zero formal charge. RDKit standardization altered **`75.14%`** (`7,484/9,960`) of SMILES, reduced non-zero charge counts from `6,041 → 140`, shifted SA (`4.9313 → 4.6691`), and shifted FCD (`13.4986 → 16.0480`).
4. **Decoupled docking pose recovery vs. scoring power:** Fresh-conformer native redocking passed `< 2.0 Å` on `4/5` local receptors (`1X70 0.4770 Å`, `1IEP 0.8593 Å`, `2B8L 1.1665 Å`, borderline `1HVR 1.9828 Å`; `6LU7 4.0306 Å` failed), while scoring power on `24` completed local test complexes was weak and non-significant (`r = -0.3337, p = 0.1111`).

## Three Recommended Options for the Final Research Direction

| Option | Focus | Novelty / Risk | Recommended? |
| --- | --- | --- | --- |
| **A (Recommended)** | **Diagnostic Benchmarking & Failure-Mode Audit** (*leakage + collapse-vs-FCD + charge standardization + pose-vs-scoring decoupling*) | Moderate novelty, **lowest rejection risk** — every claim directly backed by verified data | **YES** |
| **B** | **Pocket-Aware vs. Ligand-Only Affinity Bias Study** (requires EXP-4 + EXP-2 + MMseqs2 30% split) | Higher novelty; directly tests whether 3D interaction counts beat ligand-only priors on PDBbind | Strong upgrade to Option A |
| **C** | **Neural Molecular Generation Paper** | Low novelty, **very high rejection risk** (lags STONED-style on FCD & SNN) | **NO** |

## Highest-ROI Next Actions (Before Rewriting Paper v5)
Run the **~55-minute CPU Weekend Bundle** (`EXP-1` template audit, `EXP-2` paired E2 + outlier + IC50 check, `EXP-3` RF conformal uncertainty, `EXP-4` RF-Score-style pocket baseline, `EXP-7` 3-split-seed E1), plus optionally `EXP-6` (**SMILES-LSTM**, ~35 min) and `EXP-5` (**`2×2` VAE ablation**, ~40 min).

## Complete Deliverables Created in `docs/MOL-X_COMPLETE_RESEARCH_DISCOVERY/`
1. `01_COMPLETE_PROJECT_AUDIT.md`
2. `02_SCIENTIFIC_IDENTITY.md`
3. `03_COMPONENT_BY_COMPONENT_ANALYSIS.md`
4. `04_HIDDEN_RESEARCH_POTENTIAL.md`
5. `05_HOSTILE_Q2_PEER_REVIEW.md`
6. `06_RESEARCH_EXPERIMENT_ROADMAP.md`
7. `07_LITERATURE_AND_NOVELTY.md`
8. `08_Q2_PUBLICATION_READINESS.md`
9. `09_RECOMMENDED_FUTURE_ARCHITECTURE.md`
10. `10_MASTER_RESEARCH_SUMMARY.md`
