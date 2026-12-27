# 02 — Discovering the True Scientific Identity of MOL-X

## 1. Original Motivation vs. Reality

MOL-X began as an ambitious end-to-end "AI drug discovery" prototype uniting molecular generation, binding-affinity prediction, docking, and a visual web interface. The subsequent audits, rebuilds (`results_v2/`), and additive sensitivity experiments (`results_v3/`) stripped away marketing labels and heuristic shortcuts—revealing what MOL-X **actually** is:

- It is **not** a state-of-the-art molecular generator (`v3 final` FCD = `13.4986` vs `7.1995` for STONED-style mutation; Brenk-clean = `19.49%` vs `56.09%` train).
- It is **not** a structure-based affinity model (both RF `r = 0.5669` and MLP `r = 0.5218` are strictly 2D ligand-only).
- It is **not** a validated virtual-screening engine (Vina scoring power on `24` test complexes is `r = -0.3337, p = 0.1111`).
- It is **not** a wet-lab discovery platform (zero experimental assays).

## 2. What MOL-X Genuinely Excels At

Across the entire repository, **four empirical findings** are genuinely strong, reproducible, non-trivial, and publishable as a **diagnostic benchmarking and negative-results study**:

1. **Controlled quantification of split-leakage inflation (E1):** On the exact same `9,960` PDBbind v2020R1 Kd/Ki complexes (`5` seeds), random splitting inflated Pearson `r` by **`+0.1419` (RF)** and **`+0.1871` (MLP)** over zero-overlap Bemis–Murcko scaffold splitting, and by **`+0.2076` (RF)** and **`+0.2725` (MLP)** over a protein-cluster proxy split.
2. **Empirical proof that mitigating posterior collapse can *worsen* distribution fidelity:** Moving from `v1_collapsed` (`KL = 0.0100–0.0114`) to `v3 final` (`KL = 8.1492`, encoded-vs-prior gap `0.0910`) satisfied explicit latent-usage thresholds while **degrading FCD (`10.7208 → 13.4986`)**, **SNN (`0.2806 → 0.2367`)**, and **Brenk-clean rate (`25.59% → 19.49%`)**.
3. **Quantified PDBbind charge/tautomer sensitivity (E2):** `60.0%` (`4,779/7,971`) of `train.csv` ligands carry non-zero formal charge; RDKit standardization changed **`75.14%`** (`7,484/9,960`) of SMILES, reduced non-zero charge counts from `6,041 → 140`, forced `512` val + `151` test rows into `train` to keep zero overlap, dropped SA (`4.9313 → 4.6691`), and shifted FCD (`13.4986 → 16.0480`).
4. **Decoupling of pose recovery and scoring power under clean local docking:** `4/5` local receptors passed `< 2.0 Å` fresh-conformer redocking (`1X70 0.4770 Å`, `1IEP 0.8593 Å`, `2B8L 1.1665 Å`, `1HVR 1.9828 Å`), while scoring power on `24` local test complexes was weak and non-significant (`r = -0.3337, p = 0.1111`).

## 3. Recommended Identity

| Candidate Identity | Fit with Existing Evidence | Verdict |
| --- | --- | --- |
| Novel molecular generative framework | Weak (lags STONED-style on FCD, SNN, IntDiv) | **Reject** |
| Affinity-prediction framework | Weak (ligand-only, modest `r = 0.5669`) | **Reject** |
| Protein–ligand interaction framework | Not yet implemented (only 1IEP contact audit + docking checks) | **Future direction** |
| Molecular design web platform | Demo-only 30-scaffold lookup | **Reject for research claims** |
| **Diagnostic benchmarking & failure-mode audit** | **Very strong (all 4 verified findings align directly)** | **PRIMARY IDENTITY** |

**Single sharpest defensible thesis:** *In small, CPU-feasible computational drug-discovery pipelines built on PDBbind v2020R1, separating evaluation dimensions—zero-overlap splitting, charge standardization, latent-usage vs. distribution-fidelity metrics, and pose recovery vs. scoring power—exposes severe failure modes that headline validity, novelty, and random-split scores systematically conceal.*
