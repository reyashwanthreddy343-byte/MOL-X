# 08 — Honest Q2 Publication Readiness Assessment

## 1. Ten-Axis Readiness Scorecard (1–10 Scale)

| Axis | Score | Honest Assessment |
| --- | ---: | --- |
| **Scientific novelty** | **4 / 10** | No new method; value lies strictly in diagnostic benchmarking and honest negative results. |
| **Methodological rigour** | **7.5 / 10** | Zero-overlap scaffold split, exact Kd/Ki filtering, IC50 separation, E1/E2 controls, and val-only tuning are genuinely strong. |
| **Experimental depth** | **5 / 10** | Missing pocket-aware scorer baseline (EXP-4), second generative baseline (EXP-6), causal `2×2` VAE ablation (EXP-5), and larger docking sample. |
| **Benchmark quality** | **6 / 10** | Strong metrics (FCD, SNN, Brenk, QED, SA, learning curve), weakened by 3-mer protein proxy and single split seed. |
| **Statistical reliability** | **7.5 / 10** | 5 scorer seeds, 3 VAE seeds, 1,000-resample bootstrap CIs, molecule-level paired Wilcoxon, no bogus bootstrap p-values. |
| **Biological relevance** | **2.5 / 10** | Purely computational; no wet-lab validation, no ADMET experiments, `n=24` non-significant Vina scoring power. |
| **Chemical validity & hygiene** | **6.5 / 10** | E2 caught `60.0%` charged ligands and `75.14%` SMILES shifts; `1HVR`/`6LU7` atom mismatches still unseparated. |
| **Reproducibility** | **8.5 / 10** | Full provenance (`Table S1`, `check_v4_numbers.py`, `run_all.py`, MIT license); minor gap: pin `fcd_torch`, `matplotlib`, `openpyxl`, `python-docx`. |
| **Literature positioning** | **7.5 / 10** | Strong verified references (`33` entries, DOIs, corrected Bickerton `Muresan S`, CASF-2016, Volkov, Wallach & Heifets). |
| **Manuscript quality** | **7.5 / 10** | Clean chemistry-first Domain Foundations (Parts A–C), conservative Part D Effectiveness Map, crisp figures; minor `[VERIFY]` and `author_todo.md` items remain. |

**Overall Verdict:** **Not yet ready for Q2 submission without EXP-1–EXP-4 (+ ideally EXP-5/6).** Ready *now* for a **supervisor review, preprint (ChemRxiv), or open-source diagnostic workshop paper**.

---

## 2. Minimum Evidence Required Before Q2 Submission
1. Complete **EXP-1** (`1HVR`/`6LU7` template audit, ~3 min).
2. Complete **EXP-2** (paired E2 check on `835` shared rows + `pAff > 12` sensitivity + `IC50` external rank probe, ~6 min).
3. Complete **EXP-4** (RF-Score-style element-pair pocket baseline, ~20–25 min).
4. Complete **EXP-6** (SMILES-LSTM baseline, ~30–40 min) **or** EXP-5 (`2×2` VAE ablation, ~40 min).
5. Resolve all human items in `author_todo.md` (supervisor designation, ORCIDs, funding, competing interests, AI disclosure).
6. Pin `fcd_torch`, `matplotlib`, `openpyxl`, `python-docx` in `requirements-research.txt`.

## 3. Target Journal Fit (Verified Recent SCImago Status)

| Journal | Publisher | Quartile (Latest SCImago) | Fit & Recommendation |
| --- | --- | --- | --- |
| ***Molecular Informatics*** | Wiley | **Q2** (SJR ~0.594) | **Top Q2 pick** — strong fit for cheminformatics bias/standardization/diagnostic studies. |
| ***J. Mol. Graphics & Modelling*** | Elsevier | **Q2** (SJR ~0.498) | **Strong Q2 pick** — suits docking/redocking + benchmarking studies. |
| ***Computational Biology & Chemistry*** | Elsevier | **Q2** (SJR ~0.561) | Solid Q2 backup after EXP-1–EXP-4. |
| ***ACS Omega*** | ACS | **Q1** (SJR ~0.805, OA) | Publishes sound, reproducible science including negative results (APC applies). |
| ***BMC Bioinformatics*** | Springer Nature | **Q1** (SJR ~1.111, OA) | Reach option only if EXP-4 + EXP-6 + EXP-8 are completed (APC applies). |

*(Always verify live quartiles, APCs, and submission guidelines on the publisher site immediately before submitting. No journal acceptance is guaranteed.)*
