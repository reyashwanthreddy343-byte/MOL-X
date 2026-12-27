# 05 — Hostile Q2 Peer Review

**Simulated Venue:** *Molecular Informatics* / *Journal of Molecular Graphics and Modelling* (Q2)  
**Overall Recommendation (current state):** **Reject & Resubmit (Major Revisions Required)** — *sound integrity and diagnostics, but missing key control experiments and baselines needed for a standalone Q2 article.*

---

## 1. Ranked Weaknesses

| # | Severity | Weakness | Exact Evidence | Why a Reviewer Objects | Best Fix & Required Experiment | Est. CPU Cost |
| --- | --- | --- | --- | --- | --- | --- |
| **1** | **Critical** | **No protein-aware affinity baseline** | `scripts/train_scorer_v2.py` feeds an 8-dim zero pocket vector (`predict_mlp`). RF uses Morgan FP only. | Claiming to benchmark PDBbind affinity prediction without *any* protein/pocket model leaves the central structural dataset unused. | Add RF-Score-style element-pair contact counts (12 Å cutoff) and concatenated (ligand + pocket) baseline on identical scaffold & protein splits (5 seeds). | ~20 min |
| **2** | **Critical** | **Single simplified generative baseline** | `scripts/results_v2/generator_v3.json` compares VAE only against a simplified `1–3` edit STONED-style script. | Q2 cheminformatics reviewers expect at least one standard neural or evolutionary baseline (e.g., SMILES-LSTM/CharRNN or GraphGA). | Run SMILES-LSTM (3 seeds, `10,000` samples/seed) on identical `9,288` train split with identical metrics + FCD. | ~30–40 min |
| **3** | **Major** | **Protein-cluster split is a 3-mer Jaccard proxy leaving 146 overlapping SMILES** | `scripts/results_v3/split_comparison.json` (`k=3, Jaccard >= 0.15`; `204` overlapping test rows). | Reviewers know 3-mer Jaccard ≠ 30% alignment sequence identity (MMseqs2/CD-HIT). | Install `mmseqs2`/`cd-hit` (via WSL/conda if available) and re-run E1 at 30% sequence identity, OR report exact residual overlap explicitly as a limitation. | ~15 min (post-install) |
| **4** | **Major** | **Small docking sample (`n=5` redocking, `n=24` scoring power) + 2 atom mismatches** | `redocking.json`: `1HVR 46/48` (`1.9828 Å`), `6LU7 49/44` (`4.0306 Å`). `scoring_power.json`: `6/30` timeouts (`r=-0.3337, p=0.1111`). | `n=24` lacks statistical power to distinguish `r=-0.33` from `0` or `-0.5`; atom mismatches confound whether `6LU7` failed due to covalent bonding or template error. | Inspect `1HVR`/`6LU7` SDF-vs-SMILES templates; scale non-covalent docking to `50–100` complexes with Wilson 95% CI on `< 2.0 Å`. | ~2–4 hr |
| **5** | **Major** | **Causal cause of FCD worsening (`10.72 → 13.50`) untested** | `v1_collapsed` vs `v3 final` changed `epochs`, `beta`, `free_bits`, and `word_dropout` simultaneously. | Without isolating which knob hurt FCD, the collapse-vs-fidelity finding is correlational rather than causal. | Run a `2×2` factorial ablation (`free_bits ∈ {0, 0.15}` × `word_dropout ∈ {0, 0.50}` at fixed `beta=0.1, epochs=30`). | ~45–60 min |
| **6** | **Major** | **E2 standardization confounds charge effects with split-size changes** | `standardization_report.json`: `8,533/481/835` vs `7,971/997/992`. FCD reference also shifted (`5, 9, 7` STONED drops). | Comparing two different test sets makes `Δr = -0.0184` and `ΔFCD = +2.55` ambiguous. | Compute paired RF metrics on the exact `835` shared `pdb_id` test rows using paired Wilcoxon. | ~3 min |
| **7** | **Minor** | **Single split seed (`42`)** | `preprocess_pdbbind_v2.py` & `run_e1_split_comparison_v3.py`. | Reviewers ask whether `+0.20` leakage inflation depends on lucky split seed `42`. | Repeat E1 RF across split seeds `42, 43, 44`. | ~20 min |
| **8** | **Minor** | **Unused `5,865` IC50 cohort & untested `24` `pAff > 12` outliers** | `ic50_data.csv` never evaluated; `pAff > 12` sensitivity unmeasured. | Easy robustness checks left on the table. | Run frozen RF Spearman rank check on unseen IC50 rows + RMSE with/without `pAff > 12`. | ~5 min |
| **9** | **Minor** | **Unpinned visualization/FCD packages in `requirements.txt`** | `fcd_torch`, `matplotlib`, `openpyxl`, `python-docx` absent from `backend/requirements.txt`. | Fresh-clone reproduction of FCD and figures would fail without listing them. | Update `backend/requirements.txt` (or add `requirements-research.txt`). | ~1 min |
| **10** | **Minor** | **Legacy web UI & `.pt` artifacts remain in repo** | `backend/app/models/{gnn_model.pt,scaler.pkl}`, `backend/app/data/processed_dataset/`. | Can confuse external readers cloning the repo unless moved or documented clearly. | Keep demo UI clearly fenced; verify `README.md` points strictly to `scripts/results_v2/` and `results_v3/`. | ~5 min |

---

## 2. What Is Already Strong (Do NOT Break or Change)
- Zero SMILES/scaffold leakage assertions in `preprocess_pdbbind_v2.py` and `preprocess_v3_standardized.py`.
- Honest reporting of negative results (`FCD 13.50 vs 7.20`, `Brenk 19.49% vs 56.09%`, `Vina r=-0.3337 p=0.1111`, `6LU7 4.0306 Å`).
- Multi-seed reporting (`5` scorer seeds, `3` VAE seeds), bootstrap 95% CIs, and molecule-level paired Wilcoxon tests.
- Complete number-to-source provenance (`Table S1`, `check_v3_numbers.py`, `check_v4_numbers.py`, `0` JSON mismatches).
- Chemistry-first **Domain Foundations** (Parts A–C, real RDKit `F2` figures, RDKit-typed `1IEP` donor–acceptor table).
- Explicit removal of silent docking fallbacks (`receptor_not_prepared` for `1J3I`, `2NSD`, `7LI3`).
