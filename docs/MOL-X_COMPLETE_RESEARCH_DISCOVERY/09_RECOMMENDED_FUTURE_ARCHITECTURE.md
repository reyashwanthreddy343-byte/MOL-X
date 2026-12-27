# 09 — Recommended Future Architecture for MOL-X v5

A clean, modular, **CPU-feasible** architecture that separates research benchmarking from any optional web UI and upgrades scientific validity without unnecessary deep-learning complexity:

```text
mol-x/
├── pipeline/                        # Reproducible research package (zero web deps)
│   ├── 01_curate_pdbbind.py         # Exact '=' Kd/Ki, IC50 separate, RDKit standardization flag
│   ├── 02_split_audit.py            # Random, Bemis-Murcko, MMseqs2/CD-HIT 30% seq-id, multi-seed
│   ├── 03_featurize_interactions.py # 2D Morgan FP + RF-Score element-pair counts (12 A) + pocket descriptors
│   ├── 04_train_scorers.py          # Train-mean, RF (ligand/pocket/combined), MLP, LightGBM + split-conformal CI
│   ├── 05_train_generators.py       # SELFIES GRU VAE (factorial grid), SMILES-LSTM, STONED-style
│   ├── 06_evaluate_generation.py    # Validity, uniq, nov, IntDiv, FCD (PDBbind + ChEMBL ref), SNN, QED, SA, Brenk
│   ├── 07_docking_benchmark.py      # Non-covalent meeko + Vina (n=50-100), template-equality check, Wilson 95% CI
│   └── 08_verify_manuscript.py      # Automated Table S1 + coverage + derived-value + citation audit
├── results_v4/                      # Immutable JSON/CSV outputs (tracked in git; *.pt via release/LFS)
├── requirements-research.txt        # Exact pinned versions incl. fcd_torch, matplotlib, openpyxl, python-docx
├── web_demo/                        # Clearly fenced FastAPI + React demo UI (NOT cited in papers)
└── paper/                           # Manuscript, figures_v4/, supplementary_tables.xlsx, cover_letter.md
```

## Key Architectural Design Principles
1. **Strict separation of research vs. demo UI:** Prevent legacy `gnn_model.pt` / 30-scaffold lookup code from ever leaking into research claims or scripts.
2. **Ligand-template equality assertion before docking:** Refuse to report RMSD as "exact" when `crystal_heavy_atoms != docked_heavy_atoms`; log mismatches automatically as separate failure classes.
3. **Standardized + raw dual-track execution:** Run every scorer and generator on both raw PDBbind states and RDKit-standardized states with a shared fixed test subset for strictly paired comparisons.
4. **Conformal uncertainty as a first-class output:** Every predicted `pAff` ships with a calibrated 90% prediction interval and nearest-train Tanimoto similarity (`SNN`) so out-of-domain molecules are visibly flagged.
5. **Single-source-of-truth manuscript generation:** Every reported table and number is generated directly from `results_v4/*.json` and audited automatically via CI before export to DOCX/PDF.
